"""The APDL parser: source text -> Program (statements, blocks, labels, diagnostics).

The formal grammar is docs/modules/reference/examples/apdl.ebnf.  A program stays a flat list of statements with a jump
table for its constructs, because APDL is executed that way: ``*GO`` and ``*IF,...,:label`` jump to a line, and a macro
may be entered at any label.  Fields are parsed here, but whether ``ALL`` is a label or a parameter is decided when the
statement runs: a command's own labels come first, then parameters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import lexer as lx

RELATIONS = ("EQ", "NE", "LT", "GT", "LE", "GE", "ABLT", "ABGT")


@dataclass(frozen=True)
class Diagnostic:
    severity: str                  # error | warning | info
    message: str
    line: int = 0
    col: int = 0
    end: int = 0
    file: str = ""
    code: str = ""                 # syntax | unknown | unsupported | value | ...

    def __str__(self):
        where = f"{self.file}:" if self.file else ""
        return f"{where}{self.line}: {self.severity}: {self.message}" if self.line else f"{self.severity}: {self.message}"


class ApdlSyntaxError(ValueError):
    def __init__(self, message, col=0):
        super().__init__(message)
        self.col = col


# --------------------------------------------------------------------------- expressions
@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Str:
    value: str


@dataclass(frozen=True)
class Ref:
    name: str                      # upper case
    args: tuple | None = None      # None: no parentheses; items may be None (an empty subscript)


@dataclass(frozen=True)
class Unary:
    op: str
    arg: object


@dataclass(frozen=True)
class Binary:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class Range:
    start: object
    stop: object
    step: object | None = None


def number(text: str) -> float:
    """The value of a number token: 1.5, 1.5E3, 1.5D3, and 15-003 (written by some computer systems) = 15E-3."""
    t = text.upper().replace("D", "E")
    if "E" not in t:
        m = re.fullmatch(r"([\d.]+)([-+]0\d\d)", t)
        if m:
            t = f"{m.group(1)}E{m.group(2)}"
    return float(t)


class _Expr:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self, *kinds):
        return self.i < len(self.t) and self.t[self.i].kind in kinds

    def op(self, *texts):
        if self.peek(lx.OP) and self.t[self.i].text in texts:
            self.i += 1
            return self.t[self.i - 1].text
        return None

    def expect(self, kind, what):
        if not self.peek(kind):
            raise ApdlSyntaxError(f"{what} expected", self.t[self.i].col if self.i < len(self.t) else
                                  (self.t[-1].end if self.t else 0))
        self.i += 1

    def expression(self):
        e = self.sum()
        while op := self.op("<", ">"):
            e = Binary(op, e, self.sum())
        return e

    def sum(self):
        sign = self.op("+", "-")
        e = self.product()
        if sign == "-":
            e = Unary("-", e)
        while op := self.op("+", "-"):
            e = Binary(op, e, self.product())
        return e

    def product(self):
        e = self.power()
        while op := self.op("*", "/"):
            e = Binary(op, e, self.power())
        return e

    def power(self):
        e = self.primary()
        if self.op("**"):
            return Binary("**", e, self.power())
        return e

    def subscript(self):
        if self.peek(lx.COMMA, lx.RPAREN):
            return None
        e = self.expression()
        if self.peek(lx.COLON):
            self.i += 1
            stop = self.expression()
            step = None
            if self.peek(lx.COLON):
                self.i += 1
                step = self.expression()
            return Range(e, stop, step)
        return e

    def primary(self):
        if self.i >= len(self.t):
            raise ApdlSyntaxError("a value is missing at the end of the expression", self.t[-1].end if self.t else 0)
        t = self.t[self.i]
        self.i += 1
        if t.kind == lx.NUMBER:
            return Num(number(t.text))
        if t.kind == lx.STRING:
            return Str(t.text[1:-1])
        if t.kind == lx.SUBST:                         # %A% alone is the value of A
            f = parse_field(t.text[1:-1])
            if isinstance(f.expr, Ref):
                return f.expr
        if t.kind == lx.LPAREN:
            e = self.subscript()                       # (1:6:2) is an implied loop
            if e is None:
                raise ApdlSyntaxError("a value is missing", t.col)
            self.expect(lx.RPAREN, "')'")
            return e
        if t.kind == lx.NAME:
            if not self.peek(lx.LPAREN):
                return Ref(t.text.upper())
            self.i += 1
            args = [self.subscript()]
            while self.peek(lx.COMMA):
                self.i += 1
                args.append(self.subscript())
            self.expect(lx.RPAREN, "')'")
            return Ref(t.text.upper(), tuple(args))
        if t.kind == lx.OP:
            raise ApdlSyntaxError(f"'{t.text}' cannot follow another operator: put the signed value in parentheses", t.col)
        raise ApdlSyntaxError(f"unexpected '{t.text}'", t.col)


def field_tokens(text: str) -> list[lx.Token]:
    out, pos = [], 0
    while pos < len(text):
        m = lx._FIELD.match(text, pos)
        if m.lastgroup != "ws":
            out.append(lx.Token(lx._KIND[m.lastgroup], m.group(), 1, pos))
        pos = m.end()
    return out


@dataclass(frozen=True)
class Field:
    """One argument: its text, and its expression when it is one (``reason`` says why not)."""
    raw: str
    expr: object = None
    reason: str = ""

    @property
    def blank(self) -> bool:
        return not self.raw

    @property
    def dynamic(self) -> bool:                  # %A%: known only when the statement runs
        return "%" in self.raw and self.raw.count("%") > 1


@lru_cache(maxsize=65536)
def parse_field(text: str) -> Field:
    text = text.strip()
    if not text:
        return Field("")
    try:
        p = _Expr(field_tokens(text))
        e = p.expression()
        if p.i < len(p.t):
            raise ApdlSyntaxError(f"unexpected '{p.t[p.i].text}'", p.t[p.i].col)
        return Field(text, e)
    except ApdlSyntaxError as exc:
        return Field(text, None, str(exc))


# --------------------------------------------------------------------------- statements
@dataclass
class Stmt:
    kind: str                       # command | assign | label
    name: str                       # command name as written (upper case), or the parameter, or the label
    args: list[Field] = field(default_factory=list)
    line: int = 0
    col: int = 0
    end: int = 0
    subs: tuple | None = None       # assignment: subscripts of the target
    data: list[str] = field(default_factory=list)     # format and data lines, macro body
    text: str = ""                  # rest of a raw line, as written

    def raw(self, i: int) -> str:
        return self.args[i].raw if 0 <= i < len(self.args) else ""

    def source(self) -> str:
        if self.kind == "command":
            return self.name + ("," + self.text if self.text else "".join("," + a.raw for a in self.args))
        return f"{self.name}={','.join(a.raw for a in self.args)}" if self.kind == "assign" else self.name


@dataclass
class Program:
    text: str
    file: str = ""
    stmts: list[Stmt] = field(default_factory=list)
    labels: dict = field(default_factory=dict)         # :NAME -> statement index
    jump: dict = field(default_factory=dict)           # construct statement -> its partners (see _constructs)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def errors(self):
        return [d for d in self.diagnostics if d.severity == "error"]


def is_then(st: Stmt) -> bool:
    return any(a.raw.upper() == "THEN" for a in st.args[3:])


class Parser:
    def __init__(self, text: str, file: str = "", implicit_macro=False):
        self.lines = lx.split_lines(text)
        self.p = Program(text, file)
        self.implicit_macro = implicit_macro

    def diag(self, severity, message, line, col=0, end=0, code="syntax"):
        self.p.diagnostics.append(Diagnostic(severity, message, line, col, end or col + 1, self.p.file, code))

    def parse(self) -> Program:
        lex = lx.LineLexer()
        holder: Stmt | None = None                      # the statement that owns the format, data or macro lines
        for no, ln in enumerate(self.lines, 1):
            before = lex.state
            toks = lex.line(ln, no)
            if before in ("format", "msg") or (toks and toks[0].kind in (lx.FORMAT, lx.DATA, lx.MACRO)):
                holder.data.append(ln)
                continue
            if before == "macro" and lex.state == "macro":
                holder.data.append(ln)                  # a blank line in a macro
                continue
            if before in ("format", "msg"):
                continue
            first = len(self.p.stmts)
            self._line(toks, ln, no)
            if lex.state and len(self.p.stmts) > first:
                holder = self.p.stmts[-1]
        if lex.state == "macro" and holder is not None:
            self.diag("error", "*CREATE without *END", holder.line, holder.col, holder.end)
        if lex.state in ("format", "msg") and holder is not None:
            self.diag("error", f"{holder.name} needs a format on the next line", holder.line, holder.col, holder.end)
        self._constructs()
        return self.p

    def _line(self, toks, ln, no):
        if toks and toks[-1].kind == lx.COMMENT and toks[-1].text.startswith("*"):
            self._star_comment(toks, no)
        toks = [t for t in toks if t.kind != lx.COMMENT]
        part = []
        for t in toks:
            if t.kind == lx.SEP:
                self._statement(part, ln, no)
                part = []
            else:
                part.append(t)
        self._statement(part, ln, no)

    def _star_comment(self, toks, no):
        t = toks[-1]
        prev = toks[-2] if len(toks) > 1 else None
        stmt = [x for x in toks[:-1]]
        while any(x.kind == lx.SEP for x in stmt):
            stmt = stmt[[i for i, x in enumerate(stmt) if x.kind == lx.SEP][0] + 1:]
        assign = any(x.kind == lx.ASSIGN for x in stmt)
        operand = re.match(r"\*{1,2}\s*[\w.(]", t.text) and prev is not None and \
            prev.kind in (lx.NUMBER, lx.NAME, lx.RPAREN, lx.STRING)
        if operand and assign:
            self.diag("error", "in APDL a blank before '*' makes the rest of the line a comment, so this product would be "
                               "dropped: write it without the blank (A*B)", no, t.col, t.end)
        elif operand:
            self.diag("warning", "a blank before '*' makes the rest of the line a comment", no, t.col, t.end)

    def _fields(self, toks, ln, no, start) -> list[Field]:
        """The comma-separated fields of the tokens, which begin at column *start*."""
        open_, closed = [], []                          # a comma is protected by a parenthesis only if that is closed
        for t in toks:
            if t.kind == lx.LPAREN:
                open_.append(t.col)
            elif t.kind == lx.RPAREN and open_:
                closed.append((open_.pop(), t.col))
        cuts = [t.col for t in toks if t.kind == lx.COMMA and not any(a < t.col < b for a, b in closed)]
        ends = cuts + [toks[-1].end if toks else start]
        out, a = [], start
        for b in ends:
            out.append(parse_field(ln[a:b]))
            a = b + 1
        return out

    def _statement(self, toks, ln, no):
        if not toks:
            return
        t = toks[0]
        end = toks[-1].end
        quote = next((x for x in toks if x.kind == lx.BAD and x.text == "'"), None)
        if quote is not None:
            self.diag("error", "a string is not closed: ' expected", no, quote.col, end)
        if t.kind == lx.LABEL:
            self.p.labels.setdefault(t.text.upper(), len(self.p.stmts))
            self.p.stmts.append(Stmt("label", t.text.upper(), [], no, t.col, t.end))
            if len(toks) > 1:
                self.diag("warning", "text after a label is ignored", no, toks[1].col, end)
            return
        if t.kind == lx.NAME:                           # an assignment: NAME [subscripts] = fields
            eq = next(x for x in toks if x.kind == lx.ASSIGN)
            rest = [x for x in toks if x.col > eq.col]
            subs = None
            target = ln[t.col:eq.col].strip()
            if "(" in target:
                f = parse_field(target)
                if f.expr is None or not isinstance(f.expr, Ref) or f.expr.args is None:
                    self.diag("error", f"invalid array element '{target}': {f.reason}", no, t.col, eq.col)
                    return
                subs = f.expr.args
            args = self._fields(rest, ln, no, eq.end)
            for a in args:
                if a.raw and a.expr is None and not a.dynamic:
                    self.diag("error", f"invalid expression '{a.raw}': {a.reason}", no, eq.end, end)
            self.p.stmts.append(Stmt("assign", t.text.upper(), args, no, t.col, end, subs))
            return
        if t.kind != lx.COMMAND:
            what = "a line cannot begin with a comma" if t.kind == lx.COMMA else f"a command cannot begin with '{t.text}'"
            self.diag("error", what, no, t.col, end)
            return
        name = "C***" if t.text.upper().startswith("C***") else t.text.upper()
        st = Stmt("command", name, [], no, t.col, end)
        if name in lx.RAW_WHOLE + lx.RAW_TEXT:
            st.text = ln[t.end:end].lstrip(" ,") if name in lx.RAW_WHOLE else "".join(
                x.text for x in toks[1:] if x.kind == lx.TEXT).strip()
            st.args = [Field(st.text)] if st.text else []
            self.p.stmts.append(st)
            return
        rest = toks[1:]
        if rest and rest[0].kind != lx.COMMA:
            self.diag("error", f"a comma is missing after {name}", no, rest[0].col, end)
            return
        st.args = self._fields(rest[1:], ln, no, rest[0].end) if rest else []
        while st.args and st.args[-1].blank:
            st.args.pop()
        if name in ("*IF", "*ELSEIF"):
            self._condition(st, no)
        self.p.stmts.append(st)

    def _condition(self, st, no):
        rel = st.raw(1).upper()
        if rel not in RELATIONS:
            self.diag("error", f"{st.name}: '{st.raw(1)}' is not a comparison ({', '.join(RELATIONS)})", no, st.col, st.end)
        base = st.raw(3).upper()
        if base in ("AND", "OR", "XOR") and st.raw(5).upper() not in RELATIONS:
            self.diag("error", f"{st.name}: '{st.raw(5)}' is not a comparison ({', '.join(RELATIONS)})", no, st.col, st.end)

    # ------------------------------------------------------------------ constructs
    def _constructs(self):
        """jump[*IF or *ELSEIF] = (next branch, *ENDIF), jump[*ELSE] = *ENDIF; jump[*DO] = *ENDDO and back."""
        stack: list = []
        P = self.p

        def bad(i, msg):
            s = P.stmts[i]
            self.diag("error", msg, s.line, s.col, s.end)
        for i, s in enumerate(P.stmts):
            if s.kind != "command":
                continue
            n = s.name
            if n == "*IF" and is_then(s):
                stack.append(("if", [i]))
            elif n in ("*ELSEIF", "*ELSE"):
                if not stack or stack[-1][0] != "if":
                    bad(i, f"{n} without *IF,...,THEN")
                elif P.stmts[stack[-1][1][-1]].name == "*ELSE":
                    bad(i, f"{n} after *ELSE")
                else:
                    stack[-1][1].append(i)
            elif n == "*ENDIF":
                if not stack or stack[-1][0] != "if":
                    bad(i, "*ENDIF without *IF,...,THEN")
                    continue
                chain = stack.pop()[1] + [i]
                for a, b in zip(chain, chain[1:]):
                    P.jump[a] = (b, i)
            elif n in ("*DO", "*DOWHILE"):
                stack.append(("do", [i]))
            elif n == "*ENDDO":
                if not stack or stack[-1][0] != "do":
                    bad(i, "*ENDDO without *DO")
                    continue
                a = stack.pop()[1][0]
                P.jump[a], P.jump[i] = i, a
        for kind, idx in stack:
            bad(idx[0], f"{P.stmts[idx[0]].name} without {'*ENDIF' if kind == 'if' else '*ENDDO'}")


def parse(text: str, file: str = "") -> Program:
    return Parser(text, file).parse()
