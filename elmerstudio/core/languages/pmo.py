"""Canonical lexer, parser, validator, renderer, and IR bridge for pdae-asymp PDE-Modelica (`.pmo`) files.

Grammar specification: `docs/modules/reference/examples/grammars/pmo.ebnf`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrBoundaryCondition, IrEquation, IrParameter, IrStructuredGrid, IrStudy

_NUM_RE = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*")
_TYPES = frozenset({"Real", "Integer", "Boolean", "String"})
_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}
_SECTIONS = tuple(f"{when}{kind}" for when in ("", "initial ", "boundary ") for kind in ("algorithm", "equation"))
_KNOWN_NAMES = frozenset("x y z r t time pi sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10 sqrt abs sign min max".split())


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class PmoExpr:
    kind: str                       # "number" | "string" | "ident" | "unary" | "binary" | "call" | "tuple" | "if"
    value: Any
    span: Span


@dataclass(frozen=True)
class PmoDecl:
    kind: str                       # "parameter" | "constant" | "domain_axis" | "domain_geom" | "eigenvalue" | "field"
    type_name: str
    name: str
    args: tuple[Any, ...]           # e.g. named args for domain, domain names for field, or init expr
    doc: str
    span: Span


@dataclass(frozen=True)
class PmoEquation:
    section: str                    # one of _SECTIONS: "equation", "boundary algorithm", ...
    selector: str                   # "" | "at(x=0)" | "on(D1.b1)"
    lhs: PmoExpr
    rhs: PmoExpr
    span: Span
    op: str = "="                   # ":=" gives the left side a known value, "=" relates the two sides


@dataclass(frozen=True)
class PmoDocument:
    name: str
    end_name: str
    doc: str
    decls: tuple[PmoDecl, ...]
    equations: tuple[PmoEquation, ...]
    span: Span


# --------------------------------------------------------------------------- Lexer
def tokenize(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    diags: list[Diagnostic] = []
    trivia: list[Token] = []
    n = len(text)
    i = 0

    def emit(kind: str, val: str, s: int, e: int) -> None:
        nonlocal trivia
        toks.append(Token(kind, val, idx.span(s, e), tuple(trivia)))
        trivia = []

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j == -1 else j
            trivia.append(Token("COMMENT", text[i:j], idx.span(i, j)))
            i = j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j == -1:
                sp = idx.span(i, n)
                diags.append(Diagnostic("error", "PMO001", "unterminated block comment '/*'", sp))
                trivia.append(Token("COMMENT", text[i:n], sp))
                break
            trivia.append(Token("COMMENT", text[i:j + 2], idx.span(i, j + 2)))
            i = j + 2
            continue
        if ch == '"':
            j = i + 1
            while j < n and text[j] != '"' and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j >= n or text[j] != '"':
                sp = idx.span(i, j)
                diags.append(Diagnostic("error", "PMO002", "unterminated string literal", sp))
                emit("STRING", text[i:j], i, j)
                i = j
                continue
            emit("STRING", text[i:j + 1], i, j + 1)
            i = j + 1
            continue
        m_num = _NUM_RE.match(text[i:])
        if m_num and (ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit())):
            end = i + m_num.end()
            emit("NUMBER", text[i:end], i, end)
            i = end
            continue
        m_id = _ID_RE.match(text[i:])
        if m_id:
            end = i + m_id.end()
            emit("IDENT", text[i:end], i, end)
            i = end
            continue
        if text.startswith(":=", i):
            emit("ASSIGN", ":=", i, i + 2)
            i += 2
            continue
        if ch in "+-*/^=(),;:.":
            kind = {
                "+": "OP", "-": "OP", "*": "OP", "/": "OP", "^": "OP",
                "=": "EQ", "(": "LPAREN", ")": "RPAREN", ",": "COMMA",
                ";": "SEMI", ":": "COLON", ".": "DOT",
            }[ch]
            emit(kind, ch, i, i + 1)
            i += 1
            continue
        diags.append(Diagnostic("error", "PMO006", f"unexpected character {ch!r}", idx.span(i, i + 1)))
        i += 1

    toks.append(Token("EOF", "", idx.span(n, n), tuple(trivia)))
    return tuple(toks), tuple(diags)


# --------------------------------------------------------------------------- Parser
class _PmoParser:
    def __init__(self, tokens: tuple[Token, ...], diags: list[Diagnostic]):
        self.t = tokens
        self.i = 0
        self.diags = diags

    def cur(self) -> Token:
        return self.t[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def eat(self, kind: str | None = None, text: str | None = None) -> Token | None:
        tok = self.cur()
        if kind is not None and tok.kind != kind:
            return None
        if text is not None and tok.text != text:
            return None
        self.i += 1
        return tok

    def expect_semi(self, ctx: str, anchor: Span) -> Span:
        tok = self.eat("SEMI")
        if tok is not None:
            return tok.span
        self.diags.append(Diagnostic("error", "PMO003", f"missing ';' after {ctx}", self.cur().span, hint="terminate statement with ';'"))
        return anchor

    def sync_semi(self) -> None:
        while self.cur().kind not in ("SEMI", "EOF"):
            self.i += 1
        if self.cur().kind == "SEMI":
            self.i += 1

    def parse_expr(self, min_prec: int = 1) -> PmoExpr:
        if self.cur().kind == "IDENT" and self.cur().text == "if":
            itok = self.cur()
            self.i += 1
            c = self.parse_expr()
            self.eat("IDENT", "then")
            t_e = self.parse_expr()
            self.eat("IDENT", "else")
            f_e = self.parse_expr()
            return PmoExpr("if", (c, t_e, f_e), itok.span.merge(f_e.span))
        left = self._parse_unary()
        while self.cur().kind == "OP" and self.cur().text in _PREC and _PREC[self.cur().text] >= min_prec:
            op = self.cur()
            self.i += 1
            prec = _PREC[op.text]
            right = self.parse_expr(prec if op.text == "^" else prec + 1)
            left = PmoExpr("binary", (op.text, left, right), left.span.merge(right.span))
        return left

    def _parse_unary(self) -> PmoExpr:
        if self.cur().kind == "OP" and self.cur().text in ("+", "-"):
            op = self.cur()
            self.i += 1
            sub = self._parse_unary()
            return PmoExpr("unary", (op.text, sub), op.span.merge(sub.span))
        return self._parse_primary()

    def _parse_primary(self) -> PmoExpr:
        tok = self.cur()
        if tok.kind == "NUMBER":
            self.i += 1
            val = int(tok.text) if tok.text.isdigit() else float(tok.text)
            return PmoExpr("number", val, tok.span)
        if tok.kind == "STRING":
            self.i += 1
            return PmoExpr("string", tok.text[1:-1], tok.span)
        if tok.kind == "LPAREN":
            self.i += 1
            items = [self.parse_expr()]
            while self.eat("COMMA"):
                items.append(self.parse_expr())
            rp = self.eat("RPAREN")
            if rp is None:
                self.diags.append(Diagnostic("error", "PMO004", "unclosed '(' in expression", tok.span))
            sp = tok.span.merge(rp.span if rp else items[-1].span)
            return items[0] if len(items) == 1 else PmoExpr("tuple", tuple(items), sp)
        if tok.kind == "IDENT":
            self.i += 1
            parts = [tok.text]
            sp = tok.span
            while self.cur().kind == "DOT" and self.peek().kind == "IDENT":
                self.i += 1
                nxt = self.cur()
                self.i += 1
                parts.append(nxt.text)
                sp = sp.merge(nxt.span)
            name = ".".join(parts)
            if self.cur().kind == "LPAREN":
                lp = self.cur()
                self.i += 1
                args: list[Any] = []
                while self.cur().kind not in ("RPAREN", "EOF", "SEMI"):
                    if self.cur().kind == "IDENT" and self.peek().kind == "EQ":
                        aname = self.cur().text
                        self.i += 2
                        args.append((aname, self.parse_expr()))
                    else:
                        args.append(self.parse_expr())
                    if not self.eat("COMMA"):
                        break
                rp = self.eat("RPAREN")
                if rp is None:
                    self.diags.append(Diagnostic("error", "PMO004", f"unclosed '(' in call to '{name}'", lp.span))
                return PmoExpr("call", (name, tuple(args)), sp.merge(rp.span if rp else self.cur().span))
            return PmoExpr("ident", name, sp)
        self.diags.append(Diagnostic("error", "PMO006", f"expected expression, got {tok.kind} ({tok.text!r})", tok.span))
        if tok.kind != "EOF":
            self.i += 1
        return PmoExpr("ident", "", tok.span)

    def parse_doc(self, full_span: Span) -> PmoDocument:
        mtok = self.eat("IDENT", "model")
        if mtok is None:
            self.diags.append(Diagnostic("error", "PMO005", "expected 'model <Name>' at start of .pmo file", self.cur().span))
            name = ""
        else:
            ntok = self.eat("IDENT")
            name = ntok.text if ntok else ""
            if not name:
                self.diags.append(Diagnostic("error", "PMO005", "expected model identifier after 'model'", mtok.span))
        doc_tok = self.eat("STRING")
        doc_str = doc_tok.text[1:-1] if doc_tok else ""

        decls: list[PmoDecl] = []
        eqs: list[PmoEquation] = []
        cur_sec: str | None = None
        end_name = ""

        while self.cur().kind != "EOF":
            tok = self.cur()
            if tok.kind == "IDENT" and tok.text == "end":
                self.i += 1
                en = self.eat("IDENT")
                end_name = en.text if en else ""
                self.expect_semi(f"end {end_name}", tok.span)
                break
            if tok.kind == "IDENT" and tok.text in ("equation", "algorithm"):
                cur_sec = tok.text
                self.i += 1
                continue
            if tok.kind == "IDENT" and tok.text in ("initial", "boundary") and self.peek().kind == "IDENT" \
                    and self.peek().text in ("equation", "algorithm"):
                cur_sec = f"{tok.text} {self.peek().text}"
                self.i += 2
                continue

            if cur_sec is None:
                d = self._parse_decl()
                if d is not None:
                    decls.append(d)
            else:
                eq = self._parse_eq(cur_sec)
                if eq is not None:
                    eqs.append(eq)

        if mtok is not None and not end_name:
            self.diags.append(Diagnostic("error", "PMO005", f"missing 'end {name};' terminator", full_span))
        elif name and end_name and name != end_name:
            self.diags.append(Diagnostic("error", "PMO005", f"model name mismatch: 'model {name}' closed with 'end {end_name};'", full_span))

        return PmoDocument(name=name, end_name=end_name, doc=doc_str, decls=tuple(decls), equations=tuple(eqs), span=full_span)

    def _parse_decl(self) -> PmoDecl | None:
        tok = self.cur()
        if tok.kind != "IDENT":
            self.diags.append(Diagnostic("error", "PMO006", f"unexpected token {tok.text!r} in declarations", tok.span))
            self.sync_semi()
            return None
        kw = tok.text
        if kw in ("parameter", "constant"):
            self.i += 1
            tname = (self.eat("IDENT") or tok).text
            vname = (self.eat("IDENT") or tok).text
            init = self.parse_expr() if self.eat("EQ") else None
            dstr = (self.eat("STRING").text[1:-1] if self.cur().kind == "STRING" else "")
            end = self.expect_semi(f"{kw} '{vname}'", tok.span)
            return PmoDecl(kw, tname, vname, (init,) if init is not None else (), dstr, tok.span.merge(end))
        if kw == "domain":
            self.i += 1
            if self.eat("IDENT", "geometry"):
                vname = (self.eat("IDENT") or tok).text
                self.eat("EQ")
                rhs = self.parse_expr()
                dstr = (self.eat("STRING").text[1:-1] if self.cur().kind == "STRING" else "")
                end = self.expect_semi(f"domain geometry '{vname}'", tok.span)
                return PmoDecl("domain_geom", "geometry", vname, (rhs,), dstr, tok.span.merge(end))
            tname = (self.eat("IDENT") or tok).text
            vname = (self.eat("IDENT") or tok).text
            nargs: list[tuple[str, PmoExpr]] = []
            if self.eat("LPAREN"):
                while self.cur().kind not in ("RPAREN", "EOF", "SEMI"):
                    an = (self.eat("IDENT") or tok).text
                    self.eat("EQ")
                    nargs.append((an, self.parse_expr()))
                    if not self.eat("COMMA"):
                        break
                self.eat("RPAREN")
            dstr = (self.eat("STRING").text[1:-1] if self.cur().kind == "STRING" else "")
            end = self.expect_semi(f"domain '{vname}'", tok.span)
            return PmoDecl("domain_axis", tname, vname, tuple(nargs), dstr, tok.span.merge(end))
        if kw == "eigenvalue":
            self.i += 1
            tname = (self.eat("IDENT") or tok).text
            vname = (self.eat("IDENT") or tok).text
            dstr = (self.eat("STRING").text[1:-1] if self.cur().kind == "STRING" else "")
            end = self.expect_semi(f"eigenvalue '{vname}'", tok.span)
            return PmoDecl("eigenvalue", tname, vname, (), dstr, tok.span.merge(end))
        if kw == "field":
            self.i += 1
            tname = (self.eat("IDENT") or tok).text
            vname = (self.eat("IDENT") or tok).text
            doms: list[str] = []
            if self.eat("LPAREN"):
                while self.cur().kind not in ("RPAREN", "EOF", "SEMI"):
                    dn = self.eat("IDENT")
                    if dn:
                        doms.append(dn.text)
                    if not self.eat("COMMA"):
                        break
                self.eat("RPAREN")
            dstr = (self.eat("STRING").text[1:-1] if self.cur().kind == "STRING" else "")
            end = self.expect_semi(f"field '{vname}'", tok.span)
            return PmoDecl("field", tname, vname, tuple(doms), dstr, tok.span.merge(end))

        self.diags.append(Diagnostic("error", "PMO006", f"unrecognized declaration keyword '{kw}'", tok.span))
        self.sync_semi()
        return None

    def _parse_eq(self, section: str) -> PmoEquation | None:
        start = self.cur().span
        sel = ""
        if self.cur().kind == "IDENT" and self.cur().text in ("at", "on") and self.peek().kind == "LPAREN":
            sel_kw = self.cur().text
            self.i += 2
            parts: list[str] = []
            depth = 1
            while self.cur().kind != "EOF" and depth > 0:
                t = self.cur()
                self.i += 1
                if t.kind == "LPAREN":
                    depth += 1
                elif t.kind == "RPAREN":
                    depth -= 1
                    if depth == 0:
                        break
                parts.append(t.text)
            sel = f"{sel_kw}({''.join(parts)})"
            if self.eat("COLON") is None:
                self.diags.append(Diagnostic("error", "PMO006", f"expected ':' after selector '{sel}'", self.cur().span))
        lhs = self.parse_expr()
        op = self.eat("ASSIGN") or (None if section.endswith("algorithm") else self.eat("EQ"))
        if op is None:
            wanted = "':=' in algorithm statement" if section.endswith("algorithm") else "'=' in equation statement"
            self.diags.append(Diagnostic("error", "PMO006", f"expected {wanted}", self.cur().span))
            self.sync_semi()
            return None
        rhs = self.parse_expr()
        end = self.expect_semi("statement" if section.endswith("algorithm") else "equation", start)
        return PmoEquation(section=section, selector=sel, lhs=lhs, rhs=rhs, span=start.merge(end), op=op.text)


def parse(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[PmoDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    doc = _PmoParser(tokens, diags).parse_doc(idx.span(0, len(text)))
    if validate:
        diags.extend(validate_ast(doc, source))
    return ParseResult(language="pmo", ast=doc, tokens=tokens, diagnostics=tuple(diags))


def validate_ast(doc: PmoDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    domains: set[str] = set()
    for d in doc.decls:
        if d.kind in ("domain_axis", "domain_geom"):
            domains.add(d.name)
        if d.kind in ("parameter", "constant", "domain_axis", "eigenvalue", "field") and d.type_name not in _TYPES:
            diags.append(Diagnostic("error", "PMO007", f"unknown PMO type '{d.type_name}' for '{d.name}'", d.span))
    for d in doc.decls:
        if d.kind == "field":
            for arg in d.args:
                if arg not in domains:
                    diags.append(Diagnostic("error", "PMO008", f"field '{d.name}' references undeclared domain '{arg}'", d.span))
    return tuple(diags)


# --------------------------------------------------------------------------- Renderer
def _render_pmo_expr(e: PmoExpr) -> str:
    if e.kind == "number":
        return str(e.value)
    if e.kind == "string":
        return f'"{e.value}"'
    if e.kind == "ident":
        return str(e.value)
    if e.kind == "unary":
        return f"{e.value[0]}{_render_pmo_expr(e.value[1])}"
    if e.kind == "binary":
        op, a, b = e.value
        return f"({_render_pmo_expr(a)} {op} {_render_pmo_expr(b)})"
    if e.kind == "tuple":
        return "(" + ", ".join(_render_pmo_expr(x) for x in e.value) + ")"
    if e.kind == "call":
        name, args = e.value
        rendered = [f"{a[0]}={_render_pmo_expr(a[1])}" if isinstance(a, tuple) else _render_pmo_expr(a) for a in args]
        return f"{name}(" + ", ".join(rendered) + ")"
    if e.kind == "if":
        c, t_e, f_e = e.value
        return f"if {_render_pmo_expr(c)} then {_render_pmo_expr(t_e)} else {_render_pmo_expr(f_e)}"
    return ""


def render(doc: PmoDocument) -> str:
    head = f'model {doc.name} "{doc.doc}"' if doc.doc else f"model {doc.name}"
    out = [head]
    for d in doc.decls:
        note = f' "{d.doc}"' if d.doc else ""
        if d.kind in ("parameter", "constant"):
            val = f" = {_render_pmo_expr(d.args[0])}" if d.args else ""
            out.append(f"  {d.kind} {d.type_name} {d.name}{val}{note};")
        elif d.kind == "domain_axis":
            nargs = ", ".join(f"{k}={_render_pmo_expr(v)}" for k, v in d.args)
            out.append(f"  domain {d.type_name} {d.name}({nargs}){note};")
        elif d.kind == "domain_geom":
            out.append(f"  domain geometry {d.name} = {_render_pmo_expr(d.args[0])}{note};")
        elif d.kind == "eigenvalue":
            out.append(f"  eigenvalue {d.type_name} {d.name}{note};")
        elif d.kind == "field":
            out.append(f"  field {d.type_name} {d.name}({', '.join(d.args)}){note};")
    for sec in _SECTIONS:
        sec_eqs = [eq for eq in doc.equations if eq.section == sec]
        if sec_eqs:
            out.append(sec)
            for eq in sec_eqs:
                pfx = f"{eq.selector}: " if eq.selector else ""
                out.append(f"  {pfx}{_render_pmo_expr(eq.lhs)} {eq.op} {_render_pmo_expr(eq.rhs)};")
    out.append(f"end {doc.end_name or doc.name};")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- IR Lowering / Emission
def to_ir(doc: PmoDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    params: list[IrParameter] = []
    env: dict[str, float] = {}
    axis_limits: list[tuple[float, float]] = []
    end_time: float | None = None
    study_kind = "stationary"

    for d in doc.decls:
        if d.kind in ("parameter", "constant"):
            if d.args and d.args[0].kind == "number":
                v = float(d.args[0].value)
                env[d.name] = v
                params.append(IrParameter(d.name, v))
            elif d.args:
                params.append(IrParameter(d.name, _render_pmo_expr(d.args[0])))
        elif d.kind == "domain_axis":
            kv = {k: (float(v.value) if v.kind == "number" else env.get(str(v.value))) for k, v in d.args}
            a, b = kv.get("start"), kv.get("end")
            if d.name == "t" and b is not None:
                study_kind = "transient"
                end_time = b
            elif a is not None and b is not None:
                axis_limits.append((a, b))
        elif d.kind == "domain_geom":
            unsupported.append(f"STEP geometry transclusion '{d.name}'")
        elif d.kind == "eigenvalue":
            study_kind = "eigen"

    grid = (IrStructuredGrid(dim=len(axis_limits), limits=tuple(axis_limits),
                             divisions=((4,),) * len(axis_limits))
            if len(axis_limits) in (2, 3) else None)
    ir_eqs: list[IrEquation] = []
    bcs: list[IrBoundaryCondition] = []
    bc_i = 1
    for eq in doc.equations:
        lhs_s, rhs_s = _render_pmo_expr(eq.lhs), _render_pmo_expr(eq.rhs)
        if eq.section.startswith("boundary "):
            bcs.append(IrBoundaryCondition(id=bc_i, name=eq.selector or f"BC {bc_i}",
                                           targets=(eq.selector,) if eq.selector else (),
                                           kind="generic", values={lhs_s: rhs_s}))
            bc_i += 1
        else:
            ir_eqs.append(IrEquation(name=eq.section, lhs=lhs_s, rhs=rhs_s,
                                     kind="initial" if "initial" in eq.section else "pde"))

    model = CanonicalModel(title=doc.name or "Model", source_language="pmo", parameters=params,
                           structured_grid=grid, boundary_conditions=bcs, equations=ir_eqs,
                           study=IrStudy(kind=study_kind, physics=("pde",), end_time=end_time))
    return model, tuple(unsupported)


def _condition(when: str, sel: str, lhs: str, rhs: Any, params: set[str], span: Span) -> PmoEquation:
    """A boundary or initial condition of the IR.  A known value for one unknown, its value at a place or one of its slopes
    is assigned with := in an algorithm section; anything else relates unknowns and stays an equation with =."""
    def known(text) -> bool:
        return set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", str(text))) <= params | _KNOWN_NAMES

    def assigned() -> tuple[str, Any] | None:
        """(target, value), with the known factors of the target divided out: 2*pder(u, x) = q gives q/2."""
        diags: list[Diagnostic] = []
        parser = _PmoParser(tokenize(lhs)[0], diags)
        e, value = parser.parse_expr(), rhs
        if diags or parser.cur().kind != "EOF" or not known(rhs):
            return None
        while e.kind in ("unary", "binary"):
            if e.kind == "unary":
                sign, e = e.value
                value = f"-({value})" if sign == "-" else value
                continue
            op, a, b = e.value
            if op == "*" and known(_render_pmo_expr(b)):
                a, b = b, a
            if op == "*" and known(_render_pmo_expr(a)):
                e, value = b, f"({value})/({_render_pmo_expr(a)})"
            elif op == "/" and known(_render_pmo_expr(b)):
                e, value = a, f"({value})*({_render_pmo_expr(b)})"
            else:
                return None
        name = e.value if e.kind == "ident" else e.value[0] if e.kind == "call" else "integral"
        return None if known(name) or name == "integral" else (_render_pmo_expr(e), value)

    found = assigned()
    target, value = found or (lhs, rhs)
    return PmoEquation(f"{when} {'algorithm' if found else 'equation'}", sel, PmoExpr("ident", target, span),
                       PmoExpr("number" if isinstance(value, (int, float)) else "ident", value, span), span, ":=" if found else "=")


def from_ir(ir: CanonicalModel) -> tuple[PmoDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    mname = re.sub(r"\W+", "_", ir.title).strip("_") or "ElmerModel"
    if not mname[0].isalpha():
        mname = "M_" + mname
    decls: list[PmoDecl] = []
    for p in ir.parameters:
        expr = PmoExpr("number", p.value, dummy) if isinstance(p.value, (int, float)) else PmoExpr("ident", str(p.value), dummy)
        decls.append(PmoDecl("parameter", "Real", p.name, (expr,), "", dummy))
    coords = ("x", "y", "z")[: (ir.structured_grid.dim if ir.structured_grid else 2)]
    if ir.structured_grid:
        for ax, lim in zip(coords, ir.structured_grid.limits):
            decls.append(PmoDecl("domain_axis", "Real", ax,
                                 (("start", PmoExpr("number", lim[0], dummy)), ("end", PmoExpr("number", lim[-1], dummy))), "", dummy))
    else:
        for ax in coords:
            decls.append(PmoDecl("domain_axis", "Real", ax,
                                 (("start", PmoExpr("number", 0, dummy)), ("end", PmoExpr("number", 1, dummy))), "", dummy))
        if ir.mesh is not None:
            unsupported.append("Unstructured mesh cannot be represented in mesh-free .pmo; defaulted to unit box domain")
    decls.append(PmoDecl("field", "Real", "u", coords, "", dummy))
    eqs: list[PmoEquation] = []
    params = {p.name for p in ir.parameters}
    for eq in ir.equations:
        if eq.kind == "initial":
            eqs.append(_condition("initial", "", eq.lhs, eq.rhs, params, dummy))
        else:
            eqs.append(PmoEquation("equation", "", PmoExpr("ident", eq.lhs, dummy), PmoExpr("ident", eq.rhs, dummy), dummy))
    if not eqs:
        eqs.append(PmoEquation("equation", "", PmoExpr("call", ("pder", (PmoExpr("ident", "u", dummy), PmoExpr("ident", coords[0], dummy), PmoExpr("number", 2, dummy))), dummy), PmoExpr("number", 0, dummy), dummy))
    for bc in ir.boundary_conditions:
        sel = str(bc.targets[0]) if bc.targets and str(bc.targets[0]).startswith(("at(", "on(")) else f"at({coords[0]}=0)"
        for k, v in bc.values.items():
            eqs.append(_condition("boundary", sel, k, v, params, dummy))
    return PmoDocument(mname, mname, ir.title, tuple(decls), tuple(eqs), dummy), tuple(unsupported)


class PmoDriver:
    name = "pmo"
    aliases = ("pdae", "pde-modelica")
    extensions = (".pmo",)
    grammar_file = "pmo.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[PmoDocument]:
        return parse(text, source, validate=validate)

    def validate(self, ast: PmoDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_ast(ast, source)

    def render(self, ast: PmoDocument) -> str:
        return render(ast)

    def to_ir(self, ast: PmoDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[PmoDocument, tuple[str, ...]]:
        return from_ir(ir)
