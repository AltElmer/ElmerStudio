"""Canonical lexers, parsers, validators, renderers, and IR bridges for Gmsh `.geo` and `.msh` (ASCII v2.2/v4.1).

Grammar specifications:
  - `docs/modules/reference/examples/grammars/gmsh_geo.ebnf`
  - `docs/modules/reference/examples/grammars/gmsh_msh.ebnf`
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrMesh, IrParameter, IrStructuredGrid

# Gmsh element type -> (canonical kind, node count, dimension)
GMSH_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    1: ("line2", 2, 1),
    2: ("tri3", 3, 2),
    3: ("quad4", 4, 2),
    4: ("tet4", 4, 3),
    5: ("hex8", 8, 3),
    6: ("wedge6", 6, 3),
    7: ("pyr5", 5, 3),
    8: ("line3", 3, 1),
    9: ("tri6", 6, 2),
    10: ("quad9", 9, 2),
    11: ("tet10", 10, 3),
    12: ("hex27", 27, 3),
    15: ("point1", 1, 0),
    16: ("quad8", 8, 2),
    17: ("hex20", 20, 3),
    18: ("wedge15", 15, 3),
    19: ("pyr13", 13, 3),
}
KIND_TO_GMSH_TYPE: dict[str, int] = {k: code for code, (k, _, _) in GMSH_TYPE_INFO.items()}

_ENTITY_SINGLE_WORDS = frozenset({
    "point", "line", "circle", "ellipse", "spline", "bspline",
    "surface", "volume", "rectangle", "box", "cylinder", "sphere", "disk", "cone", "torus",
})
_ENTITY_TWO_WORDS = frozenset({"plane surface", "curve loop", "line loop", "surface loop"})
_BOOLEAN_OPS = frozenset({"booleanunion", "booleandifference", "booleanintersection", "booleanfragments"})
_PHYS_KINDS = frozenset({"point", "curve", "line", "surface", "volume"})

_GEO_NUM_RE = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_GEO_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


# ===========================================================================
# 1. Gmsh .geo
# ===========================================================================
@dataclass(frozen=True)
class GeoExpr:
    kind: str                       # "number" | "string" | "ident" | "unary" | "binary" | "call" | "index" | "list"
    value: Any
    span: Span


@dataclass(frozen=True)
class GeoStmt:
    kind: str                       # "set_factory" | "include" | "entity" | "physical" | "transfinite" | "recombine" | "boolean" | "extrude" | "field" | "assign" | "call" | "for" | "if"
    head: str
    tag: GeoExpr | None
    args: tuple[Any, ...]
    body: tuple[GeoStmt, ...]
    span: Span


@dataclass(frozen=True)
class GeoDocument:
    statements: tuple[GeoStmt, ...]
    span: Span


def tokenize_geo(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    diags: list[Diagnostic] = []
    trivia: list[Token] = []
    n = len(text)
    i = 0

    def emit(kind: str, val: str, start: int, end: int) -> None:
        nonlocal trivia
        toks.append(Token(kind, val, idx.span(start, end), tuple(trivia)))
        trivia = []

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            if j == -1:
                j = n
            trivia.append(Token("COMMENT", text[i:j], idx.span(i, j)))
            i = j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j == -1:
                sp = idx.span(i, n)
                diags.append(Diagnostic("error", "GEO001", "unterminated block comment '/*'", sp, hint="close with '*/'"))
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
                diags.append(Diagnostic("error", "GEO002", "unterminated string literal", sp, hint='close with \'"\''))
                emit("STRING", text[i:j], i, j)
                i = j
                continue
            emit("STRING", text[i:j + 1], i, j + 1)
            i = j + 1
            continue
        m_num = _GEO_NUM_RE.match(text[i:])
        if m_num and (ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit())):
            end = i + m_num.end()
            emit("NUMBER", text[i:end], i, end)
            i = end
            continue
        m_id = _GEO_ID_RE.match(text[i:])
        if m_id:
            end = i + m_id.end()
            emit("IDENT", text[i:end], i, end)
            i = end
            continue
        two = text[i:i + 2]
        if two in ("==", "!=", "<=", ">=", "&&", "||", "+=", "-="):
            emit("OP", two, i, i + 2)
            i += 2
            continue
        if ch in "+-*/^<>!=%":
            emit("OP", ch, i, i + 1)
            i += 1
            continue
        if ch in "(){}[],;:.":
            kind = {
                "(": "LPAREN", ")": "RPAREN", "{": "LBRACE", "}": "RBRACE",
                "[": "LBRACK", "]": "RBRACK", ",": "COMMA", ";": "SEMI",
                ":": "COLON", ".": "DOT",
            }[ch]
            emit(kind, ch, i, i + 1)
            i += 1
            continue
        sp = idx.span(i, i + 1)
        diags.append(Diagnostic("error", "GEO007", f"unexpected character {ch!r}", sp))
        i += 1

    toks.append(Token("EOF", "", idx.span(n, n), tuple(trivia)))
    return tuple(toks), tuple(diags)


_PREC = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 3, ">": 3, "<=": 3, ">=": 3, "+": 4, "-": 4, "*": 5, "/": 5, "%": 5, "^": 6}


class _GeoParser:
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
        if text is not None and tok.text.lower() != text.lower():
            return None
        self.i += 1
        return tok

    def expect_semi(self, ctx: str, anchor: Span) -> Span:
        tok = self.eat("SEMI")
        if tok is not None:
            return tok.span
        self.diags.append(Diagnostic("error", "GEO003", f"missing ';' after {ctx}", self.cur().span, hint="terminate statement with ';'"))
        return anchor

    def sync(self) -> None:
        while self.cur().kind not in ("EOF", "SEMI", "RBRACE"):
            self.i += 1
        if self.cur().kind == "SEMI":
            self.i += 1

    # -------------------------------------------------------------- expressions (Pratt)
    def parse_expr(self, min_prec: int = 1) -> GeoExpr:
        left = self._parse_unary()
        while self.cur().kind == "OP" and self.cur().text in _PREC and _PREC[self.cur().text] >= min_prec:
            op = self.cur()
            self.i += 1
            prec = _PREC[op.text]
            nxt_prec = prec if op.text == "^" else prec + 1
            right = self.parse_expr(nxt_prec)
            left = GeoExpr("binary", (op.text, left, right), left.span.merge(right.span))
        return left

    def _parse_unary(self) -> GeoExpr:
        if self.cur().kind == "OP" and self.cur().text in ("+", "-", "!"):
            op = self.cur()
            self.i += 1
            sub = self._parse_unary()
            return GeoExpr("unary", (op.text, sub), op.span.merge(sub.span))
        return self._parse_primary()

    def _parse_dotted_ident(self) -> tuple[str, Span]:
        tok = self.cur()
        self.i += 1
        parts = [tok.text]
        sp = tok.span
        while self.cur().kind == "DOT" and self.peek().kind == "IDENT":
            self.i += 1
            nxt = self.cur()
            self.i += 1
            parts.append(nxt.text)
            sp = sp.merge(nxt.span)
        return ".".join(parts), sp

    def _parse_list_expr(self) -> GeoExpr:
        lb = self.cur()
        self.i += 1
        items: list[GeoExpr] = []
        while self.cur().kind not in ("RBRACE", "EOF"):
            items.append(self.parse_expr())
            if self.cur().kind == "COLON":
                # range syntax a:b[:c]
                self.i += 1
                items.append(self.parse_expr())
                if self.cur().kind == "COLON":
                    self.i += 1
                    items.append(self.parse_expr())
                break
            if not self.eat("COMMA"):
                break
        rb = self.eat("RBRACE")
        if rb is None:
            self.diags.append(Diagnostic("error", "GEO004", "unclosed '{' in list expression", lb.span))
            end_sp = self.cur().span
        else:
            end_sp = rb.span
        return GeoExpr("list", tuple(items), lb.span.merge(end_sp))

    def _parse_primary(self) -> GeoExpr:
        tok = self.cur()
        if tok.kind == "NUMBER":
            self.i += 1
            val = int(tok.text) if tok.text.isdigit() else float(tok.text)
            return GeoExpr("number", val, tok.span)
        if tok.kind == "STRING":
            self.i += 1
            return GeoExpr("string", tok.text[1:-1], tok.span)
        if tok.kind == "LBRACE":
            return self._parse_list_expr()
        if tok.kind == "LPAREN":
            self.i += 1
            inner = self.parse_expr()
            rp = self.eat("RPAREN")
            if rp is None:
                self.diags.append(Diagnostic("error", "GEO004", "unclosed '(' in expression", tok.span))
            return GeoExpr(inner.kind, inner.value, tok.span.merge(rp.span if rp else inner.span))
        if tok.kind == "IDENT":
            name, sp = self._parse_dotted_ident()
            node = GeoExpr("ident", name, sp)
            while self.cur().kind in ("LPAREN", "LBRACK"):
                if self.cur().kind == "LPAREN":
                    lp = self.cur()
                    self.i += 1
                    args: list[GeoExpr] = []
                    while self.cur().kind not in ("RPAREN", "EOF"):
                        args.append(self.parse_expr())
                        if not self.eat("COMMA"):
                            break
                    rp = self.eat("RPAREN")
                    if rp is None:
                        self.diags.append(Diagnostic("error", "GEO004", f"unclosed '(' in call to '{name}'", lp.span))
                    node = GeoExpr("call", (name, tuple(args)), sp.merge(rp.span if rp else self.cur().span))
                else:
                    lb = self.cur()
                    self.i += 1
                    idx_e = self.parse_expr()
                    rb = self.eat("RBRACK")
                    if rb is None:
                        self.diags.append(Diagnostic("error", "GEO004", f"unclosed '[' indexing '{name}'", lb.span))
                    node = GeoExpr("index", (node, idx_e), sp.merge(rb.span if rb else self.cur().span))
            return node
        self.diags.append(Diagnostic("error", "GEO007", f"expected expression, got {tok.kind} ({tok.text!r})", tok.span))
        if tok.kind != "EOF":
            self.i += 1
        return GeoExpr("ident", "", tok.span)

    # -------------------------------------------------------------- statements
    def parse_block(self, stop_words: frozenset[str] = frozenset()) -> tuple[GeoStmt, ...]:
        stmts: list[GeoStmt] = []
        while self.cur().kind != "EOF":
            if self.cur().kind == "IDENT" and self.cur().text.lower() in stop_words:
                break
            st = self.parse_stmt()
            if st is not None:
                stmts.append(st)
        return tuple(stmts)

    def _skip_brace_block(self) -> tuple[str, Span]:
        lb = self.cur()
        if lb.kind != "LBRACE":
            return "", lb.span
        self.i += 1
        depth = 1
        parts: list[str] = []
        end = lb.span
        while self.cur().kind != "EOF" and depth > 0:
            t = self.cur()
            self.i += 1
            if t.kind == "LBRACE":
                depth += 1
                parts.append("{")
            elif t.kind == "RBRACE":
                depth -= 1
                end = t.span
                if depth > 0:
                    parts.append("}")
            else:
                parts.append(t.text)
        if depth > 0:
            self.diags.append(Diagnostic("error", "GEO004", "unclosed '{' block", lb.span))
        return " ".join(parts), lb.span.merge(end)

    def parse_stmt(self) -> GeoStmt | None:
        tok = self.cur()
        if tok.kind == "SEMI":
            self.i += 1
            return None
        if tok.kind != "IDENT":
            self.diags.append(Diagnostic("error", "GEO007", f"unexpected token {tok.text!r} at start of statement", tok.span))
            self.sync()
            return None

        low = tok.text.lower()

        if low == "setfactory":
            self.i += 1
            self.eat("LPAREN")
            arg = self.parse_expr()
            self.eat("RPAREN")
            end = self.expect_semi("SetFactory", tok.span)
            return GeoStmt("set_factory", "SetFactory", None, (arg,), (), tok.span.merge(end))

        if low == "include":
            self.i += 1
            arg = self.parse_expr()
            end = self.expect_semi("Include", tok.span)
            return GeoStmt("include", "Include", None, (arg,), (), tok.span.merge(end))

        if low == "for":
            self.i += 1
            var = self.eat("IDENT")
            self.eat("IDENT", "in")
            rng = self._parse_list_expr() if self.cur().kind == "LBRACE" else self.parse_expr()
            body = self.parse_block(frozenset({"endfor"}))
            ef = self.eat("IDENT", "endfor")
            if ef is None:
                self.diags.append(Diagnostic("error", "GEO004", "unclosed 'For' loop (missing 'EndFor')", tok.span))
            return GeoStmt("for", "For", None, (var.text if var else "", rng), body, tok.span.merge(ef.span if ef else self.cur().span))

        if low == "if":
            self.i += 1
            cond = self.parse_expr()
            body = self.parse_block(frozenset({"elseif", "else", "endif"}))
            branches: list[Any] = [(cond, body)]
            while self.cur().kind == "IDENT" and self.cur().text.lower() == "elseif":
                self.i += 1
                ec = self.parse_expr()
                eb = self.parse_block(frozenset({"elseif", "else", "endif"}))
                branches.append((ec, eb))
            if self.cur().kind == "IDENT" and self.cur().text.lower() == "else":
                self.i += 1
                eb = self.parse_block(frozenset({"endif"}))
                branches.append((None, eb))
            ei = self.eat("IDENT", "endif")
            if ei is None:
                self.diags.append(Diagnostic("error", "GEO004", "unclosed 'If' block (missing 'EndIf')", tok.span))
            return GeoStmt("if", "If", None, tuple(branches), body, tok.span.merge(ei.span if ei else self.cur().span))

        if low in ("endfor", "endif", "else", "elseif"):
            self.diags.append(Diagnostic("error", "GEO004", f"unexpected '{tok.text}' without matching opener", tok.span))
            self.i += 1
            return None

        if low == "physical":
            self.i += 1
            kind_tok = self.eat("IDENT")
            pkind = kind_tok.text if kind_tok else ""
            if pkind.lower() not in _PHYS_KINDS:
                self.diags.append(Diagnostic("error", "GEO007", f"unknown Physical entity kind '{pkind}'", tok.span))
            self.eat("LPAREN")
            tag_args: list[GeoExpr] = []
            while self.cur().kind not in ("RPAREN", "EOF"):
                tag_args.append(self.parse_expr())
                if not self.eat("COMMA"):
                    break
            self.eat("RPAREN")
            self.eat("OP", "=")
            ents = self.parse_expr()
            end = self.expect_semi(f"Physical {pkind}", tok.span)
            return GeoStmt("physical", f"Physical {pkind}", tag_args[0] if tag_args else None, (tuple(tag_args), ents), (), tok.span.merge(end))

        if low == "transfinite":
            self.i += 1
            pkind = (self.eat("IDENT") or tok).text
            target = self.parse_expr()
            extra: list[Any] = [target]
            if self.eat("OP", "="):
                extra.append(self.parse_expr())
                if self.eat("IDENT", "using"):
                    meth = self.eat("IDENT")
                    extra.append(meth.text if meth else "")
                    if self.cur().kind not in ("SEMI", "EOF"):
                        extra.append(self.parse_expr())
            end = self.expect_semi("Transfinite", tok.span)
            return GeoStmt("transfinite", f"Transfinite {pkind}", None, tuple(extra), (), tok.span.merge(end))

        if low == "recombine":
            self.i += 1
            pkind = (self.eat("IDENT") or tok).text
            target = self.parse_expr()
            end = self.expect_semi("Recombine", tok.span)
            return GeoStmt("recombine", f"Recombine {pkind}", None, (target,), (), tok.span.merge(end))

        if low in _BOOLEAN_OPS:
            self.i += 1
            tag = None
            if self.eat("LPAREN"):
                tag = self.parse_expr()
                self.eat("RPAREN")
                self.eat("OP", "=")
            b1, _ = self._skip_brace_block()
            b2, _ = self._skip_brace_block()
            end = self.expect_semi(tok.text, tok.span)
            return GeoStmt("boolean", tok.text, tag, (b1, b2), (), tok.span.merge(end))

        if low == "extrude":
            self.i += 1
            vec = self.parse_expr()
            blk, _ = self._skip_brace_block()
            end = self.expect_semi("Extrude", tok.span)
            return GeoStmt("extrude", "Extrude", None, (vec, blk), (), tok.span.merge(end))

        # Two-word entity: Plane Surface / Curve Loop / Line Loop / Surface Loop
        if self.peek().kind == "IDENT" and f"{low} {self.peek().text.lower()}" in _ENTITY_TWO_WORDS:
            w2 = self.peek().text
            head = f"{tok.text} {w2}"
            self.i += 2
            self.eat("LPAREN")
            tag = self.parse_expr()
            self.eat("RPAREN")
            self.eat("OP", "=")
            rhs = self.parse_expr()
            end = self.expect_semi(head, tok.span)
            return GeoStmt("entity", head, tag, (rhs,), (), tok.span.merge(end))

        # Single-word entity: Point(1) = {...};
        if low in _ENTITY_SINGLE_WORDS and self.peek().kind == "LPAREN":
            self.i += 1
            self.eat("LPAREN")
            tag = self.parse_expr()
            self.eat("RPAREN")
            self.eat("OP", "=")
            rhs = self.parse_expr()
            end = self.expect_semi(tok.text, tok.span)
            return GeoStmt("entity", tok.text, tag, (rhs,), (), tok.span.merge(end))

        # Field[1] = Box; or Field[1].VIn = 0.1;
        if low == "field" and self.peek().kind == "LBRACK":
            self.i += 1
            self.eat("LBRACK")
            fid = self.parse_expr()
            self.eat("RBRACK")
            attr = ""
            if self.eat("DOT"):
                a = self.eat("IDENT")
                attr = a.text if a else ""
            self.eat("OP", "=")
            val = self.parse_expr()
            end = self.expect_semi("Field", tok.span)
            return GeoStmt("field", f"Field.{attr}" if attr else "Field", fid, (val,), (), tok.span.merge(end))

        # Variable assignment or function call
        name, sp = self._parse_dotted_ident()
        idx_expr = None
        if self.eat("LBRACK"):
            idx_expr = self.parse_expr()
            self.eat("RBRACK")
        if self.cur().kind == "OP" and self.cur().text in ("=", "+=", "-="):
            op = self.cur().text
            self.i += 1
            rhs = self.parse_expr()
            end = self.expect_semi(f"assignment '{name}'", sp)
            return GeoStmt("assign", name, idx_expr, (op, rhs), (), sp.merge(end))
        if self.eat("LPAREN"):
            cargs: list[GeoExpr] = []
            while self.cur().kind not in ("RPAREN", "EOF"):
                cargs.append(self.parse_expr())
                if not self.eat("COMMA"):
                    break
            self.eat("RPAREN")
            end = self.expect_semi(f"call '{name}'", sp)
            return GeoStmt("call", name, None, tuple(cargs), (), sp.merge(end))

        self.diags.append(Diagnostic("error", "GEO007", f"unexpected token {self.cur().text!r} after '{name}'", self.cur().span))
        self.sync()
        return None


def parse_geo(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[GeoDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize_geo(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    parser = _GeoParser(tokens, diags)
    stmts = parser.parse_block()
    doc = GeoDocument(statements=stmts, span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_geo(doc, source))
    return ParseResult(language="gmsh_geo", ast=doc, tokens=tokens, diagnostics=tuple(diags))


def _const_int(expr: GeoExpr | None) -> int | None:
    if expr is None:
        return None
    if expr.kind == "number" and isinstance(expr.value, int):
        return expr.value
    if expr.kind == "unary" and expr.value[0] == "-" and expr.value[1].kind == "number" and isinstance(expr.value[1].value, int):
        return -expr.value[1].value
    return None


def validate_geo(doc: GeoDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    defined: dict[str, dict[int, Span]] = {"point": {}, "curve": {}, "loop": {}, "surface": {}, "sloop": {}, "volume": {}}
    bucket_of = {
        "point": "point", "line": "curve", "circle": "curve", "ellipse": "curve", "spline": "curve", "bspline": "curve",
        "curve loop": "loop", "line loop": "loop", "plane surface": "surface", "surface": "surface", "rectangle": "surface",
        "disk": "surface", "surface loop": "sloop", "volume": "volume", "box": "volume", "cylinder": "volume", "sphere": "volume",
    }
    for st in doc.statements:
        if st.kind != "entity":
            continue
        b = bucket_of.get(st.head.lower())
        tid = _const_int(st.tag)
        if b and tid is not None:
            if tid in defined[b]:
                diags.append(Diagnostic("error", "GEO005", f"duplicate {st.head} tag {tid} (first defined at line {defined[b][tid].line})", st.span))
            else:
                defined[b][tid] = st.span
        # Reference check for Line -> Points, Curve Loop -> Curves, Plane Surface -> Loops
        rhs = st.args[0] if st.args else None
        if isinstance(rhs, GeoExpr) and rhs.kind == "list":
            hl = st.head.lower()
            if hl == "line":
                for item in rhs.value:
                    rid = _const_int(item)
                    if rid is not None and abs(rid) not in defined["point"]:
                        diags.append(Diagnostic("error", "GEO006", f"Line({tid}) references undefined Point {rid}", item.span))
            elif hl in ("curve loop", "line loop"):
                for item in rhs.value:
                    rid = _const_int(item)
                    if rid is not None and abs(rid) not in defined["curve"]:
                        diags.append(Diagnostic("error", "GEO006", f"{st.head}({tid}) references undefined curve {abs(rid)}", item.span))
            elif hl == "plane surface":
                for item in rhs.value:
                    rid = _const_int(item)
                    if rid is not None and abs(rid) not in defined["loop"]:
                        diags.append(Diagnostic("error", "GEO006", f"Plane Surface({tid}) references undefined loop {abs(rid)}", item.span))
    return tuple(diags)


def _render_geo_expr(e: GeoExpr) -> str:
    if e.kind == "number":
        return str(e.value)
    if e.kind == "string":
        return f'"{e.value}"'
    if e.kind == "ident":
        return str(e.value)
    if e.kind == "unary":
        return f"{e.value[0]}{_render_geo_expr(e.value[1])}"
    if e.kind == "binary":
        op, a, b = e.value
        return f"{_render_geo_expr(a)} {op} {_render_geo_expr(b)}"
    if e.kind == "call":
        name, args = e.value
        return f"{name}(" + ", ".join(_render_geo_expr(a) for a in args) + ")"
    if e.kind == "index":
        arr, idx_e = e.value
        return f"{_render_geo_expr(arr)}[{_render_geo_expr(idx_e)}]"
    if e.kind == "list":
        return "{" + ", ".join(_render_geo_expr(x) for x in e.value) + "}"
    return ""


def render_geo(doc: GeoDocument, indent: str = "") -> str:
    out: list[str] = []
    for st in doc.statements:
        if st.kind == "set_factory":
            out.append(f"{indent}SetFactory({_render_geo_expr(st.args[0])});")
        elif st.kind == "include":
            out.append(f"{indent}Include {_render_geo_expr(st.args[0])};")
        elif st.kind == "entity":
            out.append(f"{indent}{st.head}({_render_geo_expr(st.tag)}) = {_render_geo_expr(st.args[0])};")
        elif st.kind == "physical":
            targs, ents = st.args
            t_str = ", ".join(_render_geo_expr(a) for a in targs)
            out.append(f"{indent}{st.head}({t_str}) = {_render_geo_expr(ents)};")
        elif st.kind == "transfinite":
            line = f"{indent}{st.head} {_render_geo_expr(st.args[0])}"
            if len(st.args) >= 2:
                line += f" = {_render_geo_expr(st.args[1])}"
            if len(st.args) >= 4:
                line += f" Using {st.args[2]} {_render_geo_expr(st.args[3])}"
            out.append(line + ";")
        elif st.kind == "recombine":
            out.append(f"{indent}{st.head} {_render_geo_expr(st.args[0])};")
        elif st.kind == "boolean":
            pfx = f"{st.head}({_render_geo_expr(st.tag)}) = " if st.tag else f"{st.head}"
            out.append(f"{indent}{pfx}{{ {st.args[0]} }}{{ {st.args[1]} }};")
        elif st.kind == "extrude":
            out.append(f"{indent}Extrude {_render_geo_expr(st.args[0])} {{ {st.args[1]} }};")
        elif st.kind == "field":
            attr = st.head.split(".", 1)[1] if "." in st.head else ""
            lhs = f"Field[{_render_geo_expr(st.tag)}].{attr}" if attr else f"Field[{_render_geo_expr(st.tag)}]"
            out.append(f"{indent}{lhs} = {_render_geo_expr(st.args[0])};")
        elif st.kind == "assign":
            op, rhs = st.args
            lhs = f"{st.head}[{_render_geo_expr(st.tag)}]" if st.tag else st.head
            out.append(f"{indent}{lhs} {op} {_render_geo_expr(rhs)};")
        elif st.kind == "call":
            out.append(f"{indent}{st.head}(" + ", ".join(_render_geo_expr(a) for a in st.args) + ");")
        elif st.kind == "for":
            var, rng = st.args
            out.append(f"{indent}For {var} In {_render_geo_expr(rng)}")
            if st.body:
                out.append(render_geo(GeoDocument(st.body, st.span), indent + "  ").rstrip("\n"))
            out.append(f"{indent}EndFor")
        elif st.kind == "if":
            for idx_b, (cond, bstmts) in enumerate(st.args):
                if idx_b == 0:
                    out.append(f"{indent}If ({_render_geo_expr(cond)})")
                elif cond is not None:
                    out.append(f"{indent}ElseIf ({_render_geo_expr(cond)})")
                else:
                    out.append(f"{indent}Else")
                if bstmts:
                    out.append(render_geo(GeoDocument(bstmts, st.span), indent + "  ").rstrip("\n"))
            out.append(f"{indent}EndIf")
    return "\n".join(out) + ("\n" if out else "")


def _eval_simple(e: GeoExpr, env: dict[str, float]) -> float | None:
    if e.kind == "number":
        return float(e.value)
    if e.kind == "ident":
        return env.get(str(e.value))
    if e.kind == "unary":
        v = _eval_simple(e.value[1], env)
        if v is None:
            return None
        return -v if e.value[0] == "-" else v
    if e.kind == "binary":
        op, a, b = e.value
        va, vb = _eval_simple(a, env), _eval_simple(b, env)
        if va is None or vb is None:
            return None
        if op == "+":
            return va + vb
        if op == "-":
            return va - vb
        if op == "*":
            return va * vb
        if op == "/" and vb != 0:
            return va / vb
        if op == "^":
            return va ** vb
    return None


def geo_to_ir(doc: GeoDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    env: dict[str, float] = {}
    params: list[IrParameter] = []
    xs: set[float] = set()
    ys: set[float] = set()
    zs: set[float] = set()
    shape = "quad"

    for st in doc.statements:
        if st.kind == "assign" and st.args[0] == "=":
            v = _eval_simple(st.args[1], env)
            if v is not None:
                env[st.head] = v
                params.append(IrParameter(st.head, v))
            else:
                params.append(IrParameter(st.head, _render_geo_expr(st.args[1])))
        elif st.kind == "entity":
            hl = st.head.lower()
            vals = st.args[0].value if isinstance(st.args[0], GeoExpr) and st.args[0].kind == "list" else ()
            nums = [_eval_simple(x, env) for x in vals]
            if hl == "point" and len(nums) >= 3 and all(x is not None for x in nums[:3]):
                xs.add(nums[0]); ys.add(nums[1]); zs.add(nums[2])
            elif hl == "rectangle" and len(nums) >= 5 and all(x is not None for x in nums[:5]):
                x0, y0, z0, dx, dy = nums[:5]
                xs.update([x0, x0 + dx]); ys.update([y0, y0 + dy]); zs.add(z0)
            elif hl == "box" and len(nums) >= 6 and all(x is not None for x in nums[:6]):
                x0, y0, z0, dx, dy, dz = nums[:6]
                xs.update([x0, x0 + dx]); ys.update([y0, y0 + dy]); zs.update([z0, z0 + dz])
            elif hl not in ("line", "curve loop", "line loop", "plane surface", "surface", "surface loop", "volume"):
                unsupported.append(f"Gmsh entity '{st.head}' cannot be represented as an axis-aligned structured grid")
        elif st.kind in ("boolean", "extrude", "for", "if", "field"):
            unsupported.append(f"Gmsh procedural construct '{st.head}'")
        elif st.kind == "recombine":
            shape = "quad"

    grid: IrStructuredGrid | None = None
    sx, sy, sz = sorted(xs), sorted(ys), sorted(zs)
    if len(sx) >= 2 and len(sy) >= 2:
        if len(sz) >= 2:
            grid = IrStructuredGrid(dim=3, limits=(tuple(sx), tuple(sy), tuple(sz)),
                                    divisions=((4,) * (len(sx) - 1), (4,) * (len(sy) - 1), (4,) * (len(sz) - 1)),
                                    element_type=shape)
        else:
            grid = IrStructuredGrid(dim=2, limits=(tuple(sx), tuple(sy)),
                                    divisions=((4,) * (len(sx) - 1), (4,) * (len(sy) - 1)),
                                    element_type=shape)
    return CanonicalModel(source_language="gmsh_geo", parameters=params, structured_grid=grid), tuple(unsupported)


def geo_from_ir(ir: CanonicalModel) -> tuple[GeoDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    stmts: list[GeoStmt] = [GeoStmt("set_factory", "SetFactory", None, (GeoExpr("string", "OpenCASCADE", dummy),), (), dummy)]
    for p in ir.parameters:
        expr = GeoExpr("number", p.value, dummy) if isinstance(p.value, (int, float)) else GeoExpr("ident", str(p.value), dummy)
        stmts.append(GeoStmt("assign", p.name, None, ("=", expr), (), dummy))
    if ir.structured_grid is not None:
        g = ir.structured_grid
        xs, ys = g.limits[0], g.limits[1]
        if g.dim == 2:
            tag = 1
            for iy in range(len(ys) - 1):
                for ix in range(len(xs) - 1):
                    vals = GeoExpr("list", tuple(GeoExpr("number", v, dummy) for v in (xs[ix], ys[iy], 0, xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy])), dummy)
                    stmts.append(GeoStmt("entity", "Rectangle", GeoExpr("number", tag, dummy), (vals,), (), dummy))
                    tag += 1
        else:
            zs = g.limits[2]
            tag = 1
            for iz in range(len(zs) - 1):
                for iy in range(len(ys) - 1):
                    for ix in range(len(xs) - 1):
                        vals = GeoExpr("list", tuple(GeoExpr("number", v, dummy) for v in (xs[ix], ys[iy], zs[iz], xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy], zs[iz + 1] - zs[iz])), dummy)
                        stmts.append(GeoStmt("entity", "Box", GeoExpr("number", tag, dummy), (vals,), (), dummy))
                        tag += 1
    else:
        unsupported.append("Gmsh .geo emission requires structured_grid geometry in IR")
    if ir.materials or ir.boundary_conditions:
        unsupported.append("Material properties and physics BCs are not stored in Gmsh .geo geometry scripts")
    return GeoDocument(statements=tuple(stmts), span=dummy), tuple(unsupported)


class GmshGeoDriver:
    name = "gmsh_geo"
    aliases = ("geo", "gmsh")
    extensions = (".geo",)
    grammar_file = "gmsh_geo.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize_geo(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[GeoDocument]:
        return parse_geo(text, source, validate=validate)

    def validate(self, ast: GeoDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_geo(ast, source)

    def render(self, ast: GeoDocument) -> str:
        return render_geo(ast)

    def to_ir(self, ast: GeoDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return geo_to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[GeoDocument, tuple[str, ...]]:
        return geo_from_ir(ir)


# ===========================================================================
# 2. Gmsh .msh (ASCII v2.2 & v4.1)
# ===========================================================================
@dataclass(frozen=True)
class MshDocument:
    version: str
    file_type: int
    data_size: int
    physical_names: tuple[tuple[int, int, str], ...]         # (dim, tag, name)
    nodes: tuple[tuple[int, float, float, float], ...]       # (id, x, y, z)
    elements: tuple[tuple[int, int, int, tuple[int, ...]], ...]  # (eid, gmsh_type, phys_tag, node_ids)
    span: Span


def tokenize_msh(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    off = 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        s = body.strip()
        if s.startswith("$"):
            kind = "SEC_END" if s.startswith("$End") else "SEC_START"
            toks.append(Token(kind, s, idx.span(off, off + len(body))))
        else:
            n = len(body)
            i = 0
            while i < n:
                if body[i] in " \t":
                    i += 1
                    continue
                if body[i] == '"':
                    j = body.find('"', i + 1)
                    end = n if j == -1 else j + 1
                    toks.append(Token("STRING", body[i:end], idx.span(off + i, off + end)))
                    i = end
                    continue
                j = i
                while j < n and body[j] not in " \t\"":
                    j += 1
                w = body[i:j]
                kind = "INT" if _INT_RE.match(w) else ("NUMBER" if _FLOAT_RE.match(w) else "WORD")
                toks.append(Token(kind, w, idx.span(off + i, off + j)))
                i = j
        if len(raw) > len(body):
            toks.append(Token("NEWLINE", raw[len(body):], idx.span(off + len(body), off + len(raw))))
        off += len(raw)
    toks.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(toks), ()


def parse_msh(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[MshDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize_msh(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    lines = text.splitlines()

    def lspan(lno: int) -> Span:
        s = idx.starts[lno - 1] if 1 <= lno <= len(idx.starts) else 0
        return idx.span(s, s + len(idx.line_text(lno)))

    sections: dict[str, tuple[int, list[tuple[int, str]]]] = {}
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if not s.startswith("$") or s.startswith("$End"):
            diags.append(Diagnostic("error", "MSH001", f"expected '$Section' header, got '{s}'", lspan(i + 1)))
            i += 1
            continue
        sec_name = s[1:]
        start_lno = i + 1
        end_tag = f"$End{sec_name}"
        body_lines: list[tuple[int, str]] = []
        i += 1
        closed = False
        while i < n:
            cur_s = lines[i].strip()
            if cur_s == end_tag:
                closed = True
                i += 1
                break
            if cur_s.startswith("$End"):
                diags.append(Diagnostic("error", "MSH001", f"mismatched section terminator '{cur_s}' for '${sec_name}' (expected '{end_tag}')", lspan(i + 1)))
                closed = True
                i += 1
                break
            body_lines.append((i + 1, cur_s))
            i += 1
        if not closed:
            diags.append(Diagnostic("error", "MSH001", f"unclosed section '${sec_name}' (missing '{end_tag}')", lspan(start_lno)))
        sections[sec_name] = (start_lno, body_lines)

    version, file_type, data_size = "2.2", 0, 8
    if "MeshFormat" not in sections:
        diags.append(Diagnostic("error", "MSH001", "missing required $MeshFormat section", idx.span(0, min(len(text), 20))))
    else:
        flno, flines = sections["MeshFormat"]
        if not flines:
            diags.append(Diagnostic("error", "MSH001", "empty $MeshFormat section", lspan(flno)))
        else:
            p = flines[0][1].split()
            if len(p) != 3 or not _FLOAT_RE.match(p[0]) or not _INT_RE.match(p[1]) or not _INT_RE.match(p[2]):
                diags.append(Diagnostic("error", "MSH001", f"invalid $MeshFormat row '{flines[0][1]}'", lspan(flines[0][0])))
            else:
                version, file_type, data_size = p[0], int(p[1]), int(p[2])
                if file_type != 0:
                    diags.append(Diagnostic("error", "MSH001", "binary MSH files are not supported by ASCII parser", lspan(flines[0][0])))

    phys_names: list[tuple[int, int, str]] = []
    if "PhysicalNames" in sections:
        _, plines = sections["PhysicalNames"]
        if plines and _INT_RE.match(plines[0][1]):
            expected = int(plines[0][1])
            for lno, row in plines[1:]:
                m = re.match(r'^(\d+)\s+(\d+)\s+"([^"]*)"$', row)
                if m:
                    phys_names.append((int(m.group(1)), int(m.group(2)), m.group(3)))
                else:
                    diags.append(Diagnostic("error", "MSH002", f"invalid $PhysicalNames row '{row}'", lspan(lno)))
            if len(phys_names) != expected:
                diags.append(Diagnostic("error", "MSH002", f"$PhysicalNames declared {expected} entries, found {len(phys_names)}", lspan(plines[0][0])))

    is_v4 = version.startswith("4")
    nodes: list[tuple[int, float, float, float]] = []
    if "Nodes" in sections:
        _, nlines = sections["Nodes"]
        if nlines:
            p0 = nlines[0][1].split()
            if not is_v4:
                if len(p0) == 1 and _INT_RE.match(p0[0]):
                    exp_n = int(p0[0])
                    for lno, row in nlines[1:]:
                        ps = row.split()
                        if len(ps) == 4 and _INT_RE.match(ps[0]) and all(_FLOAT_RE.match(x) for x in ps[1:]):
                            nodes.append((int(ps[0]), float(ps[1]), float(ps[2]), float(ps[3])))
                        else:
                            diags.append(Diagnostic("error", "MSH002", f"invalid $Nodes row '{row}'", lspan(lno)))
                    if len(nodes) != exp_n:
                        diags.append(Diagnostic("error", "MSH002", f"$Nodes declared {exp_n} nodes, found {len(nodes)}", lspan(nlines[0][0])))
                else:
                    diags.append(Diagnostic("error", "MSH002", f"invalid $Nodes count '{nlines[0][1]}'", lspan(nlines[0][0])))
            else:
                if len(p0) == 4 and all(_INT_RE.match(x) for x in p0):
                    n_blocks, exp_n = int(p0[0]), int(p0[1])
                    k = 1
                    for _ in range(n_blocks):
                        if k >= len(nlines):
                            break
                        bh = nlines[k][1].split()
                        k += 1
                        if len(bh) != 4 or not all(_INT_RE.match(x) for x in bh):
                            diags.append(Diagnostic("error", "MSH002", f"invalid v4 node block header '{bh}'", lspan(nlines[k - 1][0])))
                            break
                        cnt = int(bh[3])
                        nids = [int(nlines[k + j][1]) for j in range(cnt) if k + j < len(nlines) and _INT_RE.match(nlines[k + j][1])]
                        k += cnt
                        for j, nid in enumerate(nids):
                            if k + j < len(nlines):
                                xyz = nlines[k + j][1].split()
                                if len(xyz) >= 3 and all(_FLOAT_RE.match(x) for x in xyz[:3]):
                                    nodes.append((nid, float(xyz[0]), float(xyz[1]), float(xyz[2])))
                        k += cnt
                    if len(nodes) != exp_n:
                        diags.append(Diagnostic("error", "MSH002", f"$Nodes declared {exp_n} nodes, found {len(nodes)}", lspan(nlines[0][0])))
                else:
                    diags.append(Diagnostic("error", "MSH002", f"invalid v4 $Nodes header '{nlines[0][1]}'", lspan(nlines[0][0])))

    elements: list[tuple[int, int, int, tuple[int, ...]]] = []
    if "Elements" in sections:
        _, elines = sections["Elements"]
        if elines:
            p0 = elines[0][1].split()
            if not is_v4:
                if len(p0) == 1 and _INT_RE.match(p0[0]):
                    exp_e = int(p0[0])
                    for lno, row in elines[1:]:
                        ps = row.split()
                        if len(ps) < 4 or not all(_INT_RE.match(x) for x in ps):
                            diags.append(Diagnostic("error", "MSH003", f"invalid $Elements row '{row}'", lspan(lno)))
                            continue
                        eid, etype, ntags = int(ps[0]), int(ps[1]), int(ps[2])
                        if len(ps) < 3 + ntags:
                            diags.append(Diagnostic("error", "MSH003", f"element {eid} truncated tags", lspan(lno)))
                            continue
                        phys = int(ps[3]) if ntags >= 1 else 1
                        conn = tuple(int(x) for x in ps[3 + ntags:])
                        elements.append((eid, etype, phys, conn))
                    if len(elements) != exp_e:
                        diags.append(Diagnostic("error", "MSH002", f"$Elements declared {exp_e} elements, found {len(elements)}", lspan(elines[0][0])))
                else:
                    diags.append(Diagnostic("error", "MSH002", f"invalid $Elements count '{elines[0][1]}'", lspan(elines[0][0])))
            else:
                if len(p0) == 4 and all(_INT_RE.match(x) for x in p0):
                    n_blocks, exp_e = int(p0[0]), int(p0[1])
                    k = 1
                    for _ in range(n_blocks):
                        if k >= len(elines):
                            break
                        bh = elines[k][1].split()
                        k += 1
                        if len(bh) != 4 or not all(_INT_RE.match(x) for x in bh):
                            break
                        etag, etype, cnt = int(bh[1]), int(bh[2]), int(bh[3])
                        for _j in range(cnt):
                            if k >= len(elines):
                                break
                            ps = elines[k][1].split()
                            k += 1
                            if len(ps) >= 2 and all(_INT_RE.match(x) for x in ps):
                                elements.append((int(ps[0]), etype, etag, tuple(int(x) for x in ps[1:])))
                    if len(elements) != exp_e:
                        diags.append(Diagnostic("error", "MSH002", f"$Elements declared {exp_e} elements, found {len(elements)}", lspan(elines[0][0])))

    doc = MshDocument(version=version, file_type=file_type, data_size=data_size,
                      physical_names=tuple(phys_names), nodes=tuple(nodes),
                      elements=tuple(elements), span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_msh(doc, source))
    return ParseResult(language="gmsh_msh", ast=doc, tokens=tokens, diagnostics=tuple(diags))


def validate_msh(doc: MshDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    node_ids = {n[0] for n in doc.nodes}
    for eid, etype, _phys, conn in doc.elements:
        info = GMSH_TYPE_INFO.get(etype)
        if info is None:
            diags.append(Diagnostic("error", "MSH003", f"element {eid} has unknown Gmsh type {etype}", doc.span))
        elif len(conn) != info[1]:
            diags.append(Diagnostic("error", "MSH003", f"element {eid} (Gmsh type {etype}) has {len(conn)} nodes, expected {info[1]}", doc.span))
        if node_ids:
            missing = [nid for nid in conn if nid not in node_ids]
            if missing:
                diags.append(Diagnostic("error", "MSH004", f"element {eid} references undefined node(s) {missing}", doc.span))
    return tuple(diags)


def render_msh(doc: MshDocument) -> str:
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    if doc.physical_names:
        out += ["$PhysicalNames", str(len(doc.physical_names))]
        for dim, tag, name in doc.physical_names:
            out.append(f'{dim} {tag} "{name}"')
        out.append("$EndPhysicalNames")
    out += ["$Nodes", str(len(doc.nodes))]
    for nid, x, y, z in doc.nodes:
        out.append(f"{nid} {x:.12g} {y:.12g} {z:.12g}")
    out.append("$EndNodes")
    out += ["$Elements", str(len(doc.elements))]
    for eid, etype, phys, conn in doc.elements:
        out.append(f"{eid} {etype} 2 {phys} {phys} " + " ".join(map(str, conn)))
    out.append("$EndElements")
    return "\n".join(out) + "\n"


def msh_to_ir(doc: MshDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    nodes = {nid: (x, y, z) for nid, x, y, z in doc.nodes}
    max_dim = max((GMSH_TYPE_INFO[et][2] for _, et, _, _ in doc.elements if et in GMSH_TYPE_INFO), default=0)
    bulk: list[tuple[int, str, int, tuple[int, ...]]] = []
    bnd: list[tuple[int, str, int, tuple[int, ...]]] = []
    for eid, et, phys, conn in doc.elements:
        info = GMSH_TYPE_INFO.get(et)
        if info is None:
            unsupported.append(f"Gmsh element type {et}")
            continue
        kind, _nn, edim = info
        if edim == max_dim:
            bulk.append((eid, kind, phys, conn))
        else:
            bnd.append((eid, kind, phys, conn))
    pnames = {(d, t): name for d, t, name in doc.physical_names}
    return CanonicalModel(source_language="gmsh_msh", mesh=IrMesh(nodes=nodes, elements=tuple(bulk),
                                                                   boundary_elements=tuple(bnd), physical_names=pnames)), tuple(unsupported)


def msh_from_ir(ir: CanonicalModel) -> tuple[MshDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    if ir.mesh is None:
        unsupported.append("Gmsh .msh emission requires an IrMesh in CanonicalModel")
        return MshDocument("2.2", 0, 8, (), (), (), dummy), tuple(unsupported)
    m = ir.mesh
    nodes = tuple((nid, x, y, z) for nid, (x, y, z) in sorted(m.nodes.items()))
    elems: list[tuple[int, int, int, tuple[int, ...]]] = []
    for eid, kind, region, conn in (*m.elements, *m.boundary_elements):
        gt = KIND_TO_GMSH_TYPE.get(kind)
        if gt is None:
            unsupported.append(f"Element kind '{kind}' has no Gmsh MSH type")
            continue
        elems.append((eid, gt, region, conn))
    pnames = tuple((d, t, name) for (d, t), name in sorted(m.physical_names.items()))
    return MshDocument("2.2", 0, 8, pnames, nodes, tuple(elems), dummy), tuple(unsupported)


class GmshMshDriver:
    name = "gmsh_msh"
    aliases = ("msh",)
    extensions = (".msh",)
    grammar_file = "gmsh_msh.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize_msh(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[MshDocument]:
        return parse_msh(text, source, validate=validate)

    def validate(self, ast: MshDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_msh(ast, source)

    def render(self, ast: MshDocument) -> str:
        return render_msh(ast)

    def to_ir(self, ast: MshDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return msh_to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[MshDocument, tuple[str, ...]]:
        return msh_from_ir(ir)
