"""Canonical lexer, parser, validator, renderer, and IR bridge for OpenFOAM ASCII dictionary files.

Grammar specification: `docs/modules/reference/examples/grammars/openfoam.ebnf`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrBoundaryCondition, IrMaterial, IrStructuredGrid, IrStudy

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INT_RE = re.compile(r"^\d+$")
_WORD_CHAR = re.compile(r"[A-Za-z0-9_<>:./+\-*?!@]")


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class FoamValue:
    kind: str                       # "word" | "number" | "string" | "macro" | "dims" | "list" | "uniform_list" | "code"
    value: Any
    span: Span


@dataclass(frozen=True)
class FoamDirective:
    name: str                       # e.g. "include", "includeIfPresent", "eval"
    arg: str
    span: Span


@dataclass(frozen=True)
class FoamEntry:
    key: str
    values: tuple[FoamValue, ...]
    span: Span


@dataclass(frozen=True)
class FoamDict:
    name: str
    items: tuple[FoamDirective | FoamEntry | FoamDict, ...]
    span: Span

    def get(self, key: str) -> FoamEntry | FoamDict | None:
        for it in self.items:
            if isinstance(it, FoamEntry) and it.key == key:
                return it
            if isinstance(it, FoamDict) and it.name == key:
                return it
        return None


@dataclass(frozen=True)
class FoamDocument:
    items: tuple[FoamDirective | FoamEntry | FoamDict, ...]
    span: Span

    def get(self, key: str) -> FoamEntry | FoamDict | None:
        for it in self.items:
            if isinstance(it, FoamEntry) and it.key == key:
                return it
            if isinstance(it, FoamDict) and it.name == key:
                return it
        return None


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
                diags.append(Diagnostic("error", "OFM001", "unterminated block comment '/*'", sp, hint="close with '*/'"))
                trivia.append(Token("COMMENT", text[i:n], sp))
                break
            trivia.append(Token("COMMENT", text[i:j + 2], idx.span(i, j + 2)))
            i = j + 2
            continue
        if text.startswith("#{", i):
            j = text.find("#}", i + 2)
            if j == -1:
                sp = idx.span(i, n)
                diags.append(Diagnostic("error", "OFM004", "unterminated '#{' code block", sp, hint="close with '#}'"))
                emit("CODE", text[i:n], i, n)
                break
            emit("CODE", text[i:j + 2], i, j + 2)
            i = j + 2
            continue
        if ch == "#":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            emit("DIRECTIVE", text[i:j], i, j)
            i = j
            continue
        if ch == "$":
            if i + 1 < n and text[i + 1] == "{":
                j = text.find("}", i + 2)
                if j == -1:
                    sp = idx.span(i, n)
                    diags.append(Diagnostic("error", "OFM004", "unterminated '${...}' macro reference", sp))
                    emit("MACRO", text[i:n], i, n)
                    break
                emit("MACRO", text[i:j + 1], i, j + 1)
                i = j + 1
            else:
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] in "_.:/"):
                    j += 1
                emit("MACRO", text[i:j], i, j)
                i = j
            continue
        if ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "\n":
                    break
                j += 1
            if j >= n or text[j] != '"':
                sp = idx.span(i, j)
                diags.append(Diagnostic("error", "OFM002", "unterminated string literal", sp, hint='close with \'"\''))
                emit("STRING", text[i:j], i, j)
                i = j
                continue
            emit("STRING", text[i:j + 1], i, j + 1)
            i = j + 1
            continue
        if ch in "{}()[];":
            kind = {"{": "LBRACE", "}": "RBRACE", "(": "LPAREN", ")": "RPAREN", "[": "LBRACK", "]": "RBRACK", ";": "SEMI"}[ch]
            emit(kind, ch, i, i + 1)
            i += 1
            continue
        # Word (including function-like scheme keys such as div(phi,U) or List<scalar>)
        j = i
        while j < n and _WORD_CHAR.match(text[j]):
            j += 1
        # Check for OpenFOAM scheme key with attached (...) such as div(phi,U) or laplacian(nuEff,U)
        if j < n and text[j] == "(" and j > i and text[i].isalpha():
            k = j + 1
            depth = 1
            while k < n and depth > 0 and text[k] not in "\r\n{};":
                if text[k] == "(":
                    depth += 1
                elif text[k] == ")":
                    depth -= 1
                k += 1
            if depth == 0:
                j = k
        if j == i:
            sp = idx.span(i, i + 1)
            diags.append(Diagnostic("error", "OFM008", f"unexpected character {ch!r}", sp))
            i += 1
            continue
        w = text[i:j]
        kind = "NUMBER" if _NUM_RE.match(w) else "WORD"
        emit(kind, w, i, j)
        i = j

    toks.append(Token("EOF", "", idx.span(n, n), tuple(trivia)))
    return tuple(toks), tuple(diags)


# --------------------------------------------------------------------------- Parser
class _FoamParser:
    def __init__(self, tokens: tuple[Token, ...], diags: list[Diagnostic]):
        self.t = tokens
        self.i = 0
        self.diags = diags

    def cur(self) -> Token:
        return self.t[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def parse_items(self, stop_rbrace: bool = False) -> tuple[FoamDirective | FoamEntry | FoamDict, ...]:
        items: list[FoamDirective | FoamEntry | FoamDict] = []
        while self.cur().kind != "EOF":
            if stop_rbrace and self.cur().kind == "RBRACE":
                break
            if self.cur().kind == "SEMI":
                self.i += 1
                continue
            if self.cur().kind == "RBRACE":
                self.diags.append(Diagnostic("error", "OFM004", "unexpected '}' with no matching '{'", self.cur().span))
                self.i += 1
                continue
            item = self._parse_item()
            if item is not None:
                items.append(item)
        return tuple(items)

    def _parse_item(self) -> FoamDirective | FoamEntry | FoamDict | None:
        tok = self.cur()
        if tok.kind == "DIRECTIVE":
            self.i += 1
            arg_parts: list[str] = []
            end = tok.span
            while self.cur().kind not in ("EOF", "SEMI", "RBRACE") and self.cur().span.line == tok.span.line:
                arg_parts.append(self.cur().text)
                end = self.cur().span
                self.i += 1
            if self.cur().kind == "SEMI":
                end = self.cur().span
                self.i += 1
            return FoamDirective(tok.text[1:], " ".join(arg_parts), tok.span.merge(end))

        # Allow standalone top-level list/value entries (e.g. constant/polyMesh/points)
        if tok.kind in ("NUMBER", "LPAREN"):
            v = self._parse_value()
            if self.cur().kind == "SEMI":
                self.i += 1
            return FoamEntry("_anonymous", (v,), tok.span.merge(v.span))

        if tok.kind not in ("WORD", "STRING", "MACRO"):
            self.diags.append(Diagnostic("error", "OFM008", f"expected dictionary key, got {tok.kind} ({tok.text!r})", tok.span))
            self.i += 1
            return None

        key_tok = tok
        self.i += 1
        key = key_tok.text

        # Sub-dictionary: key { ... }
        if self.cur().kind == "LBRACE":
            lb = self.cur()
            self.i += 1
            sub_items = self.parse_items(stop_rbrace=True)
            if self.cur().kind == "RBRACE":
                rb = self.cur()
                self.i += 1
                end = rb.span
            else:
                self.diags.append(Diagnostic("error", "OFM004", f"unclosed sub-dictionary '{key}' (missing '}}')", lb.span))
                end = self.cur().span
            # Optional trailing semicolon after sub-dictionary
            if self.cur().kind == "SEMI":
                self.i += 1
            return FoamDict(key, sub_items, key_tok.span.merge(end))

        # Key-value statement ending in ';'
        vals: list[FoamValue] = []
        while self.cur().kind not in ("SEMI", "RBRACE", "EOF"):
            # Recover if a new sub-dictionary starts on a later line without closing ';'
            if (self.cur().kind in ("WORD", "STRING") and self.peek().kind == "LBRACE"
                    and self.cur().span.line > (vals[-1].span.end_line if vals else key_tok.span.end_line)):
                break
            vals.append(self._parse_value())
        if self.cur().kind == "SEMI":
            end = self.cur().span
            self.i += 1
        else:
            self.diags.append(Diagnostic("error", "OFM003", f"missing ';' at end of entry '{key}'",
                                         vals[-1].span if vals else key_tok.span, hint="terminate OpenFOAM entry with ';'"))
            end = vals[-1].span if vals else key_tok.span
        return FoamEntry(key, tuple(vals), key_tok.span.merge(end))

    def _parse_value(self) -> FoamValue:
        tok = self.cur()
        if tok.kind == "LBRACK":
            lb = tok
            self.i += 1
            nums: list[float | str] = []
            while self.cur().kind not in ("RBRACK", "EOF", "SEMI", "RBRACE"):
                t = self.cur()
                self.i += 1
                if t.kind == "NUMBER":
                    nums.append(int(t.text) if _INT_RE.match(t.text) else float(t.text))
                else:
                    nums.append(t.text)
            if self.cur().kind == "RBRACK":
                rb = self.cur()
                self.i += 1
                end = rb.span
            else:
                self.diags.append(Diagnostic("error", "OFM004", "unclosed '[' in dimension set", lb.span))
                end = self.cur().span
            return FoamValue("dims", tuple(nums), lb.span.merge(end))

        if tok.kind == "LPAREN":
            lp = tok
            self.i += 1
            items: list[FoamValue] = []
            while self.cur().kind not in ("RPAREN", "EOF", "SEMI", "RBRACE"):
                items.append(self._parse_value())
            if self.cur().kind == "RPAREN":
                rp = self.cur()
                self.i += 1
                end = rp.span
            else:
                self.diags.append(Diagnostic("error", "OFM004", "unclosed '(' in list", lp.span))
                end = self.cur().span
            return FoamValue("list", tuple(items), lp.span.merge(end))

        if tok.kind == "NUMBER" and _INT_RE.match(tok.text) and self.peek().kind == "LBRACE":
            cnt = int(tok.text)
            self.i += 2  # skip count and '{'
            inner = self._parse_value()
            if self.cur().kind == "RBRACE":
                rb = self.cur()
                self.i += 1
                end = rb.span
            else:
                self.diags.append(Diagnostic("error", "OFM004", "unclosed '{' in uniform list shorthand", tok.span))
                end = self.cur().span
            return FoamValue("uniform_list", (cnt, inner), tok.span.merge(end))

        self.i += 1
        if tok.kind == "NUMBER":
            val = int(tok.text) if _INT_RE.match(tok.text) else float(tok.text)
            return FoamValue("number", val, tok.span)
        if tok.kind == "STRING":
            return FoamValue("string", tok.text, tok.span)
        if tok.kind == "MACRO":
            return FoamValue("macro", tok.text, tok.span)
        if tok.kind == "CODE":
            return FoamValue("code", tok.text, tok.span)
        return FoamValue("word", tok.text, tok.span)


def parse(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[FoamDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    parser = _FoamParser(tokens, diags)
    items = parser.parse_items(stop_rbrace=False)
    doc = FoamDocument(items=items, span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_ast(doc, source))
    return ParseResult(language="openfoam", ast=doc, tokens=tokens, diagnostics=tuple(diags))


# --------------------------------------------------------------------------- Static Validator
def validate_ast(doc: FoamDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    ff = doc.get("FoamFile")
    if isinstance(ff, FoamDict):
        for req in ("version", "format", "class", "object"):
            if ff.get(req) is None:
                diags.append(Diagnostic("error", "OFM005", f"FoamFile header is missing required key '{req}'", ff.span))

    def walk_items(items: tuple[FoamDirective | FoamEntry | FoamDict, ...]) -> None:
        for it in items:
            if isinstance(it, FoamDict):
                walk_items(it.items)
            elif isinstance(it, FoamEntry):
                vals = it.values
                for k, v in enumerate(vals):
                    if v.kind == "dims":
                        if len(v.value) not in (5, 7) or not all(isinstance(x, (int, float)) for x in v.value):
                            diags.append(Diagnostic("error", "OFM006",
                                                    f"dimension set must contain 7 numeric exponents, got {len(v.value)}", v.span))
                    # Check nonuniform List<T> N ( ... ) count match
                    if (v.kind == "word" and v.value == "nonuniform"
                            and k + 3 < len(vals)
                            and vals[k + 1].kind == "word" and str(vals[k + 1].value).startswith("List<")
                            and vals[k + 2].kind == "number" and isinstance(vals[k + 2].value, int)
                            and vals[k + 3].kind == "list"):
                        expected_n = vals[k + 2].value
                        actual_n = len(vals[k + 3].value)
                        if actual_n != expected_n:
                            diags.append(Diagnostic(
                                "error", "OFM007",
                                f"nonuniform {vals[k + 1].value} declares {expected_n} elements, found {actual_n}",
                                vals[k + 3].span,
                            ))

    walk_items(doc.items)
    return tuple(diags)


# --------------------------------------------------------------------------- Renderer
def _render_val(v: FoamValue) -> str:
    if v.kind == "dims":
        return "[" + " ".join(str(x) for x in v.value) + "]"
    if v.kind == "list":
        return "(" + " ".join(_render_val(x) for x in v.value) + ")"
    if v.kind == "uniform_list":
        return f"{v.value[0]}{{{_render_val(v.value[1])}}}"
    return str(v.value)


def _render_items(items: tuple[FoamDirective | FoamEntry | FoamDict, ...], indent: str = "") -> list[str]:
    out: list[str] = []
    for it in items:
        if isinstance(it, FoamDirective):
            out.append(f"{indent}#{it.name} {it.arg}".rstrip())
        elif isinstance(it, FoamDict):
            out.append(f"{indent}{it.name}")
            out.append(f"{indent}{{")
            out.extend(_render_items(it.items, indent + "    "))
            out.append(f"{indent}}}")
        else:
            if it.key == "_anonymous":
                out.append(f"{indent}" + " ".join(_render_val(v) for v in it.values))
            else:
                out.append(f"{indent}{it.key:<16s} " + " ".join(_render_val(v) for v in it.values) + ";")
    return out


def render(doc: FoamDocument) -> str:
    return "\n".join(_render_items(doc.items)) + "\n"


# --------------------------------------------------------------------------- IR Lowering / Emission
def to_ir(doc: FoamDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    model = CanonicalModel(source_language="openfoam")
    ff = doc.get("FoamFile")
    obj = ""
    if isinstance(ff, FoamDict):
        o = ff.get("object")
        if isinstance(o, FoamEntry) and o.values:
            obj = str(o.values[0].value).strip('"')
            model.title = obj

    # blockMeshDict -> structured_grid
    verts = doc.get("vertices")
    blocks = doc.get("blocks")
    if isinstance(verts, FoamEntry) and verts.values and verts.values[0].kind == "list":
        xs, ys, zs = set(), set(), set()
        for pt in verts.values[0].value:
            if pt.kind == "list" and len(pt.value) == 3 and all(c.kind == "number" for c in pt.value):
                xs.add(float(pt.value[0].value))
                ys.add(float(pt.value[1].value))
                zs.add(float(pt.value[2].value))
        sx, sy, sz = sorted(xs), sorted(ys), sorted(zs)
        if len(sx) >= 2 and len(sy) >= 2:
            divs = ((4,) * (len(sx) - 1), (4,) * (len(sy) - 1), (1,) * max(1, len(sz) - 1))
            if isinstance(blocks, FoamEntry) and blocks.values and blocks.values[0].kind == "list":
                bl = blocks.values[0].value
                if len(bl) >= 3 and bl[2].kind == "list" and len(bl[2].value) == 3 and all(c.kind == "number" for c in bl[2].value):
                    nx, ny, nz = (int(c.value) for c in bl[2].value)
                    divs = ((nx,), (ny,), (nz,))
            if len(sz) >= 2:
                model.structured_grid = IrStructuredGrid(dim=3, limits=(tuple(sx), tuple(sy), tuple(sz)),
                                                         divisions=divs, element_type="quad")
            else:
                model.structured_grid = IrStructuredGrid(dim=2, limits=(tuple(sx), tuple(sy)),
                                                         divisions=divs[:2], element_type="quad")

    # controlDict -> study
    end_t = doc.get("endTime")
    dt = doc.get("deltaT")
    if isinstance(end_t, FoamEntry) and end_t.values and end_t.values[0].kind == "number":
        et_val = float(end_t.values[0].value)
        dt_val = float(dt.values[0].value) if isinstance(dt, FoamEntry) and dt.values and dt.values[0].kind == "number" else None
        model.study = IrStudy(kind="transient" if dt_val and et_val > dt_val else "stationary",
                              physics=("flow",), end_time=et_val, time_step=dt_val)

    # Dimensioned material properties (nu, rho, k, Cp, ...)
    mat_props: dict[str, float | str] = {}
    for it in doc.items:
        if isinstance(it, FoamEntry) and any(v.kind == "dims" for v in it.values):
            num = next((v.value for v in reversed(it.values) if v.kind == "number"), None)
            if num is not None:
                mat_props[it.key] = float(num)
    if mat_props:
        model.materials.append(IrMaterial(id=1, name=obj or "Fluid", properties=mat_props))

    # boundaryField -> IrBoundaryCondition
    bf = doc.get("boundaryField")
    if isinstance(bf, FoamDict):
        for bc_idx, sub in enumerate(bf.items, 1):
            if isinstance(sub, FoamDict):
                vals: dict[str, Any] = {}
                for e in sub.items:
                    if isinstance(e, FoamEntry):
                        vals[e.key] = " ".join(_render_val(v) for v in e.values)
                model.boundary_conditions.append(IrBoundaryCondition(
                    id=bc_idx, name=sub.name, targets=(sub.name,), kind="generic", values=vals,
                ))

    for it in doc.items:
        if isinstance(it, FoamDirective):
            unsupported.append(f"OpenFOAM preprocessor directive '#{it.name} {it.arg}'")

    return model, tuple(unsupported)


def from_ir(ir: CanonicalModel) -> tuple[FoamDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)

    def ff_dict(cls_name: str, obj_name: str) -> FoamDict:
        return FoamDict("FoamFile", (
            FoamEntry("version", (FoamValue("number", 2.0, dummy),), dummy),
            FoamEntry("format", (FoamValue("word", "ascii", dummy),), dummy),
            FoamEntry("class", (FoamValue("word", cls_name, dummy),), dummy),
            FoamEntry("object", (FoamValue("word", obj_name, dummy),), dummy),
        ), dummy)

    if ir.structured_grid is not None:
        g = ir.structured_grid
        x0, x1 = g.limits[0][0], g.limits[0][-1]
        y0, y1 = g.limits[1][0], g.limits[1][-1]
        z0, z1 = (g.limits[2][0], g.limits[2][-1]) if g.dim == 3 and len(g.limits) >= 3 else (0.0, 0.1)
        nx = sum(g.divisions[0]) if g.divisions else 10
        ny = sum(g.divisions[1]) if len(g.divisions) >= 2 else 10
        nz = sum(g.divisions[2]) if len(g.divisions) >= 3 else 1
        pts = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        v_list = FoamValue("list", tuple(FoamValue("list", tuple(FoamValue("number", c, dummy) for c in p), dummy) for p in pts), dummy)
        b_list = FoamValue("list", (
            FoamValue("word", "hex", dummy),
            FoamValue("list", tuple(FoamValue("number", k, dummy) for k in range(8)), dummy),
            FoamValue("list", (FoamValue("number", nx, dummy), FoamValue("number", ny, dummy), FoamValue("number", nz, dummy)), dummy),
            FoamValue("word", "simpleGrading", dummy),
            FoamValue("list", (FoamValue("number", 1, dummy), FoamValue("number", 1, dummy), FoamValue("number", 1, dummy)), dummy),
        ), dummy)
        items: list[FoamDirective | FoamEntry | FoamDict] = [
            ff_dict("dictionary", "blockMeshDict"),
            FoamEntry("scale", (FoamValue("number", 1, dummy),), dummy),
            FoamEntry("vertices", (v_list,), dummy),
            FoamEntry("blocks", (b_list,), dummy),
            FoamEntry("boundary", (FoamValue("list", (), dummy),), dummy),
        ]
        if len(g.limits[0]) > 2 or len(g.limits[1]) > 2:
            unsupported.append("Multi-subcell ElmerGrid interior material interfaces collapsed to outer bounding block in blockMeshDict")
        return FoamDocument(tuple(items), dummy), tuple(unsupported)

    items = [ff_dict("dictionary", "physicalProperties")]
    for mat in ir.materials:
        for k, v in mat.properties.items():
            if isinstance(v, (int, float)):
                key = re.sub(r"[^A-Za-z0-9_]", "_", k)
                items.append(FoamEntry(key, (
                    FoamValue("dims", (0, 0, 0, 0, 0, 0, 0), dummy),
                    FoamValue("number", v, dummy),
                ), dummy))
    if ir.mesh is not None:
        unsupported.append("Unstructured IrMesh belongs in constant/polyMesh/{points,faces,owner,neighbour}, not a single dictionary")
    return FoamDocument(tuple(items), dummy), tuple(unsupported)


class OpenFoamDriver:
    name = "openfoam"
    aliases = ("foam", "foamdict", "of")
    extensions = (".foamdict", ".ofdict")
    grammar_file = "openfoam.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[FoamDocument]:
        return parse(text, source, validate=validate)

    def validate(self, ast: FoamDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_ast(ast, source)

    def render(self, ast: FoamDocument) -> str:
        return render(ast)

    def to_ir(self, ast: FoamDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[FoamDocument, tuple[str, ...]]:
        return from_ir(ir)
