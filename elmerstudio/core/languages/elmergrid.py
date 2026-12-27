"""Canonical lexers, parsers, validators, renderers, and IR bridges for ElmerGrid `.grd` and Elmer ASCII mesh files.

Grammar specifications:
  - `docs/modules/reference/examples/grammars/elmergrid.ebnf`
  - `docs/modules/reference/examples/grammars/elmermesh.ebnf`
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrMesh, IrStructuredGrid

GRD_BLOCK_KINDS = {
    "material structure in 2d": "Material Structure in 2D",
    "extruded material mappings": "Extruded Material Mappings",
    "extruded structure": "Extruded Structure",
    "boundary definitions": "Boundary Definitions",
    "boundary mapping": "Boundary Mapping",
}

VALID_COORD_SYSTEMS = frozenset({
    "cartesian 1d", "cartesian 2d", "cartesian 3d",
    "polar 2d", "polar 3d", "cylindrical", "axi symmetric", "axisymmetric",
})

# Elmer element code -> (canonical kind, expected node count)
ELMER_CODE_TO_KIND: dict[int, tuple[str, int]] = {
    101: ("point1", 1),
    202: ("line2", 2),
    203: ("line3", 3),
    303: ("tri3", 3),
    306: ("tri6", 6),
    404: ("quad4", 4),
    408: ("quad8", 8),
    409: ("quad9", 9),
    504: ("tet4", 4),
    510: ("tet10", 10),
    605: ("pyr5", 5),
    613: ("pyr13", 13),
    706: ("wedge6", 6),
    715: ("wedge15", 15),
    808: ("hex8", 8),
    820: ("hex20", 20),
    827: ("hex27", 27),
}
KIND_TO_ELMER_CODE: dict[str, int] = {kind: code for code, (kind, _) in ELMER_CODE_TO_KIND.items()}

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_BUNDLE_HEADER_RE = re.compile(r"^---\s+mesh\.(header|nodes|elements|boundary|names)\s+---$")


# ===========================================================================
# 1. ElmerGrid (.grd)
# ===========================================================================
@dataclass(frozen=True)
class GrdAssignment:
    key: str
    raw_value: str
    values: tuple[str, ...]
    span: Span


@dataclass(frozen=True)
class GrdBlock:
    kind: str
    rows: tuple[tuple[str, ...], ...]
    span: Span


@dataclass(frozen=True)
class GrdDocument:
    banner: str
    items: tuple[GrdAssignment | GrdBlock, ...]
    span: Span

    def get(self, key: str) -> GrdAssignment | None:
        kl = key.lower()
        for it in self.items:
            if isinstance(it, GrdAssignment) and it.key.lower() == kl:
                return it
        return None

    def block(self, kind: str) -> GrdBlock | None:
        kl = kind.lower()
        for it in self.items:
            if isinstance(it, GrdBlock) and it.kind.lower() == kl:
                return it
        return None


def tokenize_grd(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    diags: list[Diagnostic] = []
    off = 0
    for raw_line in text.splitlines(keepends=True):
        body = raw_line.rstrip("\r\n")
        s = body.strip()
        if s.startswith("*****"):
            toks.append(Token("BANNER", s, idx.span(off, off + len(body))))
        else:
            n = len(body)
            i = 0
            while i < n:
                ch = body[i]
                if ch in " \t":
                    i += 1
                    continue
                if ch in "!#":
                    toks.append(Token("COMMENT", body[i:], idx.span(off + i, off + n)))
                    break
                if ch == "=":
                    toks.append(Token("EQ", "=", idx.span(off + i, off + i + 1)))
                    i += 1
                    continue
                if ch == '"':
                    j = i + 1
                    while j < n and body[j] != '"':
                        j += 1
                    if j >= n:
                        sp = idx.span(off + i, off + n)
                        diags.append(Diagnostic("error", "GRD007", "unterminated string literal", sp))
                        toks.append(Token("STRING", body[i:], sp))
                        break
                    toks.append(Token("STRING", body[i:j + 1], idx.span(off + i, off + j + 1)))
                    i = j + 1
                    continue
                j = i
                while j < n and body[j] not in " \t!#=\"":
                    j += 1
                w = body[i:j]
                kind = "INT" if _INT_RE.match(w) else ("NUMBER" if _NUM_RE.match(w) else "WORD")
                toks.append(Token(kind, w, idx.span(off + i, off + j)))
                i = j
        if len(raw_line) > len(body):
            toks.append(Token("NEWLINE", raw_line[len(body):], idx.span(off + len(body), off + len(raw_line))))
        off += len(raw_line)
    toks.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(toks), tuple(diags)


def _strip_grd_comment(line: str) -> str:
    in_q = False
    for i, ch in enumerate(line):
        if ch == '"':
            in_q = not in_q
        elif not in_q and ch in "!#":
            return line[:i]
    return line


def parse_grd(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[GrdDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize_grd(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    banner = ""
    items: list[GrdAssignment | GrdBlock] = []
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i].rstrip("\r\n")
        sp = idx.span(offsets[i], offsets[i] + len(raw))
        s = raw.strip()
        if not s or s[0] in "!#":
            i += 1
            continue
        if s.startswith("*****"):
            if not banner:
                banner = s
            i += 1
            continue
        clean = _strip_grd_comment(raw).strip()
        if not clean:
            i += 1
            continue
        low = clean.lower()
        if low == "end":
            diags.append(Diagnostic("error", "GRD001", "unexpected 'End' outside any block", sp))
            i += 1
            continue
        if low in GRD_BLOCK_KINDS:
            kind = GRD_BLOCK_KINDS[low]
            b_start = sp
            rows: list[tuple[str, ...]] = []
            i += 1
            closed = False
            while i < n:
                rraw = lines[i].rstrip("\r\n")
                rsp = idx.span(offsets[i], offsets[i] + len(rraw))
                rclean = _strip_grd_comment(rraw).strip()
                if not rclean:
                    i += 1
                    continue
                if rclean.lower() == "end":
                    b_end = rsp
                    closed = True
                    i += 1
                    break
                if "=" in rclean or rclean.lower() in GRD_BLOCK_KINDS:
                    diags.append(Diagnostic("error", "GRD001", f"unclosed block '{kind}' before '{rclean}'", b_start,
                                            hint="add 'End' to close the block"))
                    b_end = idx.span(offsets[i - 1], offsets[i - 1] + len(lines[i - 1].rstrip("\r\n")))
                    closed = True
                    break
                parts = tuple(rclean.split())
                for tok in parts:
                    if not _NUM_RE.match(tok):
                        diags.append(Diagnostic("error", "GRD006", f"expected numeric entry in '{kind}', got '{tok}'", rsp))
                rows.append(parts)
                i += 1
            if not closed:
                diags.append(Diagnostic("error", "GRD001", f"unclosed block '{kind}' (missing 'End')", b_start))
                b_end = idx.span(len(text), len(text))
            items.append(GrdBlock(kind=kind, rows=tuple(rows), span=b_start.merge(b_end)))
            continue

        if "=" not in clean:
            diags.append(Diagnostic("error", "GRD008", f"expected 'Key = Value' or block header, got '{clean}'", sp))
            i += 1
            continue
        lhs, _, rhs = clean.partition("=")
        k = lhs.strip()
        v = rhs.strip()
        if not k or not v:
            diags.append(Diagnostic("error", "GRD008", f"incomplete assignment '{clean}'", sp))
        items.append(GrdAssignment(key=k, raw_value=v, values=tuple(v.split()), span=sp))
        i += 1

    doc = GrdDocument(banner=banner, items=tuple(items), span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_grd(doc, source))
    return ParseResult(language="elmergrid", ast=doc, tokens=tokens, diagnostics=tuple(diags))


def validate_grd(doc: GrdDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    cs = doc.get("Coordinate System")
    if cs is not None and cs.raw_value.strip().lower() not in VALID_COORD_SYSTEMS:
        diags.append(Diagnostic("error", "GRD005", f"unknown Coordinate System '{cs.raw_value}'", cs.span))

    divs_2d = doc.get("Subcell Divisions in 2D")
    divs_3d = doc.get("Subcell Divisions in 3D")
    divs_node = divs_3d or divs_2d
    divs: list[int] = []
    if divs_node is not None:
        for tok in divs_node.values:
            if not _INT_RE.match(tok) or int(tok) <= 0:
                diags.append(Diagnostic("error", "GRD002", f"Subcell Divisions must be positive integers, got '{tok}'", divs_node.span))
            else:
                divs.append(int(tok))

    for axis_i in range(1, 4):
        lim_node = doc.get(f"Subcell Limits {axis_i}")
        if lim_node is None:
            continue
        nums: list[float] = []
        for tok in lim_node.values:
            if not _NUM_RE.match(tok):
                diags.append(Diagnostic("error", "GRD002", f"non-numeric Subcell Limit '{tok}'", lim_node.span))
            else:
                nums.append(float(tok))
        if axis_i <= len(divs) and len(nums) != divs[axis_i - 1] + 1:
            diags.append(Diagnostic(
                "error", "GRD002",
                f"Subcell Limits {axis_i} has {len(nums)} values, expected {divs[axis_i - 1] + 1} for {divs[axis_i - 1]} divisions",
                lim_node.span,
            ))
        for a, b in zip(nums, nums[1:]):
            if b <= a:
                diags.append(Diagnostic("error", "GRD003", f"Subcell Limits {axis_i} must be strictly increasing ({a} >= {b})", lim_node.span))
                break

        ediv = doc.get(f"Element Divisions {axis_i}")
        if ediv is not None:
            if axis_i <= len(divs) and len(ediv.values) != divs[axis_i - 1]:
                diags.append(Diagnostic(
                    "error", "GRD006",
                    f"Element Divisions {axis_i} has {len(ediv.values)} values, expected {divs[axis_i - 1]}",
                    ediv.span,
                ))
            for tok in ediv.values:
                if not _INT_RE.match(tok) or int(tok) <= 0:
                    diags.append(Diagnostic("error", "GRD006", f"Element Divisions must be positive integers, got '{tok}'", ediv.span))

    mat2d = doc.block("Material Structure in 2D")
    if mat2d is not None and len(divs) >= 2:
        nx, ny = divs[0], divs[1]
        if len(mat2d.rows) != ny:
            diags.append(Diagnostic("error", "GRD004", f"Material Structure in 2D has {len(mat2d.rows)} rows, expected {ny}", mat2d.span))
        for r_i, row in enumerate(mat2d.rows, 1):
            if len(row) != nx:
                diags.append(Diagnostic("error", "GRD004", f"Material Structure in 2D row {r_i} has {len(row)} cols, expected {nx}", mat2d.span))

    return tuple(diags)


def render_grd(doc: GrdDocument) -> str:
    out: list[str] = []
    if doc.banner:
        out.append(doc.banner)
    for it in doc.items:
        if isinstance(it, GrdAssignment):
            out.append(f"{it.key} = {it.raw_value}")
        else:
            out.append(it.kind)
            for row in it.rows:
                out.append("  " + " ".join(row))
            out.append("End")
    return "\n".join(out) + "\n"


def grd_to_ir(doc: GrdDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    dim = 3 if doc.get("Subcell Divisions in 3D") else 2
    limits: list[tuple[float, ...]] = []
    divisions: list[tuple[int, ...]] = []
    for k in range(1, dim + 1):
        lim = doc.get(f"Subcell Limits {k}")
        if lim:
            limits.append(tuple(float(v) for v in lim.values if _NUM_RE.match(v)))
        ed = doc.get(f"Element Divisions {k}")
        if ed:
            divisions.append(tuple(int(v) for v in ed.values if _INT_RE.match(v)))
        elif lim:
            divisions.append((1,) * max(1, len(lim.values) - 1))
    mat_blk = doc.block("Material Structure in 2D")
    mats_2d = tuple(tuple(int(x) for x in r) for r in mat_blk.rows) if mat_blk else ()
    et_node = doc.get("Elementtype")
    et_code = int(et_node.values[0]) if et_node and et_node.values and _INT_RE.match(et_node.values[0]) else 404
    shape = "tri" if et_code in (303, 306) else "quad"
    order = 2 if et_code in (306, 408, 409) else 1
    if doc.block("Extruded Material Mappings") is not None:
        unsupported.append("Extruded Material Mappings per-layer table")
    grid = IrStructuredGrid(dim=dim, limits=tuple(limits), divisions=tuple(divisions),
                            materials_2d=mats_2d, element_type=shape, order=order) if limits else None
    return CanonicalModel(source_language="elmergrid", structured_grid=grid), tuple(unsupported)


def grd_from_ir(ir: CanonicalModel) -> tuple[GrdDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    if ir.structured_grid is None:
        unsupported.append("ElmerGrid requires an axis-aligned structured_grid in IR")
        return GrdDocument(banner="***** Elmer Studio: ElmerGrid structured mesh *****", items=(), span=dummy), tuple(unsupported)
    g = ir.structured_grid
    items: list[GrdAssignment | GrdBlock] = [
        GrdAssignment("Version", "210903", ("210903",), dummy),
        GrdAssignment("Coordinate System", f"Cartesian {g.dim}D", ("Cartesian", f"{g.dim}D"), dummy),
    ]
    subdivs = [str(max(1, len(lim) - 1)) for lim in g.limits]
    items.append(GrdAssignment(f"Subcell Divisions in {g.dim}D", " ".join(subdivs), tuple(subdivs), dummy))
    for i, lim in enumerate(g.limits, 1):
        vals = tuple(f"{v:.12g}" for v in lim)
        items.append(GrdAssignment(f"Subcell Limits {i}", " ".join(vals), vals, dummy))
    nx = max(1, len(g.limits[0]) - 1) if len(g.limits) >= 1 else 1
    ny = max(1, len(g.limits[1]) - 1) if len(g.limits) >= 2 else 1
    if g.materials_2d:
        rows = tuple(tuple(str(x) for x in r) for r in g.materials_2d)
        nmat = max((x for r in g.materials_2d for x in r), default=1)
    else:
        rows = tuple(("1",) * nx for _ in range(ny))
        nmat = 1
    items.append(GrdBlock("Material Structure in 2D", rows, dummy))
    items.append(GrdAssignment("Materials Interval", f"1 {nmat}", ("1", str(nmat)), dummy))
    et = 303 if g.element_type == "tri" and g.order == 1 else (306 if g.element_type == "tri" else (409 if g.order == 2 else 404))
    items.append(GrdAssignment("Elementtype", str(et), (str(et),), dummy))
    items.append(GrdAssignment("Numbering", "Horizontal", ("Horizontal",), dummy))
    for i, div in enumerate(g.divisions, 1):
        vals = tuple(str(x) for x in div)
        items.append(GrdAssignment(f"Element Divisions {i}", " ".join(vals), vals, dummy))
    return GrdDocument(banner="***** Elmer Studio: ElmerGrid structured mesh *****", items=tuple(items), span=dummy), tuple(unsupported)


class ElmerGridDriver:
    name = "elmergrid"
    aliases = ("grd", "eg")
    extensions = (".grd",)
    grammar_file = "elmergrid.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize_grd(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[GrdDocument]:
        return parse_grd(text, source, validate=validate)

    def validate(self, ast: GrdDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_grd(ast, source)

    def render(self, ast: GrdDocument) -> str:
        return render_grd(ast)

    def to_ir(self, ast: GrdDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return grd_to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[GrdDocument, tuple[str, ...]]:
        return grd_from_ir(ir)


# ===========================================================================
# 2. Elmer ASCII Mesh (mesh.header / mesh.nodes / mesh.elements / mesh.boundary / mesh.names)
# ===========================================================================
@dataclass(frozen=True)
class ElmerMeshDocument:
    header_counts: tuple[int, int, int] | None              # (n_nodes, n_elements, n_boundary)
    header_types: tuple[tuple[int, int], ...]               # ((elmer_type, count), ...)
    nodes: tuple[tuple[int, int, float, float, float], ...]  # (id, tag, x, y, z)
    elements: tuple[tuple[int, int, int, tuple[int, ...]], ...]  # (id, body, etype, node_ids)
    boundaries: tuple[tuple[int, int, int, int, int, tuple[int, ...]], ...]  # (id, bc, p1, p2, etype, node_ids)
    names: tuple[tuple[str, int], ...]                      # (name, id)
    span: Span


def tokenize_elmermesh(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    off = 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        if _BUNDLE_HEADER_RE.match(body.strip()):
            toks.append(Token("PART_HEADER", body.strip(), idx.span(off, off + len(body))))
        else:
            n = len(body)
            i = 0
            while i < n:
                if body[i] in " \t":
                    i += 1
                    continue
                if body[i] == "!":
                    toks.append(Token("COMMENT", body[i:], idx.span(off + i, off + n)))
                    break
                if body[i] in "$=":
                    toks.append(Token("PUNCT", body[i], idx.span(off + i, off + i + 1)))
                    i += 1
                    continue
                j = i
                while j < n and body[j] not in " \t!=$":
                    j += 1
                w = body[i:j]
                kind = "INT" if _INT_RE.match(w) else ("NUMBER" if _NUM_RE.match(w) else "WORD")
                toks.append(Token(kind, w, idx.span(off + i, off + j)))
                i = j
        if len(raw) > len(body):
            toks.append(Token("NEWLINE", raw[len(body):], idx.span(off + len(body), off + len(raw))))
        off += len(raw)
    toks.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(toks), ()


def _split_elmermesh_parts(text: str, source: str) -> dict[str, list[tuple[int, str]]]:
    parts: dict[str, list[tuple[int, str]]] = {}
    current: str | None = None
    lines = text.splitlines()
    for lineno, line in enumerate(lines, 1):
        m = _BUNDLE_HEADER_RE.match(line.strip())
        if m:
            current = m.group(1)
            parts.setdefault(current, [])
            continue
        if current is not None:
            parts[current].append((lineno, line))
    if parts:
        return parts
    # Single-file auto-detection by filename or content
    src_low = source.lower()
    for kind in ("header", "nodes", "elements", "boundary", "names"):
        if src_low.endswith(f".{kind}") or src_low.endswith(f"mesh.{kind}"):
            return {kind: list(enumerate(lines, 1))}
    non_empty = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("!")]
    if non_empty:
        first = non_empty[0]
        if first.startswith("$"):
            return {"names": list(enumerate(lines, 1))}
        toks = first.split()
        if len(toks) == 3 and all(_INT_RE.match(t) for t in toks):
            return {"header": list(enumerate(lines, 1))}
        if len(toks) == 5 and _INT_RE.match(toks[0]) and _INT_RE.match(toks[1]) and any("." in t or "e" in t.lower() for t in toks[2:]):
            return {"nodes": list(enumerate(lines, 1))}
        if len(toks) >= 6 and all(_INT_RE.match(t) for t in toks) and int(toks[4]) in ELMER_CODE_TO_KIND:
            return {"boundary": list(enumerate(lines, 1))}
        if len(toks) >= 4 and all(_INT_RE.match(t) for t in toks) and int(toks[2]) in ELMER_CODE_TO_KIND:
            return {"elements": list(enumerate(lines, 1))}
    return {"header": list(enumerate(lines, 1))}


def parse_elmermesh(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[ElmerMeshDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize_elmermesh(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    parts = _split_elmermesh_parts(text, source)

    header_counts: tuple[int, int, int] | None = None
    header_types: list[tuple[int, int]] = []
    nodes: list[tuple[int, int, float, float, float]] = []
    elements: list[tuple[int, int, int, tuple[int, ...]]] = []
    boundaries: list[tuple[int, int, int, int, int, tuple[int, ...]]] = []
    names: list[tuple[str, int]] = []

    def lspan(lineno: int) -> Span:
        s = idx.starts[lineno - 1] if 1 <= lineno <= len(idx.starts) else 0
        e = s + len(idx.line_text(lineno))
        return idx.span(s, e)

    if "header" in parts:
        hlines = [(ln, s.strip()) for ln, s in parts["header"] if s.strip()]
        if hlines:
            ln0, row0 = hlines[0]
            p0 = row0.split()
            if len(p0) == 3 and all(_INT_RE.match(x) for x in p0):
                header_counts = (int(p0[0]), int(p0[1]), int(p0[2]))
            else:
                diags.append(Diagnostic("error", "EMSH001", f"mesh.header line 1 must have 3 integers, got '{row0}'", lspan(ln0)))
            if len(hlines) >= 2:
                ln1, row1 = hlines[1]
                if not _INT_RE.match(row1):
                    diags.append(Diagnostic("error", "EMSH001", f"mesh.header line 2 must be type count integer, got '{row1}'", lspan(ln1)))
                for lno, r in hlines[2:]:
                    ps = r.split()
                    if len(ps) == 2 and all(_INT_RE.match(x) for x in ps):
                        header_types.append((int(ps[0]), int(ps[1])))
                    else:
                        diags.append(Diagnostic("error", "EMSH001", f"invalid mesh.header type row '{r}'", lspan(lno)))

    for lno, raw in parts.get("nodes", []):
        s = raw.strip()
        if not s:
            continue
        ps = s.split()
        if len(ps) != 5 or not _INT_RE.match(ps[0]) or not _INT_RE.match(ps[1]) or not all(_NUM_RE.match(x) for x in ps[2:]):
            diags.append(Diagnostic("error", "EMSH002", f"invalid mesh.nodes row '{s}'", lspan(lno)))
            continue
        nodes.append((int(ps[0]), int(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])))

    for lno, raw in parts.get("elements", []):
        s = raw.strip()
        if not s:
            continue
        ps = s.split()
        if len(ps) < 4 or not all(_INT_RE.match(x) for x in ps):
            diags.append(Diagnostic("error", "EMSH003", f"invalid mesh.elements row '{s}'", lspan(lno)))
            continue
        elements.append((int(ps[0]), int(ps[1]), int(ps[2]), tuple(int(x) for x in ps[3:])))

    for lno, raw in parts.get("boundary", []):
        s = raw.strip()
        if not s:
            continue
        ps = s.split()
        if len(ps) < 6 or not all(_INT_RE.match(x) for x in ps):
            diags.append(Diagnostic("error", "EMSH004", f"invalid mesh.boundary row '{s}'", lspan(lno)))
            continue
        boundaries.append((int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3]), int(ps[4]), tuple(int(x) for x in ps[5:])))

    for lno, raw in parts.get("names", []):
        s = raw.strip()
        if not s or s.startswith("!"):
            continue
        m = re.match(r"^\$\s*(.+?)\s*=\s*(\d+)\s*$", s)
        if not m:
            diags.append(Diagnostic("error", "EMSH005", f"invalid mesh.names entry '{s}'", lspan(lno)))
            continue
        names.append((m.group(1).strip(), int(m.group(2))))

    doc = ElmerMeshDocument(header_counts=header_counts, header_types=tuple(header_types),
                            nodes=tuple(nodes), elements=tuple(elements),
                            boundaries=tuple(boundaries), names=tuple(names),
                            span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_elmermesh(doc, source))
    return ParseResult(language="elmermesh", ast=doc, tokens=tokens, diagnostics=tuple(diags))


def validate_elmermesh(doc: ElmerMeshDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    if doc.header_counts is not None:
        nn, ne, nb = doc.header_counts
        if doc.nodes and len(doc.nodes) != nn:
            diags.append(Diagnostic("error", "EMSH006", f"mesh.header declares {nn} nodes, found {len(doc.nodes)}", doc.span))
        if doc.elements and len(doc.elements) != ne:
            diags.append(Diagnostic("error", "EMSH006", f"mesh.header declares {ne} elements, found {len(doc.elements)}", doc.span))
        if doc.boundaries and len(doc.boundaries) != nb:
            diags.append(Diagnostic("error", "EMSH006", f"mesh.header declares {nb} boundary elements, found {len(doc.boundaries)}", doc.span))

    node_ids = {n[0] for n in doc.nodes}
    for eid, _body, etype, conn in doc.elements:
        spec = ELMER_CODE_TO_KIND.get(etype)
        if spec is None:
            diags.append(Diagnostic("error", "EMSH007", f"element {eid} uses unknown Elmer element code {etype}", doc.span))
        elif len(conn) != spec[1]:
            diags.append(Diagnostic("error", "EMSH007", f"element {eid} (code {etype}) has {len(conn)} nodes, expected {spec[1]}", doc.span))
        if node_ids:
            missing = [nid for nid in conn if nid not in node_ids]
            if missing:
                diags.append(Diagnostic("error", "EMSH008", f"element {eid} references undefined node(s) {missing}", doc.span))

    for bid, _bc, _p1, _p2, etype, conn in doc.boundaries:
        spec = ELMER_CODE_TO_KIND.get(etype)
        if spec is None:
            diags.append(Diagnostic("error", "EMSH007", f"boundary element {bid} uses unknown Elmer element code {etype}", doc.span))
        elif len(conn) != spec[1]:
            diags.append(Diagnostic("error", "EMSH007", f"boundary element {bid} (code {etype}) has {len(conn)} nodes, expected {spec[1]}", doc.span))
    return tuple(diags)


def render_elmermesh(doc: ElmerMeshDocument) -> str:
    out: list[str] = []
    out.append("--- mesh.header ---")
    nn = doc.header_counts[0] if doc.header_counts else len(doc.nodes)
    ne = doc.header_counts[1] if doc.header_counts else len(doc.elements)
    nb = doc.header_counts[2] if doc.header_counts else len(doc.boundaries)
    type_counts: dict[int, int] = {}
    if doc.header_types:
        for t, c in doc.header_types:
            type_counts[t] = c
    else:
        for _, _, et, _ in doc.elements:
            type_counts[et] = type_counts.get(et, 0) + 1
        for _, _, _, _, et, _ in doc.boundaries:
            type_counts[et] = type_counts.get(et, 0) + 1
    out.append(f"{nn} {ne} {nb}")
    out.append(str(len(type_counts)))
    for t, c in sorted(type_counts.items()):
        out.append(f"{t} {c}")
    out.append("--- mesh.nodes ---")
    for nid, tag, x, y, z in doc.nodes:
        out.append(f"{nid} {tag} {x:.12g} {y:.12g} {z:.12g}")
    out.append("--- mesh.elements ---")
    for eid, body, et, conn in doc.elements:
        out.append(f"{eid} {body} {et} " + " ".join(map(str, conn)))
    out.append("--- mesh.boundary ---")
    for bid, bc, p1, p2, et, conn in doc.boundaries:
        out.append(f"{bid} {bc} {p1} {p2} {et} " + " ".join(map(str, conn)))
    if doc.names:
        out.append("--- mesh.names ---")
        for name, val in doc.names:
            out.append(f"$ {name} = {val}")
    return "\n".join(out) + "\n"


def elmermesh_to_ir(doc: ElmerMeshDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    nodes = {nid: (x, y, z) for nid, _tag, x, y, z in doc.nodes}
    elems: list[tuple[int, str, int, tuple[int, ...]]] = []
    bnds: list[tuple[int, str, int, tuple[int, ...]]] = []
    for eid, body, et, conn in doc.elements:
        if et in ELMER_CODE_TO_KIND:
            elems.append((eid, ELMER_CODE_TO_KIND[et][0], body, conn))
        else:
            unsupported.append(f"Elmer element code {et}")
    for bid, bc, _p1, _p2, et, conn in doc.boundaries:
        if et in ELMER_CODE_TO_KIND:
            bnds.append((bid, ELMER_CODE_TO_KIND[et][0], bc, conn))
        else:
            unsupported.append(f"Elmer boundary element code {et}")
    pnames = {(0, val): name for name, val in doc.names}
    mesh = IrMesh(nodes=nodes, elements=tuple(elems), boundary_elements=tuple(bnds), physical_names=pnames)
    return CanonicalModel(source_language="elmermesh", mesh=mesh), tuple(unsupported)


def elmermesh_from_ir(ir: CanonicalModel) -> tuple[ElmerMeshDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    if ir.mesh is None:
        unsupported.append("ElmerMesh requires an IrMesh in CanonicalModel")
        return ElmerMeshDocument((0, 0, 0), (), (), (), (), (), dummy), tuple(unsupported)
    m = ir.mesh
    nodes = tuple((nid, -1, x, y, z) for nid, (x, y, z) in sorted(m.nodes.items()))
    elems: list[tuple[int, int, int, tuple[int, ...]]] = []
    bnds: list[tuple[int, int, int, int, int, tuple[int, ...]]] = []
    for eid, kind, region, conn in m.elements:
        if kind in KIND_TO_ELMER_CODE:
            elems.append((eid, region, KIND_TO_ELMER_CODE[kind], conn))
        else:
            unsupported.append(f"Element kind '{kind}' has no Elmer element code")
    for bid, kind, region, conn in m.boundary_elements:
        if kind in KIND_TO_ELMER_CODE:
            bnds.append((bid, region, 0, 0, KIND_TO_ELMER_CODE[kind], conn))
        else:
            unsupported.append(f"Boundary element kind '{kind}' has no Elmer element code")
    tcounts: dict[int, int] = {}
    for _, _, et, _ in elems:
        tcounts[et] = tcounts.get(et, 0) + 1
    for _, _, _, _, et, _ in bnds:
        tcounts[et] = tcounts.get(et, 0) + 1
    names = tuple((name, tag) for (_dim, tag), name in sorted(m.physical_names.items()))
    doc = ElmerMeshDocument(header_counts=(len(nodes), len(elems), len(bnds)),
                            header_types=tuple(sorted(tcounts.items())),
                            nodes=nodes, elements=tuple(elems), boundaries=tuple(bnds),
                            names=names, span=dummy)
    return doc, tuple(unsupported)


class ElmerMeshDriver:
    name = "elmermesh"
    aliases = ("emsh", "elmer-mesh")
    extensions = (".header", ".nodes", ".elements", ".boundary", ".names")
    grammar_file = "elmermesh.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize_elmermesh(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[ElmerMeshDocument]:
        return parse_elmermesh(text, source, validate=validate)

    def validate(self, ast: ElmerMeshDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_elmermesh(ast, source)

    def render(self, ast: ElmerMeshDocument) -> str:
        return render_elmermesh(ast)

    def to_ir(self, ast: ElmerMeshDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return elmermesh_to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[ElmerMeshDocument, tuple[str, ...]]:
        return elmermesh_from_ir(ir)
