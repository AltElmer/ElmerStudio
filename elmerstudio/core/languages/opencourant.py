"""Canonical lexer, parser, validator, renderer, and IR bridge for OpenCourant / OpenRadioss `.rad` decks.

Handles both Starter (`_0000.rad`) and Engine (`_0001.rad`) decks with fixed-column and whitespace fields.
Grammar specification: `docs/modules/reference/examples/grammars/opencourant_rad.ebnf`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrBoundaryCondition, IrMaterial, IrMesh, IrStudy

_INT_RE = re.compile(r"^[+-]?\d+$")
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")
_HEADER_RE = re.compile(r"^/([A-Za-z0-9_.\-+]+(?:/[A-Za-z0-9_.\-+]+)*)/?$")

_RAD_ELEM_KINDS = {"TETRA4": ("tet4", 4), "BRICK": ("hex8", 8), "SHELL": ("quad4", 4), "SH3N": ("tri3", 3)}
_KIND_TO_RAD = {"tet4": "TETRA4", "hex8": "BRICK", "quad4": "SHELL", "tri3": "SHELL"}


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class RadBlock:
    keyword: str                    # full uppercase path e.g. "MAT/ELAST/1" or "NODE"
    segments: tuple[str, ...]       # ("MAT", "ELAST", "1")
    lines: tuple[str, ...]          # raw non-comment data lines inside block
    span: Span

    @property
    def root(self) -> str:
        return self.segments[0] if self.segments else ""

    @property
    def block_id(self) -> int | None:
        return int(self.segments[-1]) if self.segments and _INT_RE.match(self.segments[-1]) else None


@dataclass(frozen=True)
class RadDocument:
    deck_kind: str                  # "starter" | "engine" | "unknown"
    blocks: tuple[RadBlock, ...]
    span: Span

    def by_root(self, root: str) -> tuple[RadBlock, ...]:
        up = root.upper()
        return tuple(b for b in self.blocks if b.root == up)


# --------------------------------------------------------------------------- Lexer
def tokenize(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    off = 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        s = body.strip()
        if s.startswith("#"):
            toks.append(Token("COMMENT", body, idx.span(off, off + len(body))))
        elif s.startswith("/"):
            toks.append(Token("KEYWORD", s, idx.span(off, off + len(body))))
        elif s:
            toks.append(Token("DATA_LINE", body, idx.span(off, off + len(body))))
        if len(raw) > len(body):
            toks.append(Token("NEWLINE", raw[len(body):], idx.span(off + len(body), off + len(raw))))
        off += len(raw)
    toks.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(toks), ()


# --------------------------------------------------------------------------- Parser
def parse(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[RadDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    deck_kind = "unknown"
    blocks: list[RadBlock] = []
    cur_kw: str | None = None
    cur_segs: tuple[str, ...] = ()
    cur_lines: list[str] = []
    cur_start: Span | None = None
    cur_end: Span | None = None

    def flush() -> None:
        nonlocal cur_kw, cur_segs, cur_lines, cur_start, cur_end
        if cur_kw is not None and cur_start is not None:
            blocks.append(RadBlock(cur_kw, cur_segs, tuple(cur_lines), cur_start.merge(cur_end or cur_start)))
        cur_kw = None
        cur_segs = ()
        cur_lines = []
        cur_start = None
        cur_end = None

    for i, raw in enumerate(lines):
        body = raw.rstrip("\r\n")
        sp = idx.span(offsets[i], offsets[i] + len(body))
        s = body.strip()
        if not s:
            continue
        if s.startswith("#"):
            up = s.upper()
            if "RADIOSS STARTER" in up:
                deck_kind = "starter"
            elif "RADIOSS ENGINE" in up:
                deck_kind = "engine"
            continue
        if s.startswith("/"):
            flush()
            m = _HEADER_RE.match(s)
            if not m:
                diags.append(Diagnostic("error", "RAD002", f"malformed Radioss keyword header '{s}'", sp))
                continue
            path = m.group(1)
            segs = tuple(seg.upper() for seg in path.split("/"))
            cur_kw = "/".join(segs)
            cur_segs = segs
            cur_start = sp
            cur_end = sp
            if deck_kind == "unknown":
                if segs[0] == "BEGIN":
                    deck_kind = "starter"
                elif segs[0] == "RUN":
                    deck_kind = "engine"
            continue
        if cur_kw is None:
            diags.append(Diagnostic("error", "RAD002", f"data line outside any /KEYWORD block: '{s}'", sp))
            continue
        cur_lines.append(body)
        cur_end = sp

    flush()
    doc = RadDocument(deck_kind=deck_kind, blocks=tuple(blocks), span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_ast(doc, source))
    return ParseResult(language="opencourant", ast=doc, tokens=tokens, diagnostics=tuple(diags))


# --------------------------------------------------------------------------- Static Validator
def validate_ast(doc: RadDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    roots = {b.root for b in doc.blocks}
    if doc.deck_kind == "starter":
        if "BEGIN" not in roots:
            diags.append(Diagnostic("error", "RAD001", "starter deck is missing '/BEGIN'", doc.span))
        if "END" not in roots:
            diags.append(Diagnostic("error", "RAD001", "starter deck is missing '/END'", doc.span))
    elif doc.deck_kind == "engine":
        if "RUN" not in roots:
            diags.append(Diagnostic("error", "RAD001", "engine deck is missing '/RUN'", doc.span))

    node_ids: set[int] = set()
    mat_ids: set[int] = set()
    prop_ids: set[int] = set()
    grnod_ids: set[int] = set()

    for b in doc.blocks:
        if b.root == "NODE":
            for ln in b.lines:
                ps = ln.split()
                if len(ps) < 4 or not _INT_RE.match(ps[0]) or not all(_NUM_RE.match(x) for x in ps[1:4]):
                    diags.append(Diagnostic("error", "RAD003", f"/NODE row must be 'id x y z', got '{ln.strip()}'", b.span))
                else:
                    node_ids.add(int(ps[0]))
        elif b.root == "MAT" and b.block_id is not None:
            mat_ids.add(b.block_id)
            if len(b.lines) < 2:
                diags.append(Diagnostic("error", "RAD003", f"/{b.keyword} is missing material property lines", b.span))
            else:
                for ln in b.lines[1:]:
                    for tok in ln.split():
                        if not _NUM_RE.match(tok):
                            diags.append(Diagnostic("error", "RAD003", f"/{b.keyword}: expected numeric field, got '{tok}'", b.span))
                            break
        elif b.root == "PROP" and b.block_id is not None:
            prop_ids.add(b.block_id)
        elif b.root == "GRNOD" and b.block_id is not None:
            grnod_ids.add(b.block_id)
        elif b.root == "RUN":
            if not b.lines or not b.lines[0].split() or not _NUM_RE.match(b.lines[0].split()[0]):
                diags.append(Diagnostic("error", "RAD003", "/RUN must specify a numeric end time", b.span))

    # Cross-reference checks
    for b in doc.blocks:
        if b.root == "PART" and len(b.lines) >= 2:
            ps = b.lines[1].split()
            if len(ps) >= 2 and _INT_RE.match(ps[0]) and _INT_RE.match(ps[1]):
                pid, mid = int(ps[0]), int(ps[1])
                if prop_ids and pid not in prop_ids:
                    diags.append(Diagnostic("error", "RAD004", f"/{b.keyword} references undefined /PROP id {pid}", b.span))
                if mat_ids and mid not in mat_ids:
                    diags.append(Diagnostic("error", "RAD004", f"/{b.keyword} references undefined /MAT id {mid}", b.span))
        elif b.root == "BCS" and len(b.lines) >= 2 and grnod_ids:
            ps = b.lines[1].split()
            if len(ps) >= 4 and _INT_RE.match(ps[-1]):
                gid = int(ps[-1])
                if gid not in grnod_ids:
                    diags.append(Diagnostic("error", "RAD004", f"/{b.keyword} references undefined /GRNOD id {gid}", b.span))
        elif b.root == "INIVEL" and b.segments[:2] == ("INIVEL", "TRA"):
            if len(b.lines) < 2:
                diags.append(Diagnostic("error", "RAD003", f"/{b.keyword} is missing velocity data line", b.span))
            else:
                raw_ln = b.lines[1]
                ps = raw_ln.split()
                if len(ps) < 5 and len(raw_ln) >= 61:          # fixed columns: a blank velocity is 0
                    ps = [raw_ln[k:k + 20].strip() or "0" for k in (0, 20, 40)] + [raw_ln[60:70].strip()]
                if len(ps) < 4 or not all(_NUM_RE.match(x) for x in ps[:3]) or not _INT_RE.match(ps[3]):
                    diags.append(Diagnostic(
                        "error", "RAD003",
                        f"/{b.keyword} data line must be 'vx vy vz grnd_ID [skew_ID]', got '{raw_ln.strip()}'",
                        b.span))
                elif grnod_ids and int(ps[3]) not in grnod_ids:
                    diags.append(Diagnostic(
                        "error", "RAD004", f"/{b.keyword} references undefined /GRNOD id {int(ps[3])}", b.span))
        elif b.root in _RAD_ELEM_KINDS and node_ids:
            _kind, n_req = _RAD_ELEM_KINDS[b.root]
            for ln in b.lines:
                ps = ln.split()
                if len(ps) < 1 + n_req or not all(_INT_RE.match(x) for x in ps[:1 + n_req]):
                    diags.append(Diagnostic("error", "RAD003", f"/{b.keyword} row requires id + {n_req} node IDs", b.span))
                else:
                    missing = [int(x) for x in ps[1:1 + n_req] if int(x) not in node_ids]
                    if missing:
                        diags.append(Diagnostic("error", "RAD004", f"/{b.keyword} element {ps[0]} references undefined node(s) {missing}", b.span))
    return tuple(diags)


# --------------------------------------------------------------------------- Renderer
def render(doc: RadDocument) -> str:
    out: list[str] = []
    if doc.deck_kind == "starter":
        out.append("#RADIOSS STARTER")
    elif doc.deck_kind == "engine":
        out.append("#RADIOSS ENGINE")
    for b in doc.blocks:
        out.append(f"/{b.keyword}")
        out.extend(b.lines)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- IR Lowering / Emission
def to_ir(doc: RadDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    nodes: dict[int, tuple[float, float, float]] = {}
    elems: list[tuple[int, str, int, tuple[int, ...]]] = []
    mats: list[IrMaterial] = []
    bcs: list[IrBoundaryCondition] = []
    grnods: dict[int, tuple[int, ...]] = {}
    end_time: float | None = None
    dt: float | None = None
    title = "ElmerStudio"

    for b in doc.blocks:
        if b.root == "BEGIN" and b.lines:
            title = b.lines[0].strip() or title
        elif b.root == "NODE":
            for ln in b.lines:
                ps = ln.split()
                if len(ps) >= 4 and _INT_RE.match(ps[0]):
                    nodes[int(ps[0])] = (float(ps[1]), float(ps[2]), float(ps[3]))
        elif b.root == "GRNOD" and b.block_id is not None:
            ids = [int(t) for ln in b.lines[1:] for t in ln.split() if _INT_RE.match(t)]
            grnods[b.block_id] = tuple(ids)
        elif b.root == "MAT" and b.block_id is not None and len(b.lines) >= 3:
            name = b.lines[0].strip() or f"MAT {b.block_id}"
            rho_p = b.lines[1].split()
            el_p = b.lines[2].split()
            props: dict[str, float | str] = {}
            if rho_p and _NUM_RE.match(rho_p[0]):
                props["Density"] = float(rho_p[0])
            if len(el_p) >= 2 and _NUM_RE.match(el_p[0]) and _NUM_RE.match(el_p[1]):
                props["Youngs modulus"] = float(el_p[0])
                props["Poisson ratio"] = float(el_p[1])
            mats.append(IrMaterial(id=b.block_id, name=name, properties=props))
        elif b.root in _RAD_ELEM_KINDS:
            kind, n_req = _RAD_ELEM_KINDS[b.root]
            part_id = b.block_id or 1
            for ln in b.lines:
                ps = ln.split()
                if len(ps) >= 1 + n_req and all(_INT_RE.match(x) for x in ps[:1 + n_req]):
                    conn = tuple(int(x) for x in ps[1:1 + n_req])
                    if kind == "quad4" and len(conn) == 4 and conn[2] == conn[3]:
                        elems.append((int(ps[0]), "tri3", part_id, conn[:3]))
                    else:
                        elems.append((int(ps[0]), kind, part_id, conn))
        elif b.root == "RUN" and b.lines and b.lines[0].split():
            end_time = float(b.lines[0].split()[0])
        elif b.root == "TFILE" and b.lines and b.lines[0].split():
            dt = float(b.lines[0].split()[0])

    for b in doc.blocks:
        if b.root == "BCS" and len(b.lines) >= 2:
            ps = b.lines[1].split()
            tra = ps[0] if ps else "111"
            gid = int(ps[-1]) if ps and _INT_RE.match(ps[-1]) else 0
            targs = grnods.get(gid, ())
            vals = {f"Displacement {k + 1}": 0.0 for k, ch in enumerate(tra[:3]) if ch == "1"}
            bcs.append(IrBoundaryCondition(id=b.block_id or 1, name=b.lines[0].strip() or "BCS",
                                           targets=targs, kind="fixed", values=vals))
        elif b.root == "INIVEL":
            unsupported.append(f"/{b.keyword} initial velocity block")

    mesh = IrMesh(nodes=nodes, elements=tuple(elems)) if nodes or elems else None
    study = IrStudy(kind="explicit", physics=("solid",), end_time=end_time, time_step=dt)
    return CanonicalModel(title=title, source_language="opencourant", mesh=mesh, materials=mats,
                          boundary_conditions=bcs, study=study), tuple(unsupported)


def from_ir(ir: CanonicalModel) -> tuple[RadDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    blocks: list[RadBlock] = [
        RadBlock("BEGIN", ("BEGIN",), (
            ir.title[:80],
            f"{2022:10d}{0:10d}",
            "                  kg                   m                   s",
            "                  kg                   m                   s",
        ), dummy),
    ]
    for mat in ir.materials:
        rho = float(mat.properties.get("Density", 7850.0))
        E = float(mat.properties.get("Youngs modulus", 2.1e11))
        nu = float(mat.properties.get("Poisson ratio", 0.3))
        blocks.append(RadBlock(f"MAT/ELAST/{mat.id}", ("MAT", "ELAST", str(mat.id)), (
            mat.name[:80],
            f"{rho:20.12e}",
            f"{E:20.12e}{nu:20.12e}",
        ), dummy))

    if ir.mesh is not None:
        nlines = [f"{nid:10d}{x:20.12e}{y:20.12e}{z:20.12e}" for nid, (x, y, z) in sorted(ir.mesh.nodes.items())]
        blocks.append(RadBlock("NODE", ("NODE",), tuple(nlines), dummy))
        by_part: dict[tuple[int, str], list[tuple[int, tuple[int, ...]]]] = {}
        for eid, kind, part, conn in ir.mesh.elements:
            rad_kw = _KIND_TO_RAD.get(kind)
            if rad_kw is None:
                unsupported.append(f"Element kind '{kind}' not mapped to OpenCourant/Radioss")
                continue
            if kind == "tri3":
                conn = (conn[0], conn[1], conn[2], conn[2])
            by_part.setdefault((part, rad_kw), []).append((eid, conn))
        mid = ir.materials[0].id if ir.materials else 1
        for (part, rad_kw), erows in sorted(by_part.items()):
            pk = "SHELL" if rad_kw == "SHELL" else "SOLID"
            blocks.append(RadBlock(f"PROP/{pk}/{part}", ("PROP", pk, str(part)), (f"Part {part}", f"{24:10d}{0:10d}"), dummy))
            blocks.append(RadBlock(f"PART/{part}", ("PART", str(part)), (f"Part {part}", f"{part:10d}{mid:10d}{0:10d}"), dummy))
            el_lines = tuple(f"{eid:10d}" + "".join(f"{n:10d}" for n in conn) for eid, conn in erows)
            blocks.append(RadBlock(f"{rad_kw}/{part}", (rad_kw, str(part)), el_lines, dummy))

    for idx_bc, bc in enumerate(ir.boundary_conditions, 1):
        int_targs = [t for t in bc.targets if isinstance(t, int)]
        if bc.kind == "fixed" and int_targs:
            row = "".join(f"{t:10d}" for t in int_targs[:10])
            blocks.append(RadBlock(f"GRNOD/NODE/{idx_bc}", ("GRNOD", "NODE", str(idx_bc)), (bc.name[:80], row), dummy))
            blocks.append(RadBlock(f"BCS/{idx_bc}", ("BCS", str(idx_bc)), (bc.name[:80], f"   111 111{0:10d}{idx_bc:10d}"), dummy))
        else:
            unsupported.append(f"Boundary Condition '{bc.name}' (kind={bc.kind}) not mapped to /BCS")

    blocks.append(RadBlock("END", ("END",), (), dummy))
    return RadDocument("starter", tuple(blocks), dummy), tuple(unsupported)


class OpenCourantDriver:
    name = "opencourant"
    aliases = ("rad", "radioss", "openradioss")
    extensions = (".rad",)
    grammar_file = "opencourant_rad.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[RadDocument]:
        return parse(text, source, validate=validate)

    def validate(self, ast: RadDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_ast(ast, source)

    def render(self, ast: RadDocument) -> str:
        return render(ast)

    def to_ir(self, ast: RadDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[RadDocument, tuple[str, ...]]:
        return from_ir(ir)
