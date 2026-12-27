"""Canonical lexer, parser, validator, renderer, and IR bridge for NASTRAN BDF / DAT / NAS decks.

Supports Executive Control, Case Control, and Bulk Data in all three NASTRAN card formats:
  - Small-field fixed width (8-character columns, fields 1..10)
  - Large-field fixed width (16-character columns, CARD* + * continuation)
  - Free-field comma-separated (CARD,f1,f2,...)
  - Explicit (+CONT / *CONT) and implicit (leading blanks) continuations
  - NASTRAN shorthand exponents (e.g. 1.5-3 -> 1.5e-3, -2.+4 -> -2.0e4)

Grammar specification: `docs/modules/reference/examples/grammars/nastran_bdf.ebnf`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrBody, IrBoundaryCondition, IrMaterial, IrMesh, IrStudy

_INT_RE = re.compile(r"^[+-]?\d+$")
_STD_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")
_NAS_SHORT_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))([+-]\d+)$")

_ELEM_NODE_SLICES: dict[str, tuple[str, int]] = {
    "CTRIA3": ("tri3", 3),
    "CQUAD4": ("quad4", 4),
    "CTETRA": ("tet4", 4),
    "CHEXA": ("hex8", 8),
    "CHEXA1": ("hex8", 8),
    "CHEXA2": ("hex8", 8),
    "CPENTA": ("wedge6", 6),
    "CWEDGE": ("wedge6", 6),
    "CROD": ("line2", 2),
    "CBAR": ("line2", 2),
    "CBEAM": ("line2", 2),
}
_KIND_TO_NAS_CARD = {"tri3": "CTRIA3", "quad4": "CQUAD4", "tet4": "CTETRA", "hex8": "CHEXA", "wedge6": "CPENTA", "line2": "CROD"}


def parse_nastran_float(text: str) -> float | None:
    s = text.strip()
    if not s:
        return None
    if _STD_FLOAT_RE.match(s):
        return float(s.replace("D", "e").replace("d", "e"))
    m = _NAS_SHORT_RE.match(s)
    if m:
        return float(f"{m.group(1)}e{m.group(2)}")
    return None


def parse_nastran_int(text: str) -> int | None:
    s = text.strip()
    return int(s) if _INT_RE.match(s) else None


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class NastranLine:
    text: str
    key: str
    value: str
    span: Span


@dataclass(frozen=True)
class BulkCard:
    name: str                       # uppercase card name without trailing '*'
    fmt: str                        # "small" | "large" | "free"
    fields: tuple[str, ...]         # data fields (excluding card name and continuation markers)
    span: Span


@dataclass(frozen=True)
class NastranDocument:
    executive: tuple[NastranLine, ...]
    case_control: tuple[NastranLine, ...]
    bulk: tuple[BulkCard, ...]
    includes: tuple[str, ...]
    has_cend: bool
    has_begin_bulk: bool
    has_enddata: bool
    span: Span

    def cards(self, name: str) -> tuple[BulkCard, ...]:
        up = name.upper()
        return tuple(c for c in self.bulk if c.name == up)


# --------------------------------------------------------------------------- Lexer
def _split_fixed_8(line: str) -> list[str]:
    padded = line.ljust(80)
    return [padded[k:k + 8].strip() for k in range(0, 80, 8)]


def _split_fixed_16(line: str) -> list[str]:
    padded = line.ljust(80)
    return [padded[0:8].strip(), padded[8:24].strip(), padded[24:40].strip(),
            padded[40:56].strip(), padded[56:72].strip(), padded[72:80].strip()]


def tokenize(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    toks: list[Token] = []
    diags: list[Diagnostic] = []
    off = 0
    in_bulk = False
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        s = body.strip()
        if not s:
            if len(raw) > len(body):
                toks.append(Token("NEWLINE", raw[len(body):], idx.span(off + len(body), off + len(raw))))
            off += len(raw)
            continue
        if s.startswith("$"):
            toks.append(Token("COMMENT", body, idx.span(off, off + len(body))))
        else:
            up = s.upper()
            if up.startswith("BEGIN") and "BULK" in up.split():
                in_bulk = True
                toks.append(Token("BEGIN_BULK", s, idx.span(off, off + len(body))))
            elif up == "CEND" or up.startswith("CEND "):
                toks.append(Token("CEND", "CEND", idx.span(off, off + len(body))))
            elif up == "ENDDATA" or up.startswith("ENDDATA "):
                toks.append(Token("ENDDATA", "ENDDATA", idx.span(off, off + len(body))))
            elif not in_bulk:
                toks.append(Token("CTRL_LINE", s, idx.span(off, off + len(body))))
            else:
                code_part = body.split("$", 1)[0]
                if "," in code_part:
                    pos = 0
                    for part in code_part.split(","):
                        if part.strip():
                            p0 = code_part.find(part.strip(), pos)
                            toks.append(Token("FIELD", part.strip(), idx.span(off + p0, off + p0 + len(part.strip()))))
                        pos += len(part) + 1
                else:
                    is_large = code_part[:8].strip().endswith("*") or code_part.startswith("*")
                    slices = [(0, 8), (8, 24), (24, 40), (40, 56), (56, 72), (72, 80)] if is_large else [(k, k + 8) for k in range(0, 80, 8)]
                    for a, b in slices:
                        seg = code_part[a:b]
                        if seg.strip():
                            p0 = a + (len(seg) - len(seg.lstrip()))
                            toks.append(Token("FIELD", seg.strip(), idx.span(off + p0, off + p0 + len(seg.strip()))))
        if len(raw) > len(body):
            toks.append(Token("NEWLINE", raw[len(body):], idx.span(off + len(body), off + len(raw))))
        off += len(raw)
    toks.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(toks), tuple(diags)


# --------------------------------------------------------------------------- Parser
def _parse_ctrl_line(text: str, span: Span) -> NastranLine:
    clean = text.split("$", 1)[0].strip()
    if "=" in clean:
        k, _, v = clean.partition("=")
        return NastranLine(clean, k.strip().upper(), v.strip(), span)
    parts = clean.split(None, 1)
    return NastranLine(clean, parts[0].upper() if parts else "", parts[1].strip() if len(parts) > 1 else "", span)


def parse(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[NastranDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    # Detect whether deck has Executive/Case control or is pure Bulk Data
    has_cend = any(ln.split("$", 1)[0].strip().upper() == "CEND" for ln in lines)
    has_begin_bulk = any(re.match(r"^\s*BEGIN\s+BULK\b", ln.split("$", 1)[0], re.IGNORECASE) for ln in lines)
    has_enddata = False

    exec_lines: list[NastranLine] = []
    case_lines: list[NastranLine] = []
    includes: list[str] = []
    bulk_cards: list[BulkCard] = []

    section = "exec" if has_cend else ("case" if has_begin_bulk else "bulk")
    pending_cont: str | None = None

    for i, raw in enumerate(lines):
        body = raw.rstrip("\r\n")
        sp = idx.span(offsets[i], offsets[i] + len(body))
        code = body.split("$", 1)[0]
        stripped = code.strip()
        if not stripped:
            continue
        up = stripped.upper()

        if section == "exec":
            if up == "CEND" or up.startswith("CEND "):
                section = "case"
                continue
            exec_lines.append(_parse_ctrl_line(stripped, sp))
            continue

        if section == "case":
            if re.match(r"^BEGIN\s+BULK\b", up):
                section = "bulk"
                continue
            case_lines.append(_parse_ctrl_line(stripped, sp))
            continue

        # Bulk Data section
        if up == "ENDDATA" or up.startswith("ENDDATA "):
            has_enddata = True
            break
        if up.startswith("INCLUDE"):
            m = re.match(r"^INCLUDE\s+['\"]([^'\"]+)['\"]", stripped, re.IGNORECASE)
            includes.append(m.group(1) if m else stripped[7:].strip())
            continue

        # Free-field comma-separated card
        if "," in code:
            raw_fields = [f.strip() for f in code.split(",")]
            first = raw_fields[0]
            is_cont = (first == "" or first.startswith("+") or first.startswith("*") or (pending_cont and first == pending_cont))
            if is_cont:
                if not bulk_cards:
                    diags.append(Diagnostic("error", "BDF004", f"orphan continuation line '{stripped}' with no parent card", sp))
                    continue
                prev = bulk_cards[-1]
                # Drop trailing continuation marker if present at field 9
                cont_fields = raw_fields[1:9]
                pending_cont = raw_fields[9] if len(raw_fields) > 9 and raw_fields[9] else None
                bulk_cards[-1] = BulkCard(prev.name, prev.fmt, prev.fields + tuple(cont_fields), prev.span.merge(sp))
            else:
                card_name = first.rstrip("*").upper()
                data = raw_fields[1:9]
                pending_cont = raw_fields[9] if len(raw_fields) > 9 and raw_fields[9] else None
                bulk_cards.append(BulkCard(card_name, "free", tuple(data), sp))
            continue

        # Fixed-field (small 8-char or large 16-char)
        if len(code.rstrip()) > 80:
            diags.append(Diagnostic("warning", "BDF001", f"fixed-field Bulk Data line exceeds 80 columns ({len(code.rstrip())} chars)", sp))
        col1 = code[:8].strip()
        is_large = col1.endswith("*") or col1.startswith("*")
        is_cont = (col1 == "" or col1.startswith("+") or col1.startswith("*") or (pending_cont is not None and col1 == pending_cont))
        if is_cont:
            if not bulk_cards:
                diags.append(Diagnostic("error", "BDF004", f"orphan continuation line '{stripped}' with no parent card", sp))
                continue
            prev = bulk_cards[-1]
            if is_large or prev.fmt == "large":
                cols = _split_fixed_16(code)
                new_fields = cols[1:5]
                pending_cont = cols[5] or None
            else:
                cols = _split_fixed_8(code)
                new_fields = cols[1:9]
                pending_cont = cols[9] or None
            bulk_cards[-1] = BulkCard(prev.name, prev.fmt, prev.fields + tuple(new_fields), prev.span.merge(sp))
        else:
            if is_large:
                cols = _split_fixed_16(code)
                card_name = cols[0].rstrip("*").upper()
                data = cols[1:5]
                pending_cont = cols[5] or None
                fmt = "large"
            else:
                cols = _split_fixed_8(code)
                card_name = cols[0].upper()
                data = cols[1:9]
                pending_cont = cols[9] or None
                fmt = "small"
            if not re.match(r"^[A-Z][A-Z0-9]*$", card_name):
                diags.append(Diagnostic("error", "BDF005", f"invalid Bulk Data card name '{card_name}'", sp))
            bulk_cards.append(BulkCard(card_name, fmt, tuple(data), sp))

    if has_cend and not has_begin_bulk:
        diags.append(Diagnostic("error", "BDF002", "deck has CEND without 'BEGIN BULK'", idx.span(0, min(len(text), 40))))

    doc = NastranDocument(
        executive=tuple(exec_lines), case_control=tuple(case_lines), bulk=tuple(bulk_cards),
        includes=tuple(includes), has_cend=has_cend, has_begin_bulk=has_begin_bulk,
        has_enddata=has_enddata, span=idx.span(0, len(text)),
    )
    if validate:
        diags.extend(validate_ast(doc, source))
    return ParseResult(language="nastran", ast=doc, tokens=tokens, diagnostics=tuple(diags))


# --------------------------------------------------------------------------- Static Validator
def validate_ast(doc: NastranDocument, source: str = "<string>") -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    if doc.bulk and not doc.has_enddata and doc.has_begin_bulk:
        diags.append(Diagnostic("warning", "BDF003", "Bulk Data section is missing 'ENDDATA' terminator", doc.span))

    grid_ids: set[int] = set()
    mat_ids: set[int] = set()
    prop_ids: set[int] = set()

    def f_at(card: BulkCard, idx_f: int) -> str:
        return card.fields[idx_f].strip() if idx_f < len(card.fields) else ""

    for c in doc.bulk:
        if c.name == "GRID":
            gid = parse_nastran_int(f_at(c, 0))
            if gid is None or gid <= 0:
                diags.append(Diagnostic("error", "BDF005", f"GRID has invalid ID '{f_at(c, 0)}'", c.span))
            else:
                grid_ids.add(gid)
            for k, axis in ((2, "X1"), (3, "X2"), (4, "X3")):
                raw = f_at(c, k)
                if raw and parse_nastran_float(raw) is None:
                    diags.append(Diagnostic("error", "BDF005", f"GRID {gid}: invalid coordinate {axis}='{raw}'", c.span))
        elif c.name in ("MAT1", "MAT4"):
            mid = parse_nastran_int(f_at(c, 0))
            if mid is None or mid <= 0:
                diags.append(Diagnostic("error", "BDF005", f"{c.name} has invalid MID '{f_at(c, 0)}'", c.span))
            else:
                mat_ids.add(mid)
            for k in range(1, min(len(c.fields), 5)):
                raw = f_at(c, k)
                if raw and parse_nastran_float(raw) is None:
                    diags.append(Diagnostic("error", "BDF005", f"{c.name} {mid}: non-numeric field {k + 2}='{raw}'", c.span))
        elif c.name in ("PSHELL", "PSOLID", "PROD", "PBAR", "PBEAM"):
            pid = parse_nastran_int(f_at(c, 0))
            if pid is None or pid <= 0:
                diags.append(Diagnostic("error", "BDF005", f"{c.name} has invalid PID '{f_at(c, 0)}'", c.span))
            else:
                prop_ids.add(pid)

    # Cross-reference checks
    for c in doc.bulk:
        if c.name in ("PSHELL", "PSOLID", "PROD", "PBAR", "PBEAM") and mat_ids:
            mid = parse_nastran_int(f_at(c, 1))
            if mid is not None and mid not in mat_ids:
                diags.append(Diagnostic("error", "BDF006", f"{c.name} references undefined material MID={mid}", c.span))
        elif c.name in _ELEM_NODE_SLICES:
            _kind, n_req = _ELEM_NODE_SLICES[c.name]
            eid = parse_nastran_int(f_at(c, 0))
            pid = parse_nastran_int(f_at(c, 1))
            if eid is None:
                diags.append(Diagnostic("error", "BDF005", f"{c.name} has invalid EID '{f_at(c, 0)}'", c.span))
            if pid is not None and prop_ids and pid not in prop_ids:
                diags.append(Diagnostic("error", "BDF006", f"{c.name} {eid} references undefined property PID={pid}", c.span))
            nids = [parse_nastran_int(f_at(c, k)) for k in range(2, 2 + n_req)]
            if any(x is None for x in nids):
                diags.append(Diagnostic("error", "BDF005", f"{c.name} {eid} requires {n_req} integer grid IDs", c.span))
            elif grid_ids:
                missing = [x for x in nids if x not in grid_ids]
                if missing:
                    diags.append(Diagnostic("error", "BDF006", f"{c.name} {eid} references undefined GRID(s) {missing}", c.span))
        elif c.name in ("SPC", "FORCE"):
            gid = parse_nastran_int(f_at(c, 1))
            if gid is not None and grid_ids and gid not in grid_ids:
                diags.append(Diagnostic("error", "BDF006", f"{c.name} references undefined GRID {gid}", c.span))
    return tuple(diags)


# --------------------------------------------------------------------------- Renderer
def render(doc: NastranDocument) -> str:
    out: list[str] = []
    for ln in doc.executive:
        out.append(ln.text)
    if doc.has_cend or doc.executive:
        out.append("CEND")
    for ln in doc.case_control:
        out.append(ln.text)
    if doc.has_begin_bulk or doc.case_control or doc.executive:
        out.append("BEGIN BULK")
    for inc in doc.includes:
        out.append(f"INCLUDE '{inc}'")
    for c in doc.bulk:
        # Trim trailing empty fields
        fs = list(c.fields)
        while fs and fs[-1] == "":
            fs.pop()
        if len(fs) <= 8:
            out.append(",".join([c.name, *fs]))
        else:
            out.append(",".join([c.name, *fs[:8]]))
            for k in range(8, len(fs), 8):
                out.append("," + ",".join(fs[k:k + 8]))
    if doc.has_enddata or doc.bulk:
        out.append("ENDDATA")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- IR Lowering / Emission
def to_ir(doc: NastranDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    nodes: dict[int, tuple[float, float, float]] = {}
    elems: list[tuple[int, str, int, tuple[int, ...]]] = []
    mats: list[IrMaterial] = []
    bodies: list[IrBody] = []
    bcs: list[IrBoundaryCondition] = []
    prop_to_mat: dict[int, int] = {}

    study_kind = "stationary"
    physics: set[str] = {"solid"}
    title = "ElmerStudio"
    eigen_modes: int | None = None

    for ln in doc.executive:
        if ln.key == "SOL":
            if ln.value.startswith("3") or ln.value.startswith("103"):
                study_kind = "eigen"
            elif ln.value.startswith("109") or ln.value.startswith("112"):
                study_kind = "transient"
        elif ln.key == "APP" and "HEAT" in ln.value.upper():
            physics = {"heat"}
    for ln in doc.case_control:
        if ln.key == "TITLE":
            title = ln.value

    def f_at(c: BulkCard, k: int) -> str:
        return c.fields[k].strip() if k < len(c.fields) else ""

    bc_id = 1
    for c in doc.bulk:
        if c.name == "GRID":
            gid = parse_nastran_int(f_at(c, 0))
            if gid is not None:
                x = parse_nastran_float(f_at(c, 2)) or 0.0
                y = parse_nastran_float(f_at(c, 3)) or 0.0
                z = parse_nastran_float(f_at(c, 4)) or 0.0
                nodes[gid] = (x, y, z)
        elif c.name == "MAT1":
            mid = parse_nastran_int(f_at(c, 0)) or 1
            props: dict[str, float | str] = {}
            for k, name in ((1, "Youngs modulus"), (2, "Shear modulus"), (3, "Poisson ratio"), (4, "Density")):
                v = parse_nastran_float(f_at(c, k))
                if v is not None:
                    props[name] = v
            mats.append(IrMaterial(id=mid, name=f"MAT1 {mid}", properties=props))
        elif c.name == "MAT4":
            mid = parse_nastran_int(f_at(c, 0)) or 1
            props = {}
            for k, name in ((1, "Heat Conductivity"), (2, "Heat Capacity"), (3, "Density")):
                v = parse_nastran_float(f_at(c, k))
                if v is not None:
                    props[name] = v
            mats.append(IrMaterial(id=mid, name=f"MAT4 {mid}", properties=props))
            physics.add("heat")
        elif c.name in ("PSHELL", "PSOLID"):
            pid = parse_nastran_int(f_at(c, 0)) or 1
            mid = parse_nastran_int(f_at(c, 1))
            if mid is not None:
                prop_to_mat[pid] = mid
            bodies.append(IrBody(id=pid, name=f"{c.name} {pid}", material_id=mid, targets=(pid,)))
        elif c.name in _ELEM_NODE_SLICES:
            kind, n_req = _ELEM_NODE_SLICES[c.name]
            eid = parse_nastran_int(f_at(c, 0))
            pid = parse_nastran_int(f_at(c, 1)) or 1
            nids = tuple(x for x in (parse_nastran_int(f_at(c, k)) for k in range(2, 2 + n_req)) if x is not None)
            if eid is not None and len(nids) == n_req:
                elems.append((eid, kind, pid, nids))
        elif c.name == "SPC1":
            dofs = f_at(c, 1)
            targs = tuple(x for x in (parse_nastran_int(f) for f in c.fields[2:]) if x is not None)
            vals = {f"Displacement {d}": 0.0 for d in dofs if d in "123"}
            bcs.append(IrBoundaryCondition(id=bc_id, name=f"SPC1 {bc_id}", targets=targs, kind="fixed", values=vals))
            bc_id += 1
        elif c.name == "SPC":
            gid = parse_nastran_int(f_at(c, 1))
            dofs = f_at(c, 2)
            val = parse_nastran_float(f_at(c, 3)) or 0.0
            vals = {f"Displacement {d}": val for d in dofs if d in "123"}
            bcs.append(IrBoundaryCondition(id=bc_id, name=f"SPC {bc_id}", targets=(gid,) if gid else (), kind="displacement", values=vals))
            bc_id += 1
        elif c.name == "FORCE":
            gid = parse_nastran_int(f_at(c, 1))
            mag = parse_nastran_float(f_at(c, 3)) or 0.0
            fx = mag * (parse_nastran_float(f_at(c, 4)) or 0.0)
            fy = mag * (parse_nastran_float(f_at(c, 5)) or 0.0)
            fz = mag * (parse_nastran_float(f_at(c, 6)) or 0.0)
            bcs.append(IrBoundaryCondition(id=bc_id, name=f"FORCE {bc_id}", targets=(gid,) if gid else (),
                                           kind="force", values={"Force 1": fx, "Force 2": fy, "Force 3": fz}))
            bc_id += 1
        elif c.name == "EIGRL":
            nd = parse_nastran_int(f_at(c, 3))
            if nd:
                eigen_modes = nd
        elif c.name not in ("PARAM", "EIGR", "TEMP", "GRAV"):
            unsupported.append(f"NASTRAN Bulk Data card '{c.name}'")

    mesh = IrMesh(nodes=nodes, elements=tuple(elems)) if nodes or elems else None
    model = CanonicalModel(
        title=title, source_language="nastran", mesh=mesh, materials=mats, bodies=bodies,
        boundary_conditions=bcs,
        study=IrStudy(kind=study_kind, physics=tuple(sorted(physics)), eigen_modes=eigen_modes),
    )
    return model, tuple(unsupported)


def from_ir(ir: CanonicalModel) -> tuple[NastranDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    sol = 3 if ir.study.kind == "eigen" else 1
    exec_lines = [NastranLine(f"ID {ir.title[:8]},FEM", "ID", f"{ir.title[:8]},FEM", dummy),
                  NastranLine(f"SOL {sol},0", "SOL", f"{sol},0", dummy),
                  NastranLine("TIME 10", "TIME", "10", dummy)]
    case_lines = [NastranLine(f"TITLE = {ir.title}", "TITLE", ir.title, dummy)]
    if any(bc.kind in ("fixed", "displacement") for bc in ir.boundary_conditions):
        case_lines.append(NastranLine("SPC = 1", "SPC", "1", dummy))
    if any(bc.kind == "force" for bc in ir.boundary_conditions):
        case_lines.append(NastranLine("LOAD = 1", "LOAD", "1", dummy))
    case_lines.append(NastranLine("DISP = ALL", "DISP", "ALL", dummy))

    cards: list[BulkCard] = []
    for mat in ir.materials:
        E = mat.properties.get("Youngs modulus") or mat.properties.get("E")
        nu = mat.properties.get("Poisson ratio") or mat.properties.get("nu")
        rho = mat.properties.get("Density") or mat.properties.get("rho")
        k_th = mat.properties.get("Heat Conductivity")
        if E is not None or nu is not None:
            cards.append(BulkCard("MAT1", "free", (str(mat.id), f"{float(E):.6g}" if E is not None else "", "",
                                                   f"{float(nu):.6g}" if nu is not None else "",
                                                   f"{float(rho):.6g}" if rho is not None else ""), dummy))
        elif k_th is not None:
            cards.append(BulkCard("MAT4", "free", (str(mat.id), f"{float(k_th):.6g}"), dummy))
        else:
            unsupported.append(f"Material '{mat.name}': properties {sorted(mat.properties)} not mapped to MAT1/MAT4")

    if ir.mesh is not None:
        used_pids = sorted({reg for _, _, reg, _ in ir.mesh.elements})
        default_mid = ir.materials[0].id if ir.materials else 1
        is_3d = any(k in ("tet4", "hex8", "wedge6") for _, k, _, _ in ir.mesh.elements)
        for pid in used_pids:
            if is_3d:
                cards.append(BulkCard("PSOLID", "free", (str(pid), str(default_mid)), dummy))
            else:
                cards.append(BulkCard("PSHELL", "free", (str(pid), str(default_mid), "1.0"), dummy))
        for nid, (x, y, z) in sorted(ir.mesh.nodes.items()):
            cards.append(BulkCard("GRID", "free", (str(nid), "", f"{x:.6g}", f"{y:.6g}", f"{z:.6g}"), dummy))
        for eid, kind, pid, conn in ir.mesh.elements:
            cname = _KIND_TO_NAS_CARD.get(kind)
            if cname is None:
                unsupported.append(f"Element kind '{kind}' has no NASTRAN card mapping")
                continue
            cards.append(BulkCard(cname, "free", (str(eid), str(pid), *(str(n) for n in conn)), dummy))

    for bc in ir.boundary_conditions:
        int_targs = [t for t in bc.targets if isinstance(t, int)]
        if bc.kind == "fixed" and int_targs:
            cards.append(BulkCard("SPC1", "free", ("1", "123", *(str(t) for t in int_targs[:6])), dummy))
        elif bc.kind == "force" and int_targs:
            fx = float(bc.values.get("Force 1", 0.0))
            fy = float(bc.values.get("Force 2", 0.0))
            fz = float(bc.values.get("Force 3", 0.0))
            for t in int_targs:
                cards.append(BulkCard("FORCE", "free", ("1", str(t), "0", "1.0", f"{fx:.6g}", f"{fy:.6g}", f"{fz:.6g}"), dummy))
        else:
            unsupported.append(f"Boundary Condition '{bc.name}' (kind={bc.kind}) not mapped to NASTRAN card")

    doc = NastranDocument(tuple(exec_lines), tuple(case_lines), tuple(cards), (), True, True, True, dummy)
    return doc, tuple(unsupported)


class NastranDriver:
    name = "nastran"
    aliases = ("bdf", "nas", "nastran-bdf")
    extensions = (".bdf", ".dat", ".nas")
    grammar_file = "nastran_bdf.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[NastranDocument]:
        return parse(text, source, validate=validate)

    def validate(self, ast: NastranDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_ast(ast, source)

    def render(self, ast: NastranDocument) -> str:
        return render(ast)

    def to_ir(self, ast: NastranDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[NastranDocument, tuple[str, ...]]:
        return from_ir(ir)
