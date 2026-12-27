"""Canonical lexer, parser, validator, renderer, and IR bridge for ElmerSolver `.sif` files.

Grammar specification: `docs/modules/reference/examples/grammars/sif.ebnf`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from .base import Diagnostic, LineIndex, ParseResult, Span, Token
from .ir import CanonicalModel, IrBody, IrBoundaryCondition, IrEquation, IrMaterial, IrParameter, IrStudy

SINGLETON_SECTIONS = frozenset({"header", "simulation", "constants", "run control"})
NUMBERED_SECTIONS = frozenset({
    "body", "equation", "solver", "material", "body force",
    "initial condition", "boundary condition", "component",
})
ALL_SECTIONS = SINGLETON_SECTIONS | NUMBERED_SECTIONS
TYPE_KEYWORDS = frozenset({"real", "integer", "logical", "string", "file", "variable", "equals", "size"})
CHECK_MODES = frozenset({"warn", "abort", "ignore", "silent"})

_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_ARRAY_KEY_RE = re.compile(r"^(.+?)\s*\(\s*([0-9,\s]+)\s*\)$")

_CANONICAL_SECTION_NAME = {
    "header": "Header",
    "simulation": "Simulation",
    "constants": "Constants",
    "run control": "Run Control",
    "body": "Body",
    "equation": "Equation",
    "solver": "Solver",
    "material": "Material",
    "body force": "Body Force",
    "initial condition": "Initial Condition",
    "boundary condition": "Boundary Condition",
    "component": "Component",
}

_SOLVER_KW_SECTION = {
    "simulation": "simulation",
    "constants": "constants",
    "body": "body",
    "equation": "equation",
    "solver": "solver",
    "material": "material",
    "body force": "bodyforce",
    "initial condition": "ic",
    "boundary condition": "bc",
}


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class SifDirective:
    kind: str                       # "check_keywords" | "include" | "matc"
    text: str
    value: str
    span: Span


@dataclass(frozen=True)
class SifAssignment:
    key: str
    dims: tuple[int, ...]
    value_type: str                 # "" | "Real" | "Integer" | "Logical" | "String" | "File" | "Variable" | "Equals" | "MATC" | "Procedure"
    raw_value: str
    values: tuple[str, ...]
    table_rows: tuple[tuple[str, ...], ...]
    span: Span


@dataclass(frozen=True)
class SifSection:
    kind: str                       # canonical title e.g. "Boundary Condition"
    section_id: int | None
    items: tuple[SifAssignment | SifDirective, ...]
    span: Span


@dataclass(frozen=True)
class SifDocument:
    items: tuple[SifDirective | SifSection, ...]
    span: Span

    def sections(self, kind: str | None = None) -> tuple[SifSection, ...]:
        k_low = kind.lower() if kind else None
        return tuple(
            s for s in self.items
            if isinstance(s, SifSection) and (k_low is None or s.kind.lower() == k_low)
        )


# --------------------------------------------------------------------------- Lexer
def _scan_line_tokens(line: str, line_start: int, idx: LineIndex) -> tuple[list[Token], list[Diagnostic]]:
    tokens: list[Token] = []
    diags: list[Diagnostic] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch in " \t":
            i += 1
            continue
        if ch in "!#":
            tokens.append(Token("COMMENT", line[i:], idx.span(line_start + i, line_start + n)))
            break
        if ch in "\"'":
            q = ch
            j = i + 1
            while j < n and line[j] != q:
                if line[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j >= n:
                sp = idx.span(line_start + i, line_start + n)
                diags.append(Diagnostic("error", "SIF008", f"unterminated string literal ({q})", sp,
                                        hint=f"close the string with {q}"))
                tokens.append(Token("STRING", line[i:], sp))
                break
            tokens.append(Token("STRING", line[i:j + 1], idx.span(line_start + i, line_start + j + 1)))
            i = j + 1
            continue
        if ch in "=();,$":
            kind = {"=": "EQ", "(": "LPAREN", ")": "RPAREN", ";": "SEMI", ",": "COMMA", "$": "DOLLAR"}[ch]
            tokens.append(Token(kind, ch, idx.span(line_start + i, line_start + i + 1)))
            if ch == "$":
                rest = line[i + 1:].strip()
                if rest:
                    r0 = line.find(rest, i + 1)
                    tokens.append(Token("MATC_BODY", rest, idx.span(line_start + r0, line_start + r0 + len(rest))))
                break
            i += 1
            continue
        j = i
        while j < n and line[j] not in " \t!#\"'=();,":
            j += 1
        word = line[i:j]
        sp = idx.span(line_start + i, line_start + j)
        if _INT_RE.match(word):
            kind = "INT"
        elif _NUM_RE.match(word):
            kind = "NUMBER"
        else:
            kind = "WORD"
        tokens.append(Token(kind, word, sp))
        i = j
    return tokens, diags


def tokenize(text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    idx = LineIndex(text, source)
    all_tokens: list[Token] = []
    diags: list[Diagnostic] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        body = raw_line.rstrip("\r\n")
        line_toks, line_diags = _scan_line_tokens(body, offset, idx)
        all_tokens.extend(line_toks)
        diags.extend(line_diags)
        nl_len = len(raw_line) - len(body)
        if nl_len:
            all_tokens.append(Token("NEWLINE", raw_line[len(body):], idx.span(offset + len(body), offset + len(raw_line))))
        offset += len(raw_line)
    all_tokens.append(Token("EOF", "", idx.span(len(text), len(text))))
    return tuple(all_tokens), tuple(diags)


# --------------------------------------------------------------------------- Parser
def _strip_inline_comment(line: str) -> str:
    in_q: str | None = None
    for i, ch in enumerate(line):
        if in_q:
            if ch == in_q:
                in_q = None
        elif ch in "\"'":
            in_q = ch
        elif ch in "!#":
            return line[:i]
    return line


def _split_rhs_atoms(rhs: str) -> tuple[str, ...]:
    out: list[str] = []
    n = len(rhs)
    i = 0
    while i < n:
        while i < n and rhs[i] in " \t":
            i += 1
        if i >= n:
            break
        if rhs[i] in "\"'":
            q = rhs[i]
            j = i + 1
            while j < n and rhs[j] != q:
                j += 1
            out.append(rhs[i:min(j + 1, n)])
            i = j + 1
        else:
            j = i
            while j < n and rhs[j] not in " \t":
                j += 1
            out.append(rhs[i:j])
            i = j
    return tuple(out)


def _match_section_header(clean: str) -> tuple[str, int | None, str | None] | None:
    """Return (canonical_kind, section_id_or_None, error_msg_or_None) if *clean* looks like a section header."""
    words = clean.split()
    if not words:
        return None
    low = " ".join(w.lower() for w in words)
    if low in SINGLETON_SECTIONS:
        return _CANONICAL_SECTION_NAME[low], None, None
    if low in NUMBERED_SECTIONS:
        return _CANONICAL_SECTION_NAME[low], None, f"section '{_CANONICAL_SECTION_NAME[low]}' requires an integer id"
    if len(words) >= 2:
        prefix = " ".join(w.lower() for w in words[:-1])
        if prefix in NUMBERED_SECTIONS:
            if _INT_RE.match(words[-1]):
                return _CANONICAL_SECTION_NAME[prefix], int(words[-1]), None
            return _CANONICAL_SECTION_NAME[prefix], None, f"invalid section id '{words[-1]}' for '{_CANONICAL_SECTION_NAME[prefix]}'"
        if prefix in SINGLETON_SECTIONS:
            return _CANONICAL_SECTION_NAME[prefix], None, f"section '{_CANONICAL_SECTION_NAME[prefix]}' must not have an id"
    return None


def _parse_assignment_line(clean: str, span: Span, diags: list[Diagnostic]) -> SifAssignment:
    lhs, _, rhs = clean.partition("=")
    lhs_s = lhs.strip()
    rhs_s = rhs.strip()
    if not lhs_s:
        diags.append(Diagnostic("error", "SIF006", "missing keyword on left-hand side of '='", span))
    if not rhs_s:
        diags.append(Diagnostic("error", "SIF006", f"missing value after '=' for '{lhs_s}'", span))
    dims: tuple[int, ...] = ()
    key = lhs_s
    m = _ARRAY_KEY_RE.match(lhs_s)
    if m:
        key = m.group(1).strip()
        try:
            dims = tuple(int(p.strip()) for p in m.group(2).split(",") if p.strip())
        except ValueError:
            diags.append(Diagnostic("error", "SIF006", f"invalid array dimension specification in '{lhs_s}'", span))
    atoms = _split_rhs_atoms(rhs_s)
    vtype = ""
    values = atoms
    if atoms:
        first_low = atoms[0].lower()
        if first_low == "real" and len(atoms) >= 2 and atoms[1].lower() in ("matc", "procedure"):
            vtype = "MATC" if atoms[1].lower() == "matc" else "Procedure"
            values = atoms[2:]
        elif first_low in ("matc", "procedure"):
            vtype = "MATC" if first_low == "matc" else "Procedure"
            values = atoms[1:]
        elif first_low in TYPE_KEYWORDS:
            vtype = atoms[0].capitalize()
            values = atoms[1:]
            if vtype == "Logical" and values and values[0].lower() not in ("true", "false"):
                diags.append(Diagnostic("error", "SIF007", f"Logical value must be True or False, got '{values[0]}'", span))
    return SifAssignment(key=key, dims=dims, value_type=vtype, raw_value=rhs_s, values=values, table_rows=(), span=span)


def parse(text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[SifDocument]:
    idx = LineIndex(text, source)
    tokens, lex_diags = tokenize(text, source)
    diags: list[Diagnostic] = list(lex_diags)
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    top_items: list[SifDirective | SifSection] = []
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i].rstrip("\r\n")
        sp = idx.span(offsets[i], offsets[i] + len(raw))
        stripped = raw.strip()
        if not stripped or stripped[0] in "!#":
            i += 1
            continue
        if stripped.startswith("$"):
            top_items.append(SifDirective("matc", stripped, stripped[1:].strip(), sp))
            i += 1
            continue
        clean = _strip_inline_comment(raw).strip()
        if not clean:
            i += 1
            continue
        low = clean.lower()
        if low.startswith("check keywords"):
            rest = clean[len("check keywords"):].strip().strip('"').strip("'")
            if rest.lower() not in CHECK_MODES:
                diags.append(Diagnostic("error", "SIF005", f"invalid Check Keywords mode '{rest}'", sp,
                                        hint="use Warn, Abort, Ignore, or Silent"))
            top_items.append(SifDirective("check_keywords", clean, rest, sp))
            i += 1
            continue
        if low.startswith("include ") or low.startswith("include\t"):
            rest = clean.split(None, 1)[1].strip()
            top_items.append(SifDirective("include", clean, rest.strip('"').strip("'"), sp))
            i += 1
            continue
        if low == "end":
            diags.append(Diagnostic("error", "SIF002", "unexpected 'End' outside any section", sp))
            i += 1
            continue

        sec_match = _match_section_header(clean)
        if sec_match is None:
            if "=" in clean:
                diags.append(Diagnostic("error", "SIF005", f"assignment '{clean.split('=', 1)[0].strip()}' outside any section", sp,
                                        hint="place assignments inside a Simulation, Body, Material, Solver, or Boundary Condition block"))
            else:
                diags.append(Diagnostic("error", "SIF005", f"unrecognized top-level statement '{clean}'", sp))
            i += 1
            continue

        sec_kind, sec_id, err = sec_match
        if err:
            diags.append(Diagnostic("error", "SIF003", err, sp))
        sec_start = sp
        sec_items: list[SifAssignment | SifDirective] = []
        i += 1
        closed = False
        while i < n:
            braw = lines[i].rstrip("\r\n")
            bsp = idx.span(offsets[i], offsets[i] + len(braw))
            bstripped = braw.strip()
            if not bstripped or bstripped[0] in "!#":
                i += 1
                continue
            if bstripped.startswith("$"):
                sec_items.append(SifDirective("matc", bstripped, bstripped[1:].strip(), bsp))
                i += 1
                continue
            bclean = _strip_inline_comment(braw).strip()
            if not bclean:
                i += 1
                continue
            blow = bclean.lower()
            if blow == "end":
                sec_end = bsp
                closed = True
                i += 1
                break
            if sec_kind == "Header" and "=" not in bclean:
                h_low = bclean.lower()
                if h_low.startswith(("mesh db", "include path", "results directory", "check keywords")):
                    parts = _split_rhs_atoms(bclean)
                    sec_items.append(SifDirective("header_entry", bclean, " ".join(parts[2:] if len(parts) > 2 else parts[1:]), bsp))
                    i += 1
                    continue
            if blow.startswith("include ") or blow.startswith("include\t"):
                sec_items.append(SifDirective("include", bclean, bclean.split(None, 1)[1].strip().strip('"'), bsp))
                i += 1
                continue
            # Detect accidental unclosed section followed immediately by a new section header
            if "=" not in bclean and _match_section_header(bclean) is not None:
                diags.append(Diagnostic("error", "SIF001", f"unclosed section '{sec_kind}' before '{bclean}'", sec_start,
                                        hint="add 'End' before starting the next section"))
                sec_end = idx.span(offsets[i - 1], offsets[i - 1] + len(lines[i - 1].rstrip("\r\n")))
                closed = True
                break
            if "=" not in bclean:
                # Could be a continuation line of a preceding multi-line array/table assignment
                if sec_items and isinstance(sec_items[-1], SifAssignment):
                    prev = sec_items[-1]
                    row = _split_rhs_atoms(bclean)
                    sec_items[-1] = SifAssignment(
                        key=prev.key, dims=prev.dims, value_type=prev.value_type,
                        raw_value=prev.raw_value, values=prev.values,
                        table_rows=prev.table_rows + (row,), span=prev.span.merge(bsp),
                    )
                    i += 1
                    continue
                diags.append(Diagnostic("error", "SIF006", f"expected 'Keyword = Value' inside '{sec_kind}', got '{bclean}'", bsp))
                i += 1
                continue

            asgn = _parse_assignment_line(bclean, bsp, diags)
            i += 1
            # Handle multi-line tabular block vs single-line continuation (e.g. Variable ... \n Real MATC "...")
            if asgn.value_type == "Variable" and ";" not in asgn.raw_value:
                j = i
                while j < n and (not lines[j].strip() or lines[j].strip()[0] in "!#"):
                    j += 1
                if j < n:
                    nxt_raw = lines[j].rstrip("\r\n")
                    nxt_sp = idx.span(offsets[j], offsets[j] + len(nxt_raw))
                    nxt = _strip_inline_comment(nxt_raw).strip()
                    nxt_parts = _split_rhs_atoms(nxt)
                    nxt_first = nxt_parts[0].lower() if nxt_parts else ""
                    nxt_second = nxt_parts[1].lower() if len(nxt_parts) >= 2 else ""
                    if "=" not in nxt and nxt_first in ("real", "integer", "logical"):
                        if nxt_second in ("matc", "procedure"):
                            asgn = SifAssignment(
                                key=asgn.key, dims=asgn.dims, value_type="Variable",
                                raw_value=asgn.raw_value, values=asgn.values,
                                table_rows=(nxt_parts,), span=asgn.span.merge(nxt_sp),
                            )
                            i = j + 1
                        else:
                            rows: list[tuple[str, ...]] = [nxt_parts]
                            k = j + 1
                            table_closed = False
                            while k < n:
                                traw = lines[k].rstrip("\r\n")
                                tsp = idx.span(offsets[k], offsets[k] + len(traw))
                                tclean = _strip_inline_comment(traw).strip()
                                if not tclean:
                                    k += 1
                                    continue
                                if tclean.lower() == "end":
                                    table_closed = True
                                    asgn = SifAssignment(
                                        key=asgn.key, dims=asgn.dims, value_type="Variable",
                                        raw_value=asgn.raw_value, values=asgn.values,
                                        table_rows=tuple(rows), span=asgn.span.merge(tsp),
                                    )
                                    k += 1
                                    break
                                rows.append(_split_rhs_atoms(tclean))
                                k += 1
                            if not table_closed:
                                diags.append(Diagnostic("error", "SIF001", f"unclosed tabular block for '{asgn.key}'", asgn.span,
                                                        hint="terminate the Variable/Real table with 'End'"))
                            i = k
            sec_items.append(asgn)

        if not closed:
            diags.append(Diagnostic("error", "SIF001", f"unclosed section '{sec_kind}' (missing 'End')", sec_start,
                                    hint="add 'End' at the end of the section"))
            sec_end = idx.span(len(text), len(text))
        top_items.append(SifSection(kind=sec_kind, section_id=sec_id, items=tuple(sec_items), span=sec_start.merge(sec_end)))

    doc = SifDocument(items=tuple(top_items), span=idx.span(0, len(text)))
    if validate:
        diags.extend(validate_ast(doc, source))
    return ParseResult(language="sif", ast=doc, tokens=tokens, diagnostics=tuple(diags))


# --------------------------------------------------------------------------- Static Validator
def _load_solver_keywords(path: str) -> set[tuple[str, str]]:
    valid: set[tuple[str, str]] = set()
    if not os.path.isfile(path):
        return valid
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("$"):
                continue
            m = re.match(r"^([A-Za-z]+):\w+:\s*'(.+?)'\s*$", s)
            if m:
                kw = re.sub(r"\s*\(\d+\)\s*$", "", m.group(2)).strip().lower()
                valid.add((m.group(1).lower(), kw))
    return valid


def validate_ast(
    doc: SifDocument,
    source: str = "<string>",
    *,
    keywords_path: str | None = None,
    valid_keywords: set[tuple[str, str]] | None = None,
) -> tuple[Diagnostic, ...]:
    diags: list[Diagnostic] = []
    seen: dict[tuple[str, int | None], Span] = {}
    kw_set = valid_keywords if valid_keywords is not None else (_load_solver_keywords(keywords_path) if keywords_path else None)

    for item in doc.items:
        if not isinstance(item, SifSection):
            continue
        ident = (item.kind.lower(), item.section_id)
        if ident in seen:
            label = f"{item.kind} {item.section_id}" if item.section_id is not None else item.kind
            diags.append(Diagnostic("warning", "SIF004", f"duplicate section '{label}' (first defined at line {seen[ident].line})", item.span))
        else:
            seen[ident] = item.span
        if kw_set is not None:
            sec_key = _SOLVER_KW_SECTION.get(item.kind.lower())
            if sec_key:
                for sub in item.items:
                    if not isinstance(sub, SifAssignment):
                        continue
                    base_kw = sub.key.strip().lower()
                    if base_kw == "name":
                        continue
                    alias = re.sub(r"\s+(?:[1-9]|\d\d|\d\d\d)$", " 1", base_kw)
                    if (sec_key, base_kw) not in kw_set and (sec_key, alias) not in kw_set:
                        diags.append(Diagnostic("warning", "SIF009", f"keyword '{sub.key}' is not listed for {item.kind} in SOLVER.KEYWORDS", sub.span))
    return tuple(diags)


# --------------------------------------------------------------------------- Renderer
def render(doc: SifDocument) -> str:
    out: list[str] = []
    for item in doc.items:
        if isinstance(item, SifDirective):
            out.append(item.text)
            continue
        head = f"{item.kind} {item.section_id}" if item.section_id is not None else item.kind
        out.append(head)
        for sub in item.items:
            if isinstance(sub, SifDirective):
                out.append("  " + sub.text)
            else:
                key = f"{sub.key}({','.join(map(str, sub.dims))})" if sub.dims else sub.key
                out.append(f"  {key} = {sub.raw_value}")
                if sub.table_rows:
                    for row in sub.table_rows:
                        out.append("    " + " ".join(row))
                    is_matc_or_proc = (len(sub.table_rows) == 1 and len(sub.table_rows[0]) >= 2
                                       and sub.table_rows[0][1].lower() in ("matc", "procedure"))
                    if sub.value_type == "Variable" and ";" not in sub.raw_value and not is_matc_or_proc:
                        out.append("  End")
        out.append("End")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


# --------------------------------------------------------------------------- IR Lowering / Emission
def _try_float(val: str) -> float | str:
    s = val.strip().strip('"').strip("'")
    if _NUM_RE.match(s):
        return float(s.replace("D", "e").replace("d", "e"))
    return s


def to_ir(doc: SifDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
    unsupported: list[str] = []
    model = CanonicalModel(source_language="sif")
    physics_seen: set[str] = set()
    study_kind = "stationary"
    coord_sys = "Cartesian 3D"
    end_time: float | None = None
    dt: float | None = None
    eigen_modes: int | None = None

    for item in doc.items:
        if isinstance(item, SifDirective):
            if item.kind == "matc":
                if "=" in item.value:
                    k, _, v = item.value.partition("=")
                    model.parameters.append(IrParameter(k.strip(), _try_float(v)))
                else:
                    unsupported.append(f"MATC directive: {item.text}")
            elif item.kind == "include":
                unsupported.append(f"Include directive: {item.value}")
            continue

        sk = item.kind.lower()
        asgns = [x for x in item.items if isinstance(x, SifAssignment)]
        amap = {a.key.lower(): a for a in asgns}

        if sk == "constants":
            for a in asgns:
                val = a.values[-1] if a.values else a.raw_value
                model.constants[a.key] = _try_float(val)
        elif sk == "simulation":
            if "coordinate system" in amap:
                coord_sys = amap["coordinate system"].raw_value.strip('"')
            if "simulation type" in amap:
                st = amap["simulation type"].raw_value.lower()
                if "transient" in st:
                    study_kind = "transient"
                elif "steady" in st:
                    study_kind = "stationary"
            if "timestep sizes" in amap and amap["timestep sizes"].values:
                v = _try_float(amap["timestep sizes"].values[0])
                if isinstance(v, float):
                    dt = v
            if "timestep intervals" in amap and amap["timestep intervals"].values and dt is not None:
                nsteps = _try_float(amap["timestep intervals"].values[0])
                if isinstance(nsteps, float):
                    end_time = dt * nsteps
        elif sk == "solver":
            proc = amap.get("procedure")
            if proc:
                pl = proc.raw_value.lower()
                if "stresssolve" in pl or "elasticity" in pl:
                    physics_seen.add("solid")
                elif "heatsolve" in pl:
                    physics_seen.add("heat")
                elif "flowsolve" in pl or "navier" in pl:
                    physics_seen.add("flow")
                elif "statelecs" in pl:
                    physics_seen.add("electrostatics")
                elif "statcurrent" in pl:
                    physics_seen.add("current")
            if "eigen analysis" in amap and "true" in amap["eigen analysis"].raw_value.lower():
                study_kind = "eigen"
                if "eigen system values" in amap and amap["eigen system values"].values:
                    nv = _try_float(amap["eigen system values"].values[0])
                    if isinstance(nv, float):
                        eigen_modes = int(nv)
        elif sk == "material":
            props: dict[str, float | str] = {}
            name = f"Material {item.section_id or 1}"
            for a in asgns:
                if a.key.lower() == "name":
                    name = a.raw_value.strip('"')
                elif a.value_type in ("MATC", "Procedure", "Variable") or a.table_rows:
                    props[a.key] = a.raw_value
                    unsupported.append(f"Material {item.section_id}: expression/table property '{a.key}'")
                else:
                    props[a.key] = _try_float(a.values[0] if a.values else a.raw_value)
            model.materials.append(IrMaterial(id=item.section_id or 1, name=name, properties=props))
        elif sk == "body":
            name = amap["name"].raw_value.strip('"') if "name" in amap else f"Body {item.section_id or 1}"
            targets: tuple[int | str, ...] = ()
            if "target bodies" in amap:
                targets = tuple(int(v) for v in amap["target bodies"].values if _INT_RE.match(v))
            mat_id = int(amap["material"].values[0]) if "material" in amap and amap["material"].values and _INT_RE.match(amap["material"].values[0]) else None
            eq_id = int(amap["equation"].values[0]) if "equation" in amap and amap["equation"].values and _INT_RE.match(amap["equation"].values[0]) else None
            bf_id = int(amap["body force"].values[0]) if "body force" in amap and amap["body force"].values and _INT_RE.match(amap["body force"].values[0]) else None
            ic_id = int(amap["initial condition"].values[0]) if "initial condition" in amap and amap["initial condition"].values and _INT_RE.match(amap["initial condition"].values[0]) else None
            model.bodies.append(IrBody(id=item.section_id or 1, name=name, material_id=mat_id, equation_id=eq_id,
                                       body_force_id=bf_id, initial_condition_id=ic_id, targets=targets))
        elif sk == "boundary condition":
            name = amap["name"].raw_value.strip('"') if "name" in amap else f"BC {item.section_id or 1}"
            targets = ()
            if "target boundaries" in amap:
                targets = tuple(int(v) for v in amap["target boundaries"].values if _INT_RE.match(v))
            vals: dict[str, Any] = {}
            kind = "generic"
            for a in asgns:
                kl = a.key.lower()
                if kl in ("name", "target boundaries"):
                    continue
                vals[a.key] = _try_float(a.values[0] if a.values else a.raw_value)
                if kl.startswith("displacement"):
                    kind = "displacement"
                elif kl == "temperature":
                    kind = "temperature"
                elif kl == "heat flux":
                    kind = "flux"
                elif kl == "potential":
                    kind = "potential"
                elif kl.startswith("force") or kl == "normal force":
                    kind = "force"
                elif kl.startswith("velocity"):
                    kind = "velocity"
            if kind == "displacement" and vals and all(v == 0.0 for v in vals.values() if isinstance(v, (int, float))):
                kind = "fixed"
            model.boundary_conditions.append(IrBoundaryCondition(
                id=item.section_id or 1, name=name, targets=targets, kind=kind, values=vals,
            ))
        elif sk in ("body force", "initial condition", "component", "run control"):
            for a in asgns:
                if a.key.lower() != "name":
                    model.equations.append(IrEquation(name=f"{item.kind} {item.section_id or ''}".strip(),
                                                      lhs=a.key, rhs=a.raw_value, kind="initial" if sk == "initial condition" else "pde"))

    model.study = IrStudy(kind=study_kind, physics=tuple(sorted(physics_seen)),
                          coordinate_system=coord_sys, end_time=end_time, time_step=dt, eigen_modes=eigen_modes)
    return model, tuple(unsupported)


def from_ir(ir: CanonicalModel) -> tuple[SifDocument, tuple[str, ...]]:
    unsupported: list[str] = []
    dummy = Span("<ir>", 1, 1, 1, 1, 0, 0)
    items: list[SifDirective | SifSection] = [SifDirective("check_keywords", 'Check Keywords "Warn"', "Warn", dummy)]

    for p in ir.parameters:
        items.append(SifDirective("matc", f"$ {p.name} = {p.value}", f"{p.name} = {p.value}", dummy))

    items.append(SifSection("Header", None, (
        SifDirective("header_entry", 'Mesh DB "." "."', '"." "."', dummy),
    ), dummy))

    sim_type = "Transient" if ir.study.kind in ("transient", "explicit") else "Steady state"
    sim_asgns = [
        SifAssignment("Coordinate System", (), "", ir.study.coordinate_system, (ir.study.coordinate_system,), (), dummy),
        SifAssignment("Simulation Type", (), "", sim_type, (sim_type,), (), dummy),
    ]
    if ir.study.time_step and ir.study.end_time:
        nsteps = max(1, round(ir.study.end_time / ir.study.time_step))
        sim_asgns.append(SifAssignment("Timestep Intervals", (), "Integer", str(nsteps), (str(nsteps),), (), dummy))
        sim_asgns.append(SifAssignment("Timestep Sizes", (), "Real", f"{ir.study.time_step:.12g}", (f"{ir.study.time_step:.12g}",), (), dummy))
    items.append(SifSection("Simulation", None, tuple(sim_asgns), dummy))

    if ir.constants:
        c_asgns = tuple(SifAssignment(k, (), "Real", f"Real {v}", (str(v),), (), dummy) for k, v in ir.constants.items())
        items.append(SifSection("Constants", None, c_asgns, dummy))

    for mat in ir.materials:
        m_asgns = [SifAssignment("Name", (), "", f'"{mat.name}"', (f'"{mat.name}"',), (), dummy)]
        for k, v in mat.properties.items():
            raw = f"Real {v}" if isinstance(v, (int, float)) else str(v)
            m_asgns.append(SifAssignment(k, (), "Real" if isinstance(v, (int, float)) else "", raw, (str(v),), (), dummy))
        items.append(SifSection("Material", mat.id, tuple(m_asgns), dummy))

    for body in ir.bodies:
        b_asgns = [SifAssignment("Name", (), "", f'"{body.name}"', (f'"{body.name}"',), (), dummy)]
        if body.targets:
            t = " ".join(str(x) for x in body.targets)
            b_asgns.append(SifAssignment("Target Bodies", (len(body.targets),), "Integer", t, tuple(str(x) for x in body.targets), (), dummy))
        if body.material_id is not None:
            b_asgns.append(SifAssignment("Material", (), "Integer", str(body.material_id), (str(body.material_id),), (), dummy))
        if body.equation_id is not None:
            b_asgns.append(SifAssignment("Equation", (), "Integer", str(body.equation_id), (str(body.equation_id),), (), dummy))
        items.append(SifSection("Body", body.id, tuple(b_asgns), dummy))

    for bc in ir.boundary_conditions:
        bc_asgns = [SifAssignment("Name", (), "", f'"{bc.name}"', (f'"{bc.name}"',), (), dummy)]
        int_targets = [x for x in bc.targets if isinstance(x, int)]
        if int_targets:
            bc_asgns.append(SifAssignment("Target Boundaries", (len(int_targets),), "Integer",
                                          " ".join(map(str, int_targets)), tuple(map(str, int_targets)), (), dummy))
        elif bc.targets:
            unsupported.append(f"Boundary Condition '{bc.name}': non-integer target selectors {bc.targets}")
        for k, v in bc.values.items():
            raw = f"Real {v}" if isinstance(v, (int, float)) else str(v)
            bc_asgns.append(SifAssignment(k, (), "Real" if isinstance(v, (int, float)) else "", raw, (str(v),), (), dummy))
        items.append(SifSection("Boundary Condition", bc.id, tuple(bc_asgns), dummy))

    if ir.mesh is not None:
        unsupported.append("Inline mesh data is stored in separate mesh.* files for ElmerSolver (transpile to 'elmermesh' for mesh files)")
    if ir.structured_grid is not None:
        unsupported.append("Structured grid layout belongs in ElmerGrid (.grd), not in .sif")

    return SifDocument(items=tuple(items), span=dummy), tuple(unsupported)


class SifDriver:
    name = "sif"
    aliases = ("elmer", "elmersif", "elmersolver")
    extensions = (".sif",)
    grammar_file = "sif.ebnf"

    def tokenize(self, text: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
        return tokenize(text, source)

    def parse(self, text: str, source: str = "<string>", *, validate: bool = True) -> ParseResult[SifDocument]:
        return parse(text, source, validate=validate)

    def validate(self, ast: SifDocument, source: str = "<string>", **options: Any) -> tuple[Diagnostic, ...]:
        return validate_ast(ast, source, **options)

    def render(self, ast: SifDocument) -> str:
        return render(ast)

    def to_ir(self, ast: SifDocument) -> tuple[CanonicalModel, tuple[str, ...]]:
        return to_ir(ast)

    def from_ir(self, ir: CanonicalModel) -> tuple[SifDocument, tuple[str, ...]]:
        return from_ir(ir)
