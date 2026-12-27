"""Language registry, auto-detection, hub-and-spoke cross-transpiler, and CLI (`python -m elmerstudio lang ...`)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .base import Diagnostic, LanguageDriver, ParseResult, Token, TranspileResult
from .ebnf import GRAMMARS_DIR, EbnfGrammar, load_grammar
from .elmergrid import ElmerGridDriver, ElmerMeshDriver
from .gmsh import GmshGeoDriver, GmshMshDriver
from .nastran import NastranDriver
from .openfoam import OpenFoamDriver
from .opencourant import OpenCourantDriver
from .pmo import PmoDriver
from .sif import SifDriver

DRIVERS: tuple[LanguageDriver, ...] = (
    SifDriver(),
    ElmerGridDriver(),
    ElmerMeshDriver(),
    GmshGeoDriver(),
    GmshMshDriver(),
    NastranDriver(),
    OpenFoamDriver(),
    OpenCourantDriver(),
    PmoDriver(),
)

_BY_NAME: dict[str, LanguageDriver] = {}
_BY_EXT: dict[str, LanguageDriver] = {}
for _d in DRIVERS:
    _BY_NAME[_d.name.lower()] = _d
    for _a in _d.aliases:
        _BY_NAME[_a.lower()] = _d
    for _e in _d.extensions:
        _BY_EXT[_e.lower()] = _d

LANGUAGES: tuple[str, ...] = tuple(d.name for d in DRIVERS)

_FOAM_BASENAMES = frozenset({
    "controldict", "fvschemes", "fvsolution", "blockmeshdict", "transportproperties",
    "physicalproperties", "turbulenceproperties", "thermophysicalproperties",
    "decomposepardict", "snappyhexmeshdict", "u", "p", "p_rgh", "t", "k", "epsilon", "omega", "nut",
})


def get_driver(language: str) -> LanguageDriver:
    key = language.strip().lower()
    if key not in _BY_NAME:
        raise KeyError(f"unknown language {language!r}; supported: {', '.join(LANGUAGES)}")
    return _BY_NAME[key]


def detect_language(path: str | os.PathLike[str] | None = None, text: str = "") -> str:
    """Detect canonical backend language from filename/extension or source content."""
    if path is not None:
        p = Path(path)
        name_low = p.name.lower()
        if name_low.startswith("mesh.") and name_low.split(".", 1)[1] in ("header", "nodes", "elements", "boundary", "names"):
            return "elmermesh"
        if name_low in _FOAM_BASENAMES:
            return "openfoam"
        ext = p.suffix.lower()
        if ext in _BY_EXT:
            return _BY_EXT[ext].name

    head = text[:2000]
    if "FoamFile" in head:
        return "openfoam"
    if "$MeshFormat" in head:
        return "gmsh_msh"
    if "#RADIOSS" in head.upper() or "\n/BEGIN" in head.upper() or head.lstrip().upper().startswith("/BEGIN") or head.lstrip().upper().startswith("/RUN"):
        return "opencourant"
    if "BEGIN BULK" in head.upper() or "\nCEND" in head.upper() or head.lstrip().upper().startswith("SOL "):
        return "nastran"
    if "Subcell Divisions" in head or "Material Structure in 2D" in head:
        return "elmergrid"
    if "--- mesh." in head:
        return "elmermesh"
    if head.lstrip().startswith("model ") and "equation" in head:
        return "pmo"
    if any(k in head for k in ("SetFactory(", "Point(", "Plane Surface(", "Curve Loop(")):
        return "gmsh_geo"
    if any(k in head for k in ("Simulation", "Boundary Condition", "Check Keywords", "Solver 1")):
        return "sif"
    raise ValueError(f"could not detect backend language for {path or '<string>'}; pass --lang explicitly")


def tokenize(text: str, language: str, source: str = "<string>") -> tuple[tuple[Token, ...], tuple[Diagnostic, ...]]:
    return get_driver(language).tokenize(text, source)


def parse(text: str, language: str | None = None, source: str = "<string>", *, validate: bool = True) -> ParseResult[Any]:
    lang = language or detect_language(source if source != "<string>" else None, text)
    return get_driver(lang).parse(text, source, validate=validate)


def validate(text: str, language: str | None = None, source: str = "<string>", **options: Any) -> ParseResult[Any]:
    lang = language or detect_language(source if source != "<string>" else None, text)
    drv = get_driver(lang)
    res = drv.parse(text, source, validate=False)
    extra = drv.validate(res.ast, source, **options) if res.ast is not None else ()
    return ParseResult(language=lang, ast=res.ast, tokens=res.tokens, diagnostics=res.diagnostics + extra)


def render(ast: Any, language: str) -> str:
    return get_driver(language).render(ast)


def grammar_of(language: str, **kw: Any) -> EbnfGrammar:
    drv = get_driver(language)
    return load_grammar(drv.grammar_file, **kw)


def transpile(
    text: str,
    target_language: str,
    *,
    source_language: str | None = None,
    source: str = "<string>",
) -> TranspileResult:
    """Cross-transpile *text* from *source_language* to *target_language* through CanonicalModel IR."""
    src_lang = source_language or detect_language(source if source != "<string>" else None, text)
    src_drv = get_driver(src_lang)
    dst_drv = get_driver(target_language)

    parsed = src_drv.parse(text, source, validate=True)
    if parsed.ast is None or not parsed.ok:
        return TranspileResult(
            source_language=src_drv.name,
            target_language=dst_drv.name,
            text="",
            diagnostics=parsed.diagnostics,
            unsupported=(),
        )
    ir, loss_in = src_drv.to_ir(parsed.ast)
    target_ast, loss_out = dst_drv.from_ir(ir)
    out_text = dst_drv.render(target_ast)
    # Re-parse target output to guarantee syntactic validity of emitted code
    check = dst_drv.parse(out_text, f"<{dst_drv.name}>", validate=True)
    diags = parsed.diagnostics + check.diagnostics
    unsupported = tuple(dict.fromkeys((*loss_in, *loss_out)))
    return TranspileResult(
        source_language=src_drv.name,
        target_language=dst_drv.name,
        text=out_text,
        diagnostics=diags,
        unsupported=unsupported,
    )


# --------------------------------------------------------------------------- CLI
def run_lang_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="elmerstudio lang",
        description="Tokenize, parse, validate, and cross-transpile Elmer Studio backend languages.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("tokenize", help="Emit token stream (JSON or text)")
    p_tok.add_argument("file", help="Input file path")
    p_tok.add_argument("--lang", help=f"Language ({', '.join(LANGUAGES)})")
    p_tok.add_argument("--json", action="store_true", dest="as_json")

    p_parse = sub.add_parser("parse", help="Parse file into canonical AST")
    p_parse.add_argument("file", help="Input file path")
    p_parse.add_argument("--lang", help=f"Language ({', '.join(LANGUAGES)})")
    p_parse.add_argument("--json", action="store_true", dest="as_json")

    p_lint = sub.add_parser("lint", help="Check lexical, syntactic, and schema errors")
    p_lint.add_argument("file", help="Input file path")
    p_lint.add_argument("--lang", help=f"Language ({', '.join(LANGUAGES)})")

    p_tr = sub.add_parser("transpile", help="Cross-transpile between backend languages via Canonical IR")
    p_tr.add_argument("file", help="Source file path")
    p_tr.add_argument("--from", dest="src_lang", help="Source language (auto-detected if omitted)")
    p_tr.add_argument("--to", dest="dst_lang", required=True, help=f"Target language ({', '.join(LANGUAGES)})")
    p_tr.add_argument("-o", "--output", help="Write transpiled text to file instead of stdout")

    sub.add_parser("grammars", help="List registered backend languages and canonical .ebnf files")

    args = ap.parse_args(argv)
    if args.cmd == "grammars":
        for d in DRIVERS:
            gpath = GRAMMARS_DIR / d.grammar_file
            print(f"{d.name:<12s} ext={','.join(d.extensions) or '-':<34s} ebnf={gpath.name}")
        return 0

    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8", errors="replace")

    if args.cmd == "tokenize":
        lang = args.lang or detect_language(path, text)
        toks, diags = tokenize(text, lang, str(path))
        if args.as_json:
            print(json.dumps({"language": lang, "tokens": [t.to_dict() for t in toks],
                              "diagnostics": [d.to_dict() for d in diags]}, indent=2))
        else:
            for t in toks:
                print(f"{t.span.line}:{t.span.col} {t.kind:<14s} {t.text!r}")
        return 1 if any(d.severity == "error" for d in diags) else 0

    if args.cmd == "parse":
        res = parse(text, args.lang, str(path))
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"language={res.language} ok={res.ok} tokens={len(res.tokens)} diagnostics={len(res.diagnostics)}")
            if res.diagnostics:
                print(res.format_diagnostics(text))
        return 0 if res.ok else 1

    if args.cmd == "lint":
        res = parse(text, args.lang, str(path), validate=True)
        if res.diagnostics:
            print(res.format_diagnostics(text))
        else:
            print(f"{path}: OK ({res.language}, {len(res.tokens)} tokens, 0 diagnostics)")
        return 0 if res.ok else 1

    if args.cmd == "transpile":
        res = transpile(text, args.dst_lang, source_language=args.src_lang, source=str(path))
        if res.unsupported:
            for u in res.unsupported:
                print(f"unsupported: {u}", file=sys.stderr)
        if not res.ok:
            for d in res.diagnostics:
                print(d.format(text if d.span.source == str(path) else None), file=sys.stderr)
            return 1
        if args.output:
            Path(args.output).write_text(res.text, encoding="utf-8")
        else:
            sys.stdout.write(res.text)
        return 0

    return 0
