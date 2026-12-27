"""Canonical formal grammars, tokenizers, parsers, validators, and hub-and-spoke transpiler
for Elmer Studio's backend languages:

  - ElmerSolver (.sif + MATC)
  - ElmerGrid (.grd) and Elmer ASCII mesh (mesh.*)
  - Gmsh (.geo and .msh ASCII v2.2/v4.1)
  - NASTRAN (BDF / DAT / NAS: 8-char, 16-char, free-field)
  - OpenFOAM ASCII dictionaries
  - OpenCourant / OpenRadioss (.rad starter & engine)
  - pdae-asymp PDE-Modelica (.pmo)
"""
from .base import Diagnostic, LanguageDriver, LineIndex, ParseResult, Span, Token, TranspileResult, ast_to_dict
from .ebnf import GRAMMARS_DIR, EbnfError, EbnfGrammar, load_grammar
from .ir import (
    CanonicalModel,
    IrBody,
    IrBoundaryCondition,
    IrEquation,
    IrMaterial,
    IrMesh,
    IrParameter,
    IrStructuredGrid,
    IrStudy,
)
from .registry import (
    DRIVERS,
    LANGUAGES,
    detect_language,
    get_driver,
    grammar_of,
    parse,
    render,
    run_lang_cli,
    tokenize,
    transpile,
    validate,
)

__all__ = [
    "DRIVERS",
    "GRAMMARS_DIR",
    "LANGUAGES",
    "CanonicalModel",
    "Diagnostic",
    "EbnfError",
    "EbnfGrammar",
    "IrBody",
    "IrBoundaryCondition",
    "IrEquation",
    "IrMaterial",
    "IrMesh",
    "IrParameter",
    "IrStructuredGrid",
    "IrStudy",
    "LanguageDriver",
    "LineIndex",
    "ParseResult",
    "Span",
    "Token",
    "TranspileResult",
    "ast_to_dict",
    "detect_language",
    "get_driver",
    "grammar_of",
    "load_grammar",
    "parse",
    "render",
    "run_lang_cli",
    "tokenize",
    "transpile",
    "validate",
]
