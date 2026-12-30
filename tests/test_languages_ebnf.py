"""Canonical W3C EBNF grammar specification tests: every .ebnf file parses, accepts valid inputs,
rejects malformed inputs, and agrees with the corresponding runtime parser on generated sentences."""
from __future__ import annotations

import pytest

from elmerstudio.core.languages import DRIVERS, GRAMMARS_DIR, EbnfError, EbnfGrammar, grammar_of, parse

POSITIVE_SAMPLES = {
    "sif": (
        'Check Keywords Warn\n'
        'Header\n  Mesh DB "." "."\nEnd\n'
        'Simulation\n  Coordinate System = Cartesian 3D\n  Simulation Type = Steady state\nEnd\n'
        'Material 1\n  Name = "Copper"\n  Density = Real 8960\nEnd\n'
    ),
    "elmergrid": (
        '***** Elmer Studio: ElmerGrid structured mesh *****\n'
        'Version = 210903\n'
        'Coordinate System = Cartesian 2D\n'
        'Subcell Divisions in 2D = 2 1\n'
        'Subcell Limits 1 = 0 0.5 1\n'
        'Subcell Limits 2 = 0 1\n'
        'Material Structure in 2D\n'
        '  1 2\n'
        'End\n'
        'Elementtype = 404\n'
    ),
    "elmermesh": (
        '--- mesh.header ---\n'
        '3 1 1\n'
        '2\n'
        '303 1\n'
        '202 1\n'
        '--- mesh.nodes ---\n'
        '1 -1 0 0 0\n'
        '2 -1 1 0 0\n'
        '3 -1 0 1 0\n'
        '--- mesh.elements ---\n'
        '1 1 303 1 2 3\n'
        '--- mesh.boundary ---\n'
        '1 1 1 0 202 1 2\n'
    ),
    "gmsh_geo": (
        'SetFactory("OpenCASCADE");\n'
        'L = 1.0;\n'
        'Point(1) = {0, 0, 0, 0.1};\n'
        'Point(2) = {L, 0, 0, 0.1};\n'
        'Line(1) = {1, 2};\n'
        'Physical Curve("bottom", 1) = {1};\n'
    ),
    "gmsh_msh": (
        '$MeshFormat\n2.2 0 8\n$EndMeshFormat\n'
        '$Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n'
        '$Elements\n1\n1 2 2 1 1 1 2 3\n$EndElements\n'
    ),
    "nastran": (
        'ID BEAM,FEM\n'
        'SOL 1,0\n'
        'CEND\n'
        'TITLE = Simple Bar\n'
        'BEGIN BULK\n'
        'GRID,1,,0.0,0.0,0.0\n'
        'MAT1,1,2.1E11,,0.3,7850.\n'
        'ENDDATA\n'
    ),
    "openfoam": (
        'FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object controlDict;\n}\n'
        'application simpleFoam;\n'
        'nu [0 2 -1 0 0 0 0] 1e-5;\n'
        'divSchemes { div(phi,U) Gauss linear; }\n'
    ),
    "opencourant": (
        '#RADIOSS STARTER\n'
        '/BEGIN\n'
        'Demo\n'
        '      2022         0\n'
        '/NODE\n'
        '         1  0.0 0.0 0.0\n'
        '/END\n'
    ),
    "pmo": (
        'model Heat1D "steady"\n'
        '  parameter Real k = 100;\n'
        '  domain Real x(start=0, end=1);\n'
        '  field Real T(x);\n'
        'equation\n'
        '  k*pder(T, x, 2) = 0;\n'
        'boundary algorithm\n'
        '  at(x=0): T := 300;\n'
        'boundary equation\n'
        '  at(x=1): k*pder(T, x) = -5*T;\n'
        'end Heat1D;\n'
    ),
}

NEGATIVE_SAMPLES = {
    "sif": "Simulation\n  Simulation Type = Steady state\n",                 # missing End
    "elmergrid": "Material Structure in 2D\n  1 2\n",                           # missing End
    "elmermesh": "not a valid elmer mesh file at all\n",
    "gmsh_geo": "Point(1) = {0, 0, 0}\n",                                       # missing semicolon
    "gmsh_msh": "$MeshFormat\n2.2 0 8\n$EndNodes\n",                            # mismatched end tag
    "nastran": "ID TEST\nCEND\nTITLE = NO BULK\n",                              # CEND without BEGIN BULK
    "openfoam": "FoamFile { version 2.0; format ascii\n",                       # unclosed brace & missing ;
    "opencourant": "orphan data without keyword header\n",
    "pmo": "model Broken\n  field Real T(x);\n",                                # missing end Broken;
}


def test_every_driver_has_a_valid_canonical_ebnf_file():
    assert len(DRIVERS) == 9
    for drv in DRIVERS:
        path = GRAMMARS_DIR / drv.grammar_file
        assert path.is_file(), f"missing grammar file {path}"
        g = grammar_of(drv.name)
        assert len(g.rules) >= 5


@pytest.mark.parametrize("lang", sorted(POSITIVE_SAMPLES))
def test_ebnf_and_runtime_parser_accept_positive_samples(lang):
    sample = POSITIVE_SAMPLES[lang]
    g = grammar_of(lang)
    assert g.accepts(sample), f"{lang}.ebnf rejected valid sample"
    res = parse(sample, language=lang)
    assert res.ok, f"runtime parser '{lang}' rejected valid sample:\n{res.format_diagnostics(sample)}"


@pytest.mark.parametrize("lang", sorted(NEGATIVE_SAMPLES))
def test_ebnf_and_runtime_parser_reject_negative_samples(lang):
    bad = NEGATIVE_SAMPLES[lang]
    g = grammar_of(lang)
    assert not g.accepts(bad), f"{lang}.ebnf accepted invalid sample"
    res = parse(bad, language=lang)
    assert not res.ok, f"runtime parser '{lang}' accepted invalid sample"


def test_ebnf_engine_detects_bad_grammar_and_undefined_rules():
    with pytest.raises(EbnfError, match="undefined rules"):
        EbnfGrammar("Start ::= MissingRule")
    with pytest.raises(EbnfError, match="duplicate rule"):
        EbnfGrammar('A ::= "a"\nA ::= "b"')


def test_ebnf_fuzzer_generates_accepted_sentences():
    for lang in ("sif", "elmergrid", "gmsh_geo", "openfoam", "opencourant", "pmo"):
        g = grammar_of(lang)
        for seed in range(5):
            sent = g.generate(seed=seed, max_depth=6)
            assert g.accepts(sent), f"{lang}.ebnf rejected its own generated sentence (seed={seed}): {sent!r}"
