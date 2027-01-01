"""Unit, round-trip render, syntax-error detection, and static-validation tests for all 9 backend languages."""
from __future__ import annotations

import pytest

from elmerstudio.core.languages import detect_language, parse, render, tokenize, validate
from elmerstudio.core.languages.nastran import parse_nastran_float


# --------------------------------------------------------------------------- 1. ElmerSolver .sif
def test_sif_full_features_and_roundtrip():
    src = '''! Leading comment
$ T0 = 293.15
Check Keywords "Warn"
Header
  Mesh DB "." "mesh"
End
Simulation
  Coordinate System = Cartesian 3D
  Simulation Type = Steady state
  Max Output Level = 5
End
Constants
  Stefan Boltzmann = Real 5.670374419e-08
End
Material 1
  Name = "Steel"
  Density = Real 7850
  Heat Conductivity = Variable Temperature
    Real
      300.0 45.0
      600.0 38.0
    End
  Heat Capacity = Real MATC "450 + 0.1*tx"
End
Solver 1
  Equation = Heat Equation
  Procedure = "HeatSolve" "HeatSolver"
  Optimize Bandwidth = Logical True
End
Boundary Condition 1
  Name = "Hot Wall"
  Target Boundaries(2) = 1 3
  Temperature = Real 350.0
End
'''
    res = parse(src, language="sif")
    assert res.ok, res.format_diagnostics(src)
    assert len(res.ast.sections("Material")) == 1
    mat = res.ast.sections("Material")[0]
    k_asgn = next(a for a in mat.items if a.key == "Heat Conductivity")
    assert len(k_asgn.table_rows) == 3  # Real header + 2 data rows
    # Render and re-parse idempotency
    rendered = render(res.ast, "sif")
    res2 = parse(rendered, language="sif")
    assert res2.ok, res2.format_diagnostics(rendered)


def test_sif_catches_syntax_and_keyword_errors():
    bad = '''Simulation
  Optimize Bandwidth = Logical Maybe
  Name = "unterminated
Body
  Material = 1
End
End
'''
    res = parse(bad, language="sif")
    codes = {d.code for d in res.diagnostics}
    assert "SIF001" in codes  # unclosed Simulation before Body
    assert "SIF002" in codes  # stray End
    assert "SIF003" in codes  # Body missing integer id
    assert "SIF007" in codes  # Logical Maybe
    assert "SIF008" in codes  # unterminated string

    # Keyword guard integration (SIF009)
    valid_kw = {("simulation", "simulation type"), ("material", "density")}
    sif_kw = 'Simulation\n  Simulation Type = Steady state\nEnd\nMaterial 1\n  Invented Keyword = 42\nEnd\n'
    res_kw = validate(sif_kw, language="sif", valid_keywords=valid_kw)
    assert any(d.code == "SIF009" and "Invented Keyword" in d.message for d in res_kw.diagnostics)


# --------------------------------------------------------------------------- 2. ElmerGrid .grd + ElmerMesh
def test_elmergrid_valid_and_errors():
    good = '''***** Elmer Studio: ElmerGrid structured mesh *****
Version = 210903
Coordinate System = Cartesian 2D
Subcell Divisions in 2D = 2 1
Subcell Limits 1 = 0 0.4 1.0
Subcell Limits 2 = 0 0.5
Material Structure in 2D
  1 2
End
Materials Interval = 1 2
Boundary Definitions
! type out int double
  1 0 1 1
End
Elementtype = 404
Numbering = Horizontal
Element Divisions 1 = 4 6
Element Divisions 2 = 5
'''
    res = parse(good, language="elmergrid")
    assert res.ok, res.format_diagnostics(good)
    assert parse(render(res.ast, "elmergrid"), language="elmergrid").ok

    bad = '''Coordinate System = Polar 9D
Subcell Divisions in 2D = 2 2
Subcell Limits 1 = 0 1.0 0.5
Material Structure in 2D
  1 2
End
Element Divisions 1 = 0 4
'''
    res_bad = parse(bad, language="elmergrid")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"GRD003", "GRD004", "GRD005", "GRD006"} <= codes


def test_elmermesh_bundle_and_errors():
    good = '''--- mesh.header ---
4 1 1
2
404 1
202 1
--- mesh.nodes ---
1 -1 0 0 0
2 -1 1 0 0
3 -1 1 1 0
4 -1 0 1 0
--- mesh.elements ---
1 1 404 1 2 3 4
--- mesh.boundary ---
1 1 1 0 202 1 2
--- mesh.names ---
$ body1 = 1
'''
    res = parse(good, language="elmermesh")
    assert res.ok, res.format_diagnostics(good)
    assert parse(render(res.ast, "elmermesh"), language="elmermesh").ok

    bad = '''--- mesh.header ---
10 1 0
1
404 1
--- mesh.nodes ---
1 -1 0 0 0
2 -1 1 0 0
--- mesh.elements ---
1 1 404 1 2 99
'''
    res_bad = parse(bad, language="elmermesh")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"EMSH006", "EMSH007", "EMSH008"} <= codes


# --------------------------------------------------------------------------- 3. Gmsh .geo + .msh
def test_gmsh_geo_full_and_errors():
    good = '''SetFactory("OpenCASCADE");
// Parameters
L = 2.0 + 3.0 * 4.0 ^ 2;
Point(1) = {0, 0, 0, 0.1};
Point(2) = {L, 0, 0, 0.1};
Point(3) = {L, 1, 0, 0.1};
Point(4) = {0, 1, 0, 0.1};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};
Transfinite Surface {1};
Recombine Surface {1};
Physical Surface("plate", 1) = {1};
For i In {1:4}
  Transfinite Curve {i} = 10 Using Progression 1.0;
EndFor
'''
    res = parse(good, language="gmsh_geo")
    assert res.ok, res.format_diagnostics(good)
    assert parse(render(res.ast, "gmsh_geo"), language="gmsh_geo").ok

    bad = '''Point(1) = {0, 0, 0, 0.1};
Point(1) = {1, 0, 0, 0.1};
Line(1) = {1, 99};
For i In {1:3}
  x = 1
'''
    res_bad = parse(bad, language="gmsh_geo")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"GEO003", "GEO004", "GEO005", "GEO006"} <= codes


def test_gmsh_msh_v2_and_v4_and_errors():
    v4 = '''$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
1
2 1 "domain"
$EndPhysicalNames
$Nodes
1 3 1 3
2 1 0 3
1
2
3
0 0 0
1 0 0
0 1 0
$EndNodes
$Elements
1 1 1 1
2 1 2 1
1 1 2 3
$EndElements
'''
    res = parse(v4, language="gmsh_msh")
    assert res.ok, res.format_diagnostics(v4)
    assert len(res.ast.nodes) == 3 and len(res.ast.elements) == 1
    assert parse(render(res.ast, "gmsh_msh"), language="gmsh_msh").ok

    bad = '$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n2\n1 0 0 0\n$EndNodes\n$Elements\n1\n1 2 2 1 1 1 99 3\n$EndElements\n'
    res_bad = parse(bad, language="gmsh_msh")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"MSH002", "MSH004"} <= codes


# --------------------------------------------------------------------------- 4. NASTRAN BDF (small, large, free, shorthand)
def test_nastran_small_large_free_and_shorthand():
    assert parse_nastran_float("1.5-3") == pytest.approx(1.5e-3)
    assert parse_nastran_float("-2.+4") == pytest.approx(-2.0e4)
    assert parse_nastran_float("2.1D11") == pytest.approx(2.1e11)

    deck = (
        "ID DEMO,FEM\n"
        "SOL 1,0\n"
        "CEND\n"
        "TITLE = Mixed Formats\n"
        "BEGIN BULK\n"
        "$ Small-field 8-char fixed width\n"
        "GRID    1               0.0     0.0     0.0\n"
        "GRID    2               1.0     0.0     0.0\n"
        "$ Large-field 16-char fixed width with continuation\n"
        "GRID*   3                               0.0             1.0             *G3\n"
        "*G3     0.0\n"
        "$ Free-field comma-separated with NASTRAN shorthand exponent\n"
        "MAT1,1,2.1+11,,0.3,7.85+3\n"
        "PSHELL,1,1,0.01\n"
        "CTRIA3,1,1,1,2,3\n"
        "SPC1,1,123,1\n"
        "FORCE,1,2,0,100.,0.,1.,0.\n"
        "ENDDATA\n"
    )
    res = parse(deck, language="nastran")
    assert res.ok, res.format_diagnostics(deck)
    assert len(res.ast.cards("GRID")) == 3
    assert res.ast.cards("GRID")[2].fmt == "large"
    assert parse(render(res.ast, "nastran"), language="nastran").ok

    bad = (
        "SOL 1,0\n"
        "CEND\n"
        "BEGIN BULK\n"
        "+ORPHAN 1.0\n"
        "GRID,1,,not_a_num,0.0,0.0\n"
        "CTRIA3,1,99,1,2,3\n"
        "PSHELL,1,88,0.01\n"
        "MAT1,1,2.1E11,,0.3\n"
        "ENDDATA\n"
    )
    res_bad = parse(bad, language="nastran")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"BDF004", "BDF005", "BDF006"} <= codes


# --------------------------------------------------------------------------- 5. OpenFOAM Dictionaries
def test_openfoam_dicts_and_errors():
    good = '''/* OpenFOAM dict */
FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}
#include "common"
dimensions      [0 2 -2 0 0 0 0];
internalField   nonuniform List<scalar> 3 ( 1.0 2.0 3.0 );
uniformShort    4{0};
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
}
boundaryField
{
    inlet
    {
        type    fixedValue;
        value   $internalField;
    }
}
'''
    res = parse(good, language="openfoam")
    assert res.ok, res.format_diagnostics(good)
    assert parse(render(res.ast, "openfoam"), language="openfoam").ok

    bad = '''FoamFile { version 2.0; format ascii; }
dimensions [0 1 2];
internalField nonuniform List<scalar> 4 ( 1.0 2.0 );
missingSemi 123
'''
    res_bad = parse(bad, language="openfoam")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"OFM003", "OFM005", "OFM006", "OFM007"} <= codes


# --------------------------------------------------------------------------- 6. OpenCourant / OpenRadioss
def test_opencourant_starter_engine_and_errors():
    starter = '''#RADIOSS STARTER
/BEGIN
Bar
      2022         0
                  kg                   m                   s
                  kg                   m                   s
/MAT/ELAST/1
Steel
  7.850000000000e+03
  2.100000000000e+11  3.000000000000e-01
/NODE
         1  0.000000000000e+00  0.000000000000e+00  0.000000000000e+00
         2  1.000000000000e+00  0.000000000000e+00  0.000000000000e+00
         3  0.000000000000e+00  1.000000000000e+00  0.000000000000e+00
         4  0.000000000000e+00  0.000000000000e+00  1.000000000000e+00
/GRNOD/NODE/1
fixed
         1
/BCS/1
fixed
   111 111         0         1
/PROP/SOLID/1
solid
        24         0
/PART/1
solid
         1         1         0
/TETRA4/1
         1         1         2         3         4
/END
'''
    res = parse(starter, language="opencourant")
    assert res.ok, res.format_diagnostics(starter)
    assert parse(render(res.ast, "opencourant"), language="opencourant").ok

    bad = '''#RADIOSS STARTER
/NODE
  1 0.0 0.0 0.0
/PART/1
solid
  99 88 0
/PROP/SOLID/1
p
/MAT/ELAST/1
m
  7850
  2.1e11 0.3
/TETRA4/1
  1 1 2 3 4
'''
    res_bad = parse(bad, language="opencourant")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"RAD001", "RAD004"} <= codes

    # /INIVEL/TRA with multiple disjoint node groups passes; undefined /GRNOD or bad numbers fail
    multi_iv = starter.replace(
        "/END",
        "/GRNOD/NODE/2\n"
        "initial velocity 1\n"
        "         2         3\n"
        "/GRNOD/NODE/3\n"
        "initial velocity 2\n"
        "         4\n"
        "/INIVEL/TRA/1\n"
        "initial velocity 1\n"
        "  1.000000000000e+01  0.000000000000e+00  0.000000000000e+00         2         0\n"
        "/INIVEL/TRA/2\n"
        "initial velocity 2\n"
        " -5.000000000000e+00  0.000000000000e+00  0.000000000000e+00         3         0\n"
        "/END",
    )
    res_iv = parse(multi_iv, language="opencourant")
    assert res_iv.ok, res_iv.format_diagnostics(multi_iv)
    assert len(res_iv.ast.by_root("INIVEL")) == 2

    blank = multi_iv.replace("  1.000000000000e+01  0.000000000000e+00", "  1.000000000000e+01" + 20 * " ")
    assert blank != multi_iv and parse(blank, language="opencourant").ok, "a blank component is 0"
    bad_iv_ref = multi_iv.replace("         3         0", "        99         0")
    assert "RAD004" in {d.code for d in parse(bad_iv_ref, language="opencourant").diagnostics}
    bad_iv_num = multi_iv.replace("  1.000000000000e+01", "            not_a_vx")
    assert "RAD003" in {d.code for d in parse(bad_iv_num, language="opencourant").diagnostics}


# --------------------------------------------------------------------------- 7. pdae-asymp .pmo
def test_pmo_valid_and_errors():
    good = '''model Fin "1D fin"
  parameter Real k = 200 "W/(m K)";
  domain Real x(start=0, end=0.05);
  field Real T(x);
equation
  k*pder(T, x, 2) = 0;
boundary equation
  at(x=0): T = 80;
  at(x=0.05): k*pder(T, x) = -50*T;
end Fin;
'''
    res = parse(good, language="pmo")
    assert res.ok, res.format_diagnostics(good)
    assert parse(render(res.ast, "pmo"), language="pmo").ok

    bad = '''model Foo
  parameter BadType k = 1;
  field Real T(missing_domain);
equation
  T = 1
end Bar;
'''
    res_bad = parse(bad, language="pmo")
    codes = {d.code for d in res_bad.diagnostics}
    assert {"PMO003", "PMO005", "PMO007", "PMO008"} <= codes


# --------------------------------------------------------------------------- 8. Auto-detection & Token spans
def test_language_autodetection_and_token_spans():
    assert detect_language("case.sif") == "sif"
    assert detect_language("mesh.grd") == "elmergrid"
    assert detect_language("mesh.elements") == "elmermesh"
    assert detect_language("part.geo") == "gmsh_geo"
    assert detect_language("part.msh") == "gmsh_msh"
    assert detect_language("cantilever.bdf") == "nastran"
    assert detect_language("system/fvSchemes") == "openfoam"
    assert detect_language("model_0000.rad") == "opencourant"
    assert detect_language("fin.pmo") == "pmo"

    toks, diags = tokenize("Simulation\n  Coordinate System = Cartesian 2D\nEnd\n", "sif", "test.sif")
    assert not diags
    assert toks[0].span.line == 1 and toks[0].span.col == 1
    assert any(t.kind == "EQ" and t.span.line == 2 for t in toks)
