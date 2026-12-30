"""Hub-and-spoke cross-transpilation tests, explicit LossReport checks, and CLI (`elmerstudio lang`) tests."""
from __future__ import annotations

import json

from elmerstudio.core.languages import parse, run_lang_cli, transpile


def test_transpile_elmergrid_to_gmsh_geo_and_openfoam_blockmesh():
    grd = '''***** Elmer Studio *****
Version = 210903
Coordinate System = Cartesian 2D
Subcell Divisions in 2D = 1 1
Subcell Limits 1 = 0 2
Subcell Limits 2 = 0 1
Material Structure in 2D
  1
End
Elementtype = 404
Element Divisions 1 = 8
Element Divisions 2 = 4
'''
    r_geo = transpile(grd, "gmsh_geo", source_language="elmergrid")
    assert r_geo.ok, r_geo.diagnostics
    assert "Rectangle(1)" in r_geo.text
    assert parse(r_geo.text, language="gmsh_geo").ok

    # Round-trip back from gmsh_geo -> elmergrid
    r_back = transpile(r_geo.text, "elmergrid", source_language="gmsh_geo")
    assert r_back.ok
    assert "Subcell Limits 1 = 0 2" in r_back.text

    # elmergrid -> openfoam blockMeshDict
    r_of = transpile(grd, "openfoam", source_language="elmergrid")
    assert r_of.ok
    assert "blockMeshDict" in r_of.text and "hex" in r_of.text
    assert parse(r_of.text, language="openfoam").ok


def test_transpile_mesh_chain_msh_elmermesh_nastran_opencourant():
    msh = '''$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
1
1 4 2 1 1 1 2 3 4
$EndElements
'''
    r_em = transpile(msh, "elmermesh", source_language="gmsh_msh")
    assert r_em.ok and "504 1 2 3 4" in r_em.text

    r_bdf = transpile(r_em.text, "nastran", source_language="elmermesh")
    assert r_bdf.ok and "CTETRA,1,1,1,2,3,4" in r_bdf.text

    r_rad = transpile(r_bdf.text, "opencourant", source_language="nastran")
    assert r_rad.ok and "/TETRA4/1" in r_rad.text and "/NODE" in r_rad.text

    r_msh2 = transpile(r_rad.text, "gmsh_msh", source_language="opencourant")
    assert r_msh2.ok
    p = parse(r_msh2.text, language="gmsh_msh")
    assert p.ok and len(p.ast.nodes) == 4 and len(p.ast.elements) == 1


def test_transpile_sif_to_nastran_and_back_preserves_materials_and_bcs():
    sif = '''Simulation
  Coordinate System = Cartesian 3D
  Simulation Type = Steady state
End
Material 1
  Name = "Aluminium"
  Youngs modulus = Real 7e10
  Poisson ratio = Real 0.33
  Density = Real 2700
End
Boundary Condition 1
  Name = "Clamp"
  Target Boundaries(2) = 1 2
  Displacement 1 = Real 0.0
  Displacement 2 = Real 0.0
  Displacement 3 = Real 0.0
End
'''
    r_bdf = transpile(sif, "nastran", source_language="sif")
    assert r_bdf.ok
    assert "MAT1,1,7e+10,,0.33,2700" in r_bdf.text
    assert "SPC1,1,123,1,2" in r_bdf.text

    r_sif2 = transpile(r_bdf.text, "sif", source_language="nastran")
    assert r_sif2.ok
    p2 = parse(r_sif2.text, language="sif")
    assert p2.ok and len(p2.ast.sections("Material")) == 1 and len(p2.ast.sections("Boundary Condition")) == 1


def test_transpile_pmo_to_sif_and_explicit_loss_report():
    pmo = '''model BarHeat "1D heat"
  parameter Real k = 200;
  domain Real x(start=0, end=1);
  domain Real y(start=0, end=0.1);
  field Real T(x, y);
equation
  k*pder(T, x, 2) = 0;
boundary algorithm
  at(x=0): T := 300;
end BarHeat;
'''
    r_sif = transpile(pmo, "sif", source_language="pmo")
    assert r_sif.ok
    assert "$ k = 200.0" in r_sif.text
    # Structured grid + non-integer at(x=0) selector must be reported explicitly, never dropped silently
    assert any("Structured grid" in u for u in r_sif.unsupported)
    assert any("non-integer target selectors" in u for u in r_sif.unsupported)


def test_pmo_through_the_ir_gives_known_values_with_assignments():
    from elmerstudio.core.languages.pmo import from_ir, render, to_ir
    pmo = '''model M
  parameter Real q = 5;
  domain Real x(start=0, end=1);
  domain Real y(start=0, end=1);
  field Real u(x, y);
equation
  pder(u, x, 2) + pder(u, y, 2) = 0;
initial equation
  u(x, y, 0) = 0;
boundary equation
  at(x=0): u = 1;
  at(x=1): pder(u, x) = -q*sin(x);
  at(y=0): pder(u, y) = 3*u;
  at(y=1): -2*pder(u, y) = 1e-5;
  at(y=1): integral(u) = 2;
end M;
'''
    doc = parse(pmo, language="pmo").ast
    assert ":=" not in render(doc)                                      # reading and writing a file keeps its form
    text = render(from_ir(to_ir(doc)[0])[0])
    assert parse(text, language="pmo").ok, text
    given, relations = text.split("boundary algorithm")[1].split("boundary equation")
    assert "initial algorithm\n  u(x, y, 0) := 0;" in text
    assert "at(x=0): u := 1;" in given and "at(x=1): pder(u, x) := (-q * sin(x));" in given and " = " not in given
    assert "at(y=1): pder(u, y) := (1e-05)/(-2);" in given                # a known factor of the slope is divided out
    assert "at(y=0): pder(u, y) = (3 * u);" in relations and "at(y=1): integral(u) = 2;" in relations


def test_transpile_refuses_syntactically_invalid_source():
    r = transpile("Simulation\n  Coordinate System = Cartesian 2D\n", "nastran", source_language="sif")
    assert not r.ok and r.text == ""
    assert any(d.code == "SIF001" for d in r.diagnostics)


def test_lang_cli_commands(tmp_path, capsys):
    # grammars
    assert run_lang_cli(["grammars"]) == 0
    out = capsys.readouterr().out
    assert "sif.ebnf" in out and "nastran_bdf.ebnf" in out and "openfoam.ebnf" in out

    # lint valid & invalid
    good = tmp_path / "good.sif"
    good.write_text("Simulation\n  Simulation Type = Steady state\nEnd\n", encoding="utf-8")
    assert run_lang_cli(["lint", str(good)]) == 0
    assert "OK" in capsys.readouterr().out

    bad = tmp_path / "bad.sif"
    bad.write_text("Simulation\n  Simulation Type = Steady state\n", encoding="utf-8")
    assert run_lang_cli(["lint", str(bad)]) == 1
    assert "SIF001" in capsys.readouterr().out

    # parse --json
    assert run_lang_cli(["parse", str(good), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["language"] == "sif"

    # transpile -o
    grd = tmp_path / "box.grd"
    grd.write_text(
        "Coordinate System = Cartesian 2D\nSubcell Divisions in 2D = 1 1\n"
        "Subcell Limits 1 = 0 1\nSubcell Limits 2 = 0 1\n"
        "Material Structure in 2D\n  1\nEnd\n",
        encoding="utf-8",
    )
    geo_out = tmp_path / "box.geo"
    assert run_lang_cli(["transpile", str(grd), "--to", "gmsh_geo", "-o", str(geo_out)]) == 0
    assert geo_out.is_file() and "Rectangle(1)" in geo_out.read_text(encoding="utf-8")
