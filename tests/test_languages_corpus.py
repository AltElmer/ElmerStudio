"""Real-world round-trip corpus gate: every backend file that Elmer Studio's own emitters produce
must parse cleanly with zero errors under the canonical parsers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam import dicts as foam_dicts
from elmerstudio.core.backends.opencourant import Deck, Material, PartSpec, write_engine_deck, write_starter_deck
from elmerstudio.core.elmergrid import Layout, grd_text
from elmerstudio.core.examples import EXAMPLES
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.languages import parse
from elmerstudio.core.sif import build_sif


@pytest.mark.parametrize("key", sorted(EXAMPLES))
def test_corpus_every_example_sif_parses_cleanly(key):
    m = EXAMPLES[key][1]()
    geo = build_geometry(m, display=False)
    st = m.studies()[0]
    sif_text = build_sif(m, st, B.study_steps(st)[0], geo, 1000).text
    res = parse(sif_text, language="sif", source=f"{key}.sif")
    assert res.ok, f"Example '{key}' emitted SIF with parser errors:\n{res.format_diagnostics(sif_text)}"
    assert res.ast.sections("Simulation")
    assert res.ast.sections("Solver")


def test_corpus_elmergrid_2d_and_3d_emitted_grd_parse_cleanly():
    # 2D rectangle model -> Layout -> grd_text
    m2 = B.new_model("2D", ["ht"], "stationary")
    m2.create("geom.rectangle", m2.component.child("geometry"), index=0, w="1", h="0.5")
    geo2 = build_geometry(m2, display=False)
    grd2 = grd_text(Layout(geo2), h=0.2, order=1, shape="quad")
    res2 = parse(grd2, language="elmergrid", source="rect2d.grd")
    assert res2.ok, res2.format_diagnostics(grd2)

    # 3D block model -> Layout -> grd_text
    m3 = B.new_model("3D", ["ht"], "stationary")
    m3.create("geom.block", m3.component.child("geometry"), index=0, dx="1", dy="0.5", dz="0.25")
    geo3 = build_geometry(m3, display=False)
    grd3 = grd_text(Layout(geo3), h=0.25, order=1, shape="quad")
    res3 = parse(grd3, language="elmergrid", source="block3d.grd")
    assert res3.ok, res3.format_diagnostics(grd3)


def test_corpus_opencourant_emitted_starter_and_engine_decks_parse_cleanly():
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mat = Material(rho=7850.0, E=2.1e11, nu=0.3, yield_stress=250e6, hardening=1e9)
    part = PartSpec(name="tet", kind="tetra4", conn=np.array([[0, 1, 2, 3]]), material=mat)
    deck = Deck(nodes=nodes, parts=[part], end_time=1e-3, output_interval=1e-4,
                fixed=[("111", "111", np.array([0]))], velocity=(0.0, 0.0, -1.0))
    starter = write_starter_deck(deck)
    engine = write_engine_deck(deck)

    r_start = parse(starter, language="opencourant", source="model_0000.rad")
    assert r_start.ok, r_start.format_diagnostics(starter)
    assert r_start.ast.deck_kind == "starter"

    r_eng = parse(engine, language="opencourant", source="model_0001.rad")
    assert r_eng.ok, r_eng.format_diagnostics(engine)
    assert r_eng.ast.deck_kind == "engine"


def test_corpus_openfoam_dicts_emitted_parse_cleanly():
    text = (
        foam_dicts.header("volScalarField", "T", "0")
        + "dimensions [0 0 0 1 0 0 0];\n"
        + f"internalField {foam_dicts.field_value(np.array([300.0, 300.0]), n=2)};\n"
        + "boundaryField\n{\n    wall\n    {\n        type fixedValue;\n"
        + f"        value {foam_dicts.field_value(np.array([300.0, 310.0, 320.0]), n=3)};\n    }}\n}}\n"
    )
    res = parse(text, language="openfoam", source="0/T")
    assert res.ok, res.format_diagnostics(text)


def test_corpus_pdae_example_and_translated_pmo_parse_cleanly():
    repo_root = Path(__file__).resolve().parents[1]
    cooling_fin = repo_root / "examples" / "pdae" / "cooling_fin.pmo"
    text = cooling_fin.read_text(encoding="utf-8")
    res = parse(text, language="pmo", source=str(cooling_fin))
    assert res.ok, res.format_diagnostics(text)
    assert res.ast.name == "CoolingFin"
    assert len(res.ast.equations) >= 5


def test_corpus_nastran_emitted_deck_parses_cleanly(tmp_path):
    from elmerstudio.core.backends.nastran.deck import plan_deck, write_deck
    from elmerstudio.core.meshing import build_mesh

    m = B.new_model("2D", ["solid"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.2")
    B.add_material(m, "Structural steel", all_domains=True)
    geo = build_geometry(m, display=False)
    solid = m.component.child("physics.solid")
    B.add_feature(m, solid, "solid.fixed", geo.select("boundary", xmax=1e-6))
    B.add_feature(m, solid, "solid.bload", geo.select("boundary", xmin=1 - 1e-6), Fy="-1000")
    mesh = build_mesh(m)
    st = m.studies()[0]
    plan = plan_deck(m, st, B.study_steps(st)[0])
    bdf_path = tmp_path / "model.bdf"
    write_deck(plan, mesh, m, str(bdf_path))
    bdf_text = bdf_path.read_text(encoding="utf-8")
    res = parse(bdf_text, language="nastran", source="model.bdf")
    assert res.ok, res.format_diagnostics(bdf_text)
    assert len(res.ast.cards("GRID")) >= 4
    assert len(res.ast.cards("MAT1")) == 1
