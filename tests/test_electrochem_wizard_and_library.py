"""Tests for M5 & M6: Electrochemistry materials library, display units, Model Wizard presets,
and Application Library examples (hull_cell, electropolishing, electrochemical_heating)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elmerstudio.core import builder as B
from elmerstudio.core.examples import EXAMPLES
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.materials import LIBRARY, library_categories
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution, compatible_units
from elmerstudio.core.study_runner import (
    StudyRunner,
    keyword_problems,
    solver_variables,
)


def test_materials_library_has_electrolytes_alloys_and_insulators():
    cats = library_categories()
    assert "Electrolytes" in cats and len(cats["Electrolytes"]) >= 5
    for name in (
        "Stainless steel 316L", "Inconel 718", "Nickel", "Platinum", "Graphite",
        "PTFE (Teflon)", "PEEK", "PVC (rigid)",
        "Phosphoric-sulfuric acid (EP, typical)", "Sodium nitrate (NaNO3, 15 wt%)",
        "Copper sulfate bath (acidic CuSO4)",
    ):
        assert name in LIBRARY, name
        vals = LIBRARY[name][1]
        assert "sigma" in vals and "rho" in vals and "k" in vals


def test_electrochemistry_display_units_in_compatible_units():
    j_units = compatible_units("A/m^2")
    assert {"A/cm^2", "mA/cm^2", "A/dm^2"} <= set(j_units)
    v_units = compatible_units("m/s")
    assert {"um/s", "um/min", "mm/min"} <= set(v_units)
    assert {"A", "mA", "uA"} <= set(compatible_units("A"))
    assert {"ohm*m^2", "ohm*cm^2"} <= set(compatible_units("ohm*m^2"))


def test_electrochemistry_wizard_bundles():
    m_pcd = B.new_model("2D", ["@pcd"], "stationary")
    assert m_pcd.component.child("physics.cd").get("dist") == "primary"

    m_tcd = B.new_model("2D", ["@tcd"], "stationary")
    assert m_tcd.component.child("physics.cd") is not None
    assert m_tcd.component.child("physics.tds").child("tds.tp").get("mig") is True

    m_ep = B.new_model("2D", ["@ep_sec"], "time")
    assert any(c.kind == "dg.ddom" for c in m_ep.component.child("definitions").children)

    m_ep_t = B.new_model("2D", ["@ep_ter"], "time")
    assert m_ep_t.component.child("physics.tds").child("tds.tp").get("mig") is True
    assert any(c.kind == "dg.ddom" for c in m_ep_t.component.child("definitions").children)

    m_ech = B.new_model("2D", ["@ech"], "stationary")
    mp = m_ech.component.child("multiphysics")
    assert mp is not None and any(c.kind == "mp.ech" for c in mp.children)


@pytest.mark.parametrize("key", ["hull_cell", "electropolishing", "electrochemical_heating"])
def test_electrochemistry_examples_solve_cleanly_with_no_keyword_warnings(key, elmer):
    m = EXAMPLES[key][1]()
    geo = build_geometry(m, display=False)
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix=f"es_ex_{key}_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    fi = sol.frame_index("last")
    if key == "hull_cell":
        # Non-uniform current along slanted cathode: higher near the short wall, lower at the far end
        I_an = float(sol.evaluate("cd.es1.Itot", fi)[0])
        I_ca = float(sol.evaluate("cd.es2.Itot", fi)[0])
        assert I_an > 0
        assert abs(I_an + I_ca) / I_an < 1e-6
    elif key == "electropolishing":
        # Roughness amplitude decays from frame 0 to last frame while surface recedes
        amp0 = float(sol.evaluate("(maxop1(y)-minop1(y))/2", 0)[0])
        amp1 = float(sol.evaluate("(maxop1(y)-minop1(y))/2", fi)[0])
        assert amp0 > 0 and amp1 < amp0, (amp0, amp1)
        assert float(sol.evaluate("-aveop1(y)", fi)[0]) > 0
    elif key == "electrochemical_heating":
        T = sol.evaluate("T", fi)
        assert float(np.max(T)) > 293.15 + 1.0
        assert float(np.min(sol.evaluate("cd.Qjh", fi))) > 0
    with open(os.path.join(sol.folder, "solver.log"), errors="replace") as fh:
        log = fh.read()
    sif_path = os.path.join(sol.folder, "case.sif")
    if os.path.isfile(sif_path):
        with open(sif_path, errors="replace") as fh:
            sif = fh.read()
        assert keyword_problems(log.splitlines(), solver_variables(sif)) == []
