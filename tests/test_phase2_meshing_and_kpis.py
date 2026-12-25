"""Tests for Phase 2 #9: Physics-controlled electrode meshing, ISO 4287 surface-finish KPIs
(Ra, Rq, Rz, uniformity ratio, i_avg), and electropolishing default plots."""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elmerstudio.core import builder as B
from elmerstudio.core.electrochem import electrode_kpis, profile_roughness
from elmerstudio.core.examples import EXAMPLES
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.physics import physics_def
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner


def test_profile_roughness_matches_exact_sine_wave_iso4287():
    """For y(x) = a*cos(2*pi*x/lam) + slope*x + c0 over an integer number of periods,
    ISO 4287 roughness after linear detrending is exactly Ra = 2a/pi, Rq = a/sqrt(2), Rz = 2a."""
    a, lam = 5e-6, 200e-6
    x = np.linspace(0, 2 * lam, 2001)
    y = a * np.cos(2 * np.pi * x / lam) + 0.05 * x - 12e-6
    r = profile_roughness(x, y)
    assert r["Ra"] == pytest.approx(2 * a / math.pi, rel=1e-4)
    assert r["Rq"] == pytest.approx(a / math.sqrt(2), rel=1e-4)
    assert r["Rz"] == pytest.approx(2 * a, rel=1e-4)


def test_physics_controlled_mesh_refines_electrode_boundaries():
    """Physics-controlled mesh automatically creates finer boundary elements on active cd.es electrodes
    than an identical geometry without an Electrode Surface (and finer still when tds is also active)."""
    def _anode_edge_count(with_es: bool, with_tds: bool):
        phys = ["cd", "tds"] if with_tds else ["cd"]
        m = B.new_model("2D", phys, "stationary")
        g = m.component.child("geometry")
        m.create("geom.rectangle", g, index=0, w="0.02", h="0.01")
        geo = build_geometry(m, display=False)
        bot = geo.select("boundary", ymax=1e-9)
        if with_es:
            B.add_feature(m, m.component.child("physics.cd"), "cd.es", bot, phis="0.1[V]", kin="bv")
        mesh = build_mesh(m)
        return sum(len(conn) for _gt, conn in mesh.bnd[bot[0]])

    n_bare = _anode_edge_count(with_es=False, with_tds=False)
    n_cd = _anode_edge_count(with_es=True, with_tds=False)
    n_tcd = _anode_edge_count(with_es=True, with_tds=True)
    assert n_cd > n_bare, (n_bare, n_cd)
    assert n_tcd >= n_cd, (n_cd, n_tcd)


def test_electropolishing_kpis_and_default_plots_track_levelling(elmer):
    """Built-in cd.es1.Ra, cd.es1.Rq, cd.es1.Rz, cd.es1.iavg, cd.es1.unif evaluate directly on
    the electropolishing example, match exact sine roughness at t=0, and show Ra/Rz decreasing over time."""
    m = EXAMPLES["electropolishing"][1]()
    cd = m.component.child("physics.cd")
    plots = physics_def("cd").plots(cd, 2, "time")
    assert any(p["expr"] == "cd.dispMag" for p in plots), plots

    geo = build_geometry(m, display=False)
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_kpi_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    fi = sol.frame_index("last")

    a0 = 5e-6
    ra0 = float(sol.evaluate("cd.es1.Ra", 0)[0])
    rq0 = float(sol.evaluate("cd.es1.Rq", 0)[0])
    rz0 = float(sol.evaluate("cd.es1.Rz", 0)[0])
    ra1 = float(sol.evaluate("cd.es1.Ra", fi)[0])
    rz1 = float(sol.evaluate("cd.es1.Rz", fi)[0])
    iavg = float(sol.evaluate("cd.es1.iavg", fi)[0])
    unif0 = float(sol.evaluate("cd.es1.unif", 0)[0])
    unif1 = float(sol.evaluate("cd.es1.unif", fi)[0])

    # Initial profile is a0*cos(2*pi*s): Ra = 2*a0/pi, Rq = a0/sqrt(2), Rz = 2*a0
    assert ra0 == pytest.approx(2 * a0 / math.pi, rel=0.03)
    assert rq0 == pytest.approx(a0 / math.sqrt(2), rel=0.03)
    assert rz0 == pytest.approx(2 * a0, rel=0.03)
    # Levelling reduces Ra, Rz, and peak/avg current crowding over time while galvanostatic i_avg stays 2000 A/m^2
    assert ra1 < ra0 and rz1 < rz0, (ra0, ra1, rz0, rz1)
    assert iavg == pytest.approx(2000.0, rel=1e-4)
    assert unif0 > 1.05 and unif1 < unif0, (unif0, unif1)

    # Also verify direct electrode_kpis helper agrees with result expressions
    an = next(f for f in cd.children if f.kind == "cd.es")
    kpis = electrode_kpis(sol, an.selection.entities, fi)
    assert kpis["Ra"] == pytest.approx(ra1, rel=1e-12)
    assert kpis["i_avg"] == pytest.approx(iavg, rel=1e-12)
