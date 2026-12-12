"""Tests for M4: COMSOL waveform functions (Step, Ramp, Rectangle/Pulse, Piecewise) and
COMSOL geometry selections (Explicit, Cylinder, Ball, Union, Difference, Complement)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry, named_selections
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif, global_eval_funcs
from elmerstudio.core.study_runner import StudyRunner


def test_step_ramp_rect_piecewise_python_and_sif():
    """Step (C2 smooth & sharp), Ramp (with cutoff), periodic Rectangle pulse, and Piecewise
    evaluate identically in Python (global_eval_funcs) and compile cleanly to Elmer MATC."""
    m = B.new_model("2D", ["cd"], "stationary")
    g = m.global_defs
    m.create("func.step", g, fname="st_s", loc="0.5", from_v="1", to_v="3", smooth_on=True, smooth="0.2")
    m.create("func.step", g, fname="st_h", loc="0.5", from_v="0", to_v="2", smooth_on=False)
    m.create("func.ramp", g, fname="rm1", loc="0.2", slope="5", cutoff_on=True, cutoff="2")
    m.create("func.rect", g, fname="pul", lower="0", upper="0.25", val_in="10", val_out="1",
             periodic=True, period="1", smooth_on=False)
    m.create("func.pw", g, fname="pw1", arg="x",
             table=[{"start": "0", "end": "1", "expr": "2*x"}, {"start": "1", "end": "2", "expr": "5"}])
    fns = global_eval_funcs(g, m.parameters())

    # Smooth C2 step: 1 before 0.4, 2 at midpoint 0.5, 3 after 0.6
    assert fns["st_s"](0.3) == pytest.approx(1.0)
    assert fns["st_s"](0.5) == pytest.approx(2.0)
    assert fns["st_s"](0.7) == pytest.approx(3.0)
    assert 1.0 < fns["st_s"](0.45) < 2.0
    # Sharp step
    assert fns["st_h"](0.49) == pytest.approx(0.0)
    assert fns["st_h"](0.51) == pytest.approx(2.0)
    # Ramp with cutoff
    assert fns["rm1"](0.1) == pytest.approx(0.0)
    assert fns["rm1"](0.4) == pytest.approx(1.0)
    assert fns["rm1"](1.0) == pytest.approx(2.0)
    # Periodic pulse train (25% duty cycle, period 1)
    assert fns["pul"](0.1) == pytest.approx(10.0)
    assert fns["pul"](0.5) == pytest.approx(1.0)
    assert fns["pul"](2.1) == pytest.approx(10.0)
    assert fns["pul"](2.6) == pytest.approx(1.0)
    # Piecewise
    assert fns["pw1"](0.5) == pytest.approx(1.0)
    assert fns["pw1"](1.5) == pytest.approx(5.0)
    assert fns["pw1"](2.5) == pytest.approx(0.0)

    # Verify SIF compilation in a real model with spatial/voltage expressions using these functions
    geom = m.component.child("geometry")
    m.create("geom.rectangle", geom, index=0, w="1", h="1")
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma="st_s(x)+rm1(y)+pul(x)+pw1(x)")
    st = m.studies()[0]
    sif = build_sif(m, st, B.study_steps(st)[0], geo, 100)
    assert "MATC" in sif.text and "floor(" in sif.text


def test_periodic_rectangle_pulse_drives_elmer_solve(elmer):
    """A periodic Rectangle pulse function rect1(t) drives a pulsed galvanostatic deforming anode."""
    F_val = 96485.33212
    M_val, NEL, RHO = 55.845e-3, 2.0, 7870.0
    C = M_val / (NEL * F_val * RHO)
    m = B.new_model("2D", ["cd"], "time")
    # 50% duty cycle: 1000 A/m^2 for [0, 50) and [100, 150), 0 for [50, 100)
    m.create("func.rect", m.global_defs, fname="pulse", lower="0", upper="49.999",
             val_in="1000", val_out="0", periodic=True, period="100", smooth_on=False)
    g = m.component.child("geometry")
    g.props["unit"] = "um"
    m.create("geom.rectangle", g, index=0, w="200", h="300")
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.props["dist"] = "primary"
    cd.child("cd.elyte").props.update(sigma_src="user", sigma="10[S/m]")
    bot = geo.select("boundary", ymax=1e-6)
    top = geo.select("boundary", ymin=300 - 1e-6)
    an = B.add_feature(m, cd, "cd.es", bot, control="avg_current", iavg="pulse(t)", phis="0.03[V]",
                       kin="primary", moving=True, M=f"{M_val}[kg/mol]", nel=str(NEL), rhom=f"{RHO}[kg/m^3]")
    B.add_feature(m, cd, "cd.pot", top, phil0="0[V]")
    m.create("dg.ddom", m.component.child("definitions"), integrator="euler")
    st = m.studies()[0]
    B.study_steps(st)[0].props["times"] = "0 50 100 150"
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_rect_pulse_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    ents = list(an.selection.entities)
    hs = []
    for k in range(len(sol.frames)):
        sol.frame_index(k)
        ids = np.unique(np.concatenate([np.asarray(c).ravel() for b in ents for _gt, c in sol.topo.bnd[b]]))
        hs.append(-float(np.mean(sol.topo.nodes[ids, 1] * sol.scale)))
    # On [0, 50]: +50s of 1000 A/m^2; on [50, 100]: 0 A/m^2 (flat!); on [100, 150]: +50s more!
    assert hs[1] == pytest.approx(C * 1000.0 * 50.0, rel=1e-3)
    assert hs[2] == pytest.approx(hs[1], abs=1e-12)
    assert hs[3] == pytest.approx(C * 1000.0 * 100.0, rel=1e-3)


def test_comsol_selections_3d_nozzle_and_booleans():
    """Cylinder, Ball, Explicit, Union, Difference, and Complement selections work on a 3D cell with
    a circular disc anode on the bottom face (testing exact vertex/CoM inclusion, not just bbox corners)."""
    m = B.new_model("3D", ["cd"], "stationary")
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    box = m.create("geom.block", g, index=0, w="20", d="20", h="10", base="center", z="5")
    # Imprint a circular cathode disc of radius 3 mm at z = 10 mm and a circular anode disc of radius 4 mm at z = 0
    c_an = m.create("geom.cylinder", g, index=1, r="4", h="2", x="0", y="0", z="-2")
    c_ca = m.create("geom.cylinder", g, index=2, r="3", h="2", x="0", y="0", z="10")
    m.create("geom.union", g, index=3, input=[box.tag, c_an.tag, c_ca.tag], interior=True)

    # Cylinder Selection picks ONLY the bottom anode disc (r <= 4.1 mm, z in [-0.5, 0.5])
    s_an = m.create("geom.cylsel", g, index=4, level="boundary", r="4.1", rin="0", zbot="-0.5", ztop="0.5",
                    x="0", y="0", z="0", axis="z", cond="inside")
    # Ball Selection picks the top cathode disc (centered at (0,0,10), r = 3.5 mm)
    s_ca = m.create("geom.ballsel", g, index=5, level="boundary", r="3.5", x="0", y="0", z="10", cond="inside")
    # Union Selection = both electrodes
    s_both = m.create("geom.unionsel", g, index=6, level="boundary", inputs=f"{s_an.tag}, {s_ca.tag}")
    # Complement Selection = all other boundaries
    s_rest = m.create("geom.compsel", g, index=7, level="boundary", inputs=s_both.tag)
    # Difference Selection = all minus anode = cathode + rest
    s_no_an = m.create("geom.diffsel", g, index=8, level="boundary", add="", sub=s_an.tag)
    # Explicit Selection
    s_exp = m.create("geom.expsel", g, index=9, level="boundary", entities="1 2")

    geo = build_geometry(m, display=False)
    an_ents = set(geo.named[s_an.tag][1])
    ca_ents = set(geo.named[s_ca.tag][1])
    both_ents = set(geo.named[s_both.tag][1])
    rest_ents = set(geo.named[s_rest.tag][1])
    no_an_ents = set(geo.named[s_no_an.tag][1])
    all_ents = set(geo.numbers["boundary"])

    assert len(an_ents) == 1, an_ents
    assert len(ca_ents) == 1, ca_ents
    assert an_ents.isdisjoint(ca_ents)
    assert both_ents == an_ents | ca_ents
    assert rest_ents == all_ents - both_ents
    assert no_an_ents == all_ents - an_ents
    assert geo.named[s_exp.tag][1] == [1, 2]
    # All new selection kinds appear in named_selections() for UI combo boxes
    tags = {t for t, _lbl in named_selections(m, "boundary")}
    assert {s_an.tag, s_ca.tag, s_both.tag, s_rest.tag, s_no_an.tag, s_exp.tag} <= tags
