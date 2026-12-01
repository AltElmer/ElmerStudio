"""Regression: Elmer's "Flow Bodyforce" is a force per unit mass (FlowSolve multiplies it by the density).

On main, Gravity wrote rho*g and Volume Force wrote F unchanged, so both came out a factor rho too large
(measured with Elmer 9.0: a 1 m water column gave a hydrostatic pressure difference of 9.8e6 Pa instead of
9.8e3 Pa).  Independent reference: dp = rho * g * H  (Gravity)  and  dp = F * H  (Volume Force F in N/m^3).
Stokes flow keeps the solve linear, so there is no convergence question.
"""
from __future__ import annotations

import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner

H = 1.0


def _column_dp(elmer, kind):
    m = B.new_model("2D", ["spf"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w="0.1", h=str(H))
    geo = build_geometry(m, display=False)
    B.add_material(m, "Water, liquid", all_domains=True)
    ph = comp.child("physics.spf")
    ph.props["stokes"] = True
    dom = list(geo.select("domain"))
    if kind == "gravity":
        B.add_feature(m, ph, "spf.gravity", dom)
    else:
        B.add_feature(m, ph, "spf.vf", dom, Fx="0", Fy="-9810[N/m^3]")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", ymin=H - 1e-6), p0="1[Pa]")
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=10)
    rho = float(comp.child("materials").children[0].props["values"]["rho"])
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_hydro_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    p = np.asarray(sol.evaluate("p", 0), dtype=float)
    return float(p.max() - p.min()), rho


def test_gravity_gives_hydrostatic_pressure(elmer):
    dp, rho = _column_dp(elmer, "gravity")
    assert dp == pytest.approx(rho * 9.81 * H, rel=0.02), f"dp = {dp:.6g} Pa, rho*g*H = {rho * 9.81 * H:.6g} Pa"


def test_volume_force_gives_force_times_height(elmer):
    dp, _ = _column_dp(elmer, "vf")
    assert dp == pytest.approx(9810.0 * H, rel=0.02), f"dp = {dp:.6g} Pa, F*H = {9810.0 * H:.6g} Pa"
