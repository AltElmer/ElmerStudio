"""A linear-elastic plane-stress strip in uniaxial tension, solved with Elmer StressSolver.

This is NOT a gossamer-structure (prestress, geometric nonlinearity, membrane or cable) test: none of those
features exists in Studio (see docs/modules/ROOT/pages/known-limitations.adoc).  It checks the continuum Solid
Mechanics interface against the exact linear-elastic result u(L) = F L / E, a case that
tests/test_solid_dynamics.py also covers (quasi-static limit of the rod).
"""
import math
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner

# --------------------------------------------------------------------------- solver-backed membrane check


def _tension_model():
    """2D plane-stress membrane strip fixed at x = 0, pulled by traction Fx at x = L."""
    L, H, E, RHO, F = 1.0, 0.05, 200e9, 7850.0, 1e6
    m = B.new_model("2D", ["solid"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(L), h=str(H))
    geo = build_geometry(m, display=False)
    sm = m.component.child("physics.solid")
    sm.props["plane"] = "stress"
    sm.child("solid.lemm").props.update(E_src="user", E=f"{E!r}[Pa]", nu_src="user", nu="0",
                                        rho_src="user", rho=f"{RHO!r}[kg/m^3]")
    left, right = geo.select("boundary", xmax=0), geo.select("boundary", xmin=L)
    sides = geo.select("boundary", ymax=0) + geo.select("boundary", ymin=H)
    B.add_feature(m, sm, "solid.fixed", left)
    B.add_feature(m, sm, "solid.bload", right, Fx=str(F))
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    for b, n in ((sides, 40), (left + right, 2)):
        B.add_feature(m, mesh, "mesh.distribution", b, n=n)
    return m, geo, m.studies()[0], L, E, F


def tip(sol, i, name="u"):
    x = sol.topo.nodes[:, 0] * sol.scale
    on = np.isclose(x, 1.0, atol=1e-9)
    assert on.sum() >= 3
    return float(np.mean(sol.evaluate(name, i)[on]))


def test_membrane_uniaxial_tension_matches_analytical(elmer):
    """Linear-elastic membrane under uniaxial tension: tip displacement is exact,
    u(L) = F * L / E (unit thickness, nu = 0). Verified against the analytical reference."""
    m, geo, st, L, E, F = _tension_model()
    text = build_sif(m, st, B.study_steps(st)[0], geo, 100).text
    assert "StressSolver" in text
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_gossamer_"), elmer).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    # quasi-static limit: the first (only) stationary frame
    u = tip(sol, 0, "u")
    assert u == pytest.approx(F * L / E, rel=1e-4), u
    assert u > 0
    assert math.isfinite(u)
