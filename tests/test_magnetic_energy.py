"""Issue #12: magnetic energy not available as a result, and B.H integrals off at material interfaces.

coil_axi: 2D axisymmetric stationary model, copper coil around an iron core (mur = 4000),
driven by J0 = 2 A/mm^2.  Elmer 9.0 MagnetoDynamics2D + MagnetoDynamicsCalcFields with
"Calculate Elemental Fields = True" writes per-body ("elemental") B and H to side files
(sides_t*.vtu); "Separate Magnetic Energy = True" makes CalcFields add "res: Magnetic
Field Energy" to the scalars file (SaveScalars solver).

Studio exposes (SOLVER.KEYWORDS verified; no invented keywords):
* mf.Wm = 0.5 B.H energy density, evaluated pointwise with per-body fields.  At nodes
  shared between bodies the adjoining body's value is used, so integrating mf.Wm over
  each body with side fields reproduces Elmer's global field-energy scalar.
* mf.W_mag / magnetic_field_energy: Elmer's global Magnetic Field Energy scalar
  (per radian for axisymmetric models; Solution.scalar() applies the x 2 pi turn).

The side-resolved integral of mf.Wm agrees with Elmer's scalar within 1.6 % on the
default mesh and on a refined mesh (TOL_AGREE below allows 3 %); the plain nodal
integral (B and H continuous across the mu_r = 4000 jump) misses Elmer by ~8 % on
this mesh, so the comparison below fails if side fields are not applied and passes
only when they are.
"""

import math

import numpy as np
import pytest

from elmerstudio.core.examples import coil_axi
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner

TOL_AGREE = 0.03   # side-resolved integral vs Elmer's scalar (observed 1.6 % on default + refined meshes)


_SOLVED = {}


def _solve():
    if "sol" in _SOLVED:                 # read-only: the tests share the one run
        return _SOLVED["sol"]
    import tempfile
    from elmerstudio.core.elmer import find_elmer
    inst = find_elmer()
    m = coil_axi()
    st = m.studies()[0]
    work = tempfile.mkdtemp(prefix="es_mf_energy_")
    folders = StudyRunner(m, st, work, inst).run()
    _SOLVED["sol"] = Solution(folders[-1])
    return _SOLVED["sol"]


def _elmer_full(sol, i):
    """Elmer's global Magnetic Field Energy for this frame, in joules (x 2 pi turn applied for axisym)."""
    return float(sol.scalar("mf.W_mag", i))


@pytest.mark.parametrize("key", ["mf_wm", "magnetic_field_energy", "mf_w_mag"])
def test_mf_energy_evaluable(key, elmer):
    """mf.Wm is computable pointwise; Elmer's global Magnetic Field Energy is exposed as a scalar."""
    sol = _solve()
    i = sol.frame_index("last")
    v = sol.evaluate(key, i)
    assert np.isfinite(v).all() and v.size
    if key in ("magnetic_field_energy", "mf_w_mag"):
        assert float(v[0]) > 0.0      # global energy scalar
    else:
        assert float(np.nanmax(v)) > 0.0    # energy density: positive where the field is


def test_side_resolved_integral_matches_elmer(elmer):
    """Integral of mf.Wm over each body with per-body fields equals Elmer's scalar.

    Negative control: the plain nodal integral (B and H continuous across the material
    interface) misses Elmer by ~8 % on this mesh, so this test fails if the side fields
    are not applied (the integral then falls back to nodal fields) and passes only when
    they are.
    """
    sol = _solve()
    i = sol.frame_index("last")
    elmer = _elmer_full(sol, i)                          # 0.02299563 J for this coil
    side = sol.integrate("mf_wm", i, level="domain", revolved=True)   # per-body fields
    nodal = sol._integrate_values(sol.evaluate("mf_wm", i), "domain", revolved=True)   # smeared fields
    assert np.isfinite(side) and np.isfinite(nodal) and elmer > 0.0
    rel_side = abs(side - elmer) / elmer
    rel_nodal = abs(nodal - elmer) / elmer
    assert rel_side < TOL_AGREE, (
        f"side-resolved integral misses Elmer: {side:.6e} vs {elmer:.6e} ({rel_side:.2%})")
    assert rel_nodal > TOL_AGREE, (
        f"nodal smearing matches Elmer (it should not): {nodal:.6e} vs {elmer:.6e} ({rel_nodal:.2%})")


def test_uniform_permeability_energy_overestimates(elmer):
    """Negative control: naive 0.5 B^2/(2 mu0) with one permeability everywhere is not Elmer's energy."""
    sol = _solve()
    i = sol.frame_index("last")
    elmer = _elmer_full(sol, i)
    b = sol.evaluate("mf_normB", i)
    naive = 0.5 * b * b / (4 * math.pi * 1e-7)        # 0.5 B^2 / (2 mu0)
    naive_full = sol._integrate_values(naive, "domain", revolved=True)
    assert np.isfinite(naive_full) and elmer > 0.0
    rel = abs(naive_full - elmer) / elmer
    assert rel > 0.50, (
        f"uniform-permeability energy matches Elmer: {naive_full:.6e} vs {elmer:.6e} ({rel:.2%})")

def test_energy_scalar_is_the_work_of_the_coil(elmer):
    """An energy that does not use Elmer's own number or B.H: in a linear medium with all the current in the coil,
    W = 1/2 integral(A . J) dV.  In 2D axisymmetric Elmer's Az is A_phi, so with J = 2 A/mm^2 over the coil
    and the revolved weight 2 pi r this is the energy Studio reports (observed -1.1 %: the integrand is only
    linear between nodes)."""
    from elmerstudio.core.geometry import build_geometry
    m = coil_axi()
    sol = _solve()
    geo = build_geometry(m, display=False)
    coil = geo.select("domain", xmin=15, xmax=25, ymin=-20, ymax=20)
    i = sol.frame_index("last")
    J0 = 2e6                                                                    # A/m^2
    work = 0.5 * J0 * sol._integrate_values(sol.evaluate("Az", i), "domain", coil, revolved=True)
    assert work == pytest.approx(_elmer_full(sol, i), rel=0.03)
    assert work == pytest.approx(sol.evaluate("magnetic_field_energy", i)[0], rel=0.03)


def _iron(sol, i):
    """The iron core: the body with the largest per-body H-field jump is fixed by the model, so read it from there
    (domain whose nodes lie in x <= 10 mm and |y| <= 30 mm)."""
    P = sol.topo.nodes * sol.scale * 1e3                      # mm
    for d in sorted(sol.topo.bulk):
        nodes = np.unique(np.concatenate([np.asarray(c).ravel() for _gt, c in sol.topo.bulk[d]]))
        if P[nodes, 0].max() <= 10 + 1e-6 and np.abs(P[nodes, 1]).max() <= 30 + 1e-6:
            return d, nodes
    raise AssertionError("no iron body")


def test_plain_nodal_wm_is_non_negative_and_follows_the_body_material(elmer):
    """Issue #12, nodal plot: 0.5 B.H of Elmer's smeared nodal B and H had 10 of 414 nodes negative (min -288,
    max 594 J/m^3) on this model.  Per body, 0.5 B.H = |B|^2 / (2 mu) of that body: no node is negative, and at the
    nodes that belong to the iron only the value is |B|^2 / (2 mu0 mur) with mur = 4000 and B the iron's own."""
    sol = _solve()
    i = sol.frame_index("last")
    wm = sol.evaluate("mf_wm", i)
    assert np.isfinite(wm).all()
    assert wm.min() >= 0.0, f"{(wm < 0).sum()} of {wm.size} nodes negative, min {wm.min():.3g}"
    d, iron_nodes = _iron(sol, i)
    others = set()
    for e, blocks in sol.topo.bulk.items():
        if e != d:
            others |= set(np.unique(np.concatenate([np.asarray(c).ravel() for _gt, c in blocks])).tolist())
    only_iron = np.array([n for n in iron_nodes if n not in others])
    assert only_iron.size > 20
    B_iron = sol.evaluate("mf_normB", i, side=d)[only_iron]
    mu0 = 4e-7 * math.pi
    expected = B_iron ** 2 / (2 * mu0 * 4000.0)
    assert expected.max() > 0.0
    np.testing.assert_allclose(wm[only_iron], expected, rtol=1e-3, atol=1e-6 * expected.max())


def test_nodal_wm_integral_by_body_is_unchanged(elmer):
    """The per-body assembly is for the plain nodal field only: the integral over a body still uses that body's
    own fields (sol.integrate), so the total stays Elmer's scalar and the plain nodal integral does not replace it."""
    sol = _solve()
    i = sol.frame_index("last")
    side = sol.integrate("mf_wm", i, level="domain", revolved=True)
    assert side == pytest.approx(_elmer_full(sol, i), rel=TOL_AGREE)
    parts = [sol._integrate_values(sol.evaluate("mf_wm", i, side=d), "domain", [d], revolved=True)
             for d in sorted(sol.topo.bulk)]
    assert sum(parts) == pytest.approx(side, rel=1e-12)
