"""Issue #12: magnetic energy not available as a result, and B.H integrals off at material interfaces.

coil_axi: 2D axisymmetric stationary model, copper coil around an iron core (mur = 4000),
driven by J0 = 2 A/mm^2.  Elmer 9.0 MagnetoDynamics2D + MagnetoDynamicsCalcFields with
"Calculate Elemental Fields = True" writes per-body ("elemental") B and H to side files
(sides_t*.vtu); "Separate Magnetic Energy = True" makes CalcFields add "res: Magnetic
Field Energy" to the scalars file (SaveScalars solver).  A planar model (a C-core with two
conductors) checks the same in a model that is not axisymmetric.

Studio exposes:
* mf.Wm = 0.5 B.H energy density, evaluated pointwise with per-body fields.  Integrating it over
  each body with that body's fields reproduces Elmer's global field-energy scalar to the
  discretization error, which shrinks with the mesh (planar test).
* mf.W_mag / magnetic_field_energy: Elmer's global Magnetic Field Energy scalar (per radian for
  axisymmetric models; Solution.scalar() applies the x 2 pi turn).  Elmer integrates H.dB
  (CalcFields.F90: with an H-B curve the density is the integral of H over |B|, w_dens, summed into
  Energy(2)); that is 0.5 B.H only for a linear material, which is all that Studio's magnetic
  fields interface offers today.

Independent references used below, none of them Elmer's scalar through the same path:
the work of the coil, 1/2 integral(A.J) dV; the energy of each body from its own B and its relative
permeability, B^2/(2 mu0 mur); the analytic overestimate of an energy that uses mu0 everywhere.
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
    interface) misses Elmer by 13 % on this mesh, so this test fails if the side fields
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


def _mur_of(sol, d, iron_d):
    from elmerstudio.core.materials import LIBRARY
    return float(LIBRARY["Iron (soft magnetic)"][1]["mur"]) if d == iron_d else float(LIBRARY["Air"][1]["mur"])


def test_energy_of_each_body_is_b_squared_over_two_mu(elmer):
    """An independent value for the per-body energy: in a linear body 0.5 B.H = B^2/(2 mu0 mur) with the relative
    permeability of its material, from the model and not from the H field.  The integral of mf.Wm over each of
    the three bodies (air, iron, copper) must match it, which checks that B and H of one body are paired and
    that H is the one of that body (a smeared H would be off by up to mur at the iron surface)."""
    sol = _solve()
    i = sol.frame_index("last")
    mu0 = 4e-7 * math.pi
    iron_d, _ = _iron(sol, i)
    for d in sorted(sol.topo.bulk):
        w = sol._integrate_values(sol.evaluate("mf_wm", i, side=d), "domain", [d], revolved=True)
        b = sol.evaluate("mf_normB", i, side=d)
        expected = sol._integrate_values(b * b / (2 * mu0 * _mur_of(sol, d, iron_d)), "domain", [d], revolved=True)
        assert w == pytest.approx(expected, rel=1e-6), f"body {d}"


def test_uniform_permeability_energy_is_the_known_factor_too_large(elmer):
    """Negative control with its number: an energy B^2/(2 mu0) that uses the permeability of vacuum in the iron
    too is, body by body, mur times the true energy (B of the body, mur = 4000 in the iron, 1 elsewhere).  The
    total is therefore sum(mur_d W_d) / sum(W_d) times Elmer's energy; that ratio (8.9 here) is what is asserted,
    not just 'a lot more'."""
    sol = _solve()
    i = sol.frame_index("last")
    mu0 = 4e-7 * math.pi
    iron_d, _ = _iron(sol, i)
    naive, true, expected_ratio_num = 0.0, 0.0, 0.0
    for d in sorted(sol.topo.bulk):
        b = sol.evaluate("mf_normB", i, side=d)
        naive += sol._integrate_values(b * b / (2 * mu0), "domain", [d], revolved=True)
        w = sol._integrate_values(sol.evaluate("mf_wm", i, side=d), "domain", [d], revolved=True)
        true += w
        expected_ratio_num += _mur_of(sol, d, iron_d) * w
    assert naive == pytest.approx(expected_ratio_num, rel=1e-6)
    ratio = naive / _elmer_full(sol, i)
    assert ratio == pytest.approx(expected_ratio_num / true, rel=TOL_AGREE)
    assert ratio > 8.0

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


def test_domain_integrals_use_each_bodys_own_fields(elmer):
    """What the per-body path changes for the integrals of other expressions.  An expression of fields that do
    not jump at the interfaces (a constant) is unchanged to rounding.  Integrals of |B| and |H| move by 0.16 % and
    0.45 % (their tangential parts jump at the iron surface); one of B.H, which jumps in both factors, by 10 %
    (measured on this model): there the nodal field is wrong, which is the point of the per-body path."""
    sol = _solve()
    i = sol.frame_index("last")

    def both(expr):
        return (sol.integrate(expr, i, revolved=True),
                sol._integrate_values(sol.evaluate(expr, i), "domain", revolved=True))

    one, one_nodal = both("1")
    assert one == pytest.approx(one_nodal, rel=1e-12)
    nb, nb_nodal = both("mf_normB")
    nh, nh_nodal = both("mf_normH")
    assert nb != nb_nodal and nb == pytest.approx(nb_nodal, rel=5e-3)
    assert nh != nh_nodal and nh == pytest.approx(nh_nodal, rel=1e-2)
    bh, bh_nodal = both("mf_normB*mf_normH")
    assert abs(bh - bh_nodal) / bh > 0.05


def test_views_of_a_magnetic_solution_integrate(elmer):
    """A parametric extrusion and a mirror of a solution that has per-body fields: the extrusion used to fail in
    integrate() (it asked the base solution for its per-body fields and then looked for the base's domains in
    the extrusion, which has none).  A view integrates its own nodal values; two layers of the same frame at z = 0
    and 1 (geometry units, mm here) make a volume that thick, so its integral of a constant is the area times it."""
    from elmerstudio.core.datasets import Mirror, ParametricExtrusion

    sol = _solve()
    i = sol.frame_index("last")
    ext = ParametricExtrusion([(sol, i, 0.0), (sol, i, 1.0)])
    area = sol._integrate_values(np.ones(len(sol.topo.nodes)), "domain")
    assert ext.integrate("1", 0) == pytest.approx(area * sol.scale, rel=1e-9)
    x = sol._integrate_values(sol.evaluate("x", i), "domain")                  # a field both meshes integrate exactly
    assert ext.integrate("x", 0) == pytest.approx(x * sol.scale, rel=1e-9)
    assert np.isfinite(ext.integrate("mf_normB", 0)) and ext.integrate("mf_normB", 0) > 0
    mir = Mirror(sol, "x")
    assert mir.integrate("mf_normB", i, revolved=True) == pytest.approx(2 * sol.integrate("mf_normB", i, revolved=True))


def test_maxmin_of_entities_that_are_not_bodies(elmer):
    """maxmin over a list that has a number which is no body (a boundary number, say) is the maximum over the bodies
    in it, and over none of them it is NaN, as integrate() answers."""
    sol = _solve()
    i = sol.frame_index("last")
    only = sol.maxmin_locations("mf_normB", i, "domain", [2])
    mixed = sol.maxmin_locations("mf_normB", i, "domain", [2, 999])
    assert mixed == only and np.isfinite(only["max"])
    assert np.isnan(sol.maxmin_locations("mf_normB", i, "domain", [999])["max"])
    assert np.isnan(sol.integrate("mf_normB", i, "domain", [999]))


# ------------------------------------------------------------------ a planar model (not axisymmetric)


def _planar(hmax):
    """A C-core: iron core |x| < 10 mm, |y| < 30 mm, with a conductor on either side carrying +J and -J (2 A/mm^2),
    in air.  Planar: energies are per metre of depth."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.geometry import build_geometry
    m = B.new_model("2D", ["mf"], "stationary")
    g = m.component.child("geometry")
    g.props["unit"] = "mm"
    parts = [m.create("geom.rectangle", g, index=k, w=w, h=h, x=x, y=y)
             for k, (w, h, x, y) in enumerate([("200", "200", "-100", "-100"), ("20", "60", "-10", "-30"),
                                               ("10", "40", "15", "-20"), ("10", "40", "-25", "-20")])]
    m.create("geom.union", g, index=4, input=[p.tag for p in parts])
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    core = geo.select("domain", xmin=-10, xmax=10, ymin=-30, ymax=30)
    right = geo.select("domain", xmin=15, xmax=25, ymin=-20, ymax=20)
    left = geo.select("domain", xmin=-25, xmax=-15, ymin=-20, ymax=20)
    B.add_material(m, "Iron (soft magnetic)", core)
    B.add_material(m, "Copper", right + left)
    mf = m.component.child("physics.mf")
    B.add_feature(m, mf, "mf.ecd", right, Jz="2[A/mm^2]")
    B.add_feature(m, mf, "mf.ecd", left, Jz="-2[A/mm^2]")
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax=str(hmax), hmin=str(hmax / 5))
    m.create("mesh.ftri", mesh)
    return m, right, left


_PLANAR = {}


def _solve_planar(hmax):
    if hmax not in _PLANAR:
        import tempfile
        from elmerstudio.core.elmer import find_elmer
        m, right, left = _planar(hmax)
        folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_mf_planar_"), find_elmer()).run()
        _PLANAR[hmax] = (Solution(folders[-1]), right, left)
    return _PLANAR[hmax]


def test_planar_energy_agrees_with_elmer_and_converges(elmer):
    """The same comparison as for the coil, on a planar model: no turn factor, J/m.  The side-resolved integral of
    mf.Wm approaches Elmer's scalar as the mesh is refined (measured: 1.5 % at hmax = 10 mm, 0.55 % at 5 mm; 2.9 %
    on the default mesh, 0.12 % at 2.5 mm), the plain nodal integral does not come close (7 %, 3.7 %).  The work of
    the conductors, 1/2 integral(A.J) dA, is a third value that uses neither field: within 1 %."""
    errs = {}
    for h in (10, 5):
        sol, right, left = _solve_planar(h)
        i = sol.frame_index("last")
        w_elmer = float(sol.scalar("mf.W_mag", i))
        assert w_elmer == pytest.approx(float(sol.evaluate("magnetic_field_energy", i)[0]), rel=1e-12)   # no 2 pi turn
        assert sol.describe("magnetic_field_energy")[1] == "J/m"
        side = sol.integrate("mf_wm", i)
        nodal = sol._integrate_values(sol.evaluate("mf_wm", i), "domain")
        errs[h] = (abs(side - w_elmer) / w_elmer, abs(nodal - w_elmer) / w_elmer)
        az = sol.evaluate("Az", i)
        work = 0.5 * 2e6 * (sol._integrate_values(az, "domain", right) - sol._integrate_values(az, "domain", left))
        assert work == pytest.approx(w_elmer, rel=0.01)
    assert errs[5][0] < 0.01 and errs[10][0] < 0.02
    assert errs[5][0] < 0.6 * errs[10][0]                          # converging
    assert errs[5][1] > 3 * errs[5][0] and errs[10][1] > 3 * errs[10][0]
