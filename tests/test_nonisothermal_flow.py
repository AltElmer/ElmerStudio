"""Nonisothermal Flow with buoyancy on both backends: the heated square cavity of de Vahl Davis (1983), the slot between
two chambers, the conservative wall heat flux, and what is refused.

Reference values: G. de Vahl Davis, Int. J. Numer. Methods Fluids 3 (1983) 249-264, air with Pr = 0.71; heat flow
relative to conduction 2.243 at Ra = 1e4 and 4.519 at Ra = 1e5; largest horizontal velocity on the vertical centre
line 16.178 and 34.73 (in units of diffusivity / side).

Run:  python -m pytest tests/test_nonisothermal_flow.py -s     (-s prints the measured numbers)
"""
from __future__ import annotations

import re
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam.case import FoamRefusal, check_model, plan_case
from elmerstudio.core.backends.openfoam.dialect import FoamDialect
from elmerstudio.core.examples import slot_convection
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import SifError, build_sif, gravity_constant
from elmerstudio.core.study_runner import StudyRunner

NU = {1e4: 2.243, 1e5: 4.519}
UMAX = {1e4: 16.178, 1e5: 34.73}
RHO, MU, K, CP, DT = 1.2, 1.8e-5, 1.8e-5 * 1000 / 0.71, 1000.0, 10.0


def cavity(Ra=1e4, n=32, ratio=4, buoyancy=True, gravity=None, g=9.80665):
    """Square of side 0.1 m, warm wall at x = 0, cold wall at x = L; the expansion coefficient gives the Rayleigh number
    with the gravity *g* (*gravity* is what the model says; None is the standard one)."""
    L = 0.1
    alpha = Ra * MU / RHO * (K / (RHO * CP)) / (g * DT * L ** 3)
    m = B.new_model("2D", ["spf", "ht"], "stationary")
    comp = m.component
    m.create("geom.rectangle", comp.child("geometry"), index=0, w=str(L), h=str(L))
    B.add_material(m, "Air", all_domains=True)
    comp.child("materials").children[0].props.setdefault("values", {}).update(
        {"rho": str(RHO), "mu": str(MU), "k": repr(K), "Cp": str(CP), "alpha": repr(alpha)})
    geo = build_geometry(m, display=False)
    ht = comp.child("physics.ht")
    ht.child("ht.init").props["T0"] = "300[K]"
    warm, cold = geo.select("boundary", xmax=0), geo.select("boundary", xmin=L)
    B.add_feature(m, ht, "ht.temperature", warm, T0="305[K]")
    B.add_feature(m, ht, "ht.temperature", cold, T0="295[K]")
    B.add_coupling(m, "mp.nitf").props.update({"buoy": buoyancy, "Tref": "300[K]"})
    mesh = comp.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary"), n=n, ratio=str(ratio), symmetric=True)
    if gravity is not None:
        m.create("constants", m.root.child("global"), tag="const").props["values"] = [
            {"name": "Gravity", "expr": gravity, "descr": ""}]
    return m, geo, warm, cold


def run(m, geo, backend, inst=None):
    st = m.studies()[0]
    st.props["backend"] = backend
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_nitf_"), inst).run()
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    return sol


def nusselt(sol, warm, cold):
    """(heat leaving the warm wall, heat entering the cold wall) relative to conduction, per depth."""
    i = sol.frame_index("last")
    return (-sol.integrate("ht.ntflux", i, "boundary", warm) / (K * DT),
            sol.integrate("ht.ntflux", i, "boundary", cold) / (K * DT))


def u_max(sol, L=0.1):
    x = np.linspace(0, L, 401)
    _s, _p, u = sol.line_eval("u", sol.frame_index("last"), (L / 2, 0, 0), (L / 2, L, 0), n=len(x) - 1)
    return float(np.nanmax(u)) * L / (K / (RHO * CP))


@pytest.fixture
def solver(request):
    """(backend, Elmer installation or None); skips when the solver is not installed."""
    inst = request.getfixturevalue(request.param)
    return request.param, inst if request.param == "elmer" else None


both = pytest.mark.parametrize("solver", ["elmer", "openfoam"], indirect=True)


@both
@pytest.mark.parametrize("Ra", [1e4, 1e5])
def test_heated_cavity_of_de_vahl_davis(solver, Ra):
    m, geo, warm, cold = cavity(Ra, n=32 if Ra < 5e4 else 48)
    sol = run(m, geo, *solver)
    qw, qc = nusselt(sol, warm, cold)
    u = u_max(sol)
    print(f"{solver[0]} Ra={Ra:g}: Nu warm {qw:.4f} cold {qc:.4f} (reference {NU[Ra]}), u max {u:.3f} ({UMAX[Ra]})")
    assert qw == pytest.approx(NU[Ra], rel=0.015) and qc == pytest.approx(NU[Ra], rel=0.015)
    assert u == pytest.approx(UMAX[Ra], rel=0.02)


def _middle(sol):
    x = np.array([[0.05, 0.05, 0.0]])
    return float(np.ravel(sol.point_eval("T", sol.frame_index("last"), x))[0])


@both
def test_only_the_weight_depends_on_the_temperature(solver, request, monkeypatch):
    """Boussinesq: the solution depends on the Rayleigh number, not on beta DT itself.  Here beta DT = 0.32 (weak gravity,
    large expansion): the heat flow must stay that of Ra = 1e4, and the middle of the cavity, by symmetry, at the mean
    temperature.  Control: OpenFOAM's variable-density solvers (Foundation 7 and later) without the scaling miss both."""
    weak = 9.80665e-3
    m, geo, warm, cold = cavity(1e4, gravity=str(weak), g=weak)
    sol = run(m, geo, *solver)
    (qw, qc), mid = nusselt(sol, warm, cold), _middle(sol)
    print(f"{solver[0]} beta DT = 0.32: Nu warm {qw:.4f} cold {qc:.4f} (reference {NU[1e4]}), middle {mid:.4f} K")
    assert qw == pytest.approx(NU[1e4], rel=0.015) and qc == pytest.approx(NU[1e4], rel=0.015)
    assert mid == pytest.approx(300, abs=0.02)
    if solver[0] == "openfoam" and request.getfixturevalue("openfoam").dialect.thermal_density:
        from elmerstudio.core.backends.openfoam import dialect
        monkeypatch.setattr(dialect, "LIGHT", 1.0)
        sol = run(m, geo, *solver)
        off = _middle(sol)
        print(f"openfoam without the scaling: middle {off:.4f} K, Nu {nusselt(sol, warm, cold)}")
        assert abs(off - 300) > 0.1


@both
def test_without_gravity_only_conduction_remains(solver):
    """Control: the model's constant Gravity reaches both solvers.  Zero gravity must give the heat flow of a solid."""
    m, geo, warm, cold = cavity(1e5, n=12, gravity="0")
    qw, qc = nusselt(run(m, geo, *solver), warm, cold)
    assert qw == pytest.approx(1.0, abs=1e-6) and qc == pytest.approx(1.0, abs=1e-6)


@both
def test_the_wall_heat_flux_balances_a_heat_source(solver):
    """A source in the fluid breaks the symmetry between the walls.  On a coarse even grid the normal total flux still
    carries away what the source gives; the gradient of the temperature (control) does not."""
    m, geo, warm, cold = cavity(1e4, n=16, ratio=1)
    Q = 40 * K * DT / 0.1 ** 2                                              # W/m^3; 40 times the conducted heat
    B.add_feature(m, m.component.child("physics.ht"), "ht.source", geo.select("domain"), Q0=repr(Q))
    sol = run(m, geo, *solver)
    i = sol.frame_index("last")
    out = sum(sol.integrate("ht.ntflux", i, "boundary", w) for w in (warm, cold)) / (Q * 0.1 ** 2)
    grad = (sol.integrate("ht.tfluxx", i, "boundary", cold) - sol.integrate("ht.tfluxx", i, "boundary", warm)) / (Q * 0.1 ** 2)
    print(f"{solver[0]} 16x16 even: out of the walls / source: reactions {out:.6f}, gradient {grad:.6f}")
    # Elmer transports heat as u.grad(T): what is left of div(u) in the discrete flow is missing in the balance
    assert out == pytest.approx(1, abs=1e-3 if solver[0] == "elmer" else 1e-4)
    assert abs(grad - 1) > 5 * abs(out - 1) and abs(grad - 1) > 1e-3


def test_the_slot_example_agrees_between_the_solvers(elmer, openfoam):
    """Air through a 5 mm slot (Ra = 120): walls and slot carry the same heat, and the solvers agree."""
    q = {}
    for backend, inst in (("elmer", elmer), ("openfoam", None)):
        m = slot_convection(D="5[mm]", cells=0.5)
        geo = build_geometry(m, display=False)
        sol = run(m, geo, backend, inst)
        P = m.parameters()
        x = (P["WD"] + P["tD"] / 2) * P["D"]
        i = sol.frame_index("last")
        out = -sol.integrate("ht.ntflux", i, "boundary", geo.select("boundary", xmax=-x))
        q[backend] = out / P["Q0"]
        assert out == pytest.approx(sol.integrate("ht.ntflux", i, "boundary", geo.select("boundary", xmin=x)), rel=5e-3)
    print("slot, heat flow relative to conduction through a thin wall:", q)
    assert q["elmer"] == pytest.approx(q["openfoam"], rel=0.03) and q["elmer"] > 1.5


# =========================================================================== the Elmer input
def sif_of(m, geo):
    st = m.studies()[0]
    return build_sif(m, st, B.study_steps(st)[0], geo, 100).text


def test_a_closed_flow_gets_one_pressure_reference_and_an_open_one_none():
    m, geo, *_ = cavity()
    text = sif_of(m, geo)
    assert text.count("Target Coordinates(1,2)") == 1 and re.search(r"Pressure = Real 0\.0\s+End", text)
    ph = m.component.child("physics.spf")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", ymax=0))
    assert "Target Coordinates" not in sif_of(m, geo)


def test_two_separate_closed_regions_get_a_pressure_reference_each():
    m = B.new_model("2D", ["spf"], "stationary")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="1", h="1")
    m.create("geom.rectangle", g, index=1, w="1", h="1", x="3")
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    text = sif_of(m, geo)
    pts = [tuple(map(float, p.split())) for p in re.findall(r"Target Coordinates\(1,2\) = Real (.*)", text)]
    assert sorted(x > 2 for x, _y in pts) == [False, True]
    B.add_feature(m, m.component.child("physics.spf"), "spf.outlet", geo.select("boundary", xmin=4))
    pts = re.findall(r"Target Coordinates\(1,2\) = Real (\S+)", sif_of(m, geo))
    assert len(pts) == 1 and float(pts[0]) < 2


def test_buoyant_coupling_is_damped_unless_the_study_says_how_much():
    m, geo, *_ = cavity()
    step = B.study_steps(m.studies()[0])[0]
    text = sif_of(m, geo)
    assert text.count("Steady State Relaxation Factor = Real 0.5") == 2 and "Steady State Max Iterations = Integer 100" in text
    step.props["coupling"] = 40
    assert "Steady State Max Iterations = Integer 40" in sif_of(m, geo)
    step.props["coupling_relax"] = "0.8"
    assert sif_of(m, geo).count("Steady State Relaxation Factor = Real 0.8") == 2
    step.props["coupling_relax"] = "1"
    m, geo, *_ = cavity(buoyancy=False)
    assert "Relaxation Factor = Real 0.5" not in sif_of(m, geo)


def test_a_diverging_stationary_buoyant_flow_says_what_to_do(tmp_path):
    from elmerstudio.core.study_runner import buoyancy_advice
    m, geo, *_ = cavity()
    (tmp_path / "case.sif").write_text(sif_of(m, geo))
    assert "Time Dependent" in buoyancy_advice(str(tmp_path))
    m, geo, *_ = cavity(buoyancy=False)
    (tmp_path / "case.sif").write_text(sif_of(m, geo))
    assert buoyancy_advice(str(tmp_path)) == "" and buoyancy_advice(str(tmp_path / "none")) == ""


def test_the_gravity_constant_is_written_and_checked():
    """On main a constant named Gravity was accepted and then ignored: the file always held 9.80665."""
    for expr, want in (("1.62", "0 -1 0 1.62"), ("0 1 0 3.7", "0 1 0 3.7"), (None, "0 -1 0 9.80665")):
        m, geo, *_ = cavity(gravity=expr)
        line = re.search(r"Gravity\(4\) = (.*)", sif_of(m, geo)).group(1)
        assert [float(x) for x in line.split()] == [float(x) for x in want.split()]
    m, geo, *_ = cavity(gravity="down")
    with pytest.raises(SifError, match="Gravity"):
        gravity_constant(m, 2)


# =========================================================================== what OpenFOAM refuses
def refusal(m):
    return check_model(m, m.studies()[0]) or ""


def test_openfoam_accepts_the_coupling_and_refuses_what_it_does_not_map():
    m, *_ = cavity()
    assert refusal(m) == ""
    m.component.child("physics.spf").props["turbulence_model"] = "k_epsilon"
    assert "only laminar flow" in refusal(m)
    m, *_ = cavity()
    m.component.child("multiphysics").children[0].enabled = False
    assert "one at a time" in refusal(m)
    m, *_ = cavity()
    B.study_steps(m.studies()[0])[0].props["physics"]["ht"] = False
    assert "does not solve both" in refusal(m)
    m, geo, *_ = cavity()
    fluid = B.add_feature(m, m.component.child("physics.ht"), "ht.fluid", geo.select("domain"))
    assert "its own velocity field" in refusal(m)
    fluid.props["usrc"] = "spf"
    assert refusal(m) == ""
    m = B.new_model("2D", ["@te"], "stationary")
    assert refusal(m) != ""


def plan(m, geo, **kw):
    from elmerstudio.core.backends.openfoam.blocks import analyse
    st = m.studies()[0]
    return plan_case(m, st, B.study_steps(st)[0], analyse(m), **kw)


def test_openfoam_takes_a_pressure_boundary_in_a_buoyant_flow_and_refuses_unequal_densities():
    m, geo, *_ = cavity()
    P = plan(m, geo)
    assert P.app == "buoyantBoussinesqSimpleFoam" and P.g == pytest.approx((0, -9.80665, 0)) and P.beta > 0
    B.add_feature(m, m.component.child("physics.spf"), "spf.outlet", geo.select("boundary", ymax=0))
    assert plan(m, geo).g == P.g                                               # solved: test_openfoam_forces.py
    with pytest.raises(FoamRefusal, match="buoyant flow"):                      # its solver has no such condition
        plan(m, geo, dialect=FoamDialect("foam-extend", 5.0))
    m.component.child("multiphysics").children[0].props["buoy"] = False          # forced convection may leave
    P = plan(m, geo)
    assert P.g == (0.0, 0.0, 0.0) and P.beta == 0
    m, geo, *_ = cavity()
    m.component.child("physics.ht").child("ht.solid").props.update({"rho_src": "user", "rho": "2"})
    with pytest.raises(FoamRefusal, match="density"):
        plan(m, geo)
