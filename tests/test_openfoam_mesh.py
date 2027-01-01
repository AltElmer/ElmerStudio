"""OpenFOAM on the component's own mesh (Gmsh or ElmerGrid): shapes that blockMesh cannot make.

Exact solutions (a linear temperature, the logarithm in a ring, flow in a round pipe) and published ones (the flow around a
cylinder of Schaefer and Turek, the heated ring of Kuehn and Goldstein), each with a control that must fail.

Run:  python -m pytest tests/test_openfoam_mesh.py -s     (-s prints the measured numbers)
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam import case as foam_case
from elmerstudio.core.backends.openfoam.blocks import BlockRefusal
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner


def run(m, mesh="auto", events=None):
    st = m.studies()[0]
    st.props.update(backend="openfoam", foam_mesh=mesh)
    cb = (lambda k, p: events.append((k, p))) if events is not None else None
    sol = Solution(StudyRunner(m, st, tempfile.mkdtemp(prefix="es_foam_mesh_"), None, on_event=cb).run()[0])
    bind_results(m, sol, build_geometry(m, display=False))
    return sol


def size(m, h):
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax=str(h), hmin=str(h / 10), hcurve="0.3", hgrad="1.2")
    return mn


def last(sol):
    return sol.names(sol.frame_index("last"))


def xyz(sol):
    return sol.topo.nodes * sol.scale


def heat_through(sol, sel):
    """The heat that leaves through the boundaries *sel* (W, or W/m in 2D)."""
    return sol.integrate("ht.ntflux", sol.frame_index("last"), "boundary", list(sel))


# =========================================================================== heat conduction
LINEAR = "300[K]+40[K/m]*x-70[K/m]*y"


def disc(sd=2, h=0.12):
    m = B.new_model("3D" if sd == 3 else "2D", ["ht"], "stationary")
    g = m.component.child("geometry")
    if sd == 2:
        m.create("geom.circle", g, index=0, r="0.5", x="0.2", y="0.1")
    else:
        m.create("geom.sphere", g, index=0, r="0.5", x="0.2", y="0.1")
    B.add_material(m, "Copper", all_domains=True)
    size(m, h)
    geo = build_geometry(m, display=False)
    B.add_feature(m, m.component.child("physics.ht"), "ht.temperature", list(geo.numbers["boundary"]),
                  T0=LINEAR + ("+20[K/m]*z" if sd == 3 else ""))
    return m


@pytest.mark.parametrize("sd", [2, 3])
def test_a_linear_temperature_stays_linear_on_triangles_and_tetrahedra(openfoam, sd):
    """The patch test: a linear temperature on the surface is linear inside, whatever the shape of the cells.  A few mK of
    the 90 K remain, because OpenFOAM's gradient holds the surface temperature for the one at the face centre."""
    sol = run(disc(sd, 0.12 if sd == 2 else 0.2))
    P, T = xyz(sol), last(sol)["T"]
    exact = 300 + 40 * P[:, 0] - 70 * P[:, 1] + (20 * P[:, 2] if sd == 3 else 0)
    err = np.abs(T - exact).max()
    print(f"{sd}D: {sol.meta['foam']['cells']} cells, {sol.meta['foam']['iterations']} iterations, error {err:.2e} K")
    assert err < (5e-3 if sd == 2 else 3e-2)


def test_the_patch_test_sees_a_missing_correction(openfoam, monkeypatch):
    """Control: without the correction for non-orthogonal faces the same temperature is wrong."""
    real = foam_case._schemes
    monkeypatch.setattr(foam_case, "_schemes", lambda P: real(P).replace("linear corrected", "linear uncorrected"))
    sol = run(disc())
    P = xyz(sol)
    err = np.abs(last(sol)["T"] - (300 + 40 * P[:, 0] - 70 * P[:, 1])).max()
    print(f"uncorrected: error {err:.2e} K")
    assert err > 0.1


def ring(r1=0.05, r2=0.1, h=0.005, dim="2D"):
    m = B.new_model(dim, ["ht"], "stationary")
    g = m.component.child("geometry")
    a, b = m.create("geom.circle", g, index=0, r=str(r2)), m.create("geom.circle", g, index=1, r=str(r1))
    m.create("geom.difference", g, index=2, input=[a.tag], tools=[b.tag])
    B.add_material(m, "Copper", all_domains=True)
    size(m, h)
    geo = build_geometry(m, display=False)
    inner = [b for b in geo.numbers["boundary"] if max(abs(v) for v in geo.bbox_of["boundary"][b][:2]) < r1 * 1.01
             and max(abs(v) for v in geo.bbox_of["boundary"][b][3:5]) < r1 * 1.01]
    outer = [b for b in geo.numbers["boundary"] if b not in inner]
    return m, inner, outer


def test_the_ring_between_two_cylinders(openfoam):
    """T falls with the logarithm of the radius; the heat 2 pi k dT / ln(r2/r1) enters inside and leaves outside."""
    m, inner, outer = ring()
    ph = m.component.child("physics.ht")
    B.add_feature(m, ph, "ht.temperature", inner, T0="400[K]")
    B.add_feature(m, ph, "ht.temperature", outer, T0="300[K]")
    sol = run(m)
    P, T = xyz(sol), last(sol)["T"]
    r = np.hypot(P[:, 0], P[:, 1])
    err = np.abs(T - (300 + 100 * np.log(0.1 / r) / math.log(2))).max()
    exact = 2 * math.pi * 400 * 100 / math.log(2)
    qi, qo = -heat_through(sol, inner), heat_through(sol, outer)
    print(f"ring: error {err:.3f} K of 100, heat {qi:.6g} in, {qo:.6g} out, exact {exact:.6g} W/m")
    assert err < 0.25
    assert abs(qi - qo) < 1e-5 * exact
    assert abs(qi - exact) < 0.01 * exact


# =========================================================================== flow
def cylinder(h=0.016, h_cyl=0.0016):
    """Schaefer and Turek (1996), test case 2D-1: a cylinder in a channel, Re = 20."""
    m = B.new_model("2D", ["spf"], "stationary")
    g = m.component.child("geometry")
    a = m.create("geom.rectangle", g, index=0, w="1.2", h="0.41")
    b = m.create("geom.circle", g, index=1, r="0.05", x="0.2", y="0.2")
    m.create("geom.difference", g, index=2, input=[a.tag], tools=[b.tag])
    B.add_material(m, "Water, liquid", all_domains=True)
    mn = size(m, h)
    geo = build_geometry(m, display=False)
    round_ = [b for b in geo.numbers["boundary"] if geo.bbox_of["boundary"][b][3] - geo.bbox_of["boundary"][b][0] < 0.11
              and geo.bbox_of["boundary"][b][0] > 0.1]
    sz = m.create("mesh.size", mn, mode="custom", scope="boundary", hmax=str(h_cyl), hmin=str(h_cyl / 4), hcurve="0.3",
                  hgrad="1.1")
    sz.selection.level, sz.selection.all, sz.selection.entities = "boundary", False, round_
    ph = m.component.child("physics.spf")
    next(f for f in ph.children if f.kind == "spf.fp").props.update(rho_src="user", rho="1[kg/m^3]", mu_src="user",
                                                                    mu="0.001[Pa*s]")
    B.add_feature(m, ph, "spf.inlet", geo.select("boundary", xmin=0, xmax=0), spec="field",
                  ux="4*0.3[m/s]*y*(0.41[m]-y)/0.41[m]^2", uy="0")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", xmin=1.2, xmax=1.2))
    return m


def front_and_back(sol):
    P, p = xyz(sol), last(sol)["p"]
    at = [p[np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - 0.2))] for x in (0.15, 0.25)]
    return at[0] - at[1]


def test_the_flow_around_a_cylinder(openfoam):
    """The pressure difference between the front and the back of the cylinder: 0.1175 (0.1172 to 0.1176) Pa."""
    sol = run(cylinder())
    dp = front_and_back(sol)
    print(f"cylinder: {sol.meta['foam']['cells']} cells, {sol.meta['foam']['iterations']} iterations, dp = {dp:.5f} Pa")
    assert dp == pytest.approx(0.11752, rel=0.025 if openfoam.dialect.extend else 0.02)     # its gradient has fewer neighbours


def pipe(h=0.0022):
    m = B.new_model("3D", ["spf"], "stationary")
    g = m.component.child("geometry")
    m.create("geom.cylinder", g, index=0, r="0.005", h="0.02")
    B.add_material(m, "Water, liquid", all_domains=True)
    size(m, h)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    next(f for f in ph.children if f.kind == "spf.fp").props.update(rho_src="user", rho="1000[kg/m^3]", mu_src="user",
                                                                    mu="0.001[Pa*s]")
    B.add_feature(m, ph, "spf.inlet", geo.select("boundary", zmin=0, zmax=0), spec="field", ux="0", uy="0",
                  uz="2*0.001[m/s]*(1-(x^2+y^2)/0.005[m]^2)")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", zmin=0.02, zmax=0.02))
    return m


def pressure_slope(sol):
    P = xyz(sol)
    mid = np.abs(P[:, 2] - 0.01) < 0.007
    return -np.polyfit(P[mid, 2], last(sol)["p"][mid], 1)[0]


def test_the_flow_in_a_round_pipe(openfoam):
    """Hagen and Poiseuille: dp/dz = 8 mu U / R^2 = 0.32 Pa/m, and twice the mean velocity on the axis."""
    sol = run(pipe(0.0011))
    P, v = xyz(sol), last(sol)
    mid = np.abs(P[:, 2] - 0.01) < 0.007
    slope = pressure_slope(sol)
    r = np.hypot(P[mid, 0], P[mid, 1])
    err = np.abs(v["w"][mid] - 0.002 * (1 - (r / 0.005) ** 2)).max() / 0.002
    print(f"pipe: {sol.meta['foam']['cells']} cells, dp/dz = {slope:.4f} Pa/m, velocity error {err:.3f}")
    assert slope == pytest.approx(0.32, rel=0.1 if openfoam.dialect.extend else 0.02)      # foam-extend: see dialect.notes
    assert err < (0.05 if openfoam.dialect.extend else 0.04)


def test_the_pipe_sees_the_gradient_scheme(openfoam, monkeypatch):
    """Control: with the gradient from the neighbours across the faces only, the pressure drop is far off."""
    real = foam_case._schemes
    monkeypatch.setattr(foam_case, "_schemes", lambda P: real(P).replace(P.dialect.wide_gradient(P), "leastSquares"))
    slope = pressure_slope(run(pipe(0.0011)))
    print(f"pipe, narrow stencil: dp/dz = {slope:.4f} Pa/m")
    assert slope > 1.08 * 0.32


def test_the_heated_cavity_on_triangles(openfoam):
    """De Vahl Davis (1983), Ra = 1e4: mean Nusselt number 2.243.  Buoyant flow on an unstructured mesh."""
    from test_nonisothermal_flow import cavity, nusselt
    m, geo, warm, cold = cavity(1e4)
    mesh = m.component.child("mesh")
    for ch in list(mesh.children):
        ch.enabled = False
    m.create("mesh.size", mesh, mode="custom", hmax="0.003", hmin="0.001", hcurve="0.3", hgrad="1.2")
    m.create("mesh.ftri", mesh)
    sol = run(m, "component")
    hot, cool = nusselt(sol, warm, cold)
    print(f"cavity: {sol.meta['mesh_stats']['types']}, Nu = {hot:.4f} at the warm wall, {cool:.4f} at the cold one")
    assert set(sol.meta["mesh_stats"]["types"]) == {"Triangle 3"}
    assert hot == pytest.approx(2.243, rel=0.015) and hot == pytest.approx(cool, rel=2e-4)


# =========================================================================== axisymmetric models: a wedge
def rod(dim="2Daxi", mapped=False):
    """r < 0.02 m, 0.05 m long, k = 5, Q = 1e6 W/m^3, 300 K outside: T = 300 + Q (R^2 - r^2)/(4 k), 320 K on the axis."""
    m = B.new_model(dim, ["ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.02", h="0.05")
    B.add_material(m, "Copper", all_domains=True)
    mn = size(m, 0.0015)
    if mapped:
        m.create("mesh.mapped", mn)
    ph = m.component.child("physics.ht")
    next(f for f in ph.children if f.kind == "ht.solid").props.update(k_src="user", k="5", rho_src="user", rho="1000",
                                                                      Cp_src="user", Cp="1000")
    rim = build_geometry(m, display=False).select("boundary", xmin=0.02)
    B.add_feature(m, ph, "ht.temperature", rim, T0="300[K]")
    B.add_feature(m, ph, "ht.source", [1], Q0="1e6")
    return m, rim


@pytest.mark.parametrize("mapped", [False, True])
def test_an_axisymmetric_rod_with_a_heat_source(openfoam, mapped):
    m, rim = rod(mapped=mapped)
    sol = run(m)
    r, T = xyz(sol)[:, 0], last(sol)["T"]
    err = np.abs(T - (300 + 5e4 * (0.02 ** 2 - r ** 2))).max()
    heat = sol.integrate("ht.ntflux", 0, "boundary", rim, revolved=True)
    made = 1e6 * math.pi * 0.02 ** 2 * 0.05
    print(f"rod, {sol.meta['mesh_stats']['types']}: error {err:.3f} K of 20, heat {heat:.5f} of {made:.5f} W")
    assert err < 0.12 and heat == pytest.approx(made, rel=1e-3)


def test_a_plane_slab_is_not_the_rod(openfoam):
    """Control: the same rectangle as a plane model gives twice the temperature difference."""
    sol = run(rod("2D")[0], "component")
    print(f"plane: {last(sol)['T'].max():.2f} K")
    assert last(sol)["T"].max() == pytest.approx(340, abs=0.2)


def test_the_flow_in_an_axisymmetric_pipe(openfoam):
    """Hagen and Poiseuille again, from a uniform inflow: dp/dz = 8 mu U / R^2 where the flow is developed."""
    m = B.new_model("2Daxi", ["spf"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.005", h="0.04")
    B.add_material(m, "Water, liquid", all_domains=True)
    size(m, 0.0004)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    next(f for f in ph.children if f.kind == "spf.fp").props.update(rho_src="user", rho="1000[kg/m^3]", mu_src="user",
                                                                    mu="0.001[Pa*s]")
    B.add_feature(m, ph, "spf.inlet", geo.select("boundary", ymax=0), U0="0.001[m/s]")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", ymin=0.04))
    sol = run(m)
    P, v = xyz(sol), last(sol)
    dev = (P[:, 1] > 0.015) & (P[:, 1] < 0.035)
    slope = -np.polyfit(P[dev, 1], v["p"][dev], 1)[0]
    err = np.abs(v["v"][dev] - 0.002 * (1 - (P[dev, 0] / 0.005) ** 2)).max() / 0.002
    print(f"axisymmetric pipe: {sol.meta['foam']['cells']} cells, dp/dz = {slope:.4f} Pa/m (0.32), velocity error {err:.4f}")
    assert slope == pytest.approx(0.32, rel=0.02) and err < 0.02
    _check_a_turbulent_pipe()
    _check_the_flow_over_a_step()


def _check_the_flow_over_a_step():
    """k-omega SST settles behind an inlet where the boundary layer begins (with a relaxation of 0.9 it flipped between
    two states for ever).  The flow turns at 5.31 H in the first row of nodes, 0.1 H above the wall; by the wall shear
    stress it reattaches at 5.48 H on this mesh, 5.66 and 5.81 on finer ones (measured: 6.26)."""
    from test_turbulent_flow import STEP_H as H, step_model
    m, _geo, _at = step_model()
    B.ensure_solver_configs(m, m.studies()[0]).children[0].props["nl_maxit"] = 1000
    sol = run(m, "component")
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    P, u = xyz(sol), last(sol)["u"]
    row = P[:, 1][(P[:, 1] > 1e-9) & (P[:, 0] > H)].min()           # the first nodes off the lower wall
    i = np.where(np.isclose(P[:, 1], row) & (P[:, 0] > 2 * H))[0]
    i = i[np.argsort(P[i, 0])]
    x, w = P[i, 0] / H, u[i]
    j = int(np.argmax(w > 0))
    assert w[0] < 0 < w[j] and (w[j:] > 0).all()
    at = x[j - 1] - w[j - 1] * (x[j] - x[j - 1]) / (w[j] - w[j - 1])
    print(f"backward-facing step: reattachment at {at:.2f} H")
    assert at == pytest.approx(5.31, abs=0.2)


def _check_a_turbulent_pipe():
    """Re 4e4 in a smooth pipe: the friction of Prandtl's law within 10 %, u_tau at the wall as the pressure drop asks,
    and a settled run: with linearUpwind for k and epsilon it swung for ever next to the inlet's edge."""
    R, L, U, nu = 0.005, 0.4, 4.0, 1e-6
    m = B.new_model("2Daxi", ["spf"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(R), h=str(L))
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax="0.01", hmin="1e-4")
    geo = build_geometry(m, display=False)
    inlet, outlet, wall = (geo.select("boundary", **k) for k in ({"ymax": 0}, {"ymin": L}, {"xmin": R}))
    m.create("mesh.distribution", mesh, n=16).selection.entities = inlet + outlet
    m.create("mesh.distribution", mesh, n=160).selection.entities = wall + geo.select("boundary", xmax=0)
    m.create("mesh.mapped", mesh)
    ph = m.component.child("physics.spf")
    ph.props.update(turbulence_model="k_epsilon", turb_length="0.0007")
    next(f for f in ph.children if f.kind == "spf.fp").props.update(rho_src="user", rho="1000", mu_src="user", mu="1e-3")
    B.add_feature(m, ph, "spf.inlet", inlet, U0=str(U))
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.ensure_solver_configs(m, m.studies()[0]).children[0].props["nl_maxit"] = 1000
    sol = run(m, "component")
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    P, v = xyz(sol), last(sol)
    dev = (P[:, 1] > 0.3) & (P[:, 1] < 0.38)
    tau = -np.polyfit(P[dev, 1], v["p"][dev], 1)[0] * R / 2
    f = 0.02
    for _ in range(60):
        f = (2 * np.log10(2 * R * U / nu * np.sqrt(f)) - 0.8) ** -2
    ratio = tau / (f / 8 * 1000 * U ** 2)
    print(f"turbulent pipe: friction over Prandtl's {ratio:.3f}")
    assert ratio == pytest.approx(1, abs=0.1)


# =========================================================================== time, and several processes
def quenched(nproc=1, substeps=8):
    """A copper disc of radius 0.05 m at 400 K whose rim is held at 300 K from t = 0 on."""
    m = B.new_model("2D", ["ht"], "time")
    m.create("geom.circle", m.component.child("geometry"), index=0, r="0.05")
    B.add_material(m, "Copper", all_domains=True)
    size(m, 0.004)
    ph = m.component.child("physics.ht")
    next(f for f in ph.children if f.kind == "ht.solid").props.update(
        k_src="user", k="400", rho_src="user", rho="8000", Cp_src="user", Cp="400")
    ph.child("ht.init").props["T0"] = "400[K]"
    B.add_feature(m, ph, "ht.temperature", list(build_geometry(m, display=False).numbers["boundary"]), T0="300[K]")
    st = m.studies()[0]
    st.props["np"] = nproc
    B.study_steps(st)[0].props.update(times="range(0,1,6)", substeps=substeps)
    return m


def test_a_disc_cools_as_the_bessel_series_says(openfoam):
    """T(r, t) = 300 + 200 sum J0(b r/R) / (b J1(b)) exp(-b^2 a t/R^2), with a = k/(rho Cp) = 1.25e-4 m^2/s."""
    sol = run(quenched())
    r = np.hypot(*xyz(sol)[:, :2].T)
    phi = np.linspace(0, np.pi, 400)

    def bessel(n, x):                                            # the integral of Bessel
        return np.mean(np.cos(n * phi - np.multiply.outer(np.atleast_1d(x), np.sin(phi)))[:, 1:-1], axis=1)
    zeros = [2.404825557695773, 5.520078110286311, 8.653727912911013, 11.79153443901428, 14.93091770848779]
    err = []
    for i, t in enumerate(fr.value for fr in sol.frames):
        exact = 300 + 200 * sum(bessel(0, b * r / 0.05) / (b * bessel(1, b)) * math.exp(-b * b * 1.25e-4 * t / 0.05 ** 2)
                                for b in zeros)
        T = sol.names(i)["T"]
        err.append(np.abs(T - exact).max())
    print("disc: largest error at each output time (K of 100): " + ", ".join(f"{e:.2f}" for e in err))
    assert max(err[1:]) < 1.0


def test_a_parallel_run_returns_the_same_temperature(openfoam):
    one, three = run(quenched()), run(quenched(3))
    a, b = last(one)["T"], last(three)["T"]
    print(f"three processes: largest difference {np.abs(a - b).max():.1e} K")
    assert one.topo.nodes.shape == three.topo.nodes.shape and np.abs(a - b).max() < 1e-5
    assert np.ptp(a) > 1                                          # control: there is a temperature field to compare


# =========================================================================== the choice of the mesh
def test_blockmesh_is_taken_where_it_fits_and_can_be_required(openfoam):
    from elmerstudio.core.backends.openfoam import gmshmesh
    from elmerstudio.core.backends.openfoam.blocks import BlockLayout
    m = B.new_model("2D", ["ht"], "stationary")
    r = m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.5")
    st = m.studies()[0]
    assert isinstance(gmshmesh.lay_out(m, st), BlockLayout)
    st.props["foam_mesh"] = "component"
    L = gmshmesh.lay_out(m, st)
    assert not isinstance(L, BlockLayout) and L.mesh.order == 1
    r.props["rot"] = "30"
    st.props["foam_mesh"] = "auto"
    assert "axis" in gmshmesh.lay_out(m, st).why
    st.props["foam_mesh"] = "blocks"
    with pytest.raises(BlockRefusal, match="axis"):
        gmshmesh.lay_out(m, st)


def test_both_meshes_of_a_block_give_the_same_heat(openfoam):
    """The same slab with a heat source: blockMesh, triangles, and quadrilaterals in boundary layers."""
    peak = {}
    for name in ("blocks", "component", "layers"):
        m = B.new_model("2D", ["ht"], "stationary")
        m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.4")
        B.add_material(m, "Copper", all_domains=True)
        mn = size(m, 0.05)
        geo = build_geometry(m, display=False)
        sides = geo.select("boundary", xmin=0, xmax=0) + geo.select("boundary", xmin=1, xmax=1)
        if name == "layers":
            B.add_feature(m, mn, "mesh.bl", sides, n=4, stretch="1.2", first="0.01")
        ph = m.component.child("physics.ht")
        B.add_feature(m, ph, "ht.temperature", sides, T0="300[K]")
        B.add_feature(m, ph, "ht.source", [1], Q0="320000[W/m^3]")
        sol = run(m, "auto" if name == "layers" else name)
        P, T = xyz(sol), last(sol)["T"]
        peak[name] = np.abs(T - 300 - 400 * P[:, 0] * (1 - P[:, 0])).max()     # Q/(2k) = 400 K/m^2, peak 100 K
        print(f"{name}: {sol.meta['mesh_stats']['mesher']}, {sol.meta['foam']['cells']} cells, error {peak[name]:.3f} K of 100")
    assert max(peak.values()) < 1.0


def test_a_curved_symmetry_boundary_becomes_a_slip_boundary(openfoam):
    m = cylinder(0.03, 0.006)
    ph = m.component.child("physics.spf")
    geo = build_geometry(m, display=False)
    round_ = [b for b in geo.numbers["boundary"] if 0.1 < geo.bbox_of["boundary"][b][0] < 0.26
              and geo.bbox_of["boundary"][b][3] < 0.26]
    B.add_feature(m, ph, "spf.symmetry", round_)
    sol = run(m)
    with open(os.path.join(sol.folder, "foam", "constant", "polyMesh", "boundary")) as f:
        assert "symmetryPlane" not in f.read()
    P, v = xyz(sol), last(sol)
    on = np.abs(np.hypot(P[:, 0] - 0.2, P[:, 1] - 0.2) - 0.05) < 1e-6
    n = (P[on, :2] - 0.2) / 0.05
    vn = v["u"][on] * n[:, 0] + v["v"][on] * n[:, 1]
    top = np.hypot(v["u"], v["v"])[on].max()
    print(f"slip cylinder: speed up to {top:.3f} m/s along it, {np.abs(vn).max():.1e} through it")
    assert np.abs(vn).max() < 0.005 * top and top > 0.3
