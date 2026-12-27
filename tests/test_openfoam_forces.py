"""OpenFOAM: volume forces, gravity, Stokes flow, open boundaries, and buoyant flow through a pressure boundary.

Closed-form solutions, each with a control that must differ.

Run:  python -m pytest tests/test_openfoam_forces.py -s     (-s prints the measured numbers)
"""
from __future__ import annotations

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from test_openfoam_mesh import cylinder, last, run, size, xyz

H, MU, RHO = 0.01, 0.001, 1000.0


def fluid(ph, rho=RHO, mu=MU):
    next(f for f in ph.children if f.kind == "spf.fp").props.update(
        rho_src="user", rho=f"{rho}[kg/m^3]", mu_src="user", mu=f"{mu}[Pa*s]")


def channel(L=0.03, ends="spf.outlet", parts=1, h=H / 16):
    """Plates at y = 0 and y = H; both ends at the pressure 0."""
    m = B.new_model("2D", ["spf"], "stationary")
    for i in range(parts):
        m.create("geom.rectangle", m.component.child("geometry"), index=i, w=str(L / parts), h=str(H), x=str(i * L / parts))
    B.add_material(m, "Water, liquid", all_domains=True)
    size(m, h)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    fluid(ph)
    B.add_feature(m, ph, ends, geo.select("boundary", xmax=0) + geo.select("boundary", xmin=L))
    return m, ph


def flow_rate_ratio(sol, F, L=0.03):
    """Velocity in the middle of the channel against F H^2/(8 mu)."""
    P = xyz(sol)
    j = np.argmin(np.hypot(P[:, 0] - L / 2, P[:, 1] - H / 2))
    return last(sol)["u"][j] / (F * H ** 2 / (8 * MU))


@pytest.mark.parametrize("mesh", ["auto", "component"])
@pytest.mark.parametrize("ends", ["spf.outlet", "spf.open"])
def test_a_uniform_force_drives_a_channel(openfoam, mesh, ends):
    """u = F y (H - y)/(2 mu), and no pressure anywhere: the force is balanced by friction alone."""
    F = 0.08                                                     # 1 mm/s in the middle
    m, ph = channel(ends=ends)
    B.add_feature(m, ph, "spf.vf", [1], Fx=f"{F}[N/m^3]")
    sol = run(m, mesh)
    P, v = xyz(sol), last(sol)
    mid = np.abs(P[:, 0] - 0.015) < 0.01
    err = np.abs(v["u"][mid] - F * P[mid, 1] * (H - P[mid, 1]) / (2 * MU)).max() / (F * H ** 2 / (8 * MU))
    p = np.abs(v["p"][mid]).max() / (F * 0.03)
    print(f"force, {mesh}, {ends}: velocity error {err:.4f}, pressure {p:.1e} of F L")
    assert err < 0.01 and p < (0.001 if mesh == "auto" else 0.05)     # on triangles the pressure is of first order


def test_a_force_in_one_half_of_a_channel(openfoam):
    """F in x < L/2 only: the pressure rises to F L/4 in the middle, and the flow is that of F/2 everywhere."""
    if openfoam.dialect.extend:
        pytest.skip("foam-extend's flow solvers have no momentum source")
    F = 0.16
    m, ph = channel(L=0.06, parts=2)
    B.add_feature(m, ph, "spf.vf", [1], Fx=f"{F}[N/m^3]")
    sol = run(m)
    P, v = xyz(sol), last(sol)
    top = v["p"][np.abs(P[:, 0] - 0.03) < 1e-9].mean()
    u = flow_rate_ratio(sol, F / 2, 0.06)
    print(f"half force: velocity {u:.4f} of the exact one, pressure in the middle {top:.6f} Pa of {F * 0.06 / 4:.6f}")
    assert u == pytest.approx(1, rel=0.02) and top == pytest.approx(F * 0.06 / 4, rel=0.03)


@pytest.mark.parametrize("mesh", ["auto", "component"])
def test_water_at_rest(openfoam, mesh):
    """Gravity in a basin that is open at the top: p = rho g (H - y), and nothing moves."""
    m = B.new_model("2D", ["spf"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.02", h=str(H))
    B.add_material(m, "Water, liquid", all_domains=True)
    size(m, H / 10)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    fluid(ph)
    B.add_feature(m, ph, "spf.gravity", [1])
    B.add_feature(m, ph, "spf.open", geo.select("boundary", ymin=H))
    st = m.studies()[0]
    st.props["nonconv"] = "keep"                                 # the residuals of a velocity of zero are noise
    B.ensure_solver_configs(m, st).children[0].props["nl_maxit"] = 100
    sol = run(m, mesh)
    P, v = xyz(sol), last(sol)
    err = np.abs(v["p"] - RHO * 9.80665 * (H - P[:, 1])).max()
    print(f"at rest, {mesh}: pressure error {err:.1e} Pa of 98, velocity {np.hypot(v['u'], v['v']).max():.1e} m/s")
    assert err < 1e-6 and np.hypot(v["u"], v["v"]).max() < 1e-7


def test_stokes_flow_is_proportional_to_the_inflow(openfoam):
    """Without inertia twice the inflow gives twice the velocity and the pressure everywhere, around a cylinder too; at
    Re = 20 (the control) it does not."""
    off = {}
    for stokes in (True, False):
        out = []
        for factor in (1, 2):
            m = cylinder(0.03, 0.008)
            ph = m.component.child("physics.spf")
            ph.props["stokes"] = stokes
            f = next(f for f in ph.children if f.kind == "spf.inlet")
            f.props["ux"] = f"{factor}*" + f.props["ux"]
            v = last(run(m))
            out.append(np.concatenate([v[n] for n in ("u", "p")]))
        n = len(out[0]) // 2
        off[stokes] = max(np.abs(b - 2 * a).max() / np.abs(b).max()
                          for a, b in ((out[0][:n], out[1][:n]), (out[0][n:], out[1][n:])))
    print(f"cylinder, twice the inflow: off by {off[True]:.1e} without inertia, by {off[False]:.3f} with it")
    assert off[True] < 1e-4 and off[False] > 0.05


@pytest.mark.parametrize("warm", [True, False])
def test_the_draught_between_two_heated_plates(openfoam, warm):
    """Two plates 1 cm apart, open at both ends and warmer than the air outside by dT: the air between them has their
    temperature and rises with the mean velocity g alpha dT S^2/(12 nu).  Colder plates make it fall."""
    if not openfoam.dialect.open_buoyant_flow:
        pytest.skip("this version has no pressure condition for a buoyant flow")
    S, L, dT, nu, alpha = 0.01, 0.05, 1.0 if warm else -1.0, 1.5e-5, 1e-4
    m = B.new_model("2D", ["spf", "ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(S), h=str(L))
    B.add_material(m, "Air", all_domains=True)
    m.component.child("materials").children[0].props.setdefault("values", {}).update(
        {"rho": "1.2", "mu": repr(1.2 * nu), "k": "0.025", "Cp": "1000", "alpha": repr(alpha)})
    size(m, S / 16)
    geo = build_geometry(m, display=False)
    ph, ht = m.component.child("physics.spf"), m.component.child("physics.ht")
    ends = geo.select("boundary", ymax=0) + geo.select("boundary", ymin=L)
    B.add_feature(m, ph, "spf.outlet", ends)
    ht.child("ht.init").props["T0"] = f"{300 + dT}[K]"
    B.add_feature(m, ht, "ht.temperature", list(geo.numbers["boundary"]), T0=f"{300 + dT}[K]")
    B.add_coupling(m, "mp.nitf").props.update({"buoy": True, "Tref": "300[K]"})
    # the temperature is uniform: its residual is noise, and one more iteration at the limit judges the solution
    st = m.studies()[0]
    for s in B.ensure_solver_configs(m, st).children:
        s.props["nl_maxit"] = 3000
    sol = run(m)
    P, v = xyz(sol), last(sol)
    mean = 9.80665 * alpha * dT * S ** 2 / (12 * nu)
    mid = np.abs(P[:, 1] - L / 2) < L / 4
    got = v["v"][mid][np.argmin(np.abs(P[mid, 0] - S / 2))] / 1.5
    print(f"draught, dT = {dT:+g} K: mean velocity {got:.3e} m/s, exact {mean:.3e}; pressure up to {np.abs(v['p'][mid]).max():.1e} Pa")
    assert got == pytest.approx(mean, rel=0.02)
