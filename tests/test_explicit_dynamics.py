"""Explicit Dynamics through OpenCourant / OpenRadioss (Issue #7).

Two kinds of test.  Those without the ``opencourant`` fixture check the pieces that need no solver: the deck's fixed
column layout and its cross references, the parsers of the converters' output (on text in the real format), the
discovery of an installation.  Those with the fixture run the real starter and engine and compare what comes back
with an analytic answer.  Where the solver is not installed they skip; CI installs it and names it in
ELMERSTUDIO_TEST_REQUIRE, so there they fail instead of skipping.

The analytic reference is the elastic wave in a bar of Young's modulus E and density rho (Poisson's ratio 0, so that
a bar with free sides carries exactly a 1D wave).  The bar is fixed at x = 0 and moves towards that end with v0:

* the stress wave runs at c = sqrt(E/rho), so its front reaches the free end x = L at t = L/c;
* behind the front the bar is at rest and the stress is -rho*c*v0 (momentum: the layer stopped per second has
  mass rho*A*c and loses rho*A*c*v0 of it);
* the energy, internal plus kinetic, is conserved.
With a yield stress s0 and no hardening, an elastic precursor of amplitude s0 runs at c and leaves the material
behind it moving at v0 + s0/(rho c) (the plastic zone stays at the wall); with the plastic modulus H the plastic
wave runs at sqrt(Et/rho), Et = E*H/(E+H), and the stress behind it is s0 + rho*cp*(|v0| - s0/(rho*c)).
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

from elmerstudio.core.backends import opencourant as oc

E0, RHO0, L0, W0 = 210e9, 7850.0, 1.0, 0.02
C0 = (E0 / RHO0) ** 0.5


# ----------------------------------------------------------------------------- bars to run

def _bar_nodes(nx, ny, nz, L=L0, w=W0):
    xs, ys, zs = np.linspace(0, L, nx + 1), np.linspace(0, w, ny + 1), np.linspace(0, w, nz + 1)
    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    nid = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    return nodes, nid


def brick_bar(nx=100, ny=2, nz=2):
    nodes, nid = _bar_nodes(nx, ny, nz)
    conn = [[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
             nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return nodes, np.array(conn), "brick"


def tet_bar(nx=100, ny=2, nz=2):
    """The brick bar with every brick cut into 6 tetrahedra around the diagonal 0-6 (they fit across bricks)."""
    nodes, bricks, _ = brick_bar(nx, ny, nz)
    cuts = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    conn = []
    for b in bricks:
        for t in cuts:
            tet = [b[i] for i in t]
            p = nodes[tet]
            if np.linalg.det(p[1:] - p[0]) < 0:
                tet[1], tet[2] = tet[2], tet[1]
            conn.append(tet)
    return nodes, np.array(conn), "tetra4"


def shell_bar(nx=100, ny=2):
    nodes, nid = _bar_nodes(nx, ny, 0)
    nodes = nodes[: (nx + 1) * (ny + 1)].copy()
    conn = [[nid(i, j, 0), nid(i + 1, j, 0), nid(i + 1, j + 1, 0), nid(i, j + 1, 0)]
            for j in range(ny) for i in range(nx)]
    return nodes, np.array(conn), "shell"


def make_deck(mesh, v0, t_end, frames, mat=None, **kw):
    nodes, conn, kind = mesh
    mat = mat or oc.Material(RHO0, E0, 0.0)
    wall = np.where(nodes[:, 0] < 1e-9)[0]
    # the wall holds the end against x only: with the sides of the wall nodes held too, the end of a yielding bar
    # is in a triaxial state and the one-dimensional answer below is not the exact one
    return oc.Deck(nodes, [oc.PartSpec("bar", kind, conn, mat, thickness=0.01)], t_end, t_end / frames,
                   fixed=[("100", "000", wall)], velocity=(v0, 0.0, 0.0), membrane=kind == "shell", **kw)


# ----------------------------------------------------------------------------- reading the frames

def _line_nodes(deck, fr):
    """Frame nodes on the bar's axis y = z = 0 (the x axis edge), ordered by x: (x, vx)."""
    ids = np.asarray(fr["point"]["NODE_ID"], int) - 1
    x0 = deck.nodes[ids]
    on = (x0[:, 1] < 1e-9) & (x0[:, 2] < 1e-9)
    order = np.argsort(x0[on, 0])
    return x0[on, 0][order], np.asarray(fr["point"]["Velocity"])[on, 0][order]


def front_position(deck, fr, v0, behind=0.0):
    """Where the velocity along the axis, counted from the wall, passes the middle between its value ahead of a wave
    (v0) and behind it: the middle of the wave front."""
    x, vx = _line_nodes(deck, fr)
    mid = (abs(v0) + abs(behind)) / 2
    k = int(np.argmax(np.abs(vx) >= mid))
    if k == 0 or abs(vx[k]) < mid:
        return None
    a, b = abs(vx[k - 1]), abs(vx[k])
    return x[k - 1] + (mid - a) / (b - a) * (x[k] - x[k - 1])


def cell_x(fr):
    """x of the centre of every cell, in the frame's own (current) coordinates."""
    pts = np.asarray(fr["points"])
    return np.array([pts[c, 0].mean() for c in fr["cells"]])


def _von_mises(fr):
    """The von Mises stress of every cell of a frame (the field is named after the element type)."""
    names = [k for k in fr["cell"] if k.endswith("Von_Mises")]
    assert len(names) == 1, list(fr["cell"])
    return np.asarray(fr["cell"][names[0]])


def frame_near(frames, t):
    return min(frames, key=lambda f: abs(f["time"] - t))


def fit_speed(deck, frames, v0, lo=0.1, hi=0.9, behind=0.0, c=C0):
    """Slope of front position against time between lo*L and hi*L, by least squares (c: the speed that is expected)."""
    ts, xs = [], []
    for fr in frames:
        if fr["time"] > 1.05 * hi * L0 / c:       # after the arrival the bar rebounds and has no front to follow
            continue
        xf = front_position(deck, fr, v0, behind)
        if xf is not None and lo * L0 < xf < hi * L0:
            ts.append(fr["time"]); xs.append(xf)
    assert len(ts) >= 8, f"the wave front was seen in {len(ts)} frames only"
    return np.polyfit(ts, xs, 1)[0]


def far_end_arrival(deck, frames):
    """Time at which the velocity of the free end changes sign (the front reaches it; the free end then reverses)."""
    t, v = [], []
    for fr in frames:
        x, vx = _line_nodes(deck, fr)
        t.append(fr["time"]); v.append(vx[-1])
    t, v = np.array(t), np.array(v)
    k = int(np.argmax(v * np.sign(v[0]) < 0))
    assert k > 0, "the free end never reversed"
    return t[k - 1] + (0 - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1])


def energy_drift(res):
    en = oc.energies(res["th"])
    return float(np.max(np.abs(en["Etot"] - en["Etot"][0])) / en["Etot"][0]), en


# ----------------------------------------------------------------------------- elastic bar, three element types

@pytest.mark.parametrize("name, mesh, tol_c, tol_s", [
    ("bricks", brick_bar, 0.02, 0.02),
    ("tetrahedra", tet_bar, 0.03, 0.05),
    ("shells", shell_bar, 0.02, 0.02),
])
def test_elastic_bar_wave_against_theory(opencourant, tmp_path, name, mesh, tol_c, tol_s):
    v0 = -10.0
    rho_c_v0 = RHO0 * C0 * abs(v0)
    t_arrival = L0 / C0
    deck = make_deck(mesh(), v0, 1.3 * t_arrival, 130)
    res = oc.run_case(opencourant, str(tmp_path), deck)
    assert res["warnings"] == [], res["warnings"]
    frames = res["frames"]
    assert len(frames) >= 120 and frames[0]["time"] == 0.0

    # wave speed: fitted from where the front is in every frame
    c_fit = fit_speed(deck, frames, v0)
    print(f"[{name}] wave speed {c_fit:.1f} m/s, expected {C0:.1f} ({c_fit / C0 - 1:+.2%})")
    assert abs(c_fit / C0 - 1) < tol_c, f"wave speed {c_fit:.1f} m/s, expected {C0:.1f}"
    # arrival at the free end
    t_a = far_end_arrival(deck, frames)
    print(f"[{name}] arrival {t_a * 1e6:.2f} us, expected {t_arrival * 1e6:.2f} ({t_a / t_arrival - 1:+.2%})")
    assert abs(t_a / t_arrival - 1) < tol_c, f"arrival {t_a * 1e6:.2f} us, expected {t_arrival * 1e6:.2f}"

    # stress behind the front at t = L/(2c) is rho c v0; ahead of it there is none
    fr = frame_near(frames, 0.5 * t_arrival)
    vm, x = _von_mises(fr), cell_x(fr)
    behind = vm[(x > 0.05 * L0) & (x < 0.35 * L0)]
    ahead = vm[x > 0.70 * L0]
    print(f"[{name}] stress {behind.mean():.4g} Pa, expected {rho_c_v0:.4g} ({behind.mean() / rho_c_v0 - 1:+.2%}); "
          f"ahead of the front at most {ahead.max():.3g} Pa")
    assert abs(behind.mean() / rho_c_v0 - 1) < tol_s, f"stress {behind.mean():.4g} Pa, expected {rho_c_v0:.4g}"
    assert ahead.max() < 0.05 * rho_c_v0, f"stress {ahead.max():.3g} Pa ahead of the front"

    # energy: conserved, while it moves from kinetic to internal
    drift, en = energy_drift(res)
    print(f"[{name}] energy drift {drift:.3%}, E0 = {en['Etot'][0]:.6g} J, frames {len(frames)}")
    assert drift < 0.01, f"total energy drifted by {drift:.2%}"
    # the solver's own total (the unnamed last column of the time history) is the same number to rounding: nothing
    # but internal and kinetic energy is in this balance
    sol_tot = en["Etot_solver"]
    assert sol_tot is not None, "th_to_csv wrote no total-energy column"
    gap = float(np.max(np.abs(sol_tot - en["Etot"])) / en["Etot"][0])
    print(f"[{name}] solver total vs internal + kinetic: {gap:.2e} of E0")
    assert gap < 1e-4, f"the solver's total energy differs from internal + kinetic by {gap:.2e} of E0"
    half = int(np.argmin(np.abs(en["t"] - 0.5 * t_arrival)))
    assert en["Eint"][half] > 0.3 * en["Etot"][0], "no energy was exchanged: the energy check could not fail"
    if name == "bricks":
        # an independent number: 1/2 m v0^2 of the nodes that move (the wall nodes carry half a layer of mass)
        e0 = 0.5 * RHO0 * W0 * W0 * L0 * v0 ** 2 * (1 - 0.5 / 100)
        print(f"[bricks] initial kinetic energy {en['Ekin'][0]:.6g} J, expected {e0:.6g} ({en['Ekin'][0] / e0 - 1:+.4%})")
        assert abs(en["Ekin"][0] / e0 - 1) < 1e-3, f"initial kinetic energy {en['Ekin'][0]:.6g}, expected {e0:.6g}"


# ----------------------------------------------------------------------------- elastic-plastic bar

def _plastic_impulse_ratios(opencourant, case, nx, s0=250e6):
    """(momentum gained, plastic work) of the perfectly plastic bar over 0.2-0.85 of the transit time, each divided by
    the continuum value (s0*A*dt, and s0*A*|v0|/2*dt), and the result of the run."""
    A = W0 * W0
    v0 = -2 * s0 / (RHO0 * C0)
    t_arrival = L0 / C0
    deck = make_deck(brick_bar(nx), v0, 0.9 * t_arrival, 90, mat=oc.Material(RHO0, E0, 0.0, s0, 0.0))
    res = oc.run_case(opencourant, case, deck)
    th = res["th"]
    t, P, Wp = th["time"], th["X-MOMENTUM"], th["PLASTIC WORK"]
    k1, k2 = (int(np.argmin(np.abs(t - f * t_arrival))) for f in (0.2, 0.85))
    dt = t[k2] - t[k1]
    assert Wp[0] == 0.0
    return (P[k2] - P[k1]) / (s0 * A * dt), (Wp[k2] - Wp[k1]) / (s0 * A * abs(v0) / 2 * dt), deck, res


def test_plastic_precursor_and_energy(opencourant, tmp_path):
    """Perfectly plastic, v0 = -2 s0/(rho c).  The precursor carries s0 at c; the plastic zone stays at the wall, where
    the bar is stopped by the force s0*A, so that in the continuum

    * the momentum grows by s0*A per second;
    * the wall absorbs the speed |v0| - s0/(rho c) = |v0|/2 of the bar against the force s0*A, so plastic work is done
      at the rate s0*A*|v0|/2;
    * the stress of no cell exceeds s0, and the total energy is conserved.
    The solver comes out above the continuum values (momentum +4.0%, +3.0%, +2.8% and plastic work +5.0%, +3.5%,
    +2.8% for 50, 100 and 200 elements along the bar, as measured with the release of the docs, so converging
    slowly): the yielding zone is one element thick and squeezed sideways there, so it carries s0 on a larger area.
    The test asserts that the error is at most 6%, and that it decreases strictly from 50 to 100 to 200 elements.  The mean stress behind the precursor is bounded, not matched: the
    numerical front rings, and yielding clips the overshoot but not the undershoot."""
    s0 = 250e6
    r50 = _plastic_impulse_ratios(opencourant, str(tmp_path / "n50"), 50)
    r200 = _plastic_impulse_ratios(opencourant, str(tmp_path / "n200"), 200)
    rP, rW, deck, res = _plastic_impulse_ratios(opencourant, str(tmp_path / "n100"), 100)
    print(f"[plastic] momentum / continuum: nx=50 {r50[0]:.4f}, nx=100 {rP:.4f}, nx=200 {r200[0]:.4f}; "
          f"plastic work / continuum: {r50[1]:.4f}, {rW:.4f}, {r200[1]:.4f}")
    r100 = (rP, rW)
    for k, what in ((0, "momentum"), (1, "plastic work")):
        e50, e100, e200 = (abs(r[k] - 1) for r in (r50, r100, r200))
        assert max(e50, e100, e200) < 0.06, f"{what}: errors {e50:.3f}, {e100:.3f}, {e200:.3f} exceed 6%"
        assert e50 > e100 > e200, f"{what}: the error does not decrease with the mesh: {e50:.4f}, {e100:.4f}, {e200:.4f}"
    t_arrival = L0 / C0
    v0 = -2 * s0 / (RHO0 * C0)
    fr = frame_near(res["frames"], 0.5 * t_arrival)
    x, vm = cell_x(fr), _von_mises(fr)
    print(f"[plastic] max stress {vm.max() / s0:.4f} s0; mean behind the precursor "
          f"{vm[(x > 0.10 * L0) & (x < 0.35 * L0)].mean() / s0:.4f} s0")
    assert vm.max() <= 1.01 * s0, f"a cell is at {vm.max():.4g} Pa, above the yield stress {s0:.4g}"
    mid = vm[(x > 0.10 * L0) & (x < 0.35 * L0)]
    assert 0.90 * s0 < mid.mean() <= 1.005 * s0, f"stress {mid.mean():.4g} Pa behind the precursor, yield {s0:.4g}"
    assert vm[x > 0.70 * L0].max() < 0.05 * s0
    c_fit = fit_speed(deck, res["frames"], v0, 0.1, 0.85, behind=v0 / 2)
    print(f"[plastic] precursor speed {c_fit:.1f} m/s, expected {C0:.1f} ({c_fit / C0 - 1:+.2%})")
    assert abs(c_fit / C0 - 1) < 0.03, f"precursor speed {c_fit:.1f} m/s, expected {C0:.1f}"
    drift, en = energy_drift(res)
    assert drift < 0.01, f"total energy drifted by {drift:.2%}"


def test_plastic_wave_with_hardening(opencourant, tmp_path):
    """Plastic modulus H = E/3 gives the tangent modulus Et = E/4, a plastic wave at c/2, and for rho*c*|v0| = 3 s0
    the stress s0 + rho*cp*(|v0| - s0/(rho c)) = 2 s0 behind it."""
    s0 = 250e6
    H = E0 / 3
    cp = C0 / 2
    v0 = -3 * s0 / (RHO0 * C0)
    t_arrival = L0 / C0
    deck = make_deck(brick_bar(), v0, 0.9 * t_arrival, 90, mat=oc.Material(RHO0, E0, 0.0, s0, H))
    res = oc.run_case(opencourant, str(tmp_path), deck)
    t = 0.9 * t_arrival
    fr = frame_near(res["frames"], t)
    x, vm = cell_x(fr), _von_mises(fr)
    behind = vm[(x > 0.04 * L0) & (x < 0.36 * L0)]
    between_ = vm[(x > 0.55 * L0) & (x < 0.80 * L0)]
    print(f"[hardening] stress behind the plastic wave {behind.mean() / s0:.4f} s0 (expected 2), between the waves "
          f"{between_.mean() / s0:.4f} s0 (expected 1)")
    assert abs(behind.mean() / (2 * s0) - 1) < 0.03, f"stress {behind.mean():.4g} Pa, expected {2 * s0:.4g}"
    between = vm[(x > 0.55 * L0) & (x < 0.80 * L0)]
    assert abs(between.mean() / s0 - 1) < 0.03, f"stress {between.mean():.4g} Pa, expected the precursor {s0:.4g}"
    # the plastic front (the stress passing 1.5 s0) is at cp t
    k = int(np.argmax(vm[np.argsort(x)] < 1.5 * s0))
    xf = np.sort(x)[k]
    print(f"[hardening] plastic front at {xf:.4f} m, expected {cp * t:.4f}")
    assert abs(xf / (cp * t) - 1) < 0.06, f"plastic front at {xf:.4g} m, expected {cp * t:.4g}"
    drift, _en = energy_drift(res)
    assert drift < 0.01, f"total energy drifted by {drift:.2%}"


def test_mass_scaling_holds_the_time_step_up_and_adds_the_mass_it_reports(opencourant, tmp_path):
    """The step of the bar is about 1.65 us; asking for at least 4 us makes the engine add mass to the nodes that
    would need less and report it (the wave is slowed, so there is no theory to compare with here)."""
    t_end = 2e-4
    natural = oc.run_case(opencourant, str(tmp_path / "a"), make_deck(brick_bar(), -10.0, t_end, 20))
    scaled = oc.run_case(opencourant, str(tmp_path / "b"), make_deck(brick_bar(), -10.0, t_end, 20, min_dt=4e-6))
    dt0, dt1 = natural["th"]["TIME STEP"], scaled["th"]["TIME STEP"]
    print(f"[mass scaling] time step {dt0.min():.3g} s, with min_dt = 4e-6: {dt1.min():.3g} s, added mass "
          f"{scaled['th']['PERCENTAGE ADDED MASS'].max():.3g}%")
    assert dt0.max() < 2e-6 and natural["th"]["ADDED MASS"].max() < 1e-9
    assert dt1.min() >= 0.99 * 4e-6, f"the step is {dt1.min():.3g} s"
    assert scaled["th"]["ADDED MASS"].max() > 0.1 * 3.14, "mass was added: the bar weighs 3.14 kg"


# ----------------------------------------------------------------------------- Studio model -> deck -> solution

def _studio_bar(dim):
    """A bar of Structural steel, free-meshed, fixed at x = 0, with an Explicit Dynamics study for OpenCourant:
    (model, study, step, geometry)."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.geometry import build_geometry
    m = B.new_model(dim, ["solid"], None)
    comp = m.component
    if dim == "3D":
        m.create("geom.block", comp.child("geometry"), index=0, w=str(L0), h=str(W0), d=str(W0))
    else:
        m.create("geom.rectangle", comp.child("geometry"), index=0, w=str(L0), h=str(W0))
    B.add_material(m, "Structural steel", all_domains=True)
    mn = comp.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="0.02", hmin="0.01")
    geo = build_geometry(m, display=False)
    B.add_feature(m, comp.child("physics.solid"), "solid.fixed", geo.select("boundary", xmax=0))
    st = B.add_study(m, "explicit")
    st.props["backend"] = "opencourant"
    step = next(c for c in st.children if c.kind == "study.explicit")
    return m, st, step, geo


def test_deck_cross_references_are_consistent():
    """Every id a card names exists, for a model of two parts with two materials: each part points at its own property
    and material, and each element card lists the elements of its own part."""
    nodes, conn, kind = brick_bar(4, 1, 1)
    half = len(conn) // 2
    deck = oc.Deck(nodes, [oc.PartSpec("a", kind, conn[:half], oc.Material(7850., 210e9, 0.3)),
                           oc.PartSpec("b", kind, conn[half:], oc.Material(2700., 70e9, 0.33, 250e6, 1e9))],
                   1e-4, 1e-5, fixed=[("111", "111", np.array([0, 1]))], velocity=(-1., 0., 0.))
    cards = _read_deck(oc.write_starter_deck(deck))
    assert cards["order"][0] == "#RADIOSS STARTER" and cards["order"][1] == "/BEGIN"
    mats = {k for k in cards if k[0] in ("MAT/ELAST", "MAT/PLAS_JOHNS")}
    assert {k[1] for k in mats} == {1, 2} and ("MAT/PLAS_JOHNS", 2) in cards and ("MAT/ELAST", 1) in cards
    for pid in (1, 2):
        part = cards[("PART", pid)]
        assert part["rows"][0] == [pid, pid, 0]                                # property, material, subset
        assert ("PROP/SOLID", pid) in cards
        assert ("BRICK", pid) in cards, "elements of the part are in the card of the part"
    n_el = sum(len(cards[("BRICK", p)]["rows"]) for p in (1, 2))
    assert n_el == len(conn) and len(cards[("BRICK", 1)]["rows"]) == half
    ids = [r[0] for p in (1, 2) for r in cards[("BRICK", p)]["rows"]]
    assert len(set(ids)) == len(ids), "element ids are unique"
    nid = {r[0] for r in cards[("NODE", None)]["rows"]}
    assert nid == set(range(1, len(nodes) + 1))
    for p in (1, 2):
        for r in cards[("BRICK", p)]["rows"]:
            assert len(r) == 9 and set(r[1:]) <= nid
    for g in [k for k in cards if k[0] == "BCS"]:
        grp = cards[("GRNOD/NODE", int(cards[g]["rows"][0][-1]))]
        assert set(grp["ids"]) <= nid
    assert ("INIVEL/TRA", 1) in cards
    vel = cards[("INIVEL/TRA", 1)]["raw"][-1]
    assert [float(vel[i:i + 20]) for i in (0, 20, 40)] == [-1.0, 0.0, 0.0], vel
    assert ("GRNOD/NODE", int(vel[60:70])) in cards


def test_conditions_on_one_node_are_merged_into_one():
    """Two conditions on a node are an error of the solver ("incompatible kinematic conditions") even when they
    agree: the plane stress lock and a Fixed Constraint share the wall nodes of a shell model."""
    nodes, conn, kind = shell_bar(4, 1)
    deck = oc.Deck(nodes, [oc.PartSpec("a", kind, conn, oc.Material(7850., 210e9, 0.3))], 1e-4, 1e-5,
                   fixed=[("111", "111", np.array([0, 5])), ("100", "000", np.array([0, 1]))], membrane=True)
    cards = _read_deck(oc.write_starter_deck(deck))
    held = {}
    for k in [k for k in cards if k != "order" and k[0] == "BCS"]:
        tra, rot, _skew, grp = cards[k]["rows"][0]
        for n in cards[("GRNOD/NODE", grp)]["ids"]:
            assert n not in held, f"node {n} is in two conditions"
            held[n] = (tra, rot)
    assert set(held) == set(range(1, len(nodes) + 1)), "every node of a membrane is held out of plane"
    assert held[1] == (111, 111) and held[6] == (111, 111)         # the Fixed Constraint wins on its nodes
    assert held[2] == (101, 110) and held[3] == (1, 110)           # the roller adds x to the plane stress lock


def test_fixed_columns_of_the_deck():
    """The solver reads fixed columns: ints are 10 wide and floats 20, whatever the value."""
    nodes, conn, kind = brick_bar(1, 1, 1)
    text = oc.write_starter_deck(oc.Deck(nodes * 123456.789e-9, [oc.PartSpec("a", kind, conn, oc.Material(1e-30, 3e300, 0.3))],
                                         1.0, 0.1))
    lines = text.splitlines()
    k = lines.index("/NODE")
    assert all(len(ln) == 70 for ln in lines[k + 1:k + 9]), lines[k + 1]
    assert lines[lines.index("/MAT/ELAST/1") + 2] == f"{1e-30:20.12e}"
    assert lines[lines.index("/BRICK/1") + 1] == "".join(f"{v:10d}" for v in [1, 1, 2, 4, 3, 5, 6, 8, 7])


def test_engine_deck_has_the_run_the_tfile_and_the_animation_interval():
    nodes, conn, kind = brick_bar(1, 1, 1)
    deck = oc.Deck(nodes, [oc.PartSpec("a", kind, conn, oc.Material(1., 1., 0.))], 2.5e-4, 5e-6)
    lines = oc.write_engine_deck(deck).splitlines()
    assert lines[0] == "#RADIOSS ENGINE" and lines[1] == "/RUN/model/1/" and float(lines[2]) == 2.5e-4
    assert lines[lines.index("/TFILE") + 1].strip() == "5e-06"
    assert lines[lines.index("/ANIM/DT") + 1].split() == ["0.", "5e-06"]
    assert "/DT/NODA/CST" not in lines
    deck.min_dt = 4e-6
    lines = oc.write_engine_deck(deck).splitlines()
    assert lines[lines.index("/DT/NODA/CST") + 1].split() == ["0.9", "4e-06"]
    with pytest.raises(oc.OpenCourantRefusal):
        oc.write_engine_deck(oc.Deck(nodes, deck.parts, 0.0, 1.0))


def _read_deck(text):
    """A deliberately independent reader of the cards we write: {(card, id): {"rows": ints, "ids": ..., "raw": lines}}."""
    cards, order, cur = {}, [], None
    for ln in text.splitlines():
        if ln.startswith("#"):
            order.append(ln)
            continue
        if ln.startswith("/"):
            if ln == "/END":
                break
            parts = ln[1:].rsplit("/", 1)
            if parts[-1].isdigit() and len(parts) == 2:
                key = (parts[0], int(parts[1]))
            else:
                key = (ln[1:], None)
            order.append(ln)
            cur = cards.setdefault(key, {"rows": [], "ids": [], "raw": [], "title": None})
            continue
        cur["raw"].append(ln)
    for key, c in cards.items():
        body = c["raw"]
        if key[0] in ("NODE",):
            c["rows"] = [[int(r[:10])] + [float(r[10 + 20 * i:30 + 20 * i]) for i in range(3)] for r in body]
        elif key[0] in ("BRICK", "TETRA4", "SHELL"):
            c["rows"] = [[int(r[i:i + 10]) for i in range(0, len(r), 10)] for r in body]
        elif key[0] == "PART":
            c["rows"] = [[int(body[1][i:i + 10]) for i in (0, 10, 20)]]
        elif key[0] == "GRNOD/NODE":
            c["ids"] = [int(r[i:i + 10]) for r in body[1:] for i in range(0, len(r), 10)]
        elif key[0] == "BCS":
            c["rows"] = [[int(body[1][3:6]), int(body[1][7:10]), int(body[1][10:20]), int(body[1][20:30])]]
    cards["order"] = order
    return cards


# ----------------------------------------------------------------------------- the pieces that need no solver

VTK = """# vtk DataFile Version 3.0
vtk output
ASCII
DATASET UNSTRUCTURED_GRID
FIELD FieldData 2
TIME 1 1 double
2.5e-05
CYCLE 1 1 int
17
POINTS 4 float
0 0 0
1 0 0
1 1 0
0 1 0

CELLS 1 5
4 0 1 2 3

CELL_TYPES 1
9

POINT_DATA 4
SCALARS NODE_ID int 1
LOOKUP_TABLE default
7
8
9
10

VECTORS Velocity float
0 0 0
-1 0 0
-1 2 0
0 2 0

CELL_DATA 1
SCALARS ELEMENT_ID int 1
LOOKUP_TABLE default
3

SCALARS SHELL_Von_Mises float 1
LOOKUP_TABLE default
4.5e+08
"""


def test_vtk_parser_reads_the_converter_format(tmp_path):
    p = tmp_path / "a.vtk"
    p.write_text(VTK)
    fr = oc.parse_vtk(str(p))
    assert fr["time"] == 2.5e-05 and fr["cycle"] == 17
    assert fr["points"].shape == (4, 3) and fr["cells"] == [[0, 1, 2, 3]] and fr["types"].tolist() == [9]
    assert fr["point"]["NODE_ID"].tolist() == [7, 8, 9, 10]
    assert fr["point"]["Velocity"][2].tolist() == [-1.0, 2.0, 0.0]
    assert fr["cell"]["SHELL_Von_Mises"].tolist() == [4.5e8] and fr["cell"]["ELEMENT_ID"].tolist() == [3]


def test_vtk_parser_rejects_what_is_not_that_format(tmp_path):
    p = tmp_path / "a.vtk"
    p.write_text("not a vtk file\n")
    with pytest.raises(ValueError, match="not a legacy ASCII VTK"):
        oc.parse_vtk(str(p))
    p.write_text(VTK[:VTK.index("VECTORS Velocity") + 40])           # cut inside a field
    with pytest.raises(ValueError, match="ends before"):
        oc.parse_vtk(str(p))
    p.write_text(VTK.replace("POINT_DATA 4", "POINT_DATA 4\nBOGUS 1"))
    with pytest.raises(ValueError, match="unknown VTK keyword"):
        oc.parse_vtk(str(p))


TH = ('"time","INTERNAL ENERGY","KINETIC ENERGY","X-MOMENTUM","HOURGLASS ENERGY","PLASTIC WORK","NO NAME",\n'
      "0.000000e+00,0.000000e+00,1.530750e+02,-3.061500e+01,0.000000e+00,0.000000e+00,1.530750e+02\n"
      "2.647295e-05,1.982878e+01,1.332777e+02,-2.704798e+01,1.000000e-03,0.000000e+00,1.531064e+02\n")


def test_th_csv_parser_and_energy_balance(tmp_path):
    p = tmp_path / "modelT01.csv"
    p.write_text(TH)
    th = oc.parse_th_csv(str(p))
    assert list(th)[:3] == ["time", "INTERNAL ENERGY", "KINETIC ENERGY"] and th["time"].tolist() == [0.0, 2.647295e-05]
    en = oc.energies(th)
    assert en["Etot"].tolist() == pytest.approx([153.075, 19.82878 + 133.2777])
    assert en["Ehg"][1] == 1e-3
    assert en["Etot_solver"].tolist() == [153.075, 153.1064]        # the unnamed last column: the solver's own total
    del th["NO NAME"]
    assert oc.energies(th)["Etot_solver"] is None
    p.write_text(TH.replace("1.332777e+02,-2.704798e+01,", "1.332777e+02,"))       # a row with a missing value
    with pytest.raises(ValueError, match="values for"):
        oc.parse_th_csv(str(p))
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="first column is time"):
        oc.parse_th_csv(str(p))


def _fake_release(root, names):
    os.makedirs(os.path.join(root, "exec"))
    for n in names:
        with open(os.path.join(root, "exec", n), "w") as f:
            f.write("")


def test_discovery_picks_the_default_binaries_of_the_platform(tmp_path, monkeypatch):
    tag, ext = oc._platform()
    gf = "_gf" if tag.startswith("linux") else ""
    names = [f"{t}_{tag}{gf}{ext}" for t in ("starter", "engine", "th_to_csv", "anim_to_vtk")]
    names += [f"starter_{tag}{gf}_sp{ext}", f"engine_{tag}{gf}_ompi{ext}", f"engine_{tag}{gf}_sp{ext}"]
    root = str(tmp_path / "rel")
    _fake_release(root, names)
    monkeypatch.delenv("OPENCOURANT_PATH", raising=False)
    inst = oc.find_opencourant(root)
    assert os.path.basename(inst.starter) == names[0] and os.path.basename(inst.engine) == names[1]
    assert os.path.basename(inst.th_to_csv) == names[2] and os.path.basename(inst.anim_to_vtk) == names[3]
    env = inst.env()
    assert env["OPENCOURANT_PATH"] == root and env["OPENRADIOSS_PATH"] == root
    assert env["RAD_CFG_PATH"] == os.path.join(root, "hm_cfg_files")
    assert env["RAD_H3D_PATH"].endswith(os.path.join("lib", tag))
    # a folder with only a starter is no installation
    other = str(tmp_path / "half")
    _fake_release(other, [names[0]])
    assert oc.find_opencourant(other) is None or oc.find_opencourant(other).root != other


def _release_that_counts(root, monkeypatch, answer="CommitID: cb760c206e34\nReader : 20260918_f907fe76\n"):
    """A release folder at *root*; returns the lists of the programs started from it (none of them really runs) and of
    their creation flags."""
    tag, ext = oc._platform()
    gf = "_gf" if tag.startswith("linux") else ""
    _fake_release(root, [f"{t}_{tag}{gf}{ext}" for t in ("starter", "engine", "th_to_csv", "anim_to_vtk")])
    started, flags = [], []

    def run(argv, **kw):
        started.append((os.path.basename(argv[0]).split("_")[0], *argv[1:]))
        flags.append(kw.get("creationflags", 0))
        return oc.subprocess.CompletedProcess(argv, 0, stdout=answer, stderr="")
    monkeypatch.setattr(oc.subprocess, "run", run)
    return started, flags


def test_the_version_is_read_when_it_is_asked_for_and_once(tmp_path, monkeypatch):
    """Looking for the release starts nothing (issue 69: the window does it at every click); the version is read from
    the starter when a solve reports it, once, and again after the release was replaced in the same folder."""
    root = str(tmp_path / "rel")
    started, flags = _release_that_counts(root, monkeypatch)
    for _ in range(3):
        inst = oc.find_opencourant(root)
    assert inst.root == root and started == []
    assert inst.version == "commit cb760c206e, reader 20260918_f907fe76" and inst.version in inst.describe()
    assert oc.find_opencourant(root).version == inst.version
    assert started == [("starter", "-v")]
    assert flags == [getattr(oc.subprocess, "CREATE_NO_WINDOW", 0)], "on Windows a console window opens"
    with open(inst.starter, "w") as f:
        f.write("another release")
    assert oc.find_opencourant(root).version and started == [("starter", "-v")] * 2


def test_a_starter_without_an_answer_is_asked_again(tmp_path, monkeypatch):
    """A starter that misses a library prints nothing; that must not stay the version of this session."""
    root = str(tmp_path / "rel")
    started, _flags = _release_that_counts(root, monkeypatch, answer="")
    inst = oc.find_opencourant(root)
    assert "version unknown" in inst.describe() and inst.version == "" and len(started) >= 2


def test_clicks_in_the_model_builder_start_no_program(tmp_path, monkeypatch):
    """Issue 69: with OpenCourant selected every click started the 50 MB starter two to six times."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui.main_window import MainWindow
    root = str(tmp_path / "rel")
    w = MainWindow(None, show_new=False)
    try:
        started, _flags = _release_that_counts(root, monkeypatch)
        monkeypatch.setenv("OPENCOURANT_PATH", root)
        m, st, _step, _geo = _studio_bar("3D")
        w._set_model(m, None)
        assert w.opencourant_unavailable(st) is None, "the release is found, so the check got as far as the programs"
        for node in (m.component.child("geometry"), m.component.child("physics.solid"), st, st.children[0]):
            w.tree.select(node)
            app.processEvents()
        m.create("geom.block", m.component.child("geometry"))
        w.tree.refresh()
        w.update_actions()
        app.processEvents()
        assert started == []
        monkeypatch.setenv("OPENCOURANT_PATH", str(tmp_path / "empty"))
        gone = oc.find_opencourant()
        assert gone is None or gone.root != root, "another folder takes effect at once"
    finally:
        w.dirty = False
        w.close()
        app.processEvents()

def test_no_installation_is_reported_not_skipped(tmp_path, monkeypatch):
    for k in ("OPENCOURANT_PATH", "OPENCOURANT_ROOT", "OPENRADIOSS_PATH", "OPENRADIOSS_ROOT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    if oc.find_opencourant() is not None:
        pytest.skip("a release is installed in a conventional folder")
    from elmerstudio.core.study_runner import StudyRunner
    m, st, step, geo = _studio_bar("3D")
    r = StudyRunner(m, st, str(tmp_path / "w"), None)
    with pytest.raises(RuntimeError, match="OpenCourant was not found"):
        r.run()


def test_model_the_backend_cannot_solve_is_refused_with_the_reason():
    from elmerstudio.core import builder as B
    m, st, step, geo = _studio_bar("3D")
    assert oc.check_model(m, st) is None
    B.add_step(m, st, "stationary")                                  # a second step
    why = oc.check_model(m, st)
    assert why and "exactly one enabled step" in why
    m, st, step, geo = _studio_bar("3D")
    next(f for f in m.component.child("physics.solid").children if f.kind == "solid.init").props["ux"] = "0.001"
    assert "initial displacement" in oc.check_model(m, st)
    m, st, step, geo = _studio_bar("3D")
    step.props["initsol"] = "std9"
    assert "another study's solution" in oc.check_model(m, st)
    m, st, step, geo = _studio_bar("3D")
    B.add_feature(m, m.component.child("physics.solid"), "solid.bload", geo.select("boundary", xmin=0.99 * L0))
    assert "not mapped to OpenCourant" in oc.check_model(m, st)


# ----------------------------------------------------------------------------- the whole way, from a Studio model

def _run_study(m, st, tmp_path):
    from elmerstudio.core.results import Solution
    from elmerstudio.core.study_runner import StudyRunner
    folders = StudyRunner(m, st, str(tmp_path / "work"), None).run()
    assert len(folders) == 1
    return Solution(folders[0])


def test_studio_model_runs_through_the_study_runner(opencourant, tmp_path):
    """3D bar of the Structural steel material (E, nu, rho from the material, nu = 0.3 there, so the wave speed is the
    one of a slender bar): geometry, mesh, Fixed Constraint, initial velocity and end time come from the model."""
    from elmerstudio.core.results import Solution
    m, st, step, geo = _studio_bar("3D")
    step.props.update({"end_time": "1.5e-4", "output_interval": "1.5e-5", "initial_velocity": "-10 0 0"})
    sol = _run_study(m, st, tmp_path)
    assert sol.meta["backend"] == "opencourant" and sol.meta["status"] == "converged"
    assert len(sol.meta["times"]) >= 10 and sol.meta["times"][0] == 0.0
    en = sol.meta["opencourant"]["energy"]
    assert abs(en["Etot"][-1] / en["Etot"][0] - 1) < 0.01
    names = sol.names(len(sol.meta["times"]) - 1)
    assert {"displacement", "velocity", "vonmises"} <= set(names)
    # the wall nodes did not move; the free end, not yet reached by the wave, moved by v0 * t
    coords = sol.topo.nodes * sol.scale
    d = names["displacement"]
    assert np.abs(d[coords[:, 0] < 1e-9]).max() < 1e-12
    tip = d[coords[:, 0] > L0 - 1e-9, 0]
    assert tip.mean() == pytest.approx(-10 * sol.meta["times"][-1], rel=0.005), tip.mean()
    assert Solution(sol.folder).meta["opencourant"]["version"]


def test_studio_2d_model_runs_as_plane_stress_shells(opencourant, tmp_path):
    m, st, step, geo = _studio_bar("2D")
    step.props.update({"end_time": "1.5e-4", "output_interval": "1.5e-5", "initial_velocity": "-10 0"})
    sol = _run_study(m, st, tmp_path)
    names = sol.names(len(sol.meta["times"]) - 1)
    coords = sol.topo.nodes * sol.scale
    d = names["displacement"]
    assert np.abs(d[coords[:, 0] < 1e-9]).max() < 1e-12
    assert d[coords[:, 0] > L0 - 1e-9, 0].mean() == pytest.approx(-10 * sol.meta["times"][-1], rel=0.005)
    assert sol.meta["warnings"] == []
    assert abs(sol.meta["opencourant"]["energy"]["Etot"][-1] / sol.meta["opencourant"]["energy"]["Etot"][0] - 1) < 0.01


def _no_solution_written(work):
    """No solution folder was written under *work*: a solution is a folder with a meta.json."""
    found = [os.path.join(d, f) for d, _s, files in os.walk(work) for f in files if f == "meta.json"]
    assert not found, found


def test_study_with_a_material_the_deck_refuses_is_refused_before_any_program_runs(opencourant, tmp_path):
    """plan_deck refuses a negative Young's modulus after the mesh is made and before the starter is run; the study
    runner passes the refusal on and writes no solution.  (This is a refusal, not a solver failure: see the next tests
    for those.)"""
    from elmerstudio.core.study_runner import StudyRunner
    m, st, step, geo = _studio_bar("3D")
    step.props.update({"end_time": "1e-4", "output_interval": "1e-5", "initial_velocity": "-10 0 0"})
    ph = m.component.child("physics.solid")
    next(f for f in ph.children if f.kind == "solid.lemm").props.update({"E_src": "user", "E": "-1[Pa]"})
    with pytest.raises(oc.OpenCourantRefusal, match="Young's modulus"):
        StudyRunner(m, st, str(tmp_path / "w"), None).run()
    _no_solution_written(tmp_path)


def test_starter_failure_on_a_deck_that_passes_the_checks_is_an_error(opencourant, tmp_path):
    """An element that names a node the deck does not have is not looked at by the deck writer; the real starter
    stops with an error and run_case reports it, with no result."""
    nodes, conn, kind = brick_bar(4, 1, 1)
    conn = conn.copy()
    conn[0, 0] = len(nodes) + 10
    deck = make_deck((nodes, conn, kind), -10.0, 1e-5, 2)
    with pytest.raises(RuntimeError, match="starter failed"):
        oc.run_case(opencourant, str(tmp_path / "case"), deck)
    assert not [f for f in os.listdir(tmp_path / "case") if f.startswith("model") and f.endswith(("T01", "A001"))]


def _install_with_broken_engine(opencourant, root):
    """A copy of the installation's programs in *root* in which the engine is not a program."""
    os.makedirs(os.path.join(root, "exec"))
    for src in (opencourant.starter, opencourant.th_to_csv, opencourant.anim_to_vtk):
        shutil.copy(src, os.path.join(root, "exec", os.path.basename(src)))
    with open(os.path.join(root, "exec", os.path.basename(opencourant.engine)), "w") as f:
        f.write("this is not an executable\n")
    for sub_ in ("hm_cfg_files", "extlib"):          # the starter reads them through RAD_CFG_PATH and the libraries
        os.symlink(os.path.join(opencourant.root, sub_), os.path.join(root, sub_))
    return root


def test_study_whose_engine_cannot_run_is_an_error_and_stores_no_solution(opencourant, tmp_path, monkeypatch):
    """Everything up to the engine is real: the Studio model passes the checks, the mesh and the deck are made, the
    real starter runs.  The engine of this installation is not a program, so the study must raise and write no
    solution."""
    from elmerstudio.core.study_runner import StudyRunner
    try:
        root = _install_with_broken_engine(opencourant, str(tmp_path / "broken"))
    except OSError as exc:
        pytest.skip(f"cannot link the installation's folders here: {exc}")
    monkeypatch.setenv("OPENCOURANT_PATH", root)
    assert oc.find_opencourant().root == root
    m, st, step, geo = _studio_bar("3D")
    step.props.update({"end_time": "1e-4", "output_interval": "1e-5", "initial_velocity": "-10 0 0"})
    assert oc.check_model(m, st) is None
    with pytest.raises(RuntimeError, match="engine"):
        StudyRunner(m, st, str(tmp_path / "w"), None).run()
    assert os.path.isfile(os.path.join(root, "exec", os.path.basename(opencourant.starter)))
    _no_solution_written(tmp_path / "w")
    case = [d for d, _s, files in os.walk(tmp_path / "w") if "model_0000.rad" in files]
    assert case and "model_0001.rad" in os.listdir(case[0]), "the decks were written before the failure"
    assert not [f for f in os.listdir(case[0]) if f.endswith(("T01", "A001"))], "the engine produced nothing"


# ----------------------------------------------------------------------------- 2D: plane strain and plane stress

def _planned_2d(plane, nu="0.25", yield_stress=None):
    from elmerstudio.core.meshing import build_mesh
    m, st, step, geo = _studio_bar("2D")
    ph = m.component.child("physics.solid")
    ph.props["plane"] = plane
    lemm = next(f for f in ph.children if f.kind == "solid.lemm")
    lemm.props.update({"E_src": "user", "E": "200e9[Pa]", "nu_src": "user", "nu": nu, "rho_src": "user", "rho": "7800[kg/m^3]"})
    step.props.update({"end_time": "1e-4", "output_interval": "1e-5", "initial_velocity": "-10 0"})
    if yield_stress:
        step.props["yield_stress"] = yield_stress
    with m.scoped(m.component):
        return m, st, oc.plan_deck(m, st, build_mesh(m, None))


def test_2d_plane_strain_is_a_plane_stress_shell_with_converted_constants():
    """Plane strain (the default of Solid Mechanics in 2D) is given to the plane stress shell as E/(1-nu^2) and
    nu/(1-nu), which have the in-plane stiffness of plane strain; plane stress passes E and nu as they are."""
    _m, _st, deck = _planned_2d("strain", nu="0.25")
    mat = deck.parts[0].material
    assert deck.membrane and deck.parts[0].kind == "shell"
    assert mat.E == pytest.approx(200e9 / (1 - 0.25 ** 2)) and mat.nu == pytest.approx(0.25 / 0.75)
    _m, _st, deck = _planned_2d("stress", nu="0.25")
    mat = deck.parts[0].material
    assert mat.E == pytest.approx(200e9) and mat.nu == pytest.approx(0.25)


def test_2d_plane_strain_with_a_yield_stress_is_refused_plane_stress_is_not():
    """The elastic conversion does not carry over to plasticity (the out-of-plane stress enters the von Mises stress),
    so a Yield stress with Plane strain is refused with the way out; with Plane stress it is mapped as it is."""
    with pytest.raises(oc.OpenCourantRefusal, match="Plane strain.*Plane stress"):
        _planned_2d("strain", yield_stress="250e6[Pa]")
    _m, _st, deck = _planned_2d("stress", yield_stress="250e6[Pa]")
    assert deck.parts[0].material.yield_stress == 250e6 and deck.parts[0].material.nu == pytest.approx(0.25)


def test_2d_plane_strain_wave_speed(opencourant, tmp_path):
    """A strip of plane strain material with free sides carries a wave at sqrt(E/(rho (1-nu^2))), which is 9% above
    the speed of plane stress (and of the 1D bar) for nu = 0.4; the converted Poisson's ratio of the shell is then
    0.67, which the plane stress law has no problem with.  The wave front of the real run is fitted."""
    nu = 0.4
    m, st, deck = _planned_2d("strain", nu=str(nu))
    c_strain = (200e9 / (7800 * (1 - nu ** 2))) ** 0.5
    c_stress = (200e9 / 7800) ** 0.5
    assert deck.parts[0].material.nu == pytest.approx(nu / (1 - nu)) and deck.parts[0].material.nu > 0.5
    v0 = -10.0
    deck.end_time, deck.output_interval = 1.3 * L0 / c_strain, 1.3 * L0 / c_strain / 130
    res = oc.run_case(opencourant, str(tmp_path), deck)
    c_fit = fit_speed(deck, res["frames"], v0, c=c_strain)
    print(f"[2D plane strain, nu = {nu}] wave speed {c_fit:.1f} m/s; plane strain {c_strain:.1f}, plane stress {c_stress:.1f}")
    assert abs(c_fit / c_strain - 1) < 0.03, f"wave speed {c_fit:.1f} m/s, expected {c_strain:.1f}"
    assert abs(c_fit / c_strain - 1) < abs(c_fit / c_stress - 1), "closer to the plane stress speed than to plane strain"


# ----------------------------------------------------------------------------- an Explicit Dynamics step and the other backends

def test_explicit_step_is_numbered_like_the_other_steps():
    from elmerstudio.core import builder as B
    m, st, step, geo = _studio_bar("3D")
    assert step.label == "Step 1: Explicit Dynamics"
    second = B.add_step(m, st, "stationary")
    assert second.label == "Step 2: Stationary"
    third = B.add_step(m, st, "explicit")
    assert third.label == "Step 3: Explicit Dynamics"


@pytest.mark.parametrize("backend, solver", [("elmer", "Elmer"), ("nastran", "NASTRAN-95"), ("openfoam", "OpenFOAM")])
def test_other_backends_refuse_an_explicit_step_instead_of_ignoring_it(tmp_path, backend, solver):
    """study_steps lists the other four kinds only, so without a check an Explicit Dynamics step of an Elmer, NASTRAN-95
    or OpenFOAM study would be left out silently."""
    from elmerstudio.core.study_runner import StudyRunner
    m, st, step, geo = _studio_bar("3D")
    st.props["backend"] = backend
    if backend == "nastran":
        from elmerstudio.core.backends.nastran.deck import check_model
    elif backend == "openfoam":
        from elmerstudio.core.backends.openfoam.case import check_model
    else:
        check_model = None
    if check_model:
        why = check_model(m, st)
        assert why and "Explicit Dynamics step" in why and solver in why and "OpenCourant" in why, why
    with pytest.raises(RuntimeError, match="Explicit Dynamics step"):
        StudyRunner(m, st, str(tmp_path / "w"), None).run()
    _no_solution_written(tmp_path)
