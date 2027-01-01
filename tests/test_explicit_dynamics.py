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
        _check_half_bar_impact(opencourant, tmp_path / "half_bar")
        _check_end_face_impulse(opencourant, tmp_path / "end_face")


def _two_front_positions(deck, fr, v0):
    """Positions of the left-going (x <= L/2, crossing 0.75*v0) and right-going (x >= L/2, crossing 0.25*v0) fronts
    in the half-bar impact problem (left half at v0 > 0, right half at 0; plateau between fronts at v0/2)."""
    x, vx = _line_nodes(deck, fr)
    mid = 0.5 * L0
    # right-going front on x >= L/2: vx drops from v0/2 to 0 -> crosses 0.25*v0
    rmask = x >= mid - 1e-9
    xr, vr = x[rmask], vx[rmask]
    x_right = None
    thr_r = 0.25 * v0
    for k in range(1, len(xr)):
        if vr[k - 1] >= thr_r >= vr[k] and vr[k - 1] != vr[k]:
            x_right = float(xr[k - 1] + (thr_r - vr[k - 1]) / (vr[k] - vr[k - 1]) * (xr[k] - xr[k - 1]))
            break
    # left-going front on x <= L/2, scanned from mid towards 0: vx rises from v0/2 to v0 -> crosses 0.75*v0
    lmask = x <= mid + 1e-9
    xl, vl = x[lmask][::-1], vx[lmask][::-1]
    x_left = None
    thr_l = 0.75 * v0
    for k in range(1, len(xl)):
        if vl[k - 1] <= thr_l <= vl[k] and vl[k - 1] != vl[k]:
            x_left = float(xl[k - 1] + (thr_l - vl[k - 1]) / (vl[k] - vl[k - 1]) * (xl[k] - xl[k - 1]))
            break
    return x_left, x_right


def _verify_half_bar_result(deck, res, v0=10.0, nx=100):
    """Verify the half-bar impact result against 1D elastic wave theory (Poisson's ratio 0, both ends free).

    Left half (x <= L/2, 50 bricks) starts at v0; right half (x > L/2, 50 bricks) starts at rest.
    In the centre-of-momentum frame moving at v0/2, both halves collide symmetrically at +/-v0/2 and come to rest
    at x = L/2. In the lab frame, for 0 < t < L/(2c) with c = sqrt(E/rho):
      * two fronts leave x = L/2 at -c and +c;
      * between them, velocity is v0/2 and axial stress is -rho*c*(v0/2) (von Mises = rho*c*|v0|/2);
      * outside them, the left half stays at v0 and the right half at 0, both unstressed;
      * with both ends free, total x-momentum and total energy are conserved.
    Lumped-mass effect of the shared midplane x = L/2 (CALCULATED):
      Each of the nx uniform layers has mass M/nx; each interior nodal plane carries M/nx (half from each adjacent
      layer) and each end plane carries M/(2*nx). Assigning the shared midplane x = L/2 to the moving left half
      gives moving mass M_mov = (0.5 + (nx/2 - 1) + 1.0)/nx * M = (1/2 + 1/(2*nx))*M = 0.505*M (for nx=100), so
      Ekin(0) = 0.5 * M_mov * v0^2 is +1.0% (+1/nx) above the continuum half-bar value 0.25*M*v0^2, and
      P_x(0) = M_mov * v0.
    Tolerances (not wider than the brick bar checks):
      * wave speeds c_R and -c_L: 2% (existing brick bar: +0.16% measured over 100 bricks, 2% cap; here each front
        travels 50 bricks, and a wrong modulus/plane-strain error is >15%);
      * plateau velocity and stress: 2% (existing brick bar stress: +0.06% measured, 2% cap; a factor-of-2 error
        in v0/2 or rho*c*v0/2 is 100%);
      * initial Ekin and P_x: 0.1% (10x tighter than the 1% shared-plane shift, distinguishing 0.505*M from 0.500*M);
      * momentum conservation: 0.1% (exact for free ends modulo floating-point rounding);
      * energy drift: 1% (matching test_elastic_bar_wave_against_theory).
    """
    assert res["warnings"] == [], res["warnings"]
    frames = res["frames"]
    assert len(frames) >= 40 and frames[0]["time"] == 0.0
    t_half = 0.5 * L0 / C0
    M = RHO0 * W0 * W0 * L0
    m_mov = (0.5 + 0.5 / nx) * M
    e0_lumped = 0.5 * m_mov * v0 ** 2
    p0_lumped = m_mov * v0
    sigma_mid = 0.5 * RHO0 * C0 * abs(v0)

    # Fit left-going and right-going front speeds before arrival at free ends
    tl, xl_pts, tr, xr_pts = [], [], [], []
    for fr in frames:
        if fr["time"] > 0.90 * t_half:
            continue
        x_l, x_r = _two_front_positions(deck, fr, v0)
        if x_l is not None and 0.10 * L0 < x_l < 0.45 * L0:
            tl.append(fr["time"]); xl_pts.append(x_l)
        if x_r is not None and 0.55 * L0 < x_r < 0.90 * L0:
            tr.append(fr["time"]); xr_pts.append(x_r)
    assert len(tl) >= 8 and len(tr) >= 8, f"fronts seen in too few frames: left={len(tl)}, right={len(tr)}"
    c_left = -float(np.polyfit(tl, xl_pts, 1)[0])
    c_right = float(np.polyfit(tr, xr_pts, 1)[0])
    assert abs(c_left / C0 - 1) < 0.02, f"left wave speed {c_left:.1f} m/s, expected {C0:.1f}"
    assert abs(c_right / C0 - 1) < 0.02, f"right wave speed {c_right:.1f} m/s, expected {C0:.1f}"

    # Plateau velocity, unperturbed regions, and plateau stress at t = 0.35 * L / c (fronts at 0.15 L and 0.85 L)
    fr = frame_near(frames, 0.35 * L0 / C0)
    x_ax, vx_ax = _line_nodes(deck, fr)
    v_mid = vx_ax[(x_ax > 0.25 * L0) & (x_ax < 0.75 * L0)]
    v_left_out = vx_ax[x_ax < 0.08 * L0]
    v_right_out = vx_ax[x_ax > 0.92 * L0]
    assert abs(v_mid.mean() / (0.5 * v0) - 1) < 0.02, f"middle velocity {v_mid.mean():.4g}, expected {0.5 * v0:.4g}"
    assert abs(v_left_out.mean() / v0 - 1) < 0.01, f"left outer velocity {v_left_out.mean():.4g}, expected {v0:.4g}"
    assert np.abs(v_right_out).max() < 0.01 * abs(v0), f"right outer velocity {np.abs(v_right_out).max():.4g}"

    vm, cx = _von_mises(fr), cell_x(fr)
    s_mid = vm[(cx > 0.25 * L0) & (cx < 0.75 * L0)]
    s_out = vm[(cx < 0.08 * L0) | (cx > 0.92 * L0)]
    assert abs(s_mid.mean() / sigma_mid - 1) < 0.02, f"middle stress {s_mid.mean():.4g}, expected {sigma_mid:.4g}"
    assert s_out.max() < 0.05 * sigma_mid, f"outer stress {s_out.max():.3g} ahead of fronts"

    # Initial kinetic energy (with shared midplane lumped mass), energy conservation, and momentum conservation
    drift, en = energy_drift(res)
    px = res["th"]["X-MOMENTUM"]
    p_drift = float(np.max(np.abs(px - px[0])) / abs(px[0]))
    print(f"[half bar] fronts {c_left / C0 - 1:+.3%} {c_right / C0 - 1:+.3%}, "
          f"velocity {v_mid.mean() / (0.5 * v0) - 1:+.3%}, stress {s_mid.mean() / sigma_mid - 1:+.3%}, "
          f"Ekin(0) {en['Ekin'][0] / e0_lumped - 1:+.4%}, momentum drift {p_drift:.2e}, energy drift {drift:.3%}")
    assert abs(en["Ekin"][0] / e0_lumped - 1) < 1e-3, f"Ekin(0)={en['Ekin'][0]:.6g}, expected {e0_lumped:.6g}"
    assert drift < 0.01, f"total energy drifted by {drift:.2%}"
    assert en["Eint"].max() > 0.20 * en["Etot"][0], "no significant strain energy built up"
    assert abs(px[0] / p0_lumped - 1) < 1e-3, f"Px(0)={px[0]:.6g}, expected {p0_lumped:.6g}"
    assert p_drift < 1e-3, f"momentum drifted by {p_drift:.4%}"


def _check_half_bar_impact(opencourant, tmp_path):
    """Run the free-free half-bar impact (left 50 bricks at +10 m/s, right 50 bricks at rest) on OpenCourant."""
    nodes, conn, kind = brick_bar(100, 2, 2)
    mat = oc.Material(RHO0, E0, 0.0)
    cx = nodes[conn, 0].mean(axis=1)
    left_conn = conn[cx < 0.5 * L0]
    right_conn = conn[cx >= 0.5 * L0]
    left_nodes = np.unique(left_conn)
    v0 = 10.0
    t_end = 0.45 * L0 / C0
    deck = oc.Deck(
        nodes,
        [oc.PartSpec("left", kind, left_conn, mat), oc.PartSpec("right", kind, right_conn, mat)],
        t_end, t_end / 90,
        fixed=[],
        velocities=[((v0, 0.0, 0.0), left_nodes)],
    )
    res = oc.run_case(opencourant, str(tmp_path), deck)
    _verify_half_bar_result(deck, res, v0=v0, nx=100)


def _brick_node_masses(deck):
    """Lumped mass of every node of a mesh of equal bricks: each brick gives an eighth of its mass to its 8 nodes."""
    m = np.zeros(len(deck.nodes))
    for p in deck.parts:
        m_el = RHO0 * W0 * W0 * L0 / sum(len(q.conn) for q in deck.parts)
        np.add.at(m, np.asarray(p.conn).ravel(), m_el / 8)
    return m


def _verify_end_face_result(deck, res, v0=10.0, nx=100):
    """Verify the free-free bar kicked on its x = 0 end face only.

    Lumped mass on x = 0 (CALCULATED):
      The first brick layer (thickness L/nx) has mass M/nx and splits it equally between its 4 nodes on x = 0 and
      its 4 nodes on x = L/nx. Summing across the cross-section gives m_face = M / (2*nx), so
      Ekin(0) = 0.5 * m_face * v0^2 and Px(0) = m_face * v0.
    Tolerances:
      * Ekin(0) and Px(0): 0.1% (whole-bar kinetic energy is 200x larger, so 0.1% proves only the face moves);
      * momentum conservation: 0.1% (free ends, zero external force);
      * the centre of mass moves by Px(0) t / M: 0.1%, from the displacements, so not from the solver's own momentum;
      * nothing moves more than 5 layers ahead of a wave with c = sqrt(E/rho); behind that front something does;
      * frame-0 nodal velocities: 1e-6 m/s.
    The sum of internal and kinetic energy is not checked here.  A kick of one layer of nodes vibrates about as fast as
    the time step (0.9 L/(nx c)), and then that sum is not constant in a correct central difference solution: for a
    chain of point masses and springs with the same time step it goes up to 1.84 times the first value, and the solver
    without bulk viscosity gave 1.846 at the same time.
    """
    assert res["warnings"] == [], res["warnings"]
    frames = res["frames"]
    assert len(frames) >= 10 and frames[0]["time"] == 0.0
    M = RHO0 * W0 * W0 * L0
    m_face = 0.5 * M / nx
    e0_face = 0.5 * m_face * v0 ** 2
    p0_face = m_face * v0

    ids0 = np.asarray(frames[0]["point"]["NODE_ID"], int) - 1
    x0 = deck.nodes[ids0, 0]
    vel0 = np.asarray(frames[0]["point"]["Velocity"])
    on_face = x0 < 1e-9
    assert np.allclose(vel0[on_face], [v0, 0.0, 0.0], atol=1e-6), vel0[on_face][:3]
    assert np.allclose(vel0[~on_face], 0.0, atol=1e-6), np.abs(vel0[~on_face]).max()

    en = oc.energies(res["th"])
    px = res["th"]["X-MOMENTUM"]
    p_drift = float(np.max(np.abs(px - px[0])) / abs(px[0]))
    m = _brick_node_masses(deck)
    shift, ahead, behind = [], 0.0, []
    for fr in frames[1:]:
        ids, t = np.asarray(fr["point"]["NODE_ID"], int) - 1, fr["time"]
        x, vx = deck.nodes[ids, 0], np.abs(np.asarray(fr["point"]["Velocity"])[:, 0])
        shift.append(float(m[ids] @ np.asarray(fr["point"]["Displacement"])[:, 0]) / (p0_face * t) - 1)
        ahead = max(ahead, float(vx[x > C0 * t + 5 * L0 / nx].max()))
        behind.append(float(vx[(x > 0.5 * C0 * t) & (x < C0 * t)].max(initial=0.0)))
    shift_err = float(np.abs(shift).max())
    print(f"[end face] Ekin(0) {en['Ekin'][0] / e0_face - 1:+.4%}, momentum drift {p_drift:.2e}, "
          f"centre of mass {shift_err:.3%}, ahead of the front {ahead:.2e} m/s, behind it {behind[-1]:.3f} m/s")
    assert abs(en["Ekin"][0] / e0_face - 1) < 1e-3, f"Ekin(0)={en['Ekin'][0]:.6g}, expected {e0_face:.6g}"
    assert shift_err < 1e-3, f"the centre of mass is off by {shift_err:.3%}"
    assert ahead < 0.01 * v0, f"{ahead:.3g} m/s ahead of the wave front"
    assert behind[-1] > 0.05 * v0, "no wave entered the bar"
    assert abs(px[0] / p0_face - 1) < 1e-3, f"Px(0)={px[0]:.6g}, expected {p0_face:.6g}"
    assert p_drift < 1e-3, f"momentum drifted by {p_drift:.4%}"


def _check_end_face_impulse(opencourant, tmp_path):
    """Run the free-free brick bar kicked on its x = 0 face at +10 m/s on OpenCourant."""
    nodes, conn, kind = brick_bar(100, 2, 2)
    mat = oc.Material(RHO0, E0, 0.0)
    face = np.where(nodes[:, 0] < 1e-9)[0]
    v0 = 10.0
    t_end = 0.25 * L0 / C0
    deck = oc.Deck(
        nodes, [oc.PartSpec("bar", kind, conn, mat)],
        t_end, t_end / 25,
        fixed=[],
        velocities=[((v0, 0.0, 0.0), face)],
    )
    res = oc.run_case(opencourant, str(tmp_path), deck)
    _verify_end_face_result(deck, res, v0=v0, nx=100)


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
    _check_studio_two_block_initvel(opencourant, tmp_path / "two_blocks")


def _studio_two_blocks(dim="3D"):
    """Two touching blocks (3D) or rectangles (2D) covering [0, L/2] and [L/2, L], free-meshed, no Fixed Constraint,
    with an Explicit Dynamics study for OpenCourant: (model, study, step, geometry)."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.geometry import build_geometry
    m = B.new_model(dim, ["solid"], None)
    comp = m.component
    geom = comp.child("geometry")
    if dim == "3D":
        m.create("geom.block", geom, index=0, x="0", w=str(0.5 * L0), d=str(W0), h=str(W0))
        m.create("geom.block", geom, index=1, x=str(0.5 * L0), w=str(0.5 * L0), d=str(W0), h=str(W0))
    else:
        m.create("geom.rectangle", geom, index=0, x="0", w=str(0.5 * L0), h=str(W0))
        m.create("geom.rectangle", geom, index=1, x=str(0.5 * L0), w=str(0.5 * L0), h=str(W0))
    B.add_material(m, "Structural steel", all_domains=True)
    mn = comp.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="0.02", hmin="0.01")
    geo = build_geometry(m, display=False)
    st = B.add_study(m, "explicit")
    st.props["backend"] = "opencourant"
    step = next(c for c in st.children if c.kind == "study.explicit")
    return m, st, step, geo


def _verify_studio_first_frame_velocity(sol, moving_mask: np.ndarray, v0: tuple[float, float, float]):
    """Frame 0 of a Studio OpenCourant solution has velocity v0 on moving_mask and 0 elsewhere (atol 1e-6 m/s)."""
    assert sol.meta["times"][0] == 0.0
    vel = np.asarray(sol.names(0)["velocity"], float)
    assert moving_mask.any() and (~moving_mask).any(), "both moving and stationary node sets must be non-empty"
    assert np.allclose(vel[moving_mask], v0, atol=1e-6), (
        f"moving nodes max err {np.abs(vel[moving_mask] - v0).max():.3e}"
    )
    assert np.allclose(vel[~moving_mask], 0.0, atol=1e-6), f"rest nodes max {np.abs(vel[~moving_mask]).max():.3e}"


def _check_studio_two_block_initvel(opencourant, tmp_path):
    """Through a real two-block Studio model and mesh: frame 0 has v0 on the chosen domain (case a) or face (case b)
    and 0 elsewhere."""
    from elmerstudio.core import builder as B
    # Case (a): domain Initial Velocity on the left block [0, L/2]
    m, st, step, geo = _studio_two_blocks("3D")
    step.props.update({"end_time": "2e-5", "output_interval": "1e-5"})
    dom_left = geo.select("domain", xmax=0.5 * L0 + 1e-6)
    B.add_feature(m, m.component.child("physics.solid"), "solid.initvel", dom_left, vx="10[m/s]", vy="0", vz="0")
    sol_d = _run_study(m, st, tmp_path / "dom")
    coords_d = sol_d.topo.nodes * sol_d.scale
    _verify_studio_first_frame_velocity(sol_d, coords_d[:, 0] <= 0.5 * L0 + 1e-6, (10.0, 0.0, 0.0))

    # Case (b): boundary Initial Velocity on the x = 0 face
    m2, st2, step2, geo2 = _studio_two_blocks("3D")
    step2.props.update({"end_time": "2e-5", "output_interval": "1e-5"})
    face0 = geo2.select("boundary", xmax=1e-6)
    B.add_feature(m2, m2.component.child("physics.solid"), "solid.binitvel", face0, vx="10[m/s]", vy="0", vz="0")
    sol_b = _run_study(m2, st2, tmp_path / "bnd")
    coords_b = sol_b.topo.nodes * sol_b.scale
    _verify_studio_first_frame_velocity(sol_b, coords_b[:, 0] <= 1e-6, (10.0, 0.0, 0.0))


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


# ----------------------------------------------------------------------------- scoped Initial Velocity (issue #70)

def _parse_rad_inivels(text: str) -> tuple[list[tuple[tuple[float, float, float], set[int]]], dict[int, set[int]]]:
    """Read a starter deck through core/languages/opencourant.py and return ([(vel, 0-based node set)], grnods).

    Asserts zero parser diagnostics, 80-char fixed-column /INIVEL/TRA data lines, non-zero distinct velocities,
    defined non-empty /GRNOD/NODE references, and that every node appears in at most one /INIVEL/TRA group.
    """
    from elmerstudio.core.languages import opencourant as rad_lang
    res = rad_lang.parse(text, validate=True)
    assert res.ok, res.format_diagnostics(text)
    grnods: dict[int, set[int]] = {}
    for b in res.ast.by_root("GRNOD"):
        assert b.block_id is not None
        grnods[b.block_id] = {int(t) - 1 for ln in b.lines[1:] for t in ln.split()}
    inivels: list[tuple[tuple[float, float, float], set[int]]] = []
    seen_nodes: set[int] = set()
    seen_vels: set[tuple[float, float, float]] = set()
    for b in res.ast.by_root("INIVEL"):
        assert b.segments[:2] == ("INIVEL", "TRA")
        ln = b.lines[1]
        assert len(ln) == 80, f"/INIVEL/TRA row must be 80 chars, got {len(ln)}: {ln!r}"
        vel = (float(ln[0:20]), float(ln[20:40]), float(ln[40:60]))
        gid, skew = int(ln[60:70]), int(ln[70:80])
        assert any(vel), "zero velocity must not write an /INIVEL/TRA card"
        assert vel not in seen_vels, f"duplicate velocity card for {vel}"
        assert skew == 0 and gid in grnods and grnods[gid]
        ids = grnods[gid]
        assert not (seen_nodes & ids), f"nodes in two /INIVEL/TRA groups: {sorted(seen_nodes & ids)[:5]}"
        seen_nodes |= ids
        seen_vels.add(vel)
        inivels.append((vel, ids))
    return inivels, grnods


def _mesh_entity_nodes(table: dict, ents) -> set[int]:
    return {int(i) for e in ents for _gt, conn in table[e] for i in np.asarray(conn).ravel()}


def test_scoped_initial_velocity_domain_face_precedence_and_fixed():
    """Deck /GRNOD/NODE and /INIVEL/TRA groups for: one domain of two, one face, face over domain over step
    (even when the boundary node is above the domain node), two nodes at the same level (lower wins, including on
    shared faces between touching domains), zero override, all domains/boundaries, disabled nodes, and fixed nodes."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.meshing import build_mesh

    m, st, step, geo = _studio_two_blocks("3D")
    ph = m.component.child("physics.solid")
    with m.scoped(m.component):
        mesh = build_mesh(m, None)
    dom_l = geo.select("domain", xmax=0.5 * L0 + 1e-6)
    dom_r = geo.select("domain", xmin=0.5 * L0 - 1e-6)
    assert len(dom_l) == 1 and len(dom_r) == 1 and dom_l != dom_r
    face_0 = geo.select("boundary", xmax=1e-6)
    face_mid = geo.select("boundary", xmin=0.5 * L0 - 1e-6, xmax=0.5 * L0 + 1e-6)
    face_1 = geo.select("boundary", xmin=L0 - 1e-6)
    n_l = _mesh_entity_nodes(mesh.bulk, dom_l)
    n_r = _mesh_entity_nodes(mesh.bulk, dom_r)
    n_all = set(range(len(mesh.nodes)))
    n_f0 = _mesh_entity_nodes(mesh.bnd, face_0)
    n_fmid = _mesh_entity_nodes(mesh.bnd, face_mid)
    n_f1 = _mesh_entity_nodes(mesh.bnd, face_1)
    assert n_l & n_r == n_fmid and n_fmid, "touching blocks must share the midplane nodes"

    # 1. One domain of two: left block moves, right block stays at rest (shared face belongs to left block)
    iv_l = B.add_feature(m, ph, "solid.initvel", dom_l, vx="10", vy="0", vz="0")
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((10.0, 0.0, 0.0), n_l)]

    # 2. Two nodes at the same level: second domain Initial Velocity lower in tree wins on the shared face
    iv_r = B.add_feature(m, ph, "solid.initvel", dom_r, vx="-4", vy="0", vz="0")
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert dict(ivs) == {(10.0, 0.0, 0.0): n_l - n_r, (-4.0, 0.0, 0.0): n_r}

    # Setting the lower domain node to zero brings domain 2 and the shared face to rest with no zero card
    iv_r.props["vx"] = "0"
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((10.0, 0.0, 0.0), n_l - n_r)]

    # Same velocity on two separate nodes merges into one /GRNOD/NODE and one /INIVEL/TRA card
    iv_r.props["vx"] = "10"
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((10.0, 0.0, 0.0), n_all)]

    # Disabled node has no effect (even if its selection is empty)
    iv_r.selection.entities = []
    iv_r.enabled = False
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((10.0, 0.0, 0.0), n_l)]
    ph.remove(iv_r)

    # 3. One face only
    ph.remove(iv_l)
    biv = B.add_feature(m, ph, "solid.binitvel", face_0, vx="7", vy="-2", vz="3")
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((7.0, -2.0, 3.0), n_f0)]

    # Two boundary nodes at the same level on the same face: lower wins
    biv2 = B.add_feature(m, ph, "solid.binitvel", face_0, vx="9", vy="0", vz="0")
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((9.0, 0.0, 0.0), n_f0)]
    ph.remove(biv2)

    # 4. Boundary beats domain (even when boundary is ABOVE domain in the tree), domain beats step
    step.props["initial_velocity"] = "1 0 0"
    iv_dom = B.add_feature(m, ph, "solid.initvel", dom_l, vx="5", vy="0", vz="0")
    assert ph.children.index(biv) < ph.children.index(iv_dom), "boundary node placed above domain node"
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert dict(ivs) == {
        (1.0, 0.0, 0.0): n_all - n_l,
        (5.0, 0.0, 0.0): n_l - n_f0,
        (7.0, -2.0, 3.0): n_f0,
    }

    # 5. Fixed Constraint nodes stay at rest (excluded from /INIVEL/TRA even when covered by boundary/domain/step)
    fx = B.add_feature(m, ph, "solid.fixed", face_1)
    biv_fix = B.add_feature(m, ph, "solid.binitvel", face_1, vx="20", vy="0", vz="0")
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert dict(ivs) == {
        (1.0, 0.0, 0.0): (n_all - n_l) - n_f1,
        (5.0, 0.0, 0.0): n_l - n_f0,
        (7.0, -2.0, 3.0): n_f0,
    }
    assert not (n_f1 & set().union(*(ids for _v, ids in ivs)))
    ph.remove(biv_fix); ph.remove(biv); ph.remove(iv_dom); ph.remove(fx)

    # 6. "All domains" and "All boundaries"
    step.props["initial_velocity"] = ""
    all_dom = B.add_feature(m, ph, "solid.initvel", None, vx="3", vy="0", vz="0")
    all_dom.selection.all = True
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((3.0, 0.0, 0.0), n_all)]
    ph.remove(all_dom)

    all_bnd = B.add_feature(m, ph, "solid.binitvel", None, vx="-6", vy="0", vz="0")
    all_bnd.selection.all = True
    with m.scoped(m.component):
        ivs, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m, st, mesh)))
    assert ivs == [((-6.0, 0.0, 0.0), _mesh_entity_nodes(mesh.bnd, mesh.bnd.keys()))]


def test_scoped_initial_velocity_2d_parameters_and_units():
    """2D plane-stress/strain shells and 3D solids accept global parameters and units in Initial Velocity, ignore vz
    in 2D, and keep fixed nodes at rest while membrane out-of-plane locks leave in-plane velocities intact."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.meshing import build_mesh

    # 2D two-rectangle model with parameters and units
    m2, st2, step2, geo2 = _studio_two_blocks("2D")
    m2.global_defs.child("params").props["table"] = [{"name": "v_imp", "expr": "36[km/h]", "descr": ""}]
    ph2 = m2.component.child("physics.solid")
    dom_l = geo2.select("domain", xmax=0.5 * L0 + 1e-6)
    edge_0 = geo2.select("boundary", xmax=1e-6)
    edge_1 = geo2.select("boundary", xmin=L0 - 1e-6)
    # vz is hidden in 2D and must be ignored even if present in props
    B.add_feature(m2, ph2, "solid.initvel", dom_l, vx="v_imp", vy="-500[mm/s]", vz="999")
    B.add_feature(m2, ph2, "solid.binitvel", edge_0, vx="2*v_imp", vy="0")
    B.add_feature(m2, ph2, "solid.fixed", edge_1)
    with m2.scoped(m2.component):
        mesh2 = build_mesh(m2, None)
        deck2 = oc.plan_deck(m2, st2, mesh2)
    ivs2, _ = _parse_rad_inivels(oc.write_starter_deck(deck2))
    n_l2 = _mesh_entity_nodes(mesh2.bulk, dom_l)
    n_e0 = _mesh_entity_nodes(mesh2.bnd, edge_0)
    assert dict(ivs2) == {(10.0, -0.5, 0.0): n_l2 - n_e0, (20.0, 0.0, 0.0): n_e0}

    # 3D model with parameters and units including vz
    m3, st3, step3, geo3 = _studio_two_blocks("3D")
    m3.global_defs.child("params").props["table"] = [{"name": "v0", "expr": "18[km/h]", "descr": ""}]
    ph3 = m3.component.child("physics.solid")
    dom_l3 = geo3.select("domain", xmax=0.5 * L0 + 1e-6)
    B.add_feature(m3, ph3, "solid.initvel", dom_l3, vx="v0", vy="2*v0", vz="-100[cm/s]")
    with m3.scoped(m3.component):
        mesh3 = build_mesh(m3, None)
        ivs3, _ = _parse_rad_inivels(oc.write_starter_deck(oc.plan_deck(m3, st3, mesh3)))
    assert ivs3 == [((5.0, 10.0, -1.0), _mesh_entity_nodes(mesh3.bulk, dom_l3))]


def test_scoped_initial_velocity_refusals():
    """Empty selection, selection matching no mesh entity, bad expression, and out-of-range node index are refused."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.meshing import build_mesh

    m, st, step, geo = _studio_two_blocks("3D")
    ph = m.component.child("physics.solid")
    with m.scoped(m.component):
        mesh = build_mesh(m, None)

    for kind, word in (("solid.initvel", "domain"), ("solid.binitvel", "boundary")):
        f = B.add_feature(m, ph, kind, [], vx="5")
        with m.scoped(m.component):
            with pytest.raises(oc.OpenCourantRefusal, match=f"{f.label}.*no {word}"):
                oc.plan_deck(m, st, mesh)
        f.selection.entities = [999]
        with m.scoped(m.component):
            with pytest.raises(oc.OpenCourantRefusal, match=f"{f.label}.*no {word}"):
                oc.plan_deck(m, st, mesh)
        ph.remove(f)

    dom_l = geo.select("domain", xmax=0.5 * L0 + 1e-6)
    bad = B.add_feature(m, ph, "solid.initvel", dom_l, vx="unknown_param")
    with m.scoped(m.component):
        with pytest.raises(oc.OpenCourantRefusal, match=f"{bad.label}.*vx"):
            oc.plan_deck(m, st, mesh)

    nodes, conn, kind = brick_bar(1, 1, 1)
    bad_deck = oc.Deck(nodes, [oc.PartSpec("a", kind, conn, oc.Material(7850., 210e9, 0.3))],
                       1e-4, 1e-5, velocities=[((1.0, 0.0, 0.0), np.array([len(nodes) + 5]))])
    with pytest.raises(oc.OpenCourantRefusal, match="out of range"):
        oc.write_starter_deck(bad_deck)


@pytest.mark.parametrize("kind", ["solid.initvel", "solid.binitvel"])
def test_other_backends_refuse_initial_velocity_instead_of_ignoring_it(tmp_path, kind):
    """Elmer, NASTRAN-95, pdae-asymp and OpenFOAM must refuse a Solid Mechanics model with an enabled Initial
    Velocity node (never ignore it silently); disabling the node clears the refusal on the solid backends."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.backends.nastran.deck import check_model as nastran_check
    from elmerstudio.core.backends.openfoam.case import check_model as foam_check
    from elmerstudio.core.backends.pdae.runner import check_model as pdae_check
    from elmerstudio.core.geometry import build_geometry
    from elmerstudio.core.sif import SifError, build_sif, elmer_feature_refusal
    from elmerstudio.core.study_runner import StudyRunner

    m = B.new_model("3D", ["solid"], "stationary")
    m.create("geom.block", m.component.child("geometry"), index=0, w="1", d="0.1", h="0.1")
    B.add_material(m, "Structural steel", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.solid")
    B.add_feature(m, ph, "solid.fixed", geo.select("boundary", xmax=0))
    ents = geo.numbers["domain"] if kind == "solid.initvel" else geo.select("boundary", xmin=1)
    iv = B.add_feature(m, ph, kind, ents, vx="10")
    st = m.studies()[0]
    step = B.study_steps(st)[0]

    # 1. Elmer: build_sif, elmer_feature_refusal, and StudyRunner refuse
    st.props["backend"] = "elmer"
    why_elmer = elmer_feature_refusal(m, st)
    assert why_elmer and iv.label in why_elmer and "Elmer" in why_elmer and "OpenCourant" in why_elmer, why_elmer
    with pytest.raises(SifError, match=iv.label):
        build_sif(m, st, step, geo, 100)
    with pytest.raises(RuntimeError, match=iv.label):
        StudyRunner(m, st, str(tmp_path / "elmer"), None).run()

    # 2. NASTRAN-95: check_model and StudyRunner refuse
    st.props["backend"] = "nastran"
    why_nas = nastran_check(m, st)
    assert why_nas and iv.label in why_nas and "NASTRAN-95" in why_nas and "Elmer" not in why_nas, why_nas
    with pytest.raises(RuntimeError, match=iv.label):
        StudyRunner(m, st, str(tmp_path / "nastran"), None).run()

    # 3. pdae-asymp: check_model and StudyRunner refuse
    st.props["backend"] = "pdae"
    why_pdae = pdae_check(m, st)
    assert why_pdae and iv.label in why_pdae and "OpenCourant" in why_pdae and "Elmer" not in why_pdae, why_pdae
    with pytest.raises(RuntimeError, match=iv.label):
        StudyRunner(m, st, str(tmp_path / "pdae"), None).run()

    # 4. OpenFOAM: check_model and StudyRunner refuse (Solid Mechanics is not mapped to OpenFOAM)
    st.props["backend"] = "openfoam"
    why_foam = foam_check(m, st)
    assert why_foam and "OpenFOAM" in why_foam and "Solid Mechanics" in why_foam, why_foam
    with pytest.raises(RuntimeError, match="OpenFOAM"):
        StudyRunner(m, st, str(tmp_path / "foam"), None).run()

    # Disabling the node clears the refusal on Elmer, NASTRAN-95 and pdae-asymp
    iv.enabled = False
    assert elmer_feature_refusal(m, st) is None
    assert build_sif(m, st, step, geo, 100).text
    assert nastran_check(m, st) is None
    assert pdae_check(m, st) is None


def test_initial_velocity_nodes_save_load_copy_disable_and_ui():
    """Both Initial Velocity features save/load, copy, disable, have registered icons, and show the right settings
    in 2D and 3D."""
    import json
    from elmerstudio.core import builder as B
    from elmerstudio.core.model import Model, Node, node_type
    from elmerstudio.ui import icons

    for kind, level, icon_name in (("solid.initvel", "domain", "feature_domain"),
                                   ("solid.binitvel", "boundary", "feature_boundary")):
        nt = node_type(kind)
        assert nt.title == "Initial Velocity" and nt.selection == level
        assert not nt.selection_all and nt.deletable and nt.can_disable
        assert nt.icon == icon_name and icon_name in icons.SVG
        keys = [p.key for p in nt.props]
        assert keys == ["vx", "vy", "vz"]
        assert all(p.unit == "m/s" and p.kind == "expr" for p in nt.props)
        pz = nt.prop("vz")
        assert pz.visible({"__sdim": 3}) and not pz.visible({"__sdim": 2})

    # Save / load, copy, disable round-trip
    m, st, step, geo = _studio_two_blocks("3D")
    ph = m.component.child("physics.solid")
    ivd = B.add_feature(m, ph, "solid.initvel", [1], vx="12[m/s]", vy="-3", vz="0.5")
    ivb = B.add_feature(m, ph, "solid.binitvel", [2], vx="4")
    ivb.enabled = False
    copy_d = Node.from_dict(json.loads(json.dumps(ivd.to_dict())))
    copy_d.tag = m.new_tag(node_type("solid.initvel").prefix)
    ph.add(copy_d)

    m2 = Model.from_dict(json.loads(m.to_json()))
    ph2 = m2.component.child("physics.solid")
    loaded_d = [c for c in ph2.children if c.kind == "solid.initvel"]
    loaded_b = [c for c in ph2.children if c.kind == "solid.binitvel"]
    assert len(loaded_d) == 2 and loaded_d[0].get("vx") == "12[m/s]" and loaded_d[0].selection.entities == [1]
    assert loaded_d[1].get("vx") == "12[m/s]" and loaded_d[1].tag != loaded_d[0].tag
    assert len(loaded_b) == 1 and not loaded_b[0].enabled and loaded_b[0].selection.entities == [2]

    # Headless Qt check: ModelBuilder tree icons and SettingsWindow fields in 3D and 2D
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from elmerstudio.ui.model_builder import ModelBuilder
    from elmerstudio.ui.settings import SettingsWindow
    app = QApplication.instance() or QApplication([])
    assert not icons.icon(node_type("solid.initvel").icon).isNull()
    assert not icons.icon(node_type("solid.binitvel").icon).isNull()

    mb = ModelBuilder()
    mb.set_model(m)
    assert id(ivd) in mb._items and not mb._items[id(ivd)].icon(0).isNull()
    assert id(ivb) in mb._items and not mb._items[id(ivb)].icon(0).isNull()

    class _Ctx:
        def __init__(self, model, sdim):
            self.model, self._sdim, self.geometry = model, sdim, None
        def sdim(self):
            return self._sdim
        def is_axi(self):
            return False
        def header_actions(self, _n):
            return []
        def action_unavailable(self, _n, _a):
            return None
        def choice_unavailable(self, _n, _k):
            return {}
        def length_unit(self):
            return "m"
        def parameters(self):
            return self.model.parameters()
        def variable_names(self):
            return []
        def function_names(self):
            return []
        def validate_expr(self, _expr, _unit="", _node=None):
            return True, ""
        def set_prop(self, n, k, v, **_kw):
            n.props[k] = v
        def set_selection(self, *_a, **_kw):
            pass
        def activate_selection(self, *_a, **_kw):
            pass
        def rename(self, n, name):
            n.label = name

    sw = SettingsWindow(_Ctx(m, 3))
    sw.show_node(ivd)
    assert sw.editor("vx") is not None and sw.editor("vy") is not None and sw.editor("vz") is not None
    assert sw.editor("vx").text() == "12[m/s]"
    m2d = B.new_model("2D", ["solid"], None)
    iv2 = B.add_feature(m2d, m2d.component.child("physics.solid"), "solid.binitvel", [1], vx="5")
    sw2 = SettingsWindow(_Ctx(m2d, 2))
    sw2.show_node(iv2)
    assert sw2.editor("vx") is not None and sw2.editor("vy") is not None and sw2.editor("vz") is None
    mb.close(); sw.close(); sw2.close(); app.processEvents()


def test_unchanged_deck_without_initial_velocity_node():
    """Models without enabled Initial Velocity features emit the legacy deck shape (single 'all nodes' group for
    step velocity, none when blank), and a disabled Initial Velocity node leaves the deck byte-for-byte identical."""
    from elmerstudio.core import builder as B
    from elmerstudio.core.meshing import build_mesh

    for dim, vel_str in (("3D", ""), ("3D", "-10 0 0"), ("2D", ""), ("2D", "-10 0")):
        m, st, step, geo = _studio_bar(dim)
        step.props.update({"end_time": "1e-4", "output_interval": "1e-5", "initial_velocity": vel_str})
        with m.scoped(m.component):
            mesh = build_mesh(m, None)
            base_deck = oc.write_starter_deck(oc.plan_deck(m, st, mesh))
        ivs, _ = _parse_rad_inivels(base_deck)
        if vel_str:
            assert len(ivs) == 1 and ivs[0][0] == (-10.0, 0.0, 0.0) and ivs[0][1] == set(range(len(mesh.nodes)))
            assert "\nall nodes\n" in base_deck
        else:
            assert ivs == []
        # Adding a disabled Initial Velocity node leaves the starter deck byte-for-byte unchanged
        dis = B.add_feature(m, m.component.child("physics.solid"), "solid.initvel", [], vx="99")
        dis.enabled = False
        with m.scoped(m.component):
            with_dis = oc.write_starter_deck(oc.plan_deck(m, st, mesh))
        assert with_dis == base_deck


def test_solver_verification_helpers_on_synthetic_frames():
    """Exercise the pure-Python parts of the three solver helpers on synthetic frames, with negative controls."""
    nodes, conn, kind = brick_bar(100, 2, 2)
    mat = oc.Material(RHO0, E0, 0.0)
    v0 = 10.0
    M = RHO0 * W0 * W0 * L0

    # 1. Synthetic half-bar impact: exact piecewise-constant wave solution
    cx_el = nodes[conn, 0].mean(axis=1)
    left_conn, right_conn = conn[cx_el < 0.5 * L0], conn[cx_el >= 0.5 * L0]
    deck_half = oc.Deck(nodes, [oc.PartSpec("left", kind, left_conn, mat), oc.PartSpec("right", kind, right_conn, mat)],
                        0.45 * L0 / C0, 0.45 * L0 / C0 / 90,
                        velocities=[((v0, 0.0, 0.0), np.unique(left_conn))])
    ts = np.linspace(0.0, 0.45 * L0 / C0, 91)
    sigma_mid = 0.5 * RHO0 * C0 * v0
    m_mov = (0.5 + 0.5 / 100) * M
    e0 = 0.5 * m_mov * v0 ** 2
    p0 = m_mov * v0
    frames_half = []
    for t in ts:
        xl, xr = 0.5 * L0 - C0 * t, 0.5 * L0 + C0 * t
        vx = np.where(nodes[:, 0] < xl, v0, np.where(nodes[:, 0] <= xr, 0.5 * v0, 0.0))
        if t == 0.0:
            vx = np.where(nodes[:, 0] <= 0.5 * L0 + 1e-9, v0, 0.0)
        vel = np.column_stack([vx, np.zeros(len(nodes)), np.zeros(len(nodes))])
        vm = np.where((cx_el > xl) & (cx_el < xr), sigma_mid, 0.0)
        frames_half.append({"time": float(t), "points": nodes, "cells": conn.tolist(),
                            "point": {"NODE_ID": np.arange(1, len(nodes) + 1), "Velocity": vel},
                            "cell": {"3DELEM_Von_Mises": vm}})
    eint = 0.5 * e0 * (ts / (0.5 * L0 / C0))
    th_half = {"time": ts, "INTERNAL ENERGY": eint, "KINETIC ENERGY": e0 - eint, "X-MOMENTUM": np.full_like(ts, p0)}
    res_half = {"warnings": [], "frames": frames_half, "th": th_half}
    _verify_half_bar_result(deck_half, res_half, v0=v0, nx=100)
    # Negative controls: wrong stress and drifted momentum must fail
    bad_stress = {**res_half, "frames": [{**fr, "cell": {"3DELEM_Von_Mises": fr["cell"]["3DELEM_Von_Mises"] * 1.1}}
                                         for fr in frames_half]}
    with pytest.raises(AssertionError, match="middle stress"):
        _verify_half_bar_result(deck_half, bad_stress, v0=v0, nx=100)
    bad_mom = {**res_half, "th": {**th_half, "X-MOMENTUM": np.linspace(p0, 0.9 * p0, len(ts))}}
    with pytest.raises(AssertionError, match="momentum drifted"):
        _verify_half_bar_result(deck_half, bad_mom, v0=v0, nx=100)

    # 2. Synthetic end-face impulse
    face = np.where(nodes[:, 0] < 1e-9)[0]
    deck_face = oc.Deck(nodes, [oc.PartSpec("bar", kind, conn, mat)], 0.25 * L0 / C0, 0.25 * L0 / C0 / 25,
                        velocities=[((v0, 0.0, 0.0), face)])
    m_face = 0.5 * M / 100
    e0_f, p0_f = 0.5 * m_face * v0 ** 2, m_face * v0
    ts_f = np.linspace(0.0, 0.25 * L0 / C0, 26)
    masses = _brick_node_masses(deck_face)
    assert masses.sum() == pytest.approx(M) and masses[face].sum() == pytest.approx(m_face)

    def face_frame(t, c=C0, gain=1.0):
        """The kicked momentum spread evenly over the part that the wave has reached."""
        moving = nodes[:, 0] <= c * t + 1e-9
        vel = np.zeros((len(nodes), 3)); vel[moving, 0] = p0_f / masses[moving].sum()
        return {"time": float(t), "points": nodes, "cells": conn.tolist(),
                "point": {"NODE_ID": np.arange(1, len(nodes) + 1), "Velocity": vel, "Displacement": gain * vel * t},
                "cell": {"3DELEM_Von_Mises": np.zeros(len(conn))}}
    frames_face = [face_frame(t) for t in ts_f]
    for fr in frames_face:                       # a visible wave: the last quarter of the reached part moves at v0 / 10
        x, t = nodes[:, 0], fr["time"]
        fr["point"]["Velocity"][(x > 0.75 * C0 * t) & (x < C0 * t), 0] = 0.1 * v0
    eint_f = np.linspace(0.0, 0.4 * e0_f, len(ts_f))
    th_face = {"time": ts_f, "INTERNAL ENERGY": eint_f, "KINETIC ENERGY": e0_f - eint_f,
               "X-MOMENTUM": np.full_like(ts_f, p0_f)}
    res_face = {"warnings": [], "frames": frames_face, "th": th_face}
    _verify_end_face_result(deck_face, res_face, v0=v0, nx=100)
    bad_ek = {**res_face, "th": {**th_face, "KINETIC ENERGY": np.full_like(ts_f, 10.0 * e0_f)}}
    with pytest.raises(AssertionError, match="Ekin"):
        _verify_end_face_result(deck_face, bad_ek, v0=v0, nx=100)
    for match, frame in (("centre of mass", lambda t: face_frame(t, gain=1.01)),
                         ("ahead of the wave", lambda t: face_frame(t, c=2 * C0)),
                         ("no wave entered", lambda t: face_frame(t, c=0.4 * C0))):
        bad = {**res_face, "frames": [frames_face[0]] + [frame(t) for t in ts_f[1:]]}
        with pytest.raises(AssertionError, match=match):
            _verify_end_face_result(deck_face, bad, v0=v0, nx=100)

    # 3. Synthetic Studio frame-0 verification
    class _FakeSol:
        def __init__(self, vel):
            self.meta = {"times": [0.0, 1e-5]}
            self._vel = vel
        def names(self, idx):
            assert idx == 0
            return {"velocity": self._vel}

    mask = nodes[:, 0] <= 0.5 * L0 + 1e-9
    vel_ok = np.zeros((len(nodes), 3)); vel_ok[mask, 0] = v0
    _verify_studio_first_frame_velocity(_FakeSol(vel_ok), mask, (v0, 0.0, 0.0))
    vel_bad = vel_ok.copy(); vel_bad[~mask, 0] = 1.0
    with pytest.raises(AssertionError, match="rest nodes"):
        _verify_studio_first_frame_velocity(_FakeSol(vel_bad), mask, (v0, 0.0, 0.0))
