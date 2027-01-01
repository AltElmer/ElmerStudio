"""Turbulent Flow (k-epsilon and k-omega SST) for the spf interface.

Gate:  python -m pytest tests/test_turbulent_flow.py -q   exits 0

Both k-epsilon and k-omega SST (2D planar, stationary) are supported on Elmer.
Every keyword asserted here is verified against Elmer's SOLVER.KEYWORDS,
KESolver.F90 and SSTKomega.F90.

The end-to-end runs drive ElmerSolver (segregated turbulent channel flows).
They use Studio's own defaults (under-relaxation 0.25 on both solvers, start
values from the inlet, coupling tolerance 1e-5) and meshes with elements along
the walls: on free triangles alone Elmer resets k and epsilon in many nodes.
"""
from __future__ import annotations

import datetime
import math
import re
import sys
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.elmer import elmer_version
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner, StudyNotConverged


def _channel(m, turbulence_model="k_epsilon", U0="0.1", hmax="1.5e-3", layers=3):
    """2D channel: inlet velocity, pressure outlet, noslip walls.

    The k-epsilon model needs delta_w (wall distance) on every noslip wall
    and a turbulence intensity + length scale at the inlet; these are real
    Elmer requirements, not UI defaults (Node.get does not fall back to Prop
    defaults).

    Free triangles, in turbulent cases with *layers* Boundary Layers on the walls.  The first one is at most 1.5 times
    delta_w thick: with 2.5 times, k-epsilon settled or not by chance (at 10 m/s on the development build of Elmer of
    2026-12-31 it stopped at 2e-4, at 9.7 and 10.3 m/s it settled); Studio warns above 1.6 times.
    """
    H, Lc, delta_w = 0.01, 0.1, 2e-4
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(Lc), h=str(H))
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax=hmax, hmin="3e-4", hcurve="0.3")
    m.create("mesh.ftri", mesh)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = turbulence_model
    if turbulence_model != "laminar":
        ph.props["turb_iters"] = "2500"
    inlet = geo.select("boundary", xmax=0)        # left edge (x == 0)
    outlet = geo.select("boundary", xmin=Lc)      # right edge (x == Lc)
    walls = [b for b in geo.select("boundary") if b not in inlet and b not in outlet]
    B.add_feature(m, ph, "spf.inlet", inlet, U0=U0, turb_I="0.05", turb_L="5e-3")
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.add_feature(m, ph, "spf.wall", walls, delta_w=str(delta_w))
    if turbulence_model != "laminar" and layers:
        h1 = min(float(hmax) / 3, 1.5 * delta_w)
        m.create("mesh.bl", mesh, n=layers, first="manual", h1=f"{h1:g}").selection.entities = walls
    return geo, ph


def _run_study(m, inst, tmp):
    st = m.studies()[0]
    # the study keeps its default Coupling tolerance (1e-6): the turbulent SIF itself relaxes it to the 1e-5
    # the channel can reach (see test_turbulent_default_coupling_tolerance_is_reachable).
    # nonconv="stop": StudyRunner.run() raises StudyNotConverged when the
    # segregated iteration does not reach the coupling tolerance, so reaching
    # here means the turbulent channel converged (not merely ran to the iteration cap).
    st.props["nonconv"] = "stop"
    return StudyRunner(m, st, tmp, inst).run()


@pytest.fixture(scope="session")
def ke_channel_converges(elmer):
    """Feature probe: does this ElmerSolver converge a segregated k-epsilon
    channel (the finest mesh used by the end-to-end tests, hmax=6e-4) to the
    coupling tolerance within the iteration budget? Runs the real solver and
    returns True only on convergence. On False, _skip_unless_ke_converges skips
    on Elmer builds carrying upstream 5c6a1c29f and fails on every other build."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10", hmax="6e-4")
    tmp = tempfile.mkdtemp(prefix="es_probe_ke_")
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    try:
        StudyRunner(m, st, tmp, elmer).run()
        return True
    except StudyNotConverged:
        return False


# Upstream Elmer devel commit 5c6a1c29f (2026-09-09, "Sanitizing turbulence
# model changes") stopped resetting K to Clip*KMax in KESolver's positivity
# clip before flooring epsilon at rho*Cmu*K^2/mu. On this channel that turns
# the converging segregated iteration into a limit cycle (k-epsilon change
# oscillating 1e-4..3e-1 for 1000+ iterations). Bisected from source builds
# (51b546432 good at 448 iterations, 8c12e563b bad); restoring the reset on
# 8c12e563b converges in 35 iterations and keeps Step_ke / Step_ke_vec passing.
# release-26.2 (April 2026) predates it and converges in 62 iterations.
# Fixed upstream by 35631f95b ("Fix the clipping of the K-Epsilon state when
# epsilon becomes small", authored 2026-12-04T06:14Z; ElmerCSC/elmerfem#1014).
_KE_FLOOR_REGRESSION = datetime.date(2026, 9, 9)
_KE_FLOOR_FIX = datetime.date(2026, 12, 4)

_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def _compiled_date(version: str):
    """The build date in an elmer_version() string, or None if absent or unreadable.
    Accepts 2026-12-01, 2026/12/01, 20261201, 'Dec  1 2026', 'Dec 1, 2026' and
    '1 Dec 2026' (each optionally followed by a time); an impossible date is None."""
    c = re.search(r"compiled:?\s*([^)\n]+)", version or "", re.I)
    if not c:
        return None
    s = c.group(1).strip()
    try:
        m = re.match(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", s) or re.match(r"(\d{4})(\d{2})(\d{2})\b", s)
        if m:
            return datetime.date(*map(int, m.groups()))
        m = re.match(r"([A-Za-z]{3})[A-Za-z]*\.?\s+(\d{1,2}),?\s+(\d{4})\b", s)
        if m and m.group(1).lower() in _MONTHS:
            return datetime.date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
        m = re.match(r"(\d{1,2})\s+([A-Za-z]{3})[A-Za-z]*\.?,?\s+(\d{4})\b", s)
        if m and m.group(2).lower() in _MONTHS:
            return datetime.date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    except ValueError:          # e.g. 2026-02-30
        return None
    return None


def _ke_floor_regression(version: str):
    """Does this ElmerSolver build carry upstream 5c6a1c29f without its fix 35631f95b?
    `version` is elmer_version() output, e.g. "26.2-unknown (Rev: unknown, Compiled: 2026-12-01)".
    Returns "affected", "clean", "ambiguous" or "unknown".
      clean      Elmer 9.x and earlier; release builds up to 26.2 (whatever their compile date);
                 anything compiled before 2026-09-09 or after 2026-12-04.
      affected   compiled from 2026-09-09 to 2026-12-03.
      ambiguous  compiled on 2026-12-04: the fix was committed that morning and the
                 compile date carries no time of day, so the build may or may not have it.
      unknown    no readable version or compile date.
    A release newer than 26.2 is judged by its compile date like devel, never by its
    version number: it is only affected if it was cut between the two upstream commits."""
    m = re.match(r"\s*(\d+)\.(\d+)", version or "")
    if not m:
        return "unknown"
    major_minor = (int(m.group(1)), int(m.group(2)))
    if major_minor < (26, 0):                                   # 9.x and earlier
        return "clean"
    if "Rev: Release" in version and major_minor <= (26, 2):
        return "clean"
    d = _compiled_date(version)
    if d is None:
        return "unknown"
    if d < _KE_FLOOR_REGRESSION or d > _KE_FLOOR_FIX:
        return "clean"
    return "ambiguous" if d == _KE_FLOOR_FIX else "affected"


def _skip_unless_ke_converges(ke_channel_converges, elmer):
    """Skip only on Elmer builds that carry the upstream regression (or may, on the
    one ambiguous day); anywhere else a non-converging channel is an elmerstudio
    failure. A build whose date cannot be read fails too: skipping on it would hide
    a real regression."""
    if ke_channel_converges:
        return
    version = elmer_version(elmer)
    status = _ke_floor_regression(version)
    if status == "clean":
        pytest.fail(f"k-epsilon channel did not converge on ElmerSolver {version!r}, which has no "
                    "upstream 5c6a1c29f regression (or has its fix 35631f95b): this is an elmerstudio failure")
    if status == "unknown":
        pytest.fail(f"k-epsilon channel did not converge on ElmerSolver {version!r} and its release or "
                    "compile date cannot be read, so it cannot be excused as upstream 5c6a1c29f")
    pytest.skip(
        f"ElmerSolver {version!r} "
        + ("was compiled between upstream Elmer 5c6a1c29f (2026-09-09) and its fix 35631f95b (2026-12-04)"
           if status == "affected" else
           "was compiled on 2026-12-04, the day upstream fixed 5c6a1c29f (35631f95b); the build date has no "
           "time, so it may or may not carry the fix")
        + ": its KESolver epsilon floor no longer resets K and the k-epsilon channel limit-cycles there "
        "(ElmerCSC/elmerfem#1014).")


@pytest.mark.parametrize("version, expected", [
    ("9.0 (Rev: Release, Compiled: 2024-07-04)", "clean"),
    ("9.0 (Rev: Release, Compiled: 2026-10-01)", "clean"),           # old release built late
    ("26.2-unknown (Rev: unknown, Compiled: 2026-09-06)", "clean"),   # 51b546432: converges
    ("26.2-unknown (Rev: unknown, Compiled: 2026-09-08)", "clean"),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-09-09)", "affected"),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-01)", "affected"),  # 8c12e563b: limit cycle
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-03)", "affected"),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-04)", "ambiguous"),  # fix day
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-05)", "clean"),
    ("26.2-unknown (Rev: unknown, Compiled: 2027-01-15)", "clean"),
    ("26.2 (Rev: Release, Compiled: 2026-12-03)", "clean"),            # release-26.2 built late
    ("26.3 (Rev: Release, Compiled: 2026-12-03)", "affected"),         # newer release: by date only
    ("26.3 (Rev: Release, Compiled: 2027-02-01)", "clean"),
    ("27.1-unknown (Rev: unknown, Compiled: 2027-02-01)", "clean"),    # newer version alone is not 'affected'
    ("26.2-unknown (Rev: unknown, Compiled: Dec  1 2026)", "affected"),  # __DATE__ style
    ("26.2-unknown (Rev: unknown, Compiled: Dec 4 2026)", "ambiguous"),
    ("26.2-unknown (Rev: unknown, Compiled: Dec 5 2026)", "clean"),
    ("26.2-unknown (Rev: unknown, Compiled: Sep 8, 2026)", "clean"),
    ("26.2-unknown (Rev: unknown, Compiled: 1 December 2026)", "affected"),
    ("26.2-unknown (Rev: unknown, Compiled: 2026/12/01 10:20:30)", "affected"),
    ("26.2-unknown (Rev: unknown, Compiled: 20261201)", "affected"),
    ("26.2-unknown (Rev: unknown, compiled 2026-12-01)", "affected"),   # lower-case spelling
    ("26.2-unknown (Rev: unknown, Compiled: 2026-02-30)", "unknown"),   # impossible date: no exception
    ("26.2-unknown (Rev: unknown, Compiled: Foo 1 2026)", "unknown"),
    ("26.2 (Rev: NA, Compiled: NA)", "unknown"),
    ("26.2-unknown (Rev: unknown)", "unknown"),
    ("", "unknown"),
])
def test_ke_floor_regression_detection(version, expected):
    assert _ke_floor_regression(version) == expected


@pytest.mark.parametrize("version, outcome", [
    ("9.0 (Rev: Release, Compiled: 2024-07-04)", pytest.fail.Exception),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-09-06)", pytest.fail.Exception),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-01)", pytest.skip.Exception),
    ("26.2-unknown (Rev: unknown, Compiled: Dec  1 2026)", pytest.skip.Exception),
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-04)", pytest.skip.Exception),   # ambiguous day
    ("26.2-unknown (Rev: unknown, Compiled: 2026-12-05)", pytest.fail.Exception),   # fixed upstream
    ("26.3 (Rev: Release, Compiled: 2027-02-01)", pytest.fail.Exception),
    ("26.2 (Rev: NA, Compiled: NA)", pytest.fail.Exception),                        # unreadable: not hidden
    ("26.2-unknown (Rev: unknown, Compiled: 2026-02-30)", pytest.fail.Exception),
    ("", pytest.fail.Exception),
])
def test_unconverged_ke_fails_unless_upstream_regression(monkeypatch, version, outcome):
    """A non-converging channel is only excused on builds that carry 5c6a1c29f
    without its fix (or may, on the fix day)."""
    monkeypatch.setattr(sys.modules[__name__], "elmer_version", lambda inst: version)
    with pytest.raises(outcome):
        _skip_unless_ke_converges(False, None)
    _skip_unless_ke_converges(True, None)     # converged: neither skip nor fail


@pytest.mark.parametrize("stdout, status", [
    ("MAIN: Version: 26.2-unknown (Rev: unknown, Compiled: 2026-12-01)\n", "affected"),
    ("MAIN: Version: 26.2-unknown (Rev: unknown)\nMAIN: Compiled: Dec  1 2026\n", "affected"),
    ("MAIN: Version: 26.2-unknown (Rev: unknown)\nMAIN: Compiled: 2026-12-05\n", "clean"),
])
def test_elmer_version_output_is_what_the_gate_parses(monkeypatch, stdout, status):
    """elmer_version() adds a separate 'Compiled:' line to the version in the same
    spelling the gate reads, so a build never falls through as 'unknown'."""
    import types
    from elmerstudio.core import elmer as elmer_mod
    monkeypatch.setattr(elmer_mod.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(stdout=stdout, stderr=""))
    inst = types.SimpleNamespace(solver="ElmerSolver", env=lambda: {}, version="")
    version = elmer_version(inst)
    assert re.search(r"\(Compiled: [^)]+\)|Compiled: ", version), version      # the spelling the gate reads
    assert _ke_floor_regression(version) == status


def test_turbulence_sif_emits_k_epsilon():
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1).text
    # material: Viscosity Model = ke + KE constants (SOLVER.KEYWORDS Material:Real)
    assert 'Viscosity Model = String "ke"' in sif
    assert "KE SigmaK = Real 1.0" in sif
    assert "KE SigmaE = Real 1.3" in sif
    assert "KE C1 = Real 1.44" in sif
    assert "KE C2 = Real 1.92" in sif
    assert "KE Cmu = Real 0.09" in sif
    assert "KE Clip = Real 1e-06" in sif
    # segregated KESolver + FlowSolve under one Equation
    assert 'Procedure = "KESolver" "KESolver"' in sif
    assert "Variable = K-eps[Kinetic Energy:1 Kinetic Dissipation:1]" in sif
    # initial values + inlet turbulence (Kinetic Energy / Kinetic Dissipation)
    assert "Kinetic Energy = Real" in sif
    assert "Kinetic Dissipation = Real" in sif
    # wall functions (Wall Law / Boundary Layer Thickness are genuine Elmer keywords)
    assert "Wall Law = Logical True" in sif
    assert "Boundary Layer Thickness = Real 0.0002" in sif
    # under-relaxed segregated iteration
    assert "Nonlinear System Relaxation Factor" in sif
    # no fake keywords
    assert "Turbulence Model" not in sif
    assert "Turbulence Intensity" not in sif
    assert "Turbulence Length Scale" not in sif


def test_turbulence_laminar_emits_no_model():
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "laminar")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1).text
    assert "Viscosity Model" not in sif
    assert "KE " not in sif
    assert "Wall Law" not in sif
    assert "Kinetic Energy" not in sif


def _developed_quad_channel(m, U0="10", delta_w="2e-4", ny=40, nx=80, Lc=0.5):
    """2D developed channel (50 H long, mapped quads) for verifying wall-law u_tau against momentum balance.  The first
    element is 1.25 delta_w thick: with 2.5 (ny=20) the iteration hovered near 1e-4 and settled by luck, if at all."""
    H = 0.01
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(Lc), h=str(H))
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax="5e-3", hmin="1e-4")
    geo = build_geometry(m, display=False)
    inlet = geo.select("boundary", xmax=0)
    outlet = geo.select("boundary", xmin=Lc)
    walls = [b for b in geo.select("boundary") if b not in inlet and b not in outlet]
    m.create("mesh.distribution", mesh, n=ny).selection.entities = inlet + outlet
    m.create("mesh.distribution", mesh, n=nx).selection.entities = walls
    m.create("mesh.mapped", mesh)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = "k_epsilon"
    ph.props["turb_iters"] = "500"
    B.add_feature(m, ph, "spf.inlet", inlet, U0=U0, turb_I="0.05", turb_L="5e-3")
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.add_feature(m, ph, "spf.wall", walls, delta_w=delta_w)
    return geo, ph, walls, H, Lc


def _check_turbulent_results_force_balance_and_warnings(elmer):
    """Helper called from test_turbulent_channel_solve (no extra elmer-fixture test function for skip budget).

    Checks spf.nuT, spf.muT, spf.u_tau and spf.yPlus on a developed 50 H k-epsilon channel:
    - nuT = Cmu*k^2/epsilon and muT = rho*nuT with the run's Cmu and rho; spf.om is not offered;
    - wall u_tau matches the global force balance sqrt((-dp/dx * H / 2) / rho) within 2 %;
    - plot, point evaluation (including a wall midpoint), wall average (integrate and aveop1), and CSV/VTU export work;
    - Messages receives a y+ warning with wall share and remedy when delta_w puts y+ outside 30..300, and none inside.
    """
    import os
    import pyvista as pv
    from elmerstudio.core import units
    from elmerstudio.core.model import Node, Selection
    from elmerstudio.ui.plots import build_scene, draw_1d

    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph, walls, H, Lc = _developed_quad_channel(m, U0="10", delta_w="2e-4")
    dw = 2e-4
    mat = _material(m)
    rho = float(mat.props["values"]["rho"])
    mu = float(mat.props["values"]["mu"])
    events = []
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    tmp = tempfile.mkdtemp(prefix="es_turb_res_")
    folders = StudyRunner(m, st, tmp, elmer, on_event=lambda k, p: events.append((k, p))).run()
    sol = bind_results(m, Solution(folders[-1]), geo)

    avail = {a: u for a, _l, u, _k in sol.available()}
    assert avail["spf.muT"] == "Pa*s"
    assert avail["spf.nuT"] == "m^2/s"
    assert avail["spf.yPlus"] == "1"
    assert avail["spf.u_tau"] == "m/s"
    assert avail["spf.k"] == "m^2/s^2"
    assert avail["spf.ep"] == "m^2/s^3"
    assert "spf.om" not in avail
    with pytest.raises(units.ExprError):
        sol.evaluate("spf.om", 0)

    k = sol.evaluate("spf.k", 0)
    ep = sol.evaluate("spf.ep", 0)
    nuT = sol.evaluate("spf.nuT", 0)
    muT = sol.evaluate("spf.muT", 0)
    yp = sol.evaluate("spf.yPlus", 0)
    utau = sol.evaluate("spf.u_tau", 0)
    assert np.allclose(nuT, 0.09 * k ** 2 / ep, rtol=1e-12, atol=0.0)
    assert np.allclose(muT, rho * nuT, rtol=1e-12, atol=0.0)

    # Check wall u_tau against global force balance in the developed region (0.65 Lc .. 0.90 Lc)
    nodes = sol.topo.nodes * sol.scale
    x = nodes[:, 0]
    p = sol.evaluate("p", 0)
    u = sol.evaluate("spf.u", 0)
    v = sol.evaluate("spf.v", 0)
    mid = (x > 0.65 * Lc) & (x < 0.90 * Lc)
    dpdx = float(np.polyfit(x[mid], p[mid], 1)[0])
    tau_fb = -dpdx * H / 2.0
    utau_fb = math.sqrt(tau_fb / rho)
    wmask = sol._node_mask("boundary", walls)
    dev_wall = wmask & mid
    assert np.all(np.isfinite(utau[wmask])) and np.all(np.isfinite(yp[wmask]))
    assert np.all(np.isnan(utau[~wmask])) and np.all(np.isnan(yp[~wmask]))
    utau_dev = float(np.mean(utau[dev_wall]))
    assert abs(utau_dev - utau_fb) / utau_fb < 0.02, (utau_dev, utau_fb)
    # Also check against Reichardt's law (WALL_LAW in Elmer Walls.F90) solved from wall velocity
    nu = mu / rho
    utau_reich = float(np.mean([_reichardt_utau(math.hypot(u[j], v[j]), dw, nu) for j in np.where(dev_wall)[0]]))
    assert abs(utau_dev - utau_reich) / utau_reich < 0.01, (utau_dev, utau_reich)
    assert np.allclose(yp[wmask], rho * utau[wmask] * dw / mu, rtol=1e-12, atol=0.0)

    # Plotting: 2D surface (spf.muT), 2D boundary line (spf.yPlus), and 1D wall line graph (spf.yPlus)
    pg2 = Node("pg2d")
    pg2.children = [Node("plot.surface", props={"expr": "spf.muT"}), Node("plot.line", props={"expr": "spf.yPlus"})]
    sc = build_scene(pg2, sol, 0, 2)
    assert len(sc.items) >= 2 and "Turbulent dynamic viscosity" in sc.title and "y+" in sc.title
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure
    ds = B.solution_dataset(m, st)
    pg1 = Node("pg1d", props={"data": ds.tag})
    lg = Node("plot.linegraph", props={"expr": "spf.yPlus", "xaxis": "x"})
    lg.selection = Selection("boundary", [walls[0]])
    pg1.children = [lg]
    fig = Figure()
    draw_1d(fig, pg1, m, lambda _ds, _s: (sol, 0, sol.scale), "last")
    assert len(fig.axes[0].lines) >= 1 and np.all(np.isfinite(fig.axes[0].lines[0].get_ydata()))

    # Point evaluation (domain point + wall edge midpoint between vertices + interior NaN for y+)
    val_nut = sol.point_eval("spf.nuT", 0, [[0.35, 0.5 * H]])[0]
    assert np.isfinite(val_nut) and val_nut > 0.0
    wall_mid_x = 0.35123                                  # off the 80-interval grid vertices (dx = 0.00625)
    val_yp = sol.point_eval("spf.yPlus", 0, [[wall_mid_x, 0.0]])[0]
    val_ut = sol.point_eval("spf.u_tau", 0, [[wall_mid_x, 0.0]])[0]
    assert np.isfinite(val_yp) and 30.0 <= val_yp <= 300.0
    assert np.isfinite(val_ut) and abs(val_ut - utau_fb) / utau_fb < 0.02
    assert np.isnan(sol.point_eval("spf.yPlus", 0, [[0.35, 0.5 * H]])[0])

    # Wall average via integrate() and via Definitions > Component Couplings Average (aveop1)
    yp_avg = sol.integrate("spf.yPlus", 0, "boundary", walls, average=True)
    assert np.isfinite(yp_avg) and 30.0 <= yp_avg <= 300.0
    ave = m.create("cpl.average", m.component.child("definitions"), level="boundary", opname="ave_wall")
    ave.selection.all = False
    ave.selection.entities = list(walls)
    bind_results(m, sol, geo)
    yp_op = float(sol.evaluate("ave_wall(spf.yPlus)", 0)[0])
    assert abs(yp_op - yp_avg) < 1e-10 * abs(yp_avg)

    # Export: CSV and VTU both carry the derived turbulence results
    csv_path = os.path.join(tmp, "turb.csv")
    np.savetxt(csv_path, np.column_stack([nodes[:, 0], nodes[:, 1], muT, nuT, yp, utau]),
               delimiter=",", header="x,y,spf.muT,spf.nuT,spf.yPlus,spf.u_tau", comments="% ")
    assert os.path.getsize(csv_path) > 0
    vtu_path = os.path.join(tmp, "turb_export.vtu")
    sol.export_vtu(vtu_path, 0)
    grid = pv.read(vtu_path)
    pkeys = {k.lower() for k in grid.point_data.keys()}
    for name in ("turbulent viscosity", "turbulent dynamic viscosity", "wall yplus", "friction velocity"):
        assert name in pkeys, (name, pkeys)

    # Valid wall y+ in [30, 300]: no y+ warning emitted
    assert not any(k == "warning" and "y+" in str(p) for k, p in events), events
    assert not any("y+" in w or "thick" in w or "not reliable" in w for w in (sol.meta.get("warnings") or []))
    assert sol.turbulence_reset_share == 0.0

    # Too-small delta_w -> y+ < 30 -> warning in Messages with share and Wall distance advice
    for bad_dw, expect_phrase in (("2e-5", "below 30"), ("1.5e-3", "above 300")):
        m2 = B.new_model("2D", ["spf"], "stationary")
        _g2, ph2, *_ = _developed_quad_channel(m2, U0="10", delta_w=bad_dw, ny=12, nx=40)
        ph2.props["turb_iters"] = "120"
        st2 = m2.studies()[0]
        st2.props["nonconv"] = "keep"
        ev2 = []
        f2 = StudyRunner(m2, st2, tempfile.mkdtemp(prefix="es_turb_yp_"), elmer,
                         on_event=lambda k, p: ev2.append((k, p))).run()
        sol2 = Solution(f2[-1])
        warns = [str(p) for k, p in ev2 if k == "warning" and "y+" in str(p)]
        assert warns, (bad_dw, ev2)
        assert expect_phrase in warns[0] and "%" in warns[0] and "Wall distance" in warns[0], warns[0]
        assert any(expect_phrase in w for w in (sol2.meta.get("warnings") or []))


def test_turbulent_channel_solve(elmer, ke_channel_converges):
    """End-to-end stationary k-epsilon channel: Elmer accepts the turbulent SIF,
    the segregated run converges to its coupling tolerance (StudyRunner.run()
    raises StudyNotConverged otherwise, so reaching here means converged), and
    turbulence results (k, epsilon, muT, nuT, y+, u_tau) are verified including
    force balance, plotting, point evaluation, wall averaging, export and y+ warnings.

    Gated on ke_channel_converges: skips only on Elmer devel builds that carry
    upstream 5c6a1c29f (see _ke_floor_regression); fails anywhere else."""
    _skip_unless_ke_converges(ke_channel_converges, elmer)
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    tmp = tempfile.mkdtemp(prefix="es_turb_")
    folders = _run_study(m, elmer, tmp)
    sol = Solution(folders[-1])
    bind_results(m, sol, geo)
    vel = np.asarray(sol.evaluate("spf.U", 0), dtype=float)
    assert float(np.nanmax(np.abs(vel))) > 0.0, "turbulent channel produced no flow"
    k = np.asarray(sol.evaluate("spf.k", 0), dtype=float)
    ep = np.asarray(sol.evaluate("spf.ep", 0), dtype=float)
    assert np.all(np.isfinite(k)) and float(np.nanmax(np.abs(k))) > 0.0
    assert np.all(np.isfinite(ep)) and float(np.nanmax(np.abs(ep))) > 0.0
    _check_turbulent_results_force_balance_and_warnings(elmer)
    _check_wall_law_below_yplus_10(elmer)
    _check_field_dependent_density_and_reopen(elmer)
    _check_export_vtu_other_physics(elmer)
    _check_channel_friction_and_shear(elmer, "k_epsilon", re_b=40000.0)
    _check_channel_friction_and_shear(elmer, "k_omega_sst", re_b=200000.0)
    _check_inlet_flux_orientation_and_corners(elmer)
    _check_backward_facing_step_reattachment(elmer)


def _coupling_tols(sif):
    return re.findall(r"Steady State Convergence Tolerance = Real (\S+)", sif.text)


def test_turbulent_study_default_coupling_tolerance_is_relaxed_with_a_warning():
    """The study template's 1e-6 is unreachable for k-epsilon (the channel stalls near 1e-4 and spends
    the whole 2500-iteration budget), 1e-5 converges: a default turbulent study gets 1e-5 and says so."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    assert step.props["coupling_tol"] == "1e-6"          # the untouched study default
    sif = build_sif(m, st, step, geo, 1)
    assert set(_coupling_tols(sif)) == {"1e-05"}
    assert any("Coupling tolerance 1e-06 raised to 1e-05" in w for w in sif.meta["warnings"])


def test_turbulent_study_keeps_a_looser_coupling_tolerance():
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    step.props["coupling_tol"] = "1e-4"
    sif = build_sif(m, st, step, geo, 1)
    assert set(_coupling_tols(sif)) == {"0.0001"}
    assert not any("Coupling tolerance" in w for w in sif.meta["warnings"])


def test_laminar_coupled_study_keeps_the_default_coupling_tolerance():
    m = B.new_model("2D", ["spf", "ht"], "stationary")
    geo, ph = _channel(m, "laminar")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1)
    assert set(_coupling_tols(sif)) == {"1e-06"}
    assert not any("Coupling tolerance" in w for w in sif.meta["warnings"])


def test_ke_stabilization_keyword_selects_plain_galerkin_on_elmer_9():
    """KESolver (Elmer 9.0) tests the string 'bubbles' only and enables bubbles when the keyword is absent;
    Bubbles diverged (NaN) on the channel, so the SIF must carry a different string."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    st = m.studies()[0]
    sif = build_sif(m, st, B.study_steps(st)[0], geo, 1).text
    assert re.search(r'Stabilization Method = String "?Stabilized"?', sif)
    assert "bubbles" not in sif.lower().replace("bubbles in global", "")


def test_turb_relax_default_emits_verified_value():
    """With turb_relax unset, the SIF carries the verified-converging default
    (0.25), not the old 0.75."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1).text
    assert re.findall(r"Nonlinear System Relaxation Factor = Real (\S+)", sif) == ["0.25", "0.25"]
    # Picard to the end: Elmer would keep Newton on between the coupling iterations
    assert [float(v) for v in re.findall(r"Newton After Tolerance = Real (\S+)", sif)] == [0.0, 0.0]


@pytest.mark.parametrize("turb_relax", ["0.25", "0.5", "0.9"])
def test_turb_relax_drives_sif(turb_relax):
    """Changing turb_relax changes the under-relaxation emitted for BOTH the
    turbulence (KESolver) and the flow (FlowSolve) segregated solvers.

    Structural guard: on the unfixed code this test FAILS because relax=0.75
    was hardcoded in _spf_solvers and the declared turb_relax Prop was never
    read. After the fix the Prop drives both solvers, so changing it changes
    the emitted relaxation."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="10")
    ph.props["turb_relax"] = turb_relax
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1).text
    assert sif.count(f"Nonlinear System Relaxation Factor = Real {turb_relax}") >= 2


def test_turbulence_model_feeds_momentum_negative_control():
    """Negative control: on identical channel geometry and Re, the only
    difference between the two builds is the turbulence model. Therefore the
    presence of "Viscosity Model = String ke" in the material -- which
    FlowSolve reads to build the turbulent viscosity of the momentum equation
    -- must be caused by the turbulence model alone. If turbulence did not
    feed momentum, the material would not carry Viscosity Model = ke and this
    test must fail."""
    sifs = {}
    for turbulence_model in ("k_epsilon", "laminar"):
        m = B.new_model("2D", ["spf"], "stationary")
        geo, ph = _channel(m, turbulence_model, U0="10")
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        sifs[turbulence_model] = build_sif(m, st, step, geo, 1).text
    turbulent = sifs["k_epsilon"]
    laminar = sifs["laminar"]
    assert 'Viscosity Model = String "ke"' in turbulent
    assert "KE Cmu = Real 0.09" in turbulent
    assert "Viscosity Model" not in laminar
    assert "KE " not in laminar


def _log_law_error(sol, H, Lc, rho, mu, delta_w=2e-4):
    """Max relative deviation of the mean velocity from the log law,
    u+ = (1/kappa) ln y+ + B, evaluated in the log region away from inlet/outlet.
    Uses the local wall friction velocity spf.u_tau (since Lc = 10 H is still
    developing so -dp/dx includes convective acceleration) and physical wall
    distance y + delta_w. Returns None when the mesh cannot host the check."""
    arrays = sol.arrays(0)
    if "velocity" not in arrays or "pressure" not in arrays:
        return None
    nodes = sol.topo.nodes
    x, y = nodes[:, 0], nodes[:, 1]
    u = np.asarray(arrays["velocity"])[:, 0]
    mid = (x > 0.35 * Lc) & (x < 0.65 * Lc)
    if mid.sum() < 10:
        return None
    walls = [int(b) for b in (sol.meta.get("turbulence") or {}).get("walls", {}).keys()]
    wmask = sol._node_mask("boundary", walls) if walls else None
    if wmask is None or not np.any(wmask & mid):
        return None
    u_tau = float(np.mean(sol.evaluate("spf.u_tau", 0)[wmask & mid]))
    if not np.isfinite(u_tau) or u_tau <= 0.0:
        return None
    ydist = np.minimum(y, H - y) + delta_w
    yp = rho * u_tau * ydist / mu
    up = np.abs(u) / u_tau
    # log region: lower half only (avoid the centerline wake), middle of the
    # channel (away from inlet/outlet disturbances), y+ in the log band
    logregion = (yp > 30) & (yp < 700) & (y < 0.5 * H) & mid & (up > 1.0)
    if logregion.sum() < 3:
        return None
    kappa, B_ = 0.41, 5.2
    up_log = np.log(yp[logregion]) / kappa + B_
    rel = np.abs(up[logregion] - up_log) / np.maximum(up_log, 1.0)
    return float(np.max(rel)), int(logregion.sum())


def _material(m):
    return m.component.child("materials").children[0]


def test_turbulent_channel_log_law(elmer, ke_channel_converges):
    """Verification: the velocity of a turbulent channel follows the log law.

    With Boundary Layers on the walls the error is 7.0 % (Elmer 9.0 and 26.2.1; 5.7 to 7.0 % for elements of 1.2, 0.9
    and 0.6 mm), with 0.1 % of the nodes reset by Elmer.  Free triangles alone gave 10.6 % with 9 % of the nodes reset,
    and 15.6 % with 63 % reset on the coarse mesh: that run converges too, and only the warning tells it from a good one.
    A Cmu = 0.18 mutation does not worsen the fit; KE Cmu = 0.09 is asserted in test_turbulence_sif_emits_k_epsilon.

    Gated on ke_channel_converges (see test_turbulent_channel_solve)."""
    _skip_unless_ke_converges(ke_channel_converges, elmer)
    for hmax, layers in (("6e-4", 3), ("1.2e-3", 0)):
        m = B.new_model("2D", ["spf"], "stationary")
        geo, ph = _channel(m, "k_epsilon", U0="10", hmax=hmax, layers=layers)
        values = _material(m).props["values"]
        folders = _run_study(m, elmer, tempfile.mkdtemp(prefix="es_turb_"))
        sol = bind_results(m, Solution(folders[-1]), geo)
        sol.arrays(0)
        share = sol.turbulence_reset_share
        warned = [w for w in sol.meta["warnings"] if "not reliable on this mesh" in w]
        assert bool(warned) == (share >= 0.01), (hmax, layers, share, warned)
        if layers:
            err, n = _log_law_error(sol, 0.01, 0.1, float(values["rho"]), float(values["mu"]))
            assert share < 0.01, share
            assert err < 0.10, f"log-law error {err:.3g} ({n} points)"


def test_turbulence_results_require_turbulence_interface(elmer):
    """Negative control: a laminar run has no turbulence solver, so none of the
    turbulence results (k, ep, om, muT, nuT, yPlus, u_tau) are offered or evaluable."""
    from elmerstudio.core import units
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "laminar", U0="0.1")
    tmp = tempfile.mkdtemp(prefix="es_turb_")
    folders = _run_study(m, elmer, tmp)
    sol = Solution(folders[-1])
    arrays = sol.arrays(0)
    assert "kinetic energy" not in arrays and "kinetic dissipation" not in arrays
    avail = {a for a, *_ in sol.available()}
    for name in ("spf.k", "spf.ep", "spf.om", "spf.muT", "spf.nuT", "spf.yPlus", "spf.u_tau"):
        assert name not in avail, name
        with pytest.raises(units.ExprError):
            sol.evaluate(name, 0)


def _synthetic_solution(tmp_path, arrays: dict, meta: dict, xs=(0.0, 0.25, 1.0), ys=(0.0, 0.1)):
    """Write a small 2D quad Solution folder (2 cells x 1 cell) without running any external solver."""
    import os
    from elmerstudio.core.meshing import MeshResult
    from elmerstudio.core.results import Topology, topology_to_npz, write_solution_meta
    nodes = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=float)
    nx = len(xs)
    quads = np.array([[i, i + 1, nx + i + 1, nx + i] for i in range(nx - 1)], dtype=np.int64)
    wall_edges = np.array([[i, i + 1] for i in range(nx - 1)], dtype=np.int64)
    top_edges = np.array([[nx + i, nx + i + 1] for i in range(nx - 1)], dtype=np.int64)
    mesh = MeshResult(2, "m", 1.0, nodes, bulk={1: [(3, quads)]},
                      bnd={1: [(1, wall_edges)], 2: [(1, top_edges)]}, order=1)
    folder = str(tmp_path)
    os.makedirs(os.path.join(folder, "results"), exist_ok=True)
    topology_to_npz(mesh, os.path.join(folder, "mesh.npz"))
    g = Topology(mesh_result=mesh).bulk_grid()
    for k, v in arrays.items():
        g.point_data[k] = np.asarray(v, float)
    g.save(os.path.join(folder, "results", "case_t0001.vtu"), binary=True)
    full_meta = {"kind": "study.stationary", "physics": ["spf"], "axi": False, "status": "converged", **meta}
    write_solution_meta(folder, full_meta)
    return Solution(folder)


def test_k_omega_solution_exposes_om_and_never_ep(tmp_path):
    """Elmer's SSTKomega stores omega in 'Kinetic Dissipation': Studio must expose spf.om (1/s)
    and must NOT offer spf.ep (m^2/s^3) under a wrong name and unit."""
    import pyvista as pv
    from elmerstudio.core import units
    n = 6
    om_vals = np.linspace(100.0, 200.0, n)
    sol = _synthetic_solution(
        tmp_path,
        {"velocity": np.zeros((n, 3)), "pressure": np.zeros(n),
         "kinetic energy": np.full(n, 0.25), "kinetic dissipation": om_vals},
        {"turbulence": {"model": "k_omega_sst", "backend": "elmer", "cmu": 0.09,
                        "domains": {"1": {"rho": 1000.0, "mu": 1e-3, "cmu": 0.09}}, "walls": {"1": 1e-4}}},
    )
    avail = {a: u for a, _l, u, _k in sol.available()}
    assert avail["spf.om"] == "1/s"
    assert "spf.ep" not in avail
    assert np.allclose(sol.evaluate("spf.om", 0), om_vals)
    with pytest.raises(units.ExprError):
        sol.evaluate("spf.ep", 0)
    out_vtu = str(tmp_path / "out.vtu")
    sol.export_vtu(out_vtu, 0)
    exported = {k.lower() for k in pv.read(out_vtu).point_data.keys()}
    assert "specific dissipation" in exported and "kinetic dissipation" not in exported


def test_elmer_turbulent_viscosity_uses_runs_cmu_constant(tmp_path):
    """spf.nuT = Cmu * k^2 / epsilon must use the Cmu constant that the run actually used, not a hardcoded 0.09."""
    n = 6
    k = np.full(n, 0.4)
    ep = np.full(n, 8.0)
    cmu_custom = 0.15
    rho = 1200.0
    sol = _synthetic_solution(
        tmp_path,
        {"velocity": np.zeros((n, 3)), "pressure": np.zeros(n),
         "kinetic energy": k, "kinetic dissipation": ep},
        {"turbulence": {"model": "k_epsilon", "backend": "elmer", "cmu": cmu_custom,
                        "domains": {"1": {"rho": rho, "mu": 1e-3, "cmu": cmu_custom}}, "walls": {"1": 2e-4}}},
    )
    nuT = sol.evaluate("spf.nuT", 0)
    muT = sol.evaluate("spf.muT", 0)
    assert np.allclose(nuT, cmu_custom * k ** 2 / ep, rtol=1e-12)
    assert not np.allclose(nuT, 0.09 * k ** 2 / ep, rtol=1e-2)
    assert np.allclose(muT, rho * nuT, rtol=1e-12)


def test_yplus_warning_reports_weighted_wall_share_and_backend_advice(tmp_path):
    """Wall y+ warnings weight by wall length/area (not node count) and give backend-specific advice."""
    from elmerstudio.core.results import turbulence_yplus_stats, turbulence_yplus_warning
    # Two wall edges along y=0: [0, 0.25] (length 0.25 -> 25%) and [0.25, 1.0] (length 0.75 -> 75%)
    # Nodes 0,1,2 are on wall bnd 1; nodes 3,4,5 are on bnd 2 (NaN)
    yp = np.array([10.0, 20.0, 80.0, np.nan, np.nan, np.nan])   # edge0 mean=15 (<30), edge1 mean=50 (in [30,300])
    sol_elmer = _synthetic_solution(tmp_path / "elmer", {"wall yplus": yp},
                                    {"turbulence": {"model": "k_epsilon", "backend": "elmer"}})
    st = turbulence_yplus_stats(sol_elmer, 0)
    assert st is not None and abs(st["low_share"] - 0.25) < 1e-12 and st["high_share"] == 0.0
    w_elmer = turbulence_yplus_warning(sol_elmer, 0)
    assert w_elmer is not None and "25.0%" in w_elmer and "below 30" in w_elmer and "Wall distance" in w_elmer

    # OpenFOAM backend with y+ > 300 on 75% of wall
    yp_hi = np.array([60.0, 100.0, 600.0, np.nan, np.nan, np.nan])   # edge0 mean=80, edge1 mean=350 (>300)
    sol_foam = _synthetic_solution(
        tmp_path / "foam", {"wall yplus": yp_hi},
        {"backend": "openfoam", "turbulence": {"model": "k_omega_sst", "backend": "openfoam"}},
    )
    w_foam = turbulence_yplus_warning(sol_foam, 0)
    assert w_foam is not None and "75.0%" in w_foam and "above 300" in w_foam and "refine the near-wall mesh" in w_foam

    # All wall elements in [30, 300]: no warning
    yp_ok = np.array([50.0, 80.0, 120.0, np.nan, np.nan, np.nan])
    sol_ok = _synthetic_solution(tmp_path / "ok", {"wall yplus": yp_ok},
                                 {"turbulence": {"model": "k_epsilon", "backend": "elmer"}})
    assert turbulence_yplus_warning(sol_ok, 0) is None

    # Tiny corner share (1.5% of wall, matching ordinary channel inlet corners) does not spam a warning
    from elmerstudio.core.meshing import MeshResult
    from elmerstudio.core.results import Topology, topology_to_npz, write_solution_meta
    import os
    nodes_c = np.array([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0], [1.0, 0.0, 0.0],
                        [0.0, 0.1, 0.0], [0.015, 0.1, 0.0], [1.0, 0.1, 0.0]])
    mesh_c = MeshResult(sdim=2, unit="m", scale=1.0, nodes=nodes_c,
                        bulk={1: [(3, np.array([[0, 1, 4, 3], [1, 2, 5, 4]], np.int64))]},
                        bnd={1: [(1, np.array([[0, 1], [1, 2]], np.int64))],
                             2: [(1, np.array([[3, 4], [4, 5]], np.int64))]}, order=1)
    fc = str(tmp_path / "corner")
    os.makedirs(os.path.join(fc, "results"), exist_ok=True)
    topology_to_npz(mesh_c, os.path.join(fc, "mesh.npz"))
    gc = Topology(mesh_result=mesh_c).bulk_grid()
    gc.point_data["wall yplus"] = np.array([20.0, 24.0, 80.0, np.nan, np.nan, np.nan])
    gc.save(os.path.join(fc, "results", "case_t0001.vtu"), binary=True)
    write_solution_meta(fc, {"kind": "study.stationary", "physics": ["spf"], "axi": False, "status": "converged",
                             "turbulence": {"model": "k_epsilon", "backend": "elmer"}})
    sol_c = Solution(fc)
    st_c = turbulence_yplus_stats(sol_c, 0)
    assert st_c is not None and abs(st_c["low_share"] - 0.015) < 1e-12
    assert turbulence_yplus_warning(sol_c, 0) is None


def _reichardt_utau(u_tan: float, delta_w: float, nu: float) -> float:
    """Solve Elmer's WALL_LAW (Reichardt, Walls.F90) for u_tau from tangential wall velocity."""
    u = abs(float(u_tan))
    if u <= 0.0 or delta_w <= 0.0 or nu <= 0.0:
        return 0.0

    def f(ut: float) -> float:
        yp = ut * delta_w / nu
        up = (1.0 / 0.41) * math.log(1.0 + 0.4 * yp) + 7.8 * (
            1.0 - math.exp(-yp / 11.0) - (yp / 11.0) * math.exp(-0.33 * yp)
        )
        return ut * up - u

    lo, hi = 0.0, max(math.sqrt(nu * u / delta_w), 0.1 * u, 1e-6)
    while f(hi) < 0.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _check_wall_law_below_yplus_10(elmer):
    """Converged Elmer channel with y+ < 10: Studio u_tau and y+ must match Reichardt's law (WALL_LAW)
    within 1%, accounting for KEWALL's alpha = min(1, y+/10) damping factor."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph, walls, _H, Lc = _developed_quad_channel(m, U0="10", delta_w="2e-4", ny=16, nx=40, Lc=0.3)
    mat = _material(m)
    mat.props["values"]["mu"] = "2e-2"
    rho = float(mat.props["values"]["rho"])
    mu = 2e-2
    nu = mu / rho
    dw = 2e-4
    ph.props["turb_iters"] = "500"
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_turb_yp10_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    assert sol.meta.get("status") == "converged"
    nodes = sol.topo.nodes * sol.scale
    x = nodes[:, 0]
    mid = (x > 0.6 * Lc) & (x < 0.9 * Lc)
    wmask = sol._node_mask("boundary", walls)
    dev = np.where(wmask & mid)[0]
    u, v = sol.evaluate("spf.u", 0), sol.evaluate("spf.v", 0)
    ut_studio = float(np.mean(sol.evaluate("spf.u_tau", 0)[dev]))
    yp_studio = float(np.mean(sol.evaluate("spf.yPlus", 0)[dev]))
    ut_reich = float(np.mean([_reichardt_utau(math.hypot(u[j], v[j]), dw, nu) for j in dev]))
    yp_reich = ut_reich * dw / nu
    assert yp_reich < 10.0, yp_reich
    assert abs(ut_studio - ut_reich) / ut_reich < 0.01, (ut_studio, ut_reich)
    assert abs(yp_studio - yp_reich) / yp_reich < 0.01, (yp_studio, yp_reich)


def _check_field_dependent_density_and_reopen(elmer):
    """Density expression 1000*(1+1e-9*p) accepted by sif.py must solve without crashing in post-processing,
    yield exact rho(p)*nuT at every node, and still open cleanly after saving/reopening."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph, walls, _H, _Lc = _developed_quad_channel(m, U0="10", delta_w="2e-4", ny=10, nx=20, Lc=0.1)
    mat = _material(m)
    mat.props["values"]["rho"] = "1000*(1+1e-9*p)"
    ph.props["turb_iters"] = "120"
    st = m.studies()[0]
    st.props["nonconv"] = "keep"
    tmp = tempfile.mkdtemp(prefix="es_turb_rhop_")
    folders = StudyRunner(m, st, tmp, elmer).run()
    folder = folders[-1]
    sol = bind_results(m, Solution(folder), geo)
    avail = {a for a, *_ in sol.available()}
    for name in ("p", "spf.U", "spf.k", "spf.ep", "spf.nuT", "spf.muT", "spf.yPlus", "spf.u_tau"):
        assert name in avail, (name, avail)
    p = sol.evaluate("p", 0)
    nuT = sol.evaluate("spf.nuT", 0)
    muT = sol.evaluate("spf.muT", 0)
    assert np.all(np.isfinite(muT)) and np.allclose(muT, 1000.0 * (1.0 + 1e-9 * p) * nuT, rtol=1e-10)
    # Close and reopen from disk without bind_results
    del sol
    sol2 = Solution(folder)
    assert np.allclose(sol2.evaluate("spf.muT", 0), muT, rtol=1e-12)
    wmask = sol2._node_mask("boundary", walls)
    assert np.all(np.isfinite(sol2.evaluate("spf.yPlus", 0)[wmask]))


def _check_export_vtu_other_physics(elmer):
    """Non-turbulent physics (electrostatics and eigenfrequency) keep a byte-exact VTU copy when converged
    and gain zero extra point_data arrays."""
    import os
    import pyvista as pv

    # 1. Electrostatics (quadratic elements, where arrays() computes _field_of_potential)
    m_es = B.new_model("2D", ["es"], "stationary")
    m_es.create("geom.rectangle", m_es.component.child("geometry"), index=0, w="1", h="1")
    B.add_material(m_es, "Air", all_domains=True)
    geo_es = build_geometry(m_es, display=False)
    ph_es = m_es.component.child("physics.es")
    B.add_feature(m_es, ph_es, "es.pot", geo_es.select("boundary", xmax=0), V0="10")
    B.add_feature(m_es, ph_es, "es.ground", geo_es.select("boundary", xmin=1))
    tmp_es = tempfile.mkdtemp(prefix="es_vtu_es_")
    f_es = StudyRunner(m_es, m_es.studies()[0], tmp_es, elmer).run()
    sol_es = Solution(f_es[-1])
    out_es = os.path.join(tmp_es, "exported_es.vtu")
    sol_es.export_vtu(out_es, 0)
    src_es = sol_es.frames[0].file
    assert open(out_es, "rb").read() == open(src_es, "rb").read()
    g_orig, g_exp = pv.read(src_es), pv.read(out_es)
    assert list(g_exp.point_data.keys()) == list(g_orig.point_data.keys())
    for k in g_orig.point_data.keys():
        assert np.allclose(g_exp.point_data[k], g_orig.point_data[k], equal_nan=True)
    # Non-converged non-turbulent run adds SolutionStatus field_data only (zero extra point_data arrays)
    sol_es.meta["status"] = "not converged"
    out_es_nc = os.path.join(tmp_es, "exported_es_nc.vtu")
    sol_es.export_vtu(out_es_nc, 0)
    g_nc = pv.read(out_es_nc)
    assert list(g_nc.point_data.keys()) == list(g_orig.point_data.keys())
    assert "SolutionStatus" in g_nc.field_data

    # 2. Eigenfrequency (where arrays() strips eigenmode suffix)
    m_eig = B.new_model("2D", ["solid"], "eigen")
    m_eig.create("geom.rectangle", m_eig.component.child("geometry"), index=0, w="0.2", h="0.02")
    B.add_material(m_eig, "Structural steel", all_domains=True)
    geo_eig = build_geometry(m_eig, display=False)
    ph_s = m_eig.component.child("physics.solid")
    B.add_feature(m_eig, ph_s, "solid.fixed", geo_eig.select("boundary", xmax=0))
    st_eig = m_eig.studies()[0]
    B.study_steps(st_eig)[0].props["neig"] = "2"
    tmp_eig = tempfile.mkdtemp(prefix="es_vtu_eig_")
    f_eig = StudyRunner(m_eig, st_eig, tmp_eig, elmer).run()
    sol_eig = Solution(f_eig[-1])
    out_eig = os.path.join(tmp_eig, "exported_eig.vtu")
    sol_eig.export_vtu(out_eig, 0)
    src_eig = sol_eig.frames[0].file
    assert open(out_eig, "rb").read() == open(src_eig, "rb").read()
    g_eo, g_ee = pv.read(src_eig), pv.read(out_eig)
    assert list(g_ee.point_data.keys()) == list(g_eo.point_data.keys())


def test_elmer_wall_law_k_inversion_branches_and_fixed_cmu(tmp_path):
    """KEWALL uses fixed CMYY = 0.09 (ignoring KE Cmu) and alpha = min(1, y+/10).
    Only spf.nuT uses the run's KE Cmu; spf.u_tau and spf.yPlus invert KEWALL across y+ < 10 and y+ >= 10."""
    rho, mu, dw = 1000.0, 1e-3, 1e-4
    c_wall = 0.09
    cmu_run = 0.15
    # Wall nodes 0, 1, 2 at y+ = 2.5 (below 10), y+ = 10.0 (branch join), y+ = 60.0 (above 10)
    yp_true = np.array([2.5, 10.0, 60.0])
    ut_true = yp_true * mu / (rho * dw)
    alpha = np.minimum(1.0, yp_true / 10.0)
    k_wall = (ut_true ** 2 / math.sqrt(c_wall)) * alpha
    k_all = np.concatenate([k_wall, np.full(3, 0.25)])
    ep_all = np.full(6, 5.0)
    sol = _synthetic_solution(
        tmp_path,
        {"velocity": np.zeros((6, 3)), "pressure": np.zeros(6),
         "kinetic energy": k_all, "kinetic dissipation": ep_all},
        {"turbulence": {"model": "k_epsilon", "backend": "elmer", "cmu": cmu_run,
                        "domains": {"1": {"rho": rho, "mu": mu, "cmu": cmu_run}}, "walls": {"1": dw}}},
    )
    nuT = sol.evaluate("spf.nuT", 0)
    assert np.allclose(nuT, cmu_run * k_all ** 2 / ep_all, rtol=1e-12)
    ut = sol.evaluate("spf.u_tau", 0)[:3]
    yp = sol.evaluate("spf.yPlus", 0)[:3]
    assert np.allclose(ut, ut_true, rtol=1e-12), (ut, ut_true)
    assert np.allclose(yp, yp_true, rtol=1e-12), (yp, yp_true)


def test_turbulence_property_expressions_and_fault_tolerance(tmp_path):
    """Field/time-dependent rho, mu, delta_w expressions evaluate cleanly; an un-evaluable property never breaks
    the solution or hides other fields, omits only dependent quantities, and records one warning with reason."""
    from elmerstudio.core import units
    from elmerstudio.core.results import turbulence_yplus_warning

    n = 6
    p_arr = np.linspace(0.0, 1e6, n)
    T_arr = np.linspace(300.0, 350.0, n)
    k_arr = np.full(n, 0.25)
    ep_arr = np.full(n, 5.0)
    # 1. Field- and time-dependent expressions (p, T, t)
    sol_ok = _synthetic_solution(
        tmp_path / "expr",
        {"velocity": np.zeros((n, 3)), "pressure": p_arr, "temperature": T_arr,
         "kinetic energy": k_arr, "kinetic dissipation": ep_arr},
        {"kind": "study.time", "times": [2.5],
         "turbulence": {"model": "k_epsilon", "backend": "elmer", "cmu": 0.09,
                        "domains": {"1": {"rho": "1000*(1+1e-9*p) + 0*T + 0*t",
                                          "mu": "1e-3*(1 + 0.001*(T-300))", "cmu": 0.09}},
                        "walls": {"1": "2e-4*(1 + 0.1*t)"}}},
    )
    rho_exp = 1000.0 * (1.0 + 1e-9 * p_arr)
    assert np.allclose(sol_ok.evaluate("spf.muT", 0), rho_exp * sol_ok.evaluate("spf.nuT", 0), rtol=1e-12)
    assert np.all(np.isfinite(sol_ok.evaluate("spf.yPlus", 0)[:3]))

    # 2. Un-evaluable density expression: solution stays open, p and spf.nuT work, spf.muT/yPlus omitted, 1 warning
    sol_bad = _synthetic_solution(
        tmp_path / "bad_rho",
        {"velocity": np.zeros((n, 3)), "pressure": p_arr,
         "kinetic energy": k_arr, "kinetic dissipation": ep_arr},
        {"turbulence": {"model": "k_epsilon", "backend": "elmer", "cmu": 0.09,
                        "domains": {"1": {"rho": "1000 + mystery_var", "mu": 1e-3, "cmu": 0.09}},
                        "walls": {"1": 2e-4}}},
    )
    assert np.allclose(sol_bad.evaluate("p", 0), p_arr)
    assert np.all(np.isfinite(sol_bad.evaluate("spf.nuT", 0)))
    avail = {a for a, *_ in sol_bad.available()}
    assert "spf.nuT" in avail
    assert "spf.muT" not in avail and "spf.yPlus" not in avail and "spf.u_tau" not in avail
    with pytest.raises(units.ExprError):
        sol_bad.evaluate("spf.muT", 0)
    assert len(sol_bad.turbulence_warnings) == 1
    assert "rho" in sol_bad.turbulence_warnings[0] and "mystery_var" in sol_bad.turbulence_warnings[0]
    assert turbulence_yplus_warning(sol_bad, 0) is None
    # Reopen from disk and verify StudyRunner._emit_turbulence_warnings keeps the solution and emits the warning
    sol_re = Solution(str(tmp_path / "bad_rho"))
    assert np.allclose(sol_re.evaluate("p", 0), p_arr)
    assert len(sol_re.turbulence_warnings) == 1
    ev: list = []
    meta_w = dict(sol_re.meta, warnings=[])
    runner_stub = StudyRunner.__new__(StudyRunner)
    runner_stub.emit = lambda k, p: ev.append((k, p))
    runner_stub._emit_turbulence_warnings(str(tmp_path / "bad_rho"), meta_w)
    assert len(meta_w["warnings"]) == 1 and "mystery_var" in meta_w["warnings"][0]
    assert any(k == "warning" and "mystery_var" in str(p) for k, p in ev)


def test_3d_wall_yplus_utau_face_point_eval_and_warning_share(tmp_path):
    """3D mesh with given k on two wall faces of different areas (0.25 and 0.75 m^2): verifies 3D u_tau and y+
    (both branches of KEWALL), point_eval in the middle of a 3D wall face, interior NaN, wall average and warning."""
    import os
    from elmerstudio.core.meshing import MeshResult
    from elmerstudio.core.results import (Topology, topology_to_npz, turbulence_yplus_stats,
                                          turbulence_yplus_warning, write_solution_meta)

    # Two hexahedra side by side along x: [0, 0.25] x [0, 0.5] x [0, 1] and [0.25, 1.0] x [0, 0.5] x [0, 1]
    # Bottom wall (y=0) split into two separate wall boundaries:
    #   bnd 1: x in [0, 0.25], z in [0, 1] -> area = 0.25 m^2 (25%), y+ = 4.0 (< 10 branch)
    #   bnd 2: x in [0.25, 1.0], z in [0, 1] -> area = 0.75 m^2 (75%), y+ = 80.0 (>= 10 branch)
    # Separate node sets per hex (or shared seam? Separate boundary faces with uniform k per face by giving
    # two disconnected hexes in one domain so each wall face has exact constant y+)
    pts = np.array([
        # Hex 1: x in [0, 0.25], y in [0, 0.5], z in [0, 1]
        [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, 0.0, 1.0], [0.0, 0.0, 1.0],
        [0.0, 0.5, 0.0], [0.25, 0.5, 0.0], [0.25, 0.5, 1.0], [0.0, 0.5, 1.0],
        # Hex 2: x in [0.3, 1.05] (length 0.75), y in [0, 0.5], z in [0, 1]
        [0.3, 0.0, 0.0], [1.05, 0.0, 0.0], [1.05, 0.0, 1.0], [0.3, 0.0, 1.0],
        [0.3, 0.5, 0.0], [1.05, 0.5, 0.0], [1.05, 0.5, 1.0], [0.3, 0.5, 1.0],
    ], dtype=float)
    hexes = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.int64)
    w1_face = np.array([[0, 1, 2, 3]], dtype=np.int64)
    w2_face = np.array([[8, 9, 10, 11]], dtype=np.int64)
    mesh = MeshResult(sdim=3, unit="m", scale=1.0, nodes=pts,
                      bulk={1: [(5, hexes)]}, bnd={1: [(3, w1_face)], 2: [(3, w2_face)]}, order=1)
    rho, mu, dw = 1000.0, 1e-3, 1e-4
    ut1, ut2 = 4.0 * mu / (rho * dw), 80.0 * mu / (rho * dw)
    k1 = (ut1 ** 2 / math.sqrt(0.09)) * (4.0 / 10.0)
    k2 = ut2 ** 2 / math.sqrt(0.09)
    k_arr = np.full(len(pts), 0.1)
    k_arr[0:4] = k1
    k_arr[8:12] = k2
    folder = str(tmp_path / "case3d")
    os.makedirs(os.path.join(folder, "results"), exist_ok=True)
    topology_to_npz(mesh, os.path.join(folder, "mesh.npz"))
    g = Topology(mesh_result=mesh).bulk_grid()
    g.point_data["velocity"] = np.zeros((len(pts), 3))
    g.point_data["pressure"] = np.zeros(len(pts))
    g.point_data["kinetic energy"] = k_arr
    g.point_data["kinetic dissipation"] = np.full(len(pts), 1.0)
    g.save(os.path.join(folder, "results", "case_t0001.vtu"), binary=True)
    write_solution_meta(folder, {
        "kind": "study.stationary", "physics": ["spf"], "axi": False, "status": "converged",
        "turbulence": {"model": "k_epsilon", "backend": "elmer", "cmu": 0.09,
                       "domains": {"1": {"rho": rho, "mu": mu, "cmu": 0.09}},
                       "walls": {"1": dw, "2": dw}},
    })
    sol = Solution(folder)
    # Middle of 3D wall face 1 (y+ = 4) and face 2 (y+ = 80), and interior point (NaN)
    yp_mid1 = sol.point_eval("spf.yPlus", 0, [[0.125, 0.0, 0.5]])[0]
    ut_mid1 = sol.point_eval("spf.u_tau", 0, [[0.125, 0.0, 0.5]])[0]
    yp_mid2 = sol.point_eval("spf.yPlus", 0, [[0.675, 0.0, 0.5]])[0]
    ut_mid2 = sol.point_eval("spf.u_tau", 0, [[0.675, 0.0, 0.5]])[0]
    assert abs(yp_mid1 - 4.0) < 1e-10 and abs(ut_mid1 - ut1) < 1e-10
    assert abs(yp_mid2 - 80.0) < 1e-10 and abs(ut_mid2 - ut2) < 1e-10
    assert np.isnan(sol.point_eval("spf.yPlus", 0, [[0.125, 0.25, 0.5]])[0])
    # Area-weighted wall average: 0.25*4 + 0.75*80 = 61.0
    yp_avg = sol.integrate("spf.yPlus", 0, "boundary", [1, 2], average=True)
    assert abs(yp_avg - 61.0) < 1e-10, yp_avg
    st = turbulence_yplus_stats(sol, 0)
    assert st is not None and abs(st["low_share"] - 0.25) < 1e-12 and st["high_share"] == 0.0
    warn = turbulence_yplus_warning(sol, 0)
    assert warn is not None and "25.0%" in warn and "below 30" in warn and "Wall distance" in warn


def _build_developed_turbulent_channel(m, model_kind: str, re_b: float = 40000.0,
                                       L_over_H: float = 60.0, ny: int = 32, nx: int = 160,
                                       delta_w: float = 2e-4, turb_iters: int = 500):
    """Build a 2D planar developed channel (60 H by default) for Dean friction, log-law, u_tau and nuT checks."""
    H = 0.01
    Lc = L_over_H * H
    rho, mu = 998.2, 1.002e-3
    nu = mu / rho
    Ub_in = re_b * nu / H
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(Lc), h=str(H))
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax=str(H), hmin=str(H / 50))
    geo = build_geometry(m, display=False)
    inlet = geo.select("boundary", xmax=0)
    outlet = geo.select("boundary", xmin=Lc)
    walls = [b for b in geo.select("boundary") if b not in inlet and b not in outlet]
    m.create("mesh.distribution", mesh, n=ny).selection.entities = inlet + outlet
    m.create("mesh.distribution", mesh, n=nx).selection.entities = walls
    m.create("mesh.mapped", mesh)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = model_kind
    ph.props["turb_iters"] = str(turb_iters)
    I_in, L_t = 0.05, 0.07 * (2.0 * H)
    B.add_feature(m, ph, "spf.inlet", inlet, U0=str(Ub_in), turb_I=str(I_in), turb_L=str(L_t))
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.add_feature(m, ph, "spf.wall", walls, delta_w=str(delta_w))
    return geo, ph, walls, H, Lc, rho, mu


def _check_channel_friction_and_shear(elmer, model_kind: str, re_b: float = 40000.0,
                                      L_over_H: float = 60.0, ny: int = 32, nx: int = 160,
                                      delta_w: float = 2e-4):
    """Verify converged 2D planar channel physics for k-epsilon or k-omega SST on Elmer:
    - developed flow (dp/dx over two stretches within 2 %);
    - friction Cf within 12 % of Dean (1978, J. Fluids Eng. 100(2), 215-223: Cf = 0.073 Re_b^-0.25);
    - wall u_tau from k agrees with sqrt(tau_w/rho) from dp/dx within 2 %;
    - spf.nuT agrees with total shear (nu + nuT) du/dy = u_tau^2 (1 - y/h) within 5 % away from wall & centreline;
    - log law (kappa=0.41, B=5.2) in 30 < y+ < 0.2 h+;
    - for k-omega SST: spf.om (1/s) present, spf.ep absent, and identical after close & reopen.
    """
    from elmerstudio.core import units

    m = B.new_model("2D", ["spf"], "stationary")
    geo, _ph, walls, H, Lc, rho, mu = _build_developed_turbulent_channel(
        m, model_kind, re_b=re_b, L_over_H=L_over_H, ny=ny, nx=nx, delta_w=delta_w,
    )
    nu = mu / rho
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    wd = tempfile.mkdtemp(prefix=f"es_t2_{model_kind}_")
    folders = StudyRunner(m, st, wd, elmer).run()
    folder = folders[-1]
    sol = bind_results(m, Solution(folder), geo)
    assert sol.meta.get("status") == "converged", sol.meta.get("diagnostics")

    nodes = sol.topo.nodes * sol.scale
    x, y = nodes[:, 0], nodes[:, 1]
    u = sol.evaluate("spf.u", 0)
    p = sol.evaluate("p", 0)
    nuT = sol.evaluate("spf.nuT", 0)
    utau_arr = sol.evaluate("spf.u_tau", 0)
    yp_arr = sol.evaluate("spf.yPlus", 0)

    # Developed-flow check: two separate stretches [L - 20H, L - 12H] and [L - 12H, L - 4H]
    s1 = (x > Lc - 20.0 * H) & (x < Lc - 12.0 * H)
    s2 = (x > Lc - 12.0 * H) & (x < Lc - 4.0 * H)
    dpdx1 = float(np.polyfit(x[s1], p[s1], 1)[0])
    dpdx2 = float(np.polyfit(x[s2], p[s2], 1)[0])
    assert abs(dpdx1 - dpdx2) / abs(dpdx2) < 0.02, (model_kind, dpdx1, dpdx2)

    # Cross-section profile near x = L - 8H
    xs = np.unique(np.round(x, 10))
    x_prof = xs[np.argmin(np.abs(xs - (Lc - 8.0 * H)))]
    col = np.where(np.isclose(x, x_prof, atol=1e-9))[0]
    col = col[np.argsort(y[col])]
    yc, uc, nut_c = y[col], u[col], nuT[col]
    ub = float(np.trapezoid(uc, yc) / H)
    re_meas = ub * H / nu
    ub_asked = re_b * nu / H
    assert abs(ub - ub_asked) / ub_asked < 0.002, (model_kind, ub, ub_asked)
    v = sol.evaluate("spf.v", 0)
    wmask = sol._node_mask("boundary", walls)
    assert float(np.max(np.abs(v[wmask]))) < 1e-6 * ub_asked

    tau_w = -dpdx2 * (H / 2.0)
    ut_dp = math.sqrt(tau_w / rho)
    cf = tau_w / (0.5 * rho * ub ** 2)
    cf_dean = 0.073 * (re_meas ** -0.25)
    assert abs(cf - cf_dean) / cf_dean < 0.12, (model_kind, re_meas, cf, cf_dean)

    # u_tau two ways: from k at wall vs sqrt(tau_w / rho) from pressure drop
    ut_k = float(np.mean(utau_arr[wmask & s2]))
    assert abs(ut_k - ut_dp) / ut_dp < 0.02, (model_kind, ut_k, ut_dp)

    # nuT total-shear check: (nu + nuT) du/dy = u_tau^2 (1 - y/h) within 5 % away from wall & centreline
    h = H / 2.0
    ym = 0.5 * (yc[:-1] + yc[1:])
    dudy = np.diff(uc) / np.diff(yc)
    nut_m = 0.5 * (nut_c[:-1] + nut_c[1:])
    tau_visc = (nu + nut_m) * dudy
    tau_lin = (ut_dp ** 2) * (1.0 - ym / h)
    band = (ym >= 0.15 * h) & (ym <= 0.80 * h)
    assert np.any(band)
    shear_err = np.abs(tau_visc[band] - tau_lin[band]) / np.abs(tau_lin[band])
    assert float(np.max(shear_err)) < 0.05, (model_kind, float(np.max(shear_err)), tau_visc[band], tau_lin[band])

    # Log law: u+ = (1/0.41) ln(y+) + 5.2 in 30 < y+ < 0.2 h+
    y_phys = yc + delta_w
    yp_prof = y_phys * ut_dp / nu
    u_plus = uc / ut_dp
    hp = (h + delta_w) * ut_dp / nu
    log_mask = (yc <= h) & (yp_prof > 30.0) & (yp_prof < 0.2 * hp)
    assert np.any(log_mask)
    u_law = (1.0 / 0.41) * np.log(yp_prof[log_mask]) + 5.2
    assert float(np.max(np.abs(u_plus[log_mask] - u_law) / u_law)) < 0.08

    if model_kind == "k_omega_sst":
        avail = {a: u_str for a, _l, u_str, _k in sol.available()}
        assert avail["spf.om"] == "1/s" and "spf.ep" not in avail
        with pytest.raises(units.ExprError):
            sol.evaluate("spf.ep", 0)
        om_orig = sol.evaluate("spf.om", 0)
        yp_orig = yp_arr.copy()
        # Close and reopen from disk without bind_results
        del sol
        sol2 = Solution(folder)
        avail2 = {a: u_str for a, _l, u_str, _k in sol2.available()}
        assert avail2["spf.om"] == "1/s" and "spf.ep" not in avail2
        with pytest.raises(units.ExprError):
            sol2.evaluate("spf.ep", 0)
        assert np.allclose(sol2.evaluate("spf.om", 0), om_orig, rtol=1e-12)
        assert np.allclose(sol2.evaluate("spf.nuT", 0), nuT, rtol=1e-12)
        assert np.allclose(sol2.evaluate("spf.yPlus", 0), yp_orig, rtol=1e-12, equal_nan=True)


def test_sst_sif_emits_distance_and_sst_komega():
    """2D planar stationary k-omega SST on Elmer emits DistanceSolve (Wall Distance = delta_w on walls),
    SSTKomega, FlowSolve, Viscosity Model = 'sst k-omega', no KE constants, and omega inlet/IC values."""
    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_omega_sst", U0="4")
    init = next(f for f in ph.children if f.kind == "spf.init")
    init.props["om0"] = "500"
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1)
    text = sif.text
    assert 'Viscosity Model = String "sst k-omega"' in text
    assert "KE Cmu" not in text and "KE SigmaK" not in text and "KE C1" not in text
    assert 'Procedure = "DistanceSolve" "DistanceSolver1"' in text
    assert 'Variable = "Wall Distance"' in text
    assert 'Exec Solver = String "Before Simulation"' in text
    assert 'Procedure = "SSTKomega" "SSTKomega"' in text
    assert "Wall Law = Logical True" in text
    assert "Boundary Layer Thickness = Real 0.0002" in text
    assert "Wall Distance = Real 0.0002" in text
    assert "Kinetic Dissipation = Real 500" in text
    assert sif.meta.get("turbulence", {}).get("model") == "k_omega_sst"


def test_sst_elmer_refusals():
    """On Elmer, both models refuse 2D axisymmetric (the wall function leaves out the radius) and point to OpenFOAM;
    k-omega SST refuses 3D, Time Dependent, and Stokes."""
    from elmerstudio.core.sif import SifError

    # 1. 2D axisymmetric
    for model in ("k_epsilon", "k_omega_sst"):
        m_axi = B.new_model("2Daxi", ["spf"], "stationary")
        geo_axi, _ph = _channel(m_axi, model, U0="4")
        st_axi = m_axi.studies()[0]
        with pytest.raises(SifError, match="axisymmetric.*radius.*OpenFOAM"):
            build_sif(m_axi, st_axi, B.study_steps(st_axi)[0], geo_axi, 1)

    # 2. 3D
    m_3d = B.new_model("3D", ["spf"], "stationary")
    m_3d.create("geom.block", m_3d.component.child("geometry"), index=0, w="0.1", d="0.01", h="0.01")
    B.add_material(m_3d, "Water, liquid", all_domains=True)
    geo_3d = build_geometry(m_3d, display=False)
    ph_3d = m_3d.component.child("physics.spf")
    ph_3d.props["turbulence_model"] = "k_omega_sst"
    B.add_feature(m_3d, ph_3d, "spf.inlet", geo_3d.select("boundary", xmax=0), U0="4", turb_I="0.05", turb_L="1e-3")
    B.add_feature(m_3d, ph_3d, "spf.outlet", geo_3d.select("boundary", xmin=0.1))
    walls_3d = [b for b in geo_3d.select("boundary")
                if b not in geo_3d.select("boundary", xmax=0) and b not in geo_3d.select("boundary", xmin=0.1)]
    B.add_feature(m_3d, ph_3d, "spf.wall", walls_3d, delta_w="2e-4")
    st_3d = m_3d.studies()[0]
    with pytest.raises(SifError) as exc_3d:
        build_sif(m_3d, st_3d, B.study_steps(st_3d)[0], geo_3d, 1)
    assert "2d" in str(exc_3d.value).lower() or "3d" in str(exc_3d.value).lower()

    # 3. Time Dependent
    m_td = B.new_model("2D", ["spf"], "time")
    geo_td, _ph = _channel(m_td, "k_omega_sst", U0="4")
    st_td = m_td.studies()[0]
    with pytest.raises(SifError) as exc_td:
        build_sif(m_td, st_td, B.study_steps(st_td)[0], geo_td, 1)
    assert "stationary" in str(exc_td.value).lower()

    # 4. Stokes flow
    m_st = B.new_model("2D", ["spf"], "stationary")
    geo_st, ph_st = _channel(m_st, "k_omega_sst", U0="4")
    ph_st.props["stokes"] = True
    st_st = m_st.studies()[0]
    with pytest.raises(SifError) as exc_st:
        build_sif(m_st, st_st, B.study_steps(st_st)[0], geo_st, 1)
    assert "stokes" in str(exc_st.value).lower()


def test_sst_kinematic_viscosity_strain_factor_and_limiter(tmp_path):
    """_sst_kinematic_viscosity uses S = sqrt(2 S_ij S_ij) = |du/dy| in 2D simple shear (MaterialModels.F90)
    and switches between k/omega and a1*k/(S*F2) at the Bradshaw limiter threshold."""
    n = 6
    rho, mu = 1000.0, 1e-3
    nu = mu / rho
    d = np.full(n, 0.05)
    k = np.full(n, 1.0)
    # Linear shear u = gamma * y on the synthetic unit-height quad mesh (y in {0, 0.1})
    gamma = 200.0
    vel = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    [gamma * 0.1, 0.0, 0.0], [gamma * 0.1, 0.0, 0.0], [gamma * 0.1, 0.0, 0.0]])
    meta = {"turbulence": {"model": "k_omega_sst", "backend": "elmer", "cmu": 0.09,
                           "domains": {"1": {"rho": rho, "mu": mu, "cmu": 0.09}}, "walls": {"1": 2e-4}}}

    # 1. High omega (a1 * om > S * F2): un-limited branch nuT = k / omega
    om_hi = np.full(n, 2000.0)
    sol_hi = _synthetic_solution(
        tmp_path / "hi",
        {"velocity": vel, "pressure": np.zeros(n), "kinetic energy": k,
         "kinetic dissipation": om_hi, "wall distance": d},
        meta,
    )
    assert np.allclose(sol_hi.evaluate("spf.nuT", 0), k / om_hi, rtol=1e-12)

    # 2. Moderate omega (S * F2 > a1 * om): Bradshaw-limited branch nuT = a1 * k / (|gamma| * F2)
    om_lo = np.full(n, 100.0)
    sol_lo = _synthetic_solution(
        tmp_path / "lo",
        {"velocity": vel, "pressure": np.zeros(n), "kinetic energy": k,
         "kinetic dissipation": om_lo, "wall distance": d},
        meta,
    )
    arg2 = max(2.0 * math.sqrt(1.0) / (0.09 * 100.0 * 0.05), 500.0 * nu / (0.05 ** 2 * 100.0))
    f2 = math.tanh(min(arg2, 20.0) ** 2)
    expected_limited = 0.31 * 1.0 / (gamma * f2)
    nut_lo = sol_lo.evaluate("spf.nuT", 0)
    assert np.allclose(nut_lo, expected_limited, rtol=1e-10)
    # Catch a missing factor of 2 in S = sqrt(2 S_ij S_ij)
    wrong_no_factor2 = 0.31 * 1.0 / ((gamma / math.sqrt(2.0)) * f2)
    assert not np.allclose(nut_lo, wrong_no_factor2, rtol=0.1)


def _integrate_flux_2d(sol, bnd_ids, direction):
    """Integrate u . direction over 2D boundary elements."""
    nodes = sol.topo.nodes * sol.scale
    u = sol.evaluate("spf.u", 0)
    v = sol.evaluate("spf.v", 0)
    dx, dy = direction
    flux = 0.0
    for b in bnd_ids:
        for _et, conn in sol.topo.bnd.get(b, []):
            for elem in conn:
                p0, p1 = nodes[elem[0], :2], nodes[elem[1], :2]
                ds = float(np.linalg.norm(p1 - p0))
                u0 = u[elem[0]] * dx + v[elem[0]] * dy
                u1 = u[elem[1]] * dx + v[elem[1]] * dy
                flux += ds * 0.5 * (u0 + u1)
    return flux


def _check_inlet_flux_orientation_and_corners(elmer):
    """Verify orientation independence, exact inlet flux, symmetry corners, rate inlets, and 90-deg wall corners."""
    rho, mu = 998.2, 1.002e-3
    nu = mu / rho
    H = 0.01

    def _run_orient(angle_deg, half=False, model_kind="k_omega_sst", ny=24, nx=80,
                    L_over_H=40.0, inlet_type="velocity"):
        Lc = L_over_H * H
        Hc = H / 2.0 if half else H
        nyc = ny // 2 if half else ny
        m = B.new_model("2D", ["spf"], "stationary")
        m.create("geom.rectangle", m.component.child("geometry"), index=0,
                 w=str(Lc), h=str(Hc), rot=str(angle_deg))
        B.add_material(m, "Water, liquid", all_domains=True)
        mesh = m.component.child("mesh")
        mesh.props["sequence"] = "user"
        m.create("mesh.size", mesh, mode="custom", hmax="5e-3", hmin="1e-4")
        geo = build_geometry(m, display=False)
        th = math.radians(angle_deg)
        tx, ty = math.cos(th), math.sin(th)
        nx_w, ny_w = -math.sin(th), math.cos(th)
        inlet, outlet, bot_w, top_w = [], [], [], []
        for b in geo.numbers["boundary"]:
            bb = geo.bbox_of["boundary"][b]
            cx, cy = 0.5 * (bb[0] + bb[3]), 0.5 * (bb[1] + bb[4])
            s, r = cx * tx + cy * ty, cx * nx_w + cy * ny_w
            if abs(s) < 1e-6:
                inlet.append(b)
            elif abs(s - Lc) < 1e-6:
                outlet.append(b)
            elif abs(r) < 1e-6:
                bot_w.append(b)
            elif abs(r - Hc) < 1e-6:
                top_w.append(b)
        m.create("mesh.distribution", mesh, n=nyc).selection.entities = inlet + outlet
        m.create("mesh.distribution", mesh, n=nx).selection.entities = bot_w + top_w
        m.create("mesh.mapped", mesh)
        ph = m.component.child("physics.spf")
        ph.props["turbulence_model"] = model_kind
        ub = (100.0 if model_kind == "laminar" else 40000.0) * nu / H
        q_asked = ub * Hc
        turb_kw = {}
        if model_kind != "laminar":
            ph.props["turb_iters"] = "200"
            I_in, L_t = 0.05, 0.07 * (2.0 * H)
            turb_kw = dict(turb_I=str(I_in), turb_L=str(L_t))
        if inlet_type == "volume_rate":
            B.add_feature(m, ph, "spf.inlet", inlet, type="volume_rate",
                          volume_rate=f"{q_asked!r}[m^3/s]", **turb_kw)
        else:
            B.add_feature(m, ph, "spf.inlet", inlet, U0=str(ub), **turb_kw)
        B.add_feature(m, ph, "spf.outlet", outlet)
        if half:
            B.add_feature(m, ph, "spf.symmetry", top_w)
            walls = bot_w
        else:
            walls = bot_w + top_w
        if model_kind != "laminar":
            B.add_feature(m, ph, "spf.wall", walls, delta_w="2e-4")
        st = m.studies()[0]
        st.props["nonconv"] = "stop"
        folder = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_t2b_"), elmer).run()[-1]
        sol = bind_results(m, Solution(folder), geo)
        assert sol.meta.get("status") == "converged"
        q_in = _integrate_flux_2d(sol, inlet, (tx, ty))
        q_out = _integrate_flux_2d(sol, outlet, (tx, ty))
        nodes = sol.topo.nodes * sol.scale
        s = nodes[:, 0] * tx + nodes[:, 1] * ty
        u, v = sol.evaluate("spf.u", 0), sol.evaluate("spf.v", 0)
        un_wall = max(float(np.max(np.abs(u[sol._node_mask("boundary", [b])] * nx_w
                                          + v[sol._node_mask("boundary", [b])] * ny_w)))
                      for b in bot_w + top_w)
        assert un_wall < 1e-6 * ub, (angle_deg, half, un_wall, ub)
        if model_kind == "laminar":
            return q_in / q_asked, q_out / q_asked
        assert abs(q_in / q_asked - 1.0) < 0.002 and abs(q_out / q_asked - 1.0) < 0.002
        s2 = (s > Lc - 12.0 * H) & (s < Lc - 4.0 * H)
        dpds = float(np.polyfit(s[s2], sol.evaluate("p", 0)[s2], 1)[0])
        cf = (-dpds * (H / 2.0)) / (0.5 * rho * (q_out / Hc) ** 2)
        ut = float(np.mean(sol.evaluate("spf.u_tau", 0)[sol._node_mask("boundary", walls) & s2]))
        nut_max = float(np.nanmax(sol.evaluate("spf.nuT", 0)[s2]))
        return cf, ut, nut_max

    ref = _run_orient(0.0)
    for ang in (90.0, 30.0):
        cur = _run_orient(ang)
        for a, b_val in zip(ref, cur):
            assert abs(b_val - a) / abs(a) < 0.005, (ang, ref, cur)
    half_res = _run_orient(0.0, half=True)
    for a, b_val in zip(ref, half_res):
        assert abs(b_val - a) / abs(a) < 0.01, (ref, half_res)
    # Volumetric flow rate inlet with wall functions matches requested rate within 0.2 %
    vr_res = _run_orient(0.0, inlet_type="volume_rate")
    assert abs(vr_res[0] - ref[0]) / abs(ref[0]) < 0.005

    # Laminar half-channel matches full-channel mesh error (1 no-slip corner vs 2) and halves on 2x refinement
    lam_full = _run_orient(0.0, half=False, model_kind="laminar", ny=32, nx=40, L_over_H=20.0)
    lam_half1 = _run_orient(0.0, half=True, model_kind="laminar", ny=32, nx=40, L_over_H=20.0)
    lam_half2 = _run_orient(0.0, half=True, model_kind="laminar", ny=64, nx=40, L_over_H=20.0)
    assert abs(lam_half1[0] - lam_full[0]) < 1e-4
    err1, err2 = abs(1.0 - lam_half1[0]), abs(1.0 - lam_half2[0])
    assert abs(err2 - 0.5 * err1) < 1e-4, (err1, err2)

    # Stepped channel with wall functions: inflow == outflow within 0.2 %, zero flow at both 90-deg inner corners
    m = B.new_model("2D", ["spf"], "stationary")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, x="0", y="0.005", w="0.04", h="0.01")
    m.create("geom.rectangle", g, index=1, x="0.04", y="0.005", w="0.12", h="0.01")
    m.create("geom.rectangle", g, index=2, x="0.04", y="0.0", w="0.12", h="0.005")
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax="2e-3", hmin="2e-4")
    geo = build_geometry(m, display=False)
    inlet = geo.select("boundary", xmax=0)
    outlet = geo.select("boundary", xmin=0.16)
    walls = sorted(set(geo.exterior_boundaries()) - set(inlet) - set(outlet))
    for b in geo.numbers["boundary"]:
        m.create("mesh.distribution", mesh, n=max(6, int(round(geo.measure["boundary"][b] / 0.001)))
                 ).selection.entities = [b]
    m.create("mesh.mapped", mesh)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = "k_omega_sst"
    ph.props["turb_iters"] = "200"
    ub = 2.0
    B.add_feature(m, ph, "spf.inlet", inlet, U0=str(ub), turb_I="0.05", turb_L="0.0014")
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.add_feature(m, ph, "spf.wall", walls, delta_w="4e-4")
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    sol = bind_results(m, Solution(StudyRunner(m, st, tempfile.mkdtemp(prefix="es_t2b_step_"), elmer).run()[-1]), geo)
    assert sol.meta.get("status") == "converged"
    q_in = _integrate_flux_2d(sol, inlet, (1.0, 0.0))
    q_out = _integrate_flux_2d(sol, outlet, (1.0, 0.0))
    assert abs(q_in - ub * 0.01) / (ub * 0.01) < 0.002
    assert abs(q_in - q_out) / q_in < 0.002
    nodes = sol.topo.nodes * sol.scale
    u, v = sol.evaluate("spf.u", 0), sol.evaluate("spf.v", 0)
    for cx, cy in ((0.04, 0.005), (0.04, 0.0)):
        idx = int(np.argmin(np.hypot(nodes[:, 0] - cx, nodes[:, 1] - cy)))
        assert math.hypot(u[idx], v[idx]) < 1e-6 * ub, (cx, cy, u[idx], v[idx])


def test_flow_bc_cartesian_splitting_and_curved_fallback():
    """Flat inlets/axis-aligned walls/symmetry/outlets emit plain Cartesian components and split per-boundary
    without renumbering; curved boundaries and laminar inlets touching no-slip walls keep Normal-Tangential."""
    # 1. Stepped channel with one spf.wall feature splits horizontal and vertical walls into two BC sections
    m = B.new_model("2D", ["spf"], "stationary")
    m.create("geom.polygon", m.component.child("geometry"), index=0, ptype="solid",
             xs="0 0.05 0.05 0.15 0.15 0", ys="0.01 0.01 0 0 0.02 0.02")
    B.add_material(m, "Water, liquid", all_domains=True)
    geo = build_geometry(m, display=False)
    inlet = geo.select("boundary", xmax=0)
    outlet = geo.select("boundary", xmin=0.15)
    walls = sorted(set(geo.exterior_boundaries()) - set(inlet) - set(outlet))
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = "k_omega_sst"
    B.add_feature(m, ph, "spf.inlet", inlet, type="volume_rate", volume_rate="0.02[m^3/s]",
                  turb_I="0.05", turb_L="0.0014")
    B.add_feature(m, ph, "spf.outlet", outlet, normal=True)
    B.add_feature(m, ph, "spf.wall", walls, delta_w="2e-4")
    st = m.studies()[0]
    sif = build_sif(m, st, B.study_steps(st)[0], geo, 1)
    assert "Normal-Tangential Velocity" not in sif.text
    assert "Velocity 1 = Real 2.0" in sif.text or "Velocity 1 = Real 2" in sif.text
    assert "Velocity 1 = Real 0.0" in sif.text and "Velocity 2 = Real 0.0" in sif.text
    assert any("On curved inlets" in w for w in sif.meta["warnings"])
    assert not any("especially at shared wall nodes" in w for w in sif.meta["warnings"])

    # 2. 30-degree turned turbulent channel: flat inlet is Cartesian, oblique walls keep Normal-Tangential
    m30 = B.new_model("2D", ["spf"], "stationary")
    m30.create("geom.rectangle", m30.component.child("geometry"), index=0, w="0.1", h="0.01", rot="30")
    B.add_material(m30, "Water, liquid", all_domains=True)
    geo30 = build_geometry(m30, display=False)
    th = math.radians(30.0)
    inl30 = [b for b in geo30.numbers["boundary"]
             if abs(0.5 * (geo30.bbox_of["boundary"][b][0] + geo30.bbox_of["boundary"][b][3]) * math.cos(th)
                    + 0.5 * (geo30.bbox_of["boundary"][b][1] + geo30.bbox_of["boundary"][b][4]) * math.sin(th)) < 1e-6]
    out30 = [b for b in geo30.numbers["boundary"]
             if abs(0.5 * (geo30.bbox_of["boundary"][b][0] + geo30.bbox_of["boundary"][b][3]) * math.cos(th)
                    + 0.5 * (geo30.bbox_of["boundary"][b][1] + geo30.bbox_of["boundary"][b][4]) * math.sin(th)
                    - 0.1) < 1e-6]
    w30 = sorted(set(geo30.numbers["boundary"]) - set(inl30) - set(out30))
    ph30 = m30.component.child("physics.spf")
    ph30.props["turbulence_model"] = "k_omega_sst"
    B.add_feature(m30, ph30, "spf.inlet", inl30, U0="4", turb_I="0.05", turb_L="0.0014")
    B.add_feature(m30, ph30, "spf.outlet", out30)
    B.add_feature(m30, ph30, "spf.wall", w30, delta_w="2e-4")
    sif30 = build_sif(m30, m30.studies()[0], B.study_steps(m30.studies()[0])[0], geo30, 1).text
    bcs30 = re.findall(r"Boundary Condition \d+.*?End", sif30, re.S)
    inl_bc = next(b for b in bcs30 if f"= {inl30[0]}\n" in b)
    wal_bc = next(b for b in bcs30 if "Wall Law = Logical True" in b)
    assert "Normal-Tangential Velocity" not in inl_bc
    assert "Normal-Tangential Velocity = Logical True" in wal_bc

    # 3. Curved inlet (circle arc) keeps Normal-Tangential Velocity
    mc = B.new_model("2D", ["spf"], "stationary")
    mc.create("geom.circle", mc.component.child("geometry"), index=0, r="0.05", sector="90")
    B.add_material(mc, "Water, liquid", all_domains=True)
    geoc = build_geometry(mc, display=False)
    curved = [b for b in geoc.numbers["boundary"] if b not in geoc.boundary_normal]
    assert len(curved) == 1
    phc = mc.component.child("physics.spf")
    B.add_feature(mc, phc, "spf.inlet", curved, U0="1")
    B.add_feature(mc, phc, "spf.outlet", [b for b in geoc.numbers["boundary"] if b != curved[0]])
    sifc = build_sif(mc, mc.studies()[0], B.study_steps(mc.studies()[0])[0], geoc, 1).text
    assert "Normal-Tangential Velocity = Logical True" in sifc

    # 4. 3D laminar half-channel: symmetry face uses plain Velocity 2 = 0.0, inlet touching no-slip keeps NT
    m3 = B.new_model("3D", ["spf"], "stationary")
    m3.create("geom.block", m3.component.child("geometry"), index=0, w="0.05", d="0.005", h="0.01")
    B.add_material(m3, "Water, liquid", all_domains=True)
    geo3 = build_geometry(m3, display=False)
    ph3 = m3.component.child("physics.spf")
    inl3 = geo3.select("boundary", xmax=0)
    sym3 = geo3.select("boundary", ymin=0.005)
    B.add_feature(m3, ph3, "spf.inlet", inl3, U0="0.01")
    B.add_feature(m3, ph3, "spf.outlet", geo3.select("boundary", xmin=0.05))
    B.add_feature(m3, ph3, "spf.symmetry", sym3)
    sif3 = build_sif(m3, m3.studies()[0], B.study_steps(m3.studies()[0])[0], geo3, 1).text
    bcs3 = re.findall(r"Boundary Condition \d+.*?End", sif3, re.S)
    sym_bc = next(b for b in bcs3 if f"= {sym3[0]}\n" in b)
    inl3_bc = next(b for b in bcs3 if f"= {inl3[0]}\n" in b)
    assert "Normal-Tangential Velocity" not in sym_bc and "Velocity 2 = Real 0.0" in sym_bc
    assert "Normal-Tangential Velocity = Logical True" in inl3_bc

def test_the_axis_of_a_flow_is_no_wall_and_wall_functions_need_a_distance():
    """r = 0 gets a zero radial velocity only, whether the default Wall, a Wall or a Symmetry is selected there, and an
    annulus keeps its inner wall.  A turbulent model whose default Wall still acts asks for the wall distance."""
    from elmerstudio.core.sif import SifError

    def pipe(r0, on_axis=None):
        m = B.new_model("2Daxi", ["spf"], "stationary")
        m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.005", h="0.05", x=str(r0))
        B.add_material(m, "Water, liquid", all_domains=True)
        geo = build_geometry(m, display=False)
        ph = m.component.child("physics.spf")
        B.add_feature(m, ph, "spf.inlet", geo.select("boundary", ymax=0), U0="0.01")
        B.add_feature(m, ph, "spf.outlet", geo.select("boundary", ymin=0.05))
        inner = geo.select("boundary", xmax=r0)
        if on_axis:
            B.add_feature(m, ph, on_axis, inner)
        st = m.studies()[0]
        sif = build_sif(m, st, B.study_steps(st)[0], geo, 1)
        bc = [s for s in re.findall(r"Boundary Condition \d+\n(.*?)\nEnd", sif.text, re.S)
              if str(inner[0]) in re.search(r"Target Boundaries\(\d+\) = ([\d ]+)", s).group(1).split()]
        return re.findall(r"Velocity \d = Real \S+", bc[0]), [w for w in sif.meta["warnings"] if "axis" in w]

    for feature, warned in ((None, 0), ("spf.symmetry", 0), ("spf.wall", 1)):
        got, warnings = pipe(0.0, feature)
        assert got == ["Velocity 1 = Real 0.0"] and len(warnings) == warned, (feature, got, warnings)
    assert pipe(0.002)[0] == ["Velocity 1 = Real 0.0", "Velocity 2 = Real 0.0"]

    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="4")
    for f in [f for f in ph.children if f.kind == "spf.wall" and not f.meta.get("default")]:
        f.enabled = False
    st = m.studies()[0]
    with pytest.raises(SifError, match="Wall distance"):
        build_sif(m, st, B.study_steps(st)[0], geo, 1)


def _ic_section(sif_text: str) -> str:
    m = re.search(r"Initial Condition 1\n(.*?)\nEnd", sif_text, re.S)
    assert m is not None, sif_text
    return m.group(1)


def test_turbulent_init_auto_user_override_and_old_saved_model():
    """Untouched initial k/epsilon/omega ('') are computed from the inlet; typing '1e-3' or loading
    an old saved model that recorded '1e-3'/'1' keeps those values verbatim."""
    import json
    from elmerstudio.core.model import Model

    # 1. Untouched new model (k_epsilon): automatic inlet-based start values
    m_ke = B.new_model("2D", ["spf"], "stationary")
    geo_ke, ph_ke = _channel(m_ke, "k_epsilon", U0="10")
    init_ke = next(f for f in ph_ke.children if f.kind == "spf.init")
    assert init_ke.props["k0"] == "" and init_ke.props["ep0"] == ""
    st_ke = m_ke.studies()[0]
    ic_ke = _ic_section(build_sif(m_ke, st_ke, B.study_steps(st_ke)[0], geo_ke, 1).text)
    k_exp = 1.5 * (10.0 * 0.05) ** 2
    ep_exp = (0.09 ** 0.75) * (k_exp ** 1.5) / 5e-3
    k_got = float(re.search(r"Kinetic Energy = Real (\S+)", ic_ke).group(1))
    ep_got = float(re.search(r"Kinetic Dissipation = Real (\S+)", ic_ke).group(1))
    assert math.isclose(k_got, k_exp, rel_tol=1e-9), (k_got, k_exp)
    assert math.isclose(ep_got, ep_exp, rel_tol=1e-9), (ep_got, ep_exp)

    # 2. Untouched new model (k_omega_sst, volume_rate inlet): omega auto-derived without duplicate rate warning
    m_sst = B.new_model("2D", ["spf"], "stationary")
    m_sst.create("geom.rectangle", m_sst.component.child("geometry"), index=0, w="0.1", h="0.01")
    B.add_material(m_sst, "Water, liquid", all_domains=True)
    geo_sst = build_geometry(m_sst, display=False)
    ph_sst = m_sst.component.child("physics.spf")
    ph_sst.props["turbulence_model"] = "k_omega_sst"
    inlet = geo_sst.select("boundary", xmax=0)
    outlet = geo_sst.select("boundary", xmin=0.1)
    walls = [b for b in geo_sst.select("boundary") if b not in inlet and b not in outlet]
    B.add_feature(m_sst, ph_sst, "spf.inlet", inlet, type="volume_rate", volume_rate="0.04[m^3/s]",
                  turb_I="0.05", turb_L="0.0014")
    B.add_feature(m_sst, ph_sst, "spf.outlet", outlet)
    B.add_feature(m_sst, ph_sst, "spf.wall", walls, delta_w="2e-4")
    st_sst = m_sst.studies()[0]
    sif_sst = build_sif(m_sst, st_sst, B.study_steps(st_sst)[0], geo_sst, 1)
    ic_sst = _ic_section(sif_sst.text)
    k_s = 1.5 * (4.0 * 0.05) ** 2
    om_s = math.sqrt(k_s) / ((0.09 ** 0.25) * 0.0014)
    assert math.isclose(float(re.search(r"Kinetic Energy = Real (\S+)", ic_sst).group(1)), k_s, rel_tol=1e-9)
    assert math.isclose(float(re.search(r"Kinetic Dissipation = Real (\S+)", ic_sst).group(1)), om_s, rel_tol=1e-9)
    assert sum("prescribed normal speed" in w for w in sif_sst.meta["warnings"]) == 1

    # 3. User explicitly types '1e-3' (distinguished from untouched ''): kept verbatim
    init_ke.props["k0"] = "1e-3"
    init_ke.props["ep0"] = "1e-3"
    ic_typed = _ic_section(build_sif(m_ke, st_ke, B.study_steps(st_ke)[0], geo_ke, 1).text)
    assert math.isclose(float(re.search(r"Kinetic Energy = Real (\S+)", ic_typed).group(1)), 1e-3, rel_tol=1e-12)
    assert math.isclose(float(re.search(r"Kinetic Dissipation = Real (\S+)", ic_typed).group(1)), 1e-3, rel_tol=1e-12)

    # 4. Old saved model (JSON saved before automatic defaults: explicit k0=1e-3, ep0=1e-3, om0=1, turb_relax=0.75)
    raw = json.loads(m_ke.to_json())
    raw_spf = next(c for c in raw["root"]["children"][1]["children"] if c["kind"] == "physics.spf")
    raw_spf["props"]["turb_relax"] = "0.75"
    raw_init = next(c for c in raw_spf["children"] if c["kind"] == "spf.init")
    raw_init["props"]["k0"] = "1e-3"
    raw_init["props"]["ep0"] = "1e-3"
    raw_init["props"]["om0"] = "1"
    loaded = Model.from_dict(raw)
    geo_old = build_geometry(loaded, display=False)
    st_old = loaded.studies()[0]
    sif_old = build_sif(loaded, st_old, B.study_steps(st_old)[0], geo_old, 1).text
    ic_old = _ic_section(sif_old)
    assert math.isclose(float(re.search(r"Kinetic Energy = Real (\S+)", ic_old).group(1)), 1e-3, rel_tol=1e-12)
    assert math.isclose(float(re.search(r"Kinetic Dissipation = Real (\S+)", ic_old).group(1)), 1e-3, rel_tol=1e-12)
    assert sif_old.count("Nonlinear System Relaxation Factor = Real 0.75") >= 2

    # 5. Fallback when no inlet defines turbulence scales (closed cavity): safe positive defaults 1e-3 / 1e-3
    m_no = B.new_model("2D", ["spf"], "stationary")
    m_no.create("geom.rectangle", m_no.component.child("geometry"), index=0, w="0.1", h="0.01")
    B.add_material(m_no, "Water, liquid", all_domains=True)
    geo_no = build_geometry(m_no, display=False)
    ph_no = m_no.component.child("physics.spf")
    ph_no.props["turbulence_model"] = "k_epsilon"
    B.add_feature(m_no, ph_no, "spf.wall", geo_no.select("boundary"), delta_w="2e-4")
    st_no = m_no.studies()[0]
    ic_no = _ic_section(build_sif(m_no, st_no, B.study_steps(st_no)[0], geo_no, 1).text)
    assert math.isclose(float(re.search(r"Kinetic Energy = Real (\S+)", ic_no).group(1)), 1e-3, rel_tol=1e-12)
    assert math.isclose(float(re.search(r"Kinetic Dissipation = Real (\S+)", ic_no).group(1)), 1e-3, rel_tol=1e-12)


def _inlet_dissipation(sif_text: str):
    """The inlet's dissipation of a solver input as a function of x and y (Elmer's MATC expression)."""
    sec = next(s for s in re.split(r"(?=^Boundary Condition )", sif_text, flags=re.M) if "Kinetic Dissipation = " in s
               and s.startswith("Boundary Condition"))
    names, code = re.search(r'Kinetic Dissipation = Variable (.+)\n\s*Real MATC "(.+)"', sec).groups()
    order = [n.strip() for n in names.split(",")]
    assert set(order) <= {"Coordinate 1", "Coordinate 2"}, order

    def at(x, y):
        v = [{"Coordinate 1": x, "Coordinate 2": y}[n] for n in order]
        tx = (lambda i: v[int(i)]) if len(v) > 1 else v[0]
        return eval(code.replace("^", "**"), {"tx": tx, "sqrt": math.sqrt, "stmin": min, "stmax": max})
    return at


def test_the_inlet_length_scale_is_limited_next_to_a_wall():
    """L at an inlet is at most kappa (d + delta_w), d the distance to the wall: epsilon meets the wall law's value
    instead of jumping by a factor of 50 to 250.  Away from walls the typed L stays; a Symmetry does not limit it."""
    H, L, dw, U = 0.01, 5e-4, 2e-4, 10.0
    k = 1.5 * (U * 0.05) ** 2
    for model, scale in (("k_epsilon", 0.09 ** 0.75 * k ** 1.5), ("k_omega_sst", math.sqrt(k) / 0.09 ** 0.25)):
        for half in (False, True):
            m = B.new_model("2D", ["spf"], "stationary")
            m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.1", h=str(H))
            B.add_material(m, "Water, liquid", all_domains=True)
            geo = build_geometry(m, display=False)
            ph = m.component.child("physics.spf")
            ph.props["turbulence_model"] = model
            B.add_feature(m, ph, "spf.inlet", geo.select("boundary", xmax=0), U0=str(U), turb_I="0.05", turb_L=str(L))
            B.add_feature(m, ph, "spf.outlet", geo.select("boundary", xmin=0.1))
            top = geo.select("boundary", ymin=H)
            if half:
                B.add_feature(m, ph, "spf.symmetry", top)
            B.add_feature(m, ph, "spf.wall", geo.select("boundary", ymax=0) + ([] if half else top), delta_w=str(dw))
            st = m.studies()[0]
            at = _inlet_dissipation(build_sif(m, st, B.study_steps(st)[0], geo, 1).text)
            assert math.isclose(at(0, 0), scale / (0.41 * dw), rel_tol=1e-6)
            assert math.isclose(at(0, 5e-4), scale / (0.41 * 7e-4), rel_tol=1e-6)
            assert math.isclose(at(0, H / 2), scale / L, rel_tol=1e-6)
            assert math.isclose(at(0, H), scale / (L if half else 0.41 * dw), rel_tol=1e-6)


def test_many_reset_nodes_give_a_warning_and_few_do_not(tmp_path):
    """Elmer resets k and epsilon where the solve gave negative values (nu_T is then exactly nu; k = 1e-12 with SST)."""
    from elmerstudio.core.results import turbulence_reset_warning
    rho, mu = 1000.0, 1e-3
    k = np.full(6, 0.02)
    ep = 0.09 * k ** 2 / 1e-4                                            # nu_T = 100 nu
    turb = {"model": "k_epsilon", "backend": "elmer", "cmu": 0.09, "rho": rho, "mu": mu, "walls": {}}

    def warning(name, model, k, diss):
        sol = _synthetic_solution(tmp_path / name, {"kinetic energy": k, "kinetic dissipation": diss,
                                                    "wall distance": np.full(6, 1e-3), "velocity": np.ones((6, 3))},
                                  {"turbulence": {**turb, "model": model}})
        sol.arrays(0)
        return turbulence_reset_warning(sol)
    assert warning("good", "k_epsilon", k, ep) is None
    bad = ep.copy()
    bad[1] = rho * 0.09 * k[1] ** 2 / mu
    text = warning("bad", "k_epsilon", k, bad)
    assert "16.7% of the nodes" in text and "epsilon" in text and "Boundary Layers" in text
    floor_k, floor_ep = k.copy(), ep.copy()                              # the KESolver rewritten in December 2026
    floor_k[2], floor_ep[2] = 1e-6 * k.max(), 1e-6 * ep.max()
    assert "16.7% of the nodes" in warning("floor", "k_epsilon", floor_k, floor_ep)
    small = ep.copy()
    small[2] = 3e-6 * ep.max()                                           # small, but the solver's own value
    assert warning("small", "k_epsilon", k, small) is None
    assert warning("sst", "k_omega_sst", k, np.full(6, 100.0)) is None
    clipped = k.copy()
    clipped[:2] = 1e-12
    text = warning("sst_bad", "k_omega_sst", clipped, np.full(6, 100.0))
    assert "33.3% of the nodes" in text and "omega" in text


def test_a_first_element_too_thick_for_k_epsilon_is_reported_before_the_solve():
    """1.25 and 1.5 delta_w pass, 2.5 does not; free triangles do not, with Boundary Layers they do; SST is not meant."""
    from elmerstudio.core.meshing import build_mesh
    from elmerstudio.core.study_runner import wall_element_warning

    def warning(channel, model="k_epsilon", **kw):
        m = B.new_model("2D", ["spf"], "stationary")
        out = channel(m, **kw)
        out[1].props["turbulence_model"] = model
        mesh, st = build_mesh(m), m.studies()[0]
        return wall_element_warning(mesh, build_sif(m, st, B.study_steps(st)[0], mesh.geometry, len(mesh.nodes)).meta["turbulence"])
    assert warning(_developed_quad_channel) is None
    assert warning(_developed_quad_channel, ny=33) is None
    text = warning(_developed_quad_channel, ny=20)
    assert "2.5 times as thick" in text and "Boundary Layers" in text
    assert warning(_developed_quad_channel, model="k_omega_sst", ny=20) is None
    assert warning(_channel, hmax="6e-4", U0="10", layers=3) is None
    assert "times as thick" in warning(_channel, hmax="6e-4", U0="10", layers=0)


STEP_H, STEP_DW = 0.0127, 1.0e-3                     # Driver and Seegmiller's step, and the wall distance


def step_model():
    """Air over the backward-facing step of Driver and Seegmiller (1985), k-omega SST, for both backends: 8 H before the
    step, 9 H behind it, a mapped mesh of 3,935 nodes.  Returns the model, its geometry and the groups of walls."""
    import gmsh
    from elmerstudio.core.geometry import GeometryBuilder
    from elmerstudio.core.gmsh_session import session

    H, dw = STEP_H, STEP_DW
    L_in, L_out = 90.0 * H, 40.0 * H
    m = B.new_model("2D", ["spf"], "stationary")
    g = m.component.child("geometry")
    r1 = m.create("geom.rectangle", g, index=0, x=f"{-L_in:.12g}", y=f"{H:.12g}",
                  w=f"{L_in:.12g}", h=f"{8.0 * H:.12g}")
    r2 = m.create("geom.rectangle", g, index=1, x="0", y=f"{H:.12g}",
                  w=f"{L_out:.12g}", h=f"{8.0 * H:.12g}")
    r3 = m.create("geom.rectangle", g, index=2, x="0", y="0",
                  w=f"{L_out:.12g}", h=f"{H:.12g}")
    m.create("geom.union", g, index=3, input=[r1.tag, r2.tag, r3.tag], interior=True)
    B.add_material(m, "Air", all_domains=True)

    with session("bfs_test_orient"):
        geo = GeometryBuilder(m, g).build(display=False)
        orient = {}
        for b, tag in geo.tag_of["boundary"].items():
            u0, u1 = gmsh.model.getParametrizationBounds(1, tag)
            p0 = gmsh.model.getValue(1, tag, [u0[0]])
            p1 = gmsh.model.getValue(1, tag, [u1[0]])
            orient[b] = (float(p1[0] - p0[0]), float(p1[1] - p0[1]))

    tol = 1e-6 * H
    ext = set(geo.exterior_boundaries())
    inlet = [b for b in ext if abs(geo.bbox_of["boundary"][b][0] + L_in) < tol
             and abs(geo.bbox_of["boundary"][b][3] + L_in) < tol]
    outlet = [b for b in ext if abs(geo.bbox_of["boundary"][b][0] - L_out) < tol
              and abs(geo.bbox_of["boundary"][b][3] - L_out) < tol]
    walls = sorted(ext - set(inlet) - set(outlet))
    bot_wall = [b for b in walls if abs(geo.bbox_of["boundary"][b][1]) < tol
                and abs(geo.bbox_of["boundary"][b][4]) < tol]
    up_bot = [b for b in walls if abs(geo.bbox_of["boundary"][b][1] - H) < tol
              and abs(geo.bbox_of["boundary"][b][4] - H) < tol]
    top_walls = [b for b in walls if abs(geo.bbox_of["boundary"][b][1] - 9.0 * H) < tol
                 and abs(geo.bbox_of["boundary"][b][4] - 9.0 * H) < tol]
    for b in walls + inlet + outlet:
        assert len(geo.adj_up["boundary"].get(b, [])) == 1, b

    horiz_in, horiz_out, vert_step, vert_up = [], [], [], []
    for b in geo.numbers["boundary"]:
        bb = geo.bbox_of["boundary"][b]
        if (bb[3] - bb[0]) > (bb[4] - bb[1]):
            (horiz_in if bb[3] <= tol else horiz_out).append(b)
        else:
            (vert_step if bb[4] <= H + tol else vert_up).append(b)

    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax=str(4.0 * H), hmin=str(H / 40.0))
    for b in horiz_in:
        m.create("mesh.distribution", mesh, n=44, ratio="40",
                 reverse=bool(orient[b][0] > 0)).selection.entities = [b]
    for b in horiz_out:
        m.create("mesh.distribution", mesh, n=80, ratio="14",
                 reverse=bool(orient[b][0] < 0)).selection.entities = [b]
    m.create("mesh.distribution", mesh, n=10, ratio="1").selection.entities = vert_step
    m.create("mesh.distribution", mesh, n=24, ratio="8", symmetric=True).selection.entities = vert_up
    m.create("mesh.mapped", mesh)

    ph = m.component.child("physics.spf")
    ph.props.update(turbulence_model="k_omega_sst", turb_iters="300", turb_length=f"{0.07 * 16.0 * H:.8g}")
    B.add_feature(m, ph, "spf.inlet", inlet, U0="41.2", turb_I="0.05", turb_L=f"{0.07 * 16.0 * H:.8g}")
    B.add_feature(m, ph, "spf.outlet", outlet)
    B.add_feature(m, ph, "spf.wall", walls, delta_w=f"{dw:.8g}")
    return m, geo, {"bottom": bot_wall, "before": up_bot, "top": top_walls}


def _check_backward_facing_step_reattachment(elmer):
    """Reattachment behind the step, measured at 6.26 +/- 0.10 H (Re_H about 36,000; NASA's case 2DBFS).

    Three meshes, each 1.5 times finer (3,935, 8,734 and 19,382 nodes), gave 6.04, 5.92 and 5.83 on Elmer 26.2.1, and
    9.0 the same on the first two: 7 % short on the finest.  Hence 10 %.  With twice the turbulent viscosity the mesh
    used here gives 5.20, and k-epsilon 4.83: both fail.  The run also guards Picard iterations: with Elmer's switch to
    Newton this model ran away."""
    from elmerstudio.core.meshing import build_mesh
    from elmerstudio.core.study_runner import wall_element_warning

    H, dw, L_in, L_out = STEP_H, STEP_DW, 90.0 * STEP_H, 40.0 * STEP_H
    m, geo, at = step_model()
    bot_wall, up_bot, top_walls = at["bottom"], at["before"], at["top"]

    # Verify first wall element satisfies the <= 1.5 delta_w rule (tested against k-epsilon check too)
    mr = build_mesh(m)
    st = m.studies()[0]
    st.props["nonconv"] = "stop"
    turb_meta = build_sif(m, st, B.study_steps(st)[0], mr.geometry, len(mr.nodes)).meta["turbulence"]
    assert wall_element_warning(mr, {**turb_meta, "model": "k_epsilon"}) is None

    folder = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_bfs_"), elmer).run()[-1]
    sol = bind_results(m, Solution(folder), geo)
    assert sol.meta.get("status") == "converged", sol.meta.get("diagnostics")
    sol.arrays(0)
    assert sol.turbulence_reset_share < 0.01, sol.turbulence_reset_share

    nodes = sol.topo.nodes * sol.scale
    x, y = nodes[:, 0], nodes[:, 1]
    u = sol.evaluate("spf.u", 0)
    yp = sol.evaluate("spf.yPlus", 0)
    bw_mask = sol._node_mask("boundary", bot_wall)
    bw_idx = np.where(bw_mask)[0]
    bw_idx = bw_idx[np.argsort(x[bw_idx])]
    xb, ub = x[bw_idx] / H, u[bw_idx]

    # Locate primary recirculation trough in [1, 12] H (skips small counter-rotating corner vortex near x = 0)
    band = np.where((xb >= 1.0) & (xb <= 12.0))[0]
    i_min = int(band[np.argmin(ub[band])])
    assert ub[i_min] < 0.0, f"no reversed flow on bottom wall: min u = {ub[i_min]}"
    x_R_H = float("nan")
    for j in range(i_min, len(xb) - 1):
        if ub[j] <= 0.0 and ub[j + 1] > 0.0:
            x_R_H = float(xb[j] + (-ub[j] / (ub[j + 1] - ub[j])) * (xb[j + 1] - xb[j]))
            assert float(np.min(ub[j + 1:])) > 0.0
            break
    assert math.isfinite(x_R_H), "reattachment crossing not found"
    assert abs(x_R_H - 6.26) / 6.26 < 0.10, f"x_R/H = {x_R_H:.3f} outside 10% of 6.26"

    # Straight-wall y+ in [30, 300] and upstream boundary layer close to Driver & Seegmiller (~1.5 H, Re_H ~ 36,000)
    up_w = sol._node_mask("boundary", up_bot + top_walls) & (x > (-L_in + 5 * H)) & (x < -2 * H)
    dn_top = sol._node_mask("boundary", top_walls) & (x > 2 * H) & (x < L_out - 2 * H)
    dn_rec = bw_mask & (x > 12.0 * H) & (x < L_out - 2 * H)
    straight_yp = yp[up_w | dn_top | dn_rec]
    straight_yp = straight_yp[np.isfinite(straight_yp)]
    assert float(np.min(straight_yp)) >= 30.0 and float(np.max(straight_yp)) <= 300.0, (
        float(np.min(straight_yp)), float(np.max(straight_yp)))

    xs = np.unique(np.round(x, 10))
    xt = xs[np.argmin(np.abs(xs - (-4.0 * H)))]
    col = np.where(np.isclose(x, xt, atol=1e-9) & (y >= H - 1e-9))[0]
    col = col[np.argsort(y[col])]
    yc, uc = y[col] - H, u[col]
    umax = float(np.max(uc))
    re_H = umax * H / (1.814e-5 / 1.204)
    assert abs(re_H - 36000.0) / 36000.0 < 0.05, re_H
    bot_bl = yc <= 4.0 * H
    yb_bl, ub_bl = yc[bot_bl], uc[bot_bl]
    i1 = int(np.where(ub_bl >= 0.99 * umax)[0][0])
    d99_H = float((yb_bl[i1 - 1] + ((0.99 * umax - ub_bl[i1 - 1]) / (ub_bl[i1] - ub_bl[i1 - 1]))
                   * (yb_bl[i1] - yb_bl[i1 - 1]) + dw) / H)
    assert 1.2 <= d99_H <= 2.1, d99_H


def test_the_message_of_a_turbulent_run_that_does_not_converge_names_the_mesh_first():
    from elmerstudio.core.study_runner import elmer_failed_message, elmer_nonconv_message
    ran_away, sst = "ERROR:: InvertMatrix: inversion needs successful LU-decomposition", {"turbulence": {"model": "k_omega_sst"}}
    assert "ran away" in elmer_failed_message([ran_away], sst) and "Boundary Layers" in elmer_failed_message([ran_away], sst)
    assert elmer_failed_message([ran_away], {}) == ran_away
    assert elmer_failed_message(["ERROR:: no mesh"], sst) == "ERROR:: no mesh"
    text = elmer_nonconv_message(["Stationary: not settled"], {"turbulence": {"model": "k_omega_sst"}})
    assert text.startswith("Stationary: not settled. First add Boundary Layers") and "Under-relaxation" in text
    text = elmer_nonconv_message(["Stationary: not settled"], {})
    assert "Solver Configurations" in text and "Boundary Layers" not in text
