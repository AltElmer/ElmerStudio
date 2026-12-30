"""Issue #6: the RANS models are checked against physics, not just "it ran" (live OpenFOAM, skipped without it).

A 2D channel of height H = 2h and length 80 H, uniform inflow at the bulk Reynolds number Re_b = Ub H / nu = 40 000
(Re_tau = h u_tau / nu ~ 1000 by Dean's correlation).  The 4000-cell mesh has 20 cells across H, graded towards both
walls (symmetric, growth 1.2), so the first cell centre is at y+ ~ 45, inside the wall-function range (30-300).

Acceptance, and what was measured (OpenFOAM v2606, simpleFoam, wall functions):

* Cf = tau_w / (0.5 rho Ub^2) must agree with Dean's channel correlation Cf = 0.073 Re_b^-0.25 within 12 %.  Both
  models come out LOW: k-epsilon by about 8 %, k-omega SST by about 10 % (Dean's correlation itself scatters by about
  5 % over 1e4 < Re_b < 1e6).  Causes looked at: the first-cell y+ is not it (33 to 66 changes Cf by under 1 %), and the
  development length is part of it: from a uniform inflow Cf falls below its developed value and recovers only after
  about 50 H (a 40 H channel sampled at 20-36 H gave -10.5 % and -12.8 %), hence 80 H and the stretch 60-76 H.  What
  remains is the models' own wall-function error plus Dean's scatter.  The 12 % bound is set above the observed bias;
  it was not fixed beforehand.  It catches a model that is not running or a unit error (the laminar control below is
  off by more than 50 %), not percent-level accuracy.
* Cf is measured two independent ways in the developed part of the channel (x from 60 H to 76 H): from the streamwise
  pressure gradient (a momentum balance, tau_w = -dp/dx h) and from OpenFOAM's own wallShearStress function; they
  must agree within 5 %, so the wall function's stress is the one that balances the pressure drop.* OpenFOAM's yPlus function reports every wall face inside 30 <= y+ <= 300.
* Negative control: the same channel solved laminar must give a Cf below half of Dean's, i.e. far outside the band;
  it proves the check can tell a turbulence model from no model.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam.blocks import analyse
from elmerstudio.core.backends.openfoam.case import plan_case
from elmerstudio.core.backends.openfoam.convert import _read_field
from elmerstudio.core.backends.openfoam.install import find_openfoam
from elmerstudio.core.backends.openfoam.polymesh import PolyMesh
from elmerstudio.core.builder import study_steps
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner

H = 0.01
LC = 80 * H
RE_B = 40000.0
NY, NX, GROW = 20, 200, 1.2
DEAN_BAND = 0.12
WIN = (60, 76)                                   # sampled stretch of the channel, in H
_CACHE: dict = {}


def _channel(turbulence: str):
    m = B.new_model("2D", ["spf"], "stationary")
    m.global_defs.child("params").props["table"] = [
        {"name": "H", "expr": f"{H}[m]"}, {"name": "Lc", "expr": f"{LC}[m]"}, {"name": "Ub", "expr": "1[m/s]"}]
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="Lc", h="H")
    B.add_material(m, "Water, liquid", all_domains=True)
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="H", hmin="H/10")
    geo = build_geometry(m, display=False)
    m.create("mesh.distribution", mn, n=NY, ratio=str(GROW), symmetric=True).selection.entities = \
        geo.select("boundary", xmax=0)
    m.create("mesh.distribution", mn, n=NX).selection.entities = geo.select("boundary", ymax=0)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = turbulence                    # the setting the GUI offers
    B.add_feature(m, ph, "spf.inlet", geo.select("boundary", xmax=0), U0="Ub")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", xmin=LC))
    st = m.studies()[0]
    st.props["backend"] = "openfoam"
    st.props["nonconv"] = "keep"
    P = plan_case(m, st, study_steps(st)[0], analyse(m))
    nu = P.mu / P.rho
    m.global_defs.child("params").props["table"][2]["expr"] = f"{RE_B * nu / H!r}[m/s]"     # Re_b = Ub H / nu
    return m, st, nu


def _postprocess(inst, case, func):
    launcher = "foamPostProcess -solver incompressibleFluid" if inst.dialect.modular else "simpleFoam -postProcess"
    command = {"yPlus": "yPlusRAS"}.get(func, func) if inst.dialect.extend else f"{launcher} -func {func}"
    r = subprocess.run(inst.argv(f"{command} -latestTime", case), cwd=case, env=inst.env(),
                       capture_output=True, text=True, errors="replace", timeout=300)
    assert r.returncode == 0, r.stdout[-800:]
    return r.stdout


def _patch_vectors(path, patch):
    """The per-face vectors of a boundary patch of a written volVectorField."""
    with open(path, errors="replace") as f:
        text = f.read()
    body = text[text.index(f"    {patch}\n"):]
    rows = re.search(r"nonuniform List<vector>\s*\d+\s*\((.*?)\n\)\s*;", body, re.S).group(1)
    return np.array([[float(x) for x in ln.strip("() ").split()] for ln in rows.splitlines() if ln.strip()])


def _measure(turbulence: str) -> dict:
    """Solve the channel once per model and measure it (cached: the three tests share the runs)."""
    if turbulence in _CACHE:
        return _CACHE[turbulence]
    inst = find_openfoam()
    m, st, nu = _channel(turbulence)
    wd = tempfile.mkdtemp(prefix=f"es_foam6_{turbulence}_")
    (folder,) = StudyRunner(m, st, wd, None).run()
    sol = Solution(folder)
    case = os.path.join(folder, "foam")
    pm = PolyMesh(case)
    t = max((d for d in os.listdir(case) if re.fullmatch(r"\d+", d)), key=int)
    tdir = os.path.join(case, t)
    cc = pm.cell_centres
    p = _read_field(os.path.join(tdir, "p"), 1, pm.n_cells)
    U = _read_field(os.path.join(tdir, "U"), 3, pm.n_cells)
    sec = (cc[:, 0] > WIN[0] * H) & (cc[:, 0] < WIN[1] * H)
    xs = np.unique(np.round(cc[sec, 0], 12))
    pcol, ucol = [], []
    for x in xs:                                                   # y-integrals over each cell column (graded mesh)
        i = np.nonzero(sec & np.isclose(cc[:, 0], x))[0]
        i = i[np.argsort(cc[i, 1])]
        edges = np.concatenate([[0.0], (cc[i[1:], 1] + cc[i[:-1], 1]) / 2, [H]])
        w = np.diff(edges) / H
        pcol.append(float(w @ p[i]))
        ucol.append(float(w @ U[i, 0]))
    dpdx = np.polyfit(xs, pcol, 1)[0]                              # kinematic pressure gradient
    ub = float(np.mean(ucol))                                      # bulk velocity
    cf_dp = -dpdx * (H / 2) / (0.5 * ub ** 2)
    out = {"folder": folder, "meta": sol.meta, "nu": nu, "ub": ub, "re_b": ub * H / nu, "cf_dp": cf_dp,
           "log": open(os.path.join(folder, "solver.log"), errors="replace").read(), "iterations": None}
    if turbulence != "laminar":
        yp = _postprocess(inst, case, "yPlus")
        out["yplus"] = [(float(a), float(b), float(c)) for a, b, c in
                        re.findall(r"bnd\d+\s+y\+ : min(?: =|:) ([^\s,]+),? max(?: =|:) ([^\s,]+),? average(?: =|:) (\S+)", yp)]
    _postprocess(inst, case, "wallShearStress")
    wss = os.path.join(case, t, "wallShearStress")
    fc = pm.face_centres[pm.patch_faces("bnd2")]
    tau = _patch_vectors(wss, "bnd2")
    keep = (fc[:, 0] > WIN[0] * H) & (fc[:, 0] < WIN[1] * H)
    out["cf_wss"] = float(-tau[keep, 0].mean() / (0.5 * ub ** 2))
    # the log law at the first cell centre of the bottom wall, in the developed part (u_tau from the wall shear)
    utau = float(np.sqrt(-tau[keep, 0].mean()))
    near = np.nonzero(sec & (cc[:, 1] < H / 2) & (cc[:, 1] < 0.2 * H))[0]
    near = near[np.isclose(cc[near, 1], cc[near, 1].min())]
    yp1 = float(cc[near, 1].mean() * utau / nu)
    out["u_plus"] = (float(U[near, 0].mean() / utau), float(np.log(9.8 * yp1) / 0.41), yp1)
    _CACHE[turbulence] = out
    print(f"\n[{turbulence}] Re_b = {out['re_b']:.0f}  Cf(dp) = {cf_dp:.5f}  Cf(wallShearStress) = {out['cf_wss']:.5f}  "
          f"Dean = {_dean(out['re_b']):.5f}  status = {sol.meta['status']}  "
          f"u+/log-law/y+ = {out["u_plus"]}  y+ = {out.get('yplus')}  cells = {pm.n_cells}")
    return out


def _dean(re_b: float) -> float:
    return 0.073 * re_b ** -0.25


@pytest.mark.parametrize("model", ["k_epsilon", "k_omega_sst"])
def test_ras_channel_friction_follows_dean(openfoam, model):
    r = _measure(model)
    name = "kEpsilon" if model == "k_epsilon" else "kOmegaSST"
    assert re.search(rf"(?:RASModel|Selecting RAS turbulence model)\s+{name}\b", r["log"])
    assert r["meta"]["status"] == "converged", r["meta"]["diagnostics"]
    assert r["re_b"] == pytest.approx(RE_B, rel=1e-3)                       # the flow has the intended Reynolds number
    dean = _dean(r["re_b"])
    assert abs(r["cf_dp"] - dean) / dean < DEAN_BAND, (model, r["cf_dp"], dean)
    assert abs(r["cf_wss"] - dean) / dean < DEAN_BAND, (model, r["cf_wss"], dean)
    assert abs(r["cf_wss"] - r["cf_dp"]) / r["cf_dp"] < 0.05, (model, r["cf_wss"], r["cf_dp"])


@pytest.mark.parametrize("model", ["k_epsilon", "k_omega_sst"])
def test_ras_channel_first_cell_follows_the_log_law(openfoam, model):
    """u+ = ln(E y+) / kappa (kappa 0.41, E 9.8) at the first cell centre, within 8 % (the log-law constants alone
    differ by that much between textbooks)."""
    u_plus, law, yp1 = _measure(model)["u_plus"]
    assert 30 <= yp1 <= 300
    assert abs(u_plus - law) / law < 0.08, (model, u_plus, law, yp1)


def _check_openfoam_turbulence_results(r: dict, model: str):
    """Verify Studio turbulence results (spf.nuT, spf.muT, spf.om/ep, spf.yPlus, spf.u_tau) on the solved OpenFOAM
    channel against OpenFOAM's own yPlus and wallShearStress fields (called from existing openfoam tests)."""
    from elmerstudio.core import units
    sol = Solution(r["folder"])
    avail = {a: u for a, _l, u, _k in sol.available()}
    assert avail["spf.muT"] == "Pa*s" and avail["spf.nuT"] == "m^2/s"
    assert avail["spf.yPlus"] == "1" and avail["spf.u_tau"] == "m/s"
    assert avail["spf.k"] == "m^2/s^2"
    if model == "k_epsilon":
        assert avail["spf.ep"] == "m^2/s^3" and "spf.om" not in avail
    else:
        assert avail["spf.om"] == "1/s" and "spf.ep" not in avail
        with pytest.raises(units.ExprError):
            sol.evaluate("spf.ep", 0)
    rho = sol.meta["foam"]["rho"]
    nuT = sol.evaluate("spf.nuT", 0)
    muT = sol.evaluate("spf.muT", 0)
    assert np.all(np.isfinite(nuT)) and float(np.max(nuT)) > 0.0
    assert np.allclose(muT, rho * nuT, rtol=1e-12)
    # Wall y+ and u_tau averaged on walls match OpenFOAM's yPlus and wallShearStress
    yp_vals = sol.evaluate("spf.yPlus", 0)
    ut_vals = sol.evaluate("spf.u_tau", 0)
    finite = np.isfinite(yp_vals)
    assert finite.any() and (~finite).any()                                 # defined on walls only, NaN in interior
    yp_of_avg = float(np.mean([avg for _lo, _hi, avg in r["yplus"]]))
    wall_bnds = [b for b in sorted(sol.topo.bnd) if np.all(np.isfinite(yp_vals[sol._node_mask("boundary", [b])]))]
    assert len(wall_bnds) == 2
    yp_studio = sol.integrate("spf.yPlus", 0, "boundary", wall_bnds, average=True)
    assert abs(yp_studio - yp_of_avg) / yp_of_avg < 0.05, (model, yp_studio, yp_of_avg)
    ut_expected = float(np.sqrt(r["cf_wss"] * 0.5 * r["ub"] ** 2))
    ut_mid = float(sol.point_eval("spf.u_tau", 0, [[68.0 * H, 0.0]])[0])
    assert abs(ut_mid - ut_expected) / ut_expected < 0.05, (model, ut_mid, ut_expected)
    assert not any("y+" in w for w in (sol.meta.get("warnings") or []))
    # Solver log in foam/ must still hold the solver's iterations (not overwritten by post-processing)
    case = os.path.join(r["folder"], "foam")
    # (on foam-extend Studio runs its own copy, simpleFoamWithConservativeStress)
    solver_logs = [fn for fn in os.listdir(case) if fn.startswith(("log.simpleFoam", "log.foamRun"))]
    assert solver_logs, os.listdir(case)
    slog = open(os.path.join(case, solver_logs[0]), errors="replace").read()
    assert "-postProcess" not in slog.splitlines()[0], slog.splitlines()[:5]
    assert "Solving for U" in slog and "Time =" in slog
    assert any(os.path.isfile(os.path.join(case, fn)) for fn in ("log.yPlus", "log.yPlusRAS"))
    assert os.path.isfile(os.path.join(case, "log.wallShearStress"))


@pytest.mark.parametrize("model", ["k_epsilon", "k_omega_sst"])
def test_ras_channel_wall_yplus_is_in_the_wall_function_range(openfoam, model):
    r = _measure(model)
    yp = r["yplus"]
    assert len(yp) == 2                                                     # both walls, read from OpenFOAM's yPlus
    for lo, hi, avg in yp:
        assert 30 <= lo and hi <= 300, (model, lo, hi, avg)
    _check_openfoam_turbulence_results(r, model)


def test_laminar_channel_friction_is_far_from_dean(openfoam):
    """Negative control: with no turbulence model the same channel has a much lower Cf, outside Dean's band,
    and Studio offers no turbulence results."""
    from elmerstudio.core import units
    lam, ras = _measure("laminar"), _measure("k_epsilon")
    dean = _dean(lam["re_b"])
    assert lam["re_b"] == pytest.approx(RE_B, rel=1e-3)
    # the wall shear itself (the pressure gradient also carries the laminar flow's still-developing core)
    assert abs(lam["cf_wss"] - dean) / dean > DEAN_BAND
    assert lam["cf_wss"] < 0.5 * dean, (lam["cf_wss"], dean)
    assert ras["cf_wss"] > 2 * lam["cf_wss"], (ras["cf_wss"], lam["cf_wss"])
    assert "RASModel" not in lam["log"] and "Solving for epsilon" not in lam["log"]
    sol = Solution(lam["folder"])
    avail = {a for a, *_ in sol.available()}
    for name in ("spf.k", "spf.ep", "spf.om", "spf.muT", "spf.nuT", "spf.yPlus", "spf.u_tau"):
        assert name not in avail, name
        with pytest.raises(units.ExprError):
            sol.evaluate(name, 0)
