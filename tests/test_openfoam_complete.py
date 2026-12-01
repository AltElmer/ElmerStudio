"""Issue #6: OpenFOAM complete — RANS, axisymmetric wedge, MPI parallel dictionaries.

The dictionary tests need no OpenFOAM install.  The two live OpenFOAM solves use the ``openfoam``
fixture, which skips when OpenFOAM is not installed.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from elmerstudio.core import builder as B
from elmerstudio.core.builder import study_steps
from elmerstudio.core.backends.openfoam import dicts
from elmerstudio.core.backends.openfoam.blocks import analyse, block_mesh_dict
from elmerstudio.core.backends.openfoam.case import (FoamPlan, check_model, plan_case, write_case,
                                                     _decompose_par_dict, _turbulence_properties)
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner

H = 0.01
UB = 0.1
Lc = 0.1


def _channel_model(axi=False, turbulence="laminar", nproc=1):
    """2D channel H x Lc, uniform inlet Ub, pressure outlet, optional axisymmetric wedge."""
    m = B.new_model("2D", ["spf"], "stationary")
    m.global_defs.child("params").props["table"] = [
        {"name": "H", "expr": f"{H}[m]"}, {"name": "Ub", "expr": f"{UB}[m/s]"},
        {"name": "Lc", "expr": f"{Lc}[m]"}, {"name": "h_el", "expr": "H/8[m]"}]
    g = m.component.child("geometry")
    if axi:
        m.component.props["sdim"] = "2Daxi"
    m.create("geom.rectangle", g, index=0, w="Lc", h="H")
    B.add_material(m, "Water, liquid", all_domains=True)
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="h_el", hmin="h_el/10")
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = turbulence
    b_in = geo.select("boundary", xmax=0)
    b_out = geo.select("boundary", xmin=Lc)
    B.add_feature(m, ph, "spf.inlet", b_in, U0="Ub")
    B.add_feature(m, ph, "spf.outlet", b_out)
    st = m.studies()[0]
    st.props["backend"] = "openfoam"
    if nproc > 1:
        study_steps(st)[0].props["nproc"] = str(nproc)
    return m, geo, st


def _run_foam(m, st):
    wd = tempfile.mkdtemp(prefix="es_foam6_")
    return [Solution(f) for f in StudyRunner(m, st, wd, None).run()]


# --------------------------------------------------------------------- dictionaries (no OpenFOAM needed)
def test_turbulence_properties_ras_models():
    for tm, expected in (("k_epsilon", "kEpsilon"), ("k_omega_sst", "kOmegaSST")):
        P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm)
        text = _turbulence_properties(P)
        assert "simulationType  RAS;" in text
        assert f"RASModel      {expected};" in text
        assert "turbulence    on;" in text
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar")
    assert "simulationType  laminar;" in _turbulence_properties(P)
    assert "RAS" not in _turbulence_properties(P)


def test_decompose_par_dict():
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar", nproc=4)
    text = _decompose_par_dict(P)
    assert "numberOfSubdomains 4;" in text
    assert "method             scotch;" in text
    assert "n                (4 1 1);" in text
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar", nproc=2)
    assert "method             simple;" in _decompose_par_dict(P)


# --------------------------------------------------------------------- geometry / mesh
def test_axisymmetric_component_is_refused():
    """The wedge mesh is not implemented: blockMesh emitted flat z-faces, which OpenFOAM v2606 rejects
    ("wedge wedgeLower plane aligns with a coordinate plane"), so axisymmetric studies must be refused up front."""
    from elmerstudio.core.backends.openfoam.blocks import BlockRefusal
    import pytest
    m, _g, st = _channel_model(axi=True)
    assert "axisymmetric" in check_model(m, st)
    with pytest.raises(BlockRefusal, match="axisymmetric"):
        analyse(m)


def test_plan_case_writes_decompose_par_dict(tmp_path):
    m, _g, st = _channel_model(turbulence="k_omega_sst", nproc=4)
    layout = analyse(m)
    step = study_steps(st)[0]
    P = plan_case(m, st, step, layout)
    assert P.turbulence == "k_omega_sst"
    assert P.nproc == 4
    case = str(tmp_path / "case")
    write_case(P, layout, case)
    tp = dicts.read_text(os.path.join(case, "constant", "turbulenceProperties"))
    assert "simulationType  RAS;" in tp and "RASModel      kOmegaSST;" in tp
    dp = dicts.read_text(os.path.join(case, "system", "decomposeParDict"))
    assert "numberOfSubdomains 4;" in dp
    assert "method             scotch;" in dp


# --------------------------------------------------------------------- live OpenFOAM solves
def test_ras_channel_converges(openfoam):
    m, _g, st = _channel_model(turbulence="k_epsilon")
    (folder,) = _run_folders(m, st)
    assert "RASModel        kEpsilon;" in _solver_log(folder) and "Solving for epsilon" in _solver_log(folder), \
        "the solver did not run kEpsilon (laminar flow also converges and would pass the checks below)"
    sol = Solution(folder)
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    i = sol.frame_index("last")
    U = np.asarray(sol.names(i)["spf_u_vec"])
    assert np.linalg.norm(U, axis=1).max() > 1e-3, "RANS channel produced no flow"


def test_parallel_decompose_and_reconstruct(openfoam):
    m, _g, st = _channel_model(turbulence="laminar", nproc=2)
    (sol,) = _run_foam(m, st)
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    i = sol.frame_index("last")
    p = np.asarray(sol.names(i)["p"])
    assert np.abs(p).max() > 1e-3, "parallel channel produced no pressure drop"


# --------------------------------------------------------------------- audit regressions (found by running real OpenFOAM v2606)
def _run_folders(m, st):
    wd = tempfile.mkdtemp(prefix="es_foam6_")
    return StudyRunner(m, st, wd, None).run()


def _solver_log(folder):
    with open(os.path.join(folder, "solver.log"), errors="replace") as f:
        return f.read()


def test_k_omega_sst_schemes_have_wall_dist():
    """OpenFOAM's kOmegaSST reads fvSchemes/wallDist/method at start-up and aborts without it."""
    from elmerstudio.core.backends.openfoam.case import _schemes
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_omega_sst")
    assert "wallDist\n{\n    method          meshWave;" in _schemes(P)
    assert "wallDist" not in _schemes(FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=None))


def test_k_omega_sst_channel_runs_the_sst_model(openfoam):
    m, _g, st = _channel_model(turbulence="k_omega_sst")
    (folder,) = _run_folders(m, st)
    log = _solver_log(folder)
    assert "RASModel        kOmegaSST;" in log and "Solving for omega" in log     # RANS really ran, not laminar
    assert Solution(folder).meta["status"] == "converged"


def test_transient_ras_solves_turbulence_fields(openfoam):
    """pimpleFoam needs k/epsilon (and the Final variants) in fvSolution/solvers."""
    m, _g, st = _channel_model(turbulence="k_epsilon")
    B.add_step(m, st, "time")
    study_steps(st)[0].enabled = False
    step = study_steps(st)[0]
    step.props.update({"times": "range(0,0.01,0.05)", "substeps": 2})
    (folder,) = _run_folders(m, st)
    log = _solver_log(folder)
    assert "pimpleFoam" in log and "Solving for epsilon" in log
    assert Solution(folder).meta["status"] == "converged"


def test_ras_field_dimensions(tmp_path):
    """k [m2/s2], epsilon [m2/s3], omega [1/s], nut [m2/s]: OpenFOAM aborts on any other dimension set."""
    from elmerstudio.core.backends.openfoam.case import _turbulence_fields
    want = {"k_epsilon": {"k": "[0 2 -2 0 0 0 0]", "epsilon": "[0 2 -3 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]"},
            "k_omega_sst": {"k": "[0 2 -2 0 0 0 0]", "omega": "[0 0 -1 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]"}}
    for tm, fields in want.items():
        d = tmp_path / tm
        d.mkdir()
        _turbulence_fields(FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm), str(d), 10, {}, "")
        for name, dims in fields.items():
            assert f"dimensions      {dims};" in dicts.read_text(str(d / name)), (tm, name)


def test_parallel_solver_failure_is_reported_as_the_solvers(openfoam, monkeypatch):
    """A failing parallel solver must be reported as such, not as the reconstructPar that follows it."""
    import pytest
    from elmerstudio.core.backends.openfoam.runner import FoamStudy
    real = FoamStudy._run

    def broken(self, command, *a, **k):
        if command.startswith("mpirun"):
            command += " -noSuchOption"             # a real OpenFOAM failure, exit code != 0
        return real(self, command, *a, **k)
    monkeypatch.setattr(FoamStudy, "_run", broken)
    m, _g, st = _channel_model(nproc=2)
    with pytest.raises(RuntimeError) as e:
        _run_folders(m, st)
    assert "reconstructPar" not in str(e.value) and "simpleFoam" in str(e.value), str(e.value)


def test_parallel_transient_returns_every_output_time(openfoam):
    """reconstructPar -latestTime left only the last time, so a transient parallel run 'wrote no result'."""
    def frames(nproc):
        m, _g, st = _channel_model(nproc=nproc)
        B.add_step(m, st, "time")
        study_steps(st)[0].enabled = False
        step = study_steps(st)[0]
        step.props.update({"times": "range(0,0.01,0.05)", "substeps": 2, "nproc": str(nproc)})
        (folder,) = _run_folders(m, st)
        return Solution(folder)
    ser, par = frames(1), frames(2)
    assert len(par.frames) == len(ser.frames) > 1
    assert np.allclose(par.names(len(par.frames) - 1)["u"], ser.names(len(ser.frames) - 1)["u"], atol=1e-6)
