"""Issue #6: OpenFOAM complete — RANS, axisymmetric wedge, MPI parallel dictionaries.

The dictionary tests need no OpenFOAM install.  The two live OpenFOAM solves use the ``openfoam``
fixture, which skips when OpenFOAM is not installed.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.builder import study_steps
from elmerstudio.core.backends.openfoam import dicts
from elmerstudio.core.backends.openfoam.blocks import analyse, block_mesh_dict
from elmerstudio.core.backends.openfoam.case import (FoamPlan, check_model, plan_case, write_case,
                                                     _decompose_par_dict)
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
        st.props["np"] = nproc                       # the study's Number of MPI processes (also the Elmer path's)
    return m, geo, st


def _run_foam(m, st):
    wd = tempfile.mkdtemp(prefix="es_foam6_")
    return [Solution(f) for f in StudyRunner(m, st, wd, None).run()]


# --------------------------------------------------------------------- dictionaries (no OpenFOAM needed)
def test_turbulence_properties_ras_models():
    for tm, expected in (("k_epsilon", "kEpsilon"), ("k_omega_sst", "kOmegaSST")):
        P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm)
        text = P.dialect.constant(P)["turbulenceProperties"]
        assert "simulationType  RAS;" in text
        assert f"RASModel      {expected};" in text
        assert "turbulence    on;" in text
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar")
    assert "simulationType  laminar;" in P.dialect.constant(P)["turbulenceProperties"]
    assert "RAS" not in P.dialect.constant(P)["turbulenceProperties"]


def test_decompose_par_dict():
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar", nproc=4)
    text = _decompose_par_dict(P)
    assert "numberOfSubdomains 4;" in text
    assert "method             scotch;" in text
    assert "n                (4 1 1);" in text
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="laminar", nproc=2)
    assert "method             simple;" in _decompose_par_dict(P)


# --------------------------------------------------------------------- settings reachable from the GUI (issue #6, item 1)
def test_turbulence_settings_are_props_of_the_laminar_flow_interface():
    """The settings window builds its fields from the node type's Props: a key read with .get() but defined by no
    Prop can never be set by the user."""
    from elmerstudio.core.model import node_type
    props = {p.key: p for p in node_type("physics.spf").props}
    tm = props["turbulence_model"]
    assert tm.kind == "choice" and [c[0] for c in tm.choices] == ["laminar", "k_epsilon", "k_omega_sst"]
    assert tm.default == "laminar"
    assert props["turb_intensity"].default == "0.05" and props["turb_length"].default == ""
    # intensity and length scale only matter (and only show) once a RANS model is chosen
    assert not props["turb_intensity"].visible({"turbulence_model": "laminar"})
    assert props["turb_intensity"].visible({"turbulence_model": "k_epsilon"})
    assert props["turb_length"].visible({"turbulence_model": "k_omega_sst"})


def test_every_turbulence_choice_in_the_settings_reaches_the_plan():
    from elmerstudio.core.model import node_type
    choices = [c[0] for c in next(p for p in node_type("physics.spf").props if p.key == "turbulence_model").choices]
    for value in choices:
        m, _g, st = _channel_model()
        ph = m.component.child("physics.spf")
        assert ph.props["turbulence_model"] == "laminar"                 # a new interface starts laminar
        ph.props["turbulence_model"] = value
        P = plan_case(m, st, study_steps(st)[0], analyse(m))
        assert P.turbulence == (None if value == "laminar" else value)


def test_turbulence_intensity_and_length_scale_reach_the_plan():
    import pytest
    from elmerstudio.core.backends.openfoam.case import FoamRefusal
    m, _g, st = _channel_model(turbulence="k_epsilon")
    ph = m.component.child("physics.spf")
    ph.props.update({"turb_intensity": "0.1", "turb_length": "H/10"})
    P = plan_case(m, st, study_steps(st)[0], analyse(m))
    assert P.turb_intensity == pytest.approx(0.1) and P.turb_length == pytest.approx(H / 10)
    ph.props["turb_length"] = ""
    assert plan_case(m, st, study_steps(st)[0], analyse(m)).turb_length is None
    ph.props["turb_intensity"] = "0"
    with pytest.raises(FoamRefusal, match="intensity"):
        plan_case(m, st, study_steps(st)[0], analyse(m))


def test_openfoam_uses_the_studys_mpi_setting_and_no_duplicate():
    """One decision, one setting: the study's Number of MPI processes (np), as the Elmer path reads it."""
    from elmerstudio.core.model import node_type
    assert "np" in {p.key for p in node_type("study").props}
    assert not [k for k in ("study.stationary", "study.time", "study.eigen", "study.freq")
                if "nproc" in {p.key for p in node_type(k).props}], "a second, step-level process count"
    m, _g, st = _channel_model(nproc=2)
    step = study_steps(st)[0]
    assert plan_case(m, st, step, analyse(m)).nproc == 2
    step.props["nproc"] = "4"                                              # a stale per-step key is not a setting
    assert plan_case(m, st, step, analyse(m)).nproc == 2
    st.props["np"] = 1
    assert plan_case(m, st, step, analyse(m)).nproc == 1

# --------------------------------------------------------------------- RANS boundary conditions (issue #6, item 2)
def _specs():
    """A 2D channel's patches as write_fields sees them: inlet 1 (U = 0.1 m/s on 4 faces, H = 0.01 m), wall 2, wall 3,
    outlet 4 (pressure), and a symmetry patch 5."""
    nf = 4
    ex = {"extent": np.array([0.0, 0.01, 0.001])}
    return {1: {"kind": "inlet_normal", "faces": np.arange(nf), "U": np.tile([0.1, 0.0, 0.0], (nf, 1)), **ex},
            2: {"kind": "wall", "faces": np.arange(nf), **ex}, 3: {"kind": "wall", "faces": np.arange(nf), **ex},
            4: {"kind": "pressure", "faces": np.arange(nf), "p": np.zeros(nf), **ex},
            5: {"kind": "symmetry", "faces": np.arange(nf), **ex}}


def _patch(text, b):
    """The body of patch bnd<b> in a boundaryField."""
    i = text.index(f"bnd{b}")
    return text[i:text.index("}", i)]


def test_ras_boundary_conditions_follow_the_esi_conventions(tmp_path):
    from elmerstudio.core.backends.openfoam.case import _turbulence_fields
    I, Ub, Hc, Cmu = 0.05, 0.1, 0.01, 0.09
    k = 1.5 * (Ub * I) ** 2
    L = 0.07 * Hc
    for tm, sec, want_sec in (("k_epsilon", "epsilon", Cmu ** 0.75 * k ** 1.5 / L),
                              ("k_omega_sst", "omega", k ** 0.5 / (Cmu ** 0.25 * L))):
        d = tmp_path / tm
        d.mkdir()
        P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm, turb_intensity=I)
        _turbulence_fields(P, str(d), 4, _specs(), "", 0.0)
        txt = {n: dicts.read_text(str(d / n)) for n in ("k", sec, "nut")}
        num = lambda s, key: float(s.split(key)[1].split(";")[0].split()[-1])          # noqa: E731
        # inlet: derived from the intensity and the length scale, not an arbitrary constant
        assert abs(num(_patch(txt["k"], 1), "value") - k) < 1e-5 * k
        assert abs(num(_patch(txt[sec], 1), "uniform") - want_sec) < 1e-4 * want_sec
        # wall functions, the ones OpenFOAM's tutorials use
        assert "type kqRWallFunction;" in _patch(txt["k"], 2)
        assert f"type {sec}WallFunction;" in _patch(txt[sec], 3)
        assert "type nutkWallFunction;" in _patch(txt["nut"], 2)
        # nut is calculated from k and epsilon|omega at inlet and outlet; the open outlet lets k, epsilon|omega
        # leave by zero gradient when the flow leaves and take the inlet value when it comes in
        for b in (1, 4):
            assert "type calculated;" in _patch(txt["nut"], b), (tm, b)
        assert "type inletOutlet;" in _patch(txt["k"], 4) and "type inletOutlet;" in _patch(txt[sec], 4)
        assert "type symmetryPlane;" in _patch(txt["k"], 5)
        # the initial fields start from the inlet state
        assert abs(num(txt["k"], "internalField   uniform") - k) < 1e-6 * k


def test_ras_inlet_turbulence_follows_the_user_intensity_and_length_scale(tmp_path):
    from elmerstudio.core.backends.openfoam.case import turbulence_scales
    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_epsilon", turb_intensity=0.1, turb_length=0.002)
    s = turbulence_scales(P, _specs())
    k = 1.5 * (0.1 * 0.1) ** 2
    assert abs(s["k"] - k) < 1e-15 and s["L"] == 0.002
    assert abs(s["epsilon"] - 0.09 ** 0.75 * k ** 1.5 / 0.002) < 1e-12
    assert abs(s["omega"] - k ** 0.5 / (0.09 ** 0.25 * 0.002)) < 1e-9
    P.turb_length = None                                         # default: 7 % of the channel height
    assert abs(turbulence_scales(P, _specs())["L"] - 0.07 * 0.01) < 1e-15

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
    assert re.search(r"(?:RASModel|Selecting RAS turbulence model)\s+kEpsilon\b", _solver_log(folder)) and "Solving for epsilon" in _solver_log(folder), \
        "the solver did not run kEpsilon (laminar flow also converges and would pass the checks below)"
    sol = Solution(folder)
    assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
    i = sol.frame_index("last")
    U = np.asarray(sol.names(i)["spf_u_vec"])
    assert np.linalg.norm(U, axis=1).max() > 1e-3, "RANS channel produced no flow"


def test_parallel_decompose_and_reconstruct(openfoam):
    """A steady parallel run gives the serial run's fields (same mesh, same SIMPLE iteration count: the partition
    changes only the linear solver's round-off), so decomposePar, mpirun and reconstructPar are checked against the
    solution, not against "something non-zero"."""
    fields = []
    for nproc in (1, 2):
        m, _g, st = _channel_model(turbulence="laminar", nproc=nproc)
        (sol,) = _run_foam(m, st)
        assert sol.meta["status"] == "converged", sol.meta["diagnostics"]
        i = sol.frame_index("last")
        fields.append((np.asarray(sol.names(i)["p"]), np.asarray(sol.names(i)["u"])))
    (ps, us), (pp, up) = fields
    assert np.abs(ps).max() > 1e-3, "the serial channel has no pressure drop"
    assert ps.shape == pp.shape
    assert np.allclose(pp, ps, rtol=1e-3, atol=1e-6 * np.abs(ps).max()), np.abs(pp - ps).max()
    assert np.allclose(up, us, rtol=1e-3, atol=1e-6 * np.abs(us).max()), np.abs(up - us).max()


def test_mpi_command_construction():
    from elmerstudio.core.backends.openfoam.runner import mpi_command
    assert mpi_command("simpleFoam", 1) == "simpleFoam"                     # serial: no mpirun
    cmd = mpi_command("pimpleFoam", 4)
    assert cmd.startswith("mpirun ") and cmd.endswith(" -np 4 pimpleFoam -parallel")
    assert "--oversubscribe" in cmd and "open mpi" in cmd                   # only where mpirun is Open MPI


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="needs a POSIX bash")
@pytest.mark.parametrize("version_text, flagged", [("mpirun (Open MPI) 4.1.6", True), ("HYDRA build details:", False)])
def test_mpi_command_adds_oversubscribe_only_for_open_mpi(tmp_path, version_text, flagged):
    """Run the command line with a stand-in mpirun that prints its arguments."""
    import subprocess
    from elmerstudio.core.backends.openfoam.runner import mpi_command
    fake = tmp_path / "mpirun"
    fake.write_text(f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "{version_text}"; else echo "$@"; fi\n')
    fake.chmod(0o755)
    out = subprocess.run(["bash", "-c", mpi_command("simpleFoam", 8)], capture_output=True, text=True,
                         env=dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}"))
    assert out.stdout.split() == (["--oversubscribe"] if flagged else []) + ["-np", "8", "simpleFoam", "-parallel"]


def test_parallel_run_with_more_ranks_than_cores(openfoam):
    """Open MPI stops with "not enough slots available" when asked for more ranks than the machine has."""
    nproc = max(os.cpu_count() or 1, 4) + 2
    m, _g, st = _channel_model(turbulence="laminar", nproc=nproc)
    # ten SIMPLE iterations are enough to prove the ranks started and were reconstructed (oversubscribed ranks
    # busy-wait: a converged run takes a quarter of an hour); the study keeps the unconverged result
    B.ensure_solver_configs(m, st).children[0].props["nl_maxit"] = 10
    st.props["nonconv"] = "keep"
    (folder,) = _run_folders(m, st)
    log = _solver_log(folder)
    assert "Starting time loop" in log, log[-600:]
    assert "not enough slots" not in log
    sol = Solution(folder)
    assert len(sol.frames) == 1 and np.isfinite(np.asarray(sol.names(0)["p"])).all()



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


def test_turbulence_convection_schemes_steady_bounded_transient_not():
    """simpleFoam: bounded Gauss; pimpleFoam: the unbounded limitedLinear that ESI's pimpleFoam RAS tutorials use
    for k, epsilon and omega ("bounded" removes div(phi) from a steady equation and has no place in a transient one)."""
    from elmerstudio.core.backends.openfoam.case import _schemes
    for tm, q in (("k_epsilon", "epsilon"), ("k_omega_sst", "omega")):
        steady = _schemes(FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm))
        assert f"div(phi,k)      bounded Gauss linearUpwind grad(k);" in steady
        assert f"div(phi,{q})" in steady and f"bounded Gauss linearUpwind grad({q});" in steady
        trans = _schemes(FoamPlan("spf", "pimpleFoam", True, {}, sdim=2, turbulence=tm))
        assert "div(phi,k)      Gauss limitedLinear 1;" in trans, trans
        assert f"div(phi,{q})" in trans and f"Gauss limitedLinear 1;" in trans
        assert "bounded" not in trans

def test_k_omega_sst_channel_runs_the_sst_model(openfoam):
    m, _g, st = _channel_model(turbulence="k_omega_sst")
    (folder,) = _run_folders(m, st)
    log = _solver_log(folder)
    assert re.search(r"(?:RASModel|Selecting RAS turbulence model)\s+kOmegaSST\b", log) and "Solving for omega" in log     # RANS really ran, not laminar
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
    assert ("foamRun" if openfoam.dialect.modular else "pimpleFoam") in log and "Solving for epsilon" in log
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
    assert "reconstructPar" not in str(e.value) and ("foamRun" if openfoam.dialect.modular else "simpleFoam") in str(e.value), str(e.value)


def test_parallel_transient_returns_every_output_time(openfoam):
    """reconstructPar -latestTime left only the last time, so a transient parallel run 'wrote no result'."""
    def frames(nproc):
        m, _g, st = _channel_model(nproc=nproc)
        B.add_step(m, st, "time")
        study_steps(st)[0].enabled = False
        step = study_steps(st)[0]
        step.props.update({"times": "range(0,0.01,0.05)", "substeps": 2})
        (folder,) = _run_folders(m, st)
        return Solution(folder)
    ser, par = frames(1), frames(2)
    assert len(par.frames) == len(ser.frames) > 1
    assert np.allclose(par.names(len(par.frames) - 1)["u"], ser.names(len(ser.frames) - 1)["u"], atol=1e-6)
