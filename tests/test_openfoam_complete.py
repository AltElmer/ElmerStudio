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
def test_blockmesh_refuses_an_axisymmetric_component():
    """An axisymmetric model needs a wedge: OpenFOAM rejects flat z-faces ("wedge plane aligns with a coordinate plane").
    The component's own mesh becomes one (gmshmesh.py); blockMesh refuses."""
    from elmerstudio.core.backends.openfoam.blocks import BlockRefusal
    import pytest
    m, _g, st = _channel_model(axi=True)
    assert check_model(m, st) is None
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
    """simpleFoam: bounded upwind, which does not swing where the inlet meets a wall; pimpleFoam: the unbounded limitedLinear that ESI's pimpleFoam RAS tutorials use
    for k, epsilon and omega ("bounded" removes div(phi) from a steady equation and has no place in a transient one)."""
    from elmerstudio.core.backends.openfoam.case import _schemes
    for tm, q in (("k_epsilon", "epsilon"), ("k_omega_sst", "omega")):
        steady = _schemes(FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence=tm))
        assert "div(phi,k)      bounded Gauss upwind;" in steady
        assert f"div(phi,{q})" in steady and steady.count("bounded Gauss upwind;") == 2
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


# ------------------------------------------------------------------ turbulence results & postprocess (no OpenFOAM)
def _write_foam_vol_field(path: str, cls: str, obj: str, dims: str, internal: str, patches: dict[str, str]):
    body = "".join(f"    {name}\n    {{\n        {val}\n    }}\n" for name, val in patches.items())
    dicts.write(path, dicts.header(cls, obj, "100")
                + f"dimensions      {dims};\n\ninternalField   {internal};\n\nboundaryField\n{{\n{body}}}\n")


def _synthetic_foam_case(tmp_path, turbulence: str | None, yp_val: float = 65.0):
    """Build a real 2D OpenFOAM polyMesh (via gmshmesh, no OpenFOAM binary needed) and synthetic time 100/ fields."""
    from elmerstudio.core.backends.openfoam import gmshmesh
    from elmerstudio.core.backends.openfoam.case import write_fields
    from elmerstudio.core.backends.openfoam.convert import MeshConverter
    from elmerstudio.core.results import topology_to_npz, write_solution_meta

    m, geo, st = _channel_model(turbulence=turbulence or "laminar")
    st.props["foam_mesh"] = "component"
    layout = gmshmesh.lay_out(m, st)
    P = plan_case(m, st, study_steps(st)[0], layout)
    case = str(tmp_path / "foam")
    pm = gmshmesh.write_mesh(layout, case, P.patch_types)
    specs = write_fields(P, pm, case, "0")
    topo, pmap = gmshmesh.topology(layout)
    tdir = os.path.join(case, "100")
    os.makedirs(tdir, exist_ok=True)

    nc = pm.n_cells
    p_all = {f"bnd{b}": "type zeroGradient;" for b in sorted(specs)}
    p_all["frontAndBack"] = "type empty;"
    _write_foam_vol_field(os.path.join(tdir, "U"), "volVectorField", "U", "[0 1 -1 0 0 0 0]",
                          "uniform (1 0 0)", {**p_all, **{f"bnd{b}": "type fixedValue; value uniform (0 0 0);"
                                                          for b, s in specs.items() if s["kind"] == "wall"}})
    _write_foam_vol_field(os.path.join(tdir, "p"), "volScalarField", "p", "[0 2 -2 0 0 0 0]",
                          "uniform 0", p_all)
    if turbulence:
        # Deliberately set nut != 0.09*k^2/epsilon so tests prove Studio reads OpenFOAM's nut, not a second formula!
        k_val, ep_val, om_val, nut_val = 0.5, 10.0, 222.0, 0.012345
        p_k = {**p_all, **{f"bnd{b}": f"type kqRWallFunction; value uniform {k_val};"
                           for b, s in specs.items() if s["kind"] == "wall"}}
        _write_foam_vol_field(os.path.join(tdir, "k"), "volScalarField", "k", "[0 2 -2 0 0 0 0]",
                              f"uniform {k_val}", p_k)
        if turbulence == "k_epsilon":
            p_ep = {**p_all, **{f"bnd{b}": f"type epsilonWallFunction; value uniform {ep_val};"
                                for b, s in specs.items() if s["kind"] == "wall"}}
            _write_foam_vol_field(os.path.join(tdir, "epsilon"), "volScalarField", "epsilon", "[0 2 -3 0 0 0 0]",
                                  f"uniform {ep_val}", p_ep)
        else:
            p_om = {**p_all, **{f"bnd{b}": f"type omegaWallFunction; value uniform {om_val};"
                                for b, s in specs.items() if s["kind"] == "wall"}}
            _write_foam_vol_field(os.path.join(tdir, "omega"), "volScalarField", "omega", "[0 0 -1 0 0 0 0]",
                                  f"uniform {om_val}", p_om)
        p_nut = {**p_all, **{f"bnd{b}": f"type nutkWallFunction; value uniform {nut_val};"
                             for b, s in specs.items() if s["kind"] == "wall"}}
        _write_foam_vol_field(os.path.join(tdir, "nut"), "volScalarField", "nut", "[0 2 -1 0 0 0 0]",
                              f"uniform {nut_val}", p_nut)
        # Nonuniform yPlus and wallShearStress on wall patches
        p_yp, p_wss = dict(p_all), dict(p_all)
        for b, s in sorted(specs.items()):
            if s["kind"] == "wall":
                nf = len(s["faces"])
                p_yp[f"bnd{b}"] = f"type calculated; value {dicts.field_value(np.full(nf, yp_val), nf)};"
                tau = np.tile(np.array([-0.16, 0.0, 0.0]), (nf, 1))        # |tau_w/rho| = 0.16 -> u_tau = 0.4 m/s
                p_wss[f"bnd{b}"] = f"type calculated; value {dicts.field_value(tau, nf)};"
        _write_foam_vol_field(os.path.join(tdir, "yPlus"), "volScalarField", "yPlus", "[0 0 0 0 0 0 0]",
                              "uniform 0", p_yp)
        _write_foam_vol_field(os.path.join(tdir, "wallShearStress"), "volVectorField", "wallShearStress",
                              "[0 2 -2 0 0 0 0]", "uniform (0 0 0)", p_wss)

    folder = str(tmp_path / "sol")
    os.makedirs(os.path.join(folder, "results"), exist_ok=True)
    topology_to_npz(topo, os.path.join(folder, "mesh.npz"))
    conv = MeshConverter(P, pm, specs, topo, pmap)
    arr = conv.convert_time(tdir)
    conv.write_vtu(arr, os.path.join(folder, "results", "case_t0001.vtu"))
    meta = {"kind": "study.stationary", "physics": ["spf"], "axi": False, "backend": "openfoam",
            "status": "converged", "foam": {"rho": P.rho}}
    if turbulence:
        meta["turbulence"] = {"model": turbulence, "backend": "openfoam", "rho": P.rho}
    write_solution_meta(folder, meta)
    walls = [b for b, s in sorted(specs.items()) if s["kind"] == "wall"]
    return Solution(folder), P, walls


def test_openfoam_turbulence_fields_converted_from_solver_output(tmp_path):
    """OpenFOAM results come from the solver's own fields (nut, omega, yPlus, wallShearStress), not a second formula,
    and k-omega SST exposes spf.om (1/s) without exposing spf.ep."""
    from elmerstudio.core import units
    from elmerstudio.core.results import turbulence_yplus_warning

    for model in ("k_epsilon", "k_omega_sst"):
        sol, P, walls = _synthetic_foam_case(tmp_path / model, model, yp_val=65.0)
        avail = {a: u for a, _l, u, _k in sol.available()}
        assert avail["spf.muT"] == "Pa*s" and avail["spf.nuT"] == "m^2/s"
        assert avail["spf.yPlus"] == "1" and avail["spf.u_tau"] == "m/s"
        assert avail["spf.k"] == "m^2/s^2"
        if model == "k_epsilon":
            assert avail["spf.ep"] == "m^2/s^3" and "spf.om" not in avail
        else:
            assert avail["spf.om"] == "1/s" and "spf.ep" not in avail
            assert np.allclose(sol.evaluate("spf.om", 0), 222.0, rtol=1e-6)
            with pytest.raises(units.ExprError):
                sol.evaluate("spf.ep", 0)
        # nut = 0.012345 (deliberately != 0.09*0.5^2/10 = 0.00225) proves OpenFOAM's own nut is used
        nuT = sol.evaluate("spf.nuT", 0)
        muT = sol.evaluate("spf.muT", 0)
        assert np.allclose(nuT, 0.012345, rtol=1e-6)
        assert np.allclose(muT, P.rho * 0.012345, rtol=1e-6)
        # Wall y+ and u_tau on walls, NaN in interior; point_eval on wall midpoint; wall average
        wmask = sol._node_mask("boundary", walls)
        assert np.allclose(sol.evaluate("spf.yPlus", 0)[wmask], 65.0, rtol=1e-6)
        assert np.allclose(sol.evaluate("spf.u_tau", 0)[wmask], 0.4, rtol=1e-6)
        assert np.all(np.isnan(sol.evaluate("spf.yPlus", 0)[~wmask]))
        assert abs(sol.point_eval("spf.yPlus", 0, [[0.0317, 0.0]])[0] - 65.0) < 1e-6
        assert np.isnan(sol.point_eval("spf.yPlus", 0, [[0.0317, 0.5 * H]])[0])
        assert abs(sol.integrate("spf.yPlus", 0, "boundary", walls, average=True) - 65.0) < 1e-6
        assert turbulence_yplus_warning(sol, 0) is None

    # Out-of-range wall y+ on OpenFOAM produces a warning with mesh advice
    sol_low, _P, _w = _synthetic_foam_case(tmp_path / "low", "k_omega_sst", yp_val=12.0)
    warn = turbulence_yplus_warning(sol_low, 0)
    assert warn is not None and "100.0%" in warn and "below 30" in warn and "coarsen the near-wall mesh" in warn


def test_openfoam_laminar_conversion_offers_no_turbulence_results(tmp_path):
    """Negative control: laminar OpenFOAM conversion writes and offers no turbulence results."""
    from elmerstudio.core import units
    sol, _P, _w = _synthetic_foam_case(tmp_path / "lam", None)
    avail = {a for a, *_ in sol.available()}
    for name in ("spf.k", "spf.ep", "spf.om", "spf.muT", "spf.nuT", "spf.yPlus", "spf.u_tau"):
        assert name not in avail, name
        with pytest.raises(units.ExprError):
            sol.evaluate(name, 0)


def test_openfoam_postprocess_commands_by_dialect():
    """Post-processing CLI commands match OpenCFD, Foundation modular (foamPostProcess), and foam-extend (yPlusRAS)."""
    from elmerstudio.core.backends.openfoam.dialect import FOUNDATION, OPENCFD, FoamDialect
    P_steady = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_omega_sst")
    P_trans = FoamPlan("spf", "pimpleFoam", True, {}, sdim=2, turbulence="k_epsilon")
    ext = FoamDialect("foam-extend", 5.0)
    assert OPENCFD.postprocess_command(P_steady, "yPlus", True) == "simpleFoam -postProcess -func yPlus -latestTime"
    assert (OPENCFD.postprocess_command(P_trans, "wallShearStress", False)
            == "pimpleFoam -postProcess -func wallShearStress -noZero")
    assert (FOUNDATION.postprocess_command(P_steady, "yPlus", True)
            == "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime")
    assert (FOUNDATION.postprocess_command(P_trans, "wallShearStress", False)
            == "foamPostProcess -solver incompressibleFluid -func wallShearStress -noZero")
    assert ext.postprocess_command(P_steady, "yPlus", True) == "yPlusRAS -latestTime"
    assert ext.postprocess_command(P_steady, "wallShearStress", True) == "wallShearStress -latestTime"


def test_openfoam_log_filenames_do_not_overwrite_solver_log():
    """Three sequential commands (solver, yPlus, wallShearStress) get three distinct log filenames
    across OpenCFD, Foundation modular, and foam-extend so post-processing never overwrites the solver log."""
    from elmerstudio.core.backends.openfoam.dialect import FOUNDATION, OPENCFD, FoamDialect
    from elmerstudio.core.backends.openfoam.runner import log_filename

    P = FoamPlan("spf", "simpleFoam", False, {}, sdim=2, turbulence="k_epsilon")
    ext = FoamDialect("foam-extend", 5.0)
    for dialect in (OPENCFD, FOUNDATION, ext):
        cmd_solve = dialect.command(P)
        cmd_yp = dialect.postprocess_command(P, "yPlus", True)
        cmd_wss = dialect.postprocess_command(P, "wallShearStress", True)
        names = [log_filename(cmd_solve), log_filename(cmd_yp), log_filename(cmd_wss)]
        assert names[0] == f"log.{os.path.basename(cmd_solve.split()[0])}", (dialect.name, names)
        assert len(set(names)) == 3, (dialect.name, names)
        assert names[1] in ("log.yPlus", "log.yPlusRAS")
        assert names[2] == "log.wallShearStress"


def test_openfoam_unreadable_yplus_keeps_solution_and_warns(tmp_path):
    """A corrupt yPlus or missing wallShearStress file never aborts OpenFOAM conversion: U, p, k, nut are kept
    and one warning names the unreadable file."""
    from elmerstudio.core.backends.openfoam import gmshmesh
    from elmerstudio.core.backends.openfoam.case import write_fields
    from elmerstudio.core.backends.openfoam.convert import MeshConverter

    m, _geo, st = _channel_model(turbulence="k_epsilon")
    st.props["foam_mesh"] = "component"
    layout = gmshmesh.lay_out(m, st)
    P = plan_case(m, st, study_steps(st)[0], layout)
    case = str(tmp_path / "foam")
    pm = gmshmesh.write_mesh(layout, case, P.patch_types)
    specs = write_fields(P, pm, case, "0")
    topo, pmap = gmshmesh.topology(layout)
    tdir = os.path.join(case, "100")
    os.makedirs(tdir, exist_ok=True)
    p_all = {f"bnd{b}": "type zeroGradient;" for b in sorted(specs)}
    p_all["frontAndBack"] = "type empty;"
    _write_foam_vol_field(os.path.join(tdir, "U"), "volVectorField", "U", "[0 1 -1 0 0 0 0]",
                          "uniform (1 0 0)", p_all)
    _write_foam_vol_field(os.path.join(tdir, "p"), "volScalarField", "p", "[0 2 -2 0 0 0 0]",
                          "uniform 0", p_all)
    _write_foam_vol_field(os.path.join(tdir, "k"), "volScalarField", "k", "[0 2 -2 0 0 0 0]",
                          "uniform 0.5", p_all)
    _write_foam_vol_field(os.path.join(tdir, "nut"), "volScalarField", "nut", "[0 2 -1 0 0 0 0]",
                          "uniform 0.01", p_all)
    # Write a truncated/corrupt yPlus file and omit wallShearStress
    wall_b = next(b for b, s in sorted(specs.items()) if s["kind"] == "wall")
    bad_yp = {**p_all, f"bnd{wall_b}": "type calculated; value nonuniform List<scalar> 999 ( 1 2 );"}
    _write_foam_vol_field(os.path.join(tdir, "yPlus"), "volScalarField", "yPlus", "[0 0 0 0 0 0 0]",
                          "uniform 0", bad_yp)
    conv = MeshConverter(P, pm, specs, topo, pmap)
    arr = conv.convert_time(tdir)
    assert "velocity" in arr and "pressure" in arr and "turbulent viscosity" in arr
    assert "wall yplus" not in arr and "friction velocity" not in arr
    assert any("yPlus" in w for w in conv.warnings), conv.warnings
