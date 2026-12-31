"""Run a study with OpenFOAM: per sweep value and study step, mesh -> fields -> solver -> Studio solution folder.

The solution folder has the same layout as an Elmer run (meta.json with status and diagnostics, model.json,
solver.log, mesh.npz, results/case_t*.vtu), plus the OpenFOAM case in foam/.  Convergence is judged from the
solver log with the same statuses and the same study policy as the Elmer path.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np

from ...builder import step_components, study_steps, study_sweep
from ...results import Solution, topology_to_npz, turbulence_yplus_warning, write_solution_meta
from . import build
from . import gmshmesh
from .blocks import BlockLayout
from .case import FoamPlan, FoamRefusal, check_model, iterates, plan_case, plane_symmetry, time_name, write_case, write_fields
from .convert import Converter, MeshConverter
from .dialect import OPENCFD
from .install import FoamInstall, find_openfoam
from .polymesh import PolyMesh, topology

TIMEOUT = float(os.environ.get("ELMERSTUDIO_FOAM_TIMEOUT", "3600"))   # seconds per OpenFOAM command

RE_TIME = re.compile(r"^Time = (\S+)")
RE_SOLVE = re.compile(r"(\w+):\s+Solving for (\w+), Initial residual = (\S+), Final residual = (\S+), "
                      r"No Iterations (\d+)")
RE_SIMPLE = re.compile(r"(?:SIMPLE|PIMPLE) solution converged in (\S+) iterations")
RE_CONT = re.compile(r"time step continuity errors : sum local = (\S+), global = (\S+), "
                     r"cumulative = (\S+)")
RE_FATAL = re.compile(r"FOAM FATAL|Floating point exception(?! trapping)|FOAM aborting|"
                      r"^#\d+\s+Foam::error::printStack|Segmentation fault|Foam::sigFpe::sigHandler|Foam::sigSegv")
# the equations the solver of a case must report a solve for: the temperature for the heat solver, the pressure
# and the velocity for the flow solvers
EXPECTED_EQUATIONS = {"laplacianFoam": ("T",), "simpleFoam": ("p", "U"), "pimpleFoam": ("p", "U"),
                      "buoyantBoussinesqSimpleFoam": ("p_rgh", "U", "T"),
                      "buoyantBoussinesqPimpleFoam": ("p_rgh", "U", "T")}
# the fields each solver writes, and the non-finite numbers a written field may hold
WRITTEN_FIELDS = {"laplacianFoam": ("T",), "simpleFoam": ("U", "p"), "pimpleFoam": ("U", "p"),
                  "buoyantBoussinesqSimpleFoam": ("U", "p", "T"), "buoyantBoussinesqPimpleFoam": ("U", "p", "T")}
RE_NONFINITE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:nan|inf|infinity)(?![A-Za-z0-9_])", re.IGNORECASE)


def log_filename(command: str, log_name: str | None = None) -> str:
    """Log filename inside the OpenFOAM case folder for *command*, avoiding collisions with the solver log."""
    if log_name:
        return f"log.{log_name}"
    tokens = command.split()
    if "-func" in tokens:
        idx = tokens.index("-func")
        if idx + 1 < len(tokens):
            return f"log.{tokens[idx + 1]}"
    return f"log.{os.path.basename(tokens[0])}"


def _number(token: str) -> float:
    """The number of a solver log token.  nan, inf and everything unreadable are read as nan, so the judge sees
    them and rejects the solve instead of skipping the line."""
    try:
        return float(token)
    except ValueError:
        return float("nan")


@dataclass
class FoamRunState:
    lines: list = field(default_factory=list)
    conv: list = field(default_factory=list)          # (step index, field, "residual", initial residual, step)
    solves: list = field(default_factory=list)        # (step index, solver, field, initial, final, iterations)
    steps: int = 0
    time: str = ""
    simple_converged: int | None = None
    ended: bool = False
    fatal: list = field(default_factory=list)
    continuity: list = field(default_factory=list)    # (step index, sum local)
    returncode: int | None = None
    timed_out: bool = False
    change: dict | None = None                        # SIMPLE at its limit: relative change of one more iteration
    _seen: set = field(default_factory=set)

    def feed(self, line: str) -> str | None:
        self.lines.append(line)
        s = line.strip()
        m = RE_TIME.match(s)
        if m:
            self.steps += 1
            self.time = m.group(1).removesuffix("s")
            self._seen = set()
            return "step"
        m = RE_SOLVE.search(s)
        if m:
            solver, fld = m.group(1), m.group(2)
            r0, r1, it = _number(m.group(3)), _number(m.group(4)), int(m.group(5))
            self.solves.append((self.steps, solver, fld, r0, r1, it))
            if fld not in self._seen:                  # the first solve of a field per step: its initial residual
                self._seen.add(fld)
                self.conv.append((self.steps, fld, "residual", r0, self.steps))
                return "conv"
            return None
        m = RE_CONT.search(s)
        if m:
            self.continuity.append((self.steps, _number(m.group(1))))
            return None
        m = RE_SIMPLE.search(s)
        if m:
            self.simple_converged = int(float(m.group(1)))
            return None
        if s == "End":
            self.ended = True
            return None
        if RE_FATAL.search(s):
            self.fatal.append(s)
            return "error"
        return None


def fatal_message(rs: FoamRunState) -> str:
    """OpenFOAM's own words: the lines after 'FOAM FATAL ... ERROR' up to the blank line."""
    for i, ln in enumerate(rs.lines):
        if "FOAM FATAL" in ln:
            body = []
            for x in rs.lines[i + 1:i + 14]:
                x = x.strip()
                if not x and body:
                    break
                if x and not x.startswith(("From ", "in file", "file:", "    ")):
                    body.append(x)
            return " ".join(body)[:400] or ln.strip()
    return rs.fatal[-1] if rs.fatal else ""


def expected_equations(P: FoamPlan) -> list[str]:
    """The equations the solver of this case must report a solve for, under the names of its OpenFOAM version."""
    return [P.dialect.equation(P, e) if hasattr(P, "dialect") else e
            for e in EXPECTED_EQUATIONS.get(getattr(P, "app", ""), ())]


def missing_equations(rs: FoamRunState, P: FoamPlan) -> list[str]:
    """The expected equations the log reports no solve for.  The pressure of a flow case may be solved as pFinal
    and the velocity as U or as its components."""
    fields = {f for _st, _sv, f, _r0, _r1, _it in rs.solves}
    missing = []
    for name in expected_equations(P):
        if name == "U":
            seen = any(f == "U" or f.startswith("U") for f in fields)
        elif name in ("p", "p_rgh"):
            seen = any(f in (name, name + "Final") for f in fields)
        else:
            seen = name in fields
        if not seen:
            missing.append(name)
    return missing


def nonfinite_solves(rs: FoamRunState) -> list[tuple]:
    """The solves whose residual is not a finite number."""
    out = []
    for st, _sv, fld, r0, r1, it in rs.solves:
        for which, val in (("initial", r0), ("final", r1)):
            if not math.isfinite(val):
                out.append((st, fld, which, val, it))
    return out


def transient_problems(rs: FoamRunState, P: FoamPlan, outputs: list) -> list[str]:
    """The planned time span the log does not cover: the end time of the plan and the output times it asks for.
    OpenFOAM prints the time with the precision of its timePrecision setting, so the printed end time may be
    rounded: half a time step of slack is allowed."""
    out = []
    t0, dt, nsteps = getattr(P, "t0", None), getattr(P, "dt", None), getattr(P, "nsteps", None)
    out_times = getattr(P, "out_times", None)
    if t0 is not None and dt is not None and nsteps:
        end = t0 + nsteps * dt
        try:
            last = float(rs.time)
        except (TypeError, ValueError):
            last = None
        if last is None:
            out.append(f"the log reports no time step (the run should reach {end:g} s)")
        elif last < end - 0.5 * abs(dt) - 1e-9 * max(1.0, abs(end)):
            out.append(f"the run stopped at time {last:g} s, before the planned end time {end:g} s")
    if out_times:
        times = [t for t, _folder in outputs]
        missing = [t for t in out_times if not any(abs(x - t) <= 1e-9 * max(abs(t), 1.0) for x in times)]
        if missing:
            out.append(f"the results of the time {missing[0]:g} s are missing ({len(missing)} of {len(out_times)} "
                       f"planned output times)")
    return out


def field_problems(P: FoamPlan, outputs: list) -> list[str]:
    """The written result fields that are not finite (or cannot be read): a field with a nan or an inf in it is
    not a result, whatever the log says."""
    out = []
    for t, folder in outputs:
        if not os.path.isdir(folder):
            continue
        for name in WRITTEN_FIELDS.get(getattr(P, "app", ""), ()):
            if name == "p" and hasattr(P, "dialect"):
                name = P.dialect.pressure_field(P)
            path = os.path.join(folder, name)
            try:
                with open(path, errors="replace") as f:
                    text = f.read()
            except OSError:
                out.append(f"the written field {name} of the time {t:g} s is missing")
                continue
            i = text.find("internalField")
            if i < 0:
                out.append(f"the written field {name} of the time {t:g} s has no internalField")
                continue
            j = text.find(";", i)
            m = RE_NONFINITE.search(text[i:j if j > 0 else len(text)])
            if m:
                out.append(f"the written field {name} of the time {t:g} s holds a non-finite value ({m.group(0)})")
    return out


def foam_nonconv_message(diagnostics: list[str], P: FoamPlan) -> str:
    """Two-sentence non-convergence message: what happened, then what to change first."""
    what = "; ".join(diagnostics)
    if getattr(P, "physics", None) == "spf" and getattr(P, "turbulence", None):
        return (f"{what}. First raise the maximum number of iterations in the study's Solver Configurations "
                "(or check mesh quality, wall y+, and inlet turbulence scales), or choose to keep unconverged "
                "solutions in the study settings.")
    return (f"{what}. Raise the maximum number of iterations in the study's Solver Configurations, "
            "or choose to keep unconverged solutions in the study settings.")


def judge_foam(rs: FoamRunState, P: FoamPlan, outputs: list, label: str, *, executable=None) -> tuple[str, list[str]]:
    """('failed', [message]) when OpenFOAM stopped with an error, wrote no result or left an incomplete log;
    ('not converged', [problems]) when the log does not qualify: an expected equation was not solved, a residual
    is not finite or is above its tolerance, the planned time span was not covered, or a written field is not
    finite; else ('converged', []).

    OpenFOAM normalizes a residual by the field's own variation, so for a field that is uniform or zero (the
    pressure with slip walls, v in a straight channel) the residual is noise and residual control is never met.
    Then the relative change of one more SIMPLE iteration decides, the measure Elmer's nonlinear tolerance uses."""
    app = executable or P.app
    if rs.timed_out:
        return "failed", [f"{label}: {app} did not finish within {TIMEOUT:g} s and was stopped"]
    if rs.returncode != 0 or rs.fatal:
        msg = fatal_message(rs) or f"{app} exited with code {rs.returncode}"
        return "failed", [f"{label}: {app}: {msg}"]
    if not rs.ended:
        return "failed", [f"{label}: {app}: the log ends without 'End' (the run did not finish)"]
    if not outputs:
        return "failed", [f"{label}: {app} wrote no result"]
    problems = []
    missing = missing_equations(rs, P)
    if missing:
        problems.append(f"the log reports no solve for {', '.join(missing)} (the equation(s) {app} had to solve)")
    nf = nonfinite_solves(rs)
    if nf:
        st, fld, which, val, _it = nf[0]
        problems.append(f"{len(nf)} linear solve(s) reported a non-finite residual; the worst, {fld} in step {st}, "
                        f"has {which} residual {val:g}")
    if iterates(P):
        if rs.simple_converged is None:
            ch = rs.change or {}
            if not ch or max(ch.values()) > P.tol:
                last = {}
                for st, _sv, fld, r0, _r1, _it in rs.solves:
                    if st == rs.steps:
                        last.setdefault(fld, r0)
                res = ", ".join(f"{k} {v:.3g}" for k, v in last.items())
                chg = (", and one more iteration changed " + ", ".join(f"{k} by {v:.3g}" for k, v in ch.items())
                       if ch else "")
                problems.append(f"SIMPLE reached its maximum of {P.maxit} iterations with initial residuals {res} "
                                f"above the tolerance {P.tol:g}{chg}")
    else:
        bad = [(st, fld, r1, it) for st, _sv, fld, _r0, r1, it in rs.solves if r1 > P.lin_tol * (1 + 1e-9)]
        if bad:
            st, fld, r1, it = max(bad, key=lambda b: b[2] / P.lin_tol)
            problems.append(f"{len(bad)} linear solve(s) ended above the tolerance {P.lin_tol:g}; the worst, {fld} "
                            f"in step {st}, at {r1:.3g} after {it} iterations (maximum {P.lin_maxit})")
    if getattr(P, "transient", False):
        problems.extend(transient_problems(rs, P, outputs))
        if any(not math.isfinite(c) for _s, c in rs.continuity):
            problems.append("a time step reported a non-finite continuity error")
        elif rs.continuity:                  # per time step it is dimensionless (dt times |div u|)
            worst = max(c for _s, c in rs.continuity)
            if worst > 1e-4:
                problems.append(f"the continuity error of a time step reached {worst:.3g} (sum local)")
    problems.extend(field_problems(P, outputs))
    return ("not converged", [f"{label}: {p}" for p in problems]) if problems else ("converged", [])


def mpi_command(app: str, nproc: int) -> str:
    """The shell command that runs *app* on *nproc* ranks. Open MPI refuses more ranks than the machine has slots
    ("not enough slots available") unless told to oversubscribe, and counts physical cores (a CI runner or a laptop
    has fewer than a study may ask for); the flag is added when this machine's mpirun is Open MPI, which is the one
    that knows it (MPICH and Microsoft MPI would reject it)."""
    if nproc <= 1:
        return app
    probe = '$(mpirun --version 2>&1 | grep -qi "open mpi" && echo --oversubscribe)'
    return f"mpirun {probe} -np {nproc} {app} -parallel"


def preview_files(model, study, inst=None) -> list[tuple[str, str]]:
    """The dictionaries a Compute would write for the study's first step, without running anything:
    [(relative path, text)].  The fields in 0/ need the blockMesh mesh, so they are summarized per patch."""
    import tempfile
    reason = check_model(model, study)
    if reason:
        raise FoamRefusal(reason)
    steps = study_steps(study)
    if not steps:
        raise RuntimeError(f"{study.label} has no study steps")
    layout = gmshmesh.lay_out(model, study)
    P = plan_case(model, study, steps[0], layout, dialect=inst.dialect if inst else OPENCFD)
    out = []
    with tempfile.TemporaryDirectory(prefix="es_foam_preview_") as d:
        if not isinstance(layout, BlockLayout):
            own_mesh(P, layout, d)
        write_case(P, layout, d)
        for sub in ("system", "constant"):
            for fn in sorted(os.listdir(os.path.join(d, sub))):
                if os.path.isdir(os.path.join(d, sub, fn)):
                    continue
                with open(os.path.join(d, sub, fn)) as f:
                    out.append((f"{sub}/{fn}", f.read()))
    rows = [f"// written after blockMesh, per patch (values in SI as entered; p is divided by rho = {P.rho:g})"]
    for b, (kind, ex) in sorted(P.bcs.items()):
        vals = ", ".join(f"{k} = {v}" for k, v in ex.items())
        rows.append(f"bnd{b:<4} {P.patch_types[b]:<14} {kind:<16} {vals}   // {P.labels.get(b, 'default')}")
    if P.sdim == 2:
        rows += ["front, back wedge"] if P.axi else ["frontAndBack empty"]
    out.append((f"{time_name(P.t0) if P.transient else '0'}/ (boundary conditions)", "\n".join(rows) + "\n"))
    return out


def own_mesh(P: FoamPlan, layout, case: str) -> PolyMesh:
    """Write the component's own mesh into the case, and give the plan what the numerics depend on."""
    pm = gmshmesh.write_mesh(layout, case, P.patch_types)
    if plane_symmetry(P, pm):                               # a patch changed its type
        pm = gmshmesh.write_mesh(layout, case, P.patch_types)
    for Q in (P, P.heat):
        if Q is not None:
            Q.non_orth = pm.non_orthogonality()
            for b in [b for b in Q.bcs if pm.patch(f"bnd{b}") is None]:      # on the axis of an axisymmetric model
                del Q.bcs[b], Q.patch_types[b]
    if iterates(P) and P.app == "laplacianFoam":
        P.maxit = max(P.maxit, 200)
    return pm


def output_dirs(case: str, P: FoamPlan) -> list[tuple[float, str]]:
    """(time, folder) of the results to convert: the last iteration (SIMPLE), the solve (steady heat) or every
    output time (transient)."""
    found = []
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if os.path.isdir(os.path.join(case, d)):
            found.append((t, os.path.join(case, d)))
    found.sort()
    if not P.transient:
        later = [f for f in found if f[0] > 0]
        return later[-1:]
    out = []
    for t in P.out_times:
        hit = [f for f in found if abs(f[0] - t) <= 1e-9 * max(abs(t), P.dt)]
        if not hit:
            return []
        out.append(hit[0])
    return out


class FoamStudy:
    """The OpenFOAM counterpart of StudyRunner._run; *r* is the StudyRunner (events, stop flag, folders)."""

    def __init__(self, r, inst: FoamInstall | None = None):
        self.r = r
        self.inst = inst or getattr(r, "foam", None) or find_openfoam()
        self.proc = None
        self.case = None

    def kill(self):
        p = self.proc
        if p is not None and p.poll() is None:
            self.inst.kill(p, self.case)

    def run(self) -> list[str]:
        from ...study_runner import StudyCancelled, component_dir, component_order, sweep_combinations
        r = self.r
        reason = check_model(r.model, r.study)
        if reason:
            raise FoamRefusal(reason)
        if self.inst is None:
            raise RuntimeError("OpenFOAM was not found. Set OPENFOAM_ROOT to the OpenFOAM installation (a Windows "
                               "tree with its msys64, a Linux project folder, or wsl:/usr/lib/openfoam/openfoamNNNN).")
        steps = study_steps(r.study)
        if not steps:
            raise RuntimeError(f"{r.study.label} has no study steps")
        sweep = study_sweep(r.study)
        combos = sweep_combinations(r.model, sweep)
        pname = next(iter(combos[0]), None) if combos[0] else None
        sdir = r.study_dir()
        if os.path.isdir(sdir):
            shutil.rmtree(sdir, ignore_errors=True)
        os.makedirs(sdir, exist_ok=True)
        # each component the step solves is its own OpenFOAM case (in component_order: the Elmer path's order)
        order = component_order(r.model)
        plan = [[c for c in order if c in step_components(r.model, step)] for step in steps]
        total = max(1, len(combos) * sum(len(p) for p in plan))
        self.job, t_start = 0, time.time()
        r.emit("message", f"Solver backend: {self.inst.describe()}")
        if note := self.inst.dialect.note():
            r.emit("warning", note)
        for vi, combo in enumerate(combos):
            overrides = dict(combo) if combo else None
            if pname:
                desc = ", ".join(f"{k} = {v:g}" for k, v in combo.items())
                r.emit("message", f"Parametric sweep: {desc}  ({vi + 1}/{len(combos)})")
                r.emit("sweep", f"{desc} ({vi + 1}/{len(combos)})")
            layouts: dict = {}
            for si, step in enumerate(steps):
                for comp in plan[si]:
                    if r._stop.is_set():
                        raise StudyCancelled()
                    with r.model.scoped(comp):
                        if comp.tag not in layouts:
                            r.emit("progress", (self.job / total, f"Meshing {comp.label}" if len(order) > 1
                                                else "Meshing"))
                            layouts[comp.tag] = gmshmesh.lay_out(r.model, r.study, overrides, r.inst)
                        folder = os.path.join(component_dir(r.model, sdir, comp.tag), f"sol_{vi}_{si}")
                        self._solve(comp, step, si, vi, combo, pname, layouts[comp.tag], overrides, folder, total,
                                    t_start)
        r.emit("message", f"Solution time: {time.time() - t_start:.1f} s")
        return r.folders

    def _solve(self, comp, step, si, vi, combo, pname, layout, overrides, folder, total, t_start):
        """One component and study step: blockMesh, fields, solver, judge, solution folder."""
        from ...study_runner import StudyNotConverged, StudyRunError
        r, job = self.r, self.job
        val = combo.get(pname) if pname else None
        case = os.path.join(folder, "foam")
        os.makedirs(case, exist_ok=True)
        P = plan_case(r.model, r.study, step, layout, overrides, self.inst.dialect)
        blocks, logs = isinstance(layout, BlockLayout), []
        if not blocks:
            pm = own_mesh(P, layout, case)
        write_case(P, layout, case)
        for note in P.dialect.notes(P):
            r.emit("warning", note)
        if blocks:
            rs_mesh = self._run("blockMesh", case, logs, job, total, step)
            if rs_mesh.returncode != 0 or rs_mesh.fatal:
                with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                    f.write("\n".join(logs))
                msg = f"{step.label}: blockMesh: {fatal_message(rs_mesh) or 'failed'}"
                raise StudyRunError(msg, "failed", folder, [msg])
            pm = PolyMesh(case)
        un = pm.patch("unassigned")
        if un is not None and un["nFaces"]:
            msg = f"{step.label}: the mesh has {un['nFaces']} boundary faces without a patch"
            raise StudyRunError(msg, "failed", folder, [msg])
        specs = write_fields(P, pm, case, time_name(P.t0) if P.transient else "0")
        if P.nproc > 1:
            rs_dp = self._run("decomposePar -force", case, logs, job, total, step)
            if rs_dp.returncode != 0 or rs_dp.fatal:
                with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                    f.write("\n".join(logs))
                raise RuntimeError(f"{step.label}: decomposePar: {fatal_message(rs_dp) or 'failed'}")
        topo, pmap = topology(pm, layout) if blocks else gmshmesh.topology(layout)
        topo.comp_tag = comp.tag
        topology_to_npz(topo, os.path.join(folder, "mesh.npz"))
        executable = P.dialect.command(P)
        if P.dialect.own_solver(P):
            executable = self._own_solver(executable, case, logs, job, total, step, folder)
        solver_cmd = mpi_command(executable, P.nproc)
        if not blocks and layout.why:
            r.emit("message", f"The component's own mesh is used. {layout.why}")
        r.emit("message", f"{topo.stats['mesher']}: {pm.n_cells} cells, {len(pm.points)} points"
                          + (f", non-orthogonality up to {P.non_orth:.0f} degrees; " if not blocks else "; ") +
                          f"{step.label}: solving {solver_cmd} (case folder {case})")
        rs = self._run(solver_cmd, case, logs, job, total, step, P)
        if P.nproc > 1:
            if rs.returncode != 0 or rs.fatal:      # report the solver's own failure, not reconstructPar's
                with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                    f.write("\n".join(logs))
                raise RuntimeError(f"{step.label}: {executable}: {fatal_message(rs) or 'failed'}")
            # a transient run needs every output time back; a steady one only its last iteration
            rs_rp = self._run("reconstructPar" if P.transient else "reconstructPar -latestTime",
                              case, logs, job, total, step)
            if rs_rp.returncode != 0 or rs_rp.fatal:
                with open(os.path.join(folder, "solver.log"), "a", errors="replace") as f:
                    f.write("\n===== reconstructPar =====\n" + "\n".join(logs))
                raise RuntimeError(f"{step.label}: reconstructPar: {fatal_message(rs_rp) or 'failed'}")
        if iterates(P) and rs.simple_converged is None and rs.ended and rs.returncode == 0 \
                and not rs.fatal:
            rs.change = self._last_change(case, P, logs, job, total, step)
            if rs.change is not None:
                r.emit("message", f"{step.label}: SIMPLE reached its {P.maxit} iterations; one more "
                                  "iteration changed " + ", ".join(f"{k} by {v:.3g}" for k, v in rs.change.items()))
        outputs = output_dirs(case, P)
        status, diagnostics = judge_foam(rs, P, outputs, step.label, executable=executable)
        post_warnings: list[str] = []
        if status != "failed" and P.physics == "spf" and P.turbulence:
            for func in ("yPlus", "wallShearStress"):
                cmd = P.dialect.postprocess_command(P, func, latest_only=not P.transient)
                rs_pp = self._run(cmd, case, logs, job, total, step)
                if rs_pp.returncode != 0 or rs_pp.fatal:
                    err = fatal_message(rs_pp) or f"exit code {rs_pp.returncode}"
                    msg = f"{step.label}: OpenFOAM {func} post-processing failed: {err}"
                    post_warnings.append(msg)
                    r.emit("warning", msg)
        if status != "failed":
            conv = Converter if blocks else MeshConverter
            convs = [conv(P, pm, specs, topo, pmap)]
            if P.heat is not None:
                convs.append(conv(P.heat, pm, P.heat_specs, topo, pmap))
            for i, (_t, tdir) in enumerate(outputs, 1):
                arrays = {k: v for c in convs for k, v in c.convert_time(tdir).items()}
                convs[0].write_vtu(arrays, os.path.join(folder, "results", f"case_t{i:04d}.vtu"))
            for c in convs:
                for w in c.warnings:
                    if w not in post_warnings:
                        post_warnings.append(w)
                        r.emit("warning", w)
        meta = self._meta(P, step, layout, pm, rs, status, diagnostics, combo, val, pname, vi, si, t_start)
        meta.update({"mesh_stats": topo.stats, "comp": comp.tag, "xrefs": {}})
        meta["warnings"] = list(meta.get("warnings") or []) + post_warnings
        if status != "failed" and P.physics == "spf" and P.turbulence:
            try:
                ywarn = turbulence_yplus_warning(Solution(folder, meta))
                if ywarn:
                    meta["warnings"].append(ywarn)
                    r.emit("warning", ywarn)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                msg = f"{step.label}: wall y+ check skipped: {exc}"
                meta["warnings"].append(msg)
                r.emit("warning", msg)
        write_solution_meta(folder, meta)
        with open(os.path.join(folder, "model.json"), "w") as f:
            f.write(r.model.to_json())
        with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
            f.write("\n".join(logs))
        if status == "failed":
            raise StudyRunError(diagnostics[0], "failed", folder, diagnostics)
        if status == "not converged":
            msg = foam_nonconv_message(diagnostics, P)
            if r.study.get("nonconv", "stop") != "keep":
                raise StudyNotConverged(msg, "not converged", folder, diagnostics)
            if P.physics == "spf" and P.turbulence:
                r.emit("warning", f"NOT CONVERGED: {msg}")
            else:
                for d in diagnostics:
                    r.emit("warning", f"NOT CONVERGED: {d}")
        r.folders.append(folder)
        self.job += 1
        r.emit("progress", (self.job / total, "Done"))

    def _run(self, command, case, logs, job, total, step, P: FoamPlan | None = None,
             log_name: str | None = None) -> FoamRunState:
        from ...study_runner import StudyCancelled
        r = self.r
        rs = FoamRunState()
        self.case = case
        logs.append(f"===== {command} =====")
        r.emit("log", f"===== {command} =====")
        self.proc = subprocess.Popen(self.inst.argv(command, case), cwd=case, env=self.inst.env(),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                     bufsize=1, **self.inst.popen_kwargs())
        r._killer = self.kill
        t0 = time.time()
        with open(os.path.join(case, log_filename(command, log_name)), "w", errors="replace") as logf:
            for line in self.proc.stdout:
                line = line.rstrip("\n")
                logf.write(line + "\n")
                logs.append(line)
                ev = rs.feed(line)
                r.emit("log", line)
                if ev == "conv":
                    r.emit("conv", rs.conv[-1])
                elif ev == "step" and P is not None:
                    if iterates(P):
                        frac, txt = rs.steps / max(P.maxit, 1), f"iteration {rs.steps}"
                    elif P.transient:
                        frac, txt = rs.steps / max(P.nsteps, 1), f"t = {rs.time} s ({rs.steps}/{P.nsteps})"
                    else:
                        frac, txt = 1.0, "solve"
                    r.emit("progress", ((job + min(frac, 1.0)) / total, f"{step.label}: {txt}"))
                elif ev == "error":
                    r.emit("error_line", line)
                if r._stop.is_set():
                    break
                if time.time() - t0 > TIMEOUT:
                    rs.timed_out = True
                    self.kill()
                    break
        if r._stop.is_set() or rs.timed_out:
            self.kill()
        self.proc.wait()
        rs.returncode = self.proc.returncode
        self.proc = None
        r._killer = None
        if r._stop.is_set():
            raise StudyCancelled()
        return rs

    def _own_solver(self, name, case, logs, job, total, step, folder) -> str:
        """The path of a solver that Studio compiles for this installation (build.py), compiled when it is not there."""
        from ...study_runner import StudyRunError
        if (path := build.program(self.inst, name)) is None:
            self.r.emit("message", f"{self.inst.dialect.name} has no solver for this. Compiling {name} from its source "
                                   "code, once; it takes a minute or two")
            rs = self._run(build.write_script(self.inst, name), case, logs, job, total, step)
            path = build.program(self.inst, name)
            if rs.returncode != 0 or path is None:
                with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                    f.write("\n".join(logs))
                why = fatal_message(rs) or next((x for x in reversed(rs.lines) if "rror" in x or "not found" in x), "see the log")
                msg = (f"{step.label}: {name} could not be compiled ({why}). It needs the source code and the C++ compiler that "
                       f"{self.inst.dialect.name} was built with")
                raise StudyRunError(msg, "failed", folder, [msg])
        return path

    def _last_change(self, case, P: FoamPlan, logs, job, total, step) -> dict | None:
        """Run one more SIMPLE iteration from the last one; the relative change of U (of max |U|) and of p (of
        max(|p|, |U|^2), the kinematic dynamic-pressure scale); in a nonisothermal flow also of T (of its range).
        The weight of the fluid at rest is taken out of p, or it would hide the change."""
        from .convert import _read_field, kinematic_pressure
        last = output_dirs(case, P)
        if not last:
            return None
        t, tdir = last[-1]
        ctl = os.path.join(case, "system", "controlDict")
        with open(ctl) as f:
            text = f.read()
        text = re.sub(r"endTime\s+[^;]+;", f"endTime         {int(t) + 1};", text)
        text = re.sub(r"startFrom\s+[^;]+;", "startFrom       latestTime;", text)
        text = re.sub(r"writeInterval\s+[^;]+;", "writeInterval   1;", text)
        with open(ctl, "w", newline="\n") as f:
            f.write(text)
        app = P.dialect.command(P)
        rs2 = self._run(build.program(self.inst, app) or app, case, logs, job, total, step, P)
        nxt = os.path.join(case, time_name(int(t) + 1))
        if rs2.returncode != 0 or rs2.fatal or not os.path.isdir(nxt):
            return None
        from .polymesh import PolyMesh
        pm = PolyMesh(case)
        n = pm.n_cells

        def temperature():
            T0, T1 = _read_field(os.path.join(tdir, "T"), 1, n), _read_field(os.path.join(nxt, "T"), 1, n)
            # of its range; a uniform temperature (a range of round-off) counts as 1e-6 of its value
            return float(np.abs(T1 - T0).max()) / (max(float(np.ptp(T0)), 1e-6 * float(np.abs(T0).max())) or 1.0)
        if P.physics == "ht":
            return {"T": temperature()}
        U0, U1 = _read_field(os.path.join(tdir, "U"), 3, n), _read_field(os.path.join(nxt, "U"), 3, n)
        x = pm.cell_centres
        p0, p1 = (kinematic_pressure(P, d, x) for d in (tdir, nxt))
        us = float(np.linalg.norm(U0, axis=1).max()) or 1e-300
        ps = max(float(np.abs(p0).max()), us ** 2)
        out = {"U": float(np.linalg.norm(U1 - U0, axis=1).max()) / us, "p": float(np.abs(p1 - p0).max()) / ps}
        if P.turbulence:
            tkey = "epsilon" if P.turbulence == "k_epsilon" else "omega"
            for q in ("k", tkey):
                p0_q, p1_q = os.path.join(tdir, q), os.path.join(nxt, q)
                if os.path.isfile(p0_q) and os.path.isfile(p1_q):
                    q0, q1 = _read_field(p0_q, 1, n), _read_field(p1_q, 1, n)
                    qs = float(np.abs(q0).max()) or 1e-300
                    out[q] = float(np.abs(q1 - q0).max()) / qs
        if P.heat is not None:
            out["T"] = temperature()
        return out

    def _meta(self, P, step, layout, pm, rs, status, diagnostics, combo, val, pname, vi, si, t_start) -> dict:
        from ... import units
        r = self.r
        meta = {"kind": step.kind, "times": [], "freqs": [], "neig": 0, "warnings": [],
                "physics": [ph.tag for ph in r.model.component.children
                            if ph.kind in [f"physics.{Q.physics}" for Q in (P, P.heat) if Q is not None]],
                "axi": P.axi, "catalog": [], "var_domains": {}, "backend": "openfoam",
                "foam": {"app": P.app, "executable": P.dialect.command(P), "family": P.dialect.family,
                         "version": self.inst.version, "launcher": self.inst.kind, "cells": pm.n_cells,
                         "rho": P.rho, "nu": P.mu / P.rho if P.physics == "spf" else None,
                         "DT": (P.heat or P).DT if P.physics == "ht" or P.heat is not None else None,
                         "iterations": rs.steps,
                         "simple_converged": rs.simple_converged,
                         "continuity": max((c for _s, c in rs.continuity), default=None)},
                "convergence": {"tol": P.tol, "maxit": P.maxit, "lin_tol": P.lin_tol, "lin_maxit": P.lin_maxit}}
        meta["selections"] = {n.tag: list(n.selection.entities) for n in r.model.root.walk()
                              if n.selection is not None and n.selection.named}
        for tag, (_lvl, ents) in getattr(layout.geo, "named", {}).items():
            meta["selections"].setdefault(tag, [int(e) for e in ents])
        if P.transient:
            tfac = units.unit_info(step.get("tunit", "s"))[0]
            meta["times"] = [t / tfac for t in P.out_times]
            meta["t0"] = P.t0
        meta.update({"eigen": [], "sweep_param": pname, "sweep_value": val,
                     "sweep_params": dict(combo) if combo else {}, "step_index": si, "sweep_index": vi,
                     "tunit": step.get("tunit", "s"), "returncode": rs.returncode, "elapsed": time.time() - t_start,
                     "status": status, "diagnostics": diagnostics, "params": dict(r.model.parameters(
                         dict(combo) if combo else None))})
        if P.physics == "spf" and P.turbulence:
            meta["turbulence"] = {"model": P.turbulence, "backend": "openfoam", "rho": P.rho}
        return meta
