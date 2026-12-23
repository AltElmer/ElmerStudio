"""Run a study with pdae-asymp: geometry -> STEP and .pmo -> solver process -> Elmer Studio's results."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict

import numpy as np

from ... import units
from ...builder import explicit_step_refusal, step_components, study_steps, study_sweep
from ...results import write_solution_meta
from . import picture, pmo
from .install import PdaeInstall, find_pdae, python_env
from .refusal import PdaeRefusal

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NOT_FOUND = ("pdae-asymp was not found. Install it with Install pdae-asymp in Preferences, or run "
             "'pip install \"{}\"' in the Python that runs Elmer Studio.")
EXIT = {0: "solved", 1: "invalid input", 2: "ill-posed model", 3: "not solved to the tolerance"}


def check_model(model, study) -> str | None:
    return explicit_step_refusal(study, "pdae-asymp") or pmo.check_model(model, study)


def settings(study) -> dict:
    """The solver options of a study; raises PdaeRefusal when one makes no sense."""
    def value(key, default):
        try:
            return float(np.real(units.evaluate(str(study.get(key, default) or default))))
        except units.ExprError as e:
            raise PdaeRefusal(f"{study.label}: {e}") from e
    tol, limit = value("pdae_tol", "1e-4"), value("pdae_time", "300")
    if not 1e-13 <= tol < 1:
        raise PdaeRefusal(f"{study.label}: the relative tolerance must lie between 1e-13 and 1")
    if not limit > 0:
        raise PdaeRefusal(f"{study.label}: the time limit must be positive")
    return {"tol": tol, "max_seconds": limit, "degree": max(0, int(study.get("pdae_degree", 0) or 0))}


def preview_files(model, study) -> list[tuple[str, str]]:
    """The .pmo models of a study, without running it: [(name, text)].  Parametric sweeps show their first value."""
    from ...study_runner import sweep_combinations
    why = check_model(model, study)
    if why:
        raise PdaeRefusal(why)
    overrides = dict(sweep_combinations(model, study_sweep(study))[0]) or None
    out = []
    for step in study_steps(study):
        for comp in step_components(model, step):
            with model.scoped(comp):
                geo = picture.geometry_only(model, overrides)
                plans = pmo.translate(model, study, step, geo, overrides)
            for i, p in enumerate(plans):
                name = f"{step.tag}_{comp.tag}" + (f"_{i + 1}" if len(plans) > 1 else "")
                out.append((f"{name}.pmo", p.text))
    return out


def export_model(model, study, folder: str) -> list[str]:
    """Write the .pmo models with their STEP files into *folder*, to open, edit or solve them elsewhere."""
    from ...study_runner import sweep_combinations
    why = check_model(model, study)
    if why:
        raise PdaeRefusal(why)
    overrides = dict(sweep_combinations(model, study_sweep(study))[0]) or None
    os.makedirs(folder, exist_ok=True)
    out = []
    jobs = [(s, c) for s in study_steps(study) for c in step_components(model, s)]
    for step, comp in jobs:
        where = folder if len(jobs) == 1 else os.path.join(folder, f"{step.tag}_{comp.tag}")
        os.makedirs(where, exist_ok=True)
        with model.scoped(comp):
            geo, _mesh = picture.prepare(model, overrides, where)
            plans = pmo.translate(model, study, step, geo, overrides)
        for i, p in enumerate(plans):
            path = os.path.join(where, "model.pmo" if len(plans) == 1 else f"model_{i + 1}.pmo")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(p.text)
            out.append(path)
    return out


# --------------------------------------------------------------------------- the process
class SolverProcess:
    """pdae-asymp in a process of its own.  ``run`` blocks and reports lines and progress; ``kill`` ends it at once,
    from any thread."""

    def __init__(self, argv: list[str], cwd: str, timeout: float):
        self.argv, self.cwd, self.timeout = argv, cwd, timeout
        self.proc: subprocess.Popen | None = None
        self.lines: list[str] = []
        self.timed_out = False

    def run(self, on_line=None, on_event=None) -> int:
        kw = {"creationflags": _NOWIN} if os.name == "nt" else {"start_new_session": True}
        self.proc = subprocess.Popen(self.argv, cwd=self.cwd, env=python_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        watchdog = threading.Timer(self.timeout, self._late)
        watchdog.daemon = True
        watchdog.start()
        try:
            for line in self.proc.stdout:
                line = line.rstrip("\r\n")
                if line.startswith("@pdae "):
                    if on_event:
                        try:
                            on_event(json.loads(line[6:]))
                        except ValueError:
                            pass
                    continue
                self.lines.append(line)
                if on_line:
                    on_line(line)
            return self.proc.wait()
        finally:
            watchdog.cancel()
            self.kill()
            self.proc.stdout.close()

    def _late(self):
        self.timed_out = True
        self.kill()

    def kill(self):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        import psutil                                    # a virtual environment's python.exe starts a second one
        try:
            family = psutil.Process(p.pid).children(recursive=True)
        except psutil.Error:
            family = []
        try:
            p.kill()
        except OSError:
            pass
        for c in family:
            try:
                c.kill()
            except psutil.Error:
                pass


def hard_limit(max_seconds: float) -> float:
    """The solver looks at its own limit between two degrees only, and evaluating a large result takes time too."""
    return 4 * max_seconds + 600


# --------------------------------------------------------------------------- the study
class PdaeStudy:
    """Counterpart of NastranStudy for pdae-asymp.  Managed by StudyRunner."""

    def __init__(self, r, inst: PdaeInstall | None = None):
        self.r = r
        self.inst = inst or find_pdae(getattr(r, "pdae_preferred", None))
        self.proc: SolverProcess | None = None

    def kill(self):
        if self.proc is not None:
            self.proc.kill()

    def run(self) -> list[str]:
        from ...study_runner import StudyCancelled, component_dir, component_order, sweep_combinations
        r = self.r
        why = check_model(r.model, r.study)
        if why:
            raise PdaeRefusal(why)
        self.options = settings(r.study)
        if self.inst is None:
            from .install import REQUIREMENT
            raise RuntimeError(NOT_FOUND.format(REQUIREMENT))
        steps = study_steps(r.study)
        combos = sweep_combinations(r.model, study_sweep(r.study))
        pname = next(iter(combos[0]), None) if combos[0] else None
        sdir = r.study_dir()
        shutil.rmtree(sdir, ignore_errors=True)
        os.makedirs(sdir, exist_ok=True)
        order = component_order(r.model)
        plan = [[c for c in order if c in step_components(r.model, step)] for step in steps]
        self.total = max(1, len(combos) * sum(len(p) for p in plan))
        self.job, self.done, self.t0 = 0, 0.0, time.time()
        r.emit("message", f"Solver backend: {self.inst.describe()}")
        if not self.inst.tested:
            from .install import COMMIT, VERSION
            r.emit("warning", f"This pdae-asymp is not the version Elmer Studio was tested with ({VERSION}, commit {COMMIT[:7]}).")
        r._killer = self.kill
        try:
            for vi, combo in enumerate(combos):
                overrides = dict(combo) if combo else None
                if pname:
                    desc = ", ".join(f"{k} = {v:g}" for k, v in combo.items())
                    r.emit("message", f"Parametric sweep: {desc} ({vi + 1}/{len(combos)})")
                    r.emit("sweep", f"{desc} ({vi + 1}/{len(combos)})")
                for si, step in enumerate(steps):
                    for comp in plan[si]:
                        if r._stop.is_set():
                            raise StudyCancelled()
                        with r.model.scoped(comp):
                            folder = os.path.join(component_dir(r.model, sdir, comp.tag), f"sol_{vi}_{si}")
                            self._solve(comp, step, si, vi, combo, pname, overrides, folder)
        finally:
            r._killer = None
        r.emit("message", f"Solution time: {time.time() - self.t0:.1f} s")
        return r.folders

    def _progress(self, part: float, text: str):
        self.done = max(self.done, (self.job + min(max(part, 0.0), 0.99)) / self.total)        # never backwards
        self.r.emit("progress", (self.done, text))

    def _solve(self, comp, step, si, vi, combo, pname, overrides, folder):
        from ...study_runner import StudyCancelled, StudyNotConverged, StudyRunError
        r = self.r
        case = os.path.join(folder, "pdae")
        os.makedirs(case, exist_ok=True)
        self._progress(0.0, f"{step.label}: STEP geometry")
        geo, mesh = picture.prepare(r.model, overrides, case)
        plans = pmo.translate(r.model, r.study, step, geo, overrides)
        for w in dict.fromkeys(w for p in plans for w in p.warnings):
            r.emit("warning", w)
        if plans[0].box:                                # the ranges of the coordinates describe a block completely
            for f in os.listdir(case):
                if f.startswith("domain") and f.endswith(".step"):
                    os.remove(os.path.join(case, f))
        picture.save_topology(mesh, os.path.join(folder, "mesh.npz"))
        parts = "a block given by its coordinates" if plans[0].box else f"{len(plans[0].parts)} part(s) from STEP"
        r.emit("message", f"{step.label}: {parts}, {len(plans[0].unknowns)} unknown(s), no mesh (case folder {case})")

        logs, results, n, eigen, exact, times = [], [], 0, [], [], []
        nodes = picture.domain_nodes(mesh)
        points = {str(d): (mesh.nodes[i] if geo.sdim == 3 else mesh.nodes[i][:, :2]) for d, i in nodes.items()
                  if d in plans[0].parts}
        for k, plan in enumerate(plans):
            if r._stop.is_set():
                raise StudyCancelled()
            where = case if len(plans) == 1 else os.path.join(case, f"f{k + 1}")
            os.makedirs(where, exist_ok=True)
            if where != case:
                for f in os.listdir(case):
                    if f.endswith(".step"):
                        shutil.copyfile(os.path.join(case, f), os.path.join(where, f))
            res, lines = self._run(plan, where, points, step, k, len(plans))
            logs += lines
            results.append(res)
            if res["code"] not in (0, 3) or not os.path.isfile(os.path.join(where, "values.npz")):
                break
            with np.load(os.path.join(where, "values.npz")) as f:
                values = {key: f[key] for key in f.files}
            os.remove(os.path.join(where, "values.npz"))
            os.remove(os.path.join(where, "points.npz"))
            if plan.eigen:
                eigen = [v * plan.eigen["scale"] for v in res["eigenvalues"]]
                self._write_modes(plan, mesh, nodes, values, folder)
            else:
                times = plan.times[1:]
                for i in range(len(times) or 1):
                    n += 1
                    picture.write_frame(mesh, picture.fields(plan, mesh, values, i),
                                        os.path.join(folder, "results", f"case_t{n:04d}.vtu"))
                exact = [q for q in res.get("quantities", [])] if len(plans) == 1 else []
        status, diagnostics = self._judge(step, plans, results)
        meta = self._meta(comp, step, plans, results, geo, mesh, status, diagnostics, combo, pname, vi, si, eigen, exact, times)
        write_solution_meta(folder, meta)
        with open(os.path.join(folder, "model.json"), "w") as f:
            f.write(r.model.to_json())
        with open(os.path.join(folder, "solver.log"), "w", encoding="utf-8", errors="replace") as f:
            f.write("\n".join(logs))
        if status == "failed":
            raise StudyRunError(diagnostics[0], "failed", folder, diagnostics)
        done = meta["pdae"]
        r.emit("message", f"{step.label}: {'converged' if status == 'converged' else 'NOT CONVERGED'}, estimated relative error "
                          f"{done['estimated_error']:.1e} (tolerance {self.options['tol']:g}), degree {done['degree']}")
        for w in done["warnings"]:
            r.emit("warning", f"{step.label}: {w}")
        if status == "not converged":
            if r.study.get("nonconv", "stop") != "keep":
                raise StudyNotConverged("; ".join(diagnostics) + ". Allow more time or a larger tolerance in the study's Taylor "
                                        "Polynomials section, or choose to keep unconverged solutions in the study settings.",
                                        "not converged", folder, diagnostics)
            for d in diagnostics:
                r.emit("warning", f"NOT CONVERGED: {d}")
        r.folders.append(folder)
        self.job += 1
        r.emit("progress", (self.job / self.total, "Done"))
        if eigen:
            r.emit("message", "Eigenfrequencies (Hz): " + ", ".join(f"{picture.turn(v):.6g}" for v in eigen))

    def _run(self, plan, where, points, step, k, of) -> tuple[dict, list[str]]:
        from ...study_runner import StudyCancelled
        r, o = self.r, self.options
        with open(os.path.join(where, "model.pmo"), "w", encoding="utf-8", newline="\n") as f:
            f.write(plan.text)
        np.savez(os.path.join(where, "points.npz"), **points)
        job = {"model": "model.pmo", "coords": list(plan.coords), "unknowns": [asdict(u) for u in plan.unknowns],
               "frames": plan.times[1:], "time": [plan.times[0], plan.times[-1]] if plan.times else None, "eigen": plan.eigen,
               "quantities": [asdict(q) for q in plan.quantities], **o}
        with open(os.path.join(where, "job.json"), "w", encoding="utf-8") as f:
            json.dump(job, f, indent=1)
        label = step.label + (f", {plan.freq:g} Hz" if plan.freq is not None else "")
        head = f"===== pdae-asymp: {label} ====="
        r.emit("log", head)
        started = time.time()

        def event(e):
            if e.get("event") == "stage":
                self._progress(k / of, f"{label}: {e['text']}")
            elif e.get("event") == "degree":
                share = e.get("until", e.get("fraction", 0.0))
                share = max(share, min(e.get("elapsed", 0.0) / o["max_seconds"], 0.95) if "until" not in e else 0.0)
                self._progress((k + 0.05 + 0.85 * share) / of, f"{label}: degree {e['degree']}")
                r.emit("log", f"degree {e['degree']}, {e.get('elapsed', 0.0):.1f} s"
                              + (f", {100 * e['until']:.0f} % of the time interval" if "until" in e else ""))

        self.proc = SolverProcess(self.inst.argv(WORKER, "job.json"), where, hard_limit(o["max_seconds"]))
        code = self.proc.run(lambda line: r.emit("log", line), event)
        proc, self.proc = self.proc, None
        if r._stop.is_set():
            raise StudyCancelled()
        res = {}
        try:
            with open(os.path.join(where, "result.json"), encoding="utf-8") as f:
                res = json.load(f)
        except (OSError, ValueError):
            pass
        if proc.timed_out:
            res = {"status": "failed", "code": -1, "message": f"stopped after {time.time() - started:.0f} s without an answer"}
        elif not res or code not in EXIT:
            tail = next((ln for ln in reversed(proc.lines) if ln.strip()), "no output")
            res = {**res, "status": "failed", "code": code if code not in EXIT else -1,
                   "message": f"pdae-asymp ended with exit code {code}: {tail}"}
        return res, [head, *proc.lines]

    def _write_modes(self, plan, mesh, nodes, values, folder):
        count = len(next(iter(values.values())))
        arrays = {}
        for m in range(count):
            u = np.full((len(mesh.nodes), 3), np.nan)
            for d, idx in nodes.items():
                mine = [q for q in plan.unknowns if q.domain == d]
                if mine:
                    u[idx] = 0.0
                for q in mine:
                    u[idx, q.comp] = values[q.name][m]
            top = np.nanmax(np.linalg.norm(u, axis=1)) or 1.0
            arrays[f"displacement EigenMode{m + 1}"] = u / top
        if arrays:
            arrays["displacement"] = arrays["displacement EigenMode1"]
            picture.write_frame(mesh, arrays, os.path.join(folder, "results", "case_t0001.vtu"))

    def _judge(self, step, plans, results) -> tuple[str, list[str]]:
        """The status of the step and what is wrong with it; the solver's exit codes decide."""
        bad = []
        for plan, res in zip(plans, results):
            label = step.label + (f", {plan.freq:g} Hz" if plan.freq is not None else "")
            code = res["code"]
            if code == 0:
                continue
            if code == 3 and res.get("status") == "not_converged":
                msg = f"{label}: the estimated relative error {res['estimated_error']:.1e} is above the tolerance {self.options['tol']:g}"
                if plan.eigen and len(res["eigenvalues"]) < plan.eigen["n"]:
                    msg = f"{label}: only {len(res['eigenvalues'])} of {plan.eigen['n']} eigenfrequencies settled"
                bad.append((3, msg))
            else:
                why = {1: "pdae-asymp cannot solve this model", 2: "the model is ill-posed",
                       3: "no solution was found"}.get(code, "the solver failed")
                bad.append((code, f"{label}: {why}: {res.get('message') or 'see the log'}"
                                  + (f" {pmo.OTHER}." if code == 1 else "")))
        if any(c != 3 or "above the tolerance" not in m and "settled" not in m for c, m in bad):
            return "failed", [m for c, m in bad if c != 3] + [m for c, m in bad if c == 3]
        if any(r.get("complex_modes") for r in results):
            bad.append((3, f"{step.label}: some eigenvalues are complex; their real part is shown"))
        return ("not converged", [m for _c, m in bad]) if bad else ("converged", [])

    def _meta(self, comp, step, plans, results, geo, mesh, status, diagnostics, combo, pname, vi, si, eigen, exact, times) -> dict:
        r = self.r
        got = [q for q in results if "estimated_error" in q]
        tunit = step.get("tunit", "s")
        fac = units.unit_info(tunit)[0] if step.kind == "study.time" else 1.0
        meta = {
            "kind": step.kind, "times": [t / fac for t in times], "freqs": [p.freq for p in plans if p.freq is not None],
            "neig": len(eigen), "warnings": plans[0].warnings, "physics": [p.tag for p in plans[0].ctx.active],
            "axi": bool(plans[0].ctx.axi), "catalog": picture.catalog(plans[0]), "var_domains": {}, "backend": "pdae",
            "mesh_stats": {**mesh.stats, "drawing_only": True}, "comp": comp.tag, "xrefs": {}, "eigen": eigen,
            "sweep_param": pname, "sweep_value": combo.get(pname) if pname else None, "sweep_params": dict(combo or {}),
            "step_index": si, "sweep_index": vi, "tunit": tunit, "returncode": results[-1]["code"],
            "elapsed": time.time() - self.t0, "status": status, "diagnostics": diagnostics,
            "params": dict(r.model.parameters(dict(combo) if combo else None)),
            "exact": [_in_si(q, geo, plans[0]) for q in exact],
            "pdae": {
                "version": next((q["version"] for q in results if q.get("version")), self.inst.version), "commit": self.inst.commit,
                "status": [q.get("status", "failed") for q in results],
                "estimated_error": max((q["estimated_error"] for q in got), default=float("nan")),
                "tolerance": self.options["tol"],
                "degree": max((int(q["info"].get("degree", 0)) for q in got), default=0),
                "coefficients": max((int(q["info"].get("coefficients", 0)) for q in got), default=0),
                "errors": got[-1]["errors"] if got else {},
                "warnings": list(dict.fromkeys(w for q in got for w in q.get("warnings", []))),
                "seconds": sum(q.get("solve_seconds", 0.0) for q in got),
                "references": {u.name: u.ref for u in plans[0].unknowns if u.ref},
            },
        }
        meta["selections"] = {n.tag: list(n.selection.entities) for n in r.model.root.walk()
                              if n.selection is not None and n.selection.named}
        for tag, (_lvl, ents) in getattr(geo, "named", {}).items():
            meta["selections"].setdefault(tag, [int(e) for e in ents])
        return meta


def _in_si(q: dict, geo, plan) -> dict:
    """A quantity the solver computed, in SI units: meta "exact", which Derived Values read (results.py)."""
    out = {"expr": q["expr"], "level": q["level"], "entity": q["entity"], "kind": q["kind"]}
    if q["kind"] != "extremes":
        out["value"] = q["value"] * q["factor"] + q["offset"] * (geo.measure[q["level"]][q["entity"]] if q["offset"] else 0.0)
    else:
        for key, (v, at) in zip(("min", "max"), q["value"]):
            out[key] = v * q["factor"] + q["offset"]
            out["x" + key] = [float(at.get(c, 0.0)) * plan.scale for c in plan.coords] + [0.0] * (3 - len(plan.coords))
    return out


# --------------------------------------------------------------------------- a .pmo file on its own
def file_process(path: str, inst: PdaeInstall, args: list[str], timeout: float = 3600.0) -> SolverProcess:
    """The solver's own command line on a .pmo model as it is on disk; *args* are its options."""
    path = os.path.abspath(path)
    return SolverProcess([inst.python, "-X", "utf8", "-u", "-m", "pdae_asymp", path, *args], os.path.dirname(path), timeout)
