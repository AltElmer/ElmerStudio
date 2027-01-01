"""Compute a study: (parametric sweep) x (study steps) -> mesh, SIF, ElmerSolver run, solution folder.

Blocking by design; the GUI runs it in a worker thread and receives events through
``on_event(kind, payload)``. ``stop()`` kills the running solver process.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import threading
import time

import numpy as np

from . import units
from .backends import study_backend
from .builder import explicit_step_refusal, physics_nodes, step_components, study_steps, study_sweep
from .elmer import (ElmerInstall, RunState, parallel_problem, partition_command, result_files, solver_command,
                    write_case)
from .meshing import build_mesh
from .model import Model, Node
from .results import (Solution, mode_shape_problems, topology_to_npz, turbulence_reset_warning, turbulence_yplus_warning,
                      write_solution_meta)
from .sif import build_sif, elmer_feature_refusal, parse_list


def physics_ancestor(node: Node) -> Node | None:
    """Return the physics.* ancestor of *node*, or None if not under a physics interface."""
    n = node
    while n is not None:
        if n.kind.startswith("physics."):
            return n
        n = n.parent
    return None


def sweep_combinations(model: Model, sweep: Node | None) -> list[dict]:
    """Parameter overrides (SI) for each run of a Parametric Sweep: [{}] without a sweep.

    The first parameter comes from the node's own fields, further ones from its 'More parameters' table;
    'specified' pairs the i-th values (lists must be equally long), 'all' takes every combination."""
    if sweep is None or not str(sweep.get("pname", "")).strip():
        return [{}]
    known = dict(model.parameter_rows())
    rows = [(sweep.get("pname"), sweep.get("pvalues", ""), sweep.get("punit", ""))]
    rows += [(r.get("name", ""), r.get("values", ""), r.get("unit", "")) for r in (sweep.get("more") or [])
             if str(r.get("name", "")).strip()]
    lists = []
    for name, vals, unit in rows:
        name = str(name).strip()
        if name not in known:
            raise RuntimeError(f"Parametric Sweep: '{name}' is not a global parameter")
        v = parse_list(vals, model.parameters())
        if not v:
            raise RuntimeError(f"Parametric Sweep: empty value list for '{name}'")
        u = str(unit or "").strip()
        lists.append((name, [units.to_si(x, u) if u else x for x in v]))
    if sweep.get("stype", "specified") == "all":
        combos = [{}]
        for name, vals in lists:
            combos = [{**c, name: v} for c in combos for v in vals]
        return combos
    n = len(lists[0][1])
    if any(len(vals) != n for _nm, vals in lists):
        raise RuntimeError("Parametric Sweep: specified combinations need value lists of equal length")
    return [{name: vals[i] for name, vals in lists} for i in range(n)]


def component_dir(model: Model, study_dir: str, comp_tag: str) -> str:
    """Where a component's solutions of a study go: the study folder for the first component (as files written
    before several components existed), a subfolder named after the component for the others."""
    comps = model.components()
    return study_dir if not comps or comps[0].tag == comp_tag else os.path.join(study_dir, comp_tag)


_XREF = re.compile(r"(?<![\w.])(comp\w*)\.(\w+)(\()?")

# Elmer's keyword-checking messages (ModelDescription.F90, CheckKeyWord): a keyword
# was not found in the section it was used in ("Unlisted keyword"), given the wrong
# type ("is given wrong type"), or a section is not referenced by any body
# ("not used in any Body"). With "Check Keywords Warn" (what sif.py writes) Elmer
# keeps running, so these are user-visible warnings that an emitted SIF keyword is
# being ignored by the solver -- exactly the silent-ignore this guard prevents.
_KEYWORD_PROBLEM = re.compile(
    r"Unlisted keyword:|is given wrong type:|not used in any Body", re.IGNORECASE
)
_UNLISTED_IN_VALUES = re.compile(
    r"Unlisted keyword:\s*\[([^\]]*)\]\s*in section:\s*\[(?:initial|boundary) condition", re.IGNORECASE)
_VARIABLE = re.compile(r"^\s+Variable\s*=\s*(.+?)\s*$", re.M)
_UNLISTED_IN_BODY_FORCE = re.compile(r"Unlisted keyword:\s*\[([^\]]*)\]\s*in section:\s*\[body force", re.IGNORECASE)
_CIRCUIT_SOURCE = re.compile(r'^\s*\$\s*C\.\d+\.source\.\d+\s*=\s*"([^"]+)"', re.M)


def solver_variables(sif_text: str) -> set[str]:
    """The names (lower case) of the variables the solvers of a SIF solve: `-dofs 2 Displacement` gives
    displacement, `Flow Solution[Velocity:2 Pressure:1]` gives flow solution."""
    out = set()
    for v in _VARIABLE.findall(sif_text):
        v = re.sub(r"\[.*\]$", "", v.strip())
        v = re.sub(r"^(?:-\w+(?:\s+\d+)?\s+)+", "", v)
        out.add(v.strip().lower())
    return out


def circuit_sources(sif_text: str) -> set[str]:
    """The body-force keywords (lower case) that carry the values of a SIF's circuit sources.  The circuit
    definition names each source (``$ C.1.source.1 = "vsource1"``) and CircuitsAndDynamics reads the body-force
    keyword of that name, ``<name> re`` and ``<name> im`` in a frequency study: names chosen by the model, which
    SOLVER.KEYWORDS cannot list."""
    out = set()
    for name in _CIRCUIT_SOURCE.findall(sif_text):
        name = name.strip().lower()
        out |= {name, f"{name} re", f"{name} im"}
    return out


def keyword_problems(lines, variables=(), seen: set | None = None, sources=()) -> list[str]:
    """Return the solver.log lines that report a keyword as not found / not used / wrong type, each once.
    Used both live (in :meth:`_run_elmer`) and by tests.

    A value given in an Initial or Boundary Condition under the name of a variable the solvers solve for (`u` of a
    Coefficient Form PDE, `phil` of a Current Distribution) is not a keyword Elmer could list in SOLVER.KEYWORDS,
    and Elmer reads it: those lines are left out; pass the names from :func:`solver_variables`.  The same holds for
    the body-force keyword of a circuit source, which the circuit definition names: pass :func:`circuit_sources`.
    A line that repeats (a parallel run reports it once per partition) is returned once; *seen* carries that memory
    from one call to the next."""
    names = {v.lower() for v in variables}
    source_names = {s.lower() for s in sources}
    seen = set() if seen is None else seen
    out = []
    for ln in lines:
        if not _KEYWORD_PROBLEM.search(ln):
            continue
        m = _UNLISTED_IN_VALUES.search(ln)
        if m and m.group(1).strip().lower() in names:
            continue
        m = _UNLISTED_IN_BODY_FORCE.search(ln)
        if m and m.group(1).strip().lower() in source_names:
            continue
        key = ln.strip()
        if key not in seen:
            seen.add(key)
            out.append(ln)
    return out


def cross_references(model: Model, comp: Node, step: Node | None = None) -> list[tuple[str, str, str, str]]:
    """References from *comp*'s settings to other components: [(text, component tag, name, argument)]; the
    argument is None for a plain name (comp1.T), which equations cannot use. Only enabled features are scanned.
    If *step* is given, only features from physics interfaces active in that study step are scanned."""
    tags = {c.tag for c in model.components()}
    out, seen = [], set()

    def scan(text: str):
        for m in _XREF.finditer(text):
            ctag = m.group(1)
            if ctag not in tags or ctag == comp.tag:
                continue
            if m.group(3):                                  # an operator call: take its parenthesized argument
                depth, i = 1, m.end()
                while i < len(text) and depth:
                    depth += text[i] == "("
                    depth -= text[i] == ")"
                    i += 1
                full, arg = text[m.start():i], text[m.end():i - 1]
            else:
                full, arg = m.group(0), None
            if full not in seen:
                seen.add(full)
                out.append((full, ctag, m.group(2), arg))

    def walk(v):
        if isinstance(v, str):
            if "comp" in v:
                scan(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    # Determine active physics tags for this component in the given step
    active_physics_tags = None
    if step is not None:
        sel = step.props.get("physics", {}) or {}
        active_physics_tags = {ph.tag for ph in physics_nodes(model, comp) if ph.enabled and sel.get(ph.tag, True)}

    for n in comp.walk():
        if not getattr(n, "enabled", True):
            continue
        # Skip features from physics not active in the study step
        if active_physics_tags is not None:
            ph = physics_ancestor(n)
            if ph is not None and ph.tag not in active_physics_tags:
                continue
        walk(n.props)
    return out


def component_order(model: Model, step: Node | None = None) -> list[Node]:
    """Components in solving order for *step*: one whose expressions use another component's results comes after it.
    A circular use is an error naming the components. If *step* is given, only cross-references from physics
    active in that step are considered."""
    comps = model.components()
    deps = {c.tag: {t for _f, t, _n, _a in cross_references(model, c, step)} for c in comps}
    order, state = [], {}

    def visit(c, path):
        if state.get(c.tag) == 2:
            return
        if state.get(c.tag) == 1:
            cyc = path[path.index(c.tag):] + [c.tag]
            raise RuntimeError("Components use each other's results in a circle: " + " -> ".join(cyc)
                               + ". One-way couplings between components only.")
        state[c.tag] = 1
        for t in sorted(deps[c.tag]):
            visit(next(x for x in comps if x.tag == t), path + [c.tag])
        state[c.tag] = 2
        order.append(c)
    for c in comps:
        visit(c, [])
    return order


def cross_values(model: Model, comp: Node, solved: dict, overrides=None) -> dict:
    """Values of the other components' coupling operators *comp* uses (comp1.aveop1(T)), evaluated on their
    solutions of this run. Returned as {"__xrefs__": {text: value}} for the Elmer input of *comp*."""
    refs = cross_references(model, comp)
    if not refs:
        return {}
    from .nodes import bind_results
    from .results import Solution
    vals = {}
    for full, ctag, name, arg in refs:
        other = next(c for c in model.components() if c.tag == ctag)
        if arg is None:
            raise RuntimeError(f"{comp.label} uses {full}: a field of {other.label} cannot enter the equations of "
                               f"another component; use a coupling operator of {other.label}, e.g. "
                               f"{ctag}.aveop1(...) (Definitions > Component Couplings)")
        if ctag not in solved:
            raise RuntimeError(f"{comp.label} uses {full}, but {other.label} is not solved before it in this study "
                               "(solve both components in the study, or in an earlier step)")
        with model.scoped(other):
            sol = Solution(solved[ctag])
            sol = bind_results(model, sol)
            if name not in getattr(sol, "operators", {}):
                raise RuntimeError(f"{comp.label} uses {full}: {other.label} has no coupling operator '{name}'")
            v = sol.evaluate(f"{name}({arg})", sol.frame_index("last"))
        vals[full] = float(np.ravel(v)[0])
    return {"__xrefs__": vals}


def initial_solution(model: Model, workdir: str, step: Node, comp: Node, mesh) -> str | None:
    """The restart file of the study a step takes its initial values from (Values of Dependent Variables >
    Solution), for *comp*: its last solution, which must be on the same mesh. None when the step has no such
    setting."""
    tag = str(step.get("initsol", "") or "")
    if not tag:
        return None
    src = model.by_tag(tag)
    if src is None:
        raise RuntimeError(f"{step.label}: the study it takes initial values from no longer exists")
    folders = sorted(glob.glob(os.path.join(component_dir(model, os.path.join(workdir, tag), comp.tag), "sol_*_*")),
                     key=lambda p: tuple(int(x) for x in re.findall(r"\d+", os.path.basename(p))))
    folders = [f for f in folders if os.path.isfile(os.path.join(f, "mesh", "restart.result"))]
    if not folders:
        raise RuntimeError(f"{step.label} starts from {src.label}, which has no solution of {comp.label}: "
                           f"compute {src.label} first")
    last = folders[-1]
    try:
        old = np.load(os.path.join(last, "mesh.npz"))["nodes"]
        same = old.shape == np.shape(mesh.nodes) and np.allclose(old, mesh.nodes, rtol=0,
                                                                  atol=1e-9 * (np.ptp(old) or 1))
    except Exception:  # noqa: BLE001
        same = False
    if not same:
        raise RuntimeError(f"{step.label} starts from {src.label}, whose solution is on another mesh: compute "
                           f"{src.label} again with the current mesh")
    return os.path.join(last, "mesh", "restart.result")


def study_order(model: Model) -> list[Node]:
    """Studies in the order their dependencies need: one that starts from another study's solution after it.
    A circle is an error."""
    sts = model.studies()
    deps = {st.tag: {str(s.get("initsol", "") or "") for s in st.children} - {"", st.tag} for st in sts}
    order, state = [], {}

    def visit(st, path):
        if state.get(st.tag) == 2:
            return
        if state.get(st.tag) == 1:
            raise RuntimeError("Studies start from each other's solutions in a circle: "
                               + " -> ".join(path[path.index(st.tag):] + [st.tag]))
        state[st.tag] = 1
        for t in sorted(deps[st.tag]):
            src = model.by_tag(t)
            if src is not None:
                visit(src, path + [st.tag])
        state[st.tag] = 2
        order.append(st)
    for st in sts:
        visit(st, [])
    return order


class StudyCancelled(Exception):
    pass


class CurrentControl:
    """An Electrode Surface with a total current or average current density (COMSOL: Electrode phase potential
    condition, Total current / Average current density): the study adjusts the electrode's potential phis_<tag> by
    secant steps until the current entering the electrolyte through it, cd.<tag>.Itot (or Itot/Area for avg_current),
    matches the set value.  The current rises with the potential (anodic positive).  One such electrode per component,
    in stationary studies and quasi-static deforming-electrode time-dependent studies."""
    MAXIT, STEP, MAXSTEP = 40, 0.05, 0.5

    def __init__(self, model, comp, step, overrides, allow_deforming: bool = False):
        es = [f for ph in comp.children if ph.kind == "physics.cd" and ph.enabled for f in ph.children
              if f.kind == "cd.es" and f.enabled and f.get("control", "potential") in ("current", "avg_current")]
        self.node = es[0] if es else None
        if self.node is None:
            return
        if len(es) > 1:
            raise RuntimeError(f"{es[1].label}: one electrode per component can have a total current; give the "
                               "others an electric potential")
        if step.kind != "study.stationary" and not allow_deforming:
            raise RuntimeError(f"{self.node.label}: a total-current electrode needs a Stationary study step "
                               "(or a Deforming Domain Time Dependent study)")
        self.control = self.node.get("control", "current")
        self._base_params = model.parameters({k: v for k, v in (overrides or {}).items() if not isinstance(v, dict)})
        self.model = model
        self.param = f"phis_{self.node.tag}"
        self.phi = self._eval_expr(self.node.get("phis", "0[V]"), 0.0)
        self.target = 0.0
        self.tried: list[tuple[float, float]] = []
        self._last_slope: float | None = None
        self.begin_step(0.0)

    def _eval_expr(self, expr: str, t: float) -> float:
        params = {**self._base_params, "t": float(t)}
        funcs = {}
        g = self.model.global_defs
        if g is not None:
            from .sif import global_eval_funcs
            funcs = global_eval_funcs(g, params)
        return float(np.real(units.evaluate(str(expr), params, funcs)))

    def begin_step(self, t: float = 0.0):
        """Start a new solve (e.g. a time step at *t*), warm-starting phis from the last converged value."""
        if self.node is None:
            return
        key = "iavg" if self.control == "avg_current" else "Iset"
        default = "100[A/m^2]" if self.control == "avg_current" else "0[A]"
        self.target = self._eval_expr(self.node.get(key, default), t)
        self.tried = []

    @property
    def unit_label(self) -> str:
        return "A/m^2" if self.control == "avg_current" else "A"

    def overrides(self, base):
        return {**(base or {}), self.param: self.phi}

    def measure(self, folder, mesh) -> float:
        from .nodes import bind_results
        from .results import Solution
        sol = bind_results(self.model, Solution(folder), mesh.geometry)
        fi = sol.frame_index("last")
        itot = float(np.nanmean(sol.evaluate(f"cd.{self.node.tag}.Itot", fi)))
        if self.control == "avg_current":
            from .model import selection_entities
            bnds = sorted(selection_entities(self.node, sol.meta))
            area = sol.integrate("1", fi, "boundary", bnds, revolved=bool(sol.meta.get("axi")))
            if not np.isfinite(area) or area <= 0:
                raise RuntimeError(f"{self.node.label}: zero electrode area for average current density control")
            return itot / area
        return itot

    def update(self, current: float) -> bool:
        """Record the current at the present potential; True when it is the set one, else take the next step."""
        self.tried.append((self.phi, current))
        f = current - self.target
        if abs(f) <= max(1e-6 * abs(self.target), 1e-12 * max(abs(current), 1.0)):
            return True
        if len(self.tried) >= self.MAXIT:
            raise RuntimeError(f"{self.node.label}: the set {self.unit_label} value {self.target:.6g} was not "
                               f"reached in {self.MAXIT} solves (last {current:.6g} {self.unit_label} at "
                               f"{self.phi:.6g} V)")
        step = -self.STEP if f > 0 else self.STEP
        if len(self.tried) > 1:
            (p0, i0), (p1, i1) = self.tried[-2], self.tried[-1]
            slope = (i1 - i0) / (p1 - p0) if p1 != p0 else 0.0
            if slope > 0 and np.isfinite(slope):
                self._last_slope = slope
                step = -f / slope
        elif self._last_slope is not None and self._last_slope > 0:
            step = -f / self._last_slope
        self.phi += float(np.clip(step, -self.MAXSTEP, self.MAXSTEP))
        return False


class StudyRunError(RuntimeError):
    """A solver run ended without a usable result. Carries the status ("failed" or "not converged"), the case folder
    (kept: its meta.json holds status and diagnostics; None when there is none) and the diagnostics, so the
    headless CLI can report them as JSON with exit code 1 instead of an internal error (3)."""

    def __init__(self, message: str, status: str = "failed", folder: str | None = None,
                 diagnostics: list[str] | None = None):
        super().__init__(message)
        self.status = status
        self.folder = folder
        self.diagnostics = list(diagnostics or [])


class StudyNotConverged(StudyRunError):
    """Iterations reached their maximum without meeting the tolerance (the solution folder is kept, its meta.json
    says status 'not converged' with the diagnostics). A run that failed is a StudyRunError, not a
    StudyNotConverged."""

    def __init__(self, message: str, status: str = "not converged", folder: str | None = None,
                 diagnostics: list[str] | None = None):
        super().__init__(message, status, folder, diagnostics)


def buoyancy_advice(folder: str) -> str:
    """What to do when a stationary buoyant flow does not converge ('' for any other run).  Flow and temperature are
    solved in turn; above a box Rayleigh number of some 1e6 the stratified fluid answers every change of the
    temperature with a wave, which no damping factor removes, although the steady flow exists and is stable in time."""
    try:
        with open(os.path.join(folder, "case.sif"), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    if "Boussinesq = Logical True" not in text or '"Steady State"' not in text:
        return ""
    return (" (strong buoyancy: a stationary solve in which flow and heat take turns may never settle; use a Time "
            "Dependent study and run it until nothing changes, or the OpenFOAM backend)")


WALL_ELEMENT_LIMIT = 1.6                              # first element over delta_w; 1.56 settles, 1.92 does not


def wall_element_warning(mesh, turbulence: dict | None) -> str | None:
    """Warning text when the first element on a wall with wall functions is too thick for Elmer's k-epsilon solve.

    Epsilon falls like 1/(distance to the wall), from u_tau^3/(kappa delta_w).  Linear elements thicker than about 1.6
    delta_w cannot follow that: the next row of nodes gets negative values, Elmer resets them and the iteration hovers
    (a channel at 10 m/s: 1.56 delta_w and thinner settles in 50 iterations on every mesh, 1.92 not in 250).  k-omega
    SST settles there with 4.2 delta_w, without reset nodes."""
    if not turbulence or turbulence.get("model") != "k_epsilon" or mesh.sdim != 2:
        return None
    X, n = np.asarray(mesh.nodes, float)[:, :2] * mesh.scale, len(mesh.nodes)
    height: dict[int, float] = {}                          # edge (as one number) -> height of the element on it
    blocks = [(c[:, :3 if gt in (2, 9) else 4], 2.0 if gt in (2, 9) else 1.0)
              for parts in mesh.bulk.values() for gt, c in parts if gt in (2, 9, 3, 10, 16)]
    wall_edges = {int(b): np.sort(np.vstack([np.asarray(c)[:, :2] for _gt, c in mesh.bnd[int(b)]]), axis=1)
                  for b in turbulence.get("walls") or {} if mesh.bnd.get(int(b))}
    if not wall_edges:
        return None
    wanted = np.unique(np.concatenate([e[:, 0].astype(np.int64) * n + e[:, 1] for e in wall_edges.values()]))
    for conn, factor in blocks:
        c = np.asarray(conn, dtype=np.int64)
        P, Q = X[c], X[np.roll(c, -1, axis=1)]
        area = 0.5 * np.abs(np.sum(P[:, :, 0] * Q[:, :, 1] - Q[:, :, 0] * P[:, :, 1], axis=1))
        ends = np.sort(np.stack([c, np.roll(c, -1, axis=1)], axis=2), axis=2)
        keys, length = ends[:, :, 0] * n + ends[:, :, 1], np.linalg.norm(Q - P, axis=2)
        for e, k in zip(*np.nonzero(np.isin(keys, wanted))):
            height[int(keys[e, k])] = factor * area[e] / length[e, k]
    worst = 0.0
    for b, e in wall_edges.items():
        dw = turbulence["walls"][str(b)]
        if isinstance(dw, (int, float)) and dw > 0:
            worst = max([worst, *(height.get(int(k), 0.0) / dw for k in e[:, 0].astype(np.int64) * n + e[:, 1])])
    if worst <= WALL_ELEMENT_LIMIT:
        return None
    return (f"The first element on the wall is up to {worst:.1f} times as thick as the Wall distance (delta_w). Above "
            f"about 1.5 times, Elmer's k-epsilon solve gives negative values next to the wall and may not settle. Add "
            "Boundary Layers on the walls, with a first layer of about delta_w, or use the k-omega SST model.")


def elmer_nonconv_message(diagnostics: list[str], meta: dict) -> str:
    """What happened, then what to change first: for a turbulent flow the mesh and the damping, else the iterations."""
    what = "; ".join(diagnostics)
    if meta.get("turbulence"):
        return (f"{what}. First add Boundary Layers on the walls to the mesh, with a first layer of about the Wall "
                "distance (delta_w), and use the k-omega SST model where the flow turns or separates; then lower the Under-relaxation factor of the "
                "flow interface, for example to 0.15, or use the OpenFOAM backend.")
    return (f"{what}. Raise the maximum number of iterations or the damping in the study's Solver Configurations, "
            "or choose to keep unconverged solutions in the study settings.")


def elmer_failed_message(diagnostics: list[str], meta: dict) -> str:
    """Elmer's own message; when a turbulent solve ran away (its numbers overflowed), also what to change."""
    if meta.get("turbulence") and re.search("InvertMatrix|Numerical Error|NaN", diagnostics[0]):
        return elmer_nonconv_message([f"{diagnostics[0]} (the turbulent flow solve ran away)"], meta)
    return diagnostics[0]


def judge_run(rs, sif_meta, folder, label) -> tuple[str, list[str]]:
    """The status of one ElmerSolver run: ('failed', [message]) when Elmer stopped or wrote no result,
    ('not converged', [problems]) when nonlinear or coupling iterations ran out, else ('converged', [])."""
    from .elmer import convergence_problems
    if getattr(rs, "returncode", 0) != 0 or not result_files(folder):
        said = [e for e in rs.errors if "ERROR::" in e or "Numerical Error" in e]   # Elmer's message
        err = (said or rs.errors or [f"ElmerSolver exited with code {getattr(rs, 'returncode', '?')}"])[-1]
        return "failed", [f"{label}: {err}{buoyancy_advice(folder)}"]
    problems = convergence_problems(rs.conv, sif_meta.get("convergence"))
    if problems:
        problems[-1] += buoyancy_advice(folder)
    return ("not converged", [f"{label}: {p}" for p in problems]) if problems else ("converged", [])


def aux_sweep_values(model: Model, step: Node) -> tuple[str | None, list[float]]:
    """Return (param_name, [SI values...]) for a step's Auxiliary Sweep, or (None, []) when disabled."""
    if not step.get("aux_on"):
        return None, []
    pname = str(step.get("aux_param", "") or "").strip()
    if not pname:
        return None, []
    raw = str(step.get("aux_values", "") or "").strip()
    if not raw:
        raise RuntimeError(f"{step.label}: Auxiliary sweep parameter '{pname}' has no values")
    from .sif import parse_list
    vals = parse_list(raw, model.parameters())
    if not vals:
        raise RuntimeError(f"{step.label}: Auxiliary sweep parameter '{pname}' parsed to an empty list")
    u = str(step.get("aux_unit", "") or "").strip()
    if u:
        vals = [units.to_si(v, u) for v in vals]
    return pname, [float(v) for v in vals]


def sweep_affects_mesh(model: Model, param_names: set[str]) -> bool:
    """True if any parameter in *param_names* (or a parameter depending on them) is used in geometry or mesh."""
    if not param_names:
        return False
    # Expand transitively through Global Parameters definitions
    affected = set(param_names)
    rows = model.parameter_rows()
    for _ in range(len(rows) + 1):
        changed = False
        for nm, ex in rows:
            if nm not in affected and any(re.search(rf"\b{re.escape(p)}\b", ex) for p in affected):
                affected.add(nm)
                changed = True
        if not changed:
            break

    def _uses(val) -> bool:
        if isinstance(val, str):
            return any(re.search(rf"\b{re.escape(p)}\b", val) for p in affected)
        if isinstance(val, dict):
            return any(_uses(v) for v in val.values())
        if isinstance(val, (list, tuple)):
            return any(_uses(v) for v in val)
        return False

    for n in model.root.walk():
        if not getattr(n, "enabled", True):
            continue
        if n.kind.startswith(("geom.", "mesh.")):
            if _uses(n.props):
                return True
    return False


def solve_continuation_sequence(values: list[float], solve_one, *, backtrack: bool = True,
                                max_depth: int = 4, on_log=None) -> list:
    """March sequentially through *values* with optional adaptive step-bisection backtracking.

    *solve_one(val, prev_state, is_target, target_idx)* solves at parameter *val* warm-started from *prev_state*
    (None for the first step) and returns a state token to pass to the next step. On StudyNotConverged / StudyRunError
    after at least one converged anchor, bisects [last_val, target_val] up to *max_depth* levels (1/16 step) until
    each target converges. Returns the list of states for the requested target values in order.
    """
    if not values:
        return []
    # Queue items: (val, is_target, target_idx, depth)
    queue: list[tuple[float, bool, int, int]] = [(float(v), True, idx, 0) for idx, v in enumerate(values)]
    results: list = [None] * len(values)
    last_val: float | None = None
    last_state = None
    while queue:
        val, is_target, tidx, depth = queue.pop(0)
        try:
            state = solve_one(val, last_state, is_target, tidx)
        except (StudyNotConverged, StudyRunError) as exc:
            if not backtrack or last_val is None or last_state is None or depth >= max_depth:
                if last_val is not None and backtrack and depth >= max_depth:
                    raise type(exc)(
                        f"{exc} (continuation step bisection exhausted after {max_depth} halvings between "
                        f"{last_val:g} and {val:g})",
                        getattr(exc, "status", "not converged"),
                        getattr(exc, "folder", None),
                        getattr(exc, "diagnostics", None),
                    ) from exc
                raise
            mid = 0.5 * (last_val + val)
            if abs(mid - last_val) <= 1e-15 * max(abs(last_val), abs(val), 1.0):
                raise
            if on_log is not None:
                on_log(f"Continuation step {last_val:g} -> {val:g} did not converge; bisecting via {mid:g} "
                       f"(level {depth + 1}/{max_depth})")
            # Push midpoint before retrying target from the new closer anchor
            queue.insert(0, (val, is_target, tidx, depth + 1))
            queue.insert(0, (mid, False, tidx, depth + 1))
            continue
        last_val = val
        last_state = state
        if is_target:
            results[tidx] = state
    return results


class StudyRunner:
    def __init__(self, model: Model, study: Node, workdir: str, inst: ElmerInstall | None, on_event=None,
                 mesh_cache=None):
        self.model = model
        self.study = study
        self.workdir = workdir
        self.inst = inst
        self.on_event = on_event or (lambda k, p: None)
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self.mesh_cache = mesh_cache
        self.folders: list[str] = []
        self._killer = None                # a backend's own process-tree kill (OpenFOAM runs under bash)

    def emit(self, kind, payload=None):
        try:
            self.on_event(kind, payload)
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        if self._killer is not None:
            try:
                self._killer()
            except Exception:
                pass
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass

    def study_dir(self) -> str:
        return os.path.join(self.workdir, self.study.tag)

    def run(self) -> list[str]:
        try:
            return self._run()
        finally:
            if self._swept_named:       # named selections follow the geometry; put them back on the unswept one
                from .geometry import build_geometry
                for comp in self.model.components():
                    try:
                        with self.model.scoped(comp):
                            build_geometry(self.model, display=False)
                    except Exception:
                        pass

    @property
    def _swept_named(self) -> bool:
        sweep = study_sweep(self.study)
        return sweep is not None and any(n.selection is not None and n.selection.named for n in self.model.root.walk())

    def comp_dir(self, comp: Node) -> str:
        return component_dir(self.model, self.study_dir(), comp.tag)

    def _run(self) -> list[str]:
        if study_backend(self.study) == "openfoam":
            from .backends.openfoam.runner import FoamStudy
            return FoamStudy(self).run()
        if study_backend(self.study) == "nastran":
            from .backends.nastran.runner import NastranStudy
            return NastranStudy(self).run()
        if study_backend(self.study) == "opencourant":
            from .backends.opencourant import OpCourantStudy
            return OpCourantStudy(self).run()
        if study_backend(self.study) == "optical":
            from .ray_optics import OpticalStudy
            return OpticalStudy(self).run()
        if study_backend(self.study) == "pdae":
            from .backends.pdae.runner import PdaeStudy
            return PdaeStudy(self).run()
        why = explicit_step_refusal(self.study, "Elmer") or elmer_feature_refusal(self.model, self.study)
        if why:
            raise RuntimeError(why)
        if self.inst is None:
            raise RuntimeError("Elmer was not found. Set the Elmer installation folder in Preferences.")
        steps = study_steps(self.study)
        if not steps:
            raise RuntimeError(f"{self.study.label} has no study steps")
        sweep = study_sweep(self.study)
        combos = sweep_combinations(self.model, sweep)
        pname = next(iter(combos[0]), None) if combos[0] else None
        values = [c.get(pname) if pname else None for c in combos]
        # Check for Study Extensions > Auxiliary Sweep when no Parametric Sweep is attached
        aux_step_idx = None
        aux_pname = None
        aux_values: list[float] = []
        if sweep is None:
            for si_chk, st_chk in enumerate(steps):
                ap, av = aux_sweep_values(self.model, st_chk)
                if ap and av:
                    aux_step_idx, aux_pname, aux_values = si_chk, ap, av
                    break
        sweep_mesh_constant = (sweep is not None and not sweep_affects_mesh(
            self.model, {k for c in combos for k in c.keys()}
        ))
        shared_meshes: dict = {}
        sdir = self.study_dir()
        if os.path.isdir(sdir):
            shutil.rmtree(sdir, ignore_errors=True)
        os.makedirs(sdir, exist_ok=True)
        # the components each step solves, ordered so that a component whose expressions use another's results
        # (comp1.aveop1(T)) is solved after it
        plan = [[c for c in component_order(self.model, step) if c in step_components(self.model, step)] for step in steps]
        order_max = max((len(component_order(self.model, step)) for step in steps), default=1)
        n_aux = len(aux_values) if aux_pname else 1
        total = max(1, max(len(values), n_aux) * sum(len(p) for p in plan))
        job = 0
        t_start = time.time()
        reuse = sweep is not None and len(values) > 1 and sweep.get("reuse", "auto") != "off"
        previous: dict = {}         # (component, step index) -> (restart file, mesh nodes) of the last sweep run
        cache = self.mesh_cache if isinstance(self.mesh_cache, dict) else (
            {self.model.components()[0].tag: self.mesh_cache} if self.mesh_cache is not None and self.model.components()
            else {})
        for vi, val in enumerate(values):
            overrides = dict(combos[vi]) if combos[vi] else None
            if pname:
                desc = ", ".join(f"{k} = {v:g}" for k, v in combos[vi].items())
                self.emit("message", f"Parametric sweep: {desc}  ({vi + 1}/{len(values)})")
                self.emit("sweep", f"{desc} ({vi + 1}/{len(values)})")
            meshes: dict = {}
            solved: dict = {}                      # component tag -> its latest solution folder in this run
            for si, step in enumerate(steps):
                if self._stop.is_set():
                    raise StudyCancelled()
                for comp in plan[si]:
                    with self.model.scoped(comp):
                        if comp.tag not in meshes:
                            self.emit("progress", (job / total, f"Meshing {comp.label}" if order_max > 1 else "Meshing"))
                            if overrides is None and comp.tag in cache:
                                mesh = cache[comp.tag]
                            elif sweep_mesh_constant and comp.tag in shared_meshes:
                                mesh = shared_meshes[comp.tag]
                            else:
                                mesh = build_mesh(self.model, overrides, inst=self.inst)
                                mesh.comp_tag = comp.tag
                                self.emit("mesh", mesh)
                                for m in mesh.messages:
                                    self.emit("message", m)
                                if sweep_mesh_constant:
                                    shared_meshes[comp.tag] = mesh
                            meshes[comp.tag] = mesh
                            st = mesh.stats
                            self.emit("message", (f"{comp.label}: " if order_max > 1 else "")
                                      + f"Mesh: {st['elements']} domain elements, {st['boundary_elements']} boundary "
                                      f"elements, {st['nodes']} nodes (order {st['order']}).")
                        mesh = meshes[comp.tag]
                        xvals = cross_values(self.model, comp, solved, overrides)
                        if aux_pname is not None and si == aux_step_idx:
                            use_cont = step.get("aux_cont", "on") != "off"
                            use_bt = use_cont and bool(step.get("aux_backtrack", True))
                            aux_tmp_idx = [0]

                            def _solve_aux(aval, prev_restart, is_target, tidx):
                                if self._stop.is_set():
                                    raise StudyCancelled()
                                a_overrides = {aux_pname: aval, **xvals}
                                if is_target:
                                    afolder = os.path.join(self.comp_dir(comp), f"sol_{tidx}_{si}")
                                    self.emit("message", f"Auxiliary sweep: {aux_pname} = {aval:g}  ({tidx + 1}/{len(aux_values)})")
                                    self.emit("sweep", f"{aux_pname} = {aval:g} ({tidx + 1}/{len(aux_values)})")
                                else:
                                    aux_tmp_idx[0] += 1
                                    afolder = os.path.join(self.comp_dir(comp), f"_aux_mid_{aux_tmp_idx[0]}_{si}")
                                acont = ("reuse" if (use_cont and prev_restart and os.path.exists(prev_restart))
                                         else ("save" if use_cont else None))
                                init = initial_solution(self.model, self.workdir, step, comp, mesh)
                                sif = build_sif(self.model, self.study, step, mesh.geometry, len(mesh.nodes),
                                                a_overrides, continuation=acont, save_restart=True,
                                                initial_restart=init is not None, nproc=self.nproc)
                                write_case(afolder, mesh.to_elmer(), sif.text)
                                if init is not None:
                                    shutil.copyfile(init, os.path.join(afolder, "mesh", "initial.result"))
                                if acont == "reuse":
                                    shutil.copyfile(prev_restart, os.path.join(afolder, "mesh", "previous.result"))
                                    self.emit("message", f"{step.label}: continuation from previous converged solution")
                                topology_to_npz(mesh, os.path.join(afolder, "mesh.npz"))
                                rs_a = self._run_elmer(afolder, step, job, total,
                                                       solver_variables(sif.text), circuit_sources(sif.text))
                                meta_a = dict(sif.meta)
                                meta_a["warnings"] = list(sif.meta.get("warnings") or [])
                                meta_a["selections"] = {n.tag: list(n.selection.entities) for n in self.model.root.walk()
                                                        if n.selection is not None and n.selection.named}
                                for tag, (_lvl, ents) in getattr(mesh.geometry, "named", {}).items():
                                    meta_a["selections"].setdefault(tag, [int(e) for e in ents])
                                meta_a.update({
                                    "comp": comp.tag, "xrefs": xvals.get("__xrefs__", {}),
                                    "eigen": rs_a.eigen, "sweep_param": aux_pname, "sweep_value": aval,
                                    "sweep_params": {aux_pname: aval},
                                    "step_index": si, "sweep_index": tidx, "tunit": step.get("tunit", "s"),
                                    "returncode": getattr(rs_a, "returncode", None), "elapsed": time.time() - t_start,
                                })
                                status_a, diags_a = judge_run(rs_a, sif.meta, afolder, step.label)
                                meta_a.update({"status": status_a, "diagnostics": diags_a,
                                               "params": dict(self.model.parameters({aux_pname: aval}))})
                                with open(os.path.join(afolder, "model.json"), "w") as f:
                                    f.write(self.model.to_json())
                                if status_a != "failed" and meta_a.get("turbulence"):
                                    self._emit_turbulence_warnings(afolder, meta_a)
                                write_solution_meta(afolder, meta_a)
                                with open(os.path.join(afolder, "solver.log"), "w", errors="replace") as f:
                                    f.write("\n".join(rs_a.lines))
                                if status_a == "failed":
                                    raise StudyRunError(elmer_failed_message(diags_a, meta_a) or f"{step.label}: solver run failed",
                                                        "failed", afolder, diags_a)
                                if status_a == "not converged":
                                    if use_bt or self.study.get("nonconv", "stop") != "keep":
                                        raise StudyNotConverged(elmer_nonconv_message(diags_a, meta_a),
                                                                "not converged", afolder, diags_a)
                                    for d in diags_a:
                                        self.emit("warning", f"NOT CONVERGED: {d}")
                                if is_target:
                                    self.folders.append(afolder)
                                return os.path.join(afolder, "mesh", "restart.result")

                            try:
                                solve_continuation_sequence(
                                    aux_values, _solve_aux, backtrack=use_bt,
                                    on_log=lambda m: self.emit("message", m),
                                )
                            finally:
                                for tmp_d in glob.glob(os.path.join(self.comp_dir(comp), f"_aux_mid_*_{si}")):
                                    shutil.rmtree(tmp_d, ignore_errors=True)
                            job += len(aux_values)
                            self.emit("progress", (min(1.0, job / total), "Done"))
                            solved[comp.tag] = self.folders[-1]
                            continue
                        step_overrides = {**(overrides or {}), **xvals} or None
                        if xvals:
                            self.emit("message", f"{comp.label}: " + ", ".join(
                                f"{k} = {v:.6g}" for k, v in xvals["__xrefs__"].items()))
                        folder = os.path.join(self.comp_dir(comp), f"sol_{vi}_{si}")
                        from .deforming import DeformingRun, deforming_setup
                        dsetup = deforming_setup(self.model, step)
                        if dsetup is not None:                     # deforming electrodes: one solve per time step
                            os.makedirs(folder, exist_ok=True)
                            DeformingRun(self, dsetup, step, mesh, folder, step_overrides, combos[vi], (pname, val)).run()
                            self.folders.append(folder)
                            job += 1
                            self.emit("progress", (job / total, "Done"))
                            solved[comp.tag] = folder
                            continue
                        cont, prev = None, previous.get((comp.tag, si))
                        if reuse and step.kind == "study.stationary":
                            same = prev is not None and prev[1].shape == np.shape(mesh.nodes) and \
                                np.allclose(prev[1], mesh.nodes, rtol=0, atol=1e-12 * (np.ptp(prev[1]) or 1))
                            cont = "reuse" if same and os.path.exists(prev[0]) else "save"
                        ctrl = CurrentControl(self.model, comp, step, step_overrides)
                        while True:                    # once, or until a total-current electrode carries its current
                            if ctrl.node is not None:
                                step_overrides = ctrl.overrides(step_overrides)
                            init = initial_solution(self.model, self.workdir, step, comp, mesh)
                            sif = build_sif(self.model, self.study, step, mesh.geometry, len(mesh.nodes), step_overrides,
                                            continuation=cont, save_restart=True, initial_restart=init is not None,
                                            nproc=self.nproc)
                            thick = wall_element_warning(mesh, sif.meta.get("turbulence"))
                            if thick:
                                sif.meta.setdefault("warnings", []).append(thick)
                            for w in sif.meta.get("warnings", []):
                                self.emit("warning", w)
                            write_case(folder, mesh.to_elmer(), sif.text)
                            if init is not None:
                                shutil.copyfile(init, os.path.join(folder, "mesh", "initial.result"))
                                self.emit("message", f"{step.label}: initial values from "
                                                     f"{self.model.by_tag(step.get('initsol')).label}")
                            if cont == "reuse":
                                shutil.copyfile(prev[0], os.path.join(folder, "mesh", "previous.result"))
                                self.emit("message", f"{step.label}: starting from the previous parameter's solution")
                            topology_to_npz(mesh, os.path.join(folder, "mesh.npz"))
                            self.emit("message", f"{step.label}: solving {', '.join(sif.meta['physics'])} "
                                                 f"(case folder {folder})")
                            if step.kind == "study.time":           # probes follow the output steps as they are written
                                live = dict(sif.meta, comp=comp.tag, tunit=step.get("tunit", "s"))
                                tfac = units.unit_info(live["tunit"])[0]
                                live["times"] = [t / tfac for t in live.get("times", [])]
                                self.emit("live", (folder, live))
                            rs = self._run_elmer(folder, step, job, total, solver_variables(sif.text), circuit_sources(sif.text))
                            meta = dict(sif.meta)
                            meta["warnings"] = list(sif.meta.get("warnings") or [])
                            meta["selections"] = {n.tag: list(n.selection.entities) for n in self.model.root.walk()
                                                  if n.selection is not None and n.selection.named}
                            # the geometry selections themselves, so that results made later (a Line Graph on a Box Selection)
                            # resolve them as this run's geometry did
                            for tag, (_lvl, ents) in getattr(mesh.geometry, "named", {}).items():
                                meta["selections"].setdefault(tag, [int(e) for e in ents])
                            meta.update({"comp": comp.tag, "xrefs": xvals.get("__xrefs__", {}),
                                         "eigen": rs.eigen, "sweep_param": pname, "sweep_value": val,
                                         "sweep_params": dict(combos[vi]) if combos[vi] else {},
                                         "step_index": si, "sweep_index": vi, "tunit": step.get("tunit", "s"),
                                         "returncode": getattr(rs, "returncode", None), "elapsed": time.time() - t_start})
                            if step.kind == "study.time":
                                tfac = units.unit_info(step.get("tunit", "s"))[0]
                                meta["times"] = [t / tfac for t in meta.get("times", [])]
                            status, diagnostics = judge_run(rs, sif.meta, folder, step.label)
                            shapes = []
                            if step.kind == "study.eigen" and status != "failed":
                                # eigenvalues without mode shapes: say so, the plots would show zeros as a result
                                shapes = [f"{step.label}: {p}" for p in mode_shape_problems(folder, len(rs.eigen))]
                                diagnostics = diagnostics + shapes
                            meta.update({"status": status, "diagnostics": diagnostics,
                                         # provenance: the inputs this solution was computed from (results evaluate with these
                                         # parameter values, not later edits of the model)
                                         "params": dict(self.model.parameters(overrides))})
                            if ctrl.node is not None:            # the potential this solution was computed with
                                meta["params"][ctrl.param] = ctrl.phi
                            with open(os.path.join(folder, "model.json"), "w") as f:
                                f.write(self.model.to_json())
                            if status != "failed" and meta.get("turbulence"):
                                self._emit_turbulence_warnings(folder, meta)
                            write_solution_meta(folder, meta)
                            with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                                f.write("\n".join(rs.lines))
                            if status == "failed":
                                raise StudyRunError(elmer_failed_message(diagnostics, meta) or f"{step.label}: solver run failed",
                                                    "failed", folder, diagnostics)
                            for d in shapes:
                                self.emit("warning", f"NO MODE SHAPE: {d}")
                            if status == "not converged":
                                if self.study.get("nonconv", "stop") != "keep":
                                    raise StudyNotConverged(elmer_nonconv_message(diagnostics, meta),
                                                            "not converged", folder, diagnostics)
                                for d in diagnostics:
                                    self.emit("warning", f"NOT CONVERGED: {d}")
                            if ctrl.node is None:
                                break
                            current = ctrl.measure(folder, mesh)
                            sym = "i_avg" if ctrl.control == "avg_current" else "I"
                            self.emit("message", f"{ctrl.node.label}: phis = {ctrl.phi:.6g} V gives {sym} = "
                                                  f"{current:.6g} {ctrl.unit_label} (set: {ctrl.target:.6g} {ctrl.unit_label})")
                            if ctrl.update(current):
                                break
                        self.folders.append(folder)
                        if cont:
                            previous[(comp.tag, si)] = (os.path.join(folder, "mesh", "restart.result"), np.array(mesh.nodes, float))
                        job += 1
                        self.emit("progress", (job / total, "Done"))
                        if rs.eigen:
                            import math
                            fs = ", ".join(f"{math.sqrt(abs(l)) / (2 * math.pi):.6g}" for l in rs.eigen)
                            self.emit("message", f"Eigenfrequencies (Hz): {fs}")
                        solved[comp.tag] = folder
        self.emit("message", f"Solution time: {time.time() - t_start:.1f} s")
        return self.folders

    def _emit_turbulence_warnings(self, folder: str, meta: dict) -> None:
        """Check wall y+ and property evaluation for a finished turbulent run without ever aborting the study."""
        try:
            sol = Solution(folder, meta)
            sol.params = dict(meta.get("params") or {})
            fi = sol.frame_index("last")
            if fi >= 0:
                sol.arrays(fi)
            for w in sol.turbulence_warnings:
                meta["warnings"].append(w)
                self.emit("warning", w)
            for w in (turbulence_reset_warning(sol), turbulence_yplus_warning(sol, fi)):
                if w:
                    meta["warnings"].append(w)
                    self.emit("warning", w)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, units.ExprError) as exc:
            msg = f"Turbulence post-processing check skipped: {exc}"
            meta["warnings"].append(msg)
            self.emit("warning", msg)

    @property
    def nproc(self) -> int:
        """MPI processes of this study's Elmer runs: the study's Number of MPI processes when this Elmer can run
        them, else 1, with a warning (once) that says what is missing."""
        if getattr(self, "_nproc", None) is None:
            n = max(1, int(self.study.get("np", 1) or 1))
            why = parallel_problem(self.inst, n)
            if why:
                self.emit("warning", f"{self.study.label}: running serially instead of on {n} MPI processes: {why}.")
                n = 1
            self._nproc = n
        return self._nproc

    def _run_elmer(self, folder, step, job, total, variables=(), sources=()) -> RunState:
        nproc = self.nproc
        seen_keywords: set = set()
        pc = partition_command(self.inst, nproc)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if pc:
            r = subprocess.run(pc, cwd=folder, env=self.inst.env(), capture_output=True, text=True, errors="replace",
                               creationflags=flags)
            if not os.path.isdir(os.path.join(folder, "mesh", f"partitioning.{nproc}")):
                tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:])
                self.emit("warning", f"{step.label}: ElmerGrid did not partition the mesh into {nproc} parts "
                                     f"(exit code {r.returncode}); running serially.\n{tail}")
                nproc = 1
        rs = RunState()
        self._proc = subprocess.Popen(solver_command(self.inst, nproc), cwd=folder, env=self.inst.env(),
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                      creationflags=flags, bufsize=1)
        for line in self._proc.stdout:
            line = line.rstrip("\n")
            ev = rs.feed(line)
            self.emit("log", line)
            for problem in keyword_problems([line], variables, seen_keywords, sources):
                self.emit("warning", problem)
            if ev == "conv":
                self.emit("conv", rs.conv[-1])
            elif ev == "step" and rs.step[1]:
                frac = (job + rs.step[0] / rs.step[1]) / total
                self.emit("progress", (frac, f"{step.label}: step {rs.step[0]}/{rs.step[1]}"))
            elif ev == "error":
                self.emit("error_line", line)
            if self._stop.is_set():
                break
        self._proc.wait()
        rs.returncode = self._proc.returncode
        self._proc = None
        if self._stop.is_set():
            raise StudyCancelled()
        return rs
