"""Generate an Elmer Solver Input File (.sif) from the model tree.

Assembly rules (COMSOL semantics mapped to Elmer):
  * every geometry domain is one Elmer body (body id = domain number);
  * per domain, contributions of all active physics features are merged, later
    features in a physics interface override earlier ones on the same entity;
  * boundaries with identical merged keywords share one Boundary Condition section.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import units
from .builder import ensure_solver_configs, physics_nodes, step_components, study_steps
from .materials import MATPROPS
from .model import Model, Node, is_axisymmetric, space_dim
from .physics import COUPLINGS, FEATURES, initial_velocity_refusal, instance_variable, physics_def

SIGMA_SB = 5.670374419e-08


# physics whose fields an identity pair keeps continuous (mortar projection of a scalar field)
MORTAR_PHYSICS = {"ht", "es", "ec", "pde"}


class SifError(ValueError):
    pass


def elmer_feature_refusal(model: Model, study: Node) -> str | None:
    """Why Elmer cannot solve *study*: a feature of an interface it solves is for another backend only, or None."""
    for step in study_steps(study):
        sel = step.props.get("physics", {}) or {}
        for comp in step_components(model, step):
            for ph in physics_nodes(model, comp):
                if ph.enabled and sel.get(ph.tag, True):
                    why = initial_velocity_refusal(ph, "Elmer")
                    if why:
                        return why
    return None


# --------------------------------------------------------------------------- value helpers
def parse_list(text: str, params=None) -> list[float]:
    """Parse 'range(a,step,b)', 'a b c', 'a,b,c' (values may carry units)."""
    s = str(text).strip()
    out: list[float] = []
    for part in re.split(r"\s+(?![^()]*\))", s):
        part = part.strip().strip(",")
        if not part:
            continue
        m = re.fullmatch(r"range\((.+)\)", part)
        if m:
            args = [float(np.real(units.evaluate(a, params or {}))) for a in _split_args(m.group(1))]
            if len(args) != 3:
                raise SifError("range() takes (start, step, stop)")
            a, st, b = args
            if st == 0:
                raise SifError("range() step must be non-zero")
            n = int(math.floor((b - a) / st + 1e-9)) + 1
            out.extend(a + i * st for i in range(max(n, 0)))
        else:
            for p in part.split(","):
                if p.strip():
                    out.append(float(np.real(units.evaluate(p, params or {}))))
    return out


def time_groups(times) -> list[tuple[float, int]]:
    """Output times as runs of equal steps [(dt, n), ...] (Elmer's Timestep Sizes / Intervals arrays), so that
    'range(0,0.01,0.1) range(0.2,0.1,1) range(2,1,100)' marches with growing steps.  A time repeated where two
    ranges meet counts once."""
    ts = sorted(times)
    if len(ts) < 2:
        raise SifError("Time Dependent: specify at least two output times, e.g. range(0,0.1,1)")
    scale = max(abs(ts[-1] - ts[0]), 1e-30)
    keep = [ts[0]]
    for t in ts[1:]:
        if t - keep[-1] > 1e-9 * scale:
            keep.append(t)
    if len(keep) < 2 or list(times) != sorted(times):
        raise SifError("Time Dependent: output times must be increasing")
    groups: list[list] = []
    for dt in np.diff(keep):
        if groups and abs(dt - groups[-1][0]) <= 1e-6 * max(dt, groups[-1][0]):
            groups[-1][1] += 1
        else:
            groups.append([float(dt), 1])
    return [(dt, n) for dt, n in groups]


def _split_args(s):
    depth, cur, args = 0, "", []
    for ch in s:
        if ch == "," and depth == 0:
            args.append(cur)
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    args.append(cur)
    return [a.strip() for a in args]


def fmt_num(v: float) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        return str(v)
    if v == 0:
        return "0.0"
    return f"{v:.12g}" if ("e" in f"{v:.12g}" or "." in f"{v:.12g}") else f"{v:.12g}.0"


FILE_KEYS = {"Solver Input File", "Output File Name", "Control Procedure", "Output File", "Restart File", "Filename"}
# the second result file: elemental fields averaged within each body, its nodes doubled at the body interfaces
SIDES_NAME = "sides"
# the file SaveScalars writes Elmer's global results ("res: ...") to, one row per saved frame
SCALARS_FILE = "scalars.dat"


def kw_line(key: str, val, indent="  ") -> str:
    if isinstance(val, bool):
        return f"{indent}{key} = Logical {'True' if val else 'False'}"
    if isinstance(val, int):
        return f"{indent}{key} = Integer {val}"
    if isinstance(val, float):
        return f"{indent}{key} = Real {fmt_num(val)}"
    if isinstance(val, tuple):
        return f"{indent}{key} = " + " ".join(f'"{x}"' for x in val)
    if isinstance(val, SifValue):
        return f"{indent}{key} = {val.text}"
    if isinstance(val, list):
        return f"{indent}{key}({len(val)}) = " + " ".join(str(x) for x in val)
    s = str(val)
    if key in FILE_KEYS:
        return f'{indent}{key} = File "{s}"'
    if s.startswith(("Variable ", "Equals ", "Real", "Integer", "Logical", "String", "-dofs")) or "[" in s:
        return f"{indent}{key} = {s}"
    if key in ("Equation", "Variable", "Exec Solver", "Linear System Solver", "Linear System Direct Method",
               "Linear System Iterative Method", "Linear System Preconditioning", "Flux Variable", "Flux Coefficient",
               "Potential Variable", "Output File Name", "Output Format", "Radiation", "Convection",
               "Timestepping Method", "Simulation Type", "Coordinate System", "Eigen System Select"):
        return f'{indent}{key} = String "{s}"' if key not in ("Variable",) else f"{indent}{key} = {s}"
    return f'{indent}{key} = String "{s}"'


@dataclass(frozen=True)
class SifValue:
    text: str
    depends: tuple = ()

    def __str__(self):
        return self.text


def _freeze(d: dict):
    return tuple(sorted((k, v.text if isinstance(v, SifValue) else v) for k, v in d.items()))


# --------------------------------------------------------------------------- context
@dataclass
class SolverEntry:
    physics: Node | None
    keywords: dict
    post: bool = False
    sid: int = 0
    domains: set | None = None


# MATC, Elmer's expression language, copies every expression and every "$" line into a buffer of 4096 characters
# without looking at the length: a longer one is cut off, so that Elmer solves with a different expression and reports
# success, or it crashes.  Nothing longer is ever written (check_matc).
MATC_MAX = 4095


def check_matc(text: str) -> None:
    """Refuse an Elmer input file with an expression that MATC cannot hold."""
    key = ""
    for line in text.splitlines():
        if line.startswith("$"):
            n, what = len(line) - 1, f"The helper function '{line[1:].split('{')[0].replace('function', '').strip()}'"
        else:
            if re.match(r"\s*\w[^=\"]* = ", line):
                key = line.split("=")[0].strip()
            m = re.search(r'\bMATC\s+"([^"]*)"', line, re.I)
            if m is None:
                continue
            n, what = len(m.group(1)), f"The expression for '{key}'"
        if n > MATC_MAX:
            raise SifError(f"{what} becomes {n} characters long in Elmer's input file. Elmer reads at most {MATC_MAX} and "
                           "would calculate with a part of it. Use shorter or fewer nested functions, or tabulate the "
                           "values in an Interpolation function.")


def interp_terms(pts, a: str) -> list[str]:
    """Piecewise-linear interpolation (constant outside the table) as terms of a sum in which one term is not zero."""
    out = [f"({fmt_num(pts[0][1])})*({a}<({fmt_num(pts[0][0])}))"]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x1 > x0:
            lo, hi = f"({fmt_num(x0)})", f"({fmt_num(x1)})"
            out.append(f"(({fmt_num(y0)})+({fmt_num((y1 - y0) / (x1 - x0))})*({a}-{lo}))*({a}>={lo})*({a}<{hi})")
    return out + [f"({fmt_num(pts[-1][1])})*({a}>=({fmt_num(pts[-1][0])}))"]


def matc_sum(name: str, args: str, terms: list[str]) -> dict[str, str]:
    """A MATC function that returns the sum of *terms*, as definition lines by function name.  Many terms are spread over
    several functions, because a line has a limited length (MATC_MAX)."""
    parts, size = [[]], 0
    for x in terms:
        if parts[-1] and size + len(x) > 3000:
            parts.append([])
            size = 0
        parts[-1].append(x)
        size += len(x) + 1
    if len(parts) == 1:
        return {name: f"$ function {name}({args}) {{ _{name} = {'+'.join(parts[0])} }}"}
    out, calls = {}, []
    for i, part in enumerate(parts, 1):
        out.update(matc_sum(f"{name}_{i}", args, part))
        calls.append(f"{name}_{i}({args})")
    out.update(matc_sum(name, args, calls))
    return out


def _smooth_step_expr(arg: str, loc: str, width: str) -> str:
    """C2 quintic smooth Heaviside transitioning from 0 to 1 across [loc - width/2, loc + width/2]."""
    s = f"min(max((({arg})-({loc}))/({width})+0.5, 0), 1)"
    return f"(({s})^3*(10-15*({s})+6*({s})^2))"


def func_to_expr(node: Node, params: dict) -> tuple[list[str], str] | None:
    """Compile a Global Definitions function node (analytic, step, ramp, rect, piecewise) to (args, expr_str)."""
    k = node.kind
    if k == "func.analytic":
        args = [a.strip() for a in str(node.get("args", "x")).split(",") if a.strip()]
        return args, str(node.get("expr", "0"))
    if k == "func.step":
        loc = f"({node.get('loc', '0')})"
        fv = f"({node.get('from_v', '0')})"
        tv = f"({node.get('to_v', '1')})"
        sm_on = bool(node.get("smooth_on", True))
        w_str = str(node.get("smooth", "0.1") or "0").strip()
        try:
            if float(complex(units.evaluate(w_str, params)).real) <= 0:
                sm_on = False
        except Exception:
            pass
        h = _smooth_step_expr("x", loc, f"({w_str})") if sm_on else f"(x>={loc})"
        return ["x"], f"({fv}+({tv}-{fv})*({h}))"
    if k == "func.ramp":
        loc = f"({node.get('loc', '0')})"
        sl = f"({node.get('slope', '1')})"
        base = f"(max(x-{loc}, 0)*{sl})"
        if node.get("cutoff_on"):
            cut = f"({node.get('cutoff', '1')})"
            try:
                neg = float(complex(units.evaluate(sl, params)).real) < 0
            except Exception:
                neg = False
            base = f"({'max' if neg else 'min'}({base}, {cut}))"
        return ["x"], base
    if k == "func.rect":
        lo = f"({node.get('lower', '0')})"
        hi = f"({node.get('upper', '0.5')})"
        vi = f"({node.get('val_in', '1')})"
        vo = f"({node.get('val_out', '0')})"
        arg = "x"
        if node.get("periodic"):
            per = f"({node.get('period', '1')})"
            arg = f"(x-{per}*floor(x/{per}))"
        sm_on = bool(node.get("smooth_on", False))
        w_str = str(node.get("smooth", "0.05") or "0").strip()
        try:
            if float(complex(units.evaluate(w_str, params)).real) <= 0:
                sm_on = False
        except Exception:
            pass
        if sm_on:
            h = f"({_smooth_step_expr(arg, lo, f'({w_str})')}-{_smooth_step_expr(arg, hi, f'({w_str})')})"
        else:
            h = f"(({arg}>={lo})*({arg}<={hi}))"
        return ["x"], f"({vo}+({vi}-{vo})*({h}))"
    if k == "func.pw":
        arg = str(node.get("arg", "x") or "x").strip() or "x"
        rows = [r for r in (node.get("table") or []) if str(r.get("expr", "")).strip()]
        if not rows:
            return [arg], "0"
        terms = []
        for idx, r in enumerate(rows):
            a = f"({r.get('start', '0')})"
            b = f"({r.get('end', '1')})"
            ex = f"({r.get('expr', '0')})"
            op_hi = "<=" if idx == len(rows) - 1 else "<"
            terms.append(f"({ex}*(({arg}>={a})*({arg}{op_hi}{b})))")
        return [arg], "(" + "+".join(terms) + ")"
    return None


def global_eval_funcs(global_defs, params: dict) -> dict:
    """Python callables for enabled Global Definitions functions (used in Python-side expression evaluation such as
    time-dependent CurrentControl targets and results)."""
    out = {}
    if global_defs is None:
        return out
    for n in global_defs.children:
        if not n.enabled:
            continue
        fname = str(n.get("fname", n.tag) or n.tag).strip()
        if not fname:
            continue
        compiled = func_to_expr(n, params)
        if compiled is not None:
            args, body = compiled

            def _make_fn(a_names, expr_str):
                def _fn(*vals):
                    env = {**params, **dict(zip(a_names, vals))}
                    return units.evaluate(expr_str, env, out)
                return _fn

            out[fname] = _make_fn(args, body)
        elif n.kind == "func.interp":
            pts = []
            for r in n.get("table", []):
                try:
                    pts.append((float(units.evaluate(r.get("x", "0"), params)),
                                float(units.evaluate(r.get("y", "0"), params))))
                except Exception:
                    continue
            pts.sort()
            if len(pts) >= 2:
                xs = np.array([p[0] for p in pts], float)
                ys = np.array([p[1] for p in pts], float)
                out[fname] = lambda x, _xs=xs, _ys=ys: np.interp(x, _xs, _ys)
    return out


class SifContext:
    def __init__(self, model: Model, study: Node, step: Node, geo, n_nodes: int = 0, overrides=None):
        self.model = model
        self.study = study
        self.step = step
        self.geo = geo                     # GeometryResult (numbering/adjacency)
        self.comp = model.component
        self.sdim = space_dim(self.comp)
        self.axi = is_axisymmetric(self.comp)
        self.params = model.parameters(overrides)
        # other components' coupling operators (comp1.aveop1(T)), evaluated on their solutions by the runner
        self.xrefs: dict[str, str] = {}
        for i, (text, v) in enumerate(((overrides or {}).get("__xrefs__") or {}).items()):
            self.xrefs[text] = f"xref{i}_"
            self.params[f"xref{i}_"] = float(v)
        self.n_nodes = n_nodes
        self.equation_extra: dict = {}
        self.nonlinear: set[str] = set()
        self.phys_nonlinear: dict[str, set[str]] = {}  # physics tag -> set of nonlinear variables
        self.warnings: list[str] = []
        # asked for by the physics: elemental fields to write per body (they jump at material interfaces), and
        # Elmer's global results ("res: ...") to write with SaveScalars
        self.side_fields: list[str] = []
        self.side_scalars: list[str] = []
        self.save_scalars = False
        self.matc_defs: dict[str, str] = {}
        self.extra_matc_funcs: set[str] = set()
        self.components: list[dict] = []          # Elmer Circuit components (cir)
        self._seen_components: set[tuple] = set()
        self.circuit_bf_extra: dict[str, float] = {}
        self.circuit_offsets: dict[str, float] = {}
        self.circuit_nodes: dict[str, str] = {}
        self._current_physics: Node | None = None
        self.active = self._active_physics()
        # Seed initial guess for current-controlled electrodes when build_sif is called outside CurrentControl
        # (e.g. Study > Show Elmer Input File) so phis_<tag> is always defined.
        for ph in self.active:
            if physics_def(ph.kind).id == "cd":
                for f in ph.children:
                    if f.kind == "cd.es" and f.enabled and f.get("control", "potential") in ("current", "avg_current"):
                        pk = f"phis_{f.tag}"
                        if pk not in self.params:
                            try:
                                self.params[pk] = float(np.real(units.evaluate(str(f.get("phis", "0[V]")), self.params)))
                            except Exception:
                                self.params[pk] = 0.0
        self.fields = self._fields()
        self.funcs, self.interp = self._functions()
        self.variables = self._variables()
        self.freq_terms: list[str] = []
        self.freq_expr = self._freq_expr()

    def add_matc_def(self, name: str, line: str):
        self.matc_defs[name] = line
        self.extra_matc_funcs.add(name)

    def _freq_expr(self) -> str | None:
        """COMSOL's `freq` in physics expressions: the study frequency; in a frequency sweep (Elmer Scanning,
        Time = 1, 2, ...) a piecewise function of Time."""
        if self.step.kind != "study.freq":
            return None
        try:
            ffac = units.unit_info(self.step.get("funit", "Hz"))[0]
            freqs = [f * ffac for f in parse_list(self.step.get("freqs", "500"), self.params)]
        except Exception:
            return None
        if not freqs:
            return None
        if len(freqs) == 1:
            return fmt_num(freqs[0])
        terms = [f"{fmt_num(f)}*(t>{i + 0.5})*(t<{i + 1.5})" for i, f in enumerate(freqs)]
        if len(terms) > 10:                               # a function of its own, defined where it is used (value)
            self.freq_terms = terms
            return "stfreq(t)"
        return "(" + "+".join(terms) + ")"

    # -- active physics
    def _active_physics(self) -> list[Node]:
        sel = self.step.props.get("physics", {})
        out = []
        for ph in physics_nodes(self.model):
            if ph.enabled and sel.get(ph.tag, True) and physics_def(ph.kind).elmer:
                pd = physics_def(ph.kind)
                skind = self.step.kind.split(".", 1)[1]
                if skind not in pd.studies and not (skind == "time" and "time" in pd.studies):
                    raise SifError(f"{ph.label} does not support the {self.step.type.title} study step")
                out.append(ph)
        if not out:
            raise SifError("No physics interface is selected for solving in this study step")
        ids = [physics_def(p.kind).id for p in out]
        for p in out:
            for c in physics_def(p.kind).conflicts:
                if c in ids:
                    raise SifError(f"{p.label} cannot be solved together with {c} (both use the variable 'Potential')")
        return out

    def _fields(self):
        f = {"x": "Coordinate 1", "y": "Coordinate 2", "z": "Coordinate 3", "t": "Time",
             # derived fields other solvers provide (only written into the .sif where an expression uses them)
             "dphildx": "phil Grad 1", "dphildy": "phil Grad 2", "dphildz": "phil Grad 3",
             "phil_flux_x": "phil Flux 1", "phil_flux_y": "phil Flux 2", "phil_flux_z": "phil Flux 3",
             "u_spf_x": "Velocity 1", "u_spf_y": "Velocity 2", "u_spf_z": "Velocity 3"}
        if self.axi:
            f.update({"r": "Coordinate 1", "z": "Coordinate 2"})
        for ph in physics_nodes(self.model):
            inst = instance_variable(ph)
            if inst is not None:
                f.setdefault(*inst)
                continue
            for sym, (var, _lbl, _u) in physics_def(ph.kind).depvars.items():
                f.setdefault(sym, var)
            if physics_def(ph.kind).id == "cd" and any(c.enabled and c.kind == "cd.electrode" for c in ph.children):
                f.setdefault("phis", "phis")
        return f

    def _functions(self):
        funcs, interp = {}, {}
        g = self.model.global_defs
        for n in (g.children if g else []):
            if not n.enabled:
                continue
            compiled = func_to_expr(n, self.params)
            if compiled is not None:
                funcs[n.get("fname", n.tag)] = compiled
            elif n.kind == "func.interp":
                pts = []
                for r in n.get("table", []):
                    try:
                        pts.append((float(units.evaluate(r.get("x", "0"), self.params)),
                                    float(units.evaluate(r.get("y", "0"), self.params))))
                    except Exception:
                        continue
                interp[n.get("fname", n.tag)] = sorted(pts)
        return funcs, interp

    def _variables(self):
        out = {}
        defs = self.comp.child("definitions") if self.comp else None
        for n in (defs.children if defs else []):
            if n.kind == "variables" and n.enabled:
                for r in n.get("table", []):
                    nm = str(r.get("name", "")).strip()
                    if nm:
                        out[nm] = str(r.get("expr", "0"))
        return out

    def _xsub(self, s: str) -> str:
        for text, sym in self.xrefs.items():
            s = s.replace(text, sym)
        if self.comp is not None:                       # its own component's prefix is allowed (comp1.T in comp1)
            s = re.sub(rf"(?<![\w.]){re.escape(self.comp.tag)}\.(?=[A-Za-z_])", "", s)
        if re.search(r"(?<![\w.])comp\w*\.\w", s) and any(re.search(rf"(?<![\w.]){c.tag}\.\w", s)
                                                         for c in self.model.components()):
            raise SifError(f"'{s}' uses another component: only its coupling operators can be used, and only when "
                           "that component is solved in the same study")
        return s

    def _expand(self, expr: str) -> str:
        s = self._xsub(str(expr))
        for _ in range(8):
            changed = False
            for nm, ex in self.variables.items():
                new = re.sub(rf"(?<![\w.]){re.escape(nm)}(?![\w(])", f"({ex})", s)
                if new != s:
                    s, changed = new, True
            if not changed:
                break
        return s

    # -- values
    def value(self, expr) -> SifValue:
        if isinstance(expr, (int, float)):
            return SifValue(f"Real {fmt_num(float(expr))}")
        s = self._expand(str(expr).strip() or "0")
        if self.freq_expr is not None:
            s, used = re.subn(r"(?<![\w.])freq(?![\w(])", self.freq_expr, s)
            if used and self.freq_terms:
                for name, line in matc_sum("stfreq", "t", self.freq_terms).items():
                    self.add_matc_def(name, line)
        m = re.fullmatch(r"\s*(\w+)\(\s*(\w+)\s*\)\s*", s)
        if m and m.group(1) in self.interp and m.group(2) in self.fields:
            var = self.fields[m.group(2)]
            rows = "\n".join(f"      {fmt_num(x)} {fmt_num(y)}" for x, y in self.interp[m.group(1)])
            self._mark_dep([var])
            return SifValue(f"Variable {var}\n    Real\n{rows}\n    End", (var,))
        s = self.matc_expr(s)
        try:
            r = units.to_matc(s, self.params, self.fields, extra_funcs=self.extra_matc_funcs or None)
        except units.ExprError as exc:
            raise SifError(f"{exc}") from exc
        if isinstance(r, float):
            return SifValue(f"Real {fmt_num(r)}")
        variables, code = r
        self._mark_dep(variables)
        return SifValue(f'Variable {", ".join(variables)}\n    Real MATC "{code}"', tuple(variables))

    def matc_expr(self, s: str) -> str:
        """An expression as MATC gets it: the analytic functions written out, the interpolation functions called.  An
        expression without fields is a number, which Studio calculates itself."""
        s = self._inline_analytic(s)
        try:
            fixed = units.free_symbols(s) <= set(self.params) | set(units.CONSTANTS)
        except units.ExprError:
            fixed = True                                  # refused with its reason by the caller
        if fixed:
            return self._inline_interp(s)
        for name, pts in self.interp.items():
            pat = re.compile(rf"(?<![\w.]){re.escape(name)}\(")
            if len(pts) >= 2 and pat.search(s):
                for fn, line in matc_sum(f"sttab_{name}", "a", interp_terms(pts, "a")).items():
                    self.add_matc_def(fn, line)
                s = pat.sub(f"sttab_{name}(", s)
        return s

    def _inline_funcs(self, s: str) -> str:
        return self._inline_interp(self._inline_analytic(s))

    def _inline_analytic(self, s: str) -> str:
        for _ in range(4):
            changed = False
            for name, (args, body) in self.funcs.items():
                pat = re.compile(rf"(?<![\w.]){re.escape(name)}\(")
                m = pat.search(s)
                while m:
                    start = m.end()
                    depth, i = 1, start
                    while i < len(s) and depth:
                        depth += s[i] == "("
                        depth -= s[i] == ")"
                        i += 1
                    actual = _split_args(s[start:i - 1])
                    b = body
                    for a, v in zip(args, actual):
                        b = re.sub(rf"(?<![\w.]){re.escape(a)}(?![\w(])", f"({v})", b)
                    s = s[:m.start()] + f"({b})" + s[i:]
                    changed = True
                    m = pat.search(s)
            if not changed:
                break
        return s

    def _inline_interp(self, s: str) -> str:
        """Interpolation functions used inside a larger expression become piecewise-linear expressions
        (constant extrapolation), built from comparisons so that MATC can evaluate them."""
        for name, pts in self.interp.items():
            pat = re.compile(rf"(?<![\w.]){re.escape(name)}\(")
            m = pat.search(s)
            while m and len(pts) >= 2:
                start = m.end()
                depth, i = 1, start
                while i < len(s) and depth:
                    depth += s[i] == "("
                    depth -= s[i] == ")"
                    i += 1
                a = f"({s[start:i - 1]})"
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                N = lambda v: f"({fmt_num(v)})"  # noqa: E731
                terms = [N(ys[0])]
                for k in range(len(xs) - 1):
                    x0, x1 = xs[k], xs[k + 1]
                    if x1 <= x0:
                        continue
                    slope = (ys[k + 1] - ys[k]) / (x1 - x0)
                    lo = f"({a}*({a}>{N(x0)})+{N(x0)}*({a}<={N(x0)}))"          # max(a, x0)
                    cl = f"({lo}*({lo}<{N(x1)})+{N(x1)}*({lo}>={N(x1)}))"       # min(., x1)
                    terms.append(f"{N(slope)}*({cl}-{N(x0)})")
                s = s[:m.start()] + "(" + "+".join(terms) + ")" + s[i:]
                m = pat.search(s)
        return s

    def _mark_dep(self, variables):
        if self._current_physics is not None:
            tag = self._current_physics.tag
            if tag not in self.phys_nonlinear:
                self.phys_nonlinear[tag] = set()
            for v in variables:
                if not v.startswith("Coordinate") and v != "Time":
                    self.nonlinear.add(v)
                    self.phys_nonlinear[tag].add(v.lower())

    def material_for(self, domain: int) -> Node | None:
        mats = self.comp.child("materials")
        found = None
        for m in (mats.children if mats else []):
            if m.enabled and m.kind == "material" and m.selection is not None:
                if domain in m.selection.resolve(self.geo.numbers["domain"]):
                    found = m
        return found

    def _mat_expr(self, node: Node, key: str, domain: int | None, src_key=None) -> str:
        label = MATPROPS[key][0]
        src = node.get(src_key or f"{key}_src", "mat")
        if src == "user":
            return self._xsub(str(node.get(key, "0")))
        if domain is None:
            raise SifError(f"{node.label}: cannot resolve material property '{label}'")
        mat = self.material_for(domain)
        if mat is None:
            raise SifError(f"Undefined material in domain {domain} (required by {node.label} for '{label}'). "
                           f"Add a material and assign it to domain {domain}.")
        expr = (mat.get("values") or {}).get(key, "")
        if str(expr).strip() == "":
            raise SifError(f"Undefined material property '{label}' required by {node.label} "
                           f"(material '{mat.label}', domain {domain}).")
        return self._xsub(str(expr))

    def matval(self, node: Node, key: str, domain: int) -> SifValue:
        return self.value(self._mat_expr(node, key, domain))

    def matnum(self, node: Node, key: str, domain, src_key=None, boundary=False) -> str:
        if boundary and domain is None and node.selection is not None:
            bnds = node.selection.resolve(self.geo.numbers["boundary"])
            for b in bnds:
                ups = self.geo.adj_up["boundary"].get(b, [])
                if ups:
                    domain = ups[0]
                    break
        return self._mat_expr(node, key, domain, src_key)

    def selection_measure(self, node: Node, level: str) -> float:
        """Total length/area/volume (SI) of a feature's selection; 2D: per unit depth; axisymmetric: revolved."""
        ents = node.selection.resolve(self.geo.numbers[level]) if node.selection else []
        meas = self.geo.measure.get(level, {})
        if self.axi:
            total = 0.0
            for e in ents:   # Pappus: revolved area = 2*pi*r_centroid*length (bbox centre as centroid estimate)
                bb = self.geo.bbox_of[level][e]
                total += 2 * math.pi * 0.5 * (bb[0] + bb[3]) * self.geo.scale * meas.get(e, 0.0)
            return total
        return float(sum(meas.get(e, 0.0) for e in ents))

    def pde_var(self, node: Node) -> str:
        ph = node if node.kind.startswith("physics.") else node.ancestor("physics.")
        return str(ph.get("depvar", "u")) if ph else "u"

    def nl_iters(self, ph: Node, default: int) -> int:
        pd = physics_def(ph.kind)
        inst = instance_variable(ph)
        own = {inst[1]} if inst else {v for (v, _l, _u) in pd.depvars.values()}
        if self.nonlinear & own:
            return default
        if pd.id == "spf":
            return default
        return 1

    def is_nonlinear_physics(self, ph: Node) -> bool:
        """Return True if the physics is inherently nonlinear (own variables in nonlinear set,
        or physics is inherently nonlinear like Navier-Stokes)."""
        pd = physics_def(ph.kind)
        inst = instance_variable(ph)
        own = {inst[1]} if inst else {v for (v, _l, _u) in pd.depvars.values()}
        if self.nonlinear & own:
            return True
        if pd.id == "spf":
            return True
        return False

    def solver_settings(self, ph: Node, nl: dict) -> dict:
        sols = ensure_solver_configs(self.model, self.study)
        cfg = next((c for c in sols.children if c.props.get("physics") == ph.tag), None)
        pd = physics_def(ph.kind)
        dofs = {"solid": self.sdim, "plate": 3, "spf": self.sdim + 1, "acpr": 2}.get(pd.id, 1) * max(self.n_nodes, 1)
        lin = (cfg.get("lin", "auto") if cfg else "auto")
        out = dict(nl)
        if lin == "auto":
            # a scalar elliptic problem on a 3D (quadratic) mesh factorizes slowly; Krylov + ILU wins early
            limit = 30_000 if self.sdim == 3 and pd.id == "cd" else 150_000
            lin = "direct" if dofs < limit or self.step.kind == "study.eigen" else "iterative"
        if lin == "direct":
            out.update({"Linear System Solver": "Direct",
                        "Linear System Direct Method": cfg.get("direct", "UMFPack") if cfg else "UMFPack"})
        else:
            method = cfg.get("iter", "BiCGStabl") if cfg else "BiCGStabl"
            prec = cfg.get("prec", "ILU1") if cfg else "ILU1"
            tol = float(units.evaluate(cfg.get("tol", "1e-10"))) if cfg else 1e-10
            maxit = int(cfg.get("maxit", 1000)) if cfg else 1000
            out.update({"Linear System Solver": "Iterative", "Linear System Iterative Method": method,
                        "Linear System Max Iterations": maxit, "Linear System Convergence Tolerance": tol,
                        "Linear System Preconditioning": prec, "Linear System Residual Output": 50,
                        # Elmer's own default: a linear solve that runs out of iterations stops the run, so an
                        # unconverged field is never presented as a solution
                        "Linear System Abort Not Converged": True})
            if method == "BiCGStabl":
                out["BiCGstabl polynomial degree"] = 4
        if cfg:
            if int(cfg.get("nl_maxit", 0) or 0) > 0:
                out["Nonlinear System Max Iterations"] = int(cfg.get("nl_maxit"))
            try:
                out["Nonlinear System Convergence Tolerance"] = float(units.evaluate(cfg.get("nl_tol", "1e-7")))
                relax = float(units.evaluate(cfg.get("relax", "1")))
                # the solver configuration's damping overrides the interface's own (e.g. the Newton damping of
                # electrode kinetics) only when the user changed it from the default 1
                if relax != 1.0 or "Nonlinear System Relaxation Factor" not in out:
                    out["Nonlinear System Relaxation Factor"] = relax
            except Exception:
                pass
            if str(cfg.get("extra", "")).strip():
                out["__extra__"] = str(cfg.get("extra"))
        if str(ph.get("solver_extra", "")).strip():
            out["__extra2__"] = str(ph.get("solver_extra"))
        return out


# --------------------------------------------------------------------------- builder
def gravity_constant(model: Model, sdim: int) -> tuple[float, float, float, float]:
    """(direction x, y, z, magnitude in m/s^2) of the gravity that buoyancy uses: standard gravity downwards, or the
    model's constant "Gravity" -- a magnitude ("1.62", "0"), or Elmer's four numbers ("0 -1 0 9.81")."""
    down = (0.0, 0.0, -1.0) if sdim == 3 else (0.0, -1.0, 0.0)
    gnode = model.root.child("global")
    cnode = gnode.child("constants") if gnode else None
    raw = next((str(r.get("expr", "")).strip() for r in (cnode.get("values", []) if cnode and cnode.enabled else [])
                if str(r.get("name", "")).strip().lower() == "gravity"), "")
    if not raw:
        return (*down, 9.80665)
    words = raw.split()
    if words[0].lower() == "real":
        words = words[1:]
    try:
        if len(words) == 4:
            v = [float(x) for x in words]
        else:
            v = [*down, float(np.real(units.evaluate(" ".join(words), model.parameters())))]
    except Exception as exc:
        raise SifError(f"Constant Gravity: '{raw}' is neither a magnitude nor the four numbers of Elmer's Gravity "
                       f"(direction x, y, z and magnitude): {exc}") from exc
    return (v[0], v[1], v[2], v[3])


def closed_flow_points(ctx: "SifContext", ph: Node, domains) -> list[tuple]:
    """One point (SI coordinates) in every region of a Laminar Flow interface that no boundary opens.

    An incompressible flow between walls and given velocities determines the pressure only up to a constant: the
    matrix is singular, and a direct solver returns an arbitrary constant, or NaN after some iterations.  Fixing the
    pressure in one node per region removes the constant and changes nothing else."""
    geo, doms = ctx.geo, set(domains)
    acting = {}                                      # boundary -> the feature that acts there (later ones override)
    exterior = {b for b in geo.boundaries_of_domains(doms) if len(set(geo.adj_up["boundary"].get(b, [])) & doms) == 1}
    for f in _features(ph, "boundary"):
        for b in _entities(ctx, f, "boundary", exterior if f.meta.get("default") else None):
            acting[b] = f
    region = {d: d for d in doms}

    def root(d):
        while region[d] != d:
            d = region[d]
        return d
    for b in geo.numbers["boundary"]:
        both = [d for d in geo.adj_up["boundary"].get(b, []) if d in doms]
        if len(both) == 2:
            region[root(both[0])] = root(both[1])
    opened = {root(d) for b, f in acting.items() for d in geo.adj_up["boundary"].get(b, []) if d in doms
              and (f.kind in ("spf.outlet", "spf.open") or f.kind == "spf.inlet" and f.get("type", "velocity") == "pressure")}
    out = []
    for r in sorted({root(d) for d in doms} - opened):
        cur = {d for d in doms if root(d) == r}
        for level in ("domain", "boundary", "edge")[:ctx.sdim]:
            cur = {e for c in cur for e in geo.adj_down.get(level, {}).get(c, [])}
        if cur:
            bb = geo.bbox_of["point"][min(cur)]
        else:                                        # no vertex at all: the node nearest to a corner of the region
            bb = geo.bbox_of["domain"][r]
            bb = tuple(bb[:3]) * 2
        out.append(tuple(0.5 * (bb[i] + bb[i + 3]) * geo.scale for i in range(ctx.sdim)))
    return out


def _features(ph: Node, level: str) -> list[Node]:
    out = []
    for f in ph.children:
        if not f.enabled:
            continue
        nt = f.type
        if nt.selection == level:
            out.append(f)
    return out


def _feature_fns(kind: str, section: str):
    return [f.fn for f in FEATURES.values() if f.kind == kind and f.section == section and f.fn is not None]


# study steps where Elmer's normal-tangential constraint is wrong (Elmer 9 and 26.2): the harmonic solve keeps the
# rotated components, so normal and tangential values land in x and y; the eigensolver's frequencies come out
# high (a rod on rollers: 1306 Hz for the exact 1262 Hz, which the Cartesian constraint gives)
NT_UNROTATED = ("study.freq", "study.eigen")


def _cartesian_roller(ctx: SifContext, b: int, kws: dict) -> dict:
    """A roller (normal displacement zero) on a boundary perpendicular to a coordinate axis, as that Cartesian
    component; other boundaries cannot be constrained this way."""
    bb = ctx.geo.bbox_of["boundary"][b]
    ext = [abs(bb[i + 3] - bb[i]) for i in range(ctx.sdim)]
    size = max(ext) or 1.0
    flat = [i for i, e in enumerate(ext) if e <= 1e-6 * size]       # (boxes are stored without OCC's padding)
    if len(flat) != 1 and ctx.step.kind == "study.eigen":
        msg = (f"Boundary {b}: the roller/symmetry condition on this inclined or curved boundary uses Elmer's "
               "normal-tangential constraint, which shifts eigenfrequencies (a few percent in a test case)")
        if msg not in ctx.warnings:
            ctx.warnings.append(msg)
        return kws
    if len(flat) != 1:
        raise SifError(f"Boundary {b}: a roller or symmetry condition in a Frequency Domain study needs a boundary "
                       "perpendicular to the x, y or z axis (Elmer's harmonic solver does not rotate a "
                       "normal-tangential constraint back)")
    out = {k: v for k, v in kws.items() if k != "Normal-Tangential Displacement" and not k.startswith("Displacement ")}
    out[f"Displacement {flat[0] + 1}"] = kws.get("Displacement 1", 0.0)
    return out


def _bnd_points(geo: GeometryResult, b: int) -> set[int]:
    """Geometry vertices belonging to boundary *b* (for corner/edge adjacency checks in 2D and 3D)."""
    down = geo.adj_down.get("boundary", {}).get(b, ())
    if geo.sdim == 2:
        return set(down)
    edge_pts = geo.adj_down.get("edge", {})
    return {p for e in down for p in edge_pts.get(e, ())}


def _cartesian_flow_bc(ctx: SifContext, pdom: set[int], noslip_bnds: set[int], b: int, kws: dict) -> dict:
    """Replace Normal-Tangential Velocity with plain Cartesian components wherever the geometry allows it, so
    shared corner nodes do not get an averaged 45-degree normal in Elmer's SolverUtils.F90:
      - Flat inlet (normal inflow or flow rate) at any angle: Velocity i = -U * n_i, except when the inlet
        touches a laminar no-slip wall (Elmer loops over plain-component BCs in boundary-ID order, which would
        let the inlet overwrite a lower-ID no-slip wall at their shared corner; keeping Normal-Tangential on
        the inlet lets Elmer apply the plain no-slip wall on top, keeping every no-slip corner at zero while
        still giving full speed at any adjacent plain-component Symmetry corner).
      - Flat Wall (wall functions or slip) and Symmetry parallel to a coordinate axis: only the zero normal
        component Velocity (axis+1) = 0.0 (matching Elmer's Step_ke and Step_sst-kw-wf).
      - Flat Normal-flow Outlet parallel to a coordinate axis: only the zero tangential components.
    Curved and oblique walls/symmetry/outlets keep Normal-Tangential Velocity."""
    normal_speed = kws.pop("__normal_speed__", None)
    if not kws.get("Normal-Tangential Velocity"):
        return kws
    adj = sorted(set(ctx.geo.adj_up.get("boundary", {}).get(b, ())) & pdom)
    n = getattr(ctx.geo, "boundary_normal", {}).get(b, {}).get(adj[0]) if len(adj) == 1 else None
    if n is None:
        return kws
    axes = [i for i, c in enumerate(n) if abs(c) > 1.0 - 1e-9]
    axis = axes[0] if len(axes) == 1 else None

    if normal_speed is not None:
        if noslip_bnds:
            pts_b = _bnd_points(ctx.geo, b)
            if any(pts_b & _bnd_points(ctx.geo, w) for w in noslip_bnds if w != b):
                return kws
        out = {k: v for k, v in kws.items() if k != "Normal-Tangential Velocity" and not k.startswith("Velocity ")}
        for i in range(ctx.sdim):
            ni = n[i]
            if abs(ni) < 1e-12:
                out[f"Velocity {i + 1}"] = 0.0
            elif abs(ni + 1.0) < 1e-12:
                out[f"Velocity {i + 1}"] = ctx.value(normal_speed)
            elif abs(ni - 1.0) < 1e-12:
                out[f"Velocity {i + 1}"] = ctx.value(f"-({normal_speed})")
            else:
                out[f"Velocity {i + 1}"] = ctx.value(f"({-ni:.15g})*({normal_speed})")
        return out

    if axis is None:
        return kws
    # Wall (wall functions / slip) or Symmetry: sets only Velocity 1 = 0.0 in rotated frame
    if "Velocity 1" in kws and "Velocity 2" not in kws and "Velocity 3" not in kws:
        out = {k: v for k, v in kws.items() if k != "Normal-Tangential Velocity" and k != "Velocity 1"}
        out[f"Velocity {axis + 1}"] = kws["Velocity 1"]
        return out
    # Normal-flow Outlet: sets only tangential components (Velocity 2..sdim = 0.0) in rotated frame
    if "Velocity 1" not in kws and any(f"Velocity {i + 1}" in kws for i in range(1, ctx.sdim)):
        out = {k: v for k, v in kws.items() if k != "Normal-Tangential Velocity" and not k.startswith("Velocity ")}
        for i in range(ctx.sdim):
            if i != axis:
                out[f"Velocity {i + 1}"] = 0.0
        return out
    return kws


def _on_axis(ctx: SifContext, b: int) -> bool:
    """Boundary *b* of an axisymmetric model lies on the axis r = 0."""
    bb = ctx.geo.bbox_of["boundary"][b]
    return ctx.axi and max(abs(bb[0]), abs(bb[3])) <= 1e-9 * ctx.geo.diag


def _flow_axis_and_walls(ctx: SifContext, ph: Node, pb, exterior: set[int], per: dict[int, dict]) -> None:
    """The axis of an axisymmetric flow is no wall, whatever is selected there: the fluid moves along it and only
    the radial velocity is zero (the default Wall would hold the middle of a pipe still).  And a wall function
    without a wall distance divides by zero in Elmer, so the default Wall must have one where it acts."""
    axis = {b for b in pb if _on_axis(ctx, b)}
    for f in _features(ph, "boundary"):
        hit = axis.intersection(_entities(ctx, f, "boundary", pb))
        if hit and not f.meta.get("default") and f.kind != "spf.symmetry":
            ctx.warnings.append(f"{f.label}: ignored on boundary {', '.join(map(str, sorted(hit)))}, the axis of the "
                                "axisymmetric model, where the radial velocity is zero")
    for b in axis:
        per[b] = {"Velocity 1": 0.0}
    bare = sorted(b for b, kws in per.items() if b in exterior and kws.get("Wall Law")
                  and "Boundary Layer Thickness" not in kws)
    if bare:
        raise SifError(f"{ph.label}: the turbulence model needs a Wall distance (delta_w) on every No slip wall; it is "
                       f"empty on boundary {', '.join(map(str, bare))}, where the default Wall acts")


def _limit_inlet_length(ctx: SifContext, per: dict[int, dict], wall_dw: dict[int, str]) -> None:
    """Next to a wall no eddy is larger than the distance to it allows, so the length scale L at an inlet is at most
    kappa (d + delta_w) there, with d the distance to the wall's corner (the mixing length of the wall law, which
    gives epsilon = u_tau^3/(kappa delta_w) on the wall itself).  With the typed L up to the corner, epsilon jumps by
    a factor of 50 to 250 over one element; k and epsilon undershoot behind it, Elmer resets them, and the reset
    nodes flip in every iteration: k-epsilon never settles."""
    for b, kws in per.items():
        typed = kws.pop("__turb_dissipation__", None)
        if typed is None or ctx.sdim != 2 or ctx.axi:
            continue
        diss, length = typed
        limits = []
        for p in sorted(_bnd_points(ctx.geo, b)):
            dw = next((wall_dw[w] for w in sorted(wall_dw) if p in _bnd_points(ctx.geo, w)), None)
            if dw is None:
                continue
            box = ctx.geo.bbox_of["point"][p]
            x, y = (0.5 * (box[i] + box[i + 3]) * ctx.geo.scale for i in (0, 1))
            limits.append(f"0.41*(sqrt((x-({x:.12g}))^2+(y-({y:.12g}))^2)+({dw}))")
        if limits:
            nearest = limits[0] if len(limits) == 1 else f"min({limits[0]},{limits[1]})"
            kws["Kinetic Dissipation"] = ctx.value(f"({diss})*max(1,({length})/({nearest}))")


def _bc_kind(key: str) -> str | None:
    if key.startswith(("Displacement", "Normal-Tangential Displacement")):
        return "constraint"
    if key.startswith(("Force", "Normal Force", "Spring")):
        return "load"
    return None


def _stack_solid_bc(old: dict, new: dict) -> dict:
    """A later Solid Mechanics boundary feature replaces the earlier one, except that a constraint (displacement,
    roller) and a load (force, pressure, spring) on one boundary act together, as in COMSOL: a later load replaces
    the earlier loads and keeps the constraints, and the other way round."""
    kinds = {_bc_kind(k) for k in new}
    if len(kinds) != 1 or None in kinds:
        return dict(new)
    kind = kinds.pop()
    keep = {k: v for k, v in old.items() if _bc_kind(k) not in (None, kind)}
    return {**keep, **new}


def _entities(ctx: SifContext, node: Node, level: str, within=None) -> list[int]:
    avail = ctx.geo.numbers[level]
    if node.selection is None:
        return list(avail)
    ents = node.selection.resolve(avail)
    if within is not None:
        ents = [e for e in ents if e in within]
    return ents


@dataclass
class SifResult:
    text: str
    meta: dict = field(default_factory=dict)


def _merge(target: dict, kws: dict, owners: dict, ph: Node, where: str):
    """Add an interface's keywords to a section.  Elmer reads a keyword once per section, so two interfaces that
    give one keyword different values would silently overwrite each other: an error instead."""
    for k, v in kws.items():
        text = v.text if isinstance(v, SifValue) else str(v)
        prev = owners.get(k.lower())
        if prev is not None and prev[0] is not ph and prev[1] != text:
            raise SifError(f"{ph.label} and {prev[0].label} both set the Elmer keyword '{k}' in {where}, to different "
                           f"values ({prev[1]} and {text}): their solvers would read one value. Solve them on "
                           "different domains or in separate study steps.")
        owners[k.lower()] = (ph, text)
        target[k] = v


# Elmer solvers that prefix their keywords with the variable name, so that several instances can share a body
_NAMESPACED = {"AdvectionDiffusion"}


def _check_solvers(solvers, phys_domains):
    """Two interfaces cannot solve one Elmer variable, nor share a body with a solver that reads unprefixed
    keywords (ModelPDE's Diffusion Coefficient, ...): the second would overwrite the first."""
    seen: dict = {}
    for s in solvers:
        if s.post or s.physics is None:
            continue
        var = re.sub(r"^-dofs\s+\d+\s+", "", str(s.keywords.get("Variable", ""))).split("[")[0].strip()
        ph = s.physics
        other = seen.get(var.lower())
        if other is not None and other is not ph:
            hint = ("give each its own dependent variable name" if physics_def(ph.kind).instance_var else
                    "one interface covers several domains: select them in its Domain Selection and remove the other")
            raise SifError(f"{ph.label} and {other.label} both solve the Elmer variable '{var}'; {hint}.")
        seen[var.lower()] = ph
    by_proc: dict = {}
    for s in solvers:
        proc = s.keywords.get("Procedure")
        if s.post or s.physics is None or not isinstance(proc, tuple) or proc[0] in _NAMESPACED:
            continue
        for other in by_proc.get(proc, []):
            common = sorted(set(phys_domains.get(s.physics.tag, [])) & set(phys_domains.get(other.tag, [])))
            if other is not s.physics and common:
                tds = "tds" in (physics_def(s.physics.kind).id, physics_def(other.kind).id)
                raise SifError(f"{s.physics.label} and {other.label} both use Elmer's {proc[0]} solver in domain "
                               f"{', '.join(map(str, common))}, which reads the same keywords for both"
                               + ("; turn on streamline diffusion in the species transport (AdvectionDiffusion keeps "
                                  "each species' keywords apart)" if tds else
                                  "; solve them on different domains or in separate study steps") + ".")
        by_proc.setdefault(proc, []).append(s.physics)


PRESTRESS_LOADS = ("solid.bload", "solid.bodyload", "solid.gravity", "solid.rotframe", "solid.prestress")


def _prestress_keywords(s, analysis: str, ctx):
    """Solid Mechanics, prestressed eigenfrequency or linear buckling.  Elmer's StressSolve does two passes: a static
    solve with the loads of the model, then an eigenvalue solve in which the geometric stiffness of the stress found
    by the first pass is added to the stiffness (Geometric Stiffness: frequencies of the stressed structure) or
    stands in place of the mass (Stability Analysis: eigenvalues are the load factors that buckle it)."""
    if ctx.axi:
        # StressSolve stops with "Only cartesian coordinate system is allowed" for either option
        raise SifError(f"{s.physics.label}: prestressed eigenfrequencies and linear buckling are not available for an "
                       "axisymmetric model (Elmer's geometric stiffness works in Cartesian coordinates only); use a "
                       "2D or 3D component, or the plain Eigenfrequency analysis")
    kw = s.keywords
    kw["Geometric Stiffness" if analysis == "prestress" else "Stability Analysis"] = True
    kw["Eigen System Select"] = "Smallest Magnitude"
    def drives_stress(f):
        if f.kind != "solid.disp":      # a prescribed displacement stresses the structure only when it is not zero
            return f.kind in PRESTRESS_LOADS
        return any(f.get(f"on{c}", False) and str(f.get(f"u{c}", "0")).strip() not in ("", "0", "0.0") for c in "xyz")

    loaded = [f for f in s.physics.children if f.enabled and drives_stress(f)]
    if not loaded:
        ctx.warnings.append(f"{s.physics.label}: no load or prescribed displacement, so the static pass leaves no stress "
                            "and the geometric stiffness is zero (the result equals the plain eigenfrequencies)")


def _parallel_solvers(solvers, ctx, nproc):
    """Settings that work on MPI processes.  Elmer's parallel direct solve is MUMPS only: a UMFPACK or banded
    solve is switched to MUMPS, which many builds lack (the run then stops), so they become BiCGStab with ILU(0).
    The Newton line search (CheckStepSize) fails in parallel runs (Elmer 26.2: 'Maximum number of linesearch steps
    taken without success' on a cell that converges in three full steps), so it is left out."""
    swapped, nols = [], []
    for s in solvers:
        kw = s.keywords
        name = str(kw.get("Equation", ""))
        if kw.pop("Nonlinear System Linesearch", None):
            nols.append(name)
        if kw.get("Eigen Analysis") or kw.get("Linear System Solver") != "Direct" \
                or str(kw.get("Linear System Direct Method", "")).lower() == "mumps":
            continue
        kw.pop("Linear System Direct Method", None)
        kw.update({"Linear System Solver": "Iterative", "Linear System Iterative Method": "BiCGStab",
                   "Linear System Preconditioning": "ILU0", "Linear System Max Iterations": 5000,
                   "Linear System Convergence Tolerance": 1e-10, "Linear System Abort Not Converged": True})
        swapped.append(name)
    if swapped:
        ctx.warnings.append(f"Parallel run on {nproc} MPI processes: {', '.join(swapped)} solved with BiCGStab and "
                            f"ILU(0) instead of a direct solver (UMFPACK runs serially only; choose MUMPS in the "
                            f"Solver Configurations if this Elmer has it)")
    if nols:
        ctx.warnings.append(f"Parallel run on {nproc} MPI processes: Newton line search off for {', '.join(nols)} "
                            f"(it fails in Elmer's parallel runs); lower the Newton damping factor if the "
                            f"iteration does not converge")


def lanczos_vectors(neig: int, ndof: int) -> int | None:
    """Size of the Krylov space to ask ARPACK for, or None to leave Elmer's default.

    ARPACK's space cannot be larger than the system it works on, and Elmer's system leaves out the constrained
    degrees of freedom: asking for more vectors than there are free ones stops the solve ("Error with DNAUPD, info =
    -9999", seen on a 6 node mesh with one face fixed, 9 of 18 dofs free, from 10 vectors up).  The constrained
    count is not known here, so the space is limited to half of all dofs; a coarse mesh with more than half of its dofs
    constrained can still exceed it (Elmer then stops with the DNAUPD error)."""
    wide = max(4 * neig, neig + 12)
    ncv = min(wide, max(ndof // 2, neig + 2))
    return ncv if ncv > neig + 1 else None


def build_sif(model: Model, study: Node, step: Node, geo, n_nodes: int = 0, overrides=None,
              output_name="case", continuation: str | None = None, quasi_static_time: float | None = None,
              skip_post: bool = False, save_restart: bool = False, initial_restart: bool = False,
              nproc: int = 1) -> SifResult:
    """*continuation*: for a stationary step, "save" writes the solution as an Elmer restart file
    (mesh/restart.result); "reuse" also starts from mesh/previous.result (the previous sweep step's).

    *nproc*: the MPI processes ElmerSolver_mpi runs on; above 1 the solvers get settings that work in parallel.

    *quasi_static_time*: one time step of a Time Dependent study whose geometry moves (deforming electrodes): the
    physics are solved as stationary on the present shape, with the time `t` in expressions fixed to this value (s)."""
    ctx = SifContext(model, study, step, geo, n_nodes, overrides)
    for ph in ctx.active:
        why = initial_velocity_refusal(ph, "Elmer")
        if why:
            raise SifError(why)
    if quasi_static_time is not None:
        ctx.fields.pop("t", None)
        ctx.params["t"] = float(quasi_static_time)
    sd, axi = ctx.sdim, ctx.axi
    domains = list(geo.numbers["domain"])
    boundaries = [b for b in geo.numbers["boundary"] if geo.adj_up["boundary"].get(b)]

    # physics domain sets
    phys_domains = {ph.tag: _entities(ctx, ph, "domain") for ph in ctx.active}
    phys_bnds = {ph.tag: set(geo.boundaries_of_domains(phys_domains[ph.tag])) for ph in ctx.active}

    # ---- per-domain sections
    mat = {d: {} for d in domains}
    bf = {d: {} for d in domains}
    ic = {d: {} for d in domains}
    eqx = {d: {} for d in domains}
    owners: dict = {}                 # (section, entity) -> {keyword: (interface, value)}
    for ph in ctx.active:
        ctx._current_physics = ph
        doms = set(phys_domains[ph.tag])
        for f in _features(ph, "domain"):
            for d in _entities(ctx, f, "domain", doms):
                for sec, target in (("material", mat), ("bodyforce", bf), ("ic", ic), ("equation", eqx)):
                    for fn in _feature_fns(f.kind, sec):
                        _merge(target[d], fn(f, ctx, d), owners.setdefault((sec, d), {}), ph, f"domain {d}")
    # multiphysics couplings
    mp = ctx.comp.child("multiphysics")
    active_ids = {physics_def(p.kind).id for p in ctx.active}
    active_by_id = {physics_def(p.kind).id: p for p in ctx.active}
    active_ech = []
    for c in (mp.children if mp and mp.enabled else []):
        if not c.enabled or c.kind not in COUPLINGS:
            continue
        cp = COUPLINGS[c.kind]
        if not set(cp["requires"]) <= active_ids:
            ctx.warnings.append(f"{c.label} skipped: requires {', '.join(cp['requires'])} in this study step")
            continue
        if c.kind == "mp.ech":
            active_ech.append(c)
            ctx._current_physics = active_by_id.get("ht")
        for d in _entities(ctx, c, "domain"):
            for sec, fn in cp["sections"].items():
                target = {"material": mat, "bodyforce": bf, "ic": ic, "equation": eqx}[sec]
                target[d].update(fn(c, ctx, d))
        ctx._current_physics = None

    # ---- boundaries (merged across physics)
    bc = {b: {} for b in boundaries}
    spf_wall_dw: dict[int, str] = {}
    for ph in ctx.active:
        ctx._current_physics = ph
        pb = phys_bnds[ph.tag]
        pdom = set(phys_domains[ph.tag])
        exterior = {b for b in pb if len(set(geo.adj_up["boundary"].get(b, [])) & pdom) == 1}
        per: dict[int, dict] = {}
        noslip_bnds: set[int] = set()
        for f in _features(ph, "boundary"):
            if f.kind in FEATURES and FEATURES[f.kind].section == "post":
                continue                      # results-only features (e.g. Exterior Field Calculation)
            fns = _feature_fns(f.kind, "bc")
            kws = {}
            for fn in fns:
                kws.update(fn(f, ctx, None))
            # default features (insulation, wall, ...) act on the exterior boundaries only, as in COMSOL
            for b in _entities(ctx, f, "boundary", exterior if f.meta.get("default") else pb):
                if b in per and physics_def(ph.kind).id == "solid":
                    per[b] = _stack_solid_bc(per[b], kws)       # a constraint and a load act together
                else:
                    per[b] = dict(kws)    # later feature overrides earlier (COMSOL semantics)
                    if f.kind == "spf.wall" and kws.get("Wall Law") and "Boundary Layer Thickness" in kws:
                        spf_wall_dw[b] = ctx._inline_funcs(ctx._expand(str(f.get("delta_w", "")).strip()))
                        noslip_bnds.discard(b)
                    elif f.kind == "spf.wall" and not kws.get("Normal-Tangential Velocity"):
                        spf_wall_dw.pop(b, None)
                        noslip_bnds.add(b)
                    elif physics_def(ph.kind).id == "spf":
                        spf_wall_dw.pop(b, None)
                        noslip_bnds.discard(b)
        if physics_def(ph.kind).id == "spf":
            _flow_axis_and_walls(ctx, ph, pb, exterior, per)
            for b in [b for b in pb if _on_axis(ctx, b)]:
                spf_wall_dw.pop(b, None)
                noslip_bnds.discard(b)
            _limit_inlet_length(ctx, per, spf_wall_dw)
        for b, kws in per.items():
            if b in bc:
                if kws.get("Normal-Tangential Displacement") and ctx.step.kind in NT_UNROTATED:
                    kws = _cartesian_roller(ctx, b, kws)
                if physics_def(ph.kind).id == "spf":
                    kws = _cartesian_flow_bc(ctx, pdom, noslip_bnds, b, kws)
                _merge(bc[b], kws, owners.setdefault(("bc", b), {}), ph, f"boundary {b}")
    # Electrochemical Heating: optional boundary overpotential heat flux q_s = i_loc * eta on active electrodes
    if active_ech and any(c.get("bnd_heat", True) for c in active_ech) and "ht" in active_by_id:
        from .physics import cd_es_heat
        ht_ph = active_by_id["ht"]
        ht_bnds = phys_bnds[ht_ph.tag]
        ctx._current_physics = ht_ph
        for ph in ctx.active:
            if physics_def(ph.kind).id != "cd":
                continue
            for f in _features(ph, "boundary"):
                if f.kind != "cd.es":
                    continue
                qexpr = cd_es_heat(f)
                if not qexpr:
                    continue
                for b in _entities(ctx, f, "boundary", phys_bnds[ph.tag]):
                    if b in ht_bnds and b in bc and "Temperature" not in bc[b] and "Heat Flux" not in bc[b]:
                        bc[b]["Heat Flux"] = ctx.value(qexpr)
    ctx._current_physics = None

    # ---- identity pairs of an assembly: the field is continuous across the two sides (Elmer: the source side's
    # boundary condition names the destination's as its mortar boundary; the solver applies the projection)
    from .geometry import active_pairs
    mortar = set()
    pair_names: list[tuple[str, list, list]] = []
    for tag, src, dst in active_pairs(model, geo):
        users = [ph for ph in ctx.active if physics_def(ph.kind).id in MORTAR_PHYSICS
                 and set(src) & phys_bnds[ph.tag] and set(dst) & phys_bnds[ph.tag]]
        if not users:
            continue
        mortar |= {ph.tag for ph in users}
        for b in dst:
            if b in bc:
                bc[b]["Name"] = f"{tag} destination"
        for b in src:
            if b in bc:
                bc[b]["Name"] = f"{tag} source"
                bc[b]["Mortar BC"] = ("__pair__", tag)
        pair_names.append((tag, src, dst))
    meta_pairs = [{"pair": t, "source": s_, "destination": d_} for t, s_, d_ in pair_names]

    # ---- solvers (current distribution first when driving heat/species; species transport last)
    solvers: list[SolverEntry] = []
    coupling_min = 0            # a solver may demand more coupling iterations than the study default
    coupling_tol_min = 0.0      # ... and a looser coupling tolerance (a tighter one is unreachable for it)
    def _phys_order(p):
        pid = physics_def(p.kind).id
        return 0 if pid == "cd" else (2 if pid == "tds" else 1)
    for ph in sorted(ctx.active, key=_phys_order):
        ctx._current_physics = ph
        pd = physics_def(ph.kind)
        for s in pd.solvers(ph, ctx):
            post = bool(s.pop("__post__", False))
            circ = s.pop("__circuit__", None)
            sdoms = s.pop("__domains__", None)
            coupling_min = max(coupling_min, int(s.pop("__coupling_min__", 0)))
            coupling_tol_min = max(coupling_tol_min, float(s.pop("__coupling_tol_min__", 0.0)))
            solvers.append(SolverEntry(ph, s, post, domains=set(sdoms) if sdoms is not None else None))
            solvers[-1].circuit = circ
    ctx._current_physics = None
    # CircuitsAndDynamics adds the circuit unknowns to the field solver's matrix, so it must run before the field
    # solver (Elmer's circuits2D cases: Circuits solver first); its output solvers run after everything else.
    solvers.sort(key=lambda s: {"build": 0, "output": 2}.get(getattr(s, "circuit", None), 1))
    for s in solvers:
        if s.physics is not None and s.physics.tag in mortar and not s.post:
            s.keywords["Apply Mortar BCs"] = True
    _check_solvers(solvers, phys_domains)
    if skip_post:                  # an intermediate solve (e.g. a deforming-electrode predictor): no derived fields
        for s in solvers:
            if (s.post and s.keywords.get("Procedure") == ("FluxSolver", "FluxSolver")
                    and s.keywords.get("Exec Solver") != "Always"):
                s.keywords["Exec Solver"] = "Never"
    skind = step.kind
    transient = skind == "study.time" and quasi_static_time is None
    eigen = skind == "study.eigen"
    freq = skind == "study.freq"
    meta = {"kind": skind, "times": [], "freqs": [], "neig": 0, "warnings": ctx.warnings, "physics": [p.tag for p in ctx.active],
            "axi": bool(ctx.axi)}
    # results of species other than c, under their own names (alias, Elmer array, component, label, unit, kind)
    catalog = []
    for ph in ctx.active:
        inst = instance_variable(ph)
        if inst is None or physics_def(ph.kind).id != "tds" or inst[1] == "Concentration":
            continue
        sym, v, t = inst[0], inst[1].lower(), ph.tag
        catalog += [(sym, v, None, f"Concentration {sym}", "mol/m^3", "scalar"),
                    (f"{t}.tflux", f"{v} flux", "vec", f"Diffusive flux of {sym}", "mol/(m^2*s)", "vector"),
                    (f"{t}.tfluxMag", f"{v} flux", "mag", f"Diffusive flux magnitude of {sym}", "mol/(m^2*s)",
                     "scalar"),
                    (f"{t}.ntflux", f"{v} loads", "-bflux", f"Normal total flux of {sym} (outward)", "mol/(m^2*s)",
                     "scalar")]
    meta["catalog"] = catalog
    # variables of a physics active on some domains only: results leave them undefined elsewhere (Elmer writes 0)
    var_domains = {}
    for s in solvers:
        sdoms = s.domains if s.domains is not None else (phys_domains.get(s.physics.tag, domains) if s.physics else domains)
        if s.physics is None or set(sdoms) >= set(domains):
            continue
        var = str(s.keywords.get("Variable", "") or s.keywords.get("Flux Variable", ""))
        names = [var.split("[")[0]] + re.findall(r"([A-Za-z][\w ]*?):\d+", var)
        for nm in (n.strip().lower() for n in names if n.strip()):
            var_domains[nm] = sorted(int(d) for d in sdoms)
    meta["var_domains"] = var_domains
    meta["pairs"] = meta_pairs
    # Turbulence metadata for results.py (nuT = Cmu*k^2/epsilon, muT = rho*nuT, wall-law u_tau and y+)
    for ph in ctx.active:
        if physics_def(ph.kind).id != "spf":
            continue
        tmodel = ph.get("turbulence_model", "laminar")
        if tmodel in (None, "", "laminar"):
            continue
        def _const_or_expr(expr_text: str):
            try:
                if units.free_symbols(expr_text) <= set(ctx.params) | set(units.CONSTANTS):
                    return float(np.real(units.evaluate(expr_text, ctx.params)))
            except (units.ExprError, TypeError, ValueError):
                pass
            return expr_text

        def _mat_float(val, default: float) -> float:
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, SifValue):
                m_num = re.match(r"Real\s+([-+\d.eE]+)$", val.text.strip())
                if m_num:
                    return float(m_num.group(1))
            return default

        tdoms: dict[str, dict] = {}
        pdom = set(phys_domains[ph.tag])
        fp_by_dom: dict[int, Node] = {}
        for f in _features(ph, "domain"):
            if f.kind == "spf.fp":
                for d in _entities(ctx, f, "domain", pdom):
                    fp_by_dom[d] = f
        cmu_vals = []
        for d in sorted(pdom):
            fp = fp_by_dom.get(d)
            if fp is None:
                continue
            rho_s = ctx._inline_funcs(ctx._expand(ctx._mat_expr(fp, "rho", d)))
            mu_s = ctx._inline_funcs(ctx._expand(ctx._mat_expr(fp, "mu", d)))
            cmu_d = _mat_float(mat[d].get("KE Cmu", 0.09), 0.09)
            cmu_vals.append(cmu_d)
            tdoms[str(d)] = {"rho": _const_or_expr(rho_s), "mu": _const_or_expr(mu_s), "cmu": cmu_d}
        twalls = {str(b): _const_or_expr(expr_s) for b, expr_s in sorted(spf_wall_dw.items()) if b in bc}
        meta["turbulence"] = {
            "model": tmodel,
            "backend": "elmer",
            "cmu": cmu_vals[0] if cmu_vals else 0.09,
            "domains": tdoms,
            "walls": twalls,
        }
        break
    analysis = str(step.get("analysis", "modal") or "modal") if eigen else "modal"
    meta["analysis"] = analysis
    if eigen:
        neig = int(step.get("neig", 6))
        meta["neig"] = neig
        for s in solvers:
            pid = None if s.post or s.physics is None else physics_def(s.physics.kind).id
            if pid in ("solid", "plate"):
                s.keywords["Eigen Analysis"] = True
                s.keywords["Eigen System Values"] = neig
                s.keywords["Eigen System Select"] = "Smallest Magnitude"
                # Elmer 26.2's ARPACK default (a Krylov space of about 2*neig) skips modes when few are asked for:
                # a fixed-free rod with neig = 2 returned 1 and 5 times the first frequency, missing the 3rd.
                # A larger space makes the lowest neig modes the ones returned.
                ncv = lanczos_vectors(neig, ctx.sdim * max(ctx.n_nodes, 1))
                if ncv:
                    s.keywords["Eigen System Lanczos Vectors"] = ncv
                s.keywords["Eigen System Convergence Tolerance"] = 1e-9
                # the shift is a frequency (Hz); a buckling analysis has load factors, for which it means nothing
                shift = 0.0 if analysis == "buckling" else float(np.real(units.evaluate(step.get("shift", "0") or "0", ctx.params)))
                if shift:
                    s.keywords["Eigen System Shift"] = float((2 * math.pi * shift) ** 2)
                s.keywords["Linear System Solver"] = "Direct"
                s.keywords["Linear System Direct Method"] = s.keywords.get("Linear System Direct Method", "UMFPack")
                for k in [k for k in s.keywords if k.startswith("Linear System Iterative") or k.startswith("Linear System Precond")]:
                    del s.keywords[k]
                if pid == "solid":
                    s.keywords["Calculate Stresses"] = False
                    if analysis != "modal":
                        _prestress_keywords(s, analysis, ctx)
                elif analysis != "modal":
                    raise SifError(f"{s.physics.label}: prestressed and buckling analyses are available for Solid "
                                   "Mechanics only")
    if nproc > 1:
        _parallel_solvers(solvers, ctx, nproc)

    out_solver = {"Equation": "Result Output", "Procedure": ("ResultOutputSolve", "ResultOutputSolver"),
                  "Output File Name": output_name, "Output Format": "vtu", "Vtu Format": True,
                  "Binary Output": True, "Single Precision": False, "Save Geometry Ids": True,
                  "Exec Solver": "After Saving"}
    if eigen:
        out_solver["Number of EigenModes"] = int(step.get("neig", 6))
    if freq and any(s.keywords.get("Harmonic Analysis") for s in solvers):
        # Elmer 9 keeps a harmonic solution as a complex mode ("<var> HarmonicMode1"): write both parts
        out_solver["Eigen Vector Component"] = "complex"
    solvers.append(SolverEntry(None, out_solver, True))
    if (ctx.side_fields or ctx.side_scalars) and not eigen:
        # Elmer's nodal fields are continuous, so a field that jumps at a material interface (H at a permeability
        # step, or Joule heating at a conductor/air boundary) is averaged across it.  Its elemental twin, averaged
        # within each body only, goes to a second file whose nodes are doubled at the body interfaces; the first
        # file keeps the nodal fields, for the plots.
        side = {**out_solver, "Equation": "Result Output Sides", "Output File Name": SIDES_NAME,
                "Discontinuous Bodies": True}
        vfields = list(dict.fromkeys(ctx.side_fields))
        sfields = list(dict.fromkeys(ctx.side_scalars))
        for j, name in enumerate(vfields, 1):
            side[f"Vector Field {j}"] = name
        for j, name in enumerate(sfields, 1):
            side[f"Scalar Field {j}"] = name
        solvers.append(SolverEntry(None, side, True))
        meta["side_fields"] = vfields + sfields
    if ctx.save_scalars:
        solvers.append(SolverEntry(None, {"Equation": "Save Scalars", "Procedure": ("SaveData", "SaveScalars"),
                                          "Filename": SCALARS_FILE, "Parallel Reduce": True,
                                          "Exec Solver": "After Saving"}, True))
        meta["scalars"] = SCALARS_FILE
    for i, s in enumerate(solvers, 1):
        s.sid = i

    # ---- equations per domain
    eq_sections: list[dict] = []
    eq_index: dict = {}
    body_eq = {}
    for d in domains:
        active_ids = [s.sid for s in solvers if s.physics is not None
                      and d in (s.domains if s.domains is not None else phys_domains.get(s.physics.tag, []))]
        if not active_ids:
            body_eq[d] = None
            continue
        kw = {"Active Solvers": active_ids, **ctx.equation_extra, **eqx[d]}
        key = _freeze({k: (tuple(v) if isinstance(v, list) else v) for k, v in kw.items()})
        if key not in eq_index:
            eq_sections.append(kw)
            eq_index[key] = len(eq_sections)
        body_eq[d] = eq_index[key]

    def dedupe(per: dict):
        secs, idx, assign = [], {}, {}
        for d, kw in per.items():
            if not kw:
                assign[d] = None
                continue
            key = _freeze(kw)
            if key not in idx:
                secs.append(kw)
                idx[key] = len(secs)
            assign[d] = idx[key]
        return secs, assign

    if ctx.circuit_bf_extra:
        target_doms = [d for d in domains if bf[d]] or domains[:1]
        for d in target_doms:
            bf[d].update(ctx.circuit_bf_extra)

    mat_secs, body_mat = dedupe(mat)
    bf_secs, body_bf = dedupe(bf)
    ic_secs, body_ic = dedupe(ic)

    # ---- simulation section
    sim: dict = {"Max Output Level": 5,
                 "Coordinate System": "Axi Symmetric" if axi else f"Cartesian {sd}D",
                 "Coordinate Mapping": [1, 2, 3]}
    n_primary = sum(1 for s in solvers if not s.post)
    coupling = max(int(step.get("coupling", 30) or 30), coupling_min)
    if transient:
        tfac = units.unit_info(step.get("tunit", "s"))[0]
        times = [t * tfac for t in parse_list(step.get("times", "range(0,0.1,1)"), ctx.params)]
        if len(times) < 2:
            raise SifError("Time Dependent: specify at least two output times, e.g. range(0,0.1,1)")
        sub = max(int(step.get("substeps", 1) or 1), 1)
        groups = time_groups(times)
        # Elmer saves at the FIRST step of each output block (MOD(step-1, interval) == 0, counted within each
        # timestep interval) and always at the last step.  To save at the end of every block of `sub` steps, each
        # group runs sub-1 unsaved steps first, then (n-1)*sub+1 steps saved every sub steps.
        sizes, counts, outs = [], [], []
        for dt, n in groups:
            if sub > 1:
                sizes.append(fmt_num(dt / sub))
                counts.append(sub - 1)
                outs.append(0)
            sizes.append(fmt_num(dt / sub))
            counts.append((n - 1) * sub + 1)
            outs.append(sub)
        tm = step.get("method", "bdf")
        sim.update({"Simulation Type": "Transient",
                    "Timestep Sizes": sizes, "Timestep Intervals": counts, "Output Intervals": outs,
                    "Steady State Max Iterations": coupling if n_primary > 1 else 1})
        if tm == "bossak":
            try:
                alpha = float(np.real(units.evaluate(str(step.get("bossak_alpha", "-0.05")), ctx.params)))
            except Exception as exc:
                raise SifError(f"Time Dependent: invalid Bossak alpha ({exc})") from exc
            sim["Timestepping Method"] = "Bossak"
            sim["Bossak Alpha"] = alpha
        elif tm == "newmark":
            try:
                beta = float(np.real(units.evaluate(str(step.get("newmark_beta", "0.25")), ctx.params)))
            except Exception as exc:
                raise SifError(f"Time Dependent: invalid Newmark beta ({exc})") from exc
            sim["Timestepping Method"] = "Newmark"
            sim["Newmark Beta"] = beta
        else:
            sim["Timestepping Method"] = "BDF"
            sim["BDF Order"] = int(step.get("bdf", "2"))
        meta["times"], t = [], times[0]
        for dt, n in groups:
            meta["times"] += [t + (i + 1) * dt for i in range(n)]
            t += n * dt
        meta["t0"] = times[0]
    elif freq:
        ffac = units.unit_info(step.get("funit", "Hz"))[0]
        freqs = [f * ffac for f in parse_list(step.get("freqs", "500"), ctx.params)]
        if not freqs:
            raise SifError("Frequency Domain: no frequencies given")
        meta["freqs"] = freqs
        if len(freqs) == 1:
            # Elmer reads "Frequency" (ListGetAngularFrequency, Lists.F90: omega = 2 pi Frequency, and only if there
            # is none "Angular Frequency"), the same for every harmonic solver, MagnetoDynamics2DHarmonic included
            sim.update({"Simulation Type": "Steady State", "Steady State Max Iterations": 1, "Output Intervals": [1],
                        "Frequency": float(freqs[0])})
        else:
            rows = "\n".join(f"      {i + 1} {fmt_num(f)}" for i, f in enumerate(freqs))
            sim.update({"Simulation Type": "Scanning", "Timestep Intervals": [len(freqs)], "Timestep Sizes": ["1"],
                        "Output Intervals": [1], "Steady State Max Iterations": 1,
                        "Frequency": SifValue(f"Variable Time\n    Real\n{rows}\n    End")})
    else:
        sim.update({"Simulation Type": "Steady State", "Steady State Max Iterations": coupling if n_primary > 1 else 1,
                    "Output Intervals": [1]})
        if n_primary > 1:                              # segregated coupling of several physics
            # Elmer saves a steady-state run at every coupling iteration (hundreds of VTU files and an ever-growing
            # restart file); save the converged solution once, at the end
            sim["Output Intervals"] = [0]
            for s in solvers:
                if s.keywords.get("Procedure") in (("ResultOutputSolve", "ResultOutputSolver"),
                                                   ("SaveData", "SaveScalars")):
                    s.keywords["Exec Solver"] = "After Simulation"
            try:
                ctol = float(units.evaluate(str(step.get("coupling_tol", "1e-6") or "1e-6")))
            except Exception:
                ctol = 1e-6
            if ctol < coupling_tol_min:
                ctx.warnings.append(f"Coupling tolerance {ctol:g} raised to {coupling_tol_min:g}: the turbulence "
                                    "solve does not settle below that (k-epsilon stalls near 1e-4 at 1e-6)")
                ctol = coupling_tol_min
            try:
                crel = float(units.evaluate(str(step.get("coupling_relax", "1") or "1")))
            except Exception:
                crel = 1.0
            if crel == 1.0 and any(kw.get("Boussinesq") for kw in bf.values()):
                # warmer air rises, and the flow it drives cools it: undamped, the two solves overshoot in turn and
                # swing between two states (air at a box Rayleigh number of 1e5: the change stays at 11 %; damped
                # by half it falls below 1e-6 in 25 iterations)
                crel = 0.5
                if coupling == 30:                     # the default, too few for a damped iteration
                    sim["Steady State Max Iterations"] = 100
            for s in solvers:
                if not s.post:
                    s.keywords["Steady State Convergence Tolerance"] = ctol
                    if crel != 1.0:
                        s.keywords["Steady State Relaxation Factor"] = crel
        if continuation in ("save", "reuse"):           # parametric continuation (COMSOL: reuse previous solution)
            sim["Output File"] = "restart.result"
            if continuation == "reuse":
                sim.update({"Restart File": "previous.result", "Restart Position": 0})
    if save_restart and not eigen and not freq and "Output File" not in sim:
        sim["Output File"] = "restart.result"          # another study may start from this solution
    if initial_restart and "Restart File" not in sim:
        sim.update({"Restart File": "initial.result", "Restart Position": 0})    # (the runner copies it in)
    sim["Solver Input File"] = "case.sif"
    # what the runner needs to judge convergence from Elmer's ComputeChange lines (nonlinear and coupling)
    def _num(v, default):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    # Dependent variables per physics (for cross-dependency detection)
    phys_depvars = {}
    for ph in ctx.active:
        pd = physics_def(ph.kind)
        inst = instance_variable(ph)
        own = {inst[1]} if inst else {v for (v, _l, _u) in pd.depvars.values()}
        if pd.id == "cd":
            own |= {"phil grad 1", "phil grad 2", "phil grad 3", "phil flux 1", "phil flux 2", "phil flux 3"}
        phys_depvars[ph.tag] = {v.lower() for v in own}
    # Cross-dependencies: physics A depends on physics B's variables
    # Build dependency graph using per-physics nonlinear variables tracked in _mark_dep
    phys_deps = {tag: set() for tag in phys_depvars}
    for tag, depvars in phys_depvars.items():
        # Variables this physics depends on from its own nonlinear set
        own_nonlinear = ctx.phys_nonlinear.get(tag, set())
        for other_tag, other_depvars in phys_depvars.items():
            if other_tag != tag and (own_nonlinear & other_depvars):
                phys_deps[tag].add(other_tag)
    # Detect cyclic dependencies (two-way coupling): A depends on B and B depends on A
    # (or a single physics with two coupled domains such as cd.elyte <-> cd.electrode)
    phys_cross = {tag: False for tag in phys_depvars}
    for ph in ctx.active:
        if physics_def(ph.kind).id == "cd" and any(c.enabled and c.kind == "cd.electrode" for c in ph.children):
            phys_cross[ph.tag] = True
    for tag, deps in phys_deps.items():
        for other_tag in deps:
            if tag in phys_deps.get(other_tag, set()):
                phys_cross[tag] = True
                phys_cross[other_tag] = True
    meta["convergence"] = {
        "ss_maxit": int(sim.get("Steady State Max Iterations", 1) or 1),
        "solvers": [{"equation": str(s.keywords.get("Equation", "")).lower(), "post": bool(s.post),
                     "nl_maxit": int(_num(s.keywords.get("Nonlinear System Max Iterations"), 1)),
                     "nl_tol": _num(s.keywords.get("Nonlinear System Convergence Tolerance"), 1e-7),
                     "ss_tol": _num(s.keywords.get("Steady State Convergence Tolerance"), 1e-6),
                     "is_nonlinear": ctx.is_nonlinear_physics(s.physics) if s.physics else False,
                     "cross_depends": phys_cross.get(s.physics.tag, False) if s.physics else False}
                    for s in solvers if s.keywords.get("Equation")]}

    consts = {"Gravity": gravity_constant(model, sd), "Stefan Boltzmann": SIGMA_SB,
              "Permittivity of Vacuum": 8.8541878128e-12, "Permeability of Vacuum": 1.25663706212e-6,
              "Boltzmann Constant": 1.380649e-23, "Unit Charge": 1.602176634e-19}
    # Override with model-defined constants
    gnode = model.root.child("global")
    cnode = gnode.child("constants") if gnode else None
    if cnode and cnode.enabled:
        for row in cnode.get("values", []):
            nm = str(row.get("name", "")).strip()
            if nm and nm.lower() != "gravity":       # read by gravity_constant
                raw = str(row.get("expr", "0")).strip()
                try:                    # a number, with or without Elmer's "Real" (a bare text would be written as a String)
                    consts[nm] = float(raw[5:] if raw.lower().startswith("real ") else raw)
                except ValueError:
                    consts[nm] = raw

    # ---- write
    L = []
    w = L.append
    from .. import __version__
    w(f"! Generated by Elmer Studio {__version__}  (model: {model.root.label}, {study.label} / {step.label})")
    w("Check Keywords \"Warn\"\n")
    # MATC circuit definitions for CircuitsAndDynamics solver & custom MATC helpers (e.g. film resistance)
    if hasattr(ctx, "circuit_matc_defs") and ctx.circuit_matc_defs:
        for line in ctx.circuit_matc_defs:
            w(line)
    for line in ctx.matc_defs.values():
        w(line)
    w("Header\n  Mesh DB \".\" \"mesh\"\n  Include Path \"\"\n  Results Directory \"results\"\nEnd\n")
    w("Simulation")
    for k, v in sim.items():
        if k == "Coordinate Mapping":
            w("  Coordinate Mapping(3) = 1 2 3")
        elif isinstance(v, list):
            w(f"  {k}({len(v)}) = " + " ".join(str(x) for x in v))
        else:
            w(kw_line(k, v))
    w("End\n")
    w("Constants")
    for k, v in consts.items():
        if k == "Gravity":
            w("  Gravity(4) = " + " ".join(f"{x:.12g}" for x in v))
        else:
            w(kw_line(k, v))
    w("End\n")
    for d in domains:
        w(f"Body {d}")
        w(f"  Name = \"Domain {d}\"")
        w(f"  Target Bodies(1) = {d}")
        if body_eq.get(d):
            w(f"  Equation = {body_eq[d]}")
        if body_mat.get(d):
            w(f"  Material = {body_mat[d]}")
        if body_bf.get(d):
            w(f"  Body Force = {body_bf[d]}")
        if body_ic.get(d):
            w(f"  Initial Condition = {body_ic[d]}")
        w("End\n")
    for s in solvers:
        w(f"Solver {s.sid}")
        if s.physics is not None:
            w(f"  ! {s.physics.label} ({s.physics.tag})")
        kws = dict(s.keywords)
        extra = [kws.pop("__extra__", ""), kws.pop("__extra2__", "")]
        if "Exec Solver" not in kws:
            kws = {"Exec Solver": "Always", **kws}
        for k, v in kws.items():
            if k == "Variable":
                w(f"  Variable = {v}")
            else:
                w(kw_line(k, v))
        for e in extra:
            for line in str(e).splitlines():
                if line.strip():
                    w("  " + line.strip())
        w("End\n")
    # Elmer Circuit components (CircuitsAndDynamics): written after the solvers
    for i, comp in enumerate(ctx.components, 1):
        w(f"Component {i}")
        for k, v in comp.items():
            if not k.startswith("__"):
                w(kw_line(k, v))
        w("End\n")
    for i, kw in enumerate(eq_sections, 1):
        w(f"Equation {i}")
        for k, v in kw.items():
            if k == "Active Solvers":
                w(f"  Active Solvers({len(v)}) = " + " ".join(map(str, v)))
            else:
                w(kw_line(k, v))
        w("End\n")
    for title, secs in (("Material", mat_secs), ("Body Force", bf_secs), ("Initial Condition", ic_secs)):
        for i, kw in enumerate(secs, 1):
            w(f"{title} {i}")
            for k, v in kw.items():
                w(kw_line(k, v))
            w("End\n")
    # boundary conditions grouped by identical keyword sets
    groups: dict = {}
    order = []
    for b in boundaries:
        if not bc[b]:
            continue
        key = _freeze(bc[b])
        if key not in groups:
            groups[key] = (bc[b], [])
            order.append(key)
        groups[key][1].append(b)
    dest_index = {kw.get("Name"): i for i, (kw, _bl) in ((i, groups[k]) for i, k in enumerate(order, 1))}
    for key in order:
        kw = groups[key][0]
        v = kw.get("Mortar BC")
        if isinstance(v, tuple) and v[0] == "__pair__":
            kw["Mortar BC"] = SifValue(f"Integer {dest_index[f'{v[1]} destination']}")
    for i, key in enumerate(order, 1):
        kw, bl = groups[key]
        w(f"Boundary Condition {i}")
        w(f"  Target Boundaries({len(bl)}) = " + " ".join(map(str, bl)))
        for k, v in kw.items():
            w(kw_line(k, v))
        w("End\n")
    for ph in ctx.active:
        if physics_def(ph.kind).id != "spf":
            continue
        for i, pt in enumerate(closed_flow_points(ctx, ph, phys_domains[ph.tag]), len(order) + 1):
            w(f"Boundary Condition {i}\n  ! no boundary sets a pressure: it is zero in this node")
            w(f"  Target Coordinates(1,{len(pt)}) = Real " + " ".join(fmt_num(x) for x in pt))
            w("  Pressure = Real 0.0\nEnd\n")
    meta["solvers"] = [{"sid": s.sid, "physics": s.physics.tag if s.physics else None,
                        "equation": s.keywords.get("Equation"), "post": s.post} for s in solvers]
    coil_labels = {str(i): str(comp["__label__"]) for i, comp in enumerate(ctx.components, 1)
                   if comp.get("Component Type") == "Coil" and comp.get("__label__")}
    if coil_labels:
        meta["coil_labels"] = coil_labels
    if ctx.circuit_offsets:
        meta["circuit_offsets"] = dict(ctx.circuit_offsets)
    if ctx.circuit_nodes:
        meta["circuit_nodes"] = dict(ctx.circuit_nodes)
    meta["nonlinear"] = sorted(ctx.nonlinear)
    text = "\n".join(L) + "\n"
    prelude = [line for call, line in units.MATC_PRELUDE.items() if call in text]
    if prelude:                                       # MATC helper functions, defined before any section uses them
        head, rest = text.split("\n", 1)
        text = head + "\n" + "\n".join(prelude) + "\n" + rest
    check_matc(text)
    return SifResult(text, meta)
