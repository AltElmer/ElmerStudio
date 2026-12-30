"""Elmer Studio model -> pdae-asymp model (.pmo, PDE-Modelica with STEP geometry).

Every domain becomes a part with its own unknowns, ``field Real T1(D1)``; the parts are joined by conditions on the
boundaries between them.  The coordinates are those of the geometry (its length unit), so an equation in SI units is
multiplied by L^2 and a boundary condition by L, the length unit in metres.

Known values and slopes on a boundary or at the start are assigned with ``:=``, under ``boundary algorithm`` and ``initial
algorithm``.  ``=`` is left for the differential equations and for conditions that relate unknowns to each other, such as
convection, tractions, and value and flux on a boundary between two domains.

The physics features are the ones of Elmer's translation: ``physics.py`` gives, for each feature, Elmer keywords with
their values, and this module writes the equations those keywords stand for.  A keyword it does not know is an error
that names the feature, so nothing the user set is dropped without a word.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field

import numpy as np

from ... import units
from ...builder import physics_nodes, study_steps
from ...model import Model, Node, is_axisymmetric
from ...physics import COUPLINGS, FEATURES, instance_variable, physics_def
from ...sif import SifContext, SifError, _entities, _feature_fns, _features, _stack_solid_bc, parse_list
from .refusal import PdaeRefusal
from .step import boundary_name

EPS0 = units.CONSTANTS["epsilon0_const"]
STEFAN = units.CONSTANTS["sigma_const"]

SCALAR = {"ht": "Temperature", "es": "Potential", "ec": "Potential", "tds": None, "pde": None}
PHYSICS_OK = {"ht", "es", "ec", "tds", "pde", "solid", "acpr"}
STUDIES = {"ht": ("stationary", "time"), "es": ("stationary",), "ec": ("stationary",), "tds": ("stationary", "time"),
           "pde": ("stationary", "time"), "solid": ("stationary", "eigen"), "acpr": ("freq",)}
COUPLINGS_OK = {"mp.jh", "mp.te"}
OTHER = "Use Elmer (or another solver backend) for this study"

# features refused before the geometry is built, each with its reason
REFUSED = {
    "es.terminal": "the capacitance matrix is computed by Elmer only",
    "es.infinity": "Elmer's infinity condition has no counterpart here",
    "solid.damp": "damping is not translated",
    "tds.esc": "the electrode reaction needs a Current Distribution interface, which is not supported",
    "acpr.efc": "the exterior field is computed from Elmer's solution only",
}

# words a parameter of the .pmo model cannot have
_WORDS = set("model class parameter constant domain field geometry equation boundary initial algorithm end if then else "
             "elseif for loop when and or not in true false Real Integer Boolean String start center order fixed pder der at "
             "on n x y z r t time pi eigenvalue transclude coords params L noEvent sample pre edge function block type "
             "sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10 sqrt abs sign min max sum product erf".split())
_FUNCS = {"sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin", "acos": "acos", "atan": "atan", "atan2": "atan2",
          "sinh": "sinh", "cosh": "cosh", "tanh": "tanh", "exp": "exp", "log": "log", "log10": "log10", "sqrt": "sqrt"}
_KINKS = {"abs", "min", "max", "sign", "floor", "ceil", "round"}


def num(v: float) -> str:
    v = float(v)
    s = repr(int(v)) if v == int(v) and abs(v) < 1e6 else repr(v)
    return f"({s})" if v < 0 else s


# --------------------------------------------------------------------------- what can be refused without the geometry
def check_model(model: Model, study: Node) -> str | None:
    """Why the backend cannot solve *study* (None: nothing speaks against it).  Quick, without building the geometry;
    what depends on the geometry or on expressions is refused by ``translate``, also before the solver starts."""
    comps = model.components()
    if not comps:
        return "the model has no component"
    steps = study_steps(study)
    if not steps:
        return f"{study.label} has no study steps"
    for step in steps:
        skind = step.kind.split(".", 1)[-1]
        if skind not in ("stationary", "time", "eigen", "freq"):
            return f"{step.label} is not a Stationary, Time Dependent, Eigenfrequency or Frequency Domain step. {OTHER}."
        if str(step.get("initsol", "") or ""):
            return f"{step.label} starts from another study's solution, which this backend cannot do. {OTHER}."
        if skind == "eigen" and str(step.get("analysis", "modal") or "modal") != "modal":
            return f"{step.label}: prestressed and buckling analyses are not supported. {OTHER}."
        sel = step.props.get("physics", {}) or {}
        found = False
        for comp in comps:
            with model.scoped(comp):
                active = [p for p in physics_nodes(model, comp) if p.enabled and sel.get(p.tag, True)]
                found = found or bool(active)
                why = _check_component(model, comp, step, skind, active)
            if why:
                return why
        if not found:
            return f"no physics interface is solved in {step.label}"
    return None


def _check_component(model, comp, step, skind, active) -> str | None:
    from ...study_runner import cross_references
    axi = is_axisymmetric(comp)
    for ph in active:
        pid = physics_def(ph.kind).id
        if pid not in PHYSICS_OK:
            return (f"{ph.label} is not supported: this backend solves heat transfer, electrostatics, electric currents, "
                    f"species transport, coefficient form PDEs, linear elasticity and pressure acoustics. {OTHER}.")
        if skind not in STUDIES[pid]:
            return f"{ph.label} cannot be solved in a {step.type.title} step by this backend. {OTHER}."
        if axi and pid in ("solid", "acpr"):
            return f"{ph.label} in an axisymmetric component is not supported by this backend. {OTHER}."
        if pid == "solid" and ph.get("nlgeom", False):
            return f"{ph.label}: geometric nonlinearity is not supported. {OTHER}."
        for f in ph.children:
            if not f.enabled:
                continue
            if f.kind in REFUSED:
                return f"{f.label} ({ph.label}): {REFUSED[f.kind]}. {OTHER}."
            if f.kind not in FEATURES:
                return f"{f.label} ({ph.label}) is not translated for pdae-asymp. {OTHER}."
            if f.get("usrc", "user") == "spf" or f.get("mig", False):
                return f"{f.label} ({ph.label}): a computed velocity or migration is not supported. {OTHER}."
    mp = comp.child("multiphysics")
    ids = {physics_def(p.kind).id for p in active}
    for c in (mp.children if mp and mp.enabled else []):
        if c.enabled and c.kind in COUPLINGS and set(COUPLINGS[c.kind]["requires"]) <= ids and c.kind not in COUPLINGS_OK:
            return f"{c.label} is not supported by this backend. {OTHER}."
    if active and cross_references(model, comp, step):
        return f"{comp.label} uses results of another component, which is not supported by this backend. {OTHER}."
    return None


# --------------------------------------------------------------------------- expressions
@dataclass(frozen=True)
class Val:
    """An expression as the user wrote it, with the variables and functions of the model filled in."""
    src: str
    const: float | None = None          # its value when it is the same everywhere and always

    def __str__(self):
        return self.src


class PmoContext(SifContext):
    """Elmer's translation context, whose values are expressions for the .pmo model instead of SIF text."""

    def __init__(self, model, study, step, geo, overrides=None, freq: float | None = None):
        super().__init__(model, study, step, geo, 0, overrides)
        self.freq = freq
        if freq is not None:
            self.params["freq"] = float(freq)
        self.used: dict[str, str] = {}            # parameter -> its name in the .pmo model
        self.names: dict[tuple, str] = {}         # (symbol of an unknown, domain) -> its name there
        self.refs: dict[str, float] = {}          # physics tag -> reference value the unknown is relative to

    def value(self, expr) -> Val:
        if isinstance(expr, (int, float)):
            return Val(num(expr), float(expr))
        s = self._inline_funcs(self._expand(str(expr).strip() or "0"))
        try:
            names = units.free_symbols(s)
            calls = {n.func.id for n in ast.walk(units._parse(s)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            unknown = sorted(n for n in names if n not in self.params and n not in self.fields)
            if unknown:
                raise units.ExprError(f"Unknown symbol(s) {', '.join(unknown)} in '{expr}'")
            if names <= set(self.params) and not calls & set(self.interp):
                return Val(s, float(np.real(units.evaluate(s, self.params))))
        except units.ExprError as e:
            raise SifError(str(e)) from e
        return Val(s)

    def _inline_interp(self, s: str) -> str:
        return s                              # kept as a call: refused (or evaluated) where the text is written

    # -- numbers, for results
    def functions(self) -> dict:
        return {n: (lambda p: lambda v: np.interp(v, [a for a, _ in p], [b for _, b in p]))(pts)
                for n, pts in self.interp.items() if pts}

    def numeric(self, val, names: dict):
        """The value of an expression at points: *names* gives the coordinates and unknowns there."""
        if val is None:
            return 0.0
        return np.real(units.evaluate(val.src, {**self.params, **names}, self.functions()))

    # -- text
    def text(self, val: Val, domain: int, what: str) -> str:
        """The expression in the .pmo language, on *domain*.  *what* names it in a refusal."""
        def fixed(n) -> bool:
            free = {m.id for m in ast.walk(n) if isinstance(m, ast.Name)}
            return not any(v in self.fields and v not in self.params for v in free)

        def number(n) -> bool:                              # no name in it at all, such as 20[mm] or 2*3
            calls = {m.func for m in ast.walk(n) if isinstance(m, ast.Call)}
            return not any(isinstance(m, ast.Name) and m not in calls and m.id not in units.CONSTANTS for m in ast.walk(n))

        def refuse(why):
            raise PdaeRefusal(f"{what} = {val.src}: {why}. A Taylor polynomial needs smooth expressions; replace it by an "
                              f"analytic one. {OTHER}.")

        def go(n) -> str:
            if not isinstance(n, (ast.Constant, ast.Name)) and number(n):
                return num(np.real(units._safe_eval(n, {}, self.functions())))
            if isinstance(n, ast.Constant):
                return num(n.value) if isinstance(n.value, (int, float)) else refuse("complex numbers are not supported")
            if isinstance(n, ast.Name):
                return self.symbol(n.id, domain, what)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                return f"(-{go(n.operand)})" if isinstance(n.op, ast.USub) else go(n.operand)
            if isinstance(n, ast.BinOp):
                op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}.get(type(n.op))
                if op:
                    return f"({go(n.left)}{op}{go(n.right)})"
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                f = n.func.id
                if f == "pow" and len(n.args) == 2:
                    return f"({go(n.args[0])}^{go(n.args[1])})"
                if f in _FUNCS:
                    return f"{_FUNCS[f]}({', '.join(go(a) for a in n.args)})"
                if fixed(n):
                    return num(np.real(units._safe_eval(n, self.params, self.functions())))
                if f in self.interp:
                    refuse(f"the interpolation function {f} has kinks at its data points")
                if f in _KINKS:
                    refuse(f"{f}() is not smooth")
            if fixed(n):
                return num(np.real(units._safe_eval(n, self.params, self.functions())))
            if isinstance(n, (ast.Compare, ast.BoolOp, ast.IfExp)):
                refuse("comparisons switch the value from one place to the next")
            refuse("it uses an operator that has no counterpart")

        out = go(units._parse(val.src))
        return out[1:-1] if out.startswith("(") and out.endswith(")") and _closes_at_end(out) and \
            not re.search(r"[+\-*/^]", out[1:-1]) else out

    def symbol(self, s: str, domain: int, what: str) -> str:
        if s in self.params:
            if s not in self.used:
                name = s if s not in _WORDS and re.fullmatch(r"[A-Za-z]\w*", s) else f"{s}_p"
                taken = set(self.used.values()) | set(self.names.values()) | set(self.internal)
                while name in taken:
                    name += "_p"
                self.used[s] = name
            return self.used[s]
        if s in units.CONSTANTS and s not in self.fields:
            return "pi" if s == "pi" else num(np.real(units.CONSTANTS[s]))
        axis = {"x": 0, "y": 1, "z": 2, "r": 0}
        if self.axi:
            axis = {"r": 0, "z": 1, "x": 0, "y": 1}
        if s in axis and axis[s] < self.sdim:
            return self.coords[axis[s]] if self.L == 1.0 else f"(L*{self.coords[axis[s]]})"
        if s == "t":
            if self.step.kind != "study.time":
                return "0"
            return "t"
        if (s, domain) in self.names:
            ref = self.ref_names.get((s, domain))
            return f"({ref} + {self.names[s, domain]})" if ref else self.names[s, domain]
        raise PdaeRefusal(f"{what} uses {s}, which is not solved on domain {domain} in this study step. {OTHER}.")

    @property
    def coords(self) -> tuple:
        return ("r", "z") if self.axi else ("x", "y", "z")[:self.sdim]


def _closes_at_end(s: str) -> bool:
    depth = 0
    for i, c in enumerate(s):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return i == len(s) - 1
    return False


# --------------------------------------------------------------------------- the result of the translation
@dataclass
class Unknown:
    name: str            # in the .pmo model
    sym: str             # in Elmer Studio (T, V, u, ...)
    physics: str         # tag of the interface
    pid: str             # ht, es, ...
    domain: int
    comp: int = 0        # component of a vector, or 1 for the imaginary part
    ref: float = 0.0     # the unknown is the value minus this


@dataclass
class Quantity:
    """An integral or a pair of extreme values that the solver computes from its polynomials."""
    expr: str            # as Elmer Studio's results name it (T, ht.ndflux, ...)
    level: str           # domain | boundary
    entity: int
    text: str            # the expression in the .pmo language
    factor: float = 1.0  # value in SI = factor*value + offset; for an integral the factor holds the lengths as well
    offset: float = 0.0
    kind: str = "integral"        # integral | revolved (an integral over the full turn, axisymmetric) | extremes


@dataclass
class PmoModel:
    text: str
    parts: dict                       # domain -> name (D1), or "" for the box form
    coords: tuple
    scale: float                      # length unit in metres
    unknowns: list
    box: list | None = None           # [(start, end), ...] in the coordinates of the geometry
    times: list = field(default_factory=list)       # output times in s, the first one is the start
    freq: float | None = None
    eigen: dict | None = None         # {"n": modes, "scale": omega^2 per eigenvalue, "target": value}
    quantities: list = field(default_factory=list)
    laws: dict = field(default_factory=dict)        # (physics tag, domain) -> coefficients for derived fields
    ctx: PmoContext | None = None
    warnings: list = field(default_factory=list)


# --------------------------------------------------------------------------- the translation
class Translator:
    def __init__(self, model: Model, study: Node, step: Node, geo, overrides=None, freq=None):
        self.model, self.study, self.step, self.geo = model, study, step, geo
        try:
            self.ctx = PmoContext(model, study, step, geo, overrides, freq)
        except SifError as e:
            raise PdaeRefusal(str(e)) from e
        self.kind = step.kind.split(".", 1)[-1]
        self.sd = self.ctx.sdim
        self.L = float(geo.scale)
        self.ctx.L = self.L
        self.ctx.internal = {"L", "W", "W0"}
        self.ctx.ref_names = {}
        self.freq = freq
        self.coords = self.ctx.coords
        self.doms = {ph.tag: set(_entities(self.ctx, ph, "domain")) for ph in self.ctx.active}
        self.used = sorted(set().union(*self.doms.values()))
        self.box = self._box()
        self.parameters: list[str] = []
        self.eqs: list[str] = []
        self.bcs: list[str] = []                # relations between unknowns on a boundary, with =
        self.ics: list[str] = []
        self.given_bcs: list[str] = []          # known values and slopes, with :=
        self.given_ics: list[str] = []
        self.unknowns: list[Unknown] = []
        self.quantities: list[Quantity] = []
        self.laws: dict = {}
        self.warnings = self.ctx.warnings

    # -- places
    def _box(self):
        """The ranges of the coordinates when the model is one axis-parallel rectangle or block and the coordinates
        themselves describe it better than a STEP file: in time (the solver divides the time axis of a box, not of a
        drawn shape), for eigenvalues, and in 3D, where it is ten times faster."""
        if len(self.used) != 1 or self.ctx.axi or (self.kind in ("stationary", "freq") and self.sd == 2):
            return None
        d = self.used[0]
        bb = self.geo.bbox_of["domain"][d]
        bnds = self.geo.boundaries_of_domains([d])
        size = float(np.prod([bb[i + 3] - bb[i] for i in range(self.sd)]))
        if len(bnds) != 2 * self.sd or \
                not math.isclose(size * self.L ** self.sd, self.geo.measure["domain"][d], rel_tol=1e-6):
            return None
        sides = {}
        for b in bnds:
            i = self.flat(b)
            if i is None:
                return None
            at = self.geo.bbox_of["boundary"][b][i]
            sides[b] = (i, 1 if abs(at - bb[i + 3]) < abs(at - bb[i]) else -1)
        if len(set(sides.values())) != 2 * self.sd:
            return None
        self.sides = sides
        r = lambda v: float(f"{v:.9g}")           # noqa: E731  (OpenCASCADE's boxes carry rounding of about 1e-10)
        return [(r(bb[i]), r(bb[i + 3])) for i in range(self.sd)]

    def flat(self, b: int) -> int | None:
        """The axis a boundary is perpendicular to, None when it is inclined or curved."""
        bb = self.geo.bbox_of["boundary"][b]
        ext = [abs(bb[i + 3] - bb[i]) for i in range(self.sd)]
        flat = [i for i, e in enumerate(ext) if e <= 1e-6 * (max(ext) or 1.0)]
        return flat[0] if len(flat) == 1 else None

    def on(self, d: int, b: int) -> str:
        if self.box:
            i, side = self.sides[b]
            return f"at({self.coords[i]}={num(self.box[i][side > 0]).strip('()')})"
        return f"on(D{d}.{boundary_name(b)})"

    def dn(self, name: str, b: int) -> str:
        """The derivative along the outward normal of the boundary's first domain."""
        if self.box:
            i, side = self.sides[b]
            return f"{'' if side > 0 else '-'}pder({name},{self.coords[i]})"
        return f"pder({name},n)"

    def normal(self, i: int, b: int) -> str:
        if self.box:
            j, side = self.sides[b]
            return "0" if i != j else str(side) if side > 0 else "(-1)"
        f = self.flat(b)
        return "0" if f is not None and f != i else f"pder({self.coords[i]},n)"

    def say(self, *words) -> str:
        """Length factors, written only when the unit is not the metre: say('L', 2) -> 'L^2*'."""
        p = words[0] if words else 1
        return "" if self.L == 1.0 or p == 0 else ("L*" if p == 1 else f"L^{p}*")

    def is_known(self, *texts: str) -> bool:
        """Whether expressions of the .pmo model are known before the solution: no unknown is in them."""
        return {u.name for u in self.unknowns}.isdisjoint(re.findall(r"[A-Za-z_]\w*", " ".join(texts)))

    def _give(self, on: str, target: str, value: str):
        """A condition for one unknown or one slope: := when its value is known, = when other unknowns are in it."""
        if self.is_known(value):
            self.given_bcs.append(f"  {on}: {target} := {value};")
        else:
            self.bcs.append(f"  {on}: {target} = {value};")

    def _give_slope(self, on: str, name: str, b: int, value: str):
        """The derivative along the outward normal is *value*, a product or 0.  Where the normal of a box points against
        the axis, the sign goes to the value: the left side of := is a derivative and nothing else."""
        slope = self.dn(name, b)
        if slope.startswith("-"):
            slope, value = slope[1:], value if value == "0" else f"-{value}"
        self._give(on, slope, value)

    def param(self, name: str, value: str, comment: str = "") -> str:
        line = f"  parameter Real {name} = {value}" + (f' "{comment}"' if comment else "") + ";"
        if line not in self.parameters:
            self.parameters.append(line)
        return name

    # -- the model
    def translate(self) -> PmoModel:
        try:
            return self._translate()
        except SifError as e:
            raise PdaeRefusal(str(e)) from e
        except ZeroDivisionError as e:
            raise PdaeRefusal("a material property or another value of the model is zero where the model divides by it") from e

    def _translate(self) -> PmoModel:
        from ...geometry import active_pairs
        ctx, geo = self.ctx, self.geo
        if active_pairs(self.model, geo):
            raise PdaeRefusal(f"the geometry is an assembly with contact pairs; form a union instead. {OTHER}.")
        if not self.used:
            raise PdaeRefusal("no domain belongs to the physics that is solved")
        self._name_unknowns()
        mat, bf, ic, eq = (self._sections(s) for s in ("material", "bodyforce", "ic", "equation"))
        self._couplings(mat, bf)
        bcs = self._boundaries()
        self._references(ic, bcs)
        for ph in ctx.active:
            pid = physics_def(ph.kind).id
            write = {"solid": self._solid, "acpr": self._acoustics}.get(pid, self._scalar)
            write(ph, pid, mat, bf, ic, eq, bcs[ph.tag])
        eigen = None
        if self.kind == "eigen":
            eigen = {"n": int(self.step.get("neig", 6) or 6), "scale": self.w0,
                     "target": (2 * math.pi * float(np.real(units.evaluate(self.step.get("shift", "0") or "0", ctx.params)))) ** 2
                     / self.w0}
        times = []
        if self.kind == "time":
            f = units.unit_info(self.step.get("tunit", "s"))[0]
            times = [v * f for v in parse_list(self.step.get("times", "range(0,0.1,1)"), ctx.params)]
            if len(times) < 2:
                raise PdaeRefusal("Time Dependent: specify at least two output times, e.g. range(0,0.1,1)")
        return PmoModel(self._write(times), {d: "" if self.box else f"D{d}" for d in self.used}, self.coords, self.L,
                        self.unknowns, self.box, times, self.freq, eigen, self.quantities, self.laws, ctx, self.warnings)

    def _write(self, times) -> str:
        c = ", ".join(self.coords)
        args = f"{c}, t" if self.kind == "time" else c
        head = [f'model {_identifier(self.study.label)} "{_plain(self.study.label)}: {_plain(self.step.label)}, written by '
                'Elmer Studio"']
        if self.L != 1.0:
            head.append(f'  parameter Real L = {num(self.L)} "length unit of the geometry in m";')
        for s, name in self.ctx.used.items():
            note = "" if name == s else f' "{_plain(s)}"'
            head.append(f"  parameter Real {name} = {num(self.ctx.params[s])}{note};")
        head += self.parameters
        if self.box:
            head += [f"  domain Real {n}(start={num(a)}, end={num(b)});" for n, (a, b) in zip(self.coords, self.box)]
        else:
            head += [f'  domain geometry D{d} = transclude("domain{d}.step", coords=({c}));' for d in self.used]
        if times:
            head.append(f"  domain Real t(start={num(times[0])}, end={num(times[-1])});")
        if self.kind == "eigen":
            head.append("  eigenvalue Real W;")
        for u in self.unknowns:
            a = args if self.box else f"D{u.domain}, t" if self.kind == "time" else f"D{u.domain}"
            head.append(f"  field Real {u.name}({a});")
        out = [*head, "equation", *self.eqs]
        for section, lines in (("initial algorithm", self.given_ics), ("initial equation", self.ics),
                               ("boundary algorithm", self.given_bcs), ("boundary equation", self.bcs)):
            if lines:
                out += [section, *lines]
        return "\n".join([*out, f"end {_identifier(self.study.label)};", ""])

    # -- unknowns
    def _name_unknowns(self):
        ctx, taken = self.ctx, set()
        for ph in ctx.active:
            pid = physics_def(ph.kind).id
            inst = instance_variable(ph)
            syms = {"solid": ["u", "v", "w"][:self.sd], "acpr": ["p", "q"]}.get(
                pid, [inst[0]] if inst else [next(iter(physics_def(ph.kind).depvars))])
            for d in sorted(self.doms[ph.tag]):
                for i, s in enumerate(syms):
                    name = f"{s}{d}" if re.fullmatch(r"[A-Za-z]\w*", s) else f"f{d}"
                    while name in taken or name in _WORDS:
                        name = f"{ph.tag}_{name}"
                    taken.add(name)
                    self.unknowns.append(Unknown(name, s, ph.tag, pid, d, i))
                    if pid != "acpr":
                        ctx.names.setdefault((s, d), name)
        ctx.internal |= taken | {f"D{d}" for d in self.used} | {f"{a}{d}" for d in self.used for a in ("lam", "mu", "k")}
        ctx.internal |= {f"{ph.tag}_ref" for ph in ctx.active}

    def names(self, ph, d) -> list[str]:
        return [u.name for u in self.unknowns if u.physics == ph.tag and u.domain == d]

    # -- what the features give
    def _sections(self, section: str) -> dict:
        """(physics tag, domain) -> {Elmer keyword: value}, for one section."""
        out = {}
        for ph in self.ctx.active:
            for d in self.doms[ph.tag]:
                out[ph.tag, d] = {}
            for f in _features(ph, "domain"):
                for d in _entities(self.ctx, f, "domain", self.doms[ph.tag]):
                    for fn in _feature_fns(f.kind, section):
                        out[ph.tag, d].update(fn(f, self.ctx, d))
        return out

    def _couplings(self, mat, bf):
        ctx = self.ctx
        mp = ctx.comp.child("multiphysics")
        by_id = {physics_def(p.kind).id: p for p in ctx.active}
        for c in (mp.children if mp and mp.enabled else []):
            if not c.enabled or c.kind not in COUPLINGS_OK:
                continue
            need = COUPLINGS[c.kind]["requires"]
            if not set(need) <= set(by_id):
                self.warnings.append(f"{c.label} has no effect: it requires {', '.join(need)} in this study step")
                continue
            for d in _entities(ctx, c, "domain"):
                if not all(d in self.doms[by_id[i].tag] for i in need):
                    continue
                if c.kind == "mp.jh":
                    bf[by_id["ht"].tag, d]["Joule Heat"] = True
                else:
                    mat[by_id["solid"].tag, d].update(COUPLINGS[c.kind]["sections"]["material"](c, ctx, d))

    def _boundaries(self) -> dict:
        """physics tag -> {boundary: keywords}, a later feature in place of an earlier one as in Elmer's translation."""
        ctx, geo, out = self.ctx, self.geo, {}
        for ph in ctx.active:
            pdom = self.doms[ph.tag]
            pb = set(geo.boundaries_of_domains(pdom))
            exterior = {b for b in pb if len(set(geo.adj_up["boundary"].get(b, [])) & pdom) == 1}
            per = {b: {} for b in pb}
            for f in _features(ph, "boundary"):
                kws = {}
                for fn in _feature_fns(f.kind, "bc"):
                    try:
                        kws.update(fn(f, ctx, None))
                    except ValueError as e:
                        raise PdaeRefusal(str(e)) from e
                for b in _entities(ctx, f, "boundary", exterior if f.meta.get("default") else pb):
                    per[b] = _stack_solid_bc(per[b], kws) if physics_def(ph.kind).id == "solid" else dict(kws)
            for f in ph.children:
                if f.enabled and f.type.selection not in ("domain", "boundary", None):
                    raise PdaeRefusal(f"{f.label} ({ph.label}) acts on {f.type.selection}s, which is not supported. {OTHER}.")
            out[ph.tag] = per
        return out

    def _references(self, ic, bcs):
        """A temperature near 300 K that varies by 1 K would look converged at a tolerance of 1e-3 whatever its shape.
        The unknown is therefore the difference from a level of the problem, and its error is measured against that
        difference."""
        for ph in self.ctx.active:
            pid = physics_def(ph.kind).id
            if pid not in SCALAR:
                continue
            var = self.var(ph, pid)
            levels = []
            for kws in bcs[ph.tag].values():
                for key in (var, "External Temperature", "Radiation External Temperature", "External Field",
                            "External Concentration"):
                    v = kws.get(key)
                    if isinstance(v, (int, float)):
                        levels.append(float(v))
                    elif isinstance(v, Val) and v.const is not None:
                        levels.append(v.const)
            if self.kind == "time" or not levels:
                levels += [v.const for d in self.doms[ph.tag] for v in [ic[ph.tag, d].get(var)] if v is not None and v.const is not None]
            if not levels or min(levels) <= 0 <= max(levels):
                continue
            ref = min(levels, key=abs)
            name = f"{ph.tag}_ref"
            self.param(name, num(ref), f"level of {self.sym(ph)}; the unknowns are differences from it")
            for u in self.unknowns:
                if u.physics == ph.tag:
                    u.ref = ref
                    self.ctx.ref_names[u.sym, u.domain] = name

    def sym(self, ph) -> str:
        return next(u.sym for u in self.unknowns if u.physics == ph.tag)

    def var(self, ph, pid) -> str:
        return SCALAR[pid] or instance_variable(ph)[1]

    def known(self, ph, where: str, kws: dict, allowed: set):
        """Every keyword a feature gave must be one that is written; this is what keeps a term from being lost."""
        extra = [k for k in kws if k not in allowed]
        if extra:
            raise PdaeRefusal(f"{ph.label}, {where}: '{extra[0]}' is not translated for pdae-asymp. {OTHER}.")

    def t(self, v, d: int, what: str) -> str:
        """The text of a value (a number, or an expression)."""
        return num(v) if isinstance(v, (int, float)) else self.ctx.text(v, d, what)

    @staticmethod
    def zero(v) -> bool:
        return v is None or (isinstance(v, (int, float)) and v == 0) or (isinstance(v, Val) and v.const == 0)

    @staticmethod
    def fixed(v) -> bool:
        return isinstance(v, (int, float)) or (isinstance(v, Val) and v.const is not None)

    # -- div(k grad T) and its relatives: heat, potentials, species, coefficient form
    def _scalar(self, ph, pid, mat, bf, ic, eq, bcs):
        ctx, geo = self.ctx, self.geo
        var = self.var(ph, pid)
        coef = {}
        for d in sorted(self.doms[ph.tag]):
            m, b, i, e = mat[ph.tag, d], bf[ph.tag, d], ic[ph.tag, d], eq[ph.tag, d]
            where, (T,) = f"domain {d}", self.names(ph, d)
            vel = [f"Convection Velocity {k + 1}" for k in range(self.sd)]
            if pid == "ht":
                self.known(ph, where, m, {"Heat Conductivity", "Density", "Heat Capacity", *vel})
                self.known(ph, where, b, {"Volumetric Heat Source", "Joule Heat"})
                self.known(ph, where, e, {"Convection"})
                k, src, react = m.get("Heat Conductivity"), b.get("Volumetric Heat Source"), None
                store = (m.get("Density"), m.get("Heat Capacity"))
                conv, cfac = [m.get(v) for v in vel], store
            elif pid == "es":
                self.known(ph, where, m, {"Relative Permittivity"})
                self.known(ph, where, b, {"Charge Density"})
                k, src, react, store, conv, cfac = m.get("Relative Permittivity"), b.get("Charge Density"), None, (), [], ()
            elif pid == "ec":
                self.known(ph, where, m, {"Electric Conductivity"})
                self.known(ph, where, b, set())
                k, src, react, store, conv, cfac = m.get("Electric Conductivity"), None, None, (), [], ()
            else:
                pre = f"{var} " if pid == "tds" else "\0"
                self.known(ph, where, m, {"Diffusion Coefficient", "Reaction Coefficient", "Time Derivative Coefficient",
                                          "Convection Coefficient", pre + "Diffusivity", *vel})
                self.known(ph, where, e, {"Concentration Units", pre + "Convection", *(pre + v for v in vel)})
                self.known(ph, where, b, {"Field Source", pre + "Diffusion Source"})
                k = m.get("Diffusion Coefficient", m.get(pre + "Diffusivity"))
                src, react = b.get("Field Source", b.get(pre + "Diffusion Source")), m.get("Reaction Coefficient")
                store = (m.get("Time Derivative Coefficient", 1.0),)
                conv = [m.get(v, e.get(pre + v)) for v in vel]
                cfac = ()
            self.known(ph, where, i, {var})
            if self.zero(k):
                raise PdaeRefusal(f"{ph.label}, domain {d}: the conductivity or diffusion coefficient is zero")
            kt = self.t(k, d, f"{ph.label}, domain {d}: coefficient")
            coef[d] = k
            self.laws[ph.tag, d] = {"k": k, "store": store, "conv": conv}
            r = self.coords[0]
            if ctx.axi:                          # multiplied by r: no division by zero on the axis
                terms = [f"pder({r}*{_f(kt)}*pder({T},{r}),{r})", f"{r}*pder({_f(kt)}*pder({T},{self.coords[1]}),{self.coords[1]})"]
            elif self.fixed(k):
                lap = " + ".join(f"pder({T},{c},2)" for c in self.coords)
                terms = [f"{_f(kt)}*({lap})"]
            else:
                terms = [f"pder({_f(kt)}*pder({T},{c}),{c})" for c in self.coords]
            rr = f"{r}*" if ctx.axi else ""
            if not self.zero(src):
                s = self.t(src, d, f"{ph.label}, domain {d}: source")
                terms.append(f"{rr}{self.say(2)}{_f(s)}" + (f"/{num(EPS0)}" if pid == "es" else ""))
            if b.get("Joule Heat"):
                ec = next(p for p in ctx.active if physics_def(p.kind).id == "ec")
                V, s = self.names(ec, d)[0], self.t(mat[ec.tag, d]["Electric Conductivity"], d, "electric conductivity")
                terms.append(f"{rr}{_f(s)}*(" + " + ".join(f"pder({V},{c})^2" for c in self.coords) + ")")
            if not self.zero(react):
                a = self.t(react, d, f"{ph.label}, domain {d}: reaction")
                terms.append(f"(-1)*{rr}{self.say(2)}{_f(a)}*{ctx.symbol(self.sym(ph), d, '')}")
            right = []
            for v, c in zip(conv, self.coords):
                if not self.zero(v):
                    fac = "".join(_f(self.t(w, d, "coefficient")) + "*" for w in cfac)
                    right.append(f"{rr}{self.say(1)}{fac}{_f(self.t(v, d, 'velocity'))}*pder({T},{c})")
            if self.kind == "time":
                fac = "".join(_f(self.t(w, d, "coefficient")) + "*" for w in store)
                right.append(f"{rr}{self.say(2)}{fac}pder({T},t)")
                start = self._start(i.get(var, 0.0), ph, d)
                t0 = num(self._t0())
                known = self.is_known(start)
                (self.given_ics if known else self.ics).append(
                    f"  {T}({', '.join(self.coords)}, {t0}) {':=' if known else '='} {start};")
            self.eqs.append("  " + " + ".join(terms) + " = " + (" + ".join(right) or "0") + ";")
            if self.kind == "stationary":
                u = next(u for u in self.unknowns if u.name == T)
                self.quantities.append(Quantity(u.sym, "domain", d, T, self.L ** self.sd, u.ref))
                self.quantities.append(Quantity(u.sym, "domain", d, T, 1.0, u.ref, "extremes"))
                if ctx.axi:
                    level = f"{T} + {num(u.ref)}" if u.ref else T
                    self.quantities.append(Quantity(u.sym, "domain", d, f"2*pi*{r}*({level})", self.L ** 3, kind="revolved"))
        unit = {"es": f"{num(EPS0)}"}.get(pid)
        for b, kws in sorted(bcs.items()):
            ups = [d for d in geo.adj_up["boundary"][b] if d in self.doms[ph.tag]]
            self._scalar_bc(ph, pid, var, b, kws, ups, coef, unit)

    def _t0(self) -> float:
        f = units.unit_info(self.step.get("tunit", "s"))[0]
        return parse_list(self.step.get("times", "range(0,0.1,1)"), self.ctx.params)[0] * f

    def _start(self, v, ph, d) -> str:
        s = self.t(v, d, f"{ph.label}: initial value")
        ref = self.ctx.ref_names.get((self.sym(ph), d))
        if ref is None:
            return s
        u = next(u for u in self.unknowns if u.physics == ph.tag and u.domain == d)
        return "0" if self.fixed(v) and (v.const if isinstance(v, Val) else v) == u.ref else f"{s} - {ref}"

    def _scalar_bc(self, ph, pid, var, b, kws, ups, coef, unit):
        ctx, where = self.ctx, f"boundary {b}"
        pre = f"{var} " if pid == "tds" else "\0"
        self.known(ph, where, kws, {var, "Heat Flux", "Heat Transfer Coefficient", "External Temperature", "Radiation", "Emissivity",
                                    "Radiation External Temperature", "Surface Charge Density", "Current Density", "Field Flux",
                                    pre + "Flux", "Robin Coefficient", "External Field", "Mass Transfer Coefficient",
                                    "External Concentration"})
        d = ups[0]
        on, w = self.on(d, b), f"{ph.label}, {where}"
        Ts = {k: self.names(ph, k)[0] for k in ups}
        if var in kws:
            for k in ups:
                self._give(on, Ts[k], self._start(kws[var], ph, k))
            self._flux_quantities(ph, pid, b, ups, coef)
            return
        T = ctx.symbol(self.sym(ph), d, "")
        gain = []                                   # what enters through the boundary, per area
        for key in ("Heat Flux", "Surface Charge Density", "Current Density", "Field Flux", pre + "Flux"):
            if not self.zero(kws.get(key)):
                gain.append(_f(self.t(kws[key], d, w)) + (f"/{unit}" if unit else ""))
        for h, ext in (("Heat Transfer Coefficient", "External Temperature"), ("Robin Coefficient", "External Field"),
                       ("Mass Transfer Coefficient", "External Concentration")):
            if not self.zero(kws.get(h)):
                e = kws.get(ext, 0.0)
                rest = f"(-{T})" if self.zero(e) else f"({self.t(e, d, w)} - {T})"
                gain.append(f"{_f(self.t(kws[h], d, w))}*{rest}")
        if kws.get("Radiation"):
            gain.append(f"{_f(self.t(kws['Emissivity'], d, w))}*{num(STEFAN)}*"
                        f"({_f(self.t(kws['Radiation External Temperature'], d, w))}^4 - {T}^4)")
        k = _f(self.t(coef[d], d, w))
        flux = f"{k}*{_f(self.dn(Ts[d], b))}"
        total = f"{self.say(1)}({' + '.join(gain)})" if gain else "0"
        if len(ups) == 2:
            e = ups[1]
            ref = lambda q: ctx.ref_names.get((self.sym(ph), q))            # noqa: E731
            assert ref(d) == ref(e)
            self.bcs.append(f"  {on}: {Ts[d]} = {Ts[e]};")
            other = f"{_f(self.t(coef[e], e, w))}*pder({Ts[e]},n)"
            self.bcs.append(f"  {on}: {flux} = {other}" + (f" + {total}" if gain else "") + ";")
        elif not gain or self.is_known(k, total):
            self._give_slope(on, Ts[d], b, total if not gain or k == "1" else f"{total}/{k}")
        else:
            self.bcs.append(f"  {on}: {flux} = {total};")
        self._flux_quantities(ph, pid, b, ups, coef)

    def _flux_quantities(self, ph, pid, b, ups, coef):
        """The outward flux through a boundary, integrated by the solver over the exact outline."""
        if self.kind != "stationary" or pid not in ("ht", "ec", "es", "tds"):
            return
        name = f"{ph.tag}." + {"ec": "nJ", "es": "nD"}.get(pid, "ndflux")
        d = ups[0]
        T = self.names(ph, d)[0]
        k = self.t(coef[d], d, name)
        f = (EPS0 if pid == "es" else 1.0) * self.L ** (self.sd - 2)
        if len(ups) == 1:
            self.quantities.append(Quantity(name, "boundary", b, f"{self.on(d, b)}: -{_f(k)}*({self.dn(T, b)})", f))
            if self.ctx.axi:
                self.quantities.append(Quantity(name, "boundary", b, f"{self.on(d, b)}: -2*pi*{self.coords[0]}*{_f(k)}*"
                                                                     f"({self.dn(T, b)})", f * self.L, kind="revolved"))
        for q in ups[:1]:
            u = next(u for u in self.unknowns if u.name == self.names(ph, q)[0])
            self.quantities.append(Quantity(u.sym, "boundary", b, f"{self.on(q, b)}: {u.name}", 1.0, u.ref, "extremes"))

    # -- linear elasticity
    def _solid(self, ph, pid, mat, bf, ic, eq, bcs):
        ctx, sd = self.ctx, self.sd
        plane_stress = sd == 2 and ph.get("plane", "strain") == "stress"
        S, eigen = {}, self.kind == "eigen"
        axes = range(sd)
        size = max(self.geo.bbox[i + 3] - self.geo.bbox[i] for i in axes) * self.L
        for d in sorted(self.doms[ph.tag]):
            m, b = mat[ph.tag, d], bf[ph.tag, d]
            where = f"domain {d}"
            self.known(ph, where, m, {"Youngs Modulus", "Poisson Ratio", "Density", "Heat Expansion Coefficient",
                                      "Reference Temperature"})
            self.known(ph, where, b, {f"Stress Bodyforce {i + 1}" for i in axes})
            E, nu = (_f(self.t(m[k], d, f"{ph.label}, {where}: {k}")) for k in ("Youngs Modulus", "Poisson Ratio"))
            lam = f"{E}*{nu}/(1 - {nu}^2)" if plane_stress else f"{E}*{nu}/((1 + {nu})*(1 - 2*{nu}))"
            mu = f"{E}/(2*(1 + {nu}))"
            fixed = self.fixed(m["Youngs Modulus"]) and self.fixed(m["Poisson Ratio"])
            if fixed:
                nuv = m["Poisson Ratio"].const
                if not plane_stress and nuv >= 0.4999:
                    raise PdaeRefusal(f"{ph.label}, {where}: a Poisson ratio of {nuv:g} (incompressible) is not supported. {OTHER}.")
                lam = self.param(f"lam{d}", lam, f"first Lame constant, domain {d}" + (", plane stress" if plane_stress else ""))
                mu = self.param(f"mu{d}", mu, f"shear modulus, domain {d}")
            else:
                lam, mu = f"({lam})", f"({mu})"
            U, x = self.names(ph, d), self.coords
            trace = " + ".join(f"pder({U[i]},{x[i]})" for i in axes)
            heat = ""
            if "Heat Expansion Coefficient" in m and not eigen:
                T = ctx.symbol("T", d, "Thermal Expansion")
                al = _f(self.t(m["Heat Expansion Coefficient"], d, "thermal expansion coefficient"))
                T0 = self.t(m["Reference Temperature"], d, "strain reference temperature")
                stiff = f"{E}/(1 - {nu})" if plane_stress else f"{E}/(1 - 2*{nu})"
                heat = f" - {self.say(1)}{stiff}*{al}*({T} - {T0})"
            s = {}
            for i in axes:
                for j in axes:
                    s[i, j] = (f"{lam}*({trace}) + 2*{mu}*pder({U[i]},{x[i]}){heat}" if i == j else
                               f"{mu}*(pder({U[min(i, j)]},{x[max(i, j)]}) + pder({U[max(i, j)]},{x[min(i, j)]}))")
            S[d] = s
            self.laws[ph.tag, d] = {"E": m["Youngs Modulus"], "nu": m["Poisson Ratio"], "plane_stress": plane_stress,
                                    "alpha": m.get("Heat Expansion Coefficient"), "Tref": m.get("Reference Temperature")}
            rho = m.get("Density")
            if eigen:
                if self.zero(rho):
                    raise PdaeRefusal(f"{ph.label}, {where}: eigenfrequencies need a density")
                if any(not self.zero(v) for v in b.values()):
                    self._once(f"{ph.label}: loads do not enter an eigenfrequency analysis")
                if not hasattr(self, "w0"):
                    if not (fixed and self.fixed(rho)):
                        self.w0 = 1.0
                    else:
                        self.w0 = m["Youngs Modulus"].const / (rho.const * size ** 2)
                    self.param("W0", num(self.w0), "omega^2 = W0*W")
            for i in axes:
                div = " + ".join(f"pder({s[i, j]}, {x[j]})" for j in axes)
                load = b.get(f"Stress Bodyforce {i + 1}")
                if eigen:
                    self.eqs.append(f"  {div} = -{self.say(2)}{_f(self.t(rho, d, 'density'))}*W0*W*{U[i]};")
                else:
                    f = "" if self.zero(load) else f" + {self.say(2)}{_f(self.t(load, d, f'{ph.label}, {where}: body load'))}"
                    self.eqs.append(f"  {div}{f} = 0;")
        for b, kws in sorted(bcs.items()):
            ups = [d for d in self.geo.adj_up["boundary"][b] if d in self.doms[ph.tag]]
            self._solid_bc(ph, b, kws, ups, S, eigen)

    def _once(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    def _solid_bc(self, ph, b, kws, ups, S, eigen):
        axes, where = range(self.sd), f"boundary {b}"
        disp = [f"Displacement {i + 1}" for i in axes]
        self.known(ph, where, kws, {*disp, "Normal-Tangential Displacement", "Normal Force", "Spring",
                                    *(f"Force {i + 1}" for i in axes)})
        d, w = ups[0], f"{ph.label}, {where}"
        on, U = self.on(d, b), self.names(ph, d)
        flat = self.flat(b)

        def traction(e, i):
            """Component i of the traction, times L."""
            parts = [(self.normal(j, b), S[e][i, j]) for j in axes]
            parts = [(n, s) for n, s in parts if n != "0"]
            return " + ".join(f"({s})" if n == "1" else f"({s})*{n}" for n, s in parts)

        def load(i):
            out = []
            v = kws.get(f"Force {i + 1}")
            if not self.zero(v):
                out.append(_f(self.t(v, d, w)))
            v = kws.get("Normal Force")
            if not self.zero(v) and self.normal(i, b) != "0":
                out.append(f"{_f(self.t(v, d, w))}*{self.normal(i, b)}")
            if out and eigen:
                self._once(f"{ph.label}: loads do not enter an eigenfrequency analysis")
                out = []
            v = kws.get("Spring")
            if not self.zero(v):
                out.append(f"(-1)*{_f(self.t(v, d, w))}*{U[i]}")
            return f"{self.say(1)}({' + '.join(out)})" if out else "0"

        roller = bool(kws.get("Normal-Tangential Displacement"))
        fixed = {i: kws[k] for i, k in enumerate(disp) if k in kws} if not roller else {}
        if roller and flat is not None:
            fixed, roller = {flat: 0.0}, False
        if eigen and any(not self.zero(v) for v in fixed.values()):
            raise PdaeRefusal(f"{w}: a prescribed displacement other than zero has no meaning for eigenfrequencies. {OTHER}.")
        if roller:
            if self.sd == 3 or len(ups) == 2:
                raise PdaeRefusal(f"{w}: a roller or symmetry condition on an inclined or curved boundary is supported on the "
                                  f"outline of 2D models only. {OTHER}.")
            nx, ny = (self.normal(i, b) for i in axes)
            self.bcs.append(f"  {on}: {U[0]}*{nx} + {U[1]}*{ny} = 0;")
            left = f"({traction(d, 1)})*{nx} - ({traction(d, 0)})*{ny}"
            lx, ly = load(0), load(1)
            self.bcs.append(f"  {on}: {left} = " + ("0" if (lx, ly) == ("0", "0") else f"({ly})*{nx} - ({lx})*{ny}") + ";")
            return
        for i in axes:
            if i in fixed:
                g = self.t(fixed[i], d, w)
                for e in ups:
                    self._give(on, self.names(ph, e)[i], g)
            elif len(ups) == 2:
                self.bcs.append(f"  {on}: {U[i]} = {self.names(ph, ups[1])[i]};")
                p = load(i)
                self.bcs.append(f"  {on}: {traction(d, i)} = {traction(ups[1], i)}" + ("" if p == "0" else f" + {p}") + ";")
            else:
                p = load(i)
                left = traction(d, i)
                if p == "0" and flat is not None:       # the sign of the normal does not matter
                    left = S[d][i, flat]
                self.bcs.append(f"  {on}: {left} = {p};")

    # -- acoustics: p + i q, two real unknowns
    def _acoustics(self, ph, pid, mat, bf, ic, eq, bcs):
        ctx = self.ctx
        om = 2 * math.pi * self.freq
        rho, k = {}, {}
        for d in sorted(self.doms[ph.tag]):
            m = mat[ph.tag, d]
            self.known(ph, f"domain {d}", m, {"Sound Speed", "Density"})
            self.known(ph, f"domain {d}", bf[ph.tag, d], set())
            rho[d] = _f(self.t(m["Density"], d, f"domain {d}: density"))
            c = self.t(m["Sound Speed"], d, f"domain {d}: speed of sound")
            fr = ctx.symbol("freq", d, "")
            k[d] = self.param(f"k{d}", f"2*pi*{fr}/{_f(c)}", f"wave number in 1/m, domain {d}") if self.fixed(m["Sound Speed"]) \
                else f"(2*pi*{fr}/{_f(c)})"
            self.laws[ph.tag, d] = {"rho": m["Density"], "c": m["Sound Speed"]}
            for u in self.names(ph, d):
                lap = " + ".join(f"pder({u},{x},2)" for x in self.coords) if self.fixed(m["Density"]) else \
                    f"{rho[d]}*(" + " + ".join(f"pder(1/{rho[d]}*pder({u},{x}),{x})" for x in self.coords) + ")"
                self.eqs.append(f"  {lap} + {self.say(2)}{k[d]}^2*{u} = 0;")
        for b, kws in sorted(bcs.items()):
            ups = [d for d in self.geo.adj_up["boundary"][b] if d in self.doms[ph.tag]]
            d, w = ups[0], f"{ph.label}, boundary {b}"
            self.known(ph, f"boundary {b}", kws, {"Pressure Wave 1", "Pressure Wave 2", "Wave Flux 1", "Wave Flux 2",
                                                  "Wave Impedance 1", "Wave Impedance 2", "Plane Wave BC"})
            on, (p, q) = self.on(d, b), self.names(ph, d)
            if "Pressure Wave 1" in kws:
                for e in ups:
                    for u, key in zip(self.names(ph, e), ("Pressure Wave 1", "Pressure Wave 2")):
                        self._give(on, u, self.t(kws.get(key, 0.0), e, w))
                continue
            gain = [[], []]
            for i in (0, 1):
                v = kws.get(f"Wave Flux {i + 1}")
                if not self.zero(v):
                    gain[i].append(_f(self.t(v, d, w)))
            if kws.get("Plane Wave BC"):                 # dp/dn = -i k p
                gain[0].append(f"{k[d]}*{q}")
                gain[1].append(f"(-1)*{k[d]}*{p}")
            z = [kws.get("Wave Impedance 1"), kws.get("Wave Impedance 2")]
            if any(v is not None for v in z):            # dp/dn = -i omega p/Z, with Z = (Z1 + i Z2)/rho
                z1, z2 = (self.t(v if v is not None else 0.0, d, w) for v in z)
                den = f"(({z1})^2 + ({z2})^2)"
                gain[0].append(f"{num(om)}*(({z1})*{q} - ({z2})*{p})/{den}")
                gain[1].append(f"(-1)*{num(om)}*(({z1})*{p} + ({z2})*{q})/{den}")
            for i, u in enumerate((p, q)):
                total = f"{self.say(1)}({' + '.join(gain[i])})" if gain[i] else "0"
                if len(ups) == 2:
                    e = ups[1]
                    v = self.names(ph, e)[i]
                    self.bcs.append(f"  {on}: {u} = {v};")
                    self.bcs.append(f"  {on}: pder({u},n)/{rho[d]} = pder({v},n)/{rho[e]}"
                                    + (f" + {total}/{rho[d]}" if gain[i] else "") + ";")
                else:
                    self._give_slope(on, u, b, total)


def _f(s: str) -> str:
    """*s* as a factor of a product: in parentheses when it is a sum."""
    s = s.strip()
    if re.fullmatch(r"[\w.]+", s) or re.fullmatch(r"[\d.]+[eE][-+]?\d+", s):
        return s
    if s.startswith("(") and s.endswith(")") and _closes_at_end(s):
        return s
    m = re.match(r"[A-Za-z]\w*\(", s)
    if m and _closes_at_end(s[m.end() - 1:]):
        return s
    return f"({s})"


def _identifier(label: str) -> str:
    s = re.sub(r"\W+", "_", str(label)).strip("_") or "Study"
    return s if s[0].isalpha() and s not in _WORDS else f"M_{s}"


def _plain(s: str) -> str:
    return str(s).replace('"', "'").replace("\\", "/").replace("\n", " ")


def translate(model: Model, study: Node, step: Node, geo, overrides=None) -> list[PmoModel]:
    """The .pmo models of one study step on the built geometry: one, or one for every frequency."""
    if step.kind != "study.freq":
        return [Translator(model, study, step, geo, overrides).translate()]
    f = units.unit_info(step.get("funit", "Hz"))[0]
    freqs = [v * f for v in parse_list(step.get("freqs", "500"), model.parameters(overrides))]
    if not freqs:
        raise PdaeRefusal("Frequency Domain: no frequencies given")
    return [Translator(model, study, step, geo, overrides, v).translate() for v in freqs]


__all__ = ["PmoModel", "Quantity", "Unknown", "check_model", "translate"]
