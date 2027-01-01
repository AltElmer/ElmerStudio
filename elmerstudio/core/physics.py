"""Physics interfaces and their features, mapped onto Elmer solvers and SIF keywords.

Every interface registers:
  * a physics node type  (``physics.<id>``) with default child features,
  * feature node types   (``<id>.<feature>``) with a ``sif`` contribution function,
  * a :class:`PhysicsDef` describing studies, dependent variables, solvers and default plots.

Feature contribution functions return a dict of SIF keywords for one of the sections
``material``, ``bodyforce``, ``ic``, ``equation`` (per domain) or ``bc`` (per boundary).
"""
from __future__ import annotations

import re
import math
from dataclasses import dataclass, field, replace
from typing import Callable

from .model import NodeType, Prop, register

SDIM3 = lambda p: p.get("__sdim", 3) == 3  # noqa: E731


@dataclass
class Feature:
    kind: str
    section: str                       # material | bodyforce | ic | bc | equation | none
    fn: Callable | None = None         # fn(node, ctx, domain_or_None) -> dict
    level: str = "domain"


@dataclass
class PhysicsDef:
    id: str
    name: str
    icon: str
    category: str
    subcategory: str = ""
    dims: tuple = ("3D", "2D", "2Daxi")
    studies: tuple = ("stationary", "time")
    depvars: dict = field(default_factory=dict)     # symbol -> (Elmer variable, label, unit)
    defaults: list = field(default_factory=list)    # [(kind, level)]
    domain: list = field(default_factory=list)      # addable domain features
    boundary: list = field(default_factory=list)    # addable boundary features
    edge: list = field(default_factory=list)
    point: list = field(default_factory=list)
    mat_props: list = field(default_factory=list)
    solvers: Callable | None = None                 # fn(phys_node, ctx) -> list[dict]
    plots: Callable | None = None                   # fn(phys_node, sdim, study_kind) -> list[plot spec]
    # fn(phys_node, sdim, study_kind) -> [{"label", "kind": Derived Values node kind, "exprs": [expression]}]
    derived: Callable | None = None
    order: str = "2"
    orders: tuple = ("1", "2")                      # element orders the Elmer solver has elements for
    description: str = ""
    equation: str = ""
    conflicts: tuple = ()
    # (prop, default) of an interface that may be added more than once: each instance names its own dependent
    # variable.  Other interfaces solve a fixed Elmer variable and exist once per component.
    instance_var: tuple = ()
    # False: solved outside ElmerSolver (Ray Optics); no .sif section, element order or solver configuration
    elmer: bool = True

    @property
    def kind(self):
        return f"physics.{self.id}"


PHYSICS: dict[str, PhysicsDef] = {}
FEATURES: dict[str, Feature] = {}
COUPLINGS: dict[str, dict] = {}


def physics_def(kind_or_id: str) -> PhysicsDef:
    key = kind_or_id.split(".", 1)[1] if kind_or_id.startswith("physics.") else kind_or_id
    return PHYSICS[key]


TURBULENT_FLOW_PRESET = "spf_turbulent"


def physics_choice(pid: str) -> PhysicsDef:
    """Creation choice. The flow presets share one persisted physics kind and velocity field."""
    if pid == TURBULENT_FLOW_PRESET:
        return replace(PHYSICS["spf"], name="Turbulent Flow",
                       description="Incompressible Reynolds-averaged flow. OpenFOAM supports k-epsilon and "
                                   "k-omega SST in stationary and time-dependent studies in 2D and 3D. "
                                   "Elmer supports both in stationary studies of 2D planar models.")
    if pid == "spf":
        return replace(PHYSICS[pid], name="Laminar Flow")
    return PHYSICS[pid]


def flow_title(node):
    return "Laminar Flow" if node.get("turbulence_model", "laminar") == "laminar" else "Turbulent Flow"


def matprop_props(keys, section="Model Inputs"):
    from .materials import MATPROPS
    out = []
    for k in keys:
        label, sym, unit, _kw, _grp = MATPROPS[k]
        out.append(Prop(f"{k}_src", f"{label}:", "choice", "mat",
                        choices=[("mat", "From material"), ("user", "User defined")], section=section, symbol=sym))
        out.append(Prop(k, "", default="0", unit=unit, section=section, symbol=sym,
                        visible=(lambda kk: (lambda p: p.get(f"{kk}_src") == "user"))(k)))
    return out


def feature(kind, title, prefix, icon, level, section, fn=None, props=(), equation=None, default=False,
            dims=(1, 2, 3), description="", children=()):
    register(NodeType(kind, title, prefix, icon, list(props), selection=level, selection_all=default,
                      selection_locked=default, deletable=not default, can_disable=not default,
                      equation=equation, dims=dims, description=description, children=list(children)))
    FEATURES[kind] = Feature(kind, section, fn, level)


def _phys_children(pd: PhysicsDef):
    def kids(node):
        return pd.domain + pd.boundary + pd.edge + pd.point
    return kids


def define_physics(pd: PhysicsDef, extra_props=()):
    PHYSICS[pd.id] = pd
    props = list(extra_props) if not pd.elmer else [Prop("disc", "Element order:", "choice", pd.order,
                  choices=[(o, {"1": "Linear", "2": "Quadratic"}[o]) for o in pd.orders], section="Discretization"),
             *extra_props,
             Prop("solver_extra", "Additional Elmer solver keywords:", "text", "", section="Elmer Solver",
                  tip="Lines appended verbatim to this interface's Solver section in the .sif file")]
    register(NodeType(pd.kind, pd.name, pd.id, pd.icon, props, selection="domain", selection_all=True,
                      deletable=True, children=_phys_children(pd), equation=pd.equation, numbered=False,
                      label=f"{pd.name}", description=pd.description))


# --------------------------------------------------------------------------- common solver keywords
def linsys(kind="iterative", method="BiCGStab", precond="ILU0", tol=1e-10, maxit=1000):
    if kind == "direct":
        return {"Linear System Solver": "Direct", "Linear System Direct Method": method if method else "UMFPack"}
    d = {"Linear System Solver": "Iterative", "Linear System Iterative Method": method,
         "Linear System Max Iterations": maxit, "Linear System Convergence Tolerance": tol,
         "Linear System Preconditioning": precond, "Linear System Residual Output": 20,
         "Linear System Abort Not Converged": True}       # Elmer's default: never accept an unconverged solve
    if method.lower() == "bicgstabl":
        d["BiCGstabl polynomial degree"] = 4
    return d


def projection_linsys(ctx):
    """The linear solver of a derived-field projection (FluxSolver, field calculators), a mass matrix: direct when
    small, else CG with ILU0.  A diagonal preconditioner stalls on quadratic elements short of 1e-10, and an
    unconverged solve stops the run.  (CG+ILU0 broke down on Elmer 26.2 devel on a small 2D case: direct there.)"""
    return linsys("iterative", "CG", "ILU0", 1e-10, 2000) if ctx.n_nodes > 100_000 else linsys("direct", "UMFPack")


def nonlin(maxit=1, tol=1e-7, newton_after=3, relax=1.0):
    return {"Nonlinear System Max Iterations": maxit, "Nonlinear System Convergence Tolerance": tol,
            "Nonlinear System Newton After Iterations": newton_after,
            "Nonlinear System Newton After Tolerance": 1e-3, "Nonlinear System Relaxation Factor": relax,
            "Steady State Convergence Tolerance": 1e-6}


def vec_props(prefix, label, unit, section, defaults=("0", "0", "0"), names=("x", "y", "z")):
    return [Prop(f"{prefix}{c}", f"{label} {c}:" if label else f"{c}:", default=d, unit=unit, section=section,
                 visible=SDIM3 if c == names[2] else None) for c, d in zip(names, defaults)]


# =========================================================================== Heat Transfer
def _ht_solid(n, ctx, d):
    return {"Heat Conductivity": ctx.matval(n, "k", d), "Density": ctx.matval(n, "rho", d),
            "Heat Capacity": ctx.matval(n, "Cp", d)}


def _ht_fluid(n, ctx, d):
    out = _ht_solid(n, ctx, d)
    if n.get("usrc", "user") == "user":
        for i, c in enumerate("xyz"[:ctx.sdim]):
            out[f"Convection Velocity {i + 1}"] = ctx.value(n.get(f"u{c}", "0"))
    return out


def _ht_fluid_eq(n, ctx, d):
    return {"Convection": "Computed" if n.get("usrc") == "spf" else "Constant"}


feature("ht.solid", "Solid", "solid", "feature_domain", "domain", "material", _ht_solid, default=True,
        props=matprop_props(["k", "rho", "Cp"], "Heat Conduction, Solid"),
        equation=r"$\rho C_p \frac{\partial T}{\partial t} + \nabla\cdot\mathbf{q} = Q,\quad \mathbf{q}=-k\nabla T$")
feature("ht.fluid", "Fluid", "fluid", "feature_domain", "domain", "material", _ht_fluid,
        props=[Prop("usrc", "Velocity field:", "choice", "user",
                    choices=[("user", "User defined"), ("spf", "Velocity field (spf)")], section="Model Inputs"),
               *[Prop(f"u{c}", f"u {c}:", default="0", unit="m/s", section="Model Inputs",
                      visible=(lambda cc: (lambda p: p.get("usrc", "user") == "user" and (cc != "z" or p.get("__sdim", 3) == 3)))(c))
                 for c in "xyz"],
               *matprop_props(["k", "rho", "Cp"], "Heat Convection")],
        equation=r"$\rho C_p \frac{\partial T}{\partial t} + \rho C_p\mathbf{u}\cdot\nabla T + \nabla\cdot\mathbf{q} = Q$")
FEATURES["ht.fluid.eq"] = Feature("ht.fluid", "equation", _ht_fluid_eq)
feature("ht.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {"Temperature": ctx.value(n.get("T0"))}, default=True,
        props=[Prop("T0", "Temperature:", default="293.15[K]", unit="K", section="Initial Values", symbol="T")])
feature("ht.source", "Heat Source", "hs", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {"Volumetric Heat Source": ctx.value(n.get("Q0"))},
        props=[Prop("Q0", "General source:", default="0", unit="W/m^3", section="Heat Source", symbol="Q₀")],
        equation=r"$Q = Q_0$")
feature("ht.insulation", "Thermal Insulation", "ins", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$-\mathbf{n}\cdot\mathbf{q} = 0$")
feature("ht.temperature", "Temperature", "temp", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Temperature": ctx.value(n.get("T0"))},
        props=[Prop("T0", "Temperature:", default="293.15[K]", unit="K", section="Temperature", symbol="T₀")],
        equation=r"$T = T_0$")


def _ht_flux(n, ctx, d=None):
    if n.get("type", "general") == "general":
        return {"Heat Flux": ctx.value(n.get("q0"))}
    return {"Heat Transfer Coefficient": ctx.value(n.get("h")), "External Temperature": ctx.value(n.get("Text"))}


feature("ht.heatflux", "Heat Flux", "hf", "feature_boundary", "boundary", "bc", _ht_flux,
        props=[Prop("type", "Flux type:", "choice", "general",
                    choices=[("general", "General inward heat flux"), ("convective", "Convective heat flux")],
                    section="Heat Flux"),
               Prop("q0", "Heat flux:", default="0", unit="W/m^2", section="Heat Flux", symbol="q₀",
                    visible=lambda p: p.get("type", "general") == "general"),
               Prop("h", "Heat transfer coefficient:", default="10", unit="W/(m^2*K)", section="Heat Flux", symbol="h",
                    visible=lambda p: p.get("type") == "convective"),
               Prop("Text", "External temperature:", default="293.15[K]", unit="K", section="Heat Flux",
                    symbol="Tₑₓₜ", visible=lambda p: p.get("type") == "convective")],
        equation=r"$-\mathbf{n}\cdot\mathbf{q} = q_0 + h\,(T_{ext}-T)$")
feature("ht.radiation", "Surface-to-Ambient Radiation", "rad", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Radiation": "Idealized", "Emissivity": ctx.value(n.get("eps")),
                                "Radiation External Temperature": ctx.value(n.get("Tamb"))},
        props=[Prop("eps", "Surface emissivity:", default="0.8", unit="1", section="Surface Emissivity", symbol="ε"),
               Prop("Tamb", "Ambient temperature:", default="293.15[K]", unit="K", section="Ambient", symbol="T_amb")],
        equation=r"$-\mathbf{n}\cdot\mathbf{q} = \varepsilon\sigma(T_{amb}^4 - T^4)$")
feature("ht.symmetry", "Symmetry", "sym", "feature_boundary", "boundary", "bc", None,
        equation=r"$-\mathbf{n}\cdot\mathbf{q} = 0$")


def _ht_solvers(ph, ctx):
    s = {"Equation": "Heat Equation", "Procedure": ("HeatSolve", "HeatSolver"), "Variable": "Temperature",
         "Stabilize": True, "Optimize Bandwidth": True,
         "Calculate Loads": True}        # reaction loads: the conservative heat flow through fixed-T boundaries
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20), tol=1e-7)))
    flux = {"Equation": "Heat Flux Solver", "Procedure": ("FluxSolver", "FluxSolver"),
            "Calculate Flux": True, "Flux Variable": "Temperature", "Flux Coefficient": "Heat Conductivity",
            **projection_linsys(ctx), "__post__": True}
    return [s, flux]


def _ht_plots(ph, sdim, study):
    return [{"label": "Temperature (ht)", "type": "surface" if sdim == 3 else "surface", "expr": "T",
             "cmap": "ThermalLight", "dims": sdim},
            {"label": "Isothermal Contours (ht)", "type": "isosurface" if sdim == 3 else "contour", "expr": "T",
             "cmap": "ThermalLight", "dims": sdim}]


define_physics(PhysicsDef(
    "ht", "Heat Transfer in Solids", "physics_heat", "Heat Transfer",
    depvars={"T": ("Temperature", "Temperature", "K")},
    defaults=[("ht.solid", "domain"), ("ht.init", "domain"), ("ht.insulation", "boundary")],
    domain=["ht.solid", "ht.fluid", "ht.source", "ht.init"],
    boundary=["ht.temperature", "ht.heatflux", "ht.radiation", "ht.insulation", "ht.symmetry"],
    mat_props=["k", "rho", "Cp"], solvers=_ht_solvers, plots=_ht_plots,
    description="Heat transfer by conduction (and convection by a prescribed velocity). Elmer HeatSolver.",
    equation=r"$\rho C_p \frac{\partial T}{\partial t} + \rho C_p\mathbf{u}\cdot\nabla T + \nabla\cdot\mathbf{q} = Q,\quad \mathbf{q}=-k\nabla T$"))


# =========================================================================== Solid Mechanics
def _solid_lemm(n, ctx, d):
    return {"Youngs Modulus": ctx.matval(n, "E", d), "Poisson Ratio": ctx.matval(n, "nu", d),
            "Density": ctx.matval(n, "rho", d)}


feature("solid.lemm", "Linear Elastic Material", "lemm", "feature_domain", "domain", "material", _solid_lemm, default=True,
        props=matprop_props(["E", "nu", "rho"], "Linear Elastic Material"),
        equation=r"$\rho\frac{\partial^2\mathbf{u}}{\partial t^2} = \nabla\cdot\mathbf{S} + \mathbf{F}_V,\quad \mathbf{S}=\mathbf{C}:\boldsymbol{\epsilon}$")
feature("solid.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {f"Displacement {i + 1}": ctx.value(n.get(f"u{c}", "0")) for i, c in enumerate("xyz"[:ctx.sdim])},
        default=True, props=vec_props("u", "Displacement field", "m", "Initial Values"))
_SOLID_INITVEL_DESC = (
    "Initial translational velocity at t = 0 for an Explicit Dynamics study (OpenCourant). "
    "Overrides the step's Initial velocity on the selected entities; a boundary Initial Velocity "
    "beats a domain one, and a lower node in the tree beats an earlier one. Nodes of a Fixed "
    "Constraint stay at rest."
)
feature("solid.initvel", "Initial Velocity", "ivel", "feature_domain", "domain", "none", None,
        props=vec_props("v", "Velocity", "m/s", "Initial Velocity"),
        equation=r"$\mathbf{v}(t=0) = \mathbf{v}_0$", description=_SOLID_INITVEL_DESC)
feature("solid.binitvel", "Initial Velocity", "bivel", "feature_boundary", "boundary", "none", None,
        props=vec_props("v", "Velocity", "m/s", "Initial Velocity"),
        equation=r"$\mathbf{v}(t=0) = \mathbf{v}_0$", description=_SOLID_INITVEL_DESC)
INITIAL_VELOCITY = ("solid.initvel", "solid.binitvel")


def initial_velocity_refusal(ph, backend: str) -> str | None:
    """Why *backend* cannot solve the interface *ph*: it has an Initial Velocity, which only OpenCourant takes."""
    f = next((c for c in ph.children if c.enabled and c.kind in INITIAL_VELOCITY), None)
    return None if f is None else (
        f"{f.label} ({ph.label}) is not mapped to {backend}: only OpenCourant takes an initial velocity. Choose "
        f"OpenCourant with an Explicit Dynamics step, or disable {f.label}.")


feature("solid.free", "Free", "free", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$\mathbf{S}\cdot\mathbf{n} = \mathbf{0}$")
feature("solid.fixed", "Fixed Constraint", "fix", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {f"Displacement {i + 1}": 0.0 for i in range(ctx.sdim)},
        equation=r"$\mathbf{u} = \mathbf{0}$")


def _solid_disp(n, ctx, d=None):
    out = {}
    for i, c in enumerate("xyz"[:ctx.sdim]):
        if n.get(f"on{c}", False):
            out[f"Displacement {i + 1}"] = ctx.value(n.get(f"u{c}", "0"))
    return out


feature("solid.disp", "Prescribed Displacement", "disp", "feature_boundary", "boundary", "bc", _solid_disp,
        props=[p for c in "xyz" for p in (
            Prop(f"on{c}", f"Prescribed in {c} direction", "bool", c == "x", section="Prescribed Displacement",
                 visible=SDIM3 if c == "z" else None),
            Prop(f"u{c}", f"u0{c}:", default="0", unit="m", section="Prescribed Displacement",
                 visible=(lambda cc: (lambda p: p.get(f"on{cc}", False) and (cc != "z" or p.get("__sdim", 3) == 3)))(c)))],
        equation=r"$\mathbf{u} = \mathbf{u}_0$")
feature("solid.roller", "Roller", "rol", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Normal-Tangential Displacement": True, "Displacement 1": 0.0},
        equation=r"$\mathbf{u}\cdot\mathbf{n} = 0$")
feature("solid.symmetry", "Symmetry", "sym", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Normal-Tangential Displacement": True, "Displacement 1": 0.0},
        equation=r"$\mathbf{u}\cdot\mathbf{n} = 0$")


def _solid_bload(n, ctx, d=None):
    t = n.get("type", "force")
    if t == "pressure":
        return {"Normal Force": ctx.value(f"-({n.get('p', '0')})")}
    if t == "total":   # total force spread uniformly over the selected boundaries
        area = ctx.selection_measure(n, "boundary")
        if not area > 0:
            raise ValueError(f"{n.label}: total force needs a boundary selection with nonzero area")
        return {f"Force {i + 1}": ctx.value(f"({n.get('Ft' + c, '0')})/({area!r})") for i, c in enumerate("xyz"[:ctx.sdim])}
    return {f"Force {i + 1}": ctx.value(n.get(f"F{c}", "0")) for i, c in enumerate("xyz"[:ctx.sdim])}


feature("solid.bload", "Boundary Load", "bndl", "feature_boundary", "boundary", "bc", _solid_bload,
        props=[Prop("type", "Load type:", "choice", "force",
                    choices=[("force", "Force per unit area"), ("total", "Total force"), ("pressure", "Pressure")],
                    section="Force"),
               *[Prop(f"F{c}", f"F_A {c}:", default="0", unit="N/m^2", section="Force",
                      visible=(lambda cc: (lambda p: p.get("type", "force") == "force" and (cc != "z" or p.get("__sdim", 3) == 3)))(c))
                 for c in "xyz"],
               *[Prop(f"Ft{c}", f"F_tot {c}:", default="0", unit="N", section="Force",
                      visible=(lambda cc: (lambda p: p.get("type") == "total" and (cc != "z" or p.get("__sdim", 3) == 3)))(c))
                 for c in "xyz"],
               Prop("p", "Pressure:", default="0", unit="Pa", section="Force", symbol="p",
                    visible=lambda p: p.get("type") == "pressure")],
        equation=r"$\mathbf{S}\cdot\mathbf{n} = \mathbf{F}_A$")
feature("solid.spring", "Spring Foundation", "spf", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Spring": ctx.value(n.get("k"))},
        props=[Prop("k", "Spring constant per unit area:", default="1e9", unit="N/m^3", section="Spring", symbol="k_A")],
        equation=r"$\mathbf{S}\cdot\mathbf{n} = -k_A\mathbf{u}$")
feature("solid.bodyload", "Body Load", "bl", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {f"Stress Bodyforce {i + 1}": ctx.value(n.get(f"F{c}", "0")) for i, c in enumerate("xyz"[:ctx.sdim])},
        props=vec_props("F", "F_V", "N/m^3", "Force"), equation=r"$\mathbf{F}_V$")


def _solid_gravity(n, ctx, d):
    rho = ctx.matnum(n, "rho", d, src_key="rho_src")
    return {f"Stress Bodyforce {i + 1}": ctx.value(f"({rho})*({n.get('g' + c, '0')})") for i, c in enumerate("xyz"[:ctx.sdim])}


feature("solid.gravity", "Gravity", "grav", "feature_domain", "domain", "bodyforce", _solid_gravity,
        props=[*vec_props("g", "g", "m/s^2", "Gravity", ("0", "0", "-g_const")), *matprop_props(["rho"], "Density")],
        equation=r"$\mathbf{F}_V = \rho\mathbf{g}$")


def _solid_rotframe(n, ctx, d):
    """Kinetostatic rotating frame about an axis parallel to z: centrifugal load rho*Omega^2*r_perp."""
    rho = ctx.matnum(n, "rho", d, src_key="rho_src")
    om = n.get("omega", "0")
    x0, y0 = n.get("x0", "0"), n.get("y0", "0")
    out = {"Stress Bodyforce 1": ctx.value(f"({rho})*({om})^2*(x-({x0}))"),
           "Stress Bodyforce 2": ctx.value(f"({rho})*({om})^2*(y-({y0}))")}
    if ctx.sdim == 3:
        out["Stress Bodyforce 3"] = 0.0
    return out


feature("solid.rotframe", "Rotating Frame", "rotf", "feature_domain", "domain", "bodyforce", _solid_rotframe,
        props=[Prop("omega", "Angular velocity:", default="1000[rpm]", unit="rad/s", section="Rotating Frame",
                    symbol="Ω", tip="e.g. n[rpm] with a parameter n, or 100[rad/s]; axis parallel to z"),
               Prop("x0", "Axis point, x:", default="0", unit="m", section="Rotating Frame"),
               Prop("y0", "Axis point, y:", default="0", unit="m", section="Rotating Frame"),
               *matprop_props(["rho"], "Density")],
        equation=r"$\mathbf{F}_V = \rho\,\Omega^2\,\mathbf{r}_\perp$")


def _solid_damping(n, ctx, d):
    """Rayleigh damping C = alpha_dM*M + beta_dK*K (Elmer builds it from the element mass and stiffness).  As in
    COMSOL it acts in Time Dependent and Frequency Domain studies; a stationary study has no damping term and
    Elmer's eigensolver here is undamped, so nothing is written there."""
    if ctx.step.kind not in ("study.time", "study.freq"):
        return {}
    return {"Rayleigh Damping": True, "Rayleigh Damping Alpha": ctx.value(n.get("alpha", "0")),
            "Rayleigh Damping Beta": ctx.value(n.get("beta", "0"))}


feature("solid.damp", "Damping", "dmp", "feature_domain", "domain", "material", _solid_damping,
        props=[Prop("dtype", "Damping type:", "choice", "rayleigh", choices=[("rayleigh", "Rayleigh damping")],
                    section="Damping Settings"),
               Prop("alpha", "Mass damping parameter:", default="0", unit="1/s", section="Damping Settings",
                    symbol="α_dM"),
               Prop("beta", "Stiffness damping parameter:", default="0", unit="s", section="Damping Settings",
                    symbol="β_dK")],
        equation=r"$\mathbf{C} = \alpha_{dM}\mathbf{M} + \beta_{dK}\mathbf{K}$",
        description="Rayleigh damping in Time Dependent and Frequency Domain studies; a mode of angular "
                    "frequency ω has the damping ratio ζ = α_dM/(2ω) + β_dK ω/2.")


def _solid_solvers(ph, ctx):
    s = {"Equation": "Linear Elasticity", "Procedure": ("StressSolve", "StressSolver"),
         "Variable": f"-dofs {ctx.sdim} Displacement", "Calculate Stresses": True, "Displace Mesh": False}
    if ctx.sdim == 2 and not ctx.axi and ph.get("plane", "strain") == "stress":
        ctx.equation_extra["Plane Stress"] = True
    if ph.get("nlgeom", False):
        if ctx.step.kind == "study.stationary":
            # finite deformation: Elmer's ElasticSolve with Large Deflection (Green-Lagrange strain, Saint
            # Venant-Kirchhoff material), Newton iterations on the consistent tangent.  Only pressure loads
            # follow the deforming surface (Elmer's Normal Force); force loads keep their direction. Ramp the loads
            # with a Parametric Sweep (continuation).
            s["Procedure"] = ("ElasticSolve", "ElasticSolver")
            s["Large Deflection"] = True
            s.update(ctx.solver_settings(ph, nonlin(maxit=30, tol=1e-9, newton_after=0)))
        else:
            msg = (f"{ph.label}: geometric nonlinearity applies to Stationary steps only; "
                   f"this {ctx.step.type.title} step is solved with small strains")
            if msg not in ctx.warnings:
                ctx.warnings.append(msg)
            s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    else:
        s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    if ctx.step.kind == "study.time":
        tm = ctx.step.get("method", "bdf")
        if tm == "bossak":
            from . import units
            from .sif import SifError
            try:
                alpha = float(complex(units.evaluate(str(ctx.step.get("bossak_alpha", "-0.05")), ctx.params)).real)
            except Exception as exc:
                raise SifError(f"Time Dependent: invalid Bossak alpha ({exc})") from exc
            s["Timestepping Method"] = "Bossak"
            s["Bossak Alpha"] = alpha
        elif tm == "newmark":
            from . import units
            from .sif import SifError
            try:
                beta = float(complex(units.evaluate(str(ctx.step.get("newmark_beta", "0.25")), ctx.params)).real)
            except Exception as exc:
                raise SifError(f"Time Dependent: invalid Newmark beta ({exc})") from exc
            s["Timestepping Method"] = "Newmark"
            s["Newmark Beta"] = beta
        else:
            # second order in time: Elmer's Bossak scheme (its default for such systems, alpha = -0.05)
            s["Timestepping Method"] = "Bossak"
    elif ctx.step.kind == "study.freq":
        # time harmonic, (K + i w C - w^2 M) u = F with the loads as amplitudes, solved as a complex system:
        # Elmer writes the real part as "displacement" and the imaginary part as "displacement im".  Stresses
        # are not computed (Elmer would give those of the real part only).  Near a resonance the system is
        # indefinite, so it is solved directly.
        for k in [k for k in s if k.startswith("Linear System") or k.startswith("BiCGstabl")]:
            del s[k]
        s.update({"Harmonic Analysis": True, "Calculate Stresses": False, **linsys("direct", "UMFPack")})
        # Elmer 9 renumbers the harmonic system for bandwidth but writes the complex result through the original
        # numbering: the components of some nodes come out swapped.  Without renumbering they do not.
        s["Optimize Bandwidth"] = False
    return [s]


def _solid_plots(ph, sdim, study):
    kind = "volume" if sdim == 3 else "surface"
    if study == "eigen":
        return [{"label": "Mode Shape (solid)", "type": kind, "expr": "disp",
                 "cmap": "RainbowLight", "deform": True, "dims": sdim}]
    if study == "freq":
        return [{"label": "Displacement Amplitude (solid)", "type": kind, "expr": "solid.dispAmp",
                 "cmap": "RainbowLight", "deform": True, "dims": sdim}]
    return [{"label": "Stress (solid)", "type": kind, "expr": "mises",
             "cmap": "RainbowLight", "deform": True, "dims": sdim}]


define_physics(PhysicsDef(
    "solid", "Solid Mechanics", "physics_solid", "Structural Mechanics",
    studies=("stationary", "time", "eigen", "freq"),
    depvars={"u": ("Displacement 1", "Displacement field, x component", "m"),
             "v": ("Displacement 2", "Displacement field, y component", "m"),
             "w": ("Displacement 3", "Displacement field, z component", "m")},
    defaults=[("solid.lemm", "domain"), ("solid.init", "domain"), ("solid.free", "boundary")],
    domain=["solid.lemm", "solid.damp", "solid.bodyload", "solid.gravity", "solid.rotframe", "solid.init",
            "solid.initvel"],
    boundary=["solid.fixed", "solid.disp", "solid.roller", "solid.symmetry", "solid.bload", "solid.spring",
              "solid.binitvel", "solid.free"],
    mat_props=["E", "nu", "rho"], solvers=_solid_solvers, plots=_solid_plots,
    description="Linear elastic stress analysis: stationary, transient (Bossak), eigenfrequencies and frequency "
                "response with Rayleigh damping. Elmer StressSolver.",
    equation=r"$-\nabla\cdot\mathbf{S} = \mathbf{F}_V,\quad \mathbf{S}=\mathbf{C}:\boldsymbol{\epsilon}(\mathbf{u})$"),
    extra_props=[Prop("plane", "2D approximation:", "choice", "strain",
                      choices=[("strain", "Plane strain"), ("stress", "Plane stress")], section="2D Approximation",
                      visible=lambda p: p.get("__sdim", 3) == 2 and not p.get("__axi", False)),
                 Prop("nlgeom", "Include geometric nonlinearity", "bool", False, section="Geometric Nonlinearity",
                      tip="Finite deformation (Green-Lagrange strain, Saint Venant-Kirchhoff material) in Stationary "
                          "steps, solved by Newton iteration. Pressure loads follow the deformed surface. Ramp the "
                          "loads with a parameter and a Parametric Sweep for large deformations")])


# =========================================================================== Plate (Reissner-Mindlin, Elmer Smitc)
# The 2D geometry is the midsurface.  The unknowns are the deflection w normal to it and the two rotations of the
# normal, which Elmer keeps as the three components of "Deflection".  Smitc reads Thickness, Youngs Modulus,
# Poisson Ratio and Density from the material and Pressure from the body force (Smitc.F90), and has elements
# for linear triangles and quadrilaterals only.
def _plate_lemm(n, ctx, d):
    return {"Youngs Modulus": ctx.matval(n, "E", d), "Poisson Ratio": ctx.matval(n, "nu", d),
            "Density": ctx.matval(n, "rho", d), "Thickness": ctx.value(n.get("h", "1[mm]"))}


feature("plate.lemm", "Linear Elastic Material", "lemm", "feature_domain", "domain", "material", _plate_lemm,
        default=True,
        props=[Prop("h", "Thickness:", default="1[mm]", unit="m", section="Thickness", symbol="h"),
               *matprop_props(["E", "nu", "rho"], "Linear Elastic Material")],
        equation=r"$D\,\nabla^4 w = q,\quad D=\frac{E h^3}{12(1-\nu^2)}$")
feature("plate.load", "Face Load", "fl", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {"Pressure": ctx.value(n.get("q", "0"))},
        props=[Prop("q", "Load per unit area:", default="0", unit="N/m^2", section="Force", symbol="q",
                    tip="Positive in the direction of positive deflection")],
        equation=r"$q$")
feature("plate.free", "Free", "free", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$M_n = 0,\quad Q_n = 0$")
feature("plate.clamped", "Fixed Constraint", "fix", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Deflection 1": 0.0, "Deflection 2": 0.0, "Deflection 3": 0.0},
        equation=r"$w = 0,\quad \boldsymbol{\theta} = \mathbf{0}$",
        description="Clamped edge: no deflection and no rotation of the normal.")
feature("plate.simple", "Simply Supported", "ss", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Deflection 1": 0.0},
        equation=r"$w = 0,\quad M_n = 0$",
        description="No deflection; the edge is free to rotate (soft simple support).")


def _plate_disp(n, ctx, d=None):
    return {f"Deflection {i}": ctx.value(n.get(f"{c}0", "0"))
            for i, c in ((1, "w"), (2, "thx"), (3, "thy")) if n.get(f"on{c}", c == "w")}


feature("plate.disp", "Prescribed Deflection/Rotation", "disp", "feature_boundary", "boundary", "bc", _plate_disp,
        props=[p for c, title, sym, unit, on in (("w", "Prescribed deflection", "w0:", "m", True),
                                                 ("thx", "Prescribed rotation, x", "θx0:", "rad", False),
                                                 ("thy", "Prescribed rotation, y", "θy0:", "rad", False))
               for p in (Prop(f"on{c}", title, "bool", on, section="Prescribed Deflection/Rotation"),
                         Prop(f"{c}0", sym, default="0", unit=unit, section="Prescribed Deflection/Rotation",
                              visible=(lambda cc, dflt: (lambda p: p.get(f"on{cc}", dflt)))(c, on)))],
        equation=r"$w = w_0,\quad \theta_x = \theta_{x0},\quad \theta_y = \theta_{y0}$",
        description="θx and θy are the slopes of the deflection that the normal follows: θx = ∂w/∂x and "
                    "θy = ∂w/∂y in a thin plate.")


def _plate_solvers(ph, ctx):
    from .meshing import physics_order
    mesh = next((c for c in ctx.model.component.children if c.kind == "mesh"), None)
    order = mesh.get("order", "auto") if mesh is not None else "auto"
    if (physics_order(ctx.model) if order == "auto" else int(order)) != 1:
        raise ValueError(f"{ph.label}: Elmer's plate elements are linear; set the element order of the mesh to "
                         "Linear (or Automatic)")
    s = {"Equation": "Plate Equation", "Procedure": ("Smitc", "SmitcSolver"), "Variable": "-dofs 3 Deflection"}
    # linear, unless a setting depends on the deflection (a load -k*wp, say): SmitcSolver then repeats the solve
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 30))))
    return [s]


def _plate_plots(ph, sdim, study):
    label = "Mode Shape (plate)" if study == "eigen" else "Deflection (plate)"
    return [{"label": label, "type": "surface", "expr": "plate.w", "cmap": "RainbowLight", "dims": sdim}]


define_physics(PhysicsDef(
    "plate", "Plate", "physics_solid", "Structural Mechanics",
    dims=("2D",), studies=("stationary", "eigen"), order="1", orders=("1",),
    # "w" is taken by the z displacement of Solid Mechanics
    depvars={"wp": ("Deflection 1", "Deflection", "m"),
             "thx": ("Deflection 2", "Rotation of the normal, x", "rad"),
             "thy": ("Deflection 3", "Rotation of the normal, y", "rad")},
    defaults=[("plate.lemm", "domain"), ("plate.free", "boundary")],
    domain=["plate.lemm", "plate.load"],
    boundary=["plate.clamped", "plate.simple", "plate.disp", "plate.free"],
    mat_props=["E", "nu", "rho"], solvers=_plate_solvers, plots=_plate_plots,
    description="Bending of a flat plate under loads normal to it (Reissner-Mindlin, thin and moderately thick): "
                "stationary and eigenfrequencies. The 2D geometry is the midsurface. Elmer SmitcSolver.",
    equation=r"$D\,\nabla^4 w = q,\quad D=\frac{E h^3}{12(1-\nu^2)}$"))


# =========================================================================== Electrostatics
feature("es.ccm", "Charge Conservation", "ccm", "feature_domain", "domain", "material",
        lambda n, ctx, d: {"Relative Permittivity": ctx.matval(n, "epsr", d)}, default=True,
        props=matprop_props(["epsr"], "Constitutive Relation D-E"),
        equation=r"$\nabla\cdot\mathbf{D} = \rho_V,\quad \mathbf{E}=-\nabla V,\quad \mathbf{D}=\varepsilon_0\varepsilon_r\mathbf{E}$")
feature("es.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {"Potential": ctx.value(n.get("V0"))}, default=True,
        props=[Prop("V0", "Electric potential:", default="0", unit="V", section="Initial Values", symbol="V")])
feature("es.zc", "Zero Charge", "zc", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$\mathbf{n}\cdot\mathbf{D} = 0$")
feature("es.terminal", "Capacitance Body (terminal)", "trm", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Potential": ctx.value(n.get("V0")), "Capacitance Body": int(n.get("Capacitance Body", 1))},
        props=[Prop("V0", "Electric potential:", default="1[V]", unit="V", section="Capacitance Body", symbol="V₀"),
               Prop("Capacitance Body", "Capacitance body number:", default=1, unit="", section="Capacitance Body", symbol="n")],
        equation=r"$V = V_0,\quad Q_i = \int_{\Gamma_i} \mathbf{n}\cdot\mathbf{D}\,d\Gamma,\quad C_{ij}=Q_i/V_j$")
def _es_infinity(n, ctx, d=None):
    """Elmer's 'Electric Infinity BC' (StatElecSolve.F90, StatElecBoundary) is a Robin condition built on the position
    vector r from the ORIGIN: -eps dV/dn = eps V (r.n) / r^2, which a field V ~ 1/r of sources at the origin satisfies
    exactly.  It stands in for infinity only on a sphere centred on the origin that encloses the sources near it; say
    so when the selected boundary is clearly not that."""
    bbs = [ctx.geo.bbox_of["boundary"][b] for b in (n.selection.resolve(ctx.geo.numbers["boundary"]) if n.selection else [])
           if b in ctx.geo.bbox_of["boundary"]]
    if bbs:
        lo = [min(bb[i] for bb in bbs) for i in range(ctx.sdim)]
        hi = [max(bb[i + 3] for bb in bbs) for i in range(ctx.sdim)]
        half = [(h - l) / 2 for l, h in zip(lo, hi)]
        size = max(half) or 1.0
        off = [(h + l) / 2 for l, h in zip(lo, hi)]
        if max(abs(o) for o in off) > 0.02 * size or (max(half) - min(half)) > 0.02 * size:
            msg = (f"{n.label}: Elmer's Electric Infinity BC takes the distance r from the origin and assumes the "
                   "boundary is a sphere centred on the origin, with the sources near it; this boundary is "
                   f"{'not centred on the origin' if max(abs(o) for o in off) > 0.02 * size else 'not a sphere'} "
                   "(bounding box), so the condition is only approximate there")
            if msg not in ctx.warnings:
                ctx.warnings.append(msg)
    return {"Electric Infinity BC": True}


feature("es.infinity", "Electric Infinity BC", "inf", "feature_boundary", "boundary", "bc", _es_infinity,
        equation=r"$-\varepsilon\,\partial V/\partial n = \varepsilon\,V\,(\mathbf{r}\cdot\mathbf{n})/r^2$",
        description="Open boundary for a field that falls off as 1/r. Elmer writes the Robin condition above with r the "
                    "position vector measured from the origin of the coordinate system. It holds exactly for the "
                    "1/r (monopole) part of the field of sources at the origin, on a sphere centred on the origin; "
                    "dipole and higher terms, a boundary that is not a sphere centred on the origin, and sources "
                    "far from the origin make it an approximation. It is not an infinite element and it is not the "
                    "zero-flux condition on D.")
feature("es.ground", "Ground", "gnd", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Potential": 0.0}, equation=r"$V = 0$")
feature("es.pot", "Electric Potential", "pot", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Potential": ctx.value(n.get("V0"))},
        props=[Prop("V0", "Electric potential:", default="1[V]", unit="V", section="Electric Potential", symbol="V₀")],
        equation=r"$V = V_0$")
feature("es.scd", "Surface Charge Density", "scd", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Surface Charge Density": ctx.value(n.get("rs"))},
        props=[Prop("rs", "Surface charge density:", default="0", unit="C/m^2", section="Surface Charge Density", symbol="ρₛ")],
        equation=r"$-\mathbf{n}\cdot(\mathbf{D}_1-\mathbf{D}_2) = \rho_s$")
feature("es.scharge", "Space Charge Density", "scd", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {"Charge Density": ctx.value(n.get("rv"))},
        props=[Prop("rv", "Space charge density:", default="0", unit="C/m^3", section="Space Charge Density", symbol="ρ_V")],
        equation=r"$\nabla\cdot\mathbf{D} = \rho_V$")


# How StatElecSolver and StatCurrentSolver make nodal fields from the field in the elements.  Elmer's devel branch
# (StatElecSolver since 08dd9686b, 2026-09-16) weights each element's value at a node with the integral of the node's
# shape function.  That is zero at the corners of a 6-node triangle and negative at those of a 10-node tetrahedron, so
# with quadratic elements the corner values were round-off divided by round-off (issue #49).  Equal weights are right
# for every element, and the releases know the keyword too.
NODAL_AVERAGE = {"Constant Weights": True}


def _es_solvers(ph, ctx):
    s = {"Equation": "Electrostatics", "Procedure": ("StatElecSolve", "StatElecSolver"), "Variable": "Potential",
         "Calculate Electric Field": True, "Calculate Electric Flux": True, "Calculate Electric Energy": True,
         **NODAL_AVERAGE}
    # capacitance matrix: triggered by any es.terminal (Capacitance Body) boundary feature
    terminals = [f for f in ph.children if f.kind == "es.terminal" and f.enabled]
    if terminals:
        s["Calculate Capacitance Matrix"] = True
        s["Capacitance Matrix Filename"] = "cmatrix.dat"
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    return [s]


define_physics(PhysicsDef(
    "es", "Electrostatics", "physics_es", "AC/DC", "Electric Fields and Currents",
    depvars={"V": ("Potential", "Electric potential", "V")},
    defaults=[("es.ccm", "domain"), ("es.init", "domain"), ("es.zc", "boundary")],
    domain=["es.ccm", "es.scharge", "es.init"],
    boundary=["es.ground", "es.pot", "es.scd", "es.zc", "es.terminal", "es.infinity"],
    mat_props=["epsr"], solvers=_es_solvers, conflicts=("ec",),
    plots=lambda ph, sd, st: [
        {"label": "Electric Potential (es)", "type": "multislice" if sd == 3 else "surface", "expr": "V", "cmap": "RainbowLight", "dims": sd},
        {"label": "Electric Field Norm (es)", "type": "multislice" if sd == 3 else "surface", "expr": "normE", "cmap": "RainbowLight", "dims": sd}],
    description="Electric field and potential in dielectrics. Elmer StatElecSolver.",
    equation=r"$-\nabla\cdot(\varepsilon_0\varepsilon_r\nabla V) = \rho_V$"))


# =========================================================================== Electric Currents
feature("ec.cc", "Current Conservation", "cucn", "feature_domain", "domain", "material",
        lambda n, ctx, d: {"Electric Conductivity": ctx.matval(n, "sigma", d)}, default=True,
        props=matprop_props(["sigma"], "Conduction Current"),
        equation=r"$\nabla\cdot\mathbf{J} = Q_{j,v},\quad \mathbf{J}=\sigma\mathbf{E},\quad \mathbf{E}=-\nabla V$")
feature("ec.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {"Potential": ctx.value(n.get("V0"))}, default=True,
        props=[Prop("V0", "Electric potential:", default="0", unit="V", section="Initial Values", symbol="V")])
feature("ec.ins", "Electric Insulation", "ei", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$\mathbf{n}\cdot\mathbf{J} = 0$")
feature("ec.ground", "Ground", "gnd", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Potential": 0.0}, equation=r"$V = 0$")
feature("ec.pot", "Electric Potential", "pot", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Potential": ctx.value(n.get("V0"))},
        props=[Prop("V0", "Electric potential:", default="1[V]", unit="V", section="Electric Potential", symbol="V₀")],
        equation=r"$V = V_0$")
feature("ec.ncd", "Normal Current Density", "ncd", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Current Density": ctx.value(n.get("Jn"))},
        props=[Prop("Jn", "Inward current density:", default="0", unit="A/m^2", section="Normal Current Density", symbol="Jₙ")],
        equation=r"$-\mathbf{n}\cdot\mathbf{J} = J_n$")


def _ec_solvers(ph, ctx):
    s = {"Equation": "Static Current", "Procedure": ("StatCurrentSolve", "StatCurrentSolver"), "Variable": "Potential",
         "Variable DOFs": 1, "Calculate Volume Current": True, "Calculate Joule Heating": True, **NODAL_AVERAGE}
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    return [s]


define_physics(PhysicsDef(
    "ec", "Electric Currents", "physics_ec", "AC/DC", "Electric Fields and Currents",
    depvars={"V": ("Potential", "Electric potential", "V")},
    defaults=[("ec.cc", "domain"), ("ec.init", "domain"), ("ec.ins", "boundary")],
    domain=["ec.cc", "ec.init"], boundary=["ec.ground", "ec.pot", "ec.ncd", "ec.ins"],
    mat_props=["sigma"], solvers=_ec_solvers, conflicts=("es",),
    plots=lambda ph, sd, st: [
        {"label": "Electric Potential (ec)", "type": "multislice" if sd == 3 else "surface", "expr": "V", "cmap": "RainbowLight", "dims": sd}],
    description="Stationary electric currents in conductors. Elmer StatCurrentSolver.",
    equation=r"$-\nabla\cdot(\sigma\nabla V) = Q_{j,v}$"))


# =========================================================================== Current Distribution (electrochemistry)
# Electrolyte potential phil in the electrolyte, sigma_l * laplace(phil) = -Q.  Ionic current il = -sigma_l grad phil.
# At an Electrode Surface the local current density i_loc(eta), eta = phis_ext - Eeq - phil, ENTERS the electrolyte
# (anodic positive), i.e. -n.il = i_loc.  Kinetics other than primary are written as a Robin condition in Newton
# form, -n.il = h (phil_ext - phil) with h = di/deta and phil_ext = phil + i/h, which Elmer can only express through
# HeatSolve (Heat Transfer Coefficient / External Temperature) or ModelPDE (Robin Coefficient / External Field).
F_CONST, R_CONST = 96485.33212, 8.314462618

CD_KINETICS = [("primary", "Primary condition (thermodynamic equilibrium)"), ("bv", "Butler-Volmer"),
               ("linear", "Linearized Butler-Volmer"), ("tafel_a", "Anodic Tafel equation"),
               ("tafel_c", "Cathodic Tafel equation"), ("lim", "Butler-Volmer with limiting current"),
               ("bv_conc", "Concentration dependent kinetics"), ("expr", "User defined i(eta)")]

CD_ER_KINETICS = [c for c in CD_KINETICS if c[0] != "primary"]


def cd_kinetics(n):
    """(i(eta), di/deta) expressions of an Electrode Surface or Electrode Reaction in `eta` (strings)."""
    k = n.get("kin", "bv")
    i0, aa, ac = f"({n.get('i0', '1[A/m^2]')})", f"({n.get('aa', '0.5')})", f"({n.get('ac', '0.5')})"
    f = f"({F_CONST!r}/({R_CONST!r}*({n.get('T', '298.15[K]')})))"
    ea, ec = f"exp({aa}*{f}*eta)", f"exp(-{ac}*{f}*eta)"
    if k == "bv":
        return f"{i0}*({ea}-{ec})", f"{i0}*({aa}*{f}*{ea}+{ac}*{f}*{ec})"
    if k == "bv_conc":
        co, cr = f"({n.get('CO', '1')})", f"({n.get('CR', '1')})"
        return f"{i0}*({co}*{ea}-{cr}*{ec})", f"{i0}*({co}*{aa}*{f}*{ea}+{cr}*{ac}*{f}*{ec})"
    if k == "linear":
        return f"{i0}*({aa}+{ac})*{f}*eta", f"{i0}*({aa}+{ac})*{f}"
    if k == "tafel_a":
        A = f"({n.get('Aa', '0.118[V]')})"
        return f"{i0}*10^(eta/{A})", f"{i0}*10^(eta/{A})*2.302585092994046/{A}"
    if k == "tafel_c":
        A = f"({n.get('Ac', '0.118[V]')})"
        return f"-{i0}*10^(-eta/{A})", f"{i0}*10^(-eta/{A})*2.302585092994046/{A}"
    if k == "lim":
        il = f"({n.get('ilim', '100[A/m^2]')})"
        ia, ic = f"({i0}*{ea})", f"({i0}*{ec})"
        return (f"{ia}/(1+{ia}/{il})-{ic}/(1+{ic}/{il})",
                f"{aa}*{f}*{ia}/(1+{ia}/{il})^2+{ac}*{f}*{ic}/(1+{ic}/{il})^2")
    if k == "expr":
        e = f"({n.get('iexpr', 'i0_user*eta')})"
        d = "1e-4"           # central difference for the Newton slope; |slope| keeps the Robin coefficient positive
        return e, f"(abs(({sub_eta(e, f'(eta+{d})')})-({sub_eta(e, f'(eta-{d})')}))/(2*{d})+1e-12)"
    return "0", "0"


def cd_er_children(es_node):
    """Enabled competing Electrode Reaction (cd.er) subnodes of an Electrode Surface."""
    return [c for c in es_node.children if c.kind == "cd.er" and c.enabled]


def cd_es_total_kinetics(n):
    """Total (i_tot(eta0), di_tot/deta0) of an Electrode Surface and its enabled cd.er subnodes, expressed in
    the primary reaction's overpotential `eta` = phis - Eeq_0 - phil."""
    i0_expr, di0_expr = cd_kinetics(n)
    subs = cd_er_children(n)
    if not subs:
        return i0_expr, di0_expr
    eeq0 = f"({n.get('Eeq', '0[V]')})"
    is_list, dis_list = [f"({i0_expr})"], [f"({di0_expr})"]
    for r in subs:
        ir, dir_ = cd_kinetics(r)
        shift = f"(eta-({r.get('Eeq', '0[V]')})+({eeq0}))"
        is_list.append(f"({sub_eta(ir, shift)})")
        dis_list.append(f"({sub_eta(dir_, shift)})")
    return "(" + "+".join(is_list) + ")", "(" + "+".join(dis_list) + ")"


_ETA = re.compile(r"\beta\b")


def sub_eta(expr: str, by: str) -> str:
    """Substitute the overpotential symbol `eta` (a whole word: `beta`, `theta` stay)."""
    return _ETA.sub(lambda _m: by, expr)


def cd_phis(n):
    """The electrode's potential: the given one, or under current / average-current-density control the parameter
    phis_<tag> that the study adjusts until the electrode carries the requested current."""
    return f"phis_{n.tag}" if n.get("control", "potential") in ("current", "avg_current") else n.get("phis", "0[V]")


def cd_eta(n):
    return f"(({cd_phis(n)})-({n.get('Eeq', '0[V]')})-phil)"


def _cd_has_electrode(ph) -> bool:
    """True when the Current Distribution interface has an enabled solid-phase Electrode domain."""
    return ph is not None and any(f.enabled and f.kind == "cd.electrode" for f in ph.children)


def _cd_elec_backend(ph) -> str:
    """Elmer solver backend for the solid-phase Electrode potential `phis`: ModelPDE (Newton-Robin on internal
    interfaces) when `phil` uses HeatSolve, else StatCurrentSolve (Neumann flux) when `phil` uses ModelPDE."""
    return "statcurrent" if _cd_backend(ph) == "modelpde" else "modelpde"


def _cd_electrode_domains(ph, ctx) -> set[int]:
    """Domain numbers claimed by enabled solid-phase Electrode features of *ph*."""
    from .sif import _entities
    pdoms = set(_entities(ctx, ph, "domain"))
    out: set[int] = set()
    for f in ph.children:
        if f.enabled and f.kind == "cd.electrode":
            out.update(_entities(ctx, f, "domain", pdoms))
    return out


def _cd_backend(ph, ctx=None):
    b = ph.get("backend", "auto")
    if b != "auto":
        return b
    robin = any(f.enabled and f.kind in ("cd.es", "cd.ies") and (
        f.get("kin", "bv") != "primary" or bool(f.get("film_on")) or bool(cd_er_children(f))
    ) for f in ph.children)
    if ph.get("dist", "secondary") == "primary":
        robin = any(f.enabled and f.kind in ("cd.es", "cd.ies") and bool(f.get("film_on")) for f in ph.children)
    if _cd_has_electrode(ph):
        robin = True
    if not robin:
        return "statcurrent"
    comp = ph.ancestor("component")
    ht_on = any(c.enabled and c.kind == "physics.ht" for c in (comp.children if comp else []))
    return "modelpde" if ht_on else "heat"


def _cd_cond_key(ph):
    return {"statcurrent": "Electric Conductivity", "heat": "Heat Conductivity",
            "modelpde": "Diffusion Coefficient"}[_cd_backend(ph)]


def _cd_elyte(n, ctx, d):
    ph = n.parent
    if d in _cd_electrode_domains(ph, ctx):
        return {}
    out = {_cd_cond_key(ph): ctx.matval(n, "sigma", d)}
    if _cd_backend(ph) == "heat":
        out.update({"Density": 1.0, "Heat Capacity": 1.0})
    return out


def _cd_electrode(n, ctx, d):
    ph = n.parent
    key = "Electric Conductivity" if _cd_elec_backend(ph) == "statcurrent" else "Diffusion Coefficient"
    return {key: ctx.matval(n, "sigma", d)}


def _cd_init(n, ctx, d):
    ph = n.parent
    if d in _cd_electrode_domains(ph, ctx):
        return {"phis": ctx.value(n.get("phis0", "0"))}
    return {"phil": ctx.value(n.get("phil0", "0"))}


def _cd_eq(n, ctx, d):
    # No "Convection" keyword at all: HeatSolve's default is no convection, and recent Elmer builds switch
    # HeatSolve to bubble-enriched linear elements whenever any Equation names Convection (even "None"),
    # which is singular on the quadratic meshes used here.  The heat backend is only chosen without a Heat
    # Transfer interface, so no other feature writes Convection into this equation.
    return {}


feature("cd.elyte", "Electrolyte", "ice", "feature_domain", "domain", "material", _cd_elyte, default=True,
        props=matprop_props(["sigma"], "Electrolyte Charge Conservation"),
        equation=r"$\nabla\cdot\mathbf{i}_l = Q_l,\quad \mathbf{i}_l = -\sigma_l\nabla\phi_l$")
FEATURES["cd.elyte.eq"] = Feature("cd.elyte", "equation", _cd_eq)
feature("cd.electrode", "Electrode", "el", "feature_domain", "domain", "material", _cd_electrode,
        props=matprop_props(["sigma"], "Electrode Charge Conservation"),
        description="Solid-phase conducting electrode domain (workpiece or counter electrode): solves for the "
                    "electrode potential phi_s with ohmic drop inside the metal.",
        equation=r"$\nabla\cdot\mathbf{i}_s = 0,\quad \mathbf{i}_s = -\sigma_s\nabla\phi_s$")
feature("cd.init", "Initial Values", "init", "initial_values", "domain", "ic",
        _cd_init, default=True,
        props=[Prop("phil0", "Electrolyte potential:", default="0", unit="V", section="Initial Values", symbol="φ_l"),
               Prop("phis0", "Electric potential (electrode domain):", default="0", unit="V", section="Initial Values",
                    symbol="φ_s")])


def _cd_source(n, ctx, d):
    key = {"statcurrent": "Current Source", "heat": "Heat Source", "modelpde": "Field Source"}[_cd_backend(n.parent)]
    return {key: ctx.value(n.get("Ql", "0"))}      # HeatSolve scales the source by Density = 1


feature("cd.source", "Current Source", "src", "feature_domain", "domain", "bodyforce", _cd_source,
        props=[Prop("Ql", "Current source:", default="0", unit="A/m^3", section="Current Source", symbol="Q_l")],
        equation=r"$\nabla\cdot\mathbf{i}_l = Q_l$")
feature("cd.ins", "Insulation", "ins", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$-\mathbf{n}\cdot\mathbf{i}_l = 0$")
feature("cd.sym", "Symmetry", "sym", "feature_boundary", "boundary", "bc", None,
        equation=r"$-\mathbf{n}\cdot\mathbf{i}_l = 0$")
feature("cd.pot", "Electrolyte Potential", "pot", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"phil": ctx.value(n.get("phil0", "0"))},
        props=[Prop("phil0", "Electrolyte potential:", default="0[V]", unit="V", section="Electrolyte Potential", symbol="φ_l,bnd")],
        equation=r"$\phi_l = \phi_{l,bnd}$")


def _cd_ncd(n, ctx, d=None):
    key = {"statcurrent": "Current Density", "heat": "Heat Flux", "modelpde": "Field Flux"}[_cd_backend(n.parent)]
    out = {key: ctx.value(n.get("in", "0"))}
    if key == "Current Density":
        out["Current Density BC"] = True
    return out


feature("cd.ncd", "Electrolyte Current Density", "ecd", "feature_boundary", "boundary", "bc", _cd_ncd,
        props=[Prop("in", "Inward electrolyte current density:", default="0[A/m^2]", unit="A/m^2",
                    section="Electrolyte Current Density", symbol="i_n")],
        equation=r"$-\mathbf{n}\cdot\mathbf{i}_l = i_n$")


def _cd_es(n, ctx, d=None):
    from . import units
    ph = n.parent
    back = _cd_backend(ph)
    kin = "primary" if ph.get("dist", "secondary") == "primary" else n.get("kin", "bv")
    subs = [] if kin == "primary" else cd_er_children(n)
    film_on = bool(n.get("film_on"))
    rfilm = str(n.get("Rfilm", "0[ohm*m^2]") or "0").strip()
    if film_on:
        try:
            if float(complex(units.evaluate(rfilm, ctx.params)).real) <= 0:
                film_on = False
        except Exception:
            pass
    if kin == "primary" and not film_on:
        return {"phil": ctx.value(f"({cd_phis(n)})-({n.get('Eeq', '0[V]')})")}
    if back == "statcurrent":
        from .sif import SifError
        raise SifError(f"{n.label}: electrode kinetics or film resistance need the HeatSolve or ModelPDE back end")
    keys = ("Heat Transfer Coefficient", "External Temperature") if back == "heat" else ("Robin Coefficient", "External Field")
    if kin == "primary" and film_on:
        return {keys[0]: ctx.value(f"1/({rfilm})"), keys[1]: ctx.value(f"({cd_phis(n)})-({n.get('Eeq', '0[V]')})")}
    i, di = cd_es_total_kinetics(n)
    eta = cd_eta(n)
    if kin == "linear" and not subs:
        h0 = sub_eta(di, eta)
        h = f"(({h0})/(1+({rfilm})*({h0})))" if film_on else h0
        ext = f"({cd_phis(n)})-({n.get('Eeq', '0[V]')})"
        return {keys[0]: ctx.value(h), keys[1]: ctx.value(ext)}
    if film_on:
        fn_name = f"_rfilm_{n.tag}"
        g_expr = ctx.matc_expr(ctx._expand(i))
        extra_syms = [s for s in sorted(units.free_symbols(sub_eta(g_expr, "__u__")))
                      if s not in ctx.params and s not in units.CONSTANTS and s != "__u__" and s in ctx.fields]
        fmap = {"__u__": "__u__"}
        arg_names = ["_eta", "_Rf"]
        for idx, sym in enumerate(extra_syms):
            aname = f"_a{idx}"
            fmap[sym] = aname
            arg_names.append(aname)
        _vars_g, matc_g = units.to_matc(sub_eta(g_expr, "__u__"), ctx.params, fmap,
                                         extra_funcs=ctx.extra_matc_funcs or None)
        if len(_vars_g) == 1:
            matc_g_sub = re.sub(r"\btx\b", _vars_g[0], matc_g)
        else:
            matc_g_sub = re.sub(r"\btx\((\d+)\)", lambda m: _vars_g[int(m.group(1))], matc_g)
        matc_g_sub = matc_g_sub.replace("__u__", "_u")
        args_sig = ", ".join(arg_names)
        matc_fn = (
            f"$ function {fn_name}({args_sig}) {{ "
            f"_lo = _eta - 0.1; _hi = _eta + 0.1; _st = 0.2; _j = 0; "
            f"_u = _lo; _flo = _lo + _Rf*({matc_g_sub}) - _eta; "
            f"while ((_flo > 0) * (_j < 12)) {{ _lo = _lo - _st; _st = _st * 2; _u = _lo; _flo = _lo + _Rf*({matc_g_sub}) - _eta; _j = _j + 1; }}; "
            f"_st = 0.2; _j = 0; _u = _hi; _fhi = _hi + _Rf*({matc_g_sub}) - _eta; "
            f"while ((_fhi < 0) * (_j < 12)) {{ _hi = _hi + _st; _st = _st * 2; _u = _hi; _fhi = _hi + _Rf*({matc_g_sub}) - _eta; _j = _j + 1; }}; "
            f"_k = 0; while (_k < 50) {{ _u = 0.5*(_lo + _hi); _fm = _u + _Rf*({matc_g_sub}) - _eta; "
            f"if (_fm > 0) {{ _hi = _u; }} else {{ _lo = _u; }}; _k = _k + 1; }}; "
            f"_{fn_name} = 0.5*(_lo + _hi); }}"
        )
        ctx.add_matc_def(fn_name, matc_fn)
        call_args = ", ".join([eta, f"({rfilm})"] + extra_syms)
        u_eff = f"{fn_name}({call_args})"
        gp = sub_eta(di, u_eff)
        h = f"(({gp})/(1+({rfilm})*({gp})))"
        i_tot = f"((({eta})-({u_eff}))/({rfilm}))"
        ext = f"phil+({i_tot})/({h})"
        return {keys[0]: ctx.value(h), keys[1]: ctx.value(ext)}
    h = sub_eta(di, eta)
    ext = f"phil+({sub_eta(i, eta)})/({h})"
    return {keys[0]: ctx.value(h), keys[1]: ctx.value(ext)}


feature("cd.es", "Electrode Surface", "es", "feature_boundary", "boundary", "bc", _cd_es,
        props=[Prop("control", "Electrode phase potential condition:", "choice", "potential",
                    choices=[("potential", "Electric potential"), ("current", "Total current"),
                             ("avg_current", "Average current density")],
                    section="Electrode Phase Potential Condition",
                    tip="Total current or Average current density: the study adjusts the electrode's potential until "
                        "the current entering the electrolyte matches the set value (stationary and deforming-electrode "
                        "time-dependent studies)"),
               Prop("phis", "Electric potential (of the electrode):", default="0[V]", unit="V", section="Electrode Phase Potential Condition",
                    symbol="φ_s,ext", tip="Sweep it with a parameter for a polarization curve; under current control, "
                                          "the first guess"),
               Prop("Iset", "Total current:", default="0[A]", unit="A", section="Electrode Phase Potential Condition",
                    symbol="I_s", visible=lambda p: p.get("control") == "current",
                    tip="Into the electrolyte (anodic positive); per metre of depth in 2D, the full revolution in "
                        "2D axisymmetry, like the result cd.<tag>.Itot"),
               Prop("iavg", "Average current density:", default="100[A/m^2]", unit="A/m^2",
                    section="Electrode Phase Potential Condition", symbol="i_l,avg",
                    visible=lambda p: p.get("control") == "avg_current",
                    tip="Average inward normal current density over the electrode (anodic positive); total current "
                        "equals i_l,avg times the current electrode area"),
               Prop("kin", "Kinetics expression type:", "choice", "bv", choices=CD_KINETICS, section="Electrode Kinetics"),
               Prop("Eeq", "Equilibrium potential:", default="0[V]", unit="V", section="Equilibrium Potential", symbol="E_eq"),
               Prop("i0", "Exchange current density:", default="1[A/m^2]", unit="A/m^2", section="Electrode Kinetics", symbol="i₀",
                    visible=lambda p: p.get("kin", "bv") not in ("primary", "expr")),
               Prop("aa", "Anodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics", symbol="α_a",
                    visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("ac", "Cathodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics", symbol="α_c",
                    visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("CO", "Dimensionless anodic concentration (C_O):", default="1", unit="1", section="Electrode Kinetics",
                    symbol="C_O", visible=lambda p: p.get("kin") == "bv_conc",
                    tip="Dimensionless oxidizable species concentration multiplying the anodic term, e.g. c/c_ref"),
               Prop("CR", "Dimensionless cathodic concentration (C_R):", default="1", unit="1", section="Electrode Kinetics",
                    symbol="C_R", visible=lambda p: p.get("kin") == "bv_conc",
                    tip="Dimensionless reducible species concentration multiplying the cathodic term, e.g. c/c_ref"),
               Prop("Aa", "Anodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics", symbol="A_a",
                    visible=lambda p: p.get("kin") == "tafel_a"),
               Prop("Ac", "Cathodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics", symbol="A_c",
                    visible=lambda p: p.get("kin") == "tafel_c"),
               Prop("ilim", "Limiting current density:", default="100[A/m^2]", unit="A/m^2", section="Electrode Kinetics",
                    symbol="i_lim", visible=lambda p: p.get("kin") == "lim"),
               Prop("iexpr", "Local current density i(eta):", "string", "1[A/m^2]*sinh(eta/0.05[V])", section="Electrode Kinetics",
                    visible=lambda p: p.get("kin") == "expr",
                    tip="Any expression of the overpotential eta (V), parameters and functions, e.g. an Interpolation "
                        "function of tabulated polarization data: pol(eta)"),
               Prop("T", "Temperature:", default="298.15[K]", unit="K", section="Electrode Kinetics", symbol="T",
                    visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("film_on", "Include film resistance", "bool", False, section="Film Resistance",
                    tip="Adds an ohmic potential drop R_film * i_tot across a passive, salt or viscous surface film: "
                        "eta_eff = phis_ext - Eeq - phil - R_film * i_tot"),
               Prop("Rfilm", "Film resistance:", default="1e-4[ohm*m^2]", unit="ohm*m^2", section="Film Resistance",
                    symbol="R_film", visible=lambda p: bool(p.get("film_on")),
                    tip="Specific resistance of the surface film (ohm*m^2, i.e. thickness / film conductivity)"),
               Prop("M", "Molar mass (dissolving metal):", default="55.845[g/mol]", unit="kg/mol", section="Dissolution",
                    symbol="M", tip="Used by the dissolution-rate result variable cd.es<n>.vdis = M i / (n F rho)"),
               Prop("nel", "Number of participating electrons:", default="2", unit="1", section="Dissolution", symbol="n"),
               Prop("rhom", "Metal density:", default="7870[kg/m^3]", unit="kg/m^3", section="Dissolution", symbol="ρ_m"),
               Prop("moving", "Deforming electrode surface (the boundary dissolves or grows)", "bool", False,
                    section="Dissolution",
                    tip="In a Time Dependent study with a Deforming Domain, the electrode recedes along its normal at "
                        "the dissolution velocity M i_loc/(n F rho) (anodic current dissolves, cathodic deposits)"),
               Prop("eff", "Current efficiency of the dissolution:", "string", "1", section="Dissolution", symbol="ε",
                    visible=lambda p: bool(p.get("moving")),
                    tip="Fraction of the current that removes metal; may depend on the local current density iloc "
                        "(A/m^2), e.g. iloc > 10[A/cm^2] for a passivation threshold")],
        description="Electrode reaction at the electrolyte boundary: overpotential eta = phis_ext - Eeq - phil, local current "
                    "density i_loc(eta) entering the electrolyte (anodic positive).",
        equation=r"$-\mathbf{n}\cdot\mathbf{i}_l = i_{loc}(\eta),\quad \eta = \phi_{s,ext}-E_{eq}-\phi_l$",
        children=["cd.er"])

register(NodeType("cd.er", "Electrode Reaction", "er", "feature_boundary",
                  props=[Prop("kin", "Kinetics expression type:", "choice", "tafel_a", choices=CD_ER_KINETICS,
                              section="Electrode Kinetics"),
                         Prop("Eeq", "Equilibrium potential:", default="1.23[V]", unit="V", section="Equilibrium Potential",
                              symbol="E_eq"),
                         Prop("i0", "Exchange current density:", default="1e-3[A/m^2]", unit="A/m^2",
                              section="Electrode Kinetics", symbol="i₀",
                              visible=lambda p: p.get("kin", "tafel_a") != "expr"),
                         Prop("aa", "Anodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics",
                              symbol="α_a", visible=lambda p: p.get("kin", "tafel_a") in ("bv", "bv_conc", "linear", "lim")),
                         Prop("ac", "Cathodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics",
                              symbol="α_c", visible=lambda p: p.get("kin", "tafel_a") in ("bv", "bv_conc", "linear", "lim")),
                         Prop("CO", "Dimensionless anodic concentration (C_O):", default="1", unit="1",
                              section="Electrode Kinetics", symbol="C_O", visible=lambda p: p.get("kin") == "bv_conc"),
                         Prop("CR", "Dimensionless cathodic concentration (C_R):", default="1", unit="1",
                              section="Electrode Kinetics", symbol="C_R", visible=lambda p: p.get("kin") == "bv_conc"),
                         Prop("Aa", "Anodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics",
                              symbol="A_a", visible=lambda p: p.get("kin", "tafel_a") == "tafel_a"),
                         Prop("Ac", "Cathodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics",
                              symbol="A_c", visible=lambda p: p.get("kin") == "tafel_c"),
                         Prop("ilim", "Limiting current density:", default="100[A/m^2]", unit="A/m^2",
                              section="Electrode Kinetics", symbol="i_lim", visible=lambda p: p.get("kin") == "lim"),
                         Prop("iexpr", "Local current density i(eta):", "string", "1[A/m^2]*sinh(eta/0.05[V])",
                              section="Electrode Kinetics", visible=lambda p: p.get("kin") == "expr"),
                         Prop("T", "Temperature:", default="298.15[K]", unit="K", section="Electrode Kinetics",
                              symbol="T", visible=lambda p: p.get("kin", "tafel_a") in ("bv", "bv_conc", "linear", "lim")),
                         Prop("dissolving", "Contributes to metal dissolution / deposition", "bool", False,
                              section="Dissolution",
                              tip="Leave unchecked for side reactions such as oxygen or hydrogen evolution; checked "
                                  "reactions add M i_k / (n F rho) to the electrode dissolution rate"),
                         Prop("M", "Molar mass:", default="55.845[g/mol]", unit="kg/mol", section="Dissolution",
                              symbol="M", visible=lambda p: bool(p.get("dissolving"))),
                         Prop("nel", "Number of participating electrons:", default="2", unit="1", section="Dissolution",
                              symbol="n", visible=lambda p: bool(p.get("dissolving"))),
                         Prop("rhom", "Metal density:", default="7870[kg/m^3]", unit="kg/m^3", section="Dissolution",
                              symbol="ρ_m", visible=lambda p: bool(p.get("dissolving")))],
                  description="Additional competing electrode reaction on the parent Electrode Surface (e.g., oxygen "
                              "evolution alongside metal dissolution). Its current adds to the total boundary current.",
                  equation=r"$i_{tot} = i_0(\eta_0) + \sum_k i_k(\eta_k),\quad \eta_k = \phi_{s,ext} - E_{eq,k} - \phi_l$"))




def cd_ech_active(model) -> bool:
    """True when an Electrochemical Heating multiphysics coupling (mp.ech) is enabled alongside cd and ht."""
    comp = model.component
    if comp is None:
        return False
    mp = comp.child("multiphysics")
    if mp is None or not mp.enabled:
        return False
    has_cd = any(c.kind == "physics.cd" and c.enabled for c in comp.children)
    has_ht = any(c.kind == "physics.ht" and c.enabled for c in comp.children)
    return has_cd and has_ht and any(c.kind == "mp.ech" and c.enabled for c in mp.children)


def cd_es_heat(n) -> str | None:
    """Irreversible activation overpotential boundary heat flux q_s = sum_k i_k(eta_k) * eta_k (W/m^2) on an
    Electrode Surface, or None for a primary (equilibrium) electrode where eta = 0."""
    ph = n.parent
    if ph is None or ph.get("dist", "secondary") == "primary" or n.get("kin", "bv") == "primary":
        return None
    i0, _di0 = cd_kinetics(n)
    eta0 = cd_eta(n)
    terms = [f"(({sub_eta(i0, eta0)})*({eta0}))"]
    for r in cd_er_children(n):
        ir, _dir = cd_kinetics(r)
        etar = f"(({cd_phis(n)})-({r.get('Eeq', '0[V]')})-phil)"
        terms.append(f"(({sub_eta(ir, etar)})*({etar}))")
    return "(" + "+".join(terms) + ")"


def _cd_encd(n, ctx, d=None):
    back = _cd_elec_backend(n.parent)
    if back == "statcurrent":
        return {"Current Density": ctx.value(n.get("in_s", "0")), "Current Density BC": True}
    return {"Field Flux": ctx.value(n.get("in_s", "0"))}


feature("cd.epot", "Electric Potential", "epot", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"phis": ctx.value(n.get("phis0", "0"))},
        props=[Prop("phis0", "Electric potential:", default="0[V]", unit="V", section="Electric Potential",
                    symbol="φ_s,bnd")],
        description="Prescribes the electric potential phi_s on an external boundary of a solid Electrode domain.",
        equation=r"$\phi_s = \phi_{s,bnd}$")
feature("cd.egnd", "Electric Ground", "egnd", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"phis": 0.0},
        description="Grounds an external boundary of a solid Electrode domain (phi_s = 0).",
        equation=r"$\phi_s = 0$")
feature("cd.encd", "Electrode Current Density", "encd", "feature_boundary", "boundary", "bc", _cd_encd,
        props=[Prop("in_s", "Inward electrode current density:", default="0[A/m^2]", unit="A/m^2",
                    section="Electrode Current Density", symbol="i_s,n")],
        description="Prescribes the inward normal current density on an external boundary of a solid Electrode domain.",
        equation=r"$-\mathbf{n}\cdot\mathbf{i}_s = i_{s,n}$")


def _cd_ies(n, ctx, d=None):
    """Internal Electrode Surface between a solid Electrode domain (phis) and Electrolyte domain (phil)."""
    from . import units
    from .sif import SifError
    ph = n.parent
    if not _cd_has_electrode(ph):
        raise SifError(f"{n.label}: Internal Electrode Surface requires an Electrode domain feature")
    back_l = _cd_backend(ph)
    back_s = _cd_elec_backend(ph)
    kin = n.get("kin", "bv")
    subs = cd_er_children(n)
    film_on = bool(n.get("film_on"))
    rfilm = str(n.get("Rfilm", "0[ohm*m^2]") or "0").strip()
    if film_on:
        try:
            if float(complex(units.evaluate(rfilm, ctx.params)).real) <= 0:
                film_on = False
        except Exception:
            pass
    keys_l = ("Heat Transfer Coefficient", "External Temperature") if back_l == "heat" else ("Robin Coefficient", "External Field")
    eta = f"(phis-({n.get('Eeq', '0[V]')})-phil)"
    i, di = cd_es_total_kinetics(n)
    if kin == "linear" and not subs:
        h0 = sub_eta(di, eta)
        h = f"(({h0})/(1+({rfilm})*({h0})))" if film_on else h0
        ext_l = f"(phis-({n.get('Eeq', '0[V]')}))"
        ext_s = f"(phil+({n.get('Eeq', '0[V]')}))"
        out = {keys_l[0]: ctx.value(h), keys_l[1]: ctx.value(ext_l)}
        if back_s == "modelpde":
            out.update({"Robin Coefficient": ctx.value(h), "External Field": ctx.value(ext_s)})
        else:
            out.update({"Current Density": ctx.value(f"-({h})*({eta})"), "Current Density BC": True})
        return out
    if film_on:
        fn_name = f"_rfilm_{n.tag}"
        g_expr = ctx.matc_expr(ctx._expand(i))
        extra_syms = [s for s in sorted(units.free_symbols(sub_eta(g_expr, "__u__")))
                      if s not in ctx.params and s not in units.CONSTANTS and s != "__u__" and s in ctx.fields]
        fmap = {"__u__": "__u__"}
        arg_names = ["_eta", "_Rf"]
        for idx, sym in enumerate(extra_syms):
            aname = f"_a{idx}"
            fmap[sym] = aname
            arg_names.append(aname)
        _vars_g, matc_g = units.to_matc(sub_eta(g_expr, "__u__"), ctx.params, fmap,
                                         extra_funcs=ctx.extra_matc_funcs or None)
        if len(_vars_g) == 1:
            matc_g_sub = re.sub(r"\btx\b", _vars_g[0], matc_g)
        else:
            matc_g_sub = re.sub(r"\btx\((\d+)\)", lambda m: _vars_g[int(m.group(1))], matc_g)
        matc_g_sub = matc_g_sub.replace("__u__", "_u")
        args_sig = ", ".join(arg_names)
        matc_fn = (
            f"$ function {fn_name}({args_sig}) {{ "
            f"_lo = _eta - 0.1; _hi = _eta + 0.1; _st = 0.2; _j = 0; "
            f"_u = _lo; _flo = _lo + _Rf*({matc_g_sub}) - _eta; "
            f"while ((_flo > 0) * (_j < 12)) {{ _lo = _lo - _st; _st = _st * 2; _u = _lo; _flo = _lo + _Rf*({matc_g_sub}) - _eta; _j = _j + 1; }}; "
            f"_st = 0.2; _j = 0; _u = _hi; _fhi = _hi + _Rf*({matc_g_sub}) - _eta; "
            f"while ((_fhi < 0) * (_j < 12)) {{ _hi = _hi + _st; _st = _st * 2; _u = _hi; _fhi = _hi + _Rf*({matc_g_sub}) - _eta; _j = _j + 1; }}; "
            f"_k = 0; while (_k < 50) {{ _u = 0.5*(_lo + _hi); _fm = _u + _Rf*({matc_g_sub}) - _eta; "
            f"if (_fm > 0) {{ _hi = _u; }} else {{ _lo = _u; }}; _k = _k + 1; }}; "
            f"_{fn_name} = 0.5*(_lo + _hi); }}"
        )
        ctx.add_matc_def(fn_name, matc_fn)
        call_args = ", ".join([eta, f"({rfilm})"] + extra_syms)
        u_eff = f"{fn_name}({call_args})"
        gp = sub_eta(di, u_eff)
        h = f"(({gp})/(1+({rfilm})*({gp})))"
        i_tot = f"((({eta})-({u_eff}))/({rfilm}))"
    else:
        h = sub_eta(di, eta)
        i_tot = sub_eta(i, eta)
    out = {keys_l[0]: ctx.value(h), keys_l[1]: ctx.value(f"phil+({i_tot})/({h})")}
    if back_s == "modelpde":
        out.update({"Robin Coefficient": ctx.value(h), "External Field": ctx.value(f"phis-({i_tot})/({h})")})
    else:
        out.update({"Current Density": ctx.value(f"-({i_tot})"), "Current Density BC": True})
    return out


feature("cd.ies", "Internal Electrode Surface", "ies", "feature_boundary", "boundary", "bc", _cd_ies,
        props=[Prop("kin", "Kinetics expression type:", "choice", "bv", choices=CD_ER_KINETICS,
                    section="Electrode Kinetics"),
               Prop("Eeq", "Equilibrium potential:", default="0[V]", unit="V", section="Equilibrium Potential",
                    symbol="E_eq"),
               Prop("i0", "Exchange current density:", default="1[A/m^2]", unit="A/m^2", section="Electrode Kinetics",
                    symbol="i₀", visible=lambda p: p.get("kin", "bv") != "expr"),
               Prop("aa", "Anodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics",
                    symbol="α_a", visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("ac", "Cathodic transfer coefficient:", default="0.5", unit="1", section="Electrode Kinetics",
                    symbol="α_c", visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("CO", "Dimensionless anodic concentration (C_O):", default="1", unit="1",
                    section="Electrode Kinetics", symbol="C_O", visible=lambda p: p.get("kin") == "bv_conc"),
               Prop("CR", "Dimensionless cathodic concentration (C_R):", default="1", unit="1",
                    section="Electrode Kinetics", symbol="C_R", visible=lambda p: p.get("kin") == "bv_conc"),
               Prop("Aa", "Anodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics",
                    symbol="A_a", visible=lambda p: p.get("kin") == "tafel_a"),
               Prop("Ac", "Cathodic Tafel slope:", default="0.118[V]", unit="V", section="Electrode Kinetics",
                    symbol="A_c", visible=lambda p: p.get("kin") == "tafel_c"),
               Prop("ilim", "Limiting current density:", default="100[A/m^2]", unit="A/m^2",
                    section="Electrode Kinetics", symbol="i_lim", visible=lambda p: p.get("kin") == "lim"),
               Prop("iexpr", "Local current density i(eta):", "string", "1[A/m^2]*sinh(eta/0.05[V])",
                    section="Electrode Kinetics", visible=lambda p: p.get("kin") == "expr"),
               Prop("T", "Temperature:", default="298.15[K]", unit="K", section="Electrode Kinetics", symbol="T",
                    visible=lambda p: p.get("kin", "bv") in ("bv", "bv_conc", "linear", "lim")),
               Prop("film_on", "Include film resistance", "bool", False, section="Film Resistance"),
               Prop("Rfilm", "Film resistance:", default="1e-4[ohm*m^2]", unit="ohm*m^2", section="Film Resistance",
                    symbol="R_film", visible=lambda p: bool(p.get("film_on"))),
               Prop("M", "Molar mass (dissolving metal):", default="55.845[g/mol]", unit="kg/mol", section="Dissolution",
                    symbol="M"),
               Prop("nel", "Number of participating electrons:", default="2", unit="1", section="Dissolution",
                    symbol="n"),
               Prop("rhom", "Metal density:", default="7870[kg/m^3]", unit="kg/m^3", section="Dissolution",
                    symbol="ρ_m")],
        description="Internal interface between a solid Electrode domain (phi_s) and an Electrolyte domain (phi_l): "
                    "couples both potentials through electrode kinetics eta = phi_s - E_eq - phi_l.",
        equation=r"$-\mathbf{n}_l\cdot\mathbf{i}_l = i_{loc}(\phi_s - E_{eq} - \phi_l) = \mathbf{n}_s\cdot\mathbf{i}_s$",
        children=["cd.er"])


def _cd_solvers(ph, ctx):
    back = _cd_backend(ph)
    has_el = _cd_has_electrode(ph)
    elec_doms = _cd_electrode_domains(ph, ctx) if has_el else set()
    from .sif import _entities
    elyte_doms = (set(_entities(ctx, ph, "domain")) - elec_doms) if has_el else None
    maxit = 1
    if back != "statcurrent" and any(
        f.enabled and f.kind in ("cd.es", "cd.ies") and (
            f.get("kin", "bv") not in ("primary", "linear")
            or any(r.get("kin", "tafel_a") != "linear" for r in cd_er_children(f))
        )
        for f in ph.children
    ):
        maxit = int(ph.get("nl_maxit", 200) or 200)
    nl = nonlin(maxit=maxit, tol=1e-10, relax=float(ph.get("nl_relax", "1") or 1) if maxit > 1 else 1.0)
    if maxit > 1 and ph.get("nl_ls", True) and back == "heat" and not has_el:  # HeatSolve's residual-based line search
        nl["Nonlinear System Linesearch"] = True
        nl["Linear System Convergence Tolerance"] = 1e-10
    if has_el and maxit > 1:
        nl["Nonlinear System Newton After Iterations"] = 1
        nl["Nonlinear System Relaxation Factor"] = min(float(nl.get("Nonlinear System Relaxation Factor", 1.0)), 0.7)
    if back == "statcurrent":
        s = {"Equation": "Current Distribution", "Procedure": ("StatCurrentSolve", "StatCurrentSolver"), "Variable": "phil",
             "Variable DOFs": 1, "Calculate Volume Current": True, "Calculate Joule Heating": True, "Calculate Loads": True,
             **NODAL_AVERAGE}
        cond = "Electric Conductivity"
    elif back == "heat":
        s = {"Equation": "Current Distribution", "Procedure": ("HeatSolve", "HeatSolver"), "Variable": "phil",
             "Calculate Loads": True}
        cond = "Heat Conductivity"
    else:
        s = {"Equation": "Current Distribution", "Procedure": ("ModelPDE", "AdvDiffSolver"), "Variable": "phil",
             "Calculate Loads": True}
        cond = "Diffusion Coefficient"
    s.update(ctx.solver_settings(ph, nl))
    if elyte_doms is not None:
        s["__domains__"] = elyte_doms
        s["__coupling_min__"] = 60
    flux = {"Equation": "Electrolyte Current", "Procedure": ("FluxSolver", "FluxSolver"), "Calculate Flux": True,
            "Flux Variable": "phil", "Flux Coefficient": cond,
            **projection_linsys(ctx),
            "Exec Solver": "After Timestep",        # once, on the converged (coupled) solution
            "__post__": True}
    if elyte_doms is not None:
        flux["__domains__"] = elyte_doms
    if tds_migration(ctx.model) or cd_ech_active(ctx.model):  # migrating species / electrochemical heating need grad(phil)
        flux.update({"Calculate Grad": True, "Exec Solver": "Always"})
    out = [s, flux]
    if has_el and elec_doms:
        back_s = _cd_elec_backend(ph)
        if back_s == "statcurrent":
            # Neumann flux on the solid electrode: run 1 linear solve per outer steady-state coupling pass so it
            # never iterates nonlinearly against a stale phil = 0 before Current Distribution has run.
            nl_s = nonlin(maxit=1, tol=1e-10, relax=1.0)
            es_s = {"Equation": "Electrode Potential", "Procedure": ("StatCurrentSolve", "StatCurrentSolver"),
                    "Variable": "phis", "Variable DOFs": 1, "Calculate Loads": True}
            cond_s = "Electric Conductivity"
        else:
            nl_s = nonlin(maxit=maxit, tol=1e-10, newton_after=1,
                          relax=min(float(ph.get("nl_relax", "1") or 1), 0.7) if maxit > 1 else 1.0)
            es_s = {"Equation": "Electrode Potential", "Procedure": ("ModelPDE", "AdvDiffSolver"),
                    "Variable": "phis", "Calculate Loads": True}
            cond_s = "Diffusion Coefficient"
        es_s.update(ctx.solver_settings(ph, nl_s))
        es_s["__domains__"] = elec_doms
        flux_s = {"Equation": "Electrode Current", "Procedure": ("FluxSolver", "FluxSolver"), "Calculate Flux": True,
                  "Flux Variable": "phis", "Flux Coefficient": cond_s,
                  **projection_linsys(ctx), "Exec Solver": "After Timestep", "__post__": True,
                  "__domains__": elec_doms}
        # Solve phis first so Current Distribution sees the applied electrode potential on SS iteration 1
        out = [es_s, flux_s, s, flux]
    return out


def _cd_plots(ph, sd, st):
    plots = [{"label": "Electrolyte Potential (cd)", "type": "surface" if sd == 2 else "multislice", "expr": "cd.phil",
              "cmap": "RainbowLight", "dims": sd},
             {"label": "Electrolyte Current Density (cd)", "type": "surface" if sd == 2 else "multislice",
              "expr": "cd.IlMag", "cmap": "RainbowLight", "dims": sd}]
    if _cd_has_electrode(ph):
        plots.append({"label": "Electrode Potential (cd)", "type": "surface" if sd == 2 else "multislice",
                      "expr": "cd.phis", "cmap": "RainbowLight", "dims": sd})
    if st == "time" and any(f.enabled and f.kind == "cd.es" and f.get("moving") for f in ph.children):
        plots.append({"label": "Removed Depth (cd)", "type": "surface" if sd == 2 else "multislice",
                      "expr": "cd.dispMag", "cmap": "RainbowLight", "dims": sd})
    return plots


define_physics(PhysicsDef(
    "cd", "Secondary Current Distribution", "physics_ec", "Electrochemistry", "Primary and Secondary Current Distribution",
    studies=("stationary", "time"),
    depvars={"phil": ("phil", "Electrolyte potential", "V")},
    defaults=[("cd.elyte", "domain"), ("cd.init", "domain"), ("cd.ins", "boundary")],
    domain=["cd.elyte", "cd.electrode", "cd.source", "cd.init"],
    boundary=["cd.es", "cd.ies", "cd.pot", "cd.ncd", "cd.epot", "cd.egnd", "cd.encd", "cd.ins", "cd.sym"],
    mat_props=["sigma"], solvers=_cd_solvers, plots=_cd_plots,
    description="Current distribution in an electrolyte with electrode kinetics (primary: equilibrium electrodes; "
                "secondary: Butler-Volmer, Tafel, linearized or user-defined kinetics).",
    equation=r"$\nabla\cdot\mathbf{i}_l = Q_l,\quad \mathbf{i}_l=-\sigma_l\nabla\phi_l,\quad "
             r"-\mathbf{n}\cdot\mathbf{i}_l = i_{loc}(\phi_{s,ext}-E_{eq}-\phi_l)$"),
    extra_props=[Prop("dist", "Current distribution type:", "choice", "secondary",
                      choices=[("primary", "Primary"), ("secondary", "Secondary")], section="Physics Model"),
                 Prop("backend", "Elmer solver:", "choice", "auto",
                      choices=[("auto", "Automatic"), ("statcurrent", "StatCurrentSolve (no kinetics)"),
                               ("heat", "HeatSolve (Robin form)"), ("modelpde", "ModelPDE (Robin form)")],
                      section="Elmer Solver",
                      tip="Automatic: StatCurrentSolve for primary electrodes, HeatSolve when kinetics need a Robin "
                          "condition, ModelPDE when a Heat Transfer interface already uses HeatSolve"),
                 Prop("nl_maxit", "Maximum Newton iterations (kinetics):", "int", 200, section="Elmer Solver"),
                 Prop("nl_relax", "Newton damping factor:", "string", "1", section="Elmer Solver",
                      tip="Fixed damping of every Newton step; with the line search on, 1 (full steps) is best"),
                 Prop("nl_ls", "Line search (backtrack steps that increase the residual)", "bool", True,
                      section="Elmer Solver")])


# =========================================================================== Magnetic Fields (2D / axisymmetric)
feature("mf.al", "Ampere's Law", "al", "feature_domain", "domain", "material",
        lambda n, ctx, d: {"Relative Permeability": ctx.matval(n, "mur", d), "Electric Conductivity": ctx.matval(n, "sigma", d)},
        default=True, props=matprop_props(["mur", "sigma"], "Constitutive Relations"),
        equation=r"$\nabla\times\mathbf{H} = \mathbf{J},\quad \mathbf{B}=\nabla\times\mathbf{A},\quad \mathbf{B}=\mu_0\mu_r\mathbf{H}$")
# "Initial Values" of the magnetic fields interface write no Elmer keyword.  Az starts at 0 without one, so the
# value would change nothing; and SOLVER.KEYWORDS lists Az for boundary conditions only, so an "Az = 0" in an
# Initial Condition makes every run print an "Unlisted keyword" warning.  A harmonic solve in particular must carry no
# initial condition on its complex variable.
feature("mf.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {}, default=True, props=[])
feature("mf.ecd", "External Current Density", "ecd", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {"Current Density": ctx.value(n.get("Jz"))},
        props=[Prop("Jz", "External current density, out-of-plane component:", default="1e6", unit="A/m^2",
                    section="External Current Density", symbol="J_e,z")],
        equation=r"$\mathbf{J} = \mathbf{J}_e$")
def _cir_node_props(passive=True, multi_domain_coil=False):
    """Node p / Node n settings shared by mf.coil and every cir.* element (blank = single series loop)."""
    flow = ("Voltage is V(p) - V(n); positive current flows from p through the element to n."
            if passive else
            "Voltage is V(p) - V(n); positive current leaves the source at p and enters at n.")
    extra = (" Multiple domains of one coil feature are connected in series; use separate Coil excitation features "
             "for parallel domains." if multi_domain_coil else "")
    return [
        Prop("p", "Node p:", "string", "", section="Electrical Circuit",
             tip=f"Positive terminal node (blank for single series loop; '0' is ground). {flow}{extra}"),
        Prop("n", "Node n:", "string", "", section="Electrical Circuit",
             tip="Negative terminal node (blank for single series loop; '0' is ground)"),
    ]


feature("mf.coil", "Coil excitation", "coil", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: _mf_coil(n, ctx, d),
        props=[
            Prop("type", "Coil type:", "choice", "stranded",
                 choices=[("stranded", "Stranded (current-driven, or in a circuit)"),
                          ("massive", "Massive (voltage-driven; in a circuit)")],
                 section="Coil"),
            Prop("I", "Coil current:", default="1", unit="A", section="Coil", symbol="I",
                 visible=lambda p: p.get("type") == "stranded"),
            Prop("N", "Number of turns:", default="1", unit="1", section="Coil", symbol="N"),
            Prop("cross_section", "Coil cross section:", default="1e-4", unit="m^2", section="Coil", symbol="A_c"),
            *_cir_node_props(passive=True, multi_domain_coil=True),
        ],
        equation=(r"$\nabla\times\mathbf H=\mathbf J_z,\quad \mathbf J_z=N\,I/A_c\ (stranded),"
                  r"\quad \nabla\times\mathbf H=\sigma\mathbf E\ (massive)$"),
        description="Stranded or massive coil coupled to the Electrical Circuit. Multiple domains selected on one "
                    "coil feature are connected in series between Node p and Node n; create separate Coil excitation "
                    "features to connect domains in parallel.")
feature("mf.mi", "Magnetic Insulation", "mi", "default_feature", "boundary", "bc",
        lambda n, ctx, d=None: _az_bc(ctx, 0.0), default=True, equation=r"$\mathbf{n}\times\mathbf{A} = \mathbf{0}$")
feature("mf.pot", "Magnetic Potential", "mpot", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: _az_bc(ctx, ctx.value(n.get("A0"))),
        props=[Prop("A0", "Magnetic vector potential, z component:", default="0", unit="Wb/m", section="Magnetic Potential")],
        equation=r"$A_z = A_{0}$")
feature("mf.pmc", "Perfect Magnetic Conductor", "pmc", "feature_boundary", "boundary", "bc", None,
        equation=r"$\mathbf{n}\times\mathbf{H} = \mathbf{0}$")


def _az_bc(ctx, value):
    """Dirichlet condition on the potential. The frequency-domain solver (variable Az[Az re:1 Az im:1]) has two real
    unknowns, so the condition must name them: a plain "Az" constrained nothing, the boundary was left open and
    a coil in the box carried no current (measured: i = 6e-15 A instead of 0.094 A). "re" gets the value, "im" zero."""
    if getattr(ctx, "step", None) is not None and ctx.step.kind == "study.freq":
        return {"Az re": value, "Az im": 0.0}
    return {"Az": value}


def _real_const(ctx, expr, what):
    """Constant value of a feature setting, signs and units included ("-100", "5[A]", "2[cm^2]").
    (Previously the sign was lost: a text scrape accepted only unsigned digits and silently substituted 1.)"""
    v = ctx.value(expr)
    m = re.fullmatch(r"\s*Real\s+(\S+)\s*", v.text)
    if not m:
        raise ValueError(f"{what}: '{expr}' must be a constant (it depends on a field or time)")
    return float(m.group(1))


def _mf_coil(n, ctx, d=None):
    """A coil: an Elmer Component section (Component Type = Coil) that the circuit solver drives.
    Stranded: N turns of thin wire filling the domain, current-driven (alone: J = N I / A_c; in a circuit: the
    circuit current). Massive: one solid conductor, voltage-driven by a circuit.
    Foil windings are not offered: they need Elmer's coil-solver inputs (thickness, winding direction) and
    nothing here has verified them."""
    ctype = n.get("type", "stranded")
    if ctype not in ("stranded", "massive"):
        raise ValueError(f"Coil type '{ctype}' is not supported (use stranded or massive)")
    if ctype == "massive" and ctx.axi and d is not None and ctx.geo is not None:
        bb = ctx.geo.bbox_of.get("domain", {}).get(d)
        if bb is not None and bb[0] <= 1e-9 * max(abs(bb[3] - bb[0]), 1.0):
            raise ValueError(
                f"{n.label}: in a 2D axisymmetric model, a massive coil cannot touch the symmetry axis r = 0 "
                "(J = sigma*V/(2*pi*r) has no limit at r = 0, so the resistance falls to zero with mesh "
                "refinement); move the coil off r = 0 or use a stranded coil"
            )
    cross_section = _real_const(ctx, n.get("cross_section", "1e-4"), "Coil cross section")
    turns = _real_const(ctx, n.get("N", "1"), "Number of turns") if ctype == "stranded" else 1.0

    # A current-driven stranded coil with no circuit attached is a uniform current density N*I/A_c over the coil
    # cross section. With a circuit present the circuit solver supplies the current instead.
    jd = {}
    if ctype == "stranded" and not any(physics_def(p.kind).id == "cir" for p in ctx.active):
        jd = {"Current Density": turns * _real_const(ctx, n.get("I", "1"), "Coil current") / cross_section}

    key = ("Coil", ctype, cross_section, turns, d)
    if key in ctx._seen_components:
        return jd
    ctx._seen_components.add(key)

    comp = {"Component Type": "Coil", "Coil Type": ctype, "Coil Cross Section": cross_section}
    if ctype == "stranded":
        comp["Number of Turns"] = turns
    if d is not None:
        comp["Master Bodies"] = d
    comp["Name"] = f"{ctype.capitalize()} Coil {d if d is not None else ''}".strip()
    comp["__label__"] = n.label
    comp["__tag__"] = n.tag
    comp["__p__"] = str(n.get("p", "") or "").strip()
    comp["__n__"] = str(n.get("n", "") or "").strip()
    ctx.components.append(comp)
    return jd


def _mf_solvers(ph, ctx):
    harmonic = ctx.step.kind == "study.freq"
    if harmonic:
        s = {"Equation": "MgDyn2D", "Procedure": ("MagnetoDynamics2D", "MagnetoDynamics2DHarmonic"),
             "Variable": "Az[Az re:1 Az im:1]", "Linear System Complex": True}
    else:
        s = {"Equation": "MgDyn2D", "Procedure": ("MagnetoDynamics2D", "MagnetoDynamics2D"), "Variable": "Az"}
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    if any(physics_def(p.kind).id == "cir" for p in ctx.active):
        s["Export Lagrange Multiplier"] = True      # as in Elmer's circuits2D cases: the circuit couples through it
    # Nodal fields for the plots; elemental ones, written per body, for integrals: H jumps by mur at an iron
    # surface and the nodal field averages it across.  The energies go to the scalars file (SaveScalars).
    calc = {"Equation": "MgDyn2D Fields", "Procedure": ("MagnetoDynamics", "MagnetoDynamicsCalcFields"),
            "Potential Variable": "Az", "Calculate Magnetic Field Strength": True,
            "Calculate Current Density": True, "Calculate Nodal Fields": True, "Calculate Elemental Fields": True,
            "Separate Magnetic Energy": True, "Calculate Joule Heating": True,
            **projection_linsys(ctx), "__post__": True}
    ctx.side_fields += ["magnetic flux density e", "magnetic field strength e"]
    ctx.side_scalars += ["joule heating e"]
    ctx.save_scalars = True
    return [s, calc]


define_physics(PhysicsDef(
    "mf", "Magnetic Fields", "physics_mf", "AC/DC", "Electromagnetic Fields",
    dims=("2D", "2Daxi"),
    studies=("stationary", "time", "freq"),
    depvars={"Az": ("Az", "Magnetic vector potential, z component", "Wb/m")},
    defaults=[("mf.al", "domain"), ("mf.init", "domain"), ("mf.mi", "boundary")],
    domain=["mf.al", "mf.ecd", "mf.coil", "mf.init"], boundary=["mf.mi", "mf.pot", "mf.pmc"],
    mat_props=["mur", "sigma"], solvers=_mf_solvers,
    plots=lambda ph, sd, st: [
        {"label": "Magnetic Flux Density Norm (mf)", "type": "surface", "expr": "normB", "cmap": "RainbowLight", "dims": sd,
         "contour": "Az"}],
    derived=lambda ph, sd, st: [{"label": "Magnetic Energy (mf)", "kind": "eval.global", "exprs": ["mf.W_mag"]}],
    description="Magnetic fields of out-of-plane currents and coils (2D, 2D axisymmetric): magnetostatics, Time "
                "Dependent eddy currents (field diffusion in a conducting slab, 2D Cartesian) and Frequency Domain "
                "eddy currents (skin depth and Joule loss in a conducting slab in 2D Cartesian, and a conducting "
                "cylinder against the Bessel closed form plus massive coils in 2D axisymmetric). Elmer "
                "MagnetoDynamics2D and MagnetoDynamics2DHarmonic.",
    equation=r"$\nabla\times(\mu_0^{-1}\mu_r^{-1}\nabla\times\mathbf{A}) = \mathbf{J}_e$"))


def _cir_source_name(node):
    """Name of a circuit source: the entry of ``C.1.source.N`` and the stem of the body-force keyword that
    carries its value ("<name> Re" / "<name> Im" in a frequency study, "<name>" otherwise). Elmer looks the
    source up by this name, so both places must use the same string (the label "Voltage Source 1" never
    matched the keyword, which made every source zero)."""
    return re.sub(r"\W", "_", node.tag)


def _cir_source_value(n, ctx, key, what):
    """Body-force keywords of a circuit source: complex in a frequency study, plain real otherwise."""
    amp = _real_const(ctx, n.get(key, "1"), what)
    name = _cir_source_name(n)
    if ctx.step.kind == "study.freq":
        phase = math.radians(_real_const(ctx, n.get("phase", "0"), "Phase"))
        # rounded: cos(pi/2) = 6e-17 is not a value anybody typed
        return {f"{name} Re": round(amp * math.cos(phase), 12), f"{name} Im": round(amp * math.sin(phase), 12)}
    return {name: amp}


def _cir_solvers(ph, ctx):
    harmonic = ctx.step.kind == "study.freq"
    cad = {"Equation": "Circuits",
           "Procedure": ("CircuitsAndDynamics", "CircuitsAndDynamicsHarmonic" if harmonic else "CircuitsAndDynamics"),
           "Variable": "X",
           "No Matrix": True,
           "__circuit__": "build",
           **projection_linsys(ctx)}
    out = {"Equation": "CircuitsOutput", "Procedure": ("CircuitsAndDynamics", "CircuitsOutput"),
           "__post__": True, "__circuit__": "output"}
    # SaveScalars solver to write circuit results to file
    # (every time step of a transient study, so the current history is in the file; once otherwise)
    save_scalars = {"Equation": "SaveScalars", "Procedure": ("SaveData", "SaveScalars"),
                    "Exec Solver": "After Timestep" if ctx.step.kind == "study.time" else "After Simulation",
                    "Filename": "circuit.dat",
                    "__post__": True, "__circuit__": "output"}
    # Coils are Component sections written by mf.coil; resistors are equations of the circuit matrix and sources
    # body-force keywords (see _generate_circuit_matc_definitions and _cir_source_value).
    ctx.save_scalars = True
    _generate_circuit_matc_definitions(ctx, ph)
    return [cad, out, save_scalars]


def _cir_vsource(n, ctx, d=None):
    """Voltage source: its voltage is the value of the body-force keyword named after the source."""
    return _cir_source_value(n, ctx, "V0", "Voltage amplitude")


def _cir_isource(n, ctx, d=None):
    """Current source: its current is the value of the body-force keyword named after the source."""
    return _cir_source_value(n, ctx, "I0", "Current amplitude")


def _cir_parse_passives(ctx, passives):
    """Validate and extract numeric values for enabled passive circuit elements."""
    parsed = []
    for el in passives:
        ename = _cir_source_name(el)
        if el.kind == "cir.resistor":
            R = _real_const(ctx, el.get("R", "10"), "Resistance")
            if not math.isfinite(R) or R < 0.0:
                raise ValueError(f"{el.label}: resistance must be non-negative (got {R:g} ohm)")
            parsed.append((el.kind, el, ename, R, 0.0))
        elif el.kind == "cir.inductor":
            Lval = _real_const(ctx, el.get("L", "1e-3"), "Inductance")
            if not math.isfinite(Lval) or Lval <= 0.0:
                raise ValueError(f"{el.label}: inductance must be positive (got {Lval:g} H)")
            I0 = _real_const(ctx, el.get("I0", "0"), "Initial current")
            if not math.isfinite(I0):
                raise ValueError(f"{el.label}: initial current must be finite (got {I0:g} A)")
            parsed.append((el.kind, el, ename, Lval, I0))
        else:
            Cval = _real_const(ctx, el.get("C", "1e-6"), "Capacitance")
            if not math.isfinite(Cval) or Cval <= 0.0:
                raise ValueError(f"{el.label}: capacitance must be positive (got {Cval:g} F)")
            V0 = _real_const(ctx, el.get("V0", "0"), "Initial voltage")
            if not math.isfinite(V0):
                raise ValueError(f"{el.label}: initial voltage must be finite (got {V0:g} V)")
            parsed.append((el.kind, el, ename, Cval, V0))
    return parsed


def _cir_has_zero_freq(ctx) -> bool:
    """True when a Frequency Domain study includes 0 Hz (where j*w*A = 0 and DC rules apply)."""
    if ctx.step.kind != "study.freq":
        return False
    from .sif import parse_list
    try:
        freqs = parse_list(ctx.step.get("freqs", "500"), ctx.params)
    except Exception:
        return False
    return any(f == 0.0 for f in freqs)


def _cir_warn_inductor_i0_with_coil(ctx, el, i0, network=False):
    how = ("can differ from I0 because of the coil's inductance" if network
           else "is lower than I0 by the share of the coil's inductance")
    ctx.warnings.append(
        f"{el.label}: nonzero initial current I0 = {i0:g} A with a Magnetic Fields coil starts with zero "
        f"magnetic field in the coil (Az = 0), so the current at the start {how}"
    )


def _generate_circuit_network_matc(ctx, coils, sources, passives):
    """Sparse-tableau MATC circuit definition for an arbitrary connected network with parallel branches and
    multiple sources. Coils come first so every v_component(c) sits at row index 2c-1 (left empty for Elmer).
    Multiple domains of a single mf.coil feature are chained in series between its Node p and Node n using
    private internal nodes that never collide with user node names or appear in results."""
    if not sources:
        raise ValueError("Electrical Circuit: add at least one Voltage Source or Current Source")
    if not coils:
        raise ValueError("Electrical Circuit: Elmer's circuit solver requires at least one enabled Coil excitation "
                         "(Magnetic Fields) in the model; a circuit without a coil cannot run in Elmer")
    parsed_passives = _cir_parse_passives(ctx, passives)

    # Group coil Components by their mf.coil node tag so multi-domain coils chain in series between p and n
    coil_groups: dict[str, list[tuple[int, dict]]] = {}
    for cid, c in coils:
        gkey = str(c.get("__tag__") or f"__cid_{cid}")
        coil_groups.setdefault(gkey, []).append((cid, c))

    # Map each coil Component cid to its (p, n) endpoints, creating private internal nodes '.coil.<k>' for chains
    coil_endpoints: dict[int, tuple[str, str]] = {}
    internal_nodes: set[str] = set()
    int_seq = 0
    for grp in coil_groups.values():
        p_usr, n_usr = grp[0][1].get("__p__", ""), grp[0][1].get("__n__", "")
        if len(grp) == 1:
            coil_endpoints[grp[0][0]] = (p_usr, n_usr)
        else:
            prev = p_usr
            for idx, (cid, _c) in enumerate(grp):
                if idx < len(grp) - 1:
                    int_seq += 1
                    nxt = f".coil.{int_seq}"
                    internal_nodes.add(nxt)
                else:
                    nxt = n_usr
                coil_endpoints[cid] = (prev, nxt)
                prev = nxt

    # Build uniform branch records: (kind, label, ename, p, n, val, init_val, cid)
    branches = []
    for cid, c in coils:
        lbl = str(c.get("__label__") or c.get("Name") or f"Coil {cid}")
        cp, cn = coil_endpoints[cid]
        branches.append(("mf.coil", lbl, f"component({cid})", cp, cn, 0.0, 0.0, cid))
    for s in sources:
        sname = _cir_source_name(s)
        key, what = ("V0", "Voltage amplitude") if s.kind == "cir.vsource" else ("I0", "Current amplitude")
        amp = _real_const(ctx, s.get(key, "1"), what)
        if not math.isfinite(amp):
            raise ValueError(f"{s.label}: {what.lower()} must be finite (got {amp:g})")
        # Always provide source body-force keywords so sources without a domain selection also work
        ctx.circuit_bf_extra.update(_cir_source_value(s, ctx, key, what))
        sp = str(s.get("p", "") or "").strip()
        sn = str(s.get("n", "") or "").strip()
        branches.append((s.kind, s.label, sname, sp, sn, amp, 0.0, None))
    for kind, el, ename, val, init_v in parsed_passives:
        ep = str(el.get("p", "") or "").strip()
        en = str(el.get("n", "") or "").strip()
        branches.append((kind, el.label, ename, ep, en, val, init_v, None))

    # Validate user node names, distinct endpoints, ground, degree >= 2, and connectivity to ground
    nodes_by_lower: dict[str, str] = {}
    for grp in coil_groups.values():
        lbl = str(grp[0][1].get("__label__") or grp[0][1].get("Name") or f"Coil {grp[0][0]}")
        p_usr, n_usr = grp[0][1].get("__p__", ""), grp[0][1].get("__n__", "")
        for nm in (p_usr, n_usr):
            if not re.fullmatch(r"[A-Za-z0-9_]+", nm):
                raise ValueError(f"Electrical Circuit: {lbl} has invalid node name '{nm}' "
                                 "(use letters, digits and underscores only)")
            prev = nodes_by_lower.get(nm.lower())
            if prev is not None and prev != nm:
                raise ValueError(f"Electrical Circuit: node names '{prev}' and '{nm}' differ only in case")
            nodes_by_lower[nm.lower()] = nm
        if p_usr == n_usr:
            raise ValueError(f"Electrical Circuit: {lbl} has the same Node p and Node n ('{p_usr}'); "
                             "connect it between two distinct nodes")

    deg: dict[str, list[str]] = {}
    for kind, lbl, _en, p, n, _v, _iv, _cid in branches:
        if kind != "mf.coil":
            for nm in (p, n):
                if not re.fullmatch(r"[A-Za-z0-9_]+", nm):
                    raise ValueError(f"Electrical Circuit: {lbl} has invalid node name '{nm}' "
                                     "(use letters, digits and underscores only)")
                prev = nodes_by_lower.get(nm.lower())
                if prev is not None and prev != nm:
                    raise ValueError(f"Electrical Circuit: node names '{prev}' and '{nm}' differ only in case")
                nodes_by_lower[nm.lower()] = nm
            if p == n:
                raise ValueError(f"Electrical Circuit: {lbl} has the same Node p and Node n ('{p}'); "
                                 "connect it between two distinct nodes")
        deg.setdefault(p, []).append(lbl)
        deg.setdefault(n, []).append(lbl)

    nodes = set(deg)
    user_nodes = nodes - internal_nodes
    if "0" not in user_nodes:
        raise ValueError("Electrical Circuit: no ground node '0' found; connect at least one element to node '0'")
    for u in sorted(user_nodes):
        if len(deg[u]) < 2:
            raise ValueError(f"Electrical Circuit: node '{u}' has only one connection ({deg[u][0]}); "
                             "every node must have at least two connections")

    def _reachable(allowed_branches, start="0"):
        adj: dict[str, list[str]] = {u: [] for u in nodes}
        for b in allowed_branches:
            adj[b[3]].append(b[4])
            adj[b[4]].append(b[3])
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    reached = _reachable(branches)
    if reached != nodes:
        missing = ", ".join(sorted(user_nodes - reached))
        raise ValueError(f"Electrical Circuit: node(s) {missing} are not connected to ground node '0'")

    dc_like = ctx.step.kind == "study.stationary" or _cir_has_zero_freq(ctx)
    transient = ctx.step.kind == "study.time"
    is_wire = lambda b: b[0] == "cir.resistor" and b[5] == 0.0

    # Refuse loops of voltage sources, zero-ohm resistors (wires), and (at DC / 0 Hz) inductors
    loop_tree_adj: dict[str, list[tuple[str, object]]] = {u: [] for u in nodes}
    parent = {u: u for u in nodes}

    def _find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def _tree_path(src_u, dst_u):
        stack = [(src_u, [])]
        seen = {src_u}
        while stack:
            cur, path = stack.pop()
            if cur == dst_u:
                return path
            for nb, edge in loop_tree_adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append((nb, path + [edge]))
        return []

    for b in branches:
        if not (b[0] == "cir.vsource" or is_wire(b) or (dc_like and b[0] == "cir.inductor")):
            continue
        rp, rn = _find(b[3]), _find(b[4])
        if rp == rn:
            cyc = [b] + _tree_path(b[3], b[4])
            names_cyc = ", ".join(x[1] for x in cyc)
            has_wire = any(is_wire(x) for x in cyc)
            has_ind = any(x[0] == "cir.inductor" for x in cyc)
            if has_wire and has_ind:
                raise ValueError(f"Electrical Circuit: {names_cyc} form a zero-impedance loop at DC / 0 Hz "
                                 "(0 ohm resistors and inductors act as wires)")
            if has_wire:
                raise ValueError(f"Electrical Circuit: {names_cyc} form a zero-impedance loop "
                                 "(a 0 ohm resistor acts as a wire)")
            if has_ind:
                raise ValueError(f"Electrical Circuit: {names_cyc} form a loop of Voltage Sources and/or Inductors "
                                 "at DC / 0 Hz (inductors act as wires at DC)")
            raise ValueError(f"Electrical Circuit: {names_cyc} form a loop of ideal Voltage Sources")
        parent[rp] = rn
        loop_tree_adj[b[3]].append((b[4], b))
        loop_tree_adj[b[4]].append((b[3], b))

    # Refuse cuts of current sources (and capacitors at DC / 0 Hz)
    cut_kinds = ("cir.isource", "cir.capacitor") if dc_like else ("cir.isource",)
    if _reachable([b for b in branches if b[0] not in cut_kinds]) != nodes:
        if dc_like and any(x[0] == "cir.capacitor" for x in branches):
            raise ValueError("Electrical Circuit: Current Sources and/or Capacitors form a cut with no DC path "
                             "to ground at DC / 0 Hz (capacitors are open circuits at DC)")
        raise ValueError("Electrical Circuit: Current Sources form a cutset (e.g. current sources in series) "
                         "that overconstrains Kirchhoff's current law")

    # Transient initial-value consistency checks
    if transient:
        # (a) Cutsets containing only inductors and current sources: net initial current across cut must be 0
        non_li = [b for b in branches if b[0] not in ("cir.inductor", "cir.isource")]
        unvisited = set(nodes)
        comps = []
        while unvisited:
            comp_nodes = _reachable(non_li, next(iter(unvisited)))
            comps.append(comp_nodes)
            unvisited -= comp_nodes
        if len(comps) > 1:
            for cset in comps:
                crossing = [b for b in branches if b[0] in ("cir.inductor", "cir.isource")
                            and ((b[3] in cset) ^ (b[4] in cset))]
                if not crossing:
                    continue
                net = 0.0
                scale = 1.0
                parts = []
                inds_cross = []
                for b in crossing:
                    val = b[6] if b[0] == "cir.inductor" else b[5]
                    scale = max(scale, abs(val))
                    # Leaving cset: passive inductor leaves at p (+val); source leaves p into node (-val)
                    if b[0] == "cir.inductor":
                        net += val if b[3] in cset else -val
                        inds_cross.append(b)
                    else:
                        net += -val if b[3] in cset else val
                    parts.append(f"{b[1]} ({val:g} A)")
                if abs(net) > 1e-12 * scale:
                    if len(inds_cross) == 1:
                        bi = inds_cross[0]
                        i0_need = bi[6] - net if bi[3] in cset else bi[6] + net
                        hint = f"; set its initial current to {i0_need:g} A"
                    else:
                        hint = "; set the inductor initial currents so their signed sum at the cutset is zero"
                    raise ValueError("Electrical Circuit: contradicting initial current / Current Source values "
                                     f"violate Kirchhoff's current law at t = 0 ({', '.join(parts)}){hint}")
        # (b) Loops containing only voltage sources, zero-ohm wires, and capacitors: sum of voltages at t = 0 must be 0.
        #     Build spanning forest with voltage sources and wires first so any conflicting capacitor is the chord.
        cv_edges = ([b for b in branches if b[0] == "cir.vsource" or is_wire(b)]
                    + [b for b in branches if b[0] == "cir.capacitor"])
        cv_parent = {u: u for u in nodes}

        def _cv_find(u):
            while cv_parent[u] != u:
                cv_parent[u] = cv_parent[cv_parent[u]]
                u = cv_parent[u]
            return u

        cv_tree_adj: dict[str, list[tuple[str, float]]] = {u: [] for u in nodes}
        cv_chords = []
        for b in cv_edges:
            v0 = b[5] if b[0] == "cir.vsource" else (0.0 if is_wire(b) else b[6])
            rp, rn = _cv_find(b[3]), _cv_find(b[4])
            if rp != rn:
                cv_parent[rp] = rn
                cv_tree_adj[b[3]].append((b[4], -v0))   # phi[n] = phi[p] - v0
                cv_tree_adj[b[4]].append((b[3], v0))    # phi[p] = phi[n] + v0
            else:
                cv_chords.append((b, v0))
        phi: dict[str, float] = {}
        for start in sorted(nodes):
            if start in phi or not cv_tree_adj[start]:
                continue
            phi[start] = 0.0
            stack = [start]
            while stack:
                u = stack.pop()
                for nb, dv in cv_tree_adj[u]:
                    if nb not in phi:
                        phi[nb] = phi[u] + dv
                        stack.append(nb)
        for b, v0 in cv_chords:
            v0_need = phi[b[3]] - phi[b[4]]
            diff = v0_need - v0
            scale = max(1.0, abs(v0), abs(v0_need))
            if abs(diff) > 1e-12 * scale:
                raise ValueError(f"Electrical Circuit: {b[1]} (V0 = {v0:g} V) contradicts Kirchhoff's voltage law "
                                 f"at t = 0 in a loop with Voltage Sources, Capacitors and/or 0 ohm Resistors; "
                                 f"set its initial voltage to {v0_need:g} V or add series resistance")
        # (c) Warn when nonzero inductor I0 is paired with a coil whose field starts at Az = 0
        for kind, el, _ename, _val, init_v in parsed_passives:
            if kind == "cir.inductor" and init_v != 0.0:
                _cir_warn_inductor_i0_with_coil(ctx, el, init_v, network=True)

    # Assemble Sparse Tableau MATC system (user non-ground nodes first, then private internal coil nodes)
    user_non_gnd = sorted(u for u in user_nodes if u != "0")
    int_non_gnd = sorted(internal_nodes)
    all_non_gnd = user_non_gnd + int_non_gnd
    node_col = {u: 2 * len(branches) + idx for idx, u in enumerate(all_non_gnd)}
    nv = 2 * len(branches) + len(all_non_gnd)
    L = ["$ Circuits = 1", f"$ C.1.perm = zeros({nv})", f"$ C.1.variables = {nv}",
         f"$ C.1.A = zeros({nv},{nv})", f"$ C.1.B = zeros({nv},{nv})",
         f"$ C.1.Mre = zeros({nv},{nv})", f"$ C.1.Mim = zeros({nv},{nv})"]
    names = []
    for b in branches:
        names += [f"i_{b[2]}", f"v_{b[2]}"]
    for u in user_non_gnd:
        vname = f"vn_{u}"
        names.append(vname)
        ctx.circuit_nodes[vname.lower()] = u
    for idx, _u in enumerate(int_non_gnd, 1):
        names.append(f"cint_{idx}")
    L += [f'$ C.1.name.{k} = "{nm}"' for k, nm in enumerate(names, 1)]

    for j, (kind, _lbl, ename, p, n, val, init_v, _cid) in enumerate(branches):
        r_bv, r_el = 2 * j, 2 * j + 1
        L.append(f"$ C.1.B({r_bv},{2 * j + 1}) = 1")
        if p != "0":
            L.append(f"$ C.1.B({r_bv},{node_col[p]}) = -1")
        if n != "0":
            L.append(f"$ C.1.B({r_bv},{node_col[n]}) = 1")
        if transient and kind == "cir.capacitor" and init_v != 0.0:
            kw = f"cir_v0_{ename}"
            L.append(f'$ C.1.source.{r_bv + 1} = "{kw}"')
            ctx.circuit_bf_extra[kw] = -init_v
            ctx.circuit_offsets[f"v_{ename.lower()}"] = init_v
        if kind == "mf.coil":
            continue                        # row 2j+1 left empty: Elmer writes the coil's FEM law here
        if kind == "cir.vsource":
            L.append(f"$ C.1.B({r_el},{2 * j + 1}) = 1")
            L.append(f'$ C.1.source.{r_el + 1} = "{ename}"')
        elif kind == "cir.isource":
            L.append(f"$ C.1.B({r_el},{2 * j}) = 1")
            L.append(f'$ C.1.source.{r_el + 1} = "{ename}"')
        elif kind == "cir.resistor":
            L.append(f"$ C.1.B({r_el},{2 * j + 1}) = 1")
            L.append(f"$ C.1.B({r_el},{2 * j}) = {-val!r}")
        elif kind == "cir.inductor":
            L.append(f"$ C.1.A({r_el},{2 * j}) = {val!r}")
            L.append(f"$ C.1.B({r_el},{2 * j + 1}) = -1")
            if transient and init_v != 0.0:
                ctx.circuit_offsets[f"i_{ename.lower()}"] = init_v
        else:
            L.append(f"$ C.1.A({r_el},{2 * j + 1}) = {val!r}")
            L.append(f"$ C.1.B({r_el},{2 * j}) = -1")

    for u in all_non_gnd:
        r_kcl = node_col[u]
        i0_net = 0.0
        for j, (kind, _lbl, _en, p, n, _val, init_v, _cid) in enumerate(branches):
            sign = -1 if kind in ("cir.vsource", "cir.isource") else 1
            if p == u:
                L.append(f"$ C.1.B({r_kcl},{2 * j}) = {sign}")
                if transient and kind == "cir.inductor":
                    i0_net += init_v
            elif n == u:
                L.append(f"$ C.1.B({r_kcl},{2 * j}) = {-sign}")
                if transient and kind == "cir.inductor":
                    i0_net -= init_v
        if transient and i0_net != 0.0:
            kw = f"cir_i0_node_{u}"
            L.append(f'$ C.1.source.{r_kcl + 1} = "{kw}"')
            ctx.circuit_bf_extra[kw] = -i0_net
    ctx.circuit_matc_defs = L


def _generate_circuit_matc_definitions(ctx, ph):
    """MATC circuit definition for Elmer's CircuitsAndDynamics.

    When Node p and Node n are blank on every enabled element, emits the single series loop (byte-for-byte identical
    to saved models from before network nodes existed). When nodes are specified on every enabled element, emits the
    general sparse-tableau network (parallel branches, multiple sources, multiple coils). Mixing blank and filled
    nodes is refused."""
    coils = [(i + 1, c) for i, c in enumerate(ctx.components) if c.get("Component Type") == "Coil"]
    passives = [c for c in ph.children if c.kind in ("cir.resistor", "cir.inductor", "cir.capacitor") and c.enabled]
    sources = [c for c in ph.children if c.kind in ("cir.vsource", "cir.isource") and c.enabled]
    if not coils and not passives and not sources:
        return
    node_entries = (
        [(str(c.get("__label__") or c.get("Name") or f"Coil {cid}"), c.get("__p__", ""), c.get("__n__", ""))
         for cid, c in coils]
        + [(el.label, str(el.get("p", "") or "").strip(), str(el.get("n", "") or "").strip())
           for el in sources + passives]
    )
    if any(p or n for _lbl, p, n in node_entries):
        missing = list(dict.fromkeys(lbl for lbl, p, n in node_entries if not p or not n))
        if missing:
            raise ValueError("Electrical Circuit: either leave Node p and Node n blank on all elements "
                             "(single series loop) or set both on every element; missing node(s) on: "
                             + ", ".join(missing))
        _generate_circuit_network_matc(ctx, coils, sources, passives)
        return
    if len(sources) != 1:
        raise ValueError("Electrical Circuit: a series circuit needs exactly one Voltage Source or Current Source "
                         f"(found {len(sources)})")
    if not coils:
        raise ValueError("Electrical Circuit: Elmer's circuit solver requires at least one enabled Coil excitation "
                         "(Magnetic Fields) in the model; a circuit without a coil cannot run in Elmer")
    src = sources[0]
    parsed = _cir_parse_passives(ctx, passives)
    caps = [p for p in parsed if p[0] == "cir.capacitor"]
    inds = [p for p in parsed if p[0] == "cir.inductor"]
    dc_like = ctx.step.kind == "study.stationary" or _cir_has_zero_freq(ctx)
    if dc_like and caps:
        if src.kind == "cir.isource":
            raise ValueError("Electrical Circuit: a Current Source in series with a Capacitor has no DC / 0 Hz "
                             "solution because a capacitor is an open circuit at DC")
        if len(caps) > 1:
            raise ValueError("Electrical Circuit: two or more Capacitors in series have an undetermined voltage split "
                             "at DC / 0 Hz because each capacitor is an open circuit at DC")
    transient = ctx.step.kind == "study.time"
    if transient and len(inds) > 1:
        ref_i0 = inds[0][4]
        if any(abs(p[4] - ref_i0) > 1e-12 * max(1.0, abs(p[4]), abs(ref_i0)) for p in inds[1:]):
            raise ValueError("Electrical Circuit: Inductors in series must have the same initial current I0 "
                             "(Kirchhoff's current law requires equal current in a single series loop)")
    if transient and inds:
        if src.kind == "cir.isource":
            i_src = _real_const(ctx, src.get("I0", "1"), "Current amplitude")
            for _k, el, _en, _lv, i0 in inds:
                if abs(i0 - i_src) > 1e-12 * max(1.0, abs(i0), abs(i_src)):
                    raise ValueError(f"Electrical Circuit: {el.label} initial current I0 = {i0:g} A contradicts "
                                     f"{src.label} ({i_src:g} A) in a series loop; "
                                     f"set its initial current to {i_src:g} A")
        else:
            for _k, el, _en, _lv, i0 in inds:
                if i0 != 0.0:
                    _cir_warn_inductor_i0_with_coil(ctx, el, i0, network=False)
    nv = 2 * (1 + len(coils) + len(parsed))
    L = ["$ Circuits = 1", f"$ C.1.perm = zeros({nv})", f"$ C.1.variables = {nv}",
         f"$ C.1.A = zeros({nv},{nv})", f"$ C.1.B = zeros({nv},{nv})",
         f"$ C.1.Mre = zeros({nv},{nv})", f"$ C.1.Mim = zeros({nv},{nv})"]
    sname = _cir_source_name(src)
    names = [f"i_{sname}", f"v_{sname}"]
    for cid, _c in coils:
        names += [f"i_component({cid})", f"v_component({cid})"]
    for _kind, _el, ename, _val, _init in parsed:
        names += [f"i_{ename}", f"v_{ename}"]
    L += [f'$ C.1.name.{k} = "{nm}"' for k, nm in enumerate(names, 1)]
    L.append(f"$ C.1.B(0,{1 if src.kind == 'cir.vsource' else 0}) = 1")
    L.append(f'$ C.1.source.1 = "{sname}"')
    L.append("$ C.1.B(1,1) = -1")
    k = len(coils) + len(parsed)
    for j in range(1, k + 1):
        L.append(f"$ C.1.B(1,{2 * j + 1}) = 1")
    if transient and caps:
        sum_v0 = sum(p[4] for p in caps)
        for _kind, _el, ename, _val, v0 in caps:
            if v0 != 0.0:
                ctx.circuit_offsets[f"v_{ename.lower()}"] = v0
        if sum_v0 != 0.0:
            L.append('$ C.1.source.2 = "cir_kvl_shift"')
            ctx.circuit_bf_extra["cir_kvl_shift"] = -sum_v0
    for j in range(1, k + 1):
        L.append(f"$ C.1.B({2 * j},0) = 1")
        L.append(f"$ C.1.B({2 * j},{2 * j}) = -1")
        if transient and j > len(coils):
            kind, _el, ename, _val, init_v = parsed[j - len(coils) - 1]
            if kind == "cir.inductor" and init_v != 0.0:
                kw = f"cir_i0_{ename}"
                L.append(f'$ C.1.source.{2 * j + 1} = "{kw}"')
                ctx.circuit_bf_extra[kw] = init_v
                ctx.circuit_offsets[f"i_{ename.lower()}"] = init_v
    for j, (kind, _el, _ename, val, _init) in enumerate(parsed, len(coils) + 1):
        if kind == "cir.resistor":
            L.append(f"$ C.1.B({2 * j + 1},{2 * j + 1}) = 1")
            L.append(f"$ C.1.B({2 * j + 1},{2 * j}) = {-val!r}")
        elif kind == "cir.inductor":
            L.append(f"$ C.1.A({2 * j + 1},{2 * j}) = {val!r}")
            L.append(f"$ C.1.B({2 * j + 1},{2 * j + 1}) = -1")
        else:
            L.append(f"$ C.1.A({2 * j + 1},{2 * j + 1}) = {val!r}")
            L.append(f"$ C.1.B({2 * j + 1},{2 * j}) = -1")
    ctx.circuit_matc_defs = L

feature("cir.resistor", "Resistor", "resistor", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {},
        props=[Prop("R", "Resistance:", default="10", unit="ohm", section="Resistor"),
               *_cir_node_props(passive=True)],
        equation=r"$V = R\,I$",
        description="Linear resistor. Voltage is V(p) - V(n); positive current flows from Node p through the "
                    "resistor to Node n.")
feature("cir.inductor", "Inductor", "inductor", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {},
        props=[Prop("L", "Inductance:", default="1e-3", unit="H", section="Inductor"),
               Prop("I0", "Initial current:", default="0", unit="A", section="Inductor",
                    tip="Initial inductor current at t = 0 (Time Dependent studies only)"),
               *_cir_node_props(passive=True)],
        equation=r"$V = L\,\frac{dI}{dt}$",
        description="Ideal inductor. Voltage is V(p) - V(n); positive current flows from Node p through the "
                    "inductor to Node n.")
feature("cir.capacitor", "Capacitor", "capacitor", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {},
        props=[Prop("C", "Capacitance:", default="1e-6", unit="F", section="Capacitor"),
               Prop("V0", "Initial voltage:", default="0", unit="V", section="Capacitor",
                    tip="Initial capacitor voltage at t = 0 (Time Dependent studies only)"),
               *_cir_node_props(passive=True)],
        equation=r"$I = C\,\frac{dV}{dt}$",
        description="Ideal capacitor. Voltage is V(p) - V(n); positive current flows from Node p through the "
                    "capacitor to Node n.")
feature("cir.vsource", "Voltage Source", "vsource", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: _cir_vsource(n, ctx, d),
        props=[Prop("V0", "Voltage amplitude:", default="1", unit="V", section="Voltage Source"),
               Prop("phase", "Phase:", default="0", unit="deg", section="Voltage Source"),
               *_cir_node_props(passive=False)],
        equation=r"$V = V_0 e^{j\phi}$ (harmonic) or $V = V_0$ (stationary/transient)",
        description="Ideal voltage source. Voltage is V(p) - V(n); positive current leaves the source at Node p "
                    "and enters at Node n (matching the single series loop convention).")
feature("cir.isource", "Current Source", "isource", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: _cir_isource(n, ctx, d),
        props=[Prop("I0", "Current amplitude:", default="1", unit="A", section="Current Source"),
               Prop("phase", "Phase:", default="0", unit="deg", section="Current Source"),
               *_cir_node_props(passive=False)],
        equation=r"$I = I_0 e^{j\phi}$ (harmonic) or $I = I_0$ (stationary/transient)",
        description="Ideal current source. Voltage is V(p) - V(n); positive current leaves the source at Node p "
                    "and enters at Node n (matching the single series loop convention).")


def _cir_derived(ph, sd, st):
    """Default Global Evaluation for coil current, voltage, resistance, impedance and inductance."""
    comp = ph.ancestor("component")
    mf = comp.child("physics.mf") if comp is not None else None
    coils = [c for c in (mf.children if mf is not None else []) if c.kind == "mf.coil" and c.enabled]
    if not coils:
        return []
    exprs = []
    for k in range(1, len(coils) + 1):
        if st == "freq":
            exprs += [f"abs(mf.ICoil_{k})", f"abs(mf.VCoil_{k})", f"mf.RCoil_{k}",
                      f"mf.LCoil_{k}", f"abs(mf.ZCoil_{k})"]
        elif st == "stationary":
            exprs += [f"mf.ICoil_{k}", f"mf.VCoil_{k}", f"mf.RCoil_{k}", f"mf.ZCoil_{k}"]
        else:
            exprs += [f"mf.ICoil_{k}", f"mf.VCoil_{k}", f"mf.RCoil_{k}"]
    return [{"label": "Coil Results (cir)", "kind": "eval.global", "exprs": exprs}]


define_physics(PhysicsDef(
    "cir", "Electrical Circuit", "physics_cir", "AC/DC", "Electric Circuits",
    dims=("2D", "2Daxi"),
    depvars={},
    defaults=[], domain=["cir.resistor", "cir.inductor", "cir.capacitor", "cir.vsource", "cir.isource"],
    boundary=[], mat_props=[], solvers=_cir_solvers,
    derived=_cir_derived,
    studies=("stationary", "time", "freq"),
    description="Lumped electrical circuits for Elmer's CircuitsAndDynamics solvers: Voltage Sources, Current Sources, "
                "Resistors, Inductors (with optional initial current I0), Capacitors (with optional initial voltage "
                "V0) and Magnetic Fields coils (at least one enabled coil is required by Elmer). Leaving Node p and "
                "Node n blank on every element builds a single series loop; setting Node p and Node n on every "
                "element (with '0' as ground) builds a general network with parallel branches, multiple sources and "
                "multiple coils. Coil current, voltage, resistance, impedance and inductance (mf.ICoil_1, mf.VCoil_1, "
                "mf.RCoil_1, mf.ZCoil_1, mf.LCoil_1), element currents and voltages (cir.<element>_i, cir.<element>_v) "
                "and node voltages (cir.v_<node>; complex in Frequency Domain, with real(), imag() and abs()) are "
                "Studio results. Offered in 2D Cartesian (per 1 m of depth) and 2D axisymmetric (full 2 pi turn) "
                "models; 3D models are not available. Checked against closed forms and nodal solvers: DC Ohm's law "
                "for stranded and massive coils (including the logarithmic resistance 2 pi / (sigma h ln(r2/r1)) in "
                "2D axisymmetric), axial field against Biot-Savart, axisymmetric coil inductance against Weinstein's "
                "published formula and 2 W_mag / I^2, stationary inductor (wire) and capacitor (open circuit), "
                "frequency-domain coil impedance for stranded and massive coils (low frequency and skin-depth "
                "regimes, matching circuit power Re(V conj(I))/2 against coil loss), series R-L-C resonance and "
                "current divider with a real coil, multi-source networks with parallel coils and power balance, and "
                "transient R-L and underdamped and overdamped R-L-C step responses with initial voltage and current. "
                "Not checked: time-varying sources (values are constants).",
    equation=r"$\sum I = 0,\quad \sum V = 0$"))


# =========================================================================== Laminar and Turbulent Flow
# Turbulence is Elmer's standard k-epsilon model: KESolver solves k and epsilon, FlowSolve reads the turbulent
# viscosity through the material's "Viscosity Model = ke", and walls carry Reichardt's law of the wall
# ("Wall Law" + "Boundary Layer Thickness", read by FlowSolve and by KESolver).  The constants are those of
# Launder and Spalding (1974), which are also KESolver's defaults.
KE_CONSTANTS = {"KE SigmaK": 1.0, "KE SigmaE": 1.3, "KE C1": 1.44, "KE C2": 1.92, "KE Cmu": 0.09, "KE Clip": 1.0e-6}
def SPF_TURBULENT(vis):
    properties = vis.get("__physics") or {}
    return (properties.get("turbulence_model") in ("k_epsilon", "k_omega_sst")
            and properties.get("__flow_backend") != "openfoam")


def SPF_KE(vis):
    properties = vis.get("__physics") or {}
    return properties.get("turbulence_model") == "k_epsilon" and properties.get("__flow_backend") != "openfoam"


def SPF_SST(vis):
    properties = vis.get("__physics") or {}
    return properties.get("turbulence_model") == "k_omega_sst" and properties.get("__flow_backend") != "openfoam"


def _spf_model(node) -> str:
    ph = node if node.kind.startswith("physics.") else node.ancestor("physics.")
    return str(ph.get("turbulence_model", "laminar")) if ph is not None else "laminar"


def _spf_turbulent(node) -> bool:
    return _spf_model(node) in ("k_epsilon", "k_omega_sst")


def _spf_sst(node) -> bool:
    return _spf_model(node) == "k_omega_sst"


def _spf_need(n, key, what):
    v = str(n.get(key, "") or "").strip()
    if not v:
        from .sif import SifError
        name = "k-omega SST" if _spf_sst(n) else "k-epsilon"
        raise SifError(f"{n.label}: the {name} model needs {what}")
    return v


def _spf_fp(n, ctx, d):
    out = {"Density": ctx.matval(n, "rho", d), "Viscosity": ctx.matval(n, "mu", d)}
    model = _spf_model(n)
    if model == "k_epsilon":
        out.update({"Viscosity Model": "ke", **KE_CONSTANTS})
    elif model == "k_omega_sst":
        # Elmer's SSTKomega and MaterialModels use built-in Menter SST constants; KE keywords have no effect.
        out["Viscosity Model"] = "sst k-omega"
    return out


def _spf_auto_init_turbulence(ph, ctx):
    """Derive initial (k, epsilon, omega) from the fastest enabled inlet's turbulence settings.

    Falls back to (1e-3, 1e-3, 1.0) when no inlet yields finite positive speed, intensity and length scale.
    """
    from . import units
    from .sif import SifError
    cmu = KE_CONSTANTS["KE Cmu"]
    best = None
    for inl in (ph.children if ph is not None else ()):
        if not inl.enabled or inl.kind != "spf.inlet":
            continue
        itype = inl.get("type", "velocity")
        try:
            if itype == "pressure":
                speed_expr = str(inl.get("Uref", "") or "").strip()
            elif itype in INLET_RATE_UNITS:
                speed_expr = _spf_rate_speed(inl, ctx, warn=False)
            elif inl.get("spec", "normal") == "normal":
                speed_expr = str(inl.get("U0", "") or "").strip()
            else:
                speed_expr = "sqrt(" + "+".join(f"({inl.get(f'u{c}', '0')})^2" for c in "xyz"[:ctx.sdim]) + ")"
            i_expr = str(inl.get("turb_I", "") or "").strip()
            l_expr = str(inl.get("turb_L", "") or "").strip()
            if not speed_expr or not i_expr or not l_expr:
                continue
            u_val = float(complex(units.evaluate(ctx._inline_funcs(ctx._expand(speed_expr)), ctx.params)).real)
            i_val = float(complex(units.evaluate(ctx._inline_funcs(ctx._expand(i_expr)), ctx.params)).real)
            l_val = float(complex(units.evaluate(ctx._inline_funcs(ctx._expand(l_expr)), ctx.params)).real)
        except (TypeError, ValueError, ZeroDivisionError, SifError):
            continue
        if not (math.isfinite(u_val) and math.isfinite(i_val) and math.isfinite(l_val)):
            continue
        if u_val <= 0.0 or i_val <= 0.0 or l_val <= 0.0:
            continue
        if best is None or u_val > best[0]:
            best = (u_val, i_val, l_val)
    if best is None:
        return 1e-3, 1e-3, 1.0
    u_val, i_val, l_val = best
    k0 = 1.5 * (u_val * i_val) ** 2
    ep0 = (cmu ** 0.75) * (k0 ** 1.5) / l_val
    om0 = math.sqrt(k0) / ((cmu ** 0.25) * l_val)
    if not (math.isfinite(k0) and k0 > 0.0 and math.isfinite(ep0) and ep0 > 0.0 and math.isfinite(om0) and om0 > 0.0):
        return 1e-3, 1e-3, 1.0
    return k0, ep0, om0


def _spf_init(n, ctx, d):
    out = {**{f"Velocity {i + 1}": ctx.value(n.get(f"u{c}", "0")) for i, c in enumerate("xyz"[:ctx.sdim])},
           "Pressure": ctx.value(n.get("p0", "0"))}
    model = _spf_model(n)
    if model not in ("k_epsilon", "k_omega_sst"):
        return out
    k_raw = str(n.get("k0", "") or "").strip()
    d_key = "om0" if model == "k_omega_sst" else "ep0"
    d_raw = str(n.get(d_key, "") or "").strip()
    auto_k = auto_d = None
    if not k_raw or not d_raw:
        auto_k, auto_ep, auto_om = _spf_auto_init_turbulence(n.parent, ctx)
        auto_d = auto_om if model == "k_omega_sst" else auto_ep
    out["Kinetic Energy"] = ctx.value(k_raw) if k_raw else float(auto_k)
    # Elmer's SSTKomega stores specific dissipation omega in the variable named "Kinetic Dissipation".
    out["Kinetic Dissipation"] = ctx.value(d_raw) if d_raw else float(auto_d)
    return out


def _spf_wall(n, ctx, d=None):
    if n.get("cond", "noslip") != "noslip":
        return {"Normal-Tangential Velocity": True, "Velocity 1": 0.0}
    if not _spf_turbulent(n):
        return {f"Velocity {i + 1}": 0.0 for i in range(ctx.sdim)}
    # wall functions: the boundary lies in the logarithmic layer, a distance delta_w off the physical wall; the
    # flow does not cross it and Reichardt's law gives the wall shear stress, k and epsilon/omega there.
    # For k-omega SST, DistanceSolver1 also requires Wall Distance = delta_w on wall-function boundaries
    # (as in Elmer's Step_sst-kw-wf.sif), not 0, so the wall-distance field starts at delta_w.
    kws = {"Normal-Tangential Velocity": True, "Velocity 1": 0.0, "Wall Law": True}
    dw = str(n.get("delta_w", "") or "").strip()
    if dw:
        kws["Boundary Layer Thickness"] = ctx.value(dw)
        if _spf_sst(n):
            kws["Wall Distance"] = ctx.value(dw)
    elif not bool(n.meta.get("default")):
        from .sif import SifError
        name = "k-omega SST" if _spf_sst(n) else "k-epsilon"
        raise SifError(f"{n.label}: the {name} model needs delta_w (wall distance) on a No slip wall "
                       "(wall functions)")
    return kws


feature("spf.fp", "Fluid Properties", "fp", "feature_domain", "domain", "material", _spf_fp, default=True,
        props=matprop_props(["rho", "mu"], "Fluid Properties"),
        equation=r"$\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = \nabla\cdot[-p\mathbf{I}+\mu(\nabla\mathbf{u}+\nabla\mathbf{u}^T)] + \mathbf{F},\ \nabla\cdot\mathbf{u}=0$")
feature("spf.init", "Initial Values", "init", "initial_values", "domain", "ic", _spf_init,
        default=True, props=[*vec_props("u", "Velocity field", "m/s", "Initial Values"),
                             Prop("p0", "Pressure:", default="0", unit="Pa", section="Initial Values", symbol="p"),
                             Prop("k0", "Turbulent kinetic energy:", default="", unit="m^2/s^2",
                                  section="Initial Values", symbol="k", visible=SPF_TURBULENT,
                                  tip="Empty: computed from the inlet turbulence settings (3/2·(U·I)²), or 1e-3 if "
                                      "no inlet sets them. Enter a positive value to override."),
                             Prop("ep0", "Turbulent dissipation rate:", default="", unit="m^2/s^3",
                                  section="Initial Values", symbol="ε", visible=SPF_KE,
                                  tip="Empty: computed from the inlet turbulence settings (0.09^(3/4)·k^(3/2)/L), or "
                                      "1e-3 if no inlet sets them. Enter a positive value to override."),
                             Prop("om0", "Specific dissipation rate:", default="", unit="1/s",
                                  section="Initial Values", symbol="ω", visible=SPF_SST,
                                  tip="Empty: computed from the inlet turbulence settings (sqrt(k)/(0.09^(1/4)·L)), "
                                      "or 1 if no inlet sets them. Enter a positive value to override.")])
feature("spf.wall", "Wall", "wall", "default_feature", "boundary", "bc", _spf_wall,
        default=True, props=[Prop("cond", "Wall condition:", "choice", "noslip",
                                  choices=[("noslip", "No slip"), ("slip", "Slip")], section="Boundary Condition",
                                  tip="With a RANS turbulence model a No slip wall uses wall functions."),
                             Prop("delta_w", "Wall distance:", default="", unit="m", section="Wall Functions",
                                  symbol="δ_w",
                                  visible=lambda p: SPF_TURBULENT(p) and p.get("cond", "noslip") == "noslip",
                                  tip="Wall functions (k-epsilon / k-omega SST): the boundary of the model lies this "
                                      "far off the physical wall, in the logarithmic layer. Choose it so that "
                                      "δ_w·u_τ/ν is between about 30 and 300. With k-epsilon the first element on the "
                                      "wall should be at most 1.5 times as thick as δ_w: use Boundary Layers in the "
                                      "mesh.")],
        equation=r"$\mathbf{u} = \mathbf{0}$")


INLET_RATE_UNITS = {"volume_rate": "m^3/s", "mass_rate": "kg/s"}


def inlet_rate_value(node, ctx):
    """A positive rate for the entire inlet group, evaluated once per parameter case."""
    from . import units
    from .sif import SifError

    key = node.get("type")
    raw = str(node.get(key) or "")
    expression = ctx._inline_funcs(ctx._expand(raw))
    try:
        dimension, pure, warnings = units.expr_dims(expression, units.parameter_dims(ctx.model.parameter_rows()))
        if warnings:
            raise ValueError("; ".join(warnings))
        if dimension is not None and not pure and dimension != units.unit_dims(INLET_RATE_UNITS[key]):
            raise ValueError(f"expected a rate in {INLET_RATE_UNITS[key]}")
        value = float(units.evaluate(expression, ctx.params))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("enter a positive finite rate into the fluid domain")
    except (TypeError, ValueError) as exc:
        raise SifError(f"{node.label}: {exc}.") from exc
    return value


def _spf_rate_speed(n, ctx, *, warn: bool = True):
    from .sif import SifError, _entities, _features
    from . import units

    ph = n.parent
    domains = set(_entities(ctx, ph, "domain"))
    boundaries = set(_entities(ctx, n, "boundary"))
    if not boundaries:
        raise SifError(f"{n.label}: select at least one exterior inlet boundary.")
    adjacency = ctx.geo.adj_up["boundary"]
    adjacent = [domains.intersection(adjacency.get(b, ())) for b in boundaries]
    if any(len(a) != 1 for a in adjacent):
        raise SifError(f"{n.label}: select boundaries with exactly one adjacent flow domain.")
    for other in _features(ph, "boundary"):
        if other is not n and not other.meta.get("default") and boundaries.intersection(
                _entities(ctx, other, "boundary")):
            raise SifError(f"{n.label} overlaps {other.label}. Use disjoint flow boundary conditions.")
    areas = ctx.geo.revolved_boundary_measure if ctx.axi else ctx.geo.measure["boundary"]
    area = sum(areas.get(b, float("nan")) for b in boundaries)
    if not math.isfinite(area) or area <= 0:
        raise SifError(f"{n.label}: selected inlet area is invalid.")
    rate = inlet_rate_value(n, ctx)
    if n.get("type") == "mass_rate":
        densities = []
        for d in sorted(set.union(*adjacent)):
            fp = next((f for f in reversed(ph.children) if f.enabled and f.kind == "spf.fp" and
                       d in _entities(ctx, f, "domain")), None)
            if fp is None:
                raise SifError(f"{n.label}: domain {d} has no Fluid Properties.")
            try:
                expression = ctx._inline_funcs(ctx._expand(ctx._mat_expr(fp, "rho", d)))
                densities.append(float(units.evaluate(expression, ctx.params)))
            except (TypeError, ValueError) as exc:
                raise SifError(f"{n.label}: mass flow requires constant density at the selected inlets.") from exc
        density = densities[0]
        if not math.isfinite(density) or density <= 0 or any(
                not math.isclose(rho, density, rel_tol=1e-12) for rho in densities):
            raise SifError(f"{n.label}: mass flow requires one positive constant density across the inlet group.")
        rate /= density
    speed = rate / area
    if not math.isfinite(speed):
        raise SifError(f"{n.label}: the specified flow and area do not yield a finite inlet velocity.")
    if _spf_turbulent(n):
        note = "On curved inlets, check the integrated mesh flux if the mesh approximates the CAD area."
    else:
        note = ("On no-slip walls shared inlet nodes stay at zero velocity, so the integrated mesh flux is "
                "lower until the mesh is refined.")
    if warn:
        ctx.warnings.append(f"{n.label}: prescribed normal speed {speed:.6g} m/s from the nominal inlet rate "
                            f"and CAD area {area:.6g} m². {note}")
    return repr(speed)


def _spf_inlet_turbulence(n, ctx, normal_speed=None):
    """Inlet turbulence from intensity I and length scale L:
    k = 3/2 (U I)^2,  epsilon = C_mu^(3/4) k^(3/2) / L,  omega = sqrt(k) / (C_mu^(1/4) L)."""
    if n.get("type", "velocity") == "pressure":
        speed = _spf_need(n, "Uref", "a reference velocity at a pressure inlet")
    elif normal_speed is not None:
        speed = normal_speed
    else:
        speed = "sqrt(" + "+".join(f"({n.get(f'u{c}', '0')})^2" for c in "xyz"[:ctx.sdim]) + ")"
    k = f"1.5*(({speed})*({_spf_need(n, 'turb_I', 'a turbulence intensity at the inlet')}))^2"
    length = _spf_need(n, "turb_L", "a turbulence length scale at the inlet")
    cmu = KE_CONSTANTS["KE Cmu"]
    if _spf_sst(n):
        diss = f"sqrt({k})/({cmu ** 0.25!r}*({length}))"
    else:
        diss = f"{cmu ** 0.75!r}*({k})^1.5/({length})"
    return {"Kinetic Energy": ctx.value(k), "Kinetic Dissipation": ctx.value(diss),
            "__turb_dissipation__": (diss, length)}                 # limited near a wall by sif._limit_inlet_length


def _spf_inlet(n, ctx, d=None):
    normal_speed = (_spf_rate_speed(n, ctx) if n.get("type") in INLET_RATE_UNITS else
                    n.get("U0", "0") if n.get("spec", "normal") == "normal" else None)
    turb = _spf_inlet_turbulence(n, ctx, normal_speed) if _spf_turbulent(n) else {}
    if n.get("type", "velocity") == "pressure":
        return {"External Pressure": ctx.value(n.get("p0")), **turb}
    if normal_speed is not None:
        out = {"Normal-Tangential Velocity": True, "Velocity 1": ctx.value(f"-({normal_speed})"),
               "__normal_speed__": str(normal_speed)}
        for i in range(1, ctx.sdim):
            out[f"Velocity {i + 1}"] = 0.0
        return {**out, **turb}
    return {**{f"Velocity {i + 1}": ctx.value(n.get(f"u{c}", "0")) for i, c in enumerate("xyz"[:ctx.sdim])}, **turb}


feature("spf.inlet", "Inlet", "inl", "flow_inlet", "boundary", "bc", _spf_inlet,
        props=[Prop("type", "Boundary condition:", "choice", "velocity",
                    choices=[("velocity", "Velocity"), ("pressure", "Pressure"),
                             ("volume_rate", "Volumetric flow rate"), ("mass_rate", "Mass flow rate")],
                    section="Boundary Condition"),
               *[Prop(key, label, default="", unit=unit, section="Flow Rate",
                      visible=lambda p, k=key: p.get("type") == k,
                      tip="Total into this inlet group. In planar 2D the rate is for one metre of depth. "
                          "Enter units in brackets, e.g. 60[L/min] or 360[kg/h].")
                 for (key, unit), label in zip(INLET_RATE_UNITS.items(), ("Volumetric flow rate:", "Mass flow rate:"))],
               Prop("spec", "Specification:", "choice", "normal",
                    choices=[("normal", "Normal inflow velocity"), ("field", "Velocity field")], section="Velocity",
                    visible=lambda p: p.get("type", "velocity") == "velocity"),
               Prop("U0", "Normal inflow velocity:", default="0.1", unit="m/s", section="Velocity", symbol="U₀",
                    visible=lambda p: p.get("type", "velocity") == "velocity" and p.get("spec", "normal") == "normal"),
               *[Prop(f"u{c}", f"u0 {c}:", default="0", unit="m/s", section="Velocity",
                      visible=(lambda cc: (lambda p: p.get("type", "velocity") == "velocity" and p.get("spec") == "field"
                                           and (cc != "z" or p.get("__sdim", 3) == 3)))(c)) for c in "xyz"],
               Prop("p0", "Pressure:", default="0", unit="Pa", section="Pressure Conditions", symbol="p₀",
                    visible=lambda p: p.get("type") == "pressure"),
               Prop("turb_I", "Turbulence intensity:", default="0.05", unit="1", section="Turbulence Conditions",
                    symbol="I", visible=SPF_TURBULENT,
                    tip="k-epsilon model: the inflow carries k = 3/2·(U·I)², with U the inflow speed"),
               Prop("turb_L", "Turbulence length scale:", default="", unit="m", section="Turbulence Conditions",
                    symbol="L", visible=SPF_TURBULENT,
                    tip="k-epsilon model: the inflow carries ε = 0.09^(3/4)·k^(3/2)/L. About 7 % of the hydraulic "
                        "diameter for a fully developed duct flow. With Elmer in 2D it is limited next to a wall "
                        "to 0.41 times the distance to it."),
               Prop("Uref", "Reference velocity:", default="", unit="m/s", section="Turbulence Conditions",
                    symbol="U", visible=lambda p: SPF_TURBULENT(p) and p.get("type") == "pressure",
                    tip="k-epsilon model: the speed U that the turbulence intensity refers to at a pressure inlet")],
        equation=r"$\mathbf{u} = -U_0\mathbf{n}$")
def _spf_outlet(n, ctx, d=None):
    out = {"External Pressure": ctx.value(n.get("p0"))} if str(n.get("p0", "0")).strip() not in ("0", "0[Pa]") else {}
    if n.get("normal", False):
        # the flow leaves along the normal: the tangential velocity components vanish
        out["Normal-Tangential Velocity"] = True
        for i in range(1, ctx.sdim):
            out[f"Velocity {i + 1}"] = 0.0
    return out


feature("spf.outlet", "Outlet", "out", "flow_outlet", "boundary", "bc", _spf_outlet,
        props=[Prop("p0", "Pressure:", default="0", unit="Pa", section="Pressure Conditions", symbol="p₀"),
               Prop("normal", "Normal flow", "bool", False, section="Pressure Conditions",
                    tip="The tangential velocity is zero at the outlet: a parallel outflow, which keeps a fully "
                        "developed profile undisturbed up to the outlet")],
        equation=r"$[-p\mathbf{I}+\mathbf{K}]\mathbf{n} = -p_0\mathbf{n}$")
feature("spf.symmetry", "Symmetry", "sym", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Normal-Tangential Velocity": True, "Velocity 1": 0.0},
        equation=r"$\mathbf{u}\cdot\mathbf{n} = 0$")
feature("spf.open", "Open Boundary", "open", "feature_boundary", "boundary", "bc", None,
        equation=r"$[-p\mathbf{I}+\mathbf{K}]\mathbf{n} = \mathbf{0}$")
def _spf_vf(n, ctx, d):
    """FlowSolve's "Flow Bodyforce" is a force per unit mass (it multiplies it by the density): F/rho, with the
    density of the Fluid Properties of that domain."""
    from .sif import _entities
    ph = n.ancestor("physics.")
    fp = next((f for f in reversed(ph.children) if f.kind == "spf.fp" and f.enabled
               and d in _entities(ctx, f, "domain")), None)
    if fp is None:
        from .sif import SifError
        raise SifError(f"{n.label}: domain {d} has no Fluid Properties")
    rho = ctx.matnum(fp, "rho", d, src_key="rho_src")
    return {f"Flow Bodyforce {i + 1}": ctx.value(f"({n.get(f'F{c}', '0')})/({rho})")
            for i, c in enumerate("xyz"[:ctx.sdim])}


feature("spf.vf", "Volume Force", "vf", "feature_domain", "domain", "bodyforce", _spf_vf,
        props=vec_props("F", "F", "N/m^3", "Volume Force"), equation=r"$\mathbf{F}$")
# gravity is already a force per unit mass
feature("spf.gravity", "Gravity", "grav", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {f"Flow Bodyforce {i + 1}": ctx.value(n.get("g" + c, "0"))
                           for i, c in enumerate("xyz"[:ctx.sdim])},
        props=vec_props("g", "g", "m/s^2", "Gravity", ("0", "-g_const", "0")),
        equation=r"$\mathbf{F} = \rho\mathbf{g}$")


def _spf_solvers(ph, ctx):
    d = ctx.sdim
    s = {"Equation": "Navier-Stokes", "Procedure": ("FlowSolve", "FlowSolver"),
         "Variable": f"Flow Solution[Velocity:{d} Pressure:1]", "Stabilize": True}
    if ph.get("stokes", False):
        ctx.equation_extra["NS Convect"] = False
    model = _spf_model(ph)
    if not _spf_turbulent(ph):
        s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 30), tol=1e-6, newton_after=5, relax=1.0)))
        return [s]
    from . import units
    from .sif import SifError
    if ctx.axi:
        # NavierStokesWallLaw (NavierStokes.F90, Elmer 9.0 to 26.2.1 and devel of December 2026) integrates over the
        # boundary without the radius: the wall shear stress comes out 1/r times too large (r in m), 200 times in
        # a pipe of 5 mm.  For SST, SSTKomega.F90 also leaves strain and vorticity unset outside Cartesian coordinates.
        raise SifError(f"{ph.label}: turbulent flow in a 2D axisymmetric model is not available with Elmer, because its "
                       "wall function leaves out the radius and the wall friction comes out wrong. Use the OpenFOAM "
                       "backend instead")
    if model == "k_omega_sst":
        if ph.get("stokes", False):
            raise SifError(f"{ph.label}: the k-omega SST model and Stokes flow exclude each other")
        if ctx.sdim == 3:
            raise SifError(f"{ph.label}: k-omega SST on Elmer is verified for 2D planar models only (not 3D); "
                           "use the OpenFOAM backend for 3D turbulent flow")
        if ctx.step.kind != "study.stationary":
            raise SifError(f"{ph.label}: k-omega SST on Elmer is verified for stationary studies only; "
                           "use the OpenFOAM backend for time-dependent turbulent flow")
    else:
        if ph.get("stokes", False):
            raise SifError(f"{ph.label}: the k-epsilon model and Stokes flow exclude each other")
        if ctx.step.kind != "study.stationary" or ctx.sdim == 3:
            raise SifError(f"{ph.label}: the k-epsilon model is verified for stationary studies in 2D planar models "
                           "only")
    try:
        relax = float(units.evaluate(str(ph.get("turb_relax", "0.25") or "0.25")))
        iters = int(ph.get("turb_iters", 2500) or 2500)
    except Exception as exc:
        raise SifError(f"{ph.label}: {exc}") from exc
    if not 0.0 < relax <= 1.0 or iters < 1:
        raise SifError(f"{ph.label}: the under-relaxation factor must lie in (0, 1] and the iteration count be positive")
    # segregated iteration as in Elmer's own turbulence cases (Step_ke, Step_sst-kw-wf, diffuser_sst): the
    # turbulence solve comes FIRST so the turbulent viscosity is current when the momentum equation is solved;
    # one under-relaxed solve of the flow and of the turbulence per coupling (steady-state) iteration.
    turb_nl = nonlin(maxit=1, tol=1e-6, newton_after=20, relax=relax)
    ns_nl = nonlin(maxit=1, tol=1e-6, newton_after=10, relax=relax)
    # Picard iterations to the end.  Elmer keeps its Newton switch between the coupling iterations (a saved variable in
    # FlowSolve), so once the damped change of the flow fell below 1e-3, every later solve was a Newton step with the
    # turbulent viscosity held fixed.  Behind a step k-omega SST then ran away on three of eight models, to an error
    # from InvertMatrix; with Picard iterations all of them settle, on Elmer 9.0 and 26.2.1.
    for nl in (turb_nl, ns_nl):
        nl.update({"Nonlinear System Newton After Iterations": 100000, "Nonlinear System Newton After Tolerance": 0.0})
    s.update(ctx.solver_settings(ph, dict(ns_nl)))
    s["__coupling_min__"] = iters
    # measured on the channel (Elmer 9.0): 1e-5 converges in ~390 steady-state iterations, 1e-6 stalls near 1e-4
    # and runs the whole 2500-iteration budget, so a study asking for less than 1e-5 gets 1e-5 (with a warning)
    s["__coupling_tol_min__"] = 1e-5
    if model == "k_omega_sst":
        dist = {"Equation": "Distance", "Procedure": ("DistanceSolve", "DistanceSolver1"),
                "Variable": '"Wall Distance"', "Exec Solver": "Before Simulation"}
        sst = {"Equation": "SST K-Omega", "Procedure": ("SSTKomega", "SSTKomega"),
               "Variable": "ko[Kinetic Energy:1 Kinetic Dissipation:1]", "Stabilization Method": "Stabilized"}
        sst.update(ctx.solver_settings(ph, dict(turb_nl)))
        return [dist, sst, s]
    # "Stabilization Method": Elmer 9.0's KESolver only tests for the string 'bubbles' (absent keyword = bubbles
    # ON); any other value selects plain Galerkin. Elmer's reference Step_ke uses Bubbles, but with Bubbles this
    # channel diverged on Elmer 9.0 (NaN in the solution norm), so "Stabilized" is emitted to get plain Galerkin,
    # the setup the log-law test was verified with. On current Elmer devel the same value selects KESolver's
    # SUPG option (GetStabilizeFlag); that is not verified here.
    ke = {"Equation": "K-Epsilon", "Procedure": ("KESolver", "KESolver"),
          "Variable": "K-eps[Kinetic Energy:1 Kinetic Dissipation:1]", "Stabilization Method": "Stabilized"}
    ke.update(ctx.solver_settings(ph, dict(turb_nl)))
    return [ke, s]


define_physics(PhysicsDef(
    "spf", "Single-Phase Flow", "physics_spf", "Fluid Flow", "Single-Phase Flow",
    depvars={"u": ("Velocity 1", "Velocity field, x component", "m/s"),
             "v": ("Velocity 2", "Velocity field, y component", "m/s"),
             "w": ("Velocity 3", "Velocity field, z component", "m/s"),
             "p": ("Pressure", "Pressure", "Pa")},
    defaults=[("spf.fp", "domain"), ("spf.init", "domain"), ("spf.wall", "boundary")],
    domain=["spf.fp", "spf.vf", "spf.gravity", "spf.init"],
    boundary=["spf.wall", "spf.inlet", "spf.outlet", "spf.symmetry", "spf.open"],
    mat_props=["rho", "mu"], solvers=_spf_solvers, order="1",
    plots=lambda ph, sd, st: [
        {"label": "Velocity (spf)", "type": "slice" if sd == 3 else "surface", "expr": "U", "cmap": "RainbowLight", "dims": sd},
        {"label": "Pressure (spf)", "type": "surface" if sd == 3 else "contour", "expr": "p", "cmap": "RainbowLight", "dims": sd}],
    description="Incompressible single-phase Navier-Stokes flow. Starts with the laminar model. "
                "OpenFOAM and Elmer use the same flow interface and study steps.",
    equation=r"$\rho\frac{\partial\mathbf{u}}{\partial t}+\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = \nabla\cdot[-p\mathbf{I}+\mu(\nabla\mathbf{u}+\nabla\mathbf{u}^T)]+\mathbf{F},\ \ \nabla\cdot\mathbf{u}=0$"),
    extra_props=[Prop("stokes", "Neglect inertial term (Stokes flow)", "bool", False, section="Physical Model",
                      visible=lambda p: p.get("turbulence_model", "laminar") == "laminar" or p.get("stokes")),
                 Prop("turbulence_model", "Flow model:", "choice", "laminar",
                      choices=[("laminar", "Laminar (none)"), ("k_epsilon", "RANS k-epsilon (kEpsilon)"),
                               ("k_omega_sst", "RANS k-omega SST (kOmegaSST)")],
                      section="Physical Model",
                      tip="A Reynolds-averaged model with wall functions. k-epsilon and k-omega SST: Elmer (KESolver, "
                          "SSTKomega; stationary studies, 2D planar) and OpenFOAM."),
                 Prop("turb_intensity", "Turbulence intensity:", "expr", "0.05", section="OpenFOAM Turbulence",
                      symbol="I", tip="OpenFOAM backend. Fraction of the inflow speed (0.05 = 5 %). Sets the inlet "
                                      "k = 1.5 (U I)^2.",
                      visible=lambda p: p.get("turbulence_model", "laminar") != "laminar"
                          and p.get("__flow_backend") != "elmer"),
                 Prop("turb_length", "Turbulence length scale:", "expr", "", unit="m", section="OpenFOAM Turbulence",
                      symbol="L", tip="OpenFOAM backend. Sets the inlet epsilon = Cmu^0.75 k^1.5 / L and "
                                      "omega = sqrt(k) / (Cmu^0.25 L). Empty: 7 % of the inlet's hydraulic length "
                                      "(the channel height in 2D, the hydraulic diameter in 3D).",
                      visible=lambda p: p.get("turbulence_model", "laminar") != "laminar"
                          and p.get("__flow_backend") != "elmer"),
                 Prop("turb_relax", "Under-relaxation factor:", default="0.25", section="Elmer Turbulence",
                      visible=lambda p: p.get("turbulence_model", "laminar") in ("k_epsilon", "k_omega_sst")
                          and p.get("__flow_backend") != "openfoam",
                      tip="Elmer backend. Of the flow and of the turbulence solve in every segregated iteration. "
                          "Lower it when the iterations swing without settling. A damping factor other than 1 in "
                          "the study's Solver Configurations takes its place."),
                 Prop("turb_iters", "Segregated iterations:", "int", 2500, section="Elmer Turbulence",
                      visible=lambda p: p.get("turbulence_model", "laminar") in ("k_epsilon", "k_omega_sst")
                          and p.get("__flow_backend") != "openfoam",
                      tip="Elmer backend. Largest number of flow and turbulence solves in turn. A well-posed "
                          "turbulent case can need hundreds to a few thousand iterations to reach Elmer's own "
                          "1e-4..1e-5 coupling tolerance. The study's Max coupling iterations applies instead when "
                          "larger.")])

# =========================================================================== Pressure Acoustics, Frequency Domain
feature("acpr.pam", "Pressure Acoustics", "pam", "feature_domain", "domain", "material",
        lambda n, ctx, d: {"Sound Speed": ctx.matval(n, "c", d), "Density": ctx.matval(n, "rho", d)}, default=True,
        props=matprop_props(["c", "rho"], "Pressure Acoustics Model"),
        equation=r"$\nabla\cdot\left(-\frac{1}{\rho}\nabla p\right) - \frac{\omega^2 p}{\rho c^2} = 0$")
feature("acpr.init", "Initial Values", "init", "initial_values", "domain", "ic", lambda n, ctx, d: {}, default=True)
feature("acpr.hard", "Sound Hard Boundary (Wall)", "shb", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$-\mathbf{n}\cdot\left(-\frac{1}{\rho}\nabla p\right) = 0$")
feature("acpr.soft", "Sound Soft Boundary", "ssb", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Pressure Wave 1": 0.0, "Pressure Wave 2": 0.0}, equation=r"$p = 0$")
feature("acpr.pressure", "Pressure", "pr", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Pressure Wave 1": ctx.value(n.get("p0")), "Pressure Wave 2": 0.0},
        props=[Prop("p0", "Pressure:", default="1[Pa]", unit="Pa", section="Pressure", symbol="p₀")],
        equation=r"$p = p_0$")
feature("acpr.nacc", "Normal Acceleration", "nacc", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Wave Flux 1": ctx.value(f"({ctx.matnum(n, 'rho', None, src_key='rho_src', boundary=True)})*({n.get('an', '0')})"),
                                "Wave Flux 2": 0.0},
        props=[Prop("an", "Inward normal acceleration:", default="1", unit="m/s^2", section="Normal Acceleration", symbol="aₙ"),
               *matprop_props(["rho"], "Density")],
        equation=r"$-\mathbf{n}\cdot\left(-\frac{1}{\rho}\nabla p\right) = a_n$")
feature("acpr.imp", "Impedance", "imp", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Wave Impedance 1": ctx.value(f"({n.get('Z', '1')})/({ctx.matnum(n, 'rho', None, src_key='rho_src', boundary=True)})"),
                                "Wave Impedance 2": 0.0},
        props=[Prop("Z", "Acoustic impedance:", default="415[Pa*s/m]", unit="Pa*s/m", section="Impedance", symbol="Zᵢ"),
               *matprop_props(["rho"], "Density")],
        equation=r"$-\mathbf{n}\cdot\left(-\frac{1}{\rho}\nabla p\right) = -\frac{i\omega p}{Z_i}$")
feature("acpr.pwr", "Plane Wave Radiation", "pwr", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Plane Wave BC": True},
        equation=r"$-\mathbf{n}\cdot\left(-\frac{1}{\rho}\nabla p\right) + \frac{i k}{\rho}p = 0$")


def _acpr_swr(n, ctx, d=None):
    """Spherical (3D, axisymmetric) or cylindrical (2D) wave radiation as an equivalent impedance:
    dp/dn = -(ik + b/r) p  <=>  Z/rho = c (k^2 r^2 + i b k r) / (b^2 + k^2 r^2), b = 1 or 1/2."""
    if ctx.freq_expr is None:
        from .sif import SifError
        raise SifError(f"{n.label}: wave radiation needs a Frequency Domain study step")
    c = ctx.matnum(n, "c", None, boundary=True)
    if ctx.axi:
        r, b = f"sqrt(r^2+(z-({n.get('z0', '0')}))^2)", "1"
    elif ctx.sdim == 3:
        r, b = f"sqrt((x-({n.get('x0', '0')}))^2+(y-({n.get('y0', '0')}))^2+(z-({n.get('z0', '0')}))^2)", "1"
    else:
        r, b = f"sqrt((x-({n.get('x0', '0')}))^2+(y-({n.get('y0', '0')}))^2)", "0.5"
    kr = f"(2*pi*freq/({c})*{r})"
    den = f"(({b})^2+{kr}^2)"
    out = {"Wave Impedance 1": ctx.value(f"({c})*{kr}^2/{den}"),
           "Wave Impedance 2": ctx.value(f"({c})*({b})*{kr}/{den}")}
    if n.get("incident", "none") == "plane":
        # total-field formulation: the scattered part p - p_i radiates, p_i = p0 exp(-i k d.x) enters.
        # dp/dn = -(ik + b/r) p + g,  g = p_i (i k (1 - d.n) + b/r),  n = (x - x0)/r
        d = INCIDENT_DIRS.get(n.get("dir", "+z"), (0, 0, 1))
        if ctx.axi:
            coords, ctr = ("0", "0", "z"), ("0", "0", n.get("z0", "0"))
            xyz = ("r", "0", "z")
        else:
            coords = ("x", "y", "z") if ctx.sdim == 3 else ("x", "y", "0")
            ctr = (n.get("x0", "0"), n.get("y0", "0"), n.get("z0", "0") if ctx.sdim == 3 else "0")
            xyz = coords
        k = f"(2*pi*freq/({c}))"
        phase = f"({k}*({'+'.join(f'({di})*({xi})' for di, xi in zip(d, xyz))}))"
        dn = "(" + "+".join(f"({di})*(({xi})-({ci}))" for di, xi, ci in zip(d, xyz, ctr)) + f")/{r}"
        a, bb = f"({b})/{r}", f"{k}*(1-{dn})"
        p0 = f"({n.get('p0', '1[Pa]')})"
        out["Wave Flux 1"] = ctx.value(f"{p0}*(cos({phase})*{a}+sin({phase})*{bb})")
        out["Wave Flux 2"] = ctx.value(f"{p0}*(cos({phase})*{bb}-sin({phase})*{a})")
    return out


INCIDENT_DIRS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}


feature("acpr.swr", "Spherical Wave Radiation", "swr", "feature_boundary", "boundary", "bc", _acpr_swr,
        props=[Prop("x0", "Source location, x:", default="0", unit="m", section="Wave Source",
                    visible=lambda p: not p.get("__axi", False)),
               Prop("y0", "Source location, y:", default="0", unit="m", section="Wave Source",
                    visible=lambda p: not p.get("__axi", False)),
               Prop("z0", "Source location, z:", default="0", unit="m", section="Wave Source",
                    visible=lambda p: p.get("__sdim", 3) == 3 or p.get("__axi", False)),
               Prop("incident", "Incident pressure field:", "choice", "none",
                    choices=[("none", "None"), ("plane", "Plane wave")], section="Incident Pressure Field"),
               Prop("p0", "Pressure amplitude:", default="1[Pa]", unit="Pa", section="Incident Pressure Field",
                    symbol="p₀", visible=lambda p: p.get("incident") == "plane"),
               Prop("dir", "Wave direction:", "choice", "+z",
                    choices=[(k, f"{k} direction") for k in ("+x", "-x", "+y", "-y", "+z", "-z")],
                    section="Incident Pressure Field", visible=lambda p: p.get("incident") == "plane",
                    tip="Axisymmetric models: along the symmetry axis (+z or -z)")],
        description="Outgoing spherical (3D, axisymmetric) or cylindrical (2D) waves from the source location; "
                    "optionally an incident plane wave p_i = p0 exp(-i k d.x) for scattering (total-field formulation).",
        equation=r"$-\mathbf{n}\cdot\left(-\frac{1}{\rho}\nabla p\right) + \frac{1}{\rho}\left(ik+\frac{1}{r}\right)p = 0$")


feature("acpr.efc", "Exterior Field Calculation", "efc", "far_field", "boundary", "post", None,
        description="Kirchhoff-Helmholtz integral over the selected closed surface: the pressure anywhere outside it "
                    "(acpr.efc1.pext, acpr.efc1.Lp_pext) for grids, radiation patterns and directivity plots.",
        equation=r"$p_{ext}(\mathbf{x}) = \oint_S \left(p\,\frac{\partial G}{\partial n} - G\,\frac{\partial p}{\partial n}\right) dS,"
                 r"\quad G = \frac{e^{-ikR}}{4\pi R}$")


def _acpr_solvers(ph, ctx):
    s = {"Equation": "Helmholtz Equation", "Procedure": ("HelmholtzSolve", "HelmholtzSolver"),
         "Variable": "-dofs 2 Pressure Wave"}
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    return [s]


define_physics(PhysicsDef(
    "acpr", "Pressure Acoustics, Frequency Domain", "physics_acpr", "Acoustics", "Pressure Acoustics",
    studies=("freq",),
    depvars={"p": ("Pressure Wave 1", "Pressure (real part)", "Pa")},
    defaults=[("acpr.pam", "domain"), ("acpr.init", "domain"), ("acpr.hard", "boundary")],
    domain=["acpr.pam", "acpr.init"], boundary=["acpr.hard", "acpr.soft", "acpr.pressure", "acpr.nacc", "acpr.imp", "acpr.pwr", "acpr.swr", "acpr.efc"],
    mat_props=["c", "rho"], solvers=_acpr_solvers,
    plots=lambda ph, sd, st: [
        {"label": "Acoustic Pressure (acpr)", "type": "surface", "expr": "p_re", "cmap": "Wave", "dims": sd, "symmetric": True},
        {"label": "Sound Pressure Level (acpr)", "type": "surface", "expr": "Lp", "cmap": "RainbowLight", "dims": sd}],
    description="Time-harmonic acoustic pressure waves (Helmholtz equation). Elmer HelmholtzSolver.",
    equation=r"$\nabla\cdot\left(-\frac{1}{\rho}\nabla p\right) - \frac{k^2}{\rho}p = 0,\quad k=\frac{\omega}{c}$"))


# =========================================================================== Transport of Diluted Species (ModelPDE)
def tds_migration(model) -> bool:
    """True when a Transport of Diluted Species interface lets its species migrate in the electrolyte potential."""
    comp = model.component
    return comp is not None and any(f.kind == "tds.tp" and f.enabled and f.get("mig") and ph.enabled
                                    for ph in comp.children if ph.kind == "physics.tds" for f in ph.children)


def tds_var(ph) -> str:
    """The Elmer variable of a Transport of Diluted Species interface: Concentration for the species c, else
    Concentration_<species>.  AdvectionDiffusion prefixes its keywords with it, so that species do not collide."""
    sp = str(ph.get("species", "c") if ph is not None else "c").strip() or "c"
    return "Concentration" if sp == "c" else f"Concentration_{sp}"


def instance_variable(ph) -> tuple[str, str] | None:
    """(symbol, Elmer variable) of an interface that names its dependent variable per instance, else None."""
    pd = physics_def(ph.kind)
    if not pd.instance_var:
        return None
    sym = str(ph.get(*pd.instance_var)).strip() or pd.instance_var[1]
    return sym, (tds_var(ph) if pd.id == "tds" else sym)


def tds_stabilized(ph) -> bool:
    """True when a Transport of Diluted Species interface runs Elmer's AdvectionDiffusion with SUPG (streamline
    diffusion) rather than the Galerkin ModelPDE.  AdvectionDiffusion has no linear reaction term: an interface with
    a first-order rate constant stays Galerkin."""
    return bool(ph is not None and ph.get("stab", False)) and not any(
        f.kind == "tds.reac" and f.enabled and str(f.get("k", "0")).strip() not in ("", "0") for f in ph.children)


def _tds_velocity(n, ctx):
    """The convection velocity of a Transport Properties feature: None for the Laminar Flow field as it is (no
    migration), otherwise one expression per direction (with the migration drift), [] when there is none."""
    if n.get("usrc", "user") == "spf":
        if not n.get("mig"):
            return None
        vel = [f"u_spf_{c}" for c in "xyz"[:ctx.sdim]]
    else:
        vel = [str(n.get(f"u{c}", "0")).strip() or "0" for c in "xyz"[:ctx.sdim]]
    if n.get("mig"):
        # Nernst-Planck: the migration flux -z u_m F c grad(phil), with the Nernst-Einstein mobility u_m = D/(RT),
        # is a drift velocity -z D F/(R T) grad(phil) added to the convection (phil's gradient from its FluxSolver)
        if not any(ph.kind == "physics.cd" and ph.enabled for ph in ctx.model.component.children):
            from .sif import SifError
            raise SifError(f"{n.label}: migration needs a Secondary Current Distribution interface (its electrolyte "
                           "potential drives the ions)")
        mob = f"(({n.get('z', '1')})*({n.get('D')})*{F_CONST!r}/({R_CONST!r}*({n.get('Tm', '298.15[K]')})))"
        vel = [f"({v})-{mob}*dphild{c}" for v, c in zip(vel, "xyz")]
    return vel if any(v not in ("0", "") for v in vel) else []


def _tds_tp(n, ctx, d):
    if tds_stabilized(n.parent):
        # AdvectionDiffusion's own keyword, also the FluxSolver's coefficient (ModelPDE's Diffusion Coefficient
        # would be read by any other ModelPDE in the domain).  Convection: the Equation section (_tds_tp_eq)
        out = {f"{tds_var(n.parent)} Diffusivity": ctx.value(n.get("D"))}
        if _tds_velocity(n, ctx) is None:
            # AdvectionDiffusion looks for '<variable> Convection Field Variable' in the Equation section first and then
            # for 'Convection Field Variable' in the Material section.  Only the second is listed in SOLVER.KEYWORDS
            # (the first has the name of the variable in it), so the keyword check does not report this one.
            out["Convection Field Variable"] = "Flow Solution"
        return out
    out = {"Diffusion Coefficient": ctx.value(n.get("D")), "Time Derivative Coefficient": 1.0}
    vel = _tds_velocity(n, ctx)
    if vel is None:
        out["Convection Coefficient"] = 1.0
        for i in range(ctx.sdim):
            out[f"Convection Velocity {i + 1}"] = f"Equals Velocity {i + 1}"
    elif vel:
        out["Convection Coefficient"] = 1.0
        for i, v in enumerate(vel):
            out[f"Convection Velocity {i + 1}"] = ctx.value(v)
    return out


def _tds_tp_eq(n, ctx, d):
    """AdvectionDiffusion reads its convection from the Equation section, keyed by the variable name so that it
    cannot collide with Heat Transfer's Convection keywords in the same body."""
    if not tds_stabilized(n.parent):
        return {}
    var = tds_var(n.parent)
    out = {"Concentration Units": "Absolute Mass"}
    vel = _tds_velocity(n, ctx)
    if vel is None:
        out[f"{var} Convection"] = "Computed"
    elif vel:
        out[f"{var} Convection"] = "Constant"
        for i, v in enumerate(vel):
            out[f"{var} Convection Velocity {i + 1}"] = ctx.value(v)
    else:
        out[f"{var} Convection"] = "None"
    return out


def _tds_key(n, galerkin, stabilized):
    """ModelPDE's keyword, or AdvectionDiffusion's (a leading '*' stands for the interface's variable)."""
    if not tds_stabilized(n.parent):
        return galerkin
    return tds_var(n.parent) + stabilized[1:] if stabilized.startswith("*") else stabilized


feature("tds.tp", "Transport Properties", "tp", "feature_domain", "domain", "material", _tds_tp, default=True,
        props=[Prop("usrc", "Velocity field:", "choice", "user",
                    choices=[("user", "User defined"), ("spf", "Velocity field (spf)")], section="Convection"),
               *[Prop(f"u{c}", f"u {c}:", default="0", unit="m/s", section="Convection",
                      visible=(lambda cc: (lambda p: p.get("usrc", "user") == "user" and (cc != "z" or p.get("__sdim", 3) == 3)))(c))
                 for c in "xyz"],
               Prop("D", "Diffusion coefficient:", default="1e-9", unit="m^2/s", section="Diffusion", symbol="D_c"),
               Prop("mig", "Migration in electric field", "bool", False, section="Migration",
                    tip="Nernst-Planck transport in the electrolyte potential of the Secondary Current Distribution "
                        "interface: flux -z (D/RT) F c grad(phil) (Nernst-Einstein mobility)"),
               Prop("z", "Charge number:", default="1", unit="1", section="Migration", symbol="z",
                    visible=lambda p: bool(p.get("mig"))),
               Prop("Tm", "Temperature:", default="298.15[K]", unit="K", section="Migration", symbol="T",
                    visible=lambda p: bool(p.get("mig")))],
        equation=r"$\frac{\partial c}{\partial t} + \nabla\cdot\mathbf{J} + \mathbf{u}\cdot\nabla c = R,\quad "
                 r"\mathbf{J}=-D\nabla c - z\frac{D}{RT}F c\nabla\phi_l$")
FEATURES["tds.tp.eq"] = Feature("tds.tp", "equation", _tds_tp_eq)
feature("tds.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {tds_var(n.parent): ctx.value(n.get("c0"))}, default=True,
        props=[Prop("c0", "Concentration:", default="0", unit="mol/m^3", section="Initial Values", symbol="c")])
feature("tds.reac", "Reactions", "reac", "feature_domain", "domain", "bodyforce",
        lambda n, ctx, d: {_tds_key(n, "Field Source", "* Diffusion Source"): ctx.value(n.get("R0"))},
        props=[Prop("k", "First-order rate constant:", default="0", unit="1/s", section="Reaction Rates", symbol="k"),
               Prop("R0", "Reaction rate (source):", default="0", unit="mol/(m^3*s)", section="Reaction Rates", symbol="R₀")],
        equation=r"$R = -k\,c + R_0$")
FEATURES["tds.reac.mat"] = Feature("tds.reac", "material", lambda n, ctx, d: {"Reaction Coefficient": ctx.value(n.get("k", "0"))}
                                   if str(n.get("k", "0")).strip() not in ("", "0") else {})
feature("tds.nf", "No Flux", "nflx", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$-\mathbf{n}\cdot\mathbf{J} = 0$")
feature("tds.conc", "Concentration", "conc", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {tds_var(n.parent): ctx.value(n.get("c0"))},
        props=[Prop("c0", "Concentration:", default="1[mol/m^3]", unit="mol/m^3", section="Concentration", symbol="c₀")],
        equation=r"$c = c_0$")
feature("tds.flux", "Flux", "fl", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: ({_tds_key(n, "Field Flux", "* Flux"): ctx.value(n.get("N0"))}
                                if n.get("type", "general") == "general"
                                else {_tds_key(n, "Robin Coefficient", "Mass Transfer Coefficient"): ctx.value(n.get("kc")),
                                      _tds_key(n, "External Field", "External Concentration"): ctx.value(n.get("cb"))}),
        props=[Prop("type", "Flux type:", "choice", "general",
                    choices=[("general", "General inward flux"), ("mt", "External convection (mass transfer)")], section="Inward Flux"),
               Prop("N0", "Inward flux:", default="0", unit="mol/(m^2*s)", section="Inward Flux", symbol="J₀",
                    visible=lambda p: p.get("type", "general") == "general"),
               Prop("kc", "Mass transfer coefficient:", default="1e-5", unit="m/s", section="Inward Flux", symbol="k_c",
                    visible=lambda p: p.get("type") == "mt"),
               Prop("cb", "Bulk concentration:", default="1", unit="mol/m^3", section="Inward Flux", symbol="c_b",
                    visible=lambda p: p.get("type") == "mt")],
        equation=r"$-\mathbf{n}\cdot\mathbf{J} = J_0 + k_c(c_b - c)$")
def _tds_esc(n, ctx, d=None):
    """Electrode Surface Coupling: the species flux of an Electrode Surface's reaction, N = nu i_loc / (n F)."""
    from .sif import SifError
    tag = str(n.get("es", "")).strip()
    es = ctx.model.root.find(kind="cd.es", tag=tag) if tag else None
    if es is None:
        raise SifError(f"{n.label}: choose the Electrode Surface (Current Distribution) whose reaction it couples")
    if es.parent.get("dist", "secondary") == "primary" or es.get("kin", "bv") == "primary":
        raise SifError(f"{n.label}: {es.label} has no kinetics (primary condition); give it an electrode kinetics "
                       "expression so the reaction current is known on the boundary")
    i, _di = cd_kinetics(es)
    flux = f"({n.get('nu', '1')})*({sub_eta(i, cd_eta(es))})/(({n.get('nel', '1')})*{F_CONST!r})"
    return {_tds_key(n, "Field Flux", "* Flux"): ctx.value(flux)}


feature("tds.esc", "Electrode Surface Coupling", "esc", "feature_boundary", "boundary", "bc", _tds_esc,
        props=[Prop("es", "Electrode surface (name of a Current Distribution feature):", "string", "es1",
                    section="Electrode Surface", tip="e.g. es1; its kinetics give the local current density i_loc"),
               Prop("nu", "Stoichiometric coefficient:", default="1", unit="1", section="Stoichiometry", symbol="ν",
                    tip="Moles of this species released into the electrolyte per mole of reaction in the anodic "
                        "direction (negative if consumed)"),
               Prop("nel", "Number of participating electrons:", default="2", unit="1", section="Stoichiometry",
                    symbol="n")],
        description="Species flux from the electrode reaction of a Current Distribution interface: Faraday's law.",
        equation=r"$-\mathbf{n}\cdot\mathbf{J} = \frac{\nu\, i_{loc}}{n F}$")
feature("tds.sym", "Symmetry", "sym", "feature_boundary", "boundary", "bc", None, equation=r"$-\mathbf{n}\cdot\mathbf{J} = 0$")
feature("tds.outflow", "Outflow", "out", "feature_boundary", "boundary", "bc", None,
        equation=r"$-\mathbf{n}\cdot D\nabla c = 0$")


def _tds_solvers(ph, ctx):
    var = tds_var(ph)
    sp = "" if var == "Concentration" else f" {var[len('Concentration_'):]}"
    if tds_stabilized(ph):
        # streamline-upwind Petrov-Galerkin: consistent stabilization of convection-dominated transport.  (Elmer's
        # residual-free bubbles diverged on a quadrilateral strip with a near-zero migration velocity.)
        s = {"Equation": f"Diluted Species{sp}", "Procedure": ("AdvectionDiffusion", "AdvectionDiffusionSolver"),
             "Variable": var, "Stabilization Method": "Stabilized", "Calculate Loads": True}
    else:
        s = {"Equation": f"Diluted Species{sp}", "Procedure": ("ModelPDE", "AdvDiffSolver"), "Variable": var,
             "Calculate Loads": True}        # reaction loads: the exactly conservative flux through fixed-c boundaries
        if ph.get("stab", False):
            ctx.warnings.append(f"{ph.label}: a first-order reaction rate constant; the species transport is solved "
                                "without streamline diffusion")
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    flux = {"Equation": f"Species Flux{sp}", "Procedure": ("FluxSolver", "FluxSolver"), "Calculate Flux": True,
            "Flux Variable": var,
            "Flux Coefficient": f"{var} Diffusivity" if tds_stabilized(ph) else "Diffusion Coefficient",
            **projection_linsys(ctx),
            "Exec Solver": "After Timestep", "__post__": True}
    return [s, flux]


define_physics(PhysicsDef(
    "tds", "Transport of Diluted Species", "physics_tds", "Chemical Species Transport",
    depvars={"c": ("Concentration", "Concentration", "mol/m^3")},
    defaults=[("tds.tp", "domain"), ("tds.init", "domain"), ("tds.nf", "boundary")],
    domain=["tds.tp", "tds.reac", "tds.init"],
    boundary=["tds.conc", "tds.flux", "tds.esc", "tds.nf", "tds.sym", "tds.outflow"],
    solvers=_tds_solvers,
    plots=lambda ph, sd, st: [{"label": f"Concentration ({ph.tag})", "type": "surface",
                               "expr": str(ph.get("species", "c")).strip() or "c", "cmap": "RainbowLight", "dims": sd}],
    description="Diffusion, convection and first-order reactions of a dilute species. Elmer AdvectionDiffusion "
                "(streamline diffusion) or ModelPDE (Galerkin).",
    equation=r"$\frac{\partial c}{\partial t} + \nabla\cdot(-D\nabla c) + \mathbf{u}\cdot\nabla c = R$",
    instance_var=("species", "c")),
    extra_props=[Prop("species", "Species (dependent variable name):", "string", "c", section="Dependent Variables",
                      tip="Each Transport of Diluted Species interface solves one species; a second interface needs "
                          "its own name, e.g. c2, and streamline diffusion (AdvectionDiffusion keeps the species' "
                          "keywords apart)"),
                 Prop("stab", "Streamline diffusion", "bool", True, section="Consistent Stabilization", legacy=False,
                      tip="Consistent stabilization of convection-dominated transport (element Péclet number > 1), "
                          "which otherwise oscillates from node to node: streamline-upwind Petrov-Galerkin (SUPG). "
                          "Consistent: it vanishes for the exact solution. Elmer AdvectionDiffusion; without it, "
                          "Galerkin ModelPDE. "
                          "A first-order rate constant (Reactions) needs the Galerkin form.")])


# =========================================================================== Coefficient Form PDE
def _pde_eq(n, ctx, d):
    out = {"Diffusion Coefficient": ctx.value(n.get("c")), "Reaction Coefficient": ctx.value(n.get("a")),
           "Time Derivative Coefficient": ctx.value(n.get("da"))}
    beta = [str(n.get(f"b{c}", "0")).strip() for c in "xyz"[:ctx.sdim]]
    if any(b not in ("0", "") for b in beta):
        out["Convection Coefficient"] = 1.0
        for i, b in enumerate(beta):
            out[f"Convection Velocity {i + 1}"] = ctx.value(b or "0")
    return out


feature("pde.cfeq", "Coefficient Form PDE", "cfeq", "feature_domain", "domain", "material", _pde_eq, default=True,
        props=[Prop("c", "Diffusion coefficient c:", default="1", section="Diffusion Coefficient"),
               Prop("a", "Absorption coefficient a:", default="0", section="Absorption Coefficient"),
               Prop("f", "Source term f:", default="1", section="Source Term"),
               Prop("da", "Damping or mass coefficient dₐ:", default="1", section="Damping or Mass Coefficient"),
               *[Prop(f"b{c}", f"β {c}:", default="0", section="Convection Coefficient",
                      visible=SDIM3 if c == "z" else None) for c in "xyz"]],
        equation=r"$d_a\frac{\partial u}{\partial t} + \nabla\cdot(-c\nabla u) + \boldsymbol{\beta}\cdot\nabla u + a u = f$")
FEATURES["pde.cfeq.src"] = Feature("pde.cfeq", "bodyforce", lambda n, ctx, d: {"Field Source": ctx.value(n.get("f"))})
feature("pde.init", "Initial Values", "init", "initial_values", "domain", "ic",
        lambda n, ctx, d: {ctx.pde_var(n): ctx.value(n.get("u0"))}, default=True,
        props=[Prop("u0", "Initial value for u:", default="0", section="Initial Values")])
feature("pde.zf", "Zero Flux", "zflx", "default_feature", "boundary", "bc", None, default=True,
        equation=r"$-\mathbf{n}\cdot(-c\nabla u) = 0$")
feature("pde.dir", "Dirichlet Boundary Condition", "dir", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {ctx.pde_var(n): ctx.value(n.get("r"))},
        props=[Prop("r", "Prescribed value of u:", default="0", section="Dirichlet Boundary Condition", symbol="r")],
        equation=r"$u = r$")
feature("pde.flux", "Flux/Source", "flux", "feature_boundary", "boundary", "bc",
        lambda n, ctx, d=None: {"Field Flux": ctx.value(n.get("g")), "Robin Coefficient": ctx.value(n.get("q")),
                                "External Field": 0.0},
        props=[Prop("g", "Boundary flux/source g:", default="0", section="Boundary Flux/Source"),
               Prop("q", "Boundary absorption/impedance q:", default="0", section="Boundary Absorption/Impedance Term")],
        equation=r"$-\mathbf{n}\cdot(-c\nabla u) = g - q u$")


def _pde_solvers(ph, ctx):
    var = ctx.pde_var(ph)
    # Find index of this PDE among active PDE instances
    pde_physics = [p for p in ctx.active if physics_def(p.kind).id == "pde"]
    pde_index = pde_physics.index(ph) if ph in pde_physics else 0
    eq_name = "Coefficient Form PDE" if pde_index == 0 else f"Coefficient Form PDE {var}"
    s = {"Equation": eq_name, "Procedure": ("ModelPDE", "AdvDiffSolver"), "Variable": var}
    s.update(ctx.solver_settings(ph, nonlin(maxit=ctx.nl_iters(ph, 20))))
    return [s]


define_physics(PhysicsDef(
    "pde", "Coefficient Form PDE", "physics_pde", "Mathematics", "PDE Interfaces",
    depvars={"u": ("u", "Dependent variable u", "1")},
    defaults=[("pde.cfeq", "domain"), ("pde.init", "domain"), ("pde.zf", "boundary")],
    domain=["pde.cfeq", "pde.init"], boundary=["pde.dir", "pde.flux", "pde.zf"],
    solvers=_pde_solvers,
    plots=lambda ph, sd, st: [{"label": "u", "type": "surface", "expr": "u", "cmap": "RainbowLight", "dims": sd}],
    description="Scalar second-order PDE in coefficient form. Elmer ModelPDE.",
    equation=r"$d_a\frac{\partial u}{\partial t} + \nabla\cdot(-c\nabla u) + \boldsymbol{\beta}\cdot\nabla u + a u = f$",
    instance_var=("depvar", "u")),
    extra_props=[Prop("depvar", "Dependent variable name:", "string", "u", section="Dependent Variables")])


# =========================================================================== Multiphysics couplings
register(NodeType("multiphysics", "Multiphysics", "mp", "multiphysics", label="Multiphysics", numbered=False,
                  deletable=True, children=["mp.jh", "mp.ech", "mp.te", "mp.nitf"]))


def coupling(kind, title, prefix, requires, fn_by_section, description, equation, props=()):
    register(NodeType(kind, title, prefix, "multiphysics", list(props), selection="domain", selection_all=True,
                      description=description, equation=equation))
    COUPLINGS[kind] = {"requires": requires, "sections": fn_by_section, "title": title}


def _mp_ech_bf(n, ctx, d):
    comps = "xyz"[:ctx.sdim]
    terms = "+".join(f"phil_flux_{c}*dphild{c}" for c in comps)
    return {"Volumetric Heat Source": ctx.value(f"-({terms})")}


coupling("mp.jh", "Electromagnetic Heating", "emh", ("ec", "ht"),
         {"bodyforce": lambda n, ctx, d: {"Joule Heat": True}},
         "Joule heating: resistive losses from Electric Currents act as a heat source in Heat Transfer.",
         r"$Q_e = \mathbf{J}\cdot\mathbf{E}$")
coupling("mp.ech", "Electrochemical Heating", "ech", ("cd", "ht"),
         {"bodyforce": _mp_ech_bf},
         "Electrolyte Joule heating and optional electrode overpotential boundary heating act as heat sources in "
         "Heat Transfer.",
         r"$Q_l = -\mathbf{i}_l\cdot\nabla\phi_l = \sigma_l|\nabla\phi_l|^2,\quad q_s = i_{loc}\,\eta$",
         props=[Prop("bnd_heat", "Include electrode boundary heat source (i_loc · η)", "bool", True,
                     section="Heat Source",
                     tip="Adds irreversible activation overpotential heat flux q_s = i_loc * eta on active Electrode "
                         "Surface boundaries (zero for primary electrodes)")])
coupling("mp.te", "Thermal Expansion", "te", ("solid", "ht"),
         {"material": lambda n, ctx, d: {"Heat Expansion Coefficient": ctx.matval(n, "alpha", d),
                                         "Reference Temperature": ctx.value(n.get("Tref"))}},
         "Thermal strain from the Heat Transfer temperature field enters Solid Mechanics.",
         r"$\boldsymbol{\epsilon}_{th} = \alpha(T-T_{ref})\mathbf{I}$",
         props=[*matprop_props(["alpha"], "Model Input"),
                Prop("Tref", "Strain reference temperature:", default="293.15[K]", unit="K", section="Model Input", symbol="T_ref")])
coupling("mp.nitf", "Nonisothermal Flow", "nitf", ("spf", "ht"),
         {"equation": lambda n, ctx, d: {"Convection": "Computed"},
          "bodyforce": lambda n, ctx, d: ({"Boussinesq": True} if n.get("buoy", False) else {}),
          "material": lambda n, ctx, d: ({"Heat Expansion Coefficient": ctx.matval(n, "alpha", d),
                                          "Reference Temperature": ctx.value(n.get("Tref"))} if n.get("buoy", False) else {})},
         "Convective heat transport by the single-phase flow velocity, optionally Boussinesq buoyancy.",
         r"$\rho C_p\mathbf{u}\cdot\nabla T,\quad \mathbf{F} = -\rho\alpha(T-T_{ref})\mathbf{g}$",
         props=[Prop("buoy", "Include buoyancy (Boussinesq)", "bool", False, section="Buoyancy"),
                *matprop_props(["alpha"], "Buoyancy"),
                Prop("Tref", "Reference temperature:", default="293.15[K]", unit="K", section="Buoyancy", symbol="T_ref")])

WIZARD_TREE = [
    ("AC/DC", [("Electric Fields and Currents", ["es", "ec"]), ("Electromagnetic Fields", ["mf"])]),
    ("Acoustics", [("Pressure Acoustics", ["acpr"])]),
    ("Chemical Species Transport", [("", ["tds"])]),
    ("Electrochemistry", [
        ("Primary and Secondary Current Distribution", ["@pcd", "cd"]),
        ("Tertiary Current Distribution", ["@tcd"]),
        ("Electrodeposition and Electropolishing", ["@ep_sec", "@ep_ter"]),
        ("Electrochemical Heating", ["@ech"]),
    ]),
    ("Fluid Flow", [("Single-Phase Flow", ["spf", TURBULENT_FLOW_PRESET])]),
    ("Heat Transfer", [("", ["ht"]), ("Electromagnetic Heating", ["@jh"]), ("Thermal-Structure Interaction", ["@te"])]),
    ("Structural Mechanics", [("", ["solid", "plate"])]),
    ("Mathematics", [("PDE Interfaces", ["pde"])]),
    ("Optics", [("Ray Optics", ["optics"])]),
]
# preset multiphysics bundles offered by the Model Wizard: key -> (title, icon, physics_ids, coupling_kinds)
BUNDLES = {
    "@jh": ("Joule Heating", "physics_heat", ["ec", "ht"], ["mp.jh"]),
    "@te": ("Thermal Stress", "physics_solid", ["ht", "solid"], ["mp.te"]),
    "@pcd": ("Primary Current Distribution (cd)", "physics_ec", ["cd"], []),
    "@tcd": ("Tertiary Current Distribution, Nernst-Planck (cd + tds)", "physics_ec", ["cd", "tds"], []),
    "@ep_sec": ("Electropolishing / Electrodeposition, Secondary (cd + Deforming)", "physics_ec", ["cd"], []),
    "@ep_ter": ("Electropolishing / Electrodeposition, Tertiary (cd + tds + Deforming)", "physics_ec", ["cd", "tds"], []),
    "@ech": ("Electrochemical Heating (cd + ht)", "physics_ec", ["cd", "ht"], ["mp.ech"]),
}


def configure_bundle(model, key: str):
    """Post-creation configuration for wizard presets that set properties or add Definitions nodes."""
    comp = model.component
    if comp is None:
        return
    if key == "@pcd":
        cd = comp.child("physics.cd")
        if cd is not None:
            cd.props["dist"] = "primary"
    if key in ("@tcd", "@ep_ter"):
        tds = comp.child("physics.tds")
        tp = tds.child("tds.tp") if tds is not None else None
        if tp is not None:
            tp.props["mig"] = True
    if key in ("@ep_sec", "@ep_ter"):
        defs = comp.child("definitions")
        if defs is not None and not any(c.kind == "dg.ddom" for c in defs.children):
            model.create("dg.ddom", defs)
STUDY_TYPES = {
    "stationary": ("Stationary", "stationary"),
    "time": ("Time Dependent", "time_dependent"),
    "eigen": ("Eigenfrequency", "eigenfrequency"),
    "freq": ("Frequency Domain", "frequency_domain"),
    "raytrace": ("Ray Tracing", "optical_trace"),
}

from . import ray_optics as _ray_optics  # noqa: E402,F401  (registers Ray Optics; needs the above)
