"""Model -> OpenFOAM case: what is refused, how each Studio feature maps onto a boundary condition, and the files.

Studio is SI throughout; OpenFOAM's incompressible solvers use the kinematic pressure p/rho and nu = mu/rho.
Pressures are divided by rho on the way in (boundary values, initial values) and the pressure result is multiplied
by rho on the way out (see results.py).  Heat conduction is written for laplacianFoam as
dT/dt = DT lap(T) + Q/(rho Cp) with DT = k/(rho Cp).

Nonisothermal Flow (Laminar Flow and Heat Transfer coupled) is solved by buoyantBoussinesqSimpleFoam (stationary) or
buoyantBoussinesqPimpleFoam (time dependent): nu = mu/rho, Pr = mu Cp/k, beta = alpha and TRef = T_ref, and the
constant/g of the model (zero without buoyancy).  OpenFOAM's p contains the hydrostatic pressure of the reference
density, Elmer's (and Studio's) does not: p_Studio = rho (p - g.x).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ... import units
from ...builder import explicit_step_refusal, physics_nodes, step_components, study_steps
from ...model import Model, Node
from ...physics import COUPLINGS, FEATURES, INLET_RATE_UNITS, inlet_rate_value, physics_def
from ...sif import SifContext, SifError, _entities, _features, gravity_constant, parse_list, time_groups
from .dialect import OPENCFD, FoamDialect
from . import dicts
from .blocks import BlockLayout
from .gmshmesh import WEDGE

SUPPORTED_PHYSICS = {"spf": "Single-Phase Flow", "ht": "Heat Transfer in Solids"}
SUPPORTED_FEATURES = {
    "spf": {"spf.fp", "spf.init", "spf.wall", "spf.inlet", "spf.outlet", "spf.symmetry", "spf.open", "spf.vf", "spf.gravity"},
    "ht": {"ht.solid", "ht.init", "ht.source", "ht.temperature", "ht.heatflux", "ht.insulation", "ht.symmetry"}}
WHY_NOT = {
    "ht.fluid": "a Fluid domain (convection by a velocity field is not part of laplacianFoam; couple Laminar Flow and "
                "Heat Transfer with Nonisothermal Flow and set the Fluid's velocity field to spf)",
    "ht.radiation": "Surface-to-Ambient Radiation (nonlinear in T; not mapped)",
}
STEP_WHY = {"study.eigen": "an Eigenfrequency study (OpenFOAM has no eigenvalue solver here)",
            "study.freq": "a Frequency Domain study (OpenFOAM solves in time only)"}


class FoamRefusal(RuntimeError):
    """The model cannot be solved faithfully by the OpenFOAM backend (the message says why and what to do)."""


def _fail(msg: str):
    raise FoamRefusal(msg + " Choose Elmer as the solver backend for this study.")


# --------------------------------------------------------------------------- quick check
def check_model(model: Model, study: Node) -> str | None:
    """The first reason the study cannot be solved by OpenFOAM, found without building the geometry; None if none."""
    try:
        _check(model, study)
    except FoamRefusal as exc:
        return str(exc)
    return None


def _check(model: Model, study: Node):
    """Every component the study solves (each one a separate OpenFOAM case), or the active one."""
    comps = model.components()
    if not comps:
        _fail("The model has no component.")
    why = explicit_step_refusal(study, "OpenFOAM")
    if why:
        raise FoamRefusal(why)
    for step in study_steps(study):
        if step.kind in STEP_WHY:
            _fail(f"{step.label} is {STEP_WHY[step.kind]}.")
        if str(step.get("initsol", "") or ""):
            _fail(f"{step.label} takes its initial values from another study's solution, which the OpenFOAM "
                  "backend does not map.")
    solved = [c for c in comps if any(c in step_components(model, s) for s in study_steps(study))] or [model.component]
    for comp in solved:
        with model.scoped(comp):
            _check_component(model, study, comp)


def _check_component(model: Model, study: Node, comp: Node):
    from ...study_runner import cross_references
    where = f" ({comp.label})" if len(model.components()) > 1 else ""
    refs = cross_references(model, comp)
    if refs:
        _fail(f"{comp.label} uses another component's results ({refs[0][0]}); values passed between components "
              "are not mapped to OpenFOAM.")
    steps = study_steps(study)
    for step in steps:
        sel = step.props.get("physics", {})
        active = [ph for ph in physics_nodes(model, comp) if ph.enabled and sel.get(ph.tag, True)]
        nitf = nonisothermal(comp) if {physics_def(p.kind).id for p in active} == {"spf", "ht"} else None
        if len(active) > 1 and nitf is None:
            _fail(f"{step.label} solves {len(active)} physics interfaces together{where} "
                  f"({', '.join(p.label for p in active)}); the OpenFOAM backend solves one at a time, or Laminar Flow "
                  "and Heat Transfer coupled by Nonisothermal Flow.")
        for ph in active:
            pid = physics_def(ph.kind).id
            if pid not in SUPPORTED_PHYSICS:
                _fail(f"{ph.label} is not supported by the OpenFOAM backend, which solves single-phase flow and "
                      "Heat Transfer in Solids only.")
            if pid == "spf" and ph.get("stokes", False):
                why = ("in a time dependent study" if step.kind == "study.time" else
                       "together with Nonisothermal Flow" if nitf is not None else
                       "with a turbulence model" if ph.get("turbulence_model", "laminar") not in (None, "laminar") else "")
                if why:
                    _fail(f"{ph.label}: Stokes flow (neglected inertia) {why} is not mapped to OpenFOAM.")
            if nitf is not None and pid == "spf" and ph.get("turbulence_model", "laminar") not in (None, "laminar"):
                _fail(f"{nitf.label}: only laminar flow is mapped to OpenFOAM (the turbulent heat flux is not verified).")
            for f in ph.children:
                if not f.enabled or f.kind in SUPPORTED_FEATURES[pid]:
                    continue
                if f.kind in FEATURES and FEATURES[f.kind].section == "post":
                    continue
                if f.kind == "ht.fluid" and nitf is not None:
                    if f.get("usrc", "user") == "spf":
                        continue
                    _fail(f"{f.label} ({ph.label}) has its own velocity field, but {nitf.label} carries the heat with "
                          "the flow of Laminar Flow; set its velocity field to spf.")
                _fail(f"{f.label} ({ph.label}{', ' + comp.label if where else ''}) is "
                      f"{WHY_NOT.get(f.kind, 'a feature the OpenFOAM backend does not map')}.")
    mp = comp.child("multiphysics")
    for c in (mp.children if mp is not None and mp.enabled else []):
        if c.enabled and c.kind in COUPLINGS and c.kind != "mp.nitf":
            _fail(f"{c.label} is a multiphysics coupling; the OpenFOAM backend maps Nonisothermal Flow only.")
        if c.enabled and c.kind == "mp.nitf":
            for step in steps:
                sel = step.props.get("physics", {})
                on = {physics_def(ph.kind).id for ph in physics_nodes(model, comp) if ph.enabled and sel.get(ph.tag, True)}
                if on != {"spf", "ht"}:
                    _fail(f"{c.label}: {step.label} does not solve both Laminar Flow and Heat Transfer; the OpenFOAM "
                          "backend solves them coupled in one step. Select both, or disable the coupling.")


def nonisothermal(comp: Node) -> Node | None:
    """The enabled Nonisothermal Flow coupling of a component."""
    mp = comp.child("multiphysics")
    return next((c for c in (mp.children if mp is not None and mp.enabled else []) if c.enabled and c.kind == "mp.nitf"),
                None)


# --------------------------------------------------------------------------- plan
@dataclass
class FoamPlan:
    physics: str                              # spf | ht
    app: str                                  # simpleFoam | pimpleFoam | laplacianFoam
    transient: bool
    params: dict
    bcs: dict = field(default_factory=dict)   # boundary -> (kind, {name: expression})
    patch_types: dict = field(default_factory=dict)
    init: dict = field(default_factory=dict)  # domain -> {name: expression}
    sources: dict = field(default_factory=dict)  # domain -> Q (W/m^3)
    force: tuple = (0.0, 0.0, 0.0)            # uniform volume force on the fluid (N/m^3)
    forces: dict = field(default_factory=dict)   # domain -> volume force, where it differs between the domains
    rho: float = 1.0
    mu: float = 1.0
    k: float = 1.0
    cp: float = 1.0
    turbulence: str | None = None             # None | "k_epsilon" | "k_omega_sst" (RANS), None => laminar
    turb_intensity: float = 0.05              # RANS inlet turbulence intensity I (fraction of the inflow speed)
    turb_length: float | None = None          # RANS turbulence length scale L (m); None => 7 % of the inlet's size
    nproc: int = 1                            # >1 => run in parallel (decomposePar / mpirun / reconstructPar)
    tol: float = 1e-7                         # SIMPLE: initial-residual tolerance
    maxit: int = 2000
    lin_tol: float = 1e-10
    lin_maxit: int = 1000
    t0: float = 0.0
    dt: float = 1.0
    nsteps: int = 1
    sub: int = 1
    out_times: list = field(default_factory=list)   # output times (s), after t0
    ddt: str = "steadyState"
    labels: dict = field(default_factory=dict)      # boundary -> feature label (for messages)
    sdim: int = 2
    inlet_rates: dict = field(default_factory=dict)  # boundary -> (inlet group tag, total volumetric rate)
    axi: bool = False                         # 2D axisymmetric: a wedge, x is r and y is z
    # Nonisothermal Flow: this plan is the flow, *heat* the plan of the temperature on the same mesh
    heat: "FoamPlan | None" = None
    beta: float = 0.0                         # thermal expansion (1/K); 0 without buoyancy
    Tref: float = 293.15
    g: tuple = (0.0, 0.0, 0.0)                # gravity (m/s^2); zero without buoyancy
    heat_specs: dict = field(default_factory=dict)   # boundary_specs of *heat*, set by write_fields
    dT: float = 100.0                         # largest distance of the temperature from Tref (K), set by write_fields
    dialect: FoamDialect = OPENCFD            # the OpenFOAM version the case is written for
    non_orth: float | None = None             # largest non-orthogonality (degrees) of an unstructured mesh; None: blocks

    @property
    def DT(self) -> float:
        return self.k / (self.rho * self.cp)

    def values(self, expr: str, pts: np.ndarray) -> np.ndarray:
        """An expression of the model at points (N, 3)."""
        return evaluate_at(expr, self.params, pts, self.axi)

    @property
    def planes(self) -> str:
        """The boundaryField entries of the two planes that a 2D model lies between."""
        if self.axi:
            return _entry("front", "type wedge;") + _entry("back", "type wedge;")
        return _entry("frontAndBack", "type empty;") if self.sdim == 2 else ""

    @property
    def correctors(self) -> int:
        """Non-orthogonal correctors of a time step: each one solves the pressure (or the conduction) once more."""
        if not self.non_orth:
            return 0
        return 1 if self.non_orth < 20 else 2 if self.non_orth < 50 else 3


class _Expr:
    """Studio expressions reduced to SI numbers of parameters and x, y, z (evaluated at face or cell centres)."""

    def __init__(self, ctx: SifContext):
        self.ctx = ctx

    def text(self, expr, what: str, space=True) -> str:
        ctx = self.ctx
        s = ctx._inline_funcs(ctx._expand(str(expr).strip() or "0"))
        try:
            syms = units.free_symbols(s) - set(ctx.params)
        except units.ExprError as exc:
            _fail(f"{what}: {exc}.")
        if "t" in syms:
            _fail(f"{what} depends on time ('{expr}'); time-dependent values are not mapped to OpenFOAM.")
        coordinates = {"x", "y", "z", "r"} if ctx.axi else {"x", "y", "z"}
        extra = syms - (coordinates if space else set())
        if extra:
            dep = "space" if extra <= coordinates else "the solution or an unknown symbol"
            _fail(f"{what} depends on {dep} ('{expr}': {', '.join(sorted(extra))}); the OpenFOAM backend needs "
                  f"{'a constant' if not space else 'parameters and x, y, z only'} here.")
        try:
            units.evaluate(s, {**ctx.params, "x": 0.0, "y": 0.0, "z": 0.0, "r": 0.0})
        except Exception as exc:
            _fail(f"{what}: cannot evaluate '{expr}' ({exc}).")
        return s

    def const(self, expr, what: str) -> float:
        return float(np.real(units.evaluate(self.text(expr, what, space=False), self.ctx.params)))


def evaluate_at(expr: str, params: dict, pts: np.ndarray, axi: bool = False) -> np.ndarray:
    """An expression of parameters and x, y, z (SI) at points (N, 3): an array of N values.  In an axisymmetric model r is
    the first coordinate and z the second."""
    v = units.evaluate(expr, {**params, "x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 1 if axi else 2],
                              **({"r": pts[:, 0]} if axi else {})})
    return np.broadcast_to(np.real(np.asarray(v, float)), (len(pts),)).copy()


def _solver_config(study: Node, ph: Node) -> Node | None:
    sols = study.child("study.solvers")
    return next((c for c in (sols.children if sols else []) if c.props.get("physics") == ph.tag), None)


def plan_case(model: Model, study: Node, step: Node, layout: BlockLayout, overrides=None, dialect=OPENCFD) -> FoamPlan:
    """What to solve, for the OpenFOAM version of *dialect*."""
    _check(model, study)
    if why := dialect.refusal():
        raise FoamRefusal(why)
    try:
        ctx = SifContext(model, study, step, layout.geo, 0, overrides)
    except SifError as exc:
        raise FoamRefusal(str(exc)) from exc
    ex = _Expr(ctx)
    nitf = nonisothermal(ctx.comp) if len(ctx.active) > 1 else None
    if nitf is None:
        P = _plan_physics(ctx, ex, study, step, layout, ctx.active[0])
    else:
        by_id = {physics_def(p.kind).id: p for p in ctx.active}
        P = _plan_physics(ctx, ex, study, step, layout, by_id["spf"])
        P.heat = _plan_physics(ctx, ex, study, step, layout, by_id["ht"])
        _couple(P, ctx, ex, nitf, layout, _solver_config(study, by_id["spf"]))
        P.heat.dialect = dialect
    P.dialect = dialect
    if P.heat is not None and any(P.g) and not dialect.open_buoyant_flow:
        for b, (kind, _e) in P.bcs.items():
            if kind in PRESSURE:
                _fail(f"{P.labels.get(b, 'A pressure condition')} sets a pressure in a buoyant flow. {dialect.name} has no "
                      "boundary condition for it (its pressure would have to follow the temperature of the fluid that crosses "
                      "the boundary); OpenFOAM of openfoam.com or openfoam.org has.")
    if P.forces and dialect.extend:
        _fail(f"The volume force differs between the domains, and the flow solvers of {dialect.name} have no momentum source.")
    return P


def _couple(P: FoamPlan, ctx: SifContext, ex: _Expr, nitf: Node, layout: BlockLayout, cfg: Node | None):
    """The flow plan *P* and its heat plan as one buoyantBoussinesq case."""
    lab, Q = nitf.label, P.heat
    P.app = Q.app = "buoyantBoussinesqPimpleFoam" if P.transient else "buoyantBoussinesqSimpleFoam"
    doms = list(layout.geo.numbers["domain"])
    if set(_entities(ctx, nitf, "domain")) != set(doms):
        _fail(f"{lab} does not cover every domain; the OpenFOAM backend solves one coupled flow in all of them.")
    if abs(P.rho - Q.rho) > 1e-9 * P.rho:
        _fail(f"{lab}: the density of Laminar Flow ({P.rho:g} kg/m^3) and that of Heat Transfer ({Q.rho:g} kg/m^3) "
              "differ.")
    if nitf.get("buoy", False):
        betas = {}
        for d in doms:
            try:
                e = ctx._mat_expr(nitf, "alpha", d)
            except SifError as exc:
                raise FoamRefusal(str(exc)) from exc
            betas[d] = ex.const(e, f"{lab}: coefficient of thermal expansion in domain {d}")
        if max(betas.values()) - min(betas.values()) > 1e-12 * max(abs(b) for b in betas.values()):
            _fail(f"{lab}: the coefficient of thermal expansion differs between domains; the OpenFOAM backend solves "
                  "with one constant value.")
        P.beta = betas[doms[0]]
        P.Tref = ex.const(nitf.get("Tref", "293.15[K]"), f"{lab}: reference temperature")
        gx, gy, gz, gm = gravity_constant(ctx.model, layout.sdim)
        if P.axi and gx * gm:
            _fail(f"{lab}: gravity must point along the axis of an axisymmetric model.")
        P.g = (gx * gm, gy * gm, gz * gm)
    for b, t in P.patch_types.items():
        if t == "symmetryPlane" and Q.bcs[b][0] != "zero":
            _fail(f"{Q.labels.get(b, 'A heat condition')} acts on the symmetry boundary {b} of the flow; no heat "
                  "crosses a symmetry plane.")
    # SIMPLE with segregated heat needs more, smaller steps than SIMPLEC without: another default limit
    if not P.transient and (cfg is None or int(cfg.get("nl_maxit", 0) or 0) <= 0):
        P.maxit = 20000


def _plan_physics(ctx: SifContext, ex: _Expr, study: Node, step: Node, layout: BlockLayout, ph: Node) -> FoamPlan:
    """The plan of one physics interface: properties, initial values, boundary conditions, solver settings."""
    geo = layout.geo
    pid = physics_def(ph.kind).id
    doms = list(geo.numbers["domain"])
    phd = _entities(ctx, ph, "domain")
    if set(phd) != set(doms):
        _fail(f"{ph.label} covers domains {sorted(phd)} of {sorted(doms)}; the OpenFOAM backend meshes every domain "
              "and needs the physics on all of them.")
    transient = step.kind == "study.time"
    app = {"spf": "pimpleFoam" if transient else "simpleFoam", "ht": "laplacianFoam"}[pid]
    P = FoamPlan(pid, app, transient, dict(ctx.params), sdim=layout.sdim, axi=ctx.axi)

    # ---- RANS turbulence (OpenFOAM RAS): kEpsilon or kOmegaSST; None => laminar
    P.turbulence = ph.get("turbulence_model", "laminar")
    if P.turbulence not in (None, "laminar", "k_epsilon", "k_omega_sst"):
        _fail(f"{ph.label}: unknown turbulence model '{P.turbulence}' (laminar, k_epsilon or k_omega_sst).")
    if P.turbulence == "laminar":
        P.turbulence = None
    if P.turbulence:
        P.turb_intensity = ex.const(ph.get("turb_intensity", "0.05"), f"{ph.label}: turbulence intensity")
        if not 0 < P.turb_intensity <= 1:
            _fail(f"{ph.label}: the turbulence intensity must be a fraction in (0, 1] (it is {P.turb_intensity:g}).")
        if str(ph.get("turb_length", "") or "").strip():
            P.turb_length = ex.const(ph.get("turb_length"), f"{ph.label}: turbulence length scale")
            if P.turb_length <= 0:
                _fail(f"{ph.label}: the turbulence length scale must be positive (it is {P.turb_length:g} m).")

    # ---- MPI parallelism: the study's Number of MPI processes (the setting the Elmer path uses)
    try:
        P.nproc = max(int(study.get("np", 1) or 1), 1)
    except (TypeError, ValueError):
        _fail(f"{study.label}: the number of MPI processes must be a positive integer (it is '{study.get('np')}').")

    # ---- materials: one constant value for all domains
    def material(kinds, keys):
        kind = kinds[0]
        vals = {k: {} for k in keys}
        for f in _features(ph, "domain"):
            if f.kind not in kinds:
                continue
            for d in _entities(ctx, f, "domain", set(phd)):
                for k in keys:
                    try:
                        e = ctx._mat_expr(f, k, d)
                    except SifError as exc:
                        raise FoamRefusal(str(exc)) from exc
                    vals[k][d] = ex.const(e, f"{f.label}: {k} in domain {d}")
        out = {}
        for k in keys:
            got = vals[k]
            missing = [d for d in phd if d not in got]
            if missing:
                _fail(f"{ph.label}: no {kind} feature gives '{k}' in domains {missing}.")
            v = list(got.values())
            if max(v) - min(v) > 1e-12 * max(abs(x) for x in v):
                _fail(f"{ph.label}: '{k}' differs between domains ({', '.join(f'{d}: {x:g}' for d, x in got.items())}); "
                      "the OpenFOAM backend solves with one constant value.")
            if v[0] <= 0:
                _fail(f"{ph.label}: '{k}' must be positive (it is {v[0]:g}).")
            out[k] = v[0]
        return out

    if pid == "spf":
        m = material(("spf.fp",), ["rho", "mu"])
        P.rho, P.mu = m["rho"], m["mu"]
    else:
        m = material(("ht.solid", "ht.fluid"), ["k", "rho", "Cp"])
        P.k, P.rho, P.cp = m["k"], m["rho"], m["Cp"]

    # ---- initial values and sources per domain (later features override earlier ones, as in the .sif)
    init_kind = f"{pid}.init"
    for f in _features(ph, "domain"):
        for d in _entities(ctx, f, "domain", set(phd)):
            if f.kind == init_kind:
                if pid == "spf":
                    P.init[d] = {c: ex.text(f.get(f"u{c}", "0"), f"{f.label}: u{c}") for c in "xyz"}
                    P.init[d]["p"] = ex.text(f.get("p0", "0"), f"{f.label}: pressure")
                else:
                    P.init[d] = {"T": ex.text(f.get("T0", "293.15[K]"), f"{f.label}: temperature")}
            elif f.kind == "ht.source":
                P.sources[d] = ex.const(f.get("Q0", "0"), f"{f.label}: heat source in domain {d}")

            elif f.kind in ("spf.vf", "spf.gravity"):       # the last one wins, as in the .sif
                name, by = ("F", 1.0) if f.kind == "spf.vf" else ("g", P.rho)
                P.forces[d] = tuple(by * ex.const(f.get(f"{name}{c}", "0") or "0", f"{f.label}: {name}{c}")
                                    if i < layout.sdim else 0.0 for i, c in enumerate("xyz"))
    if P.forces:
        values = {P.forces.get(d, (0.0, 0.0, 0.0)) for d in phd}
        if len(values) == 1:                                # one force everywhere: it goes into the pressure (see write_fields)
            P.force, P.forces = values.pop(), {}
        if P.axi and (P.force[0] or any(v[0] for v in P.forces.values())):
            _fail(f"{ph.label}: a radial volume force in an axisymmetric model is not mapped to OpenFOAM.")
    density = P.rho
    if pid == "spf" and ph.get("stokes", False):
        # inertia is rho (u.grad)u and nothing else in a stationary flow depends on rho: a density close to zero drops it
        P.rho *= NO_INERTIA

    # ---- boundary conditions (default features on the exterior only; later features override earlier ones)
    pb = set(geo.boundaries_of_domains(phd))
    exterior = {b for b in pb if len(set(geo.adj_up["boundary"].get(b, [])) & set(phd)) == 1}
    per: dict = {}
    for f in _features(ph, "boundary"):
        if f.kind in FEATURES and FEATURES[f.kind].section == "post":
            continue
        selected = _entities(ctx, f, "boundary", exterior if f.meta.get("default") else pb)
        if f.kind == "spf.inlet" and f.get("type") in INLET_RATE_UNITS and not selected:
            _fail(f"{f.label}: select at least one exterior inlet boundary.")
        for b in selected:
            earlier = per.get(b)
            if earlier is not None and not earlier.meta.get("default") and (
                    f.get("type") in INLET_RATE_UNITS or earlier.get("type") in INLET_RATE_UNITS):
                _fail(f"{f.label} and {earlier.label} overlap at boundary {b}. Use disjoint flow boundary conditions.")
            per[b] = f
    for b, f in sorted(per.items()):
        if b not in exterior:
            _fail(f"{f.label} acts on interior boundary {b}; a condition between two domains would need a baffle, "
                  "which the OpenFOAM backend does not create.")
        P.labels[b] = f.label
        if f.kind == "spf.inlet" and f.get("type") in INLET_RATE_UNITS:
            try:
                rate = inlet_rate_value(f, ctx)
            except SifError as exc:
                raise FoamRefusal(str(exc)) from exc
            if f.get("type") == "mass_rate":
                rate /= density             # the real one, also in Stokes flow
            P.inlet_rates[b] = (f.tag, rate)
            P.bcs[b], P.patch_types[b] = ("inlet_normal", {}), "patch"
        else:
            P.bcs[b], P.patch_types[b] = _bc(f, ex, pid)
    for b in exterior - set(per):
        P.bcs[b], P.patch_types[b] = (("wall", {}), "wall") if pid == "spf" else (("zero", {}), "patch")
    if pid == "ht" and not transient and not any(kind in ("temp", "conv") for kind, _e in P.bcs.values()):
        raise FoamRefusal(f"{ph.label}: no boundary has a Temperature or a convective Heat Flux, so a stationary temperature "
                          "has no fixed level (every constant can be added to it). Add one, or solve in time.")

    # ---- solver settings
    cfg = _solver_config(study, ph)
    if cfg is not None:
        if int(cfg.get("nl_maxit", 0) or 0) > 0:
            P.maxit = int(cfg.get("nl_maxit"))
        P.tol = ex.const(cfg.get("nl_tol", "1e-7"), "Solver: nonlinear tolerance")
        P.lin_tol = ex.const(cfg.get("tol", "1e-10"), "Solver: linear tolerance")
        P.lin_maxit = int(cfg.get("maxit", 1000) or 1000)
    if transient:
        tfac = units.unit_info(step.get("tunit", "s"))[0]
        times = [t * tfac for t in parse_list(step.get("times", "range(0,0.1,1)"), ctx.params)]
        if len(times) < 2:
            _fail(f"{step.label}: give at least two output times.")
        dt, hits = common_step(time_groups(times))
        if hits is None:
            _fail(f"{step.label}: the output times have no common time step (OpenFOAM runs with one fixed step, and "
                  f"{MOST_STEPS} of the largest step that meets all of them do not reach the end). Choose rounder times.")
        P.sub = max(int(step.get("substeps", 1) or 1), 1)
        P.t0, P.dt, P.nsteps = times[0], dt / P.sub, hits[-1] * P.sub
        P.out_times = [times[0] + i * dt for i in hits]
        P.ddt = "backward" if str(step.get("bdf", "2")) == "2" else "Euler"
    return P


MOST_STEPS = 10000


def common_step(groups) -> tuple[float, list | None]:
    """The largest time step that meets every output time of the *groups* [(dt, n), ...], and the number of steps from the
    start to each of them; None when it takes more than MOST_STEPS of them, or there is none."""
    small = min(dt for dt, _n in groups)
    parts = [Fraction(dt / small).limit_denominator(1000) for dt, _n in groups]
    if any(abs(float(p) - dt / small) > 1e-6 * float(p) for p, (dt, _n) in zip(parts, groups)):
        return small, None
    unit = Fraction(math.gcd(*(p.numerator * (math.lcm(*(q.denominator for q in parts)) // p.denominator) for p in parts)),
                    math.lcm(*(q.denominator for q in parts)))
    hits, at = [], 0
    for p, (_dt, n) in zip(parts, groups):
        for _ in range(n):
            at += int(p / unit)
            hits.append(at)
    return small * float(unit), hits if at <= MOST_STEPS else None


def _bc(f: Node, ex: _Expr, pid: str):
    """(kind, expressions) and the patch type of one boundary feature."""
    lab = f.label
    if f.kind == "spf.wall":
        return (("wall", {}) if f.get("cond", "noslip") == "noslip" else ("slip", {})), "wall"
    if f.kind == "spf.inlet":
        if f.get("type", "velocity") == "pressure":
            return ("pressure", {"p": ex.text(f.get("p0", "0"), f"{lab}: pressure")}), "patch"
        if f.get("spec", "normal") == "normal":
            return ("inlet_normal", {"U0": ex.text(f.get("U0", "0"), f"{lab}: normal inflow velocity")}), "patch"
        return ("inlet_field", {c: ex.text(f.get(f"u{c}", "0"), f"{lab}: u{c}") for c in "xyz"}), "patch"
    if f.kind == "spf.outlet":
        kind = "pressure_normal" if f.get("normal", False) else "pressure"
        return (kind, {"p": ex.text(f.get("p0", "0"), f"{lab}: pressure")}), "patch"
    if f.kind == "spf.open":
        return ("open", {"p": "0"}), "patch"
    if f.kind == "spf.symmetry":
        return ("symmetry", {}), "symmetryPlane"
    if f.kind == "ht.temperature":
        return ("temp", {"T": ex.text(f.get("T0", "293.15[K]"), f"{lab}: temperature")}), "patch"
    if f.kind in ("ht.insulation", "ht.symmetry"):
        return ("zero", {}), "patch"
    if f.kind == "ht.heatflux":
        if f.get("type", "general") == "general":
            return ("flux", {"q": ex.text(f.get("q0", "0"), f"{lab}: heat flux")}), "patch"
        return ("conv", {"h": ex.text(f.get("h", "10"), f"{lab}: heat transfer coefficient"),
                         "Text": ex.text(f.get("Text", "293.15[K]"), f"{lab}: external temperature")}), "patch"
    _fail(f"{lab} is {WHY_NOT.get(f.kind, 'a feature the OpenFOAM backend does not map')}.")


# --------------------------------------------------------------------------- dictionaries
def _control(P: FoamPlan) -> str:
    if iterates(P):
        start, end, dt, wc, wi = 0, P.maxit, 1, "timeStep", P.maxit
    elif P.transient:
        start, end, dt, wc, wi = P.t0, P.t0 + P.nsteps * P.dt, P.dt, "timeStep", P.sub
    else:                                           # laplacianFoam, steady: one solve
        start, end, dt, wc, wi = 0, 1, 1, "timeStep", 1
    return (dicts.header("dictionary", "controlDict", "system")
            + P.dialect.control(P)
            + f"startFrom       startTime;\nstartTime       {start:.15g};\n"
              f"stopAt          endTime;\nendTime         {end:.15g};\ndeltaT          {dt:.15g};\n"
              f"writeControl    {wc};\nwriteInterval   {wi};\npurgeWrite      0;\nwriteFormat     ascii;\n"
              "writePrecision  15;\nwriteCompression off;\ntimeFormat      general;\ntimePrecision   12;\n"
              "runTimeModifiable false;\n")


def _schemes(P: FoamPlan) -> str:
    ddt = P.dialect.time_scheme(P) if P.transient else "steadyState"
    if P.physics == "spf":
        div = ("    default         none;\n"
               f"    div(phi,U)      {'bounded ' if not P.transient else ''}Gauss linearUpwind grad(U);\n"
               "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n")
        if P.heat is not None:
            T = P.dialect.equation(P, "T")
            div += f"    div(phi,{T})      {'bounded ' if not P.transient else ''}Gauss linearUpwind grad({T});\n"
            if P.dialect.thermal_density:           # the viscous term and the (vanishing) work terms have other names
                div = div.replace("default         none;", "default         Gauss linear;")
        if P.turbulence:
            tkey = "epsilon" if P.turbulence == "k_epsilon" else "omega"
            # steady SIMPLE: the bounded form of upwind.  k and epsilon change by a factor of 50 to 250 where the inlet
            # meets a wall, linearUpwind undershoots there and the iteration swings for ever (pipe at Re 4e4: U changes
            # by 2.5 % and epsilon by 15 % in every iteration; limitedLinear still by 0.2 % and 6 %; same friction).
            # Transient pimpleFoam: no "bounded" (it removes div(phi) from a steady equation, which a transient one does
            # not need) and limitedLinear, as ESI's pimpleFoam RAS tutorials (TJunction) use for these quantities
            for q in ("k", tkey):
                s = "Gauss limitedLinear 1" if P.transient else "bounded Gauss upwind"
                div += f"    {f'div(phi,{q})':<15} {s};\n"
    else:
        div = "    default         none;\n" + ("    div(phi,T)      Gauss linear;\n" if P.dialect.passive_scalar(P) else "")
    # kOmegaSST (and any wall-distance model) reads fvSchemes/wallDist at start-up
    wall_dist = "\nwallDist\n{\n    method          meshWave;\n}\n" if P.physics == "spf" and P.turbulence else ""
    # Unstructured cells: the least-squares gradient is exact for a linear field, Gauss's is not.  Beyond 70 degrees the
    # explicit part of the surface-normal gradient is limited, or it can outgrow the implicit part and diverge.
    grad = "Gauss linear" if P.non_orth is None else P.dialect.wide_gradient(P)
    sn = "corrected" if (P.non_orth or 0) < 70 else "limited 0.5"
    return P.dialect.schemes(
        dicts.header("dictionary", "fvSchemes", "system")
            + f"ddtSchemes\n{{\n    default         {ddt};\n}}\n\ngradSchemes\n{{\n    default         {grad};\n}}\n\n"
              f"divSchemes\n{{\n{div}}}\n\nlaplacianSchemes\n{{\n    default         Gauss linear {sn};\n}}\n\n"
              f"interpolationSchemes\n{{\n    default         linear;\n}}\n\nsnGradSchemes\n{{\n    default         {sn};\n}}\n"
            + wall_dist)


def _solution(P: FoamPlan) -> str:
    return P.dialect.linear_solvers(_solution_text(P))


def _solution_text(P: FoamPlan) -> str:
    tol, mi = f"{P.lin_tol:.6g}", P.lin_maxit
    if P.physics == "ht":                               # with a convection term the matrix is not symmetric
        cg = ("PBiCGStab", "DILU") if P.dialect.passive_scalar(P) else ("PCG", "DIC")
        return (dicts.header("dictionary", "fvSolution", "system")
                + f"solvers\n{{\n    T\n    {{\n        solver          {cg[0]};\n        preconditioner  {cg[1]};\n"
                  f"        tolerance       {tol};\n        relTol          0;\n        maxIter         {mi};\n    }}\n}}\n\n"
                  f"SIMPLE\n{{\n    nNonOrthogonalCorrectors {P.dialect.conduction_correctors(P)};\n"
                + (f"    residualControl\n    {{\n        T               {P.tol:.6g};\n    }}\n" if iterates(P) else "")
                + "}\n")
    if P.heat is not None:
        return _solution_buoyant(P)
    if P.app == "simpleFoam":
        relax = P.dialect.steady_relaxation(P)
        tkey = "epsilon" if P.turbulence == "k_epsilon" else ("omega" if P.turbulence == "k_omega_sst" else None)
        tsol = ""
        tres = ""
        trelax = ""
        if tkey is not None:
            tsol = (f"    k\n    {{\n        solver          smoothSolver;\n"
                    f"        smoother        symGaussSeidel;\n"
                    f"        tolerance       {tol};\n        relTol          0.1;\n        maxIter         {mi};\n    }}\n"
                    f"    {tkey}\n    {{\n        solver          smoothSolver;\n"
                    f"        smoother        symGaussSeidel;\n"
                    f"        tolerance       {tol};\n        relTol          0.1;\n        maxIter         {mi};\n    }}\n")
            tres = (f"        k               {P.tol:.6g};\n"
                    f"        {tkey}          {P.tol:.6g};\n")
            trelax = (f"        k               {relax:g};\n"
                      f"        {tkey}          {relax:g};\n")
        return (dicts.header("dictionary", "fvSolution", "system")
                + f"solvers\n{{\n    p\n    {{\n        solver          GAMG;\n        smoother        GaussSeidel;\n"
                  f"        tolerance       {tol};\n        relTol          {P.dialect.pressure_reltol};\n        maxIter         {mi};\n    }}\n"
                  f"    U\n    {{\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n"
                  f"        tolerance       {tol};\n        relTol          0.1;\n        maxIter         {mi};\n    }}\n"
                  f"{tsol}}}\n\n"
                  f"SIMPLE\n{{\n    nNonOrthogonalCorrectors 0;\n    consistent      yes;\n    pRefCell        0;\n"
                  f"    pRefValue       0;\n    residualControl\n    {{\n        p               {P.tol:.6g};\n"
                  f"        U               {P.tol:.6g};\n{tres}}}\n}}\n\n"
                  f"relaxationFactors\n{{\n{P.dialect.pressure_relaxation()}    equations\n    {{\n        U               {relax:g};\n"
                  f"{trelax}        \".*\"            {relax:g};\n"
                  "    }\n}\n")
    # PIMPLE solves every transported field twice (name and nameFinal); the RAS fields need entries as well
    tnames = ["U"] + (["k", "epsilon" if P.turbulence == "k_epsilon" else "omega"] if P.turbulence else [])
    upat = "(" + "|".join(f"{n}|{n}Final" for n in tnames) + ")"
    return (dicts.header("dictionary", "fvSolution", "system")
            + f"solvers\n{{\n    \"(p|pFinal)\"\n    {{\n        solver          GAMG;\n        smoother        GaussSeidel;\n"
              f"        tolerance       {tol};\n        relTol          0;\n        maxIter         {mi};\n    }}\n"
              f"    \"{upat}\"\n    {{\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n"
              f"        tolerance       {tol};\n        relTol          0;\n        maxIter         {mi};\n    }}\n}}\n\n"
              f"PIMPLE\n{{\n    nOuterCorrectors 1;\n    nCorrectors     2;\n    nNonOrthogonalCorrectors {P.correctors};\n"
              "    pRefCell        0;\n    pRefValue       0;\n}\n")


def _solution_buoyant(P: FoamPlan) -> str:
    """fvSolution of a nonisothermal flow (pressure, U and temperature or energy).  The stationary solver under-relaxes the
    pressure and the velocity (plain SIMPLE); the temperature is transported by a conservative flux and needs less."""
    D = P.dialect
    p, T = D.equation(P, "p_rgh"), D.equation(P, "T")
    tol, mi = f"{P.lin_tol:.6g}", P.lin_maxit
    ttol, tmi = f"{P.heat.lin_tol:.6g}", P.heat.lin_maxit
    rel = "0" if P.transient else "0.01"

    def eq(name, solver, prec, t, m):
        return (f"    \"({name}|{name}Final)\"\n    {{\n        solver          {solver};\n        {prec};\n"
                f"        tolerance       {t};\n        relTol          {rel};\n        maxIter         {m};\n    }}\n")
    s = (dicts.header("dictionary", "fvSolution", "system") + "solvers\n{\n"
         + eq(p, "GAMG", "smoother        DICGaussSeidel", tol, mi) + eq("U", "PBiCGStab", "preconditioner  DILU", tol, mi)
         + eq(T, "PBiCGStab", "preconditioner  DILU", ttol, tmi))
    if D.thermal_density:                               # rho changes by the temperature only: its equation is explicit
        s += "    \"rho.*\"\n    {\n        solver          diagonal;\n    }\n"
    s += f"}}\n\n{D.algorithm(P)}\n{{\n"
    ref = (f"    nNonOrthogonalCorrectors {P.correctors if P.transient else 0};\n"
           + D.pressure_reference(P))
    if P.transient:
        return s + "    momentumPredictor yes;\n    nOuterCorrectors 1;\n    nCorrectors     3;\n" + ref + "}\n"
    return (s + ref + f"    residualControl\n    {{\n        {p:<15} {P.tol:.6g};\n        U               {P.tol:.6g};\n"
            f"        {T:<15} {P.heat.tol:.6g};\n    }}\n}}\n\n"
            f"relaxationFactors\n{{\n    fields\n    {{\n        {p:<15} 0.7;\n    }}\n"
            f"    equations\n    {{\n        U               0.3;\n        {T:<15} 1;\n    }}\n}}\n")


def write_case(P: FoamPlan, layout: BlockLayout, case: str):
    """system/ and constant/ (the fields in 0/ need the mesh: write_fields after blockMesh)."""
    from .blocks import block_mesh_dict, one_grading_per_block
    if not isinstance(layout, BlockLayout):
        pass                                            # the mesh is there already (gmshmesh.write_mesh)
    elif P.dialect.extend:                                # the place its blockMesh reads
        dicts.write(os.path.join(case, "constant", "polyMesh", "blockMeshDict"),
                    block_mesh_dict(one_grading_per_block(layout), P.patch_types))
    else:
        dicts.write(os.path.join(case, "system", "blockMeshDict"), block_mesh_dict(layout, P.patch_types))
    dicts.write(os.path.join(case, "system", "controlDict"), _control(P))
    dicts.write(os.path.join(case, "system", "fvSchemes"), _schemes(P))
    dicts.write(os.path.join(case, "system", "fvSolution"), _solution(P))
    write_constant(P, case)
    if source := P.dialect.sources(P):
        folder, name, text = source
        dicts.write(os.path.join(case, folder, name), text)
    if P.nproc > 1:
        dicts.write(os.path.join(case, "system", "decomposeParDict"), _decompose_par_dict(P))


def write_constant(P: FoamPlan, case: str):
    for name, text in P.dialect.constant(P).items():
        dicts.write(os.path.join(case, "constant", name), text)


def temperature_difference(P: FoamPlan, pm, start) -> float:
    """The largest distance of the temperature from Tref (K), as far as the model tells: from the temperatures it gives,
    and for the given heat from conduction over the size of the model, which is more than a flow leaves."""
    Q = P.heat
    given = [start] + [s["values"][k] for s in P.heat_specs.values() for k in ("T", "Text") if k in s["values"]]
    dT = max(float(np.abs(v - P.Tref).max()) for v in given if len(v))
    size = float(np.ptp(pm.points, axis=0).max())
    q = max([float(np.abs(s["values"]["q"]).max()) for s in P.heat_specs.values() if "q" in s["values"]], default=0.0)
    heat = (q + size * max([abs(x) for x in Q.sources.values()], default=0.0)) * size / Q.k
    return max(dT, min(heat, 100.0))


def _decompose_par_dict(P: FoamPlan) -> str:
    """system/decomposeParDict: split the mesh over P.nproc subdomains (scotch, simple)."""
    method = "scotch" if P.nproc > 2 else "simple"
    return (dicts.header("dictionary", "decomposeParDict", "system")
            + f"numberOfSubdomains {P.nproc};\n"
              f"method             {method};\n\n"
              f"simpleCoeffs\n{{\n    n                ({P.nproc} 1 1);\n    delta            1e-10;\n}}\n\n"
              f"scotchCoeffs\n{{\n}}\n\n"
              "hierarchicalCoeffs\n{\n    n                (1 1 1);\n    delta            1e-10;\n    order            xyz;\n}\n")


STEADY_FLOW = ("simpleFoam", "buoyantBoussinesqSimpleFoam")      # solvers whose "time" counts SIMPLE iterations


def iterates(P) -> bool:
    """The "time" of the solver counts iterations: a stationary flow, or stationary conduction on an unstructured mesh,
    where a part of every flux is taken from the solve before."""
    return P.app in STEADY_FLOW or (P.app == "laplacianFoam" and not getattr(P, "transient", False)
                                    and getattr(P, "non_orth", None) is not None)


CMU = 0.09                                          # the k-epsilon / k-omega model constant C_mu
PRESSURE = ("pressure", "pressure_normal", "open")     # boundaries that fix the pressure
_OPEN = ("inlet_normal", "inlet_field") + PRESSURE
NO_INERTIA = 1e-12                                  # the density of a Stokes flow relative to the real one


def turbulence_scales(P: FoamPlan, specs: dict, speed_init: float = 0.0) -> dict:
    """The inlet turbulence state from the user's intensity I and length scale L (OpenFOAM user-guide formulas):
    k = 1.5 (U I)^2, epsilon = Cmu^0.75 k^1.5 / L, omega = sqrt(k) / (Cmu^0.25 L), nut = k/omega (Cmu k^2/epsilon).

    U is the inflow speed; with no velocity inlet it is the largest initial speed, else the Bernoulli speed of the
    largest pressure difference between the open boundaries.  L defaults to 7 % of the inlet's hydraulic length: the
    channel height in 2D, the diameter of a pipe (2 (r_o - r_i) of a ring) in an axisymmetric model, 4 A / P of the
    (rectangular) inlet in 3D.  Returns per-patch arrays for the velocity
    inlets ("k_in", "eps_in", "omega_in") and the reference values for everything else."""
    vel = {b: s for b, s in specs.items() if s["kind"] in ("inlet_normal", "inlet_field")}
    if vel:
        uref = max(float(np.linalg.norm(s["U"], axis=1).max()) for s in vel.values())
    elif speed_init > 0:
        uref = speed_init
    else:
        pv = [float(np.mean(s["p"])) for s in specs.values() if "p" in s]
        uref = float(np.sqrt(2 * (max(pv) - min(pv)))) if len(pv) > 1 else 0.0
    L = P.turb_length
    if L is None:
        ref = vel or {b: s for b, s in specs.items() if s["kind"] in _OPEN}
        size = []
        for s in ref.values():
            ext = np.sort(np.asarray(s["extent"])[:P.sdim])[::-1]          # in-plane extents, largest first
            size.append(float(ext[0]) * (2 if P.axi else 1) if P.sdim == 2 else 2 * ext[0] * ext[1] / (ext[0] + ext[1]))
        L = 0.07 * max(size) if size and max(size) > 0 else 1.0
    I = P.turb_intensity

    def scales(u):
        k = np.maximum(1.5 * (np.asarray(u) * I) ** 2, 1e-12)
        return k, CMU ** 0.75 * k ** 1.5 / L, np.sqrt(k) / (CMU ** 0.25 * L)
    k0, e0, w0 = (float(x) for x in scales(uref))
    out = {"k": k0, "epsilon": e0, "omega": w0, "nut": CMU * k0 ** 2 / e0 if P.turbulence == "k_epsilon" else k0 / w0,
           "L": L, "U": uref}
    for b, s in vel.items():
        k, e, w = scales(np.linalg.norm(s["U"], axis=1))
        out[b] = {"k": k, "epsilon": e, "omega": w}
    return out


def _turb_bc(specs: dict, ref: dict, field: str) -> str:
    """boundaryField of a scalar RAS field (k / epsilon / omega / nut), ESI conventions: kqRWallFunction,
    epsilonWallFunction and omegaWallFunction on walls with nutkWallFunction for nut; nut `calculated` elsewhere;
    the inlet values from the intensity and length scale; inletOutlet where a pressure condition lets flow either way."""
    v0 = ref[field]
    wall = {"k": "kqRWallFunction", "epsilon": "epsilonWallFunction", "omega": "omegaWallFunction",
            "nut": "nutkWallFunction"}[field]
    body = ""
    for b, s in sorted(specs.items()):
        kind, nf = s["kind"], len(s["faces"])
        if kind == "symmetry":
            body += _entry(f"bnd{b}", "type symmetryPlane;")
        elif kind == "wall":
            body += _entry(f"bnd{b}", f"type {wall};\nvalue uniform {dicts.fmt(0.0 if field == 'nut' else v0)};")
        elif field == "nut":
            body += _entry(f"bnd{b}", f"type calculated;\nvalue uniform {dicts.fmt(v0)};")
        elif kind in ("inlet_normal", "inlet_field"):
            body += _entry(f"bnd{b}", f"type fixedValue;\nvalue {dicts.field_value(ref[b][field], nf)};")
        elif kind in PRESSURE:
            body += _entry(f"bnd{b}", f"type inletOutlet;\ninletValue uniform {dicts.fmt(v0)};\n"
                                      f"value uniform {dicts.fmt(v0)};")
        else:                                           # slip
            body += _entry(f"bnd{b}", "type zeroGradient;")
    return body


def _turbulence_fields(P: FoamPlan, tdir: str, n_cells: int, specs: dict, empty: str, speed_init: float = 0.0) -> None:
    """0/k, 0/epsilon|omega and 0/nut for a RAS simulation, started from the inlet turbulence state."""
    sec, dim = {"k_epsilon": ("epsilon", "[0 2 -3 0 0 0 0]"),
                "k_omega_sst": ("omega", "[0 0 -1 0 0 0 0]")}.get(P.turbulence, (None, None))   # omega is 1/s
    if sec is None:
        return
    ref = turbulence_scales(P, specs, speed_init)
    for name, dims in (("k", "[0 2 -2 0 0 0 0]"), (sec, dim), ("nut", "[0 2 -1 0 0 0 0]")):
        text = (dicts.header("volScalarField", name, "0")
                + f"dimensions      {dims};\n\ninternalField   uniform {dicts.fmt(ref[name])};\n\n"
                  f"boundaryField\n{{\n{_turb_bc(specs, ref, name)}{empty}}}\n")
        dicts.write(os.path.join(tdir, name), text)

def _normals(pm, fl) -> np.ndarray:
    n = pm.face_areas[fl]
    return n / np.linalg.norm(n, axis=1)[:, None]


def plane_symmetry(P: FoamPlan, pm) -> bool:
    """A symmetryPlane patch must be a plane: a curved Symmetry boundary becomes a slip boundary, which is the same condition
    (no flow through it, no shear).  True when a patch changed."""
    changed = False
    for b, t in list(P.patch_types.items()):
        if t != "symmetryPlane":
            continue
        n = _normals(pm, pm.patch_faces(f"bnd{b}"))
        if len(n) and not np.allclose(n, n[0], rtol=0, atol=1e-6):
            P.patch_types[b], P.bcs[b], changed = "wall", ("slip", {}), True
    return changed


def boundary_specs(P: FoamPlan, pm) -> dict:
    """Per patch: the face list, outward normals, centres (SI) and the evaluated boundary values (SI, not kinematic)."""
    out = {}
    areas, group_areas = {}, {}
    for b, (group, _) in P.inlet_rates.items():
        areas[b] = np.linalg.norm(pm.face_areas[pm.patch_faces(f"bnd{b}")], axis=1).sum()
        if not np.isfinite(areas[b]) or areas[b] <= 0:
            _fail(f"{P.labels[b]}: boundary {b} has no finite inlet area.")
        group_areas[group] = group_areas.get(group, 0.) + areas[b]
    # the part of the rate that enters the modelled piece: a layer of that depth of one metre, or the wedge of the full turn
    depth = WEDGE / np.pi if P.axi else float(np.ptp(pm.points[:, 2])) if P.sdim == 2 and areas else 1.
    for b, (kind, ex) in P.bcs.items():
        fl = pm.patch_faces(f"bnd{b}")
        C = pm.face_centres[fl]
        n = _normals(pm, fl)
        own = pm.owner[fl]
        d = np.einsum("ij,ij->i", n, C - pm.cell_centres[own])
        if kind == "temp" and P.non_orth is not None:
            # OpenFOAM takes the heat flux from the difference to the cell centre over the distance d along the normal: the
            # temperature belongs to the foot of that normal.  The flux of a linear temperature is then exact.
            C = pm.cell_centres[own] + d[:, None] * n
        vals = {k: P.values(e, C) for k, e in ex.items()}
        corners = np.unique(pm.faces[fl])
        pts = pm.points[corners[corners >= 0]]
        out[b] = {"kind": kind, "expr": ex, "faces": fl, "normals": n, "centres": C, "values": vals, "cells": own, "delta": d,
                  "extent": np.ptp(pts, axis=0)}
        if b in P.inlet_rates:
            group, rate = P.inlet_rates[b]
            speed = rate * depth / group_areas[group]
            if not np.isfinite(speed) or speed <= 0:
                _fail(f"{P.labels[b]}: the specified rate and area do not yield a positive finite speed.")
            vals["U0"] = np.full(len(fl), speed)
            out[b]["volume_flow_rate"] = speed * areas[b]
    return out


def _entry(name: str, body: str) -> str:
    return f"    {name}\n    {{\n" + "\n".join(f"        {line}" for line in body.strip().splitlines()) + "\n    }\n"


def write_fields(P: FoamPlan, pm, case: str, start_name: str = "0"):
    """0/U and 0/p (Laminar Flow) or 0/T (heat), with per-face values where they vary; all of them, with p_rgh for p,
    in a nonisothermal flow (the specs of the temperature are then in P.heat_specs)."""
    if P.heat is not None:
        P.heat.patch_types = dict(P.patch_types)        # one mesh: a symmetryPlane patch is one for T, too
        P.heat_specs = write_fields(P.heat, pm, case, start_name)
    specs = boundary_specs(P, pm)
    dom = pm.cell_zone()
    cc = pm.cell_centres
    tdir = os.path.join(case, start_name)
    empty = P.planes

    def internal(name):
        v = np.zeros(pm.n_cells)
        for d, ex in P.init.items():
            sel = dom == d
            if name in ex and np.any(sel):
                v[sel] = P.values(ex[name], cc[sel])
        return v

    if P.heat is not None and P.dialect.thermal_density:    # the fluid of write_case, now with the scale of this model
        start = np.concatenate([P.heat.values(ex["T"], cc[dom == d]) for d, ex in P.heat.init.items()
                                if "T" in ex and np.any(dom == d)] or [np.zeros(0)])
        P.dT = temperature_difference(P, pm, start)
        write_constant(P, case)

    if P.physics == "spf":
        U = np.column_stack([internal(c) for c in "xyz"])
        if P.sdim == 2:
            U[:, 2] = 0.0
        # A uniform volume force F is the gradient of F.x: the solver gets p - F.x and no force, which is exact on every
        # mesh, and the conversion adds F.x again.
        pk = (internal("p") - cc @ P.force) / P.rho
        unit, pdims = P.dialect.pressure_unit(P)
        ub, pbody = "", ""
        for b, s in sorted(specs.items()):
            kind, n, nf = s["kind"], s["normals"], len(s["faces"])
            if kind == "wall":
                ub += _entry(f"bnd{b}", P.dialect.no_slip)
            elif kind == "slip":
                ub += _entry(f"bnd{b}", "type slip;")
            elif kind in ("inlet_normal", "inlet_field"):
                if kind == "inlet_normal":
                    val = -s["values"]["U0"][:, None] * n
                else:
                    val = np.column_stack([s["values"][c] for c in "xyz"])
                if P.sdim == 2:
                    val[:, 2] = 0.0
                s["U"] = val
                condition = "type fixedValue;"
                if "volume_flow_rate" in s and not P.dialect.extend:    # foam-extend names the entry otherwise: the same velocity
                    condition = f"type flowRateInletVelocity;\nvolumetricFlowRate {dicts.fmt(s['volume_flow_rate'])};"
                ub += _entry(f"bnd{b}", f"{condition}\nvalue {dicts.field_value(val, nf)};")
            elif kind == "pressure":
                ub += _entry(f"bnd{b}", "type zeroGradient;")
            elif kind == "open":
                ub += _entry(f"bnd{b}", "type pressureInletOutletVelocity;\nvalue uniform (0 0 0);")
            elif kind == "pressure_normal":
                vf = np.eye(3) - n[:, :, None] * n[:, None, :]
                vf = vf[:1] if np.allclose(n, n[0], rtol=0, atol=1e-9) else vf      # a plane boundary: one value
                st = np.column_stack([vf[:, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))])
                ub += _entry(f"bnd{b}", "type directionMixed;\nrefValue uniform (0 0 0);\nrefGradient uniform (0 0 0);\n"
                                        f"valueFraction {dicts.field_value(st, nf)};\nvalue uniform (0 0 0);")
            elif kind == "symmetry":
                ub += _entry(f"bnd{b}", "type symmetryPlane;")
            if P.heat is not None and kind in ("wall", "slip", "inlet_normal", "inlet_field"):
                pbody += _entry(f"bnd{b}", P.dialect.wall_pressure(P))
            elif kind in PRESSURE:
                pv = (s["values"]["p"] - s["centres"] @ P.force) / P.rho
                s["p"] = pv
                pbody += _entry(f"bnd{b}", P.dialect.fixed_pressure(P, pv, s["centres"]))
            elif kind == "symmetry":
                pbody += _entry(f"bnd{b}", "type symmetryPlane;")
            else:
                pbody += _entry(f"bnd{b}", "type zeroGradient;")
        dicts.write(os.path.join(tdir, "U"), dicts.header("volVectorField", "U", start_name)
                    + f"dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   {dicts.field_value(U, len(U))};\n\n"
                      f"boundaryField\n{{\n{ub}{empty}}}\n")
        pname = "p" if P.heat is None else P.dialect.equation(P, "p_rgh")
        if any(P.force):                                    # start from the fluid at rest, not from an unbalanced weight
            given = [s["p"] for s in specs.values() if "p" in s]
            pk = np.full(len(pk), np.concatenate(given).mean() if given else 0.0)

        def pressure(name, values, boundary):
            note = "" if unit != 1 else "// kinematic pressure p/rho (m^2/s^2); Studio converts it back to Pa\n"
            dicts.write(os.path.join(tdir, name), dicts.header("volScalarField", name, start_name)
                        + note + f"dimensions      {pdims};\n\ninternalField   {dicts.field_value(values, len(values))};\n\n"
                                 f"boundaryField\n{{\n{boundary}{empty}}}\n")
        pressure(pname, pk * unit, pbody)
        if P.heat is not None:
            calc = "".join(_entry(f"bnd{b}", "type symmetryPlane;" if s["kind"] == "symmetry" else
                                  "type calculated;\nvalue uniform 0;") for b, s in sorted(specs.items()))
            if P.dialect.thermal_density:
                # The density needs a pressure field, which the solver computes from now on.  It starts with
                # p_rgh = p - rho g.x, on the boundary, too: a zero there would leave the whole weight in p_rgh, which the
                # least-squares gradient of the non-orthogonal correction reads.
                weight = np.asarray(P.g, float) * P.dialect.boussinesq_scale(P)[0]
                start = float(np.mean(pk))
                pressure("p", (pk + cc @ weight) * unit, "".join(
                    _entry(f"bnd{b}", "type symmetryPlane;" if s["kind"] == "symmetry" else "type calculated;\nvalue "
                           + dicts.field_value((start + s["centres"] @ weight) * unit, len(s["faces"])) + ";")
                    for b, s in sorted(specs.items())))
            dims = "[1 -1 -1 0 0 0 0]" if P.dialect.thermal_density else "[0 2 -1 0 0 0 0]"
            dicts.write(os.path.join(tdir, "alphat"), dicts.header("volScalarField", "alphat", start_name)
                        + f"// laminar: no turbulent heat conduction\ndimensions      {dims};\n\n"
                          f"internalField   uniform 0;\n\nboundaryField\n{{\n{calc}{empty}}}\n")
        if P.turbulence:
            _turbulence_fields(P, tdir, pm.n_cells, specs, empty, float(np.linalg.norm(U, axis=1).max()))
    else:
        T = internal("T")
        tb = ""
        for b, s in sorted(specs.items()):
            kind, nf = s["kind"], len(s["faces"])
            if kind == "temp":
                tb += _entry(f"bnd{b}", f"type fixedValue;\nvalue {dicts.field_value(s['values']['T'], nf)};")
            elif kind == "zero":
                tb += _entry(f"bnd{b}", "type symmetryPlane;" if P.patch_types.get(b) == "symmetryPlane"
                             else "type zeroGradient;")
            elif kind == "flux":
                g = s["values"]["q"] / P.k
                tb += _entry(f"bnd{b}", f"type fixedGradient;\ngradient {dicts.field_value(g, nf)};")
            elif kind == "conv":
                h, Te = s["values"]["h"], s["values"]["Text"]
                f = h / (h + P.k / s["delta"])
                s["f"] = f
                tb += _entry(f"bnd{b}", f"type mixed;\nrefValue {dicts.field_value(Te, nf)};\n"
                                        f"refGradient uniform 0;\nvalueFraction {dicts.field_value(f, nf)};\n"
                                        f"value {dicts.field_value(Te, nf)};")
        dicts.write(os.path.join(tdir, "T"), dicts.header("volScalarField", "T", start_name)
                    + f"dimensions      [0 0 0 1 0 0 0];\n\ninternalField   {dicts.field_value(T, len(T))};\n\n"
                      f"boundaryField\n{{\n{tb}{empty}}}\n")
        if P.dialect.own_solver(P):
            q = np.zeros(pm.n_cells)
            for d, power in P.sources.items():
                q[dom == d] = power / (P.rho * P.cp)
            zero = "".join(_entry(f"bnd{b}", "type symmetryPlane;" if P.patch_types.get(b) == "symmetryPlane"
                                  else "type zeroGradient;") for b in sorted(specs))
            dicts.write(os.path.join(tdir, "heatSource"), dicts.header("volScalarField", "heatSource", start_name)
                        + f"// Q/(rho Cp)\ndimensions      [0 0 -1 1 0 0 0];\n\n"
                          f"internalField   {dicts.field_value(q, len(q))};\n\nboundaryField\n{{\n{zero}{empty}}}\n")
        if P.dialect.passive_scalar(P):                 # scalarTransportFoam: a fluid at rest
            zero = "".join(_entry(f"bnd{b}", "type fixedValue;\nvalue uniform (0 0 0);") for b in sorted(specs))
            dicts.write(os.path.join(tdir, "U"), dicts.header("volVectorField", "U", start_name)
                        + f"dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (0 0 0);\n\n"
                          f"boundaryField\n{{\n{zero}{empty}}}\n")
    return specs


def time_name(t: float) -> str:
    """OpenFOAM's directory name of time t (timeFormat general, timePrecision 12)."""
    return f"{t:.12g}"
