"""Structural, definitions, study and results node types."""
from __future__ import annotations

from .model import NodeType, Prop, register

# --------------------------------------------------------------------------- root & definitions
register(NodeType("root", "Root", "root", "root", deletable=False, can_disable=False, numbered=False,
                  children=["component", "study"], props=[
                      Prop("unit_system", "Unit system:", "choice", "SI", choices=[("SI", "SI")], section="Unit System"),
                      Prop("author", "Author:", "string", "", section="Presentation"),
                      Prop("description", "Description:", "text", "", section="Presentation"),
                  ]))
register(NodeType("global", "Global Definitions", "global", "global_defs", label="Global Definitions", numbered=False,
                  deletable=False, can_disable=False,
                  children=["params", "func.analytic", "func.interp", "func.step", "func.ramp", "func.rect", "func.pw",
                            "constants"]))
register(NodeType("constants", "Physical Constants", "const", "constants", props=[
    Prop("values", "", "table", [], section="Physical Constants",
         columns=[("name", "Name"), ("expr", "Value"), ("descr", "Description")]),
]))
register(NodeType("params", "Parameters", "param", "parameters", props=[
    Prop("table", "", "table", [], section="Parameters",
         columns=[("name", "Name"), ("expr", "Expression"), ("value", "Value"), ("descr", "Description")]),
]))
register(NodeType("func.analytic", "Analytic", "an", "functions", props=[
    Prop("fname", "Function name:", "string", "an1", section="Definition"),
    Prop("expr", "Expression:", "string", "x", section="Definition"),
    Prop("args", "Arguments:", "string", "x", section="Definition", tip="Comma-separated argument names"),
]))
register(NodeType("func.interp", "Interpolation", "int", "functions", props=[
    Prop("fname", "Function name:", "string", "int1", section="Definition"),
    Prop("table", "", "table", [{"x": "0", "y": "0"}, {"x": "1", "y": "1"}], section="Definition",
         columns=[("x", "t"), ("y", "f(t)")]),
]))
register(NodeType("func.step", "Step", "step", "functions",
                  description="Smooth (C2 quintic) or sharp step transition from From to To at Location.",
                  props=[
                      Prop("fname", "Function name:", "string", "step1", section="Definition"),
                      Prop("loc", "Location:", default="0", section="Parameters"),
                      Prop("from_v", "From:", default="0", section="Parameters"),
                      Prop("to_v", "To:", default="1", section="Parameters"),
                      Prop("smooth_on", "Smoothing (C2 transition zone)", "bool", True, section="Smoothing"),
                      Prop("smooth", "Size of transition zone:", default="0.1", section="Smoothing",
                           visible=lambda p: bool(p.get("smooth_on", True))),
                  ]))
register(NodeType("func.ramp", "Ramp", "rm", "functions",
                  description="Linear ramp starting at Location with the given Slope and optional Cutoff.",
                  props=[
                      Prop("fname", "Function name:", "string", "rm1", section="Definition"),
                      Prop("loc", "Location:", default="0", section="Parameters"),
                      Prop("slope", "Slope:", default="1", section="Parameters"),
                      Prop("cutoff_on", "Cutoff", "bool", False, section="Parameters"),
                      Prop("cutoff", "Cutoff value:", default="1", section="Parameters",
                           visible=lambda p: bool(p.get("cutoff_on"))),
                  ]))
register(NodeType("func.rect", "Rectangle", "rect", "functions",
                  description="Rectangular pulse (or periodic square wave / pulse train for pulsed processes) between "
                              "Lower limit and Upper limit.",
                  props=[
                      Prop("fname", "Function name:", "string", "rect1", section="Definition"),
                      Prop("lower", "Lower limit:", default="0", section="Parameters"),
                      Prop("upper", "Upper limit:", default="0.5", section="Parameters"),
                      Prop("val_in", "Value inside:", default="1", section="Parameters"),
                      Prop("val_out", "Value outside:", default="0", section="Parameters"),
                      Prop("periodic", "Periodic pulse train", "bool", False, section="Periodic",
                           tip="Repeat with Period T_p (for pulsed or pulse-reverse electropolishing/plating)"),
                      Prop("period", "Period:", default="1", section="Periodic",
                           visible=lambda p: bool(p.get("periodic"))),
                      Prop("smooth_on", "Smoothing (C2 transition zone)", "bool", False, section="Smoothing"),
                      Prop("smooth", "Size of transition zone:", default="0.05", section="Smoothing",
                           visible=lambda p: bool(p.get("smooth_on"))),
                  ]))
register(NodeType("func.pw", "Piecewise", "pw", "functions",
                  description="Piecewise function defined by an expression on each [Start, End) interval.",
                  props=[
                      Prop("fname", "Function name:", "string", "pw1", section="Definition"),
                      Prop("arg", "Argument:", "string", "x", section="Definition"),
                      Prop("table", "", "table", [{"start": "0", "end": "1", "expr": "1"}], section="Intervals",
                           columns=[("start", "Start"), ("end", "End"), ("expr", "Function")]),
                  ]))
register(NodeType("component", "Component", "comp", "component", deletable=True, can_disable=False,
                  children=[], props=[
                      Prop("sdim", "Space dimension:", "choice", "3D",
                           choices=[("3D", "3D"), ("2Daxi", "2D Axisymmetric"), ("2D", "2D")], section="General",
                           readonly=True),
                  ]))
register(NodeType("definitions", "Definitions", "defs", "definitions", label="Definitions", numbered=False,
                  deletable=False, can_disable=False,
                  children=["variables", "cpl.average", "cpl.integration", "cpl.maximum", "cpl.minimum",
                            "probe.domain", "probe.boundary", "probe.point", "probe.global", "dg.ddom", "dg.pnmv"]))
# Identity pairs (COMSOL: Definitions > Pairs): made by Form an Assembly where two objects touch; the physics
# interfaces keep their fields continuous across them (Elmer: mortar projection between the two sides)
register(NodeType("pair.identity", "Identity Boundary Pair", "ap", "selection_node", deletable=False,
                  description="Coinciding boundaries of two objects of an assembly. The physics fields (temperature, "
                              "electric potential, a PDE's variable) are continuous across them, as across an interior "
                              "boundary of a union; disable the pair to leave the two sides unconnected. The two "
                              "sides may have different meshes.",
                  props=[Prop("objects", "Objects:", "info", "", section="Pair"),
                         Prop("source", "Source boundaries:", "info", "", section="Source Boundaries"),
                         Prop("destination", "Destination boundaries:", "info", "", section="Destination Boundaries")]))
# Deformed geometry (COMSOL: Definitions > Deforming Domain, Prescribed Normal Mesh Velocity): in a Time Dependent
# study the physics are solved on the present shape at every step and moving boundaries carry the mesh along
register(NodeType("dg.ddom", "Deforming Domain", "dd", "feature_domain", selection="domain", selection_all=True,
                  description="Domains whose mesh follows moving boundaries in a Time Dependent study: Electrode Surfaces "
                              "with 'Deforming electrode surface' checked (they dissolve or grow at the Faraday rate) and "
                              "Prescribed Normal Mesh Velocity boundaries. The physics are solved on the present shape at "
                              "every time step; the mesh follows the moving boundaries smoothly.",
                  equation=r"$\frac{\partial \mathbf{x}}{\partial t}\cdot\mathbf{n} = v_n\quad\text{on moving boundaries}$",
                  props=[
    Prop("integrator", "Time integration of the boundary motion:", "choice", "heun",
         choices=[("heun", "Second order (Heun)"), ("euler", "First order (explicit Euler)")], section="Boundary Motion",
         tip="Heun solves the physics twice per time step (on the present and on the predicted shape) and removes the "
             "first-order time-step bias of explicit Euler"),
    Prop("cfl", "Maximum boundary motion per time step (fraction of the boundary element size):", default="0.3",
         unit="1", section="Boundary Motion",
         tip="Time steps are shortened automatically so that no moving node travels farther than this fraction of its "
             "boundary element length; the output times are always hit exactly"),
    Prop("slide", "Mesh slides along straight walls and symmetry planes", "bool", True, section="Mesh Motion",
         tip="Non-moving boundaries of the deforming domain that are straight and parallel to a coordinate plane keep "
             "their shape while nodes slide along them; other boundaries are fixed"),
    Prop("remesh", "Remesh when the mesh gets distorted", "bool", False, section="Mesh Motion",
         tip="Rebuild the mesh of the deformed shape (2D) when an element's shape quality or size drops below the given "
             "fraction of what it was after the last remeshing"),
    Prop("qmin", "Remesh below element quality ratio:", default="0.3", unit="1", section="Mesh Motion",
         visible=lambda p: bool(p.get("remesh")))]))
register(NodeType("dg.pnmv", "Prescribed Normal Mesh Velocity", "pnmv", "feature_boundary", selection="boundary",
                  description="A boundary of a Deforming Domain that moves along its normal (out of the domain) at the "
                              "given velocity, an expression of the solution on the present shape: e.g. a species flux "
                              "times M/rho for a transport-limited dissolution, or aveop1(...) to move a boundary with "
                              "the mean recession of another.",
                  equation=r"$\frac{\partial \mathbf{x}}{\partial t}\cdot\mathbf{n} = v_n$",
                  props=[Prop("vn", "Normal mesh velocity (outward):", "string", "0", section="Normal Mesh Velocity",
                              symbol="v_n", tip="m/s unless a unit is written; any result expression (solution "
                                                "variables, coupling operators, parameters)")]))
# Component couplings: nonlocal operators usable in results expressions, e.g. aveop1(T)
for _kind, _title, _prefix, _icon in (("cpl.average", "Average", "aveop", "average"),
                                      ("cpl.integration", "Integration", "intop", "integration"),
                                      ("cpl.maximum", "Maximum", "maxop", "maxmin"),
                                      ("cpl.minimum", "Minimum", "minop", "maxmin")):
    register(NodeType(_kind, _title, _prefix, _icon, selection="domain", selection_all=True,
                      description=f"{_title} coupling operator: use <name>(expression) in results, e.g. {_prefix}1(T).",
                      props=[Prop("opname", "Operator name:", "string", "", section="Operator Name"),
                             Prop("level", "Geometric entity level:", "choice", "domain",
                                  choices=[("domain", "Domain"), ("boundary", "Boundary"), ("point", "Point")],
                                  section="Source Selection")]))


def coupling_operators(model) -> dict:
    """{operator name: (kind, level, entity numbers or None for all)} from Definitions > Component Couplings."""
    out = {}
    comp = model.component
    defs = comp.child("definitions") if comp else None
    for n in (defs.children if defs else []):
        if n.kind.startswith("cpl.") and n.enabled:
            name = (n.get("opname") or n.tag).strip()
            sel = n.selection
            ents = None if (sel is None or sel.all) else list(sel.entities)
            out[name] = (n.kind.split(".", 1)[1], n.get("level", "domain"), ents)
    return out


def bind_results(model, sol, geo=None):
    """Make a Solution's result expressions read like COMSOL's: coupling operators, global parameters (with the
    sweep value it was computed for) and Definitions > Variables."""
    sol.operators = coupling_operators(model)
    try:
        params = dict(model.parameters())
    except Exception:
        params = {}
    # provenance: a parameter keeps the value the solution was computed with (editing the model afterwards does
    # not rewrite an old solution's inputs); parameters added since are available for postprocessing
    solved = sol.meta.get("params") or {}
    changed = sorted(k for k, v in solved.items() if k in params and abs(params[k] - v) > 1e-12 * max(abs(v), 1e-300))
    params.update(solved)
    sol.params_changed = changed
    if sol.meta.get("sweep_param") and sol.meta.get("sweep_value") is not None:
        params[sol.meta["sweep_param"]] = sol.meta["sweep_value"]
    params.update(sol.meta.get("sweep_params") or {})          # every swept parameter of this run
    rrows = model.results_parameter_rows()
    if rrows:
        from . import units
        rvals, _ = units.evaluate_parameters(rrows, overrides=params)
        params.update(rvals)
    sol.params = params
    from .sif import global_eval_funcs
    sol.user_funcs = global_eval_funcs(model.global_defs, params)
    comp = model.component
    sol.comp_tag = comp.tag if comp is not None else ""
    sol.comp_tags = tuple(c.tag for c in model.components())
    defs = comp.child("definitions") if comp else None
    sol.variables = {str(r["name"]).strip(): r.get("expr", "0") for n in (defs.children if defs else [])
                     if n.kind == "variables" and n.enabled for r in (n.props.get("table") or [])
                     if str(r.get("name", "")).strip()}
    from .electrochem import electrode_results
    gl, var, flux = electrode_results(model, sol, params)
    from .model import selection_entities
    for ph in (comp.children if comp else []):           # fixed-concentration boundaries carry a species reaction
        if ph.kind == "physics.tds" and ph.enabled:
            for f in ph.children:
                if f.kind == "tds.conc" and f.enabled and f.selection is not None:
                    flux = set(flux) | set(selection_entities(f, sol.meta))
    heat = {int(b) for ph in (comp.children if comp else []) if ph.kind == "physics.ht" and ph.enabled
            for f in ph.children if f.kind == "ht.temperature" and f.enabled and f.selection is not None
            for b in selection_entities(f, sol.meta)}
    if heat != sol.heat_boundaries:
        sol.heat_boundaries, sol._heat_lump, sol._lscale = heat, None, {}
    sol.globals = gl
    if flux != sol.flux_boundaries:
        sol.flux_boundaries, sol._blump, sol._lscale = flux, None, {}
    sol.variables.update(var)
    if sol.kind == "study.freq":
        from .acoustics import efc_operators, incident_variables
        try:
            sol.efc = efc_operators(model, sol, geo)
        except Exception:
            sol.efc = {}
        sol.variables.update(incident_variables(model, sol))
    return sol
register(NodeType("variables", "Variables", "var", "variables", props=[
    Prop("table", "", "table", [], section="Variables",
         columns=[("name", "Name"), ("expr", "Expression"), ("descr", "Description")]),
]))

# --------------------------------------------------------------------------- study
STEP_KINDS = ["study.stationary", "study.time", "study.eigen", "study.freq", "study.explicit", "study.raytrace"]
_PDAE = lambda p: p.get("backend") == "pdae"  # noqa: E731
register(NodeType("study", "Study", "std", "study", deletable=True, can_disable=False,
                  children=lambda st: STEP_KINDS + ["study.sweep"] + (
                      ["study.opticopt"] if any(c.kind == "study.raytrace" for c in st.children) else []), props=[
                      Prop("backend", "Solver backend:", "choice", "elmer",
                           choices=[("elmer", "Elmer"), ("openfoam", "OpenFOAM"),
                                    ("nastran", "NASTRAN-95"), ("opencourant", "OpenCourant (explicit dynamics)"),
                                    ("pdae", "pdae-asymp (Taylor polynomials, no mesh)"),
                                    ("optical", "Ray Optics (Monte Carlo ray tracing)")],
                           section="Study Settings",
                           tip="OpenFOAM solves Laminar Flow and Heat Transfer in Solids, and both coupled; "
                               "NASTRAN-95 solves stationary and "
                               "eigenfrequency Solid Mechanics and stationary Heat Transfer in Solids; OpenCourant "
                               "solves Solid Mechanics in one Explicit Dynamics step (wave propagation, impact); "
                               "pdae-asymp solves heat transfer, electrostatics, electric currents, diffusion, "
                               "elasticity, eigenfrequencies and acoustics with Taylor polynomials, without a mesh; "
                               "Ray Optics traces a Ray Tracing step (chosen automatically when the study has one); "
                               "anything else is refused at Compute."),
                      Prop("foam_mesh", "OpenFOAM mesh:", "choice", "auto",
                           choices=[("auto", "Automatic"), ("blocks", "blockMesh"),
                                    ("component", "Mesh of the component")],
                           section="Study Settings", visible=lambda p: p.get("backend") == "openfoam",
                           tip="blockMesh makes rectangular cells, for unions of axis-aligned rectangles or blocks. The mesh of "
                               "the component (Gmsh or ElmerGrid, as for Elmer) fits every shape. Automatic takes blockMesh "
                               "where it can."),
                      Prop("plots", "Generate default plots", "bool", True, section="Study Settings"),
                      Prop("convplot", "Generate convergence plots", "bool", True, section="Study Settings",
                           visible=lambda p: not _PDAE(p)),
                      Prop("np", "Number of MPI processes:", "int", 1, section="Parallel Computing",
                           visible=lambda p: not _PDAE(p),
                           tip="Elmer: requires an MPI-enabled Elmer (ElmerSolver_mpi and mpiexec). OpenFOAM: the "
                               "case is decomposed over this many ranks (decomposePar, mpirun, reconstructPar)."),
                      Prop("nonconv", "When nonlinear or coupling iterations do not converge:", "choice", "stop",
                           choices=[("stop", "Stop with an error"),
                                    ("keep", "Keep the solution, marked not converged")],
                           section="Study Settings",
                           tip="A linear solver that runs out of iterations always stops the study. Nonlinear (Newton) "
                               "and segregated coupling iterations that reach their maximum without meeting the "
                               "tolerance stop it too, unless kept: then the solution is shown, marked not converged."),
                      Prop("pdae_tol", "Relative tolerance:", default="1e-4", section="Taylor Polynomials", visible=_PDAE,
                           tip="The degree of the polynomials rises until the solver's own error estimate, relative to the "
                               "size of each unknown, is below this. Temperatures count from a level of the problem, not "
                               "from 0 K. Corners, holes and jumps slow the convergence down: 1e-3 is often enough there."),
                      Prop("pdae_time", "Time limit:", default="300", unit="s", section="Taylor Polynomials", visible=_PDAE,
                           tip="The solver stops raising the degree after this time and returns its best solution, marked "
                               "not converged. A degree it has begun is finished first, so a run can take longer."),
                      Prop("pdae_degree", "Polynomial degree (0: automatic):", "int", 0, section="Taylor Polynomials", visible=_PDAE,
                           tip="A fixed degree instead of raising it until the tolerance is met."),
                  ]))
_phys_tbl = Prop("physics", "", "physics_table", {}, section="Physics and Variables Selection")
# COMSOL: Values of Dependent Variables > Initial values of variables solved for: Solution of another study
_initsol = Prop("initsol", "Initial values from the solution of:", "study_ref", "", section="Values of Dependent Variables",
                tip="Start from another study's last solution (same mesh): the initial state of a time-dependent "
                    "study, or the initial guess of a nonlinear stationary one. The other study is computed first.")
# COMSOL: Study Extensions > Auxiliary Sweep (continuation on a physics/material/BC parameter without re-meshing)
_AUX_SWEEP = [
    Prop("aux_on", "Auxiliary sweep", "bool", False, section="Study Extensions",
         tip="Ramp a physics, material, or boundary-condition parameter without re-meshing, reusing each converged "
             "solution as the nonlinear initial guess for the next value (continuation)."),
    Prop("aux_param", "Parameter name:", "string", "", section="Study Extensions",
         visible=lambda p: bool(p.get("aux_on")),
         tip="Name of a Global Parameter (e.g. load_factor, V0, alpha)"),
    Prop("aux_values", "Parameter value list:", "string", "range(0.2,0.2,1.0)", section="Study Extensions",
         visible=lambda p: bool(p.get("aux_on")),
         tip="range(start,step,stop) or comma/space-separated values"),
    Prop("aux_unit", "Parameter unit:", "string", "", section="Study Extensions",
         visible=lambda p: bool(p.get("aux_on"))),
    Prop("aux_cont", "Run continuation for parameter:", "choice", "on",
         choices=[("on", "On (reuse previous solution)"), ("off", "Off (independent solves)")],
         section="Study Extensions", visible=lambda p: bool(p.get("aux_on"))),
    Prop("aux_backtrack", "Adaptive step bisection on non-convergence", "bool", True,
         section="Study Extensions",
         visible=lambda p: bool(p.get("aux_on")) and p.get("aux_cont", "on") == "on",
         tip="Automatically bisect the continuation step (up to 4 levels) when a nonlinear step fails to converge, "
             "marching through intermediate anchor values from the last converged solution."),
]
register(NodeType("study.stationary", "Stationary", "stat", "stationary", props=[
    Prop("coupling", "Max coupling iterations:", "int", 30, section="Study Settings",
         tip="Steady State Max Iterations when several physics are solved together"),
    Prop("coupling_tol", "Coupling tolerance:", "string", "1e-6", section="Study Settings",
         tip="Relative change at which the segregated (physics-by-physics) iteration stops"),
    Prop("coupling_relax", "Coupling damping factor:", "string", "1", section="Study Settings",
         tip="Under-relaxation of every coupled physics between segregated iterations; lower it (e.g. 0.5, 0.25) "
             "when the coupled iteration oscillates and grows (a loop gain G > 1 needs a factor below 2/(1+G)). "
             "With buoyancy (Nonisothermal Flow), 1 means 0.5 and the default 30 iterations mean 100"),
    *_AUX_SWEEP, _phys_tbl, _initsol]))
register(NodeType("study.time", "Time Dependent", "time", "time_dependent", props=[
    Prop("tunit", "Time unit:", "choice", "s", choices=[("s", "s"), ("ms", "ms"), ("min", "min"), ("h", "h"), ("d", "d")],
         section="Study Settings"),
    Prop("times", "Output times:", "string", "range(0,0.1,1)", section="Study Settings",
         tip="range(start,step,stop), a list of times, or several ranges with growing steps, e.g. "
             "range(0,0.01,0.1) range(0.2,0.1,1) range(2,1,100); the solver steps from one output time to the next"),
    Prop("substeps", "Solver steps per output step:", "int", 1, section="Study Settings"),
    Prop("method", "Timestepping method:", "choice", "bdf",
         choices=[("bdf", "BDF (default)"),
                  ("bossak", "Bossak (second-order dynamics)"),
                  ("newmark", "Newmark (second-order dynamics)")],
         section="Study Settings",
         tip="Time integration method. First-order equations use BDF; second-order structural dynamics default to "
             "Bossak (alpha = -0.05) unless overridden here with Bossak (custom alpha) or Newmark (custom beta)."),
    Prop("bdf", "BDF order:", "choice", "2", choices=[("1", "1 (backward Euler)"), ("2", "2")],
         section="Study Settings", visible=lambda p: p.get("method", "bdf") == "bdf"),
    Prop("bossak_alpha", "Bossak alpha:", "string", "-0.05", section="Study Settings",
         visible=lambda p: p.get("method", "bdf") == "bossak",
         tip="Numerical damping parameter for Bossak integration (Elmer default -0.05; 0.0 gives zero numerical "
             "damping, equivalent to the undamped Newmark trapezoidal rule)."),
    Prop("newmark_beta", "Newmark beta:", "string", "0.25", section="Study Settings",
         visible=lambda p: p.get("method", "bdf") == "newmark",
         tip="Newmark parameter beta (default 0.25: average acceleration / undamped trapezoidal rule)."),
    Prop("coupling", "Max coupling iterations per step:", "int", 10, section="Study Settings"),
    _phys_tbl, _initsol]))
register(NodeType("study.eigen", "Eigenfrequency", "eig", "eigenfrequency", props=[
    Prop("analysis", "Analysis:", "choice", "modal",
         choices=[("modal", "Eigenfrequency"),
                  ("prestress", "Prestressed eigenfrequency (geometric stiffness of the loads)"),
                  ("buckling", "Linear buckling (critical load factors)")],
         section="Study Settings",
         tip="Prestressed: Solid Mechanics solves its loads statically first, then the eigenfrequencies of the "
             "structure stiffened (tension) or softened (compression) by that stress. Linear buckling: the "
             "eigenvalues are the factors by which the loads must be scaled to buckle the structure, listed in "
             "place of the eigenfrequencies"),
    Prop("neig", "Desired number of eigenfrequencies:", "int", 6, section="Study Settings"),
    Prop("shift", "Search for eigenfrequencies around:", default="0", unit="Hz", section="Study Settings",
         visible=lambda p: p.get("analysis", "modal") != "buckling"),
    _phys_tbl]))
register(NodeType("study.freq", "Frequency Domain", "freq", "frequency_domain", props=[
    Prop("funit", "Frequency unit:", "choice", "Hz", choices=[("Hz", "Hz"), ("kHz", "kHz"), ("MHz", "MHz")],
         section="Study Settings"),
    Prop("freqs", "Frequencies:", "string", "500", section="Study Settings",
         tip="A single value, a list, or range(start,step,stop)"),
    *_AUX_SWEEP, _phys_tbl]))
register(NodeType("study.explicit", "Explicit Dynamics", "expd", "explicit_dynamics", props=[
    Prop("end_time", "End time:", "string", "1.0", section="Study Settings", unit="s",
         tip="Simulation end time (s)"),
    Prop("output_interval", "Output interval:", "string", "0.1", section="Study Settings", unit="s",
         tip="Time between written animation frames"),
    Prop("min_dt", "Minimum time step (mass scaling):", "string", "", section="Study Settings", unit="s",
         tip="Blank: the solver chooses the stable step. A value: /DT/NODA/CST adds mass to the nodes whose stable step "
             "would be shorter, which changes the dynamics"),
    Prop("initial_velocity", "Initial velocity:", "string", "", section="Explicit Dynamics",
         tip="vx vy [vz] in m/s, applied at t = 0 to every node not covered by an Initial Velocity feature of Solid "
             "Mechanics; the nodes of a Fixed Constraint stay at rest"),
    Prop("yield_stress", "Yield stress:", "string", "", section="Explicit Dynamics", unit="Pa",
         tip="Blank: linear elastic (/MAT/ELAST). A value: elastic-plastic with von Mises yield (/MAT/PLAS_JOHNS)"),
    Prop("hardening", "Hardening modulus:", "string", "0", section="Explicit Dynamics", unit="Pa",
         tip="Linear isotropic hardening, d(sigma_y)/d(plastic strain); 0 is perfectly plastic"),
    _phys_tbl]))
register(NodeType("study.sweep", "Parametric Sweep", "param", "parametric_sweep", props=[
    Prop("stype", "Sweep type:", "choice", "specified",
         choices=[("specified", "Specified combinations"), ("all", "All combinations")], section="Study Settings",
         tip="Specified: the i-th values of every parameter go together; All: every combination"),
    Prop("pname", "Parameter name:", "string", "", section="Study Settings"),
    Prop("pvalues", "Parameter value list:", "string", "range(1,1,3)", section="Study Settings"),
    Prop("punit", "Parameter unit:", "string", "", section="Study Settings"),
    Prop("more", "More parameters:", "table", [], section="Study Settings",
         columns=[("name", "Parameter name"), ("values", "Parameter value list"), ("unit", "Parameter unit")]),
    Prop("reuse", "Reuse solution from previous step:", "choice", "auto",
         choices=[("auto", "Automatic"), ("off", "Off")], section="Study Settings",
         tip="Stationary steps start from the previous parameter's solution when the mesh is unchanged "
             "(continuation); Off starts every run from the initial values"),
]))
register(NodeType("study.solvers", "Solver Configurations", "sols", "solver_config", label="Solver Configurations",
                  numbered=False, deletable=True, can_disable=False, children=["study.solver"]))
register(NodeType("study.solver", "Solver", "s", "solver", props=[
    Prop("physics", "Physics interface:", "info", "", section="General"),
    Prop("lin", "Linear solver:", "choice", "auto",
         choices=[("auto", "Automatic (direct for small, iterative for large)"), ("direct", "Direct"),
                  ("iterative", "Iterative")], section="Linear Solver"),
    Prop("direct", "Direct solver:", "choice", "UMFPack",
         choices=[("UMFPack", "UMFPACK"), ("MUMPS", "MUMPS"), ("Banded", "Banded (LAPACK)")], section="Linear Solver",
         visible=lambda p: p.get("lin") == "direct"),
    Prop("iter", "Iterative method:", "choice", "BiCGStabl",
         choices=[("BiCGStab", "BiCGStab"), ("BiCGStabl", "BiCGStab(l)"), ("GCR", "GCR"), ("CG", "Conjugate gradients"),
                  ("GMRES", "GMRES"), ("TFQMR", "TFQMR"), ("Idrs", "IDR(s)")], section="Linear Solver",
         visible=lambda p: p.get("lin") == "iterative"),
    Prop("prec", "Preconditioner:", "choice", "ILU1",
         choices=[("ILU0", "ILU(0)"), ("ILU1", "ILU(1)"), ("ILU2", "ILU(2)"), ("ILUT", "ILUT"), ("Diagonal", "Jacobi"),
                  ("None", "None")], section="Linear Solver", visible=lambda p: p.get("lin") == "iterative"),
    Prop("tol", "Relative tolerance:", default="1e-10", section="Linear Solver", visible=lambda p: p.get("lin") != "direct"),
    Prop("maxit", "Maximum number of iterations:", "int", 1000, section="Linear Solver",
         visible=lambda p: p.get("lin") != "direct"),
    Prop("nl_maxit", "Maximum nonlinear iterations:", "int", 0, section="Nonlinear Solver",
         tip="0 = interface default"),
    Prop("nl_tol", "Nonlinear tolerance:", default="1e-7", section="Nonlinear Solver"),
    Prop("relax", "Damping (relaxation) factor:", default="1", section="Nonlinear Solver"),
    Prop("extra", "Additional SIF keywords:", "text", "", section="Advanced"),
]))

# --------------------------------------------------------------------------- results
CMAPS = [(c, c) for c in ("RainbowLight", "Rainbow", "ThermalLight", "Thermal", "Wave", "WaveLight", "Cyclic",
                          "GrayScale", "Traffic", "Viridis", "Cividis", "Plasma", "Magma", "Jupiter", "Prism")]
register(NodeType("results", "Results", "results", "results", label="Results", numbered=False, deletable=False,
                  can_disable=False, children=["results.params", "pg3d", "pg2d", "pg1d", "pgpolar", "results.datasets",
                                               "results.derived", "results.tables", "results.export", "results.particles",
                                               "results.optical", "results.dose", "raytrace.plot", "raytrace.report"]))
register(NodeType("results.params", "Parameters", "rpar", "parameters",
                  description="Postprocessing parameters evaluated without re-running the solver. "
                              "Can reference global parameters, units, and other results parameters.", props=[
    Prop("table", "", "table", [], section="Parameters",
         columns=[("name", "Name"), ("expr", "Expression"), ("value", "Value"), ("descr", "Description")]),
]))
register(NodeType("results.datasets", "Datasets", "dsets", "dataset", label="Datasets", numbered=False, deletable=False,
                  can_disable=False, children=["dset.solution", "dset.cutline", "dset.cutpoint", "dset.cutplane",
                                               "dset.parext", "dset.revolution", "dset.mirror", "dset.array",
                                               "dset.join", "dset.grid3d", "dset.grid2d", "dset.paramcurve",
                                               "dset.optical"]))
register(NodeType("results.derived", "Derived Values", "dvals", "derived_values", label="Derived Values", numbered=False,
                  deletable=False, can_disable=False,
                  children=["eval.point", "eval.volint", "eval.surfint", "eval.avg", "eval.max", "eval.min",
                            "eval.global"]))
register(NodeType("results.tables", "Tables", "tbls", "table", label="Tables", numbered=False, deletable=False,
                  can_disable=False, children=["table"]))
register(NodeType("results.export", "Export", "exps", "export", label="Export", numbered=False, deletable=False,
                  can_disable=False, children=["export.image", "export.anim", "export.data", "export.vtu",
                                               "export.report"]))

register(NodeType("dset.solution", "Solution", "dset", "solution", props=[
    Prop("study", "Study:", "study_ref", "", section="Solution"),
    Prop("sweepidx", "Parameter value index (sweep, -1 = last):", "string", "-1", section="Solution"),
]))
register(NodeType("dset.cutline", "Cut Line", "cln", "cut_line", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("x0", "Point 1, x:", default="0", unit="LEN", section="Line Data"),
    Prop("y0", "Point 1, y:", default="0", unit="LEN", section="Line Data"),
    Prop("z0", "Point 1, z:", default="0", unit="LEN", section="Line Data", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("x1", "Point 2, x:", default="1", unit="LEN", section="Line Data"),
    Prop("y1", "Point 2, y:", default="0", unit="LEN", section="Line Data"),
    Prop("z1", "Point 2, z:", default="0", unit="LEN", section="Line Data", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("res", "Resolution (points):", "int", 200, section="Line Data"),
]))
register(NodeType("dset.cutpoint", "Cut Point", "cpt", "cut_point", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("x", "x:", "string", "0", section="Point Data", tip="Space-separated list for several points"),
    Prop("y", "y:", "string", "0", section="Point Data"),
    Prop("z", "z:", "string", "0", section="Point Data", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("snap", "Snap to closest boundary", "bool", False, section="Point Data"),
]))
register(NodeType("dset.cutplane", "Cut Plane", "cpl", "cut_plane", dims=(3,), props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("ptype", "Plane type:", "choice", "general", choices=[("quick", "Quick"), ("general", "General")],
         section="Plane Data"),
    Prop("plane", "Plane:", "choice", "yz", choices=[("xy", "xy-planes"), ("yz", "yz-planes"), ("zx", "zx-planes")],
         section="Plane Data", visible=lambda p: p.get("ptype") == "quick"),
    Prop("coord", "Coordinate:", default="0", unit="LEN", section="Plane Data", visible=lambda p: p.get("ptype") == "quick"),
    Prop("px", "Point, x:", default="0", unit="LEN", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
    Prop("py", "Point, y:", default="0", unit="LEN", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
    Prop("pz", "Point, z:", default="0", unit="LEN", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
    Prop("nx", "Normal, x:", default="1", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
    Prop("ny", "Normal, y:", default="0", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
    Prop("nz", "Normal, z:", default="0", section="Plane Data", visible=lambda p: p.get("ptype") != "quick"),
]))
register(NodeType("dset.parext", "Parametric Extrusion 2D", "pext", "dataset", props=[
    Prop("data", "Dataset (cut plane or 2D solution):", "dataset", "", section="Data"),
    Prop("values", "Parameter values (indices from 1, empty = all):", "string", "", section="Parameter Selection"),
    Prop("levelscale", "Level scale factor:", default="1", section="Settings",
         tip="Height of a layer = parameter value x this factor (in geometry units)"),
]))
register(NodeType("dset.revolution", "Revolution 2D", "rev", "revolve", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("start", "Start angle:", default="-90", unit="deg", section="Revolution Layers"),
    Prop("angle", "Revolution angle:", default="225", unit="deg", section="Revolution Layers"),
    Prop("layers", "Number of layers:", "int", 60, section="Revolution Layers"),
]))
for _k, _t, _d in (("dset.grid3d", "Grid 3D", 3), ("dset.grid2d", "Grid 2D", 2)):
    register(NodeType(_k, _t, "grid", "grid_dataset",
                      description="Regular grid of points: mesh values inside the mesh, exterior-field variables "
                                  "(acpr.efc1.pext, acpr.efc1.Lp_pext) everywhere.", props=[
        Prop("data", "Dataset:", "dataset", "", section="Data"),
        *[p for a in "xyz"[:_d] for p in (
            Prop(f"{a}min", f"{a} minimum (empty = dataset bounds):", "string", "", section="Parameter Bounds"),
            Prop(f"{a}max", f"{a} maximum:", "string", "", section="Parameter Bounds"),
            Prop(f"{a}res", f"{a} resolution (points):", "int", 40 if _d == 3 else 120, section="Grid"))]]))
register(NodeType("dset.paramcurve", "Parametric Curve 3D", "pc", "parametric_curve",
                  description="A curve x(s), y(s), z(s) in the geometry length unit, e.g. a spiral around a loudspeaker.",
                  props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("par", "Parameter name:", "string", "s", section="Parameter"),
    Prop("smin", "Minimum:", "string", "0", section="Parameter"),
    Prop("smax", "Maximum:", "string", "1", section="Parameter"),
    Prop("npts", "Resolution (points):", "int", 400, section="Parameter"),
    Prop("xexpr", "x:", "string", "cos(2*pi*s)", section="Expressions"),
    Prop("yexpr", "y:", "string", "sin(2*pi*s)", section="Expressions"),
    Prop("zexpr", "z:", "string", "s", section="Expressions"),
]))
register(NodeType("dset.mirror", "Mirror", "mir", "mirror", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("axis", "Plane/line of reflection:", "choice", "x",
         choices=[("x", "x = 0 (mirror in x)"), ("y", "y = 0 (mirror in y)"), ("z", "z = 0 (mirror in z)"),
                  ("xy", "x = 0 and y = 0 (four copies)")], section="Plane Data"),
]))
register(NodeType("dset.array", "Array", "arr", "array",
                  description="Repeat a 2D or 3D dataset periodically in space (unit-cell tiling for heat sinks, "
                              "electrode arrays, and periodic structures).", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("nx", "Size in x (copies):", "int", 2, section="Array Size"),
    Prop("ny", "Size in y (copies):", "int", 2, section="Array Size"),
    Prop("nz", "Size in z (copies):", "int", 1, section="Array Size", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("dx", "Displacement, x (empty = bounding box):", "string", "", unit="LEN", section="Displacement"),
    Prop("dy", "Displacement, y (empty = bounding box):", "string", "", unit="LEN", section="Displacement"),
    Prop("dz", "Displacement, z (empty = bounding box):", "string", "", unit="LEN", section="Displacement",
         visible=lambda p: p.get("__sdim", 3) == 3),
]))
register(NodeType("dset.join", "Join", "join", "dataset",
                  description="Combine two datasets (Difference, Sum, Product, Quotient, or General expression). "
                              "Uses exact point-by-point algebra when meshes match and automatic spatial "
                              "interpolation onto Data 1's mesh when meshes or solvers differ.", props=[
    Prop("data1", "Data 1:", "dataset", "", section="Data 1"),
    Prop("solnum1", "Solution selection (Data 1):", "choice", "fromparent",
         choices=[("fromparent", "From plot"), ("first", "First"), ("last", "Last")], section="Data 1"),
    Prop("data2", "Data 2:", "dataset", "", section="Data 2"),
    Prop("solnum2", "Solution selection (Data 2):", "choice", "fromparent",
         choices=[("fromparent", "From plot"), ("first", "First"), ("last", "Last")], section="Data 2"),
    Prop("method", "Combination method:", "choice", "difference",
         choices=[("difference", "Difference (data1 - data2)"), ("sum", "Sum (data1 + data2)"),
                  ("product", "Product (data1 * data2)"), ("quotient", "Quotient (data1 / data2)"),
                  ("general", "General expression")], section="Combination"),
    Prop("expr", "General expression:", "string", "data1 - data2", section="Combination",
         visible=lambda p: p.get("method") == "general",
         tip="Expression in data1 and data2, e.g. abs(data1 - data2) or (data1 - data2)/max(abs(data2), 1e-12)"),
]))

_expr_tbl = Prop("exprs", "", "expr_table", [{"expr": "", "unit": "", "descr": ""}], section="Expressions",
                 columns=[("expr", "Expression"), ("unit", "Unit"), ("descr", "Description")])
for kind, title, prefix, icon, level in [
        ("eval.volint", "Volume Integration", "int", "integration", "domain"),
        ("eval.surfint", "Surface Integration", "int", "integration", "boundary"),
        ("eval.avg", "Volume Average", "av", "average", "domain"),
        ("eval.max", "Volume Maximum", "max", "maxmin", "domain"),
        ("eval.min", "Volume Minimum", "min", "maxmin", "domain")]:
    # COMSOL: 2D axisymmetric integrals and averages are over the revolved geometry by default (weight 2 pi r)
    revolved = [Prop("revolved", "Compute integral in revolved geometry", "bool", True,
                     section="Integration Settings", visible=lambda p: p.get("__axi", False),
                     tip="2D axisymmetric: integrate over the revolved volume/surface (weight 2*pi*r); "
                         "off: over the r-z plane")] if kind in ("eval.volint", "eval.surfint", "eval.avg") else []
    register(NodeType(kind, title, prefix, icon, selection=level, selection_all=True, props=[
        Prop("data", "Dataset:", "dataset", "", section="Data"),
        Prop("solnum", "Time/parameter selection:", "choice", "last", choices=[("last", "Last"), ("all", "All")],
             section="Data"),
        Prop("table", "Table:", "string", "", section="Data", readonly=True),
        _expr_tbl] + revolved))
register(NodeType("eval.point", "Point Evaluation", "pev", "point_evaluation", selection="point",
                  description="Click geometry points in the Graphics window (or give coordinates).", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("solnum", "Time/parameter selection:", "choice", "last", choices=[("last", "Last"), ("all", "All")], section="Data"),
    Prop("x", "x (if no points selected):", "string", "0", section="Point"),
    Prop("y", "y:", "string", "0", section="Point"),
    Prop("z", "z:", "string", "0", section="Point", visible=lambda p: p.get("__sdim", 3) == 3),
    _expr_tbl]))
register(NodeType("eval.global", "Global Evaluation", "gev", "global_evaluation", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("solnum", "Time/parameter selection:", "choice", "all", choices=[("last", "Last"), ("all", "All")],
         section="Data"),
    Prop("exprs", "", "expr_table", [], section="Expressions",
         columns=[("expr", "Expression"), ("unit", "Unit"), ("descr", "Description")],
         tip="Scalar expressions such as aveop1(T) or intop1(ec.Qrh); empty = eigenfrequencies/times"),
]))
register(NodeType("table", "Table", "tbl", "table", props=[
    Prop("columns", "", "info", [], section="Data"), Prop("rows", "", "info", [], section="Data")]))

_dataset = Prop("data", "Dataset:", "dataset", "", section="Data")
_solsel = Prop("solnum", "Solution selection:", "solnum", "last", section="Data")
_TITLE = [Prop("title_type", "Title type:", "choice", "auto",
               choices=[("auto", "Automatic"), ("manual", "Manual"), ("none", "None")], section="Title"),
          Prop("title", "Title:", "string", "", section="Title", visible=lambda p: p.get("title_type") == "manual")]
_LEGEND = [Prop("legend", "Show legends", "bool", True, section="Color Legend"),
           Prop("maxmin", "Show maximum and minimum values", "bool", True, section="Color Legend"),
           Prop("legendpos", "Position:", "choice", "right", choices=[("right", "Right"), ("left", "Left")],
                section="Color Legend")]
_PG_SETTINGS = [Prop("edges", "Plot dataset edges", "bool", True, section="Plot Settings")]
_PLOTS_3D = ["plot.surface", "plot.volume", "plot.slice", "plot.multislice", "plot.isosurface", "plot.contour",
             "plot.arrow", "plot.streamline", "plot.mesh", "plot.line", "plot.annotation", "plot.radiation"]
_PLOTS_2D = ["plot.surface", "plot.contour", "plot.arrow", "plot.streamline", "plot.mesh", "plot.line", "plot.annotation"]
register(NodeType("pg3d", "3D Plot Group", "pg", "plot_group_3d", children=_PLOTS_3D, props=[
    _dataset, _solsel, *_TITLE, *_LEGEND, *_PG_SETTINGS,
    Prop("frame", "Frame:", "choice", "material", choices=[("material", "Material (undeformed)")], section="Plot Settings"),
]))
register(NodeType("pg2d", "2D Plot Group", "pg", "plot_group_2d", children=_PLOTS_2D, props=[
    _dataset, _solsel, *_TITLE, *_LEGEND, *_PG_SETTINGS,
    Prop("revolve", "Show 2D axisymmetric revolution (3D)", "bool", False, section="Plot Settings",
         visible=lambda p: p.get("__axi", False)),
]))
register(NodeType("pg1d", "1D Plot Group", "pg", "plot_group_1d",
                  children=["plot.linegraph", "plot.globalgraph", "plot.pointgraph", "plot.tablegraph",
                            "plot.directivity"], props=[
    _dataset, _solsel, *_TITLE,
    Prop("xlabel", "x-axis label:", "string", "", section="Axis"),
    Prop("ylabel", "y-axis label:", "string", "", section="Axis"),
    Prop("xlog", "x-axis log scale", "bool", False, section="Axis"),
    Prop("ylog", "y-axis log scale", "bool", False, section="Axis"),
    Prop("manual_axes", "Manual axis limits", "bool", False, section="Axis"),
    *[Prop(k, f"{lbl}:", "string", "", section="Axis", visible=lambda p: bool(p.get("manual_axes")),
           tip="In the plotted units; leave empty for automatic")
      for k, lbl in (("xmin", "x minimum"), ("xmax", "x maximum"), ("ymin", "y minimum"), ("ymax", "y maximum"))],
    Prop("grid", "Show grid", "bool", True, section="Grid"),
    Prop("legend", "Show legends", "bool", True, section="Legend"),
    Prop("legendpos", "Position:", "choice", "upper right",
         choices=[(v, v.capitalize()) for v in ("upper right", "upper left", "lower right", "lower left", "center right",
                                                "center left", "upper center", "lower center", "best")], section="Legend"),
]))
register(NodeType("pgpolar", "Polar Plot Group", "pg", "plot_group_1d", children=["plot.polar", "plot.radiation"], props=[
    _dataset, *_TITLE,
    Prop("legend", "Show legends", "bool", True, section="Legend"),
    Prop("zero", "Zero angle:", "choice", "E", choices=[("E", "Right (0 deg = +x)"), ("N", "Top (0 deg = +y)")],
         section="Axis"),
]))


def _plot_props(extra=(), coloring=True, inherit=True):
    p = [Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
         Prop("expr", "Expression:", "rexpr", "", section="Expression"),
         Prop("unit", "Unit:", "runit", "", section="Expression"),
         Prop("descr", "Description:", "string", "", section="Expression"),
         *extra]
    if coloring:
        p += [Prop("coloring", "Coloring:", "choice", "table", choices=[("table", "Color table"), ("uniform", "Uniform")],
                   section="Coloring and Style"),
              Prop("cmap", "Color table:", "choice", "RainbowLight", choices=CMAPS, section="Coloring and Style",
                   visible=lambda q: q.get("coloring", "table") == "table"),
              Prop("ucolor", "Color:", "choice", "black",
                   choices=[(c, c.capitalize()) for c in ("black", "white", "gray", "red", "green", "blue", "cyan",
                                                         "magenta", "yellow")], section="Coloring and Style",
                   visible=lambda q: q.get("coloring") == "uniform"),
              Prop("colorleg", "Color legend", "bool", True, section="Coloring and Style"),
              Prop("reverse", "Reverse color table", "bool", False, section="Coloring and Style"),
              Prop("symmetric", "Symmetrize color range", "bool", False, section="Coloring and Style"),
              Prop("manual", "Manual color range", "bool", False, section="Range"),
              Prop("vmin", "Minimum:", "string", "0", section="Range", visible=lambda q: q.get("manual", False)),
              Prop("vmax", "Maximum:", "string", "1", section="Range", visible=lambda q: q.get("manual", False))]
    return p


_PLOT_CHILD = ["plot.deform", "plot.selection", "plot.filter"]
_VEC_CHILD = ["plot.deform", "plot.selection", "plot.filter", "plot.colorexpr"]
register(NodeType("plot.surface", "Surface", "surf", "surface_plot", children=_PLOT_CHILD, props=_plot_props(
    [Prop("edges", "Show element edges", "bool", False, section="Coloring and Style"),
     Prop("wireframe", "Wireframe", "bool", False, section="Coloring and Style")])))
register(NodeType("plot.volume", "Volume", "vol", "volume_plot", children=_PLOT_CHILD, props=_plot_props(
    [Prop("edges", "Show element edges", "bool", False, section="Coloring and Style"),
     Prop("wireframe", "Wireframe", "bool", False, section="Coloring and Style")])))
register(NodeType("plot.slice", "Slice", "slc", "slice_plot", children=_PLOT_CHILD, props=_plot_props([
    Prop("plane", "Plane type:", "choice", "yz", choices=[("yz", "yz-planes"), ("zx", "zx-planes"), ("xy", "xy-planes")],
         section="Plane Data"),
    Prop("entry", "Entry method:", "choice", "number", choices=[("number", "Number of planes"), ("coords", "Coordinates")],
         section="Plane Data"),
    Prop("nplanes", "Planes:", "int", 5, section="Plane Data", visible=lambda p: p.get("entry", "number") == "number"),
    Prop("coords", "Coordinates:", "string", "0", section="Plane Data", visible=lambda p: p.get("entry") == "coords",
         tip="Space-separated coordinates in the geometry length unit"),
    Prop("shift", "Shift:", default="0", unit="LEN", section="Plane Data",
         tip="Interactive positioning: moves all slices along their normal")])))
register(NodeType("plot.multislice", "Multislice", "mslc", "slice_plot", children=_PLOT_CHILD, props=_plot_props([
    Prop("nx", "x-planes:", "int", 1, section="Multiplane Data"),
    Prop("ny", "y-planes:", "int", 1, section="Multiplane Data"),
    Prop("nz", "z-planes:", "int", 1, section="Multiplane Data")])))
register(NodeType("plot.isosurface", "Isosurface", "iso", "isosurface", children=_PLOT_CHILD, props=_plot_props([
    Prop("levels", "Total levels:", "int", 5, section="Levels"),
    Prop("legendtype", "Legend type:", "choice", "filled", choices=[("filled", "Filled"), ("continuous", "Continuous")],
         section="Coloring and Style")])))
register(NodeType("plot.contour", "Contour", "con", "contour", children=_PLOT_CHILD, props=_plot_props([
    Prop("levels", "Total levels:", "int", 20, section="Levels"),
    Prop("ctype", "Contour type:", "choice", "lines", choices=[("lines", "Lines"), ("filled", "Filled"), ("tubes", "Tubes")],
         section="Coloring and Style"),
    Prop("labels", "Level labels", "bool", False, section="Coloring and Style"),
    Prop("legendtype", "Legend type:", "choice", "filled", choices=[("filled", "Filled"), ("continuous", "Continuous")],
         section="Coloring and Style"),
    Prop("filled", "Filled", "bool", False, section="Coloring and Style", visible=lambda p: False)])))
register(NodeType("plot.arrow", "Arrow Volume", "arwv", "arrow_plot", children=_VEC_CHILD, props=[
    Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
    Prop("expr", "Vector expression:", "rvexpr", "", section="Expression"),
    Prop("positioning", "Placement:", "choice", "grid", choices=[("grid", "Grid points"), ("random", "Random points")],
         section="Arrow Positioning"),
    Prop("xg", "x grid points:", "int", 15, section="Arrow Positioning", visible=lambda p: p.get("positioning", "grid") == "grid"),
    Prop("yg", "y grid points:", "int", 15, section="Arrow Positioning", visible=lambda p: p.get("positioning", "grid") == "grid"),
    Prop("zg", "z grid points:", "int", 15, section="Arrow Positioning",
         visible=lambda p: p.get("positioning", "grid") == "grid" and p.get("__sdim", 3) == 3),
    Prop("npts", "Number of points:", "int", 400, section="Arrow Positioning", visible=lambda p: p.get("positioning") == "random"),
    Prop("arrowlen", "Arrow length:", "choice", "proportional",
         choices=[("proportional", "Proportional"), ("normalized", "Normalized")], section="Coloring and Style"),
    Prop("scale_auto", "Automatic scale", "bool", True, section="Coloring and Style"),
    Prop("scale", "Scale factor:", "string", "1", section="Coloring and Style", visible=lambda p: not p.get("scale_auto", True)),
    Prop("color", "Color:", "choice", "red", choices=[("red", "Red"), ("black", "Black"), ("blue", "Blue"),
                                                     ("magnitude", "Color by magnitude")], section="Coloring and Style")]))
register(NodeType("plot.streamline", "Streamline", "str", "streamline", children=_VEC_CHILD, props=[
    Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
    Prop("expr", "Vector expression:", "rvexpr", "", section="Expression"),
    Prop("positioning", "Positioning:", "choice", "uniform",
         choices=[("uniform", "Uniform density"), ("magnitude", "Magnitude controlled"),
                  ("start", "Start point controlled (selected boundaries)")], section="Streamline Positioning"),
    Prop("nseeds", "Number of streamlines:", "int", 40, section="Streamline Positioning"),
    Prop("ltype", "Line type:", "choice", "line", choices=[("line", "Line"), ("tube", "Tube"), ("ribbon", "Ribbon")],
         section="Coloring and Style"),
    Prop("width", "Width / radius (fraction of model size):", "string", "0.004", section="Coloring and Style",
         visible=lambda p: p.get("ltype", "line") != "line"),
    Prop("cmap", "Color table:", "choice", "RainbowLight", choices=CMAPS, section="Coloring and Style"),
    Prop("tube", "Line type: tube", "bool", False, section="Coloring and Style", visible=lambda p: False)]))
register(NodeType("plot.mesh", "Mesh", "mesh", "mesh_plot", children=["plot.selection", "plot.filter"], props=[
    Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
    Prop("quality", "Color by element quality", "bool", False, section="Coloring and Style")]))
register(NodeType("plot.line", "Line", "lin", "line_graph", children=["plot.selection", "plot.filter", "plot.colorexpr", "plot.deform"], props=[
    Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
    Prop("expr", "Expression (empty = uniform color):", "rexpr", "", section="Expression"),
    Prop("ltype", "Line type:", "choice", "line", choices=[("line", "Line"), ("tube", "Tube")], section="Coloring and Style"),
    Prop("radius", "Tube radius (fraction of model size):", "string", "0.003", section="Coloring and Style",
         visible=lambda p: p.get("ltype") == "tube"),
    Prop("cmap", "Color table:", "choice", "RainbowLight", choices=CMAPS, section="Coloring and Style"),
    Prop("color", "Color:", "choice", "black", choices=[("black", "Black"), ("gray", "Gray"), ("blue", "Blue")],
         section="Coloring and Style")]))
register(NodeType("plot.annotation", "Annotation", "ann", "rename", props=[
    Prop("text", "Text:", "string", "T = eval(T, K)", section="Annotation",
         tip="eval(expression[, unit]) is replaced by the value at the position"),
    Prop("x", "x:", default="0", unit="LEN", section="Position"),
    Prop("y", "y:", default="0", unit="LEN", section="Position"),
    Prop("z", "z:", default="0", unit="LEN", section="Position", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("point", "Show point", "bool", True, section="Coloring and Style"),
    Prop("precision", "Precision:", "int", 4, section="Coloring and Style")]))
register(NodeType("plot.deform", "Deformation", "def", "deformation", props=[
    Prop("expr", "Vector expression (e.g. disp, or 0, -50[mm]):", "rvexpr", "disp", section="Expression"),
    Prop("scale_auto", "Automatic scale factor", "bool", True, section="Scale"),
    Prop("scale", "Scale factor:", "string", "1", section="Scale", visible=lambda p: not p.get("scale_auto", True))]))
register(NodeType("plot.selection", "Selection", "sel", "selection_node", selection="boundary", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary",
         choices=[("domain", "Domain"), ("boundary", "Boundary"), ("edge", "Edge")], section="Selection")]))
register(NodeType("plot.filter", "Filter", "filt", "selection_node",
                  description="Show only elements where a logical expression evaluates to nonzero (e.g. T > 320, "
                              "x > 0.05 && y < 0.02, mises > 1e7).", props=[
    Prop("expr", "Logical expression for inclusion:", "rexpr", "1", section="Element Selection",
         tip="Nonzero keeps the point/element, e.g. T > 320, (x > 0) && (y < 0.05), mises > 1e7"),
    Prop("element_nodes", "Element nodes to fulfill expression:", "choice", "all",
         choices=[("all", "All"), ("any", "At least one")], section="Element Selection"),
    Prop("invert", "Invert filter", "bool", False, section="Element Selection")]))
register(NodeType("plot.colorexpr", "Color Expression", "col", "legend", props=[
    Prop("expr", "Expression:", "rexpr", "", section="Expression"),
    Prop("unit", "Unit:", "runit", "", section="Expression"),
    Prop("cmap", "Color table:", "choice", "RainbowLight", choices=CMAPS, section="Coloring and Style"),
    Prop("reverse", "Reverse color table", "bool", False, section="Coloring and Style"),
    Prop("symmetric", "Symmetrize color range", "bool", False, section="Coloring and Style"),
    Prop("colorleg", "Color legend", "bool", True, section="Coloring and Style")]))
_LINESTYLE = [Prop("lstyle", "Line style:", "choice", "-", choices=[("-", "Solid"), ("--", "Dashed"), (":", "Dotted"),
                                                                    ("-.", "Dash-dot"), ("none", "None")], section="Coloring and Style"),
              Prop("lwidth", "Width:", "string", "1.6", section="Coloring and Style"),
              Prop("lcolor", "Color:", "choice", "cycle",
                   choices=[("cycle", "Cycle"), *[(c, c.capitalize()) for c in ("black", "blue", "red", "green", "magenta",
                                                                              "cyan", "orange", "gray")]],
                   section="Coloring and Style"),
              Prop("marker", "Marker:", "choice", "none",
                   choices=[("none", "None"), ("o", "Circle"), ("+", "Plus sign"), ("*", "Asterisk"), ("s", "Square"),
                            ("^", "Triangle"), ("x", "Cross"), ("d", "Diamond")], section="Coloring and Style"),
              Prop("nmarkers", "Number of markers:", "int", 10, section="Coloring and Style",
                   visible=lambda p: p.get("marker", "none") != "none"),
              Prop("legend_text", "Legend:", "string", "", section="Legends")]
register(NodeType("plot.linegraph", "Line Graph", "lngr", "line_graph", selection="boundary",
                  selection_visible=lambda p: p.get("__sdim", 3) == 2,
                  description="An expression along a Cut Line, or (2D) along the selected boundaries of a solution "
                              "dataset, e.g. the shape of a dissolving electrode with x-axis x and expression y.",
                  props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("expr", "y-axis expression:", "rexpr", "", section="y-Axis Data"),
    Prop("unit", "Unit:", "runit", "", section="y-Axis Data"),
    Prop("xaxis", "x-axis parameter:", "choice", "arc", choices=[("arc", "Arc length"), ("x", "x"), ("y", "y"), ("z", "z")],
         section="x-Axis Data"),
    *_LINESTYLE]))
register(NodeType("plot.globalgraph", "Global", "glob", "global_evaluation", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("expr", "Expression (global, e.g. aveop1(T), or a field to reduce):", "rexpr", "", section="y-Axis Data"),
    Prop("reduce", "Reduction:", "choice", "max", choices=[("global", "Global (scalar expression)"),
                                                           ("max", "Maximum"), ("min", "Minimum"), ("avg", "Average"),
                                                           ("point", "At point")], section="y-Axis Data"),
    Prop("px", "x:", "string", "0", section="y-Axis Data", visible=lambda p: p.get("reduce") == "point"),
    Prop("py", "y:", "string", "0", section="y-Axis Data", visible=lambda p: p.get("reduce") == "point"),
    Prop("pz", "z:", "string", "0", section="y-Axis Data", visible=lambda p: p.get("reduce") == "point" and p.get("__sdim", 3) == 3),
    *_LINESTYLE]))
register(NodeType("plot.pointgraph", "Point Graph", "ptgr", "point_evaluation", props=[
    Prop("data", "Dataset (Cut Point):", "dataset", "", section="Data"),
    Prop("expr", "y-axis expression:", "rexpr", "", section="y-Axis Data"),
    Prop("unit", "Unit:", "runit", "", section="y-Axis Data"),
    *_LINESTYLE]))
register(NodeType("plot.tablegraph", "Table Graph", "tblg", "table", props=[
    Prop("table", "Table:", "table_ref", "", section="Data"),
    Prop("xcol", "x-axis data (column, 1-based; 0 = row index):", "int", 1, section="Data"),
    Prop("ycols", "Plot columns (comma-separated, empty = all others):", "string", "", section="Data"),
    *_LINESTYLE]))
_RADIATION_GEOM = [
    Prop("xc", "Center, x:", default="0", unit="LEN", section="Evaluation"),
    Prop("yc", "Center, y:", default="0", unit="LEN", section="Evaluation", visible=lambda p: not p.get("__axi", False)),
    Prop("zc", "Center, z:", default="0", unit="LEN", section="Evaluation",
         visible=lambda p: p.get("__sdim", 3) == 3 or p.get("__axi", False)),
    Prop("radius", "Evaluation distance:", default="1[m]", unit="LEN", section="Evaluation",
         tip="Distance from the center (COMSOL: Evaluation distance from origin)"),
    Prop("plane", "Plane:", "choice", "xz",
         choices=[("xz", "xz-plane (angle from x toward z)"), ("xy", "xy-plane (angle from x toward y)"),
                  ("yz", "yz-plane (angle from y toward z)")], section="Evaluation",
         visible=lambda p: p.get("__sdim", 3) == 3, tip="Axisymmetric models: the rz half plane"),
    Prop("npts", "Number of angles:", "int", 181, section="Evaluation"),
]
register(NodeType("plot.radiation", "Radiation Pattern", "rp", "far_field",
                  description="Exterior-field quantity on a circle (polar plot group) or a sphere (3D plot group).",
                  props=[
    Prop("data", "Dataset:", "dataset", "fromparent", section="Data"),
    Prop("expr", "Expression:", "rexpr", "acpr.efc1.Lp_pext", section="Expression"),
    Prop("unit", "Unit:", "runit", "", section="Expression"),
    *_RADIATION_GEOM,
    Prop("a0", "Start angle:", default="-90", unit="deg", section="Evaluation"),
    Prop("a1", "End angle:", default="90", unit="deg", section="Evaluation"),
    Prop("normalize", "Normalization:", "choice", "none",
         choices=[("none", "None"), ("max", "Maximum = 0 dB (or 1)")], section="Evaluation"),
    Prop("range", "Dynamic range (3D pattern):", "string", "40", section="Evaluation",
         tip="Values more than this below the maximum are drawn at the center"),
    Prop("params", "Parameter values (indices from 1, empty = current):", "string", "", section="Data"),
    *_LINESTYLE]))
register(NodeType("plot.directivity", "Directivity", "dir", "far_field",
                  description="Exterior-field level versus angle and frequency, normalized to the on-axis value.",
                  props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("expr", "Expression:", "rexpr", "acpr.efc1.Lp_pext", section="Expression"),
    *_RADIATION_GEOM,
    Prop("a0", "Start angle (from the axis):", default="-90", unit="deg", section="Evaluation"),
    Prop("a1", "End angle:", default="90", unit="deg", section="Evaluation"),
    Prop("axis", "Reference axis:", "choice", "z", choices=[("z", "+z"), ("x", "+x"), ("y", "+y")], section="Evaluation",
         tip="Angle 0 points along this axis"),
    Prop("normalize", "Normalization:", "choice", "axis",
         choices=[("axis", "On-axis value = 0 dB"), ("max", "Maximum = 0 dB"), ("none", "None")], section="Evaluation"),
    Prop("levels", "Contour levels:", "int", 13, section="Coloring and Style"),
    Prop("cmap", "Color table:", "choice", "RainbowLight", choices=CMAPS, section="Coloring and Style"),
    Prop("flog", "Logarithmic frequency axis", "bool", True, section="Coloring and Style")]))
register(NodeType("plot.polar", "Line Graph (Polar)", "plgr", "line_graph", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("expr", "Radius expression:", "rexpr", "", section="r-Axis Data"),
    Prop("unit", "Unit:", "runit", "", section="r-Axis Data"),
    Prop("xc", "Center, x:", default="0", unit="LEN", section="Evaluation Circle"),
    Prop("yc", "Center, y:", default="0", unit="LEN", section="Evaluation Circle"),
    Prop("radius", "Radius:", default="1", unit="LEN", section="Evaluation Circle"),
    Prop("a0", "Start angle:", default="0", unit="deg", section="Evaluation Circle"),
    Prop("a1", "End angle:", default="360", unit="deg", section="Evaluation Circle"),
    Prop("npts", "Points:", "int", 181, section="Evaluation Circle"),
    Prop("params", "Parameter values (indices from 1, empty = current):", "string", "", section="Data"),
    *_LINESTYLE]))

register(NodeType("export.image", "Image", "img", "image_export", props=[
    Prop("source", "Plot group:", "plotgroup", "", section="Image"),
    Prop("file", "Filename:", "savefile", "", section="Output"),
    Prop("w", "Width (px):", "int", 1600, section="Image"), Prop("h", "Height (px):", "int", 1000, section="Image")]))
register(NodeType("export.data", "Data", "data", "data_export", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("expr", "Expressions (comma-separated):", "string", "", section="Expressions"),
    Prop("file", "Filename:", "savefile", "", section="Output")]))
register(NodeType("export.vtu", "VTK Unstructured Grid", "vtu", "data_export", props=[
    Prop("data", "Dataset:", "dataset", "", section="Data"),
    Prop("file", "Filename:", "savefile", "", section="Output")]))
# COMSOL: Export > Animation (a plot group's scene over the result parameter: the output times, frequencies or
# eigenmodes); written as an animated GIF or as numbered PNG images
register(NodeType("export.anim", "Animation", "anim", "image_export",
                  description="The scene of a plot group at every output time (frequency, eigenmode) of its dataset, "
                              "as an animated GIF or a sequence of PNG images.", props=[
    Prop("source", "Plot group:", "plotgroup", "", section="Scene"),
    Prop("format", "Output format:", "choice", "gif", choices=[("gif", "Animated GIF"), ("png", "Image sequence (PNG)")],
         section="Output"),
    Prop("file", "Filename:", "savefile", "", section="Output",
         tip="An image sequence is written as <name>_0001.png, <name>_0002.png, ... next to it"),
    Prop("frames", "Number of frames (0 = every solution):", "int", 0, section="Frames",
         tip="Fewer frames than solutions: evenly spread over them, first and last included"),
    Prop("fps", "Frames per second:", "int", 10, section="Frames", visible=lambda p: p.get("format", "gif") == "gif"),
    Prop("loop", "Repeat (loop)", "bool", True, section="Frames", visible=lambda p: p.get("format", "gif") == "gif"),
    Prop("w", "Width (px):", "int", 800, section="Image"), Prop("h", "Height (px):", "int", 600, section="Image")]))


def animation_frames(n_solutions: int, n_frames: int) -> list[int]:
    """Indices of the solutions an animation shows: all of them, or *n_frames* spread evenly (first and last in)."""
    if n_solutions <= 0:
        return []
    if n_frames <= 0 or n_frames >= n_solutions:
        return list(range(n_solutions))
    if n_frames == 1:
        return [n_solutions - 1]
    return sorted({round(i * (n_solutions - 1) / (n_frames - 1)) for i in range(n_frames)})


def write_gif(images: list, path: str, fps: int = 10, loop: bool = True):
    """Assemble PNG files (or PIL images) into an animated GIF."""
    from PIL import Image
    frames = [im if isinstance(im, Image.Image) else Image.open(im).convert("RGB") for im in images]
    if not frames:
        raise ValueError("no frames to write")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=max(1, int(1000 / max(fps, 1))),
                   loop=0 if loop else 1, optimize=False)


register(NodeType("export.report", "Report", "rpt", "report", props=[
    Prop("file", "Filename:", "savefile", "", section="Output"),
    Prop("images", "Include plot images", "bool", True, section="Content")]))
