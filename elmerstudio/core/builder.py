"""Model-construction API (the scripting interface the GUI also uses).

Example::

    m = new_model("3D", ["ht"], "stationary")
    geom = m.component.child("geometry")
    blk = m.create("geom.block", geom, index=-1, w="0.1", d="0.02", h="0.01")
"""
from __future__ import annotations

from . import materials as _materials  # noqa: F401  (registers node types)
from . import nodes as _nodes  # noqa: F401
from . import geometry as _geometry  # noqa: F401
from . import meshing as _meshing  # noqa: F401
from . import probes as _probes  # noqa: F401
from . import dose_nodes as _dose_nodes  # noqa: F401
from . import particle_nodes as _particle_nodes  # noqa: F401
from . import optical_nodes as _optical_nodes  # noqa: F401
from .model import Model, Node, node_type
from .physics import (BUNDLES, COUPLINGS, PHYSICS, STUDY_TYPES, TURBULENT_FLOW_PRESET,
                      configure_bundle, physics_choice, physics_def)


def _component_children(node):
    return []


def new_model(sdim: str | None = "3D", physics: list[str] | None = None, study: str | None = "stationary") -> Model:
    m = Model()
    root = m.root
    m.create("global", root, tag="global")
    m.create("params", m.global_defs, tag="param", label="Parameters 1")
    if sdim:
        add_component(m, sdim)
        for pid in physics or []:
            if pid.startswith("@"):
                add_bundle(m, pid)
            else:
                add_physics(m, pid)
    m.create("results", root, tag="results")
    res = m.results
    m.create("results.datasets", res, tag="dsets")
    m.create("results.derived", res, tag="dvals")
    m.create("results.tables", res, tag="tbls")
    m.create("results.export", res, tag="exps")
    if sdim and study:
        st = add_study(m, study)
        if tuple(physics or ()) == (TURBULENT_FLOW_PRESET,) and sdim != "2Daxi" and study in ("stationary", "time"):
            st.props["backend"] = "openfoam"
    return m


def add_component(m: Model, sdim: str) -> Node:
    kids = m.root.children                              # after Global Definitions and the existing components
    idx = max([i + 1 for i, c in enumerate(kids) if c.kind in ("global", "component")] or [0])
    comp = m.create("component", m.root, index=idx, tag=m.new_tag("comp"), label=None)
    comp.props["sdim"] = sdim
    comp.label = f"Component {comp.tag[4:]}"
    m.create("definitions", comp, tag=m.new_tag("defs") if m.by_tag("defs") else "defs")
    geom = m.create("geometry", comp, tag=m.new_tag("geom"))
    geom.label = f"Geometry {geom.tag[4:]}"
    m.create("geom.finalize", geom, tag="fin" if not m.by_tag("fin") else m.new_tag("fin", 2))
    m.create("materials", comp, tag=m.new_tag("matlnk") if m.by_tag("materials") else "materials")
    mesh = m.create("mesh", comp, tag=m.new_tag("mesh"))
    mesh.label = f"Mesh {mesh.tag[4:]}"
    return comp


def _insert_index(comp: Node) -> int:
    """Physics go after Materials and existing physics, before Multiphysics/Mesh."""
    for i, c in enumerate(comp.children):
        if c.kind in ("multiphysics", "mesh"):
            return i
    return len(comp.children)


def add_physics(m: Model, pid: str, comp: Node | None = None) -> Node:
    comp = comp or m.component
    pd = physics_choice(pid)
    existing = [c for c in comp.children if c.kind == pd.kind]
    if existing and not pd.instance_var:
        # its Elmer variable is fixed: a second interface would solve (and overwrite) the same field
        raise ValueError(f"{existing[0].label} is already in {comp.label}. One interface covers several domains: "
                         "select them in its Domain Selection.")
    # tags are unique in the model (ht, ht2, ... as in COMSOL), so result names stay unambiguous across components
    tag = pd.id if not m.by_tag(pd.id) else m.new_tag(pd.id, 2)
    others = [n for n in m.root.walk() if n.kind == pd.kind]
    label = pd.name if not others else f"{pd.name} {len(others) + 1}"
    ph = m.create(pd.kind, comp, index=_insert_index(comp), tag=tag, label=label)
    if pid == TURBULENT_FLOW_PRESET:
        ph.props["turbulence_model"] = "k_epsilon"
    if existing:                                     # its own dependent variable: c2, u2, ...
        prop, base = pd.instance_var
        taken = {str(c.get(prop, base)).strip() for c in existing}
        ph.props[prop] = next(f"{base}{i}" for i in range(2, 1000) if f"{base}{i}" not in taken)
    for kind, level in pd.defaults:
        f = m.create(kind, ph)
        f.meta["default"] = True
        if f.selection is not None:
            f.selection.all = True
    # physics table entries in existing studies (only the steps that can solve it)
    for st in m.studies():
        for step in st.children:
            if step.kind.startswith("study.") and "physics" in step.props:
                step.props["physics"][ph.tag] = step_solves(step, ph)
    return ph


def step_solves(step: Node, ph: Node) -> bool:
    """Whether study step *step* can solve physics interface *ph*: Ray Tracing steps trace Ray Optics only, and the
    Elmer/NASTRAN/OpenFOAM/OpenCourant steps never do."""
    return (step.kind == "study.raytrace") == (not physics_def(ph.kind).elmer)


def add_feature(m: Model, ph: Node, kind: str, entities=None, **props) -> Node:
    f = m.create(kind, ph)
    f.props.update(props)
    if entities is not None and f.selection is not None:
        f.selection.entities = list(entities)
        f.selection.all = False
    return f


def multiphysics_node(m: Model, comp: Node | None = None, create=True) -> Node | None:
    comp = comp or m.component
    mp = comp.child("multiphysics")
    if mp is None and create:
        idx = next((i for i, c in enumerate(comp.children) if c.kind == "mesh"), len(comp.children))
        mp = m.create("multiphysics", comp, index=idx, tag="mp" if not m.by_tag("mp") else m.new_tag("mp"))
    return mp


def add_coupling(m: Model, kind: str, comp: Node | None = None) -> Node:
    comp = comp or m.component
    mp = multiphysics_node(m, comp)
    c = m.create(kind, mp)
    return c


def add_bundle(m: Model, key: str):
    title, _icon, pids, couplings = BUNDLES[key]
    comp = m.component
    for pid in pids:
        if not any(c.kind == f"physics.{pid}" for c in comp.children):
            add_physics(m, pid)
    for k in couplings:
        add_coupling(m, k)
    configure_bundle(m, key)


def physics_nodes(m: Model, comp: Node | None = None) -> list[Node]:
    """The physics interfaces of *comp* (default: the active component)."""
    comp = comp or m.component
    if comp is None:
        return []
    return [c for c in comp.children if c.kind.startswith("physics.")]


def all_physics(m: Model) -> list[Node]:
    """The physics interfaces of every component, in tree order."""
    return [ph for c in m.components() for ph in physics_nodes(m, c)]


def step_components(m: Model, step: Node) -> list[Node]:
    """Components with a physics interface that *step* solves."""
    sel = step.props.get("physics", {}) or {}
    return [c for c in m.components() if any(ph.enabled and sel.get(ph.tag, True) and step_solves(step, ph)
                                             for ph in physics_nodes(m, c))]


def add_study(m: Model, step_kind: str = "stationary", label: str | None = None) -> Node:
    idx = next((i for i, c in enumerate(m.root.children) if c.kind == "results"), len(m.root.children))
    st = m.create("study", m.root, index=idx, tag=m.new_tag("std"))
    st.label = label or f"Study {st.tag[3:]}"
    add_step(m, st, step_kind)
    return st


def add_step(m: Model, st: Node, step_kind: str) -> Node:
    kind = step_kind if step_kind.startswith("study.") else f"study.{step_kind}"
    if reason := study_step_conflict(st, kind):
        raise ValueError(reason)
    idx = next((i for i, c in enumerate(st.children) if c.kind == "study.solvers"), len(st.children))
    step = m.create(kind, st, index=idx)
    step.label = f"Step {sum(1 for c in st.children if c.kind in _nodes.STEP_KINDS)}: {node_type(kind).title}"
    step.props["physics"] = {ph.tag: step_solves(step, ph) for ph in all_physics(m)}
    if kind == "study.raytrace":
        st.props["backend"] = "optical"
    return step


def study_step_conflict(st: Node, kind=None) -> str | None:
    kinds = [c.kind for c in st.children if c.enabled and c.kind in _nodes.STEP_KINDS]
    if kind in _nodes.STEP_KINDS:
        kinds.append(kind)
    if "study.raytrace" in kinds and len(kinds) > 1:
        return ("Ray Tracing needs its own study with one Ray Tracing step. "
                "Create a separate study and select its production dataset in downstream Results.")
    return None


def study_steps(st: Node) -> list[Node]:
    """The enabled steps the Elmer, NASTRAN-95 and OpenFOAM backends solve.  An Explicit Dynamics step is solved by
    OpenCourant only and is not listed here; ``explicit_steps`` lists it."""
    return [c for c in st.children if c.kind in ("study.stationary", "study.time", "study.eigen", "study.freq") and c.enabled]


def explicit_steps(st: Node) -> list[Node]:
    return [c for c in st.children if c.kind == "study.explicit" and c.enabled]


def explicit_step_refusal(st: Node, solver: str) -> str | None:
    """Why *solver* (not OpenCourant) cannot compute *st*: it has an Explicit Dynamics step, which only the OpenCourant
    backend solves.  None when it has none."""
    ex = explicit_steps(st)
    if not ex:
        return None
    return (f"{ex[0].label} is an Explicit Dynamics step, which only the OpenCourant backend solves; {solver} would "
            f"ignore it. Choose OpenCourant as the solver backend of {st.label}, or disable the step.")


def study_sweep(st: Node) -> Node | None:
    for c in st.children:
        if c.kind == "study.sweep" and c.enabled:
            return c
    return None


def ensure_solver_configs(m: Model, st: Node) -> Node:
    sols = st.child("study.solvers")
    if sols is None:
        sols = m.create("study.solvers", st, tag=m.new_tag("sols"))
    have = {c.props.get("physics") for c in sols.children}
    for ph in all_physics(m):
        if ph.tag not in have and physics_def(ph.kind).elmer:
            s = m.create("study.solver", sols)
            s.props["physics"] = ph.tag
            s.label = f"Solver: {ph.label} ({ph.tag})"
            pd = physics_def(ph.kind)
            if pd.id in ("ht", "tds", "pde", "es", "ec"):
                s.props["lin"] = "auto"
    return sols


def add_material(m: Model, name: str, domains=None, all_domains=False) -> Node:
    return _materials.make_material(m, m.component.child("materials"), name, domains, all_domains)


def dataset_component(m: Model, d: Node) -> Node | None:
    """The component a solution dataset shows (older files: the first one)."""
    comps = m.components()
    return next((c for c in comps if c.tag == d.props.get("comp")), comps[0] if comps else None)


def solution_dataset(m: Model, st: Node, create=True, comp: Node | None = None) -> Node | None:
    """The Solution dataset of study *st* on component *comp* (default: the active component)."""
    comp = comp or m.component
    dsets = m.results.child("results.datasets")
    for d in dsets.children:
        if d.kind == "dset.solution" and d.props.get("study") == st.tag and dataset_component(m, d) is comp:
            return d
    if not create:
        return None
    d = m.create("dset.solution", dsets, tag=m.new_tag("dset"))
    d.props["study"] = st.tag
    if comp is not None:
        d.props["comp"] = comp.tag
    d.label = f"{st.label}/Solution {d.tag[4:]}" + (f" ({comp.tag})" if len(m.components()) > 1 and comp else "")
    return d


def default_plots(m: Model, st: Node, step_kind: str) -> list[Node]:
    """Create COMSOL-style default plot groups for the solved physics of every component (if not present)."""
    made = []
    steps = study_steps(st)
    for comp in (step_components(m, steps[0]) if steps else []):
        with m.scoped(comp):
            made += _default_plots(m, st, step_kind)
    return made


def _default_plots(m: Model, st: Node, step_kind: str) -> list[Node]:
    comp = m.component
    from .model import space_dim
    sd = space_dim(comp)
    ds = solution_dataset(m, st)
    made = []
    existing = {n.meta.get("default_plot") for n in m.results.children}
    dvals = next((c for c in m.results.children if c.kind == "results.derived"), None)
    existing |= {n.meta.get("default_plot") for n in (dvals.children if dvals is not None else [])}
    for ph in physics_nodes(m):
        step = study_steps(st)[0] if study_steps(st) else None
        if step is not None and not step.props.get("physics", {}).get(ph.tag, True):
            continue
        pd = physics_def(ph.kind)
        # default derived values (not returned: the caller plots the first node it gets back)
        for spec in (pd.derived(ph, sd, step_kind) if pd.derived and dvals is not None else []):
            key = f"{st.tag}:{ph.tag}:{spec['label']}"
            if key in existing:
                continue
            dv = m.create(spec["kind"], dvals, label=spec["label"])
            dv.props["data"] = ds.tag
            dv.props["exprs"] = [{"expr": e, "unit": "", "descr": ""} for e in spec["exprs"]]
            dv.meta["default_plot"] = key
        if not pd.plots:
            continue
        for spec in pd.plots(ph, sd, step_kind):
            key = f"{st.tag}:{ph.tag}:{spec['label']}"
            if key in existing:
                continue
            pg_kind = "pg3d" if sd == 3 else "pg2d"
            idx = next((i for i, c in enumerate(m.results.children) if c.kind == "results.export"), len(m.results.children))
            pg =m.create(pg_kind, m.results, index=idx, label=spec["label"])
            pg.props["data"] = ds.tag
            pg.meta["default_plot"] = key
            if step_kind == "eigen":
                pg.props["solnum"] = "0"     # COMSOL shows the first eigenmode by default
            t = spec["type"]
            kind = {"surface": "plot.surface", "volume": "plot.volume", "slice": "plot.slice", "multislice": "plot.multislice",
                    "isosurface": "plot.isosurface", "contour": "plot.contour"}[t]
            if sd == 2 and kind in ("plot.volume", "plot.slice", "plot.multislice", "plot.isosurface"):
                kind = "plot.surface" if kind != "plot.isosurface" else "plot.contour"
            f = m.create(kind, pg)
            f.props["expr"] = spec["expr"]
            f.props["cmap"] = spec.get("cmap", "RainbowLight")
            if spec.get("deform"):
                d = m.create("plot.deform", f)
            if spec.get("contour") and sd == 2:
                c = m.create("plot.contour", pg)
                c.props["expr"] = spec["contour"]
                c.props["levels"] = 20
                c.props["colorleg"] = False
                c.props["cmap"] = "GrayScale"
            made.append(pg)
    made += _deforming_shape_plot(m, st, sd, step_kind, ds, existing)
    return made


def _deforming_shape_plot(m, st, sd, step_kind, ds, existing):
    """2D deforming geometry: the moving boundaries' outline at every output time."""
    comp = m.component
    defs = comp.child("definitions") if comp else None
    if step_kind != "time" or sd != 2 or defs is None:
        return []
    if not any(f.kind == "dg.ddom" and f.enabled for f in defs.children):
        return []
    movers = [f for ph in comp.children if ph.kind == "physics.cd" and ph.enabled for f in ph.children
              if f.kind == "cd.es" and f.enabled and f.get("moving") and f.selection is not None]
    movers += [f for f in defs.children if f.kind == "dg.pnmv" and f.enabled and f.selection is not None]
    key = f"{st.tag}:Moving Boundaries"
    if not movers or key in existing:
        return []
    idx = next((i for i, c in enumerate(m.results.children) if c.kind == "results.export"), len(m.results.children))
    label = "Electrode Shape (cd)" if all(f.kind == "cd.es" for f in movers) else "Moving Boundaries"
    pg = m.create("pg1d", m.results, index=idx, label=label)
    pg.props.update({"data": ds.tag, "solnum": "all", "legendpos": "best"})
    pg.meta["default_plot"] = key
    for c in list(pg.children):
        pg.remove(c)
    lg = m.create("plot.linegraph", pg)
    geom = m.component.child("geometry")
    lu = (geom.get("unit", "m") if geom is not None else "m") or "m"
    lg.props.update({"data": "fromparent", "expr": "y", "xaxis": "x", "unit": lu})
    ents, named = [], ""
    for f in movers:
        if f.selection.named:
            named = named or f.selection.named
        ents += list(f.selection.entities)
    lg.selection.entities = sorted(set(ents))
    lg.selection.all = False
    if named and len(movers) == 1:
        lg.selection.named = named
    return [pg]
