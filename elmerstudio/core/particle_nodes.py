"""Model-tree schema and scripting adapter for particle tracing."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from . import units
from .model import NodeType, Prop, register, selection_entities


register(NodeType(
    "results.particles", "Particle Tracing", "ptr", "streamline", selection="boundary",
    dims=(2, 3),
    selection_visible=lambda p: p.get("release", "boundary") == "boundary",
    children=["particle.outlet", "particle.wall"],
    description="Physical-time pathlines of massless passive tracers on an existing fixed CFD mesh. "
                "Deterministic RANS trajectories follow the mean flow, without turbulent dispersion. "
                "Coordinates are in metres, times in seconds. Count is particles per injection pulse.",
    props=[
        Prop("data", "Solution dataset:", "dataset", "", section="Data"),
        Prop("velocity", "Velocity expression:", "rvexpr", "spf.u_vec", section="Data"),
        Prop("release", "Release from:", "choice", "boundary", section="Release",
             choices=[("boundary", "Selected boundaries / surfaces"), ("point", "Point"), ("line", "Line"),
                      ("region", "Box region"), ("file", "CSV coordinates (x,y,z in m)")]),
        Prop("count", "Particles per pulse:", "int", 100, section="Release"),
        Prop("distribution", "Distribution:", "choice", "uniform", section="Release",
             choices=[("uniform", "Uniform spatial"), ("random", "Random spatial"),
                      ("flux", "Inward flux weighted (boundaries only)")]),
        *[Prop(f"{axis}{j}", f"{'Start / minimum' if j == 0 else 'End / maximum'}, {axis} (m):",
               default="1" if j == 1 and axis == "x" else "0", section="Release coordinates",
               visible=lambda p: p.get("release") in ("point", "line", "region"))
          for j in (0, 1) for axis in ("x", "y", "z")],
        Prop("coordinates", "Initial coordinates:", "file", "", section="Release",
             visible=lambda p: p.get("release") == "file"),
        Prop("seed", "Random seed:", "int", 0, section="Release"),
        Prop("start", "Release time (s):", default="0", section="Injection"),
        Prop("duration", "Injection duration (s, 0 = single pulse):", default="0", section="Injection"),
        Prop("frequency", "Pulse frequency (Hz):", default="1", section="Injection"),
        Prop("max_time", "Maximum tracking time per particle (s):", default="100", section="Integration"),
        Prop("max_step", "Maximum step (s):", default="0.1", section="Integration"),
        Prop("min_step", "Minimum step (s):", default="1e-12", section="Integration"),
        Prop("rtol", "Relative tolerance:", default="1e-5", section="Integration"),
        Prop("atol", "Absolute tolerance (SI state units):", default="1e-8", section="Integration"),
        Prop("stagnation_speed", "Steady stagnation speed (m/s):", default="1e-12", section="Integration"),
        Prop("max_steps", "Maximum attempts per particle:", "int", 100000, section="Integration"),
        Prop("scalars", "Integrated scalar expressions:", "table", [], section="Exposure",
             columns=[("name", "Export name"), ("expr", "Scalar expression"),
                      ("unit", "SI field unit (optional)")]),
        Prop("optical_result", "Optical dataset:", "optical_dataset", "", section="Exposure",
             tip="Tag of a Ray Tracing dataset (dset...) or a legacy Optical Transport node. Integrates its "
                 "independent cell-average fluence field along every trajectory segment; J/m^2."),
        Prop("color", "Colour by:", "string", "speed", section="Trajectories",
             tip="particle_id, speed, time, elapsed_time, residence_time, path_length, integral_<export name>"),
        Prop("show_count", "Maximum displayed trajectories (0 = all):", "int", 1000, section="Trajectories"),
        Prop("show_ids", "Particle IDs (empty = all):", "string", "", section="Trajectories"),
        Prop("markers", "Show release and termination points", "bool", True, section="Trajectories"),
        Prop("background", "Background scalar expression:", "rexpr", "spf.U", section="Trajectories",
             tip="Snapshot at the last saved solution frame; not a time-dependent flow animation."),
        Prop("bins", "RTD histogram bins:", "int", 20, section="Statistics"),
        Prop("animation_frames", "Animation frames:", "int", 60, section="Animation"),
        Prop("fps", "Frames per second:", "int", 15, section="Animation"),
    ]))
for kind, title in (("outlet", "Outlet"), ("wall", "Wall")):
    register(NodeType(f"particle.{kind}", title, "pout" if kind == "outlet" else "pwall",
                      "feature_boundary", selection="boundary",
                      description="Selected exterior boundaries. Unclassified boundaries are open; "
                                  "inlet backflow exits are retained as open-boundary terminations."))


def configuration(model, node, solution):
    """Return (MeshField, release kwargs, TrackingSettings) without GUI state."""
    from .particles import MeshField, TrackingSettings
    params = model.parameters()

    def number(key):
        return float(units.evaluate(str(node.get(key)), params))

    exprs = {}
    for row in node.get("scalars", []):
        name, expr = str(row.get("name", "")).strip(), str(row.get("expr", "")).strip()
        if not name and not expr:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or not expr or name in exprs:
            raise ValueError("Each scalar needs a unique alphanumeric export name and a valid expression.")
        exprs[name] = expr
    mesh_field = MeshField.from_solution(solution, node.get("velocity", "spf.u_vec"), exprs)
    for row in node.get("scalars", []):
        unit = str(row.get("unit", "")).strip()
        if unit:
            if units.unit_info(unit) != (1.0, 0.0):
                raise ValueError("Scalar unit labels must be SI (no rescaling); put units in the expression.")
            mesh_field.metadata["scalar_units"][str(row["name"]).strip()] = unit

    def selection(n):
        if n.selection.all and not n.selection.named:
            return sorted(set(map(int, mesh_field.boundary.cell_data["bnd"])))
        return selection_entities(n, solution.meta) if n.selection.named else list(n.selection.entities)

    outlets, walls = set(), set()
    for child in node.children:
        if child.enabled and child.kind in ("particle.outlet", "particle.wall"):
            (outlets if child.kind == "particle.outlet" else walls).update(selection(child))
    settings = TrackingSettings(**{key: number(key) for key in
                                  ("max_time", "max_step", "min_step", "rtol", "atol", "stagnation_speed")},
                                max_steps=int(node.get("max_steps")), outlets=tuple(sorted(outlets)),
                                walls=tuple(sorted(walls)))
    settings.validate()
    release = dict(mode=node.get("release"), count=int(node.get("count")), boundaries=selection(node),
                   distribution=node.get("distribution"), seed=int(node.get("seed")),
                   start=number("start"), duration=number("duration"), frequency=number("frequency"),
                   point=[number(f"{axis}0") for axis in ("x", "y", "z")],
                   end=[number(f"{axis}1") for axis in ("x", "y", "z")],
                   filename=node.get("coordinates"))
    return mesh_field, release, settings


def input_signature(model, node, dataset, *, legacy=False):
    """Reproducible numerical inputs; exclude presentation and absolute imported-asset paths."""
    display = {"color", "show_count", "show_ids", "markers", "bins", "animation_frames", "fps"}
    props = {k: v for k, v in node.props.items() if k not in display}
    optical_tag = props.pop("optical_result", "")
    if optical_tag:
        from .optical_nodes import input_signature as optical_signature
        optical = model.by_tag(optical_tag)
        if optical is not None and optical.kind == "dset.optical":
            from .ray_optics import dataset_study, input_signature as raytrace_signature
            study = dataset_study(model, optical)
            if study is None:
                raise ValueError("The Ray Tracing dataset names no study.")
            case = int(optical.get("sweep_case") or 0)
            signature = (optical_tag, raytrace_signature(model, study, legacy=legacy))
            run_id = optical.get("run_id") or ""
            props["optical_result"] = (*signature, case, run_id) if run_id else (
                (*signature, case) if case else signature)
        elif optical is None or optical.kind != "results.optical":
            raise ValueError("Optical exposure needs a Ray Tracing dataset or Optical Transport node tag.")
        else:
            props["optical_result"] = (optical_tag, optical_signature(model, optical))
    if props.get("release") != "file":
        props["coordinates"] = ""
    elif props.get("coordinates"):
        props["coordinates"] = hashlib.sha256(Path(props["coordinates"]).read_bytes()).hexdigest()
    return json.dumps({"props": props, "selection": node.selection.to_dict(),
                       "boundaries": [(c.kind, c.enabled, c.selection.to_dict()) for c in node.children
                                      if c.kind.startswith("particle.")],
                       "dataset": dataset.props if dataset else None,
                       "definitions": [(n.kind, n.props, n.selection.to_dict() if n.selection else None)
                                       for n in model.root.walk()
                                       if n.kind in ("params", "variables") or n.kind.startswith(("func.", "cpl."))]},
                      sort_keys=True)


def source_digest(sol):
    """Content digest survives saving/reopening .esm, but detects overwritten result frames."""
    h = hashlib.sha256()
    root = Path(sol.folder)
    paths = [root / "meta.json", root / "mesh.npz"]
    paths.extend(Path(f.file) for f in sol.frames)
    paths.extend(sorted((root / "results").rglob("*.vtu")))
    for path in sorted(set(paths)):
        h.update(str(path.relative_to(root)).replace("\\", "/").encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()
