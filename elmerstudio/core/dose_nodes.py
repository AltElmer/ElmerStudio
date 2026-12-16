"""Project-facing Optical Dose Analysis schema and source resolution."""
import json
from pathlib import Path
import re

from .dose import DoseRequest, DoseResult, analyse, load_saved_trajectories
from .model import NodeType, Prop, register


def is_particle(p):
    return p.get("mode") == "lagrangian"


def is_volume(p):
    return p.get("mode") == "volume"


def is_surface(p):
    return p.get("mode") == "surface"


register(NodeType("results.dose", "Optical Dose Analysis", "dose", "optical_report",
    selection="boundary", selection_visible=is_surface,
    description="Accumulated exposure on saved trajectories, optical volumes or optical surfaces.",
    props=[
        Prop("mode", "Analysis mode:", "choice", "lagrangian", choices=[
            ("lagrangian", "Lagrangian dose"), ("volume", "Static volume dose"), ("surface", "Surface dose")]),
        Prop("optical_result", "Ray Tracing dataset:", "raytrace_dataset", "", section="Data"),
        Prop("trajectories", "Saved trajectories:", "particle_trace", "", section="Data", visible=is_particle),
        Prop("duration_s", "Irradiation duration:", "expr", "1", unit="s", section="Data",
             visible=lambda p: not is_particle(p)),
        Prop("representation", "Spatial field:", "choice", "cells", section="Data", visible=is_volume,
             choices=[("cells", "Optical tetrahedra"), ("voxels", "Independent measurement voxels")]),
        Prop("entities", "Optical domain or boundary IDs:", "string", "", section="Data",
             visible=lambda p: is_surface(p) or (is_volume(p) and p.get("representation") == "cells"),
             tip="Space-separated IDs from the selected optical run. Override the current CAD boundary selection for archived runs."),
        Prop("volume_quantity", "Volume quantity:", "choice", "fluence", section="Data", visible=is_volume,
             choices=[("fluence", "Radiant exposure"), ("absorbed_volume", "Absorbed volumetric energy density")]),
        Prop("surface_quantity", "Surface quantity:", "choice", "incident", section="Data", visible=is_surface,
             choices=[("incident", "Incident radiant exposure (both sides)"),
                      ("absorbed_surface", "Absorbed surface energy per area (both sides)")]),
        Prop("band", "Spectral band (all or 1-based index):", "string", "all", section="Analysis"),
        Prop("unit", "Exposure display unit:", "choice", "J/m^2", section="Analysis",
             visible=lambda p: not (is_volume(p) and p.get("volume_quantity") == "absorbed_volume"),
             choices=[("J/m^2", "J/m²"), ("J/cm^2", "J/cm²"), ("mJ/cm^2", "mJ/cm²")]),
        Prop("population", "Normalize distribution by:", "choice", "all", section="Statistics", visible=is_particle,
             choices=[("all", "All released weight"), ("recovered", "Recovered weight"),
                      ("outlet", "Selected outlets' recovered weight")]),
        Prop("outlets", "Selected outlet boundary IDs:", "string", "", section="Statistics",
             visible=lambda p: is_particle(p) and p.get("population") == "outlet"),
        Prop("bins", "Histogram bins:", "int", 20, section="Statistics"),
        Prop("limits", "Histogram limits (optional):", "string", "", section="Statistics",
             tip="Two values in display units. Underflow and overflow are explicitly reported."),
        Prop("percentiles", "Lower-tail percentiles:", "string", "1 5 10 50 90 95 99", section="Statistics"),
        Prop("threshold", "Threshold (optional):", "string", "", section="Statistics",
             tip="Dose threshold in display units. Counts exact observations below and at or above."),
        Prop("path_view", "Plot output:", "choice", "Dose Statistics", section="Plot", visible=is_particle,
             choices=[("Dose Statistics", "Dose distribution and statistics"), ("Dose Spectrum", "Spectral exposure"),
                      ("Dose vs. Residence", "Dose vs. residence time"), ("Dose Paths", "Dose paths")]),
        Prop("field_view", "Plot output:", "choice", "Dose Field", section="Plot", visible=lambda p: not is_particle(p),
             choices=[("Dose Field", "Spatial dose field"), ("Dose Statistics", "Dose distribution and statistics"),
                      ("Dose Spectrum", "Spectral exposure")]),
        Prop("profile", "Volume line profile", "bool", False, section="Plot", visible=lambda p: is_volume(p) and
             p.get("field_view") == "Dose Field"),
        Prop("view", "Field view:", "choice", "grid", section="Plot", visible=lambda p: is_volume(p) and p.get("field_view") == "Dose Field" and
             p.get("representation") == "voxels", choices=[("grid", "Voxel slice"), ("orthogonal", "Orthogonal slices"),
                                                            ("volume", "Volume rendering"), ("isosurfaces", "Isosurfaces")]),
        Prop("slice_axis", "Slice normal:", "choice", "z", section="Plot",
             visible=lambda p: is_volume(p) and p.get("representation") == "voxels" and p.get("view") == "grid",
             choices=[(a, a.upper()) for a in "xyz"]),
        Prop("iso_values", "Iso-values in display units:", "string", "", section="Plot",
             visible=lambda p: is_volume(p) and p.get("representation") == "voxels" and p.get("view") == "isosurfaces"),
        Prop("show_error", "Plot optical batch standard error", "bool", False, section="Plot",
             visible=lambda p: not is_particle(p)),
        Prop("path_population", "Dose paths:", "choice", "all", section="Plot",
             visible=lambda p: is_particle(p) and p.get("path_view") == "Dose Paths",
             choices=[("all", "All complete"), ("low", "Below threshold"), ("high", "At or above threshold")]),
        Prop("log", "Logarithmic color", "bool", False, section="Plot"),
        Prop("color_limits", "Color limits:", "choice", "auto", section="Plot", visible=lambda p: not is_particle(p),
             choices=[("auto", "Automatic"), ("fixed", "Fixed physical limits")]),
        Prop("color_min", "Lower color limit:", "string", "0", section="Plot",
             visible=lambda p: not is_particle(p) and p.get("color_limits") == "fixed"),
        Prop("color_max", "Upper color limit:", "string", "1", section="Plot",
             visible=lambda p: not is_particle(p) and p.get("color_limits") == "fixed"),
    ]))


def _tag(tag):
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", tag):
        raise ValueError("Invalid result identifier.")
    return tag


def folder(workdir, node):
    return Path(workdir) / "optical_dose" / _tag(node.tag)


def load_analysis(workdir, node):
    path = folder(workdir, node) / "dose.npz"
    if not path.is_file():
        raise ValueError("No saved dose analysis. Choose input datasets and click Compute Dose.")
    return DoseResult.load(path)


def load_source_optical(model, workdir, result):
    """Return the original immutable optical field or explain its absence."""
    from . import ray_optics as ro

    study = model.by_tag(result.metadata["source"]["optical_study"])
    if study is None:
        raise ValueError("The source optical study is unavailable. Saved dose rows remain exportable.")
    optical = ro.load_result(model, workdir, study, check=False, case=result.metadata["optical_case"] or 0,
                             run_id=result.metadata["optical_run"] or "")
    if (optical.identity() != result.metadata["optical_identity"]
            or optical.metadata["case_sha256"] != result.metadata["case_sha256"]):
        raise ValueError("The exact archived optical source is missing.")
    return optical


def optical_source(model, workdir, node):
    """Lightweight prerequisite check. Full field validation runs in the worker."""
    from . import ray_optics as ro
    dataset = model.by_tag(node.get("optical_result"))
    if dataset is None or dataset.kind != "dset.optical":
        raise ValueError("Select a Ray Tracing dataset.")
    study = ro.dataset_study(model, dataset)
    if study is None:
        raise ValueError("The selected Ray Tracing dataset has no study.")
    run = dataset.get("run_id") or ""
    case = int(dataset.get("sweep_case") or 0)
    root = ro.result_folder(workdir, study.tag, run)
    manifest = root / "meta.json"
    if manifest.is_file():
        state = json.loads(manifest.read_text(encoding="utf-8")).get("state")
        if state and state != "production":
            raise ValueError(f"{dataset.label} points to a {state} run. Select a successful production result.")
    if not ro.result_path(workdir, study, case, run).is_file():
        raise ValueError(f"Compute a production Ray Tracing result or select an available run and case for {dataset.label}.")
    return dataset, study, run, case


def particle_source(model, workdir, node):
    tr = model.by_tag(node.get("trajectories"))
    if tr is None or tr.kind != "results.particles":
        raise ValueError("Select saved Particle Tracing trajectories for Lagrangian dose.")
    path = Path(workdir) / "particle_tracing" / _tag(tr.tag) / "trace.npz"
    if not path.is_file():
        raise ValueError(f"Compute {tr.label} to save trajectories before evaluating Lagrangian dose.")
    return tr, path


def analysis_sources(model, workdir, node):
    optical = optical_source(model, workdir, node)
    mode = node.get("mode")
    particles = particle_source(model, workdir, node) if mode == "lagrangian" else None
    if mode == "surface" and not (str(node.get("entities") or "").strip() or
                                  (node.selection and (node.selection.all or node.selection.entities))):
        raise ValueError("Select CAD faces or enter optical boundary IDs for Surface Dose.")
    return optical, particles


def compute_analysis(model, workdir, node, **execution):
    """Resolve a production optical case and optional saved particles, then analyse in memory."""
    from . import ray_optics as ro, units
    from .builder import dataset_component

    (dataset, study, run, case), particles = analysis_sources(model, workdir, node)
    optical = ro.load_result(model, workdir, study, case=case, run_id=run, check=not run)
    if optical.metadata.get("run_id") and run and optical.metadata["run_id"] != run:
        raise ValueError("Archived optical run identity does not match the selected dataset.")
    if case and optical.metadata.get("case_index") != case:
        raise ValueError("Archived optical sweep case does not match the selected dataset.")
    sources = dict(optical_dataset=dataset.tag, optical_label=dataset.label, optical_study=study.tag)
    mode = node.get("mode")
    trajectories = None
    if particles is not None:
        tr, path = particles
        trajectories, digest = load_saved_trajectories(path)
        component = trajectories.metadata.get("source_component")
        optical_component = optical.metadata["case"].get("metadata", {}).get("component")
        if not component:
            dataset_node = model.by_tag(tr.get("data"))
            component_node = dataset_component(model, dataset_node) if dataset_node is not None else None
            component = component_node.tag if component_node is not None else None
        if optical_component and component and optical_component != component:
            raise ValueError("Optical and particle results belong to different components.")
        sources.update(trajectory_node=tr.tag, trajectory_label=tr.label, trajectory_sha256=digest,
                       cfd_solution_sha256=trajectories.metadata.get("source_digest"), particle_component=component,
                       spatial_compatibility="same project coordinates; exact segment coverage on optical tetrahedra")
    quantity = {"lagrangian": "fluence", "volume": node.get("volume_quantity"),
                "surface": node.get("surface_quantity")}[mode]
    representation = node.get("representation") if mode == "volume" else "cells"
    duration = 0. if mode == "lagrangian" else float(units.evaluate(str(node.get("duration_s")), model.parameters()))
    ids = tuple(map(int, str(node.get("entities") or "").split())) if mode != "lagrangian" and representation != "voxels" else ()
    if mode == "surface" and not ids:
        if run and optical.metadata.get("input_signature") not in (
                ro.input_signature(model, study), ro.input_signature(model, study, legacy=True)):
            raise ValueError("Enter boundary IDs from the historical optical run instead of current CAD selections.")
        if node.selection is not None and node.selection.named:
            raise ValueError("Use explicit CAD faces or optical boundary IDs for dose analysis.")
        ids = tuple(node.selection.resolve(sorted(set(optical.mesh.face_labels.tolist()) - {-1})))
    request = DoseRequest(mode, quantity, duration, representation, ids)
    return analyse(optical, request, trajectories=trajectories, sources=sources, **execution)
