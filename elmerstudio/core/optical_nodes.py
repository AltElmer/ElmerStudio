"""One deterministic model adapter for the optical GUI and headless Python callers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import units
from .model import Model, NodeType, Prop, REGISTRY, register, space_dim
from .optics import Case, EvaluationGrid, Material, OpticalMesh, Settings, Source, Surface


register(NodeType(
    "results.optical", "Optical Transport", "opt", "radiation", dims=(3,),
    children=["optical.material", "optical.source", "optical.surface", "optical.detector"],
    description="Steady 3D unpolarised radiative transport. Include ambient domains explicitly. "
                "Independent linear optical mesh; no CFD solve is required. All coordinates below are metres.",
    props=[
        Prop("component", "Geometry component tag:", "string", "comp1", section="Geometry"),
        Prop("mesh_size", "Optical mesh preset (1 fine - 9 coarse):", "int", 5, section="Geometry"),
        Prop("wavelengths", "Wavelengths (nm, space separated):", "string", "254", section="Spectrum"),
        Prop("bandwidths", "Finite band widths (nm, optional):", "string", "", section="Spectrum"),
        Prop("grid_shape", "Independent scoring grid (nx ny nz, optional):", "string", "",
             section="Evaluation Grid", tip="Direct track-length scoring on a Cartesian grid over optical mesh bounds."),
        Prop("packets", "Packets per wavelength:", "int", 100000, section="Computation"),
        Prop("batches", "Independent batches:", "int", 16, section="Computation"),
        Prop("threads", "CPU threads:", "int", 1, section="Computation"),
        Prop("seed", "Random seed:", "int", 1, section="Computation"),
        Prop("max_events", "Maximum events per packet:", "int", 10000, section="Computation"),
        Prop("histories", "Saved photon histories:", "int", 0, section="Computation"),
        Prop("memory_limit_mb", "Memory limit (MiB):", "int", 1024, section="Computation"),
        Prop("outside_index", "Exterior refractive index:", default="1", section="Computation"),
        Prop("quantity", "Field:", "choice", "fluence_rate", section="Display",
             choices=[("fluence_rate", "Scalar fluence rate (W/m^2)"),
                      ("absorbed_power_density", "Absorbed power density (W/m^3)"),
                      ("standard_error", "Fluence standard error (W/m^2)"),
                      ("relative_error", "Fluence relative standard error")]),
        Prop("slice_axis", "Slice normal:", "choice", "z", section="Display",
             choices=[("x", "x"), ("y", "y"), ("z", "z")]),
        Prop("slice_fraction", "Slice position (0 to 1 of bounds):", default="0.5", section="Display"),
    ]))
register(NodeType(
    "optical.material", "Optical Material", "omat", "material", selection="domain",
    props=[Prop(k, title, "string", default, section="Optical Properties",
                tip="Constant expression or JSON [[wavelength_nm,value],...]; no extrapolation.")
           for k, title, default in (("n", "Refractive index:", "1"), ("absorption", "Absorption (1/m):", "0"),
                                     ("scattering", "Scattering (1/m):", "0"), ("g", "HG anisotropy:", "0"),
                                     ("kappa", "Imaginary index (optional):", ""))]
          + [Prop("phase", "Phase function:", "choice", "isotropic", section="Optical Properties",
                  choices=[("isotropic", "Isotropic"), ("HG", "Henyey-Greenstein"), ("Rayleigh", "Rayleigh"),
                           ("tabulated", "Tabulated density per steradian")]),
             Prop("phase_table", "Phase table JSON [[cos(theta), density/sr],...]:", "text", "",
                  section="Optical Properties", visible=lambda p: p.get("phase") == "tabulated"),
             Prop("provenance", "Data source and measurement conditions:", "text", "User supplied",
                  section="Optical Properties")]))
register(NodeType(
    "optical.source", "Radiation Source", "osrc", "radiation",
    props=[Prop("power", "Band-integrated powers (W):", "string", "1", section="Source"),
           Prop("position", "Position (x y z, m):", "string", "0.5 0.5 0.5", section="Source"),
           Prop("direction", "Direction (x y z):", "string", "1 0 0", section="Source"),
           Prop("angular", "Angular emission:", "choice", "isotropic", section="Source",
                choices=[("isotropic", "Isotropic"), ("collimated", "Collimated"), ("Lambertian", "Lambertian")]),
           *[Prop(k, f"{k} (x y z, m):", "string", "0 0 0", section="Source Extent",
                  tip="One nonzero edge: line; two: surface; three: volume; all zero: point.")
             for k in ("edge_u", "edge_v", "edge_w")]]))
register(NodeType(
    "optical.surface", "Optical Surface", "osurf", "feature_boundary", selection="boundary",
    description="Coating fractions, then Fresnel on the remaining branch. Not a measured total BSDF.",
    props=[Prop(k, title, "string", "0", section="Coating") for k, title in
           (("specular", "Specular fraction:"), ("diffuse", "Lambertian fraction:"),
            ("absorption", "Absorbed fraction:"))]))
register(NodeType(
    "optical.detector", "Optical Detector", "odet", "derived_values", selection="boundary",
    description="Non-perturbing surface power tally. Escaped: exterior transmitted power. "
                "Incident: two-sided crossings, including repeat visits.",
    props=[Prop("response", "Per-band response (empty = 1):", "string", "", section="Detector"),
           Prop("escaped", "Measure escaped power (otherwise incident crossings)", "bool", True,
                section="Detector")]))

DISPLAY = {"quantity", "slice_axis", "slice_fraction"}


def input_signature(model, node):
    """Hash physical model inputs, including imported file content; not display choices or absolute paths."""
    comp = model.by_tag(node.get("component"))
    if comp is None or comp.kind != "component":
        raise ValueError("Select an existing geometry component tag for optical transport.")

    def record(n):
        props = {k: v for k, v in n.props.items() if n is not node or k not in DISPLAY}
        for prop in REGISTRY[n.kind].props:
            if prop.kind == "file" and props.get(prop.key):
                props[prop.key] = hashlib.sha256(Path(props[prop.key]).read_bytes()).hexdigest()
        return (n.kind, n.tag, n.enabled, props, n.selection.to_dict() if n.selection else None)

    nodes = [*node.walk(), *comp.child("geometry").walk(), *model.global_defs.walk()]
    return hashlib.sha256(json.dumps([record(n) for n in nodes], sort_keys=True).encode()).hexdigest()


def configuration(model, node, progress=None):
    """Prepare an independent optical mesh from the existing CAD sequence, never modifying the model."""
    from .meshing import build_mesh
    signature = input_signature(model, node)
    snapshot = Model.from_dict(model.to_dict())
    optical = snapshot.by_tag(node.tag)
    comp = snapshot.by_tag(optical.get("component"))
    if space_dim(comp) != 3 or comp.get("sdim") != "3D":
        raise ValueError("Optical transport requires a Cartesian 3D component.")
    snapshot.set_active(comp)
    mesh_node = comp.child("mesh")
    preset = int(optical.get("mesh_size"))
    if not 1 <= preset <= 9:
        raise ValueError("Optical mesh preset must be between 1 and 9.")
    mesh_node.props.update(order="1", size=str(preset), mesher="gmsh", sequence="physics")
    mesh_node.children.clear()
    prepared = build_mesh(snapshot, progress=progress)
    case = case_from_mesh(snapshot, optical, OpticalMesh.from_studio(prepared))
    case.metadata.update(input_signature=signature, geometry_component=comp.tag,
                         geometry_units=prepared.unit, optical_mesh_preset=preset)
    return case


def case_from_mesh(model, node, mesh):
    """Map shared node configuration onto a supplied optical mesh (also useful for tests/importers)."""
    params = model.parameters()

    def number(text):
        return float(units.evaluate(str(text), params))

    def vector(text):
        return [number(t) for t in str(text).replace(",", " ").split()]

    def prop(text):
        text = str(text).strip()
        return json.loads(text) if text.startswith("[") else number(text)

    materials, sources, surfaces = {}, [], {}
    for child in node.children:
        if not child.enabled:
            continue
        if child.kind == "optical.material":
            material = Material(name=child.label, **{k: prop(child.get(k)) for k in
                                ("n", "absorption", "scattering", "g")}, phase=child.get("phase"),
                                kappa=prop(child.get("kappa")) if child.get("kappa").strip() else None,
                                provenance=child.get("provenance"),
                                phase_table=json.loads(child.get("phase_table")) if child.get("phase_table").strip()
                                else None)
            selected = child.selection.resolve(mesh.domains)
            if not selected:
                raise ValueError(f"{child.label}: select optical material domains.")
            for domain in selected:
                if domain in materials:
                    raise ValueError(f"Overlapping optical material assignments on domain {domain}.")
                materials[domain] = material
        elif child.kind == "optical.source":
            sources.append(Source(name=child.label, angular=child.get("angular"),
                                  **{k: vector(child.get(k)) for k in
                                     ("power", "position", "direction", "edge_u", "edge_v", "edge_w")}))
        elif child.kind == "optical.surface":
            selected = child.selection.resolve(mesh.face_labels)
            if not selected:
                raise ValueError(f"{child.label}: select optical surface boundaries.")
            for label in selected:
                if label in surfaces:
                    raise ValueError(f"Overlapping optical surface assignments on boundary {label}.")
                surfaces[label] = Surface(**{k: prop(child.get(k)) for k in ("specular", "diffuse", "absorption")})
    settings = Settings(**{k: int(node.get(k)) for k in
                          ("packets", "batches", "threads", "seed", "max_events", "histories", "memory_limit_mb")},
                        outside_index=number(node.get("outside_index")))
    evaluation = None
    if node.get("grid_shape").strip():
        shape = [int(s) for s in node.get("grid_shape").split()]
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError("Evaluation grid needs three positive integer cell counts.")
        evaluation = EvaluationGrid(mesh.points.min(axis=0).tolist(),
                                    ((mesh.points.max(axis=0)-mesh.points.min(axis=0))/shape).tolist(), shape)
    case = Case(mesh, materials, sources, vector(node.get("wavelengths")), surfaces, settings,
                evaluation_grid=evaluation,
                bandwidths_nm=vector(node.get("bandwidths")) if node.get("bandwidths").strip() else None)
    case.validate()
    return case
