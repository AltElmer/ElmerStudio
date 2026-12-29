"""Ray Optics: an addable physics interface, a Ray Tracing study step and optical results.

The model is built like any other physics: Optical Medium (domains, from the material's optical properties or
user defined), Surface Source / Region Source / Ray File Source, Surface Finish (fractions, thin-film coatings,
ABg scatter) and Detector (boundaries).  The exterior is either a void or a homogeneous ambient through which
rays travel between disjoint objects.  A study with a Ray
Tracing step traces it with the verified Monte Carlo engine in :mod:`.optics` on an independent linear optical
mesh of the component's CAD geometry; no ElmerSolver run is involved.  The result is a dataset (``dset.optical``)
plotted by Optical Plot nodes and summarised by an Optical Report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from . import units
from .model import Model, NodeType, Prop, REGISTRY, Selection, register, space_dim
from .optical_library import parse_spectral
from .optical_spectrum import automatic_edges, band_weights, window_weights
from .resources import DEFAULT_RESERVE_MIB, memory_budget
from .optics import (Case, EvaluationGrid, Material, OpticalMesh, OpticalResult, Settings, Source, Surface,
                     surface_emitters, solve, spectral)

LENGTH_UNITS = [("1", "m"), ("0.01", "cm"), ("0.001", "mm"), ("1e-6", "µm"), ("0.0254", "in")]
from .physics import FEATURES, Feature, PhysicsDef, define_physics

SPECTRAL_TIP = ("Constant, table [[wavelength_nm, value], ...] or formula {\"formula\": ..., \"range_nm\": [lo, hi]} "
                "in lambda_um / lambda_nm. Never extrapolated. Use Table… to edit.")
OPTICAL_MATERIAL_KEYS = ("n", "absorption", "scattering", "g")


def _vec3(key, label, default, section, visible=None, tip=""):
    return Prop(key, label, "string", default, section=section, visible=visible, tip=tip or "x y z")


def _spec(key, label, default, section, unit="", visible=None, tip=SPECTRAL_TIP):
    return Prop(key, label, "spectral", default, unit=unit, section=section, visible=visible, tip=tip)


def _feature(kind, title, prefix, icon, level, props, description="", default=False, equation=None):
    register(NodeType(kind, title, prefix, icon, list(props), selection=level, selection_all=default,
                      selection_locked=default, deletable=not default, can_disable=not default,
                      equation=equation, dims=(3,), description=description))
    FEATURES[kind] = Feature(kind, "none", None, level or "global")


_USER = lambda p: p.get("src", "mat") == "user"  # noqa: E731
_SPECTRAL_BASIS = Prop("spectral_basis", "Spectral provenance:", "choice", "unknown",
                       section="Spectrum", choices=[("unknown", "Undeclared"), ("physical", "Physical radiant spectrum"),
                                                    ("external_weighted", "Externally response-weighted (reference only)")],
                       tip="Weighted input is kept for reference. Declare physical spectra before applying any response.")
POWER_PROPS = [
    _SPECTRAL_BASIS,
    Prop("spectrum_mode", "Spectral representation:", "choice", "legacy", section="Spectrum",
         choices=[("legacy", "Sample at study wavelengths"), ("lines", "Discrete line weights"),
                  ("density", "Integrate tabulated density")]),

    Prop("power_kind", "Power specification:", "choice", "total", section="Power",
         choices=[("total", "Total radiant flux"), ("exitance", "Radiant exitance (per emitting area)"),
                  ("bands", "Band powers (one per study wavelength)")]),
    Prop("power_reference", "Power refers to:", "choice", "full", section="Power",
         visible=lambda p: p.get("power_kind") != "bands",
         choices=[("full", "Full source spectrum"), ("interval", "Selected study interval")],
         tip="For Automatic range or Explicit edges modes. Legacy studies retain their original normalization."),
    Prop("power", "Total radiant flux:", "string", "1", unit="W", section="Power",
         visible=lambda p: p.get("power_kind", "total") == "total"),
    Prop("exitance", "Radiant exitance:", "string", "1", unit="W/m^2", section="Power",
         visible=lambda p: p.get("power_kind") == "exitance"),
    Prop("band_powers", "Band powers:", "string", "1", unit="W", section="Power",
         visible=lambda p: p.get("power_kind") == "bands",
         tip="Band-integrated powers, one per wavelength of the Ray Tracing step"),
    _spec("spectrum", "Relative spectrum:", "1", "Power", visible=lambda p: p.get("power_kind") != "bands",
          tip="Relative spectral weight per nm (multiplied by the band widths when the study defines them), "
              "normalised over the study bands. " + SPECTRAL_TIP),
]

_feature("optics.medium", "Optical Medium", "med", "optical_medium", "domain", default=True,
         description="Bulk optical properties: refractive index, absorption and scattering coefficients. "
                     "From material: the Optical Properties of the domain's material (Materials node).",
         equation=r"$\mu_t = \mu_a + \mu_s,\quad n(\lambda)$",
         props=[Prop("src", "Optical properties:", "choice", "mat", section="Optical Medium",
                     choices=[("mat", "From material"), ("user", "User defined")]),
                _spec("n", "Refractive index:", "1", "Optical Medium", visible=_USER),
                _spec("absorption", "Absorption coefficient:", "0", "Optical Medium", "1/m", visible=_USER),
                _spec("scattering", "Scattering coefficient:", "0", "Optical Medium", "1/m", visible=_USER),
                _spec("g", "Anisotropy factor g:", "0", "Optical Medium", visible=_USER),
                _spec("kappa", "Extinction coefficient κ (instead of absorption):", "", "Optical Medium",
                      visible=_USER),
                Prop("phase", "Phase function:", "choice", "auto", section="Scattering",
                     choices=[("auto", "Automatic (HG when g ≠ 0)"), ("isotropic", "Isotropic"),
                              ("HG", "Henyey-Greenstein"), ("Rayleigh", "Rayleigh"),
                              ("tabulated", "Tabulated density per steradian")]),
                Prop("phase_table", "Phase table [[cos θ, density/sr], ...]:", "text", "", section="Scattering",
                     visible=lambda p: p.get("phase") == "tabulated"),
                Prop("provenance", "Data source:", "text", "User supplied", section="Optical Medium",
                     visible=_USER)])
_feature("optics.surfsrc", "Surface Source", "ssrc", "optical_surface_source", "boundary",
         description="Emits from the selected CAD faces, area weighted, into the chosen domain. Lambertian: "
                     "cosine law about the inward normal; Normal: collimated along it.",
         props=[*POWER_PROPS,
                Prop("line_nm", "Monochromatic line:", "string", "", unit="nm", section="Spectrum",
                     tip="Optional. This line must appear exactly in the study wavelength list."),
                Prop("medium", "Emits into domain:", "string", "", section="Emission",
                     tip="Domain number; may be blank on exterior faces (one adjacent domain); 0 emits outwards "
                         "into the ambient exterior (Ray Optics > Exterior: Ambient)"),
                Prop("angular", "Angular distribution:", "choice", "Lambertian", section="Emission",
                     choices=[("Lambertian", "Lambertian"), ("normal", "Normal (collimated)"),
                              ("collimated", "Collimated along a direction"),
                              ("isotropic", "Uniform in solid angle")]),
                Prop("cone_deg", "Cone half-angle (degrees):", "string", "90", section="Emission",
                     visible=lambda p: p.get("angular") in ("Lambertian", "isotropic")),
                _vec3("direction", "Direction:", "1 0 0", "Emission",
                      visible=lambda p: p.get("angular") == "collimated")])
_feature("optics.regsrc", "Region Source", "rsrc", "optical_region_source", None,
         description="Point, line, rectangle or box emitter given by a position and up to three edge vectors "
                     "(metres); for lamps not represented in the CAD model.",
         props=[*POWER_PROPS,
                _vec3("position", "Position:", "0 0 0", "Emission"),
                Prop("angular", "Angular distribution:", "choice", "isotropic", section="Emission",
                     choices=[("isotropic", "Isotropic"), ("collimated", "Collimated"), ("Lambertian", "Lambertian")]),
                _vec3("direction", "Direction / axis:", "1 0 0", "Emission",
                      visible=lambda p: p.get("angular") != "isotropic"),
                *[_vec3(k, f"Edge {k[-1]}:", "0 0 0", "Extent",
                        tip="One nonzero edge: line; two: rectangle; three: box; none: point")
                  for k in ("edge_u", "edge_v", "edge_w")]])
_feature("optics.raysrc", "Ray File Source", "rfs", "optical_ray_file", None,
         description="Rays from a file (measured or exported source models): text/CSV rows x y z dx dy dz power "
                     "[wavelength_nm], or NPZ arrays position, direction, power[, wavelength_nm]. Rays are sampled "
                     "in proportion to their power; rays outside every study band are an error.",
         props=[_SPECTRAL_BASIS, Prop("file", "Ray file:", "file", "", section="Ray File",
                     tip="Text/CSV (.txt, .csv, .dat, .ray) or NumPy .npz"),
                Prop("unit", "Length unit in the file:", "choice", "1", section="Ray File", choices=LENGTH_UNITS),
                Prop("scale", "Power scale factor:", "string", "1", section="Ray File",
                     tip="Multiplies every ray power (e.g. to a measured total flux)")])
_finish_visible = {"R": lambda p: p.get("finish", "mirror") in ("mirror", "diffuse"),
                   "coat": lambda p: p.get("finish") in ("coating", "absolute")}
_feature("optics.finish", "Surface Finish", "fin", "optical_finish", "boundary",
         description="Boundaries without a finish are smooth Fresnel dielectric interfaces. A finish is a fraction "
                     "model: specular, Lambertian and absorbed fractions; the remainder sees Fresnel.",
         props=[Prop("finish", "Finish:", "choice", "mirror", section="Surface Finish",
                     choices=[("mirror", "Mirror (specular reflector)"), ("diffuse", "Diffuse (Lambertian) reflector"),
                              ("absorber", "Perfect absorber"), ("coating", "Fractions (coating, then Fresnel)"),
                               ("absolute", "Absolute surface partition")]),
                _spec("R", "Reflectance:", "0.95", "Surface Finish", visible=_finish_visible["R"]),
                _spec("specular", "Specular fraction:", "0", "Surface Finish", visible=_finish_visible["coat"]),
                _spec("diffuse", "Lambertian fraction:", "0", "Surface Finish", visible=_finish_visible["coat"]),
                _spec("absorption", "Absorbed fraction:", "0", "Surface Finish", visible=_finish_visible["coat"]),
                _spec("transmission", "Specular transmission:", "0", "Surface Finish",
                      visible=lambda p: p.get("finish") == "absolute",
                      tip="The four absolute fractions sum to one. Transmission requires equal indices on both sides."),
                Prop("film", "Thin-film coating on the interface", "bool", False, section="Thin-Film Coating",
                     visible=lambda p: p.get("finish") != "absolute",
                     tip="Transfer-matrix stack between the two media (s/p averaged reflectance, transmittance and "
                         "absorptance versus angle and wavelength) instead of bare Fresnel"),
                Prop("layers", "Layers (front to back):", "table", [], section="Thin-Film Coating",
                     visible=lambda p: bool(p.get("film")),
                     columns=[("n", "n"), ("k", "k"), ("thickness", "Thickness (nm)")],
                     tip="n and k: number, [[nm, value], ...] table or formula; first row faces the front medium"),
                Prop("front_domain", "Front (incidence) domain:", "string", "", section="Thin-Film Coating",
                     visible=lambda p: bool(p.get("film")),
                     tip="Domain on the first layer's side; blank on exterior faces = the exterior/ambient side"),
                Prop("scatter", "ABg scatter:", "choice", "none", section="ABg Scatter",
                     visible=lambda p: p.get("finish") != "absolute",
                     choices=[("none", "None"), ("brdf", "Reflected (BRDF)"), ("btdf", "Transmitted (BTDF)"),
                              ("both", "Reflected and transmitted")],
                     tip="BSDF = A / (B + |β − β₀|^g) per steradian about the specular/refracted direction; its total "
                         "integrated scatter (TIS) at each angle is removed from the specular power"),
                *[Prop(f"{kind}_{k}", f"{title} {k}:", "string", default, section="ABg Scatter",
                       visible=(lambda kind: lambda p: p.get("scatter", "none") in (kind, "both"))(kind))
                  for kind, title in (("brdf", "BRDF"), ("btdf", "BTDF"))
                  for k, default in (("A", "0.01"), ("B", "0.001"), ("g", "2"))]])
_feature("optics.detector", "Detector", "det", "optical_detector", "boundary",
         description="Non-perturbing power tally on the selected faces. Escaped: power leaving the model. Incident: "
                     "all crossings. Forward/backward/net: oriented crossings of interior faces along an axis.",
         props=[Prop("measurement", "Measure:", "choice", "escaped", section="Detector",
                     choices=[("escaped", "Escaped power"), ("incident", "Incident power (all crossings)"),
                              ("entered", "Power entering from the ambient"),
                              ("forward", "Forward crossings (along axis)"), ("backward", "Backward crossings"),
                              ("net", "Net power along axis")]),
                _vec3("axis", "Axis:", "1 0 0", "Detector",
                      visible=lambda p: p.get("measurement") in ("forward", "backward", "net")),
                _spec("response", "Spectral response:", "1", "Detector")])

define_physics(PhysicsDef(
    "optics", "Ray Optics", "optical_physics", "Optics", dims=("3D",), studies=("raytrace",), elmer=False,
    defaults=[("optics.medium", "domain")],
    domain=["optics.medium"], boundary=["optics.surfsrc", "optics.finish", "optics.detector"],
    point=["optics.regsrc", "optics.raysrc"],
    description="Monte Carlo ray tracing of incoherent, unpolarised radiation: Fresnel refraction and reflection, "
                "thin-film coatings, ABg scatter, absorption, volume scattering, optional ambient exterior. Traced by a "
                "Ray Tracing study on an independent optical mesh.",
    equation=r"$\frac{dP}{ds} = -(\mu_a+\mu_s)P + \mu_s\int p(\hat s\cdot\hat s')P'\,d\Omega'$"),
    extra_props=[Prop("exterior", "Exterior:", "choice", "void", section="Exterior",
                      choices=[("void", "Void (rays leaving the model are escaped)"),
                               ("ambient", "Ambient medium (rays may re-enter other objects)")],
                      tip="Ambient: rays travel straight through a homogeneous exterior between disjoint objects and "
                          "re-enter them (voxel-accelerated); escaped power is counted at infinity"),
                 Prop("outside_index", "Exterior refractive index:", "string", "1", section="Exterior",
                      tip="Index of the medium outside the meshed geometry"),
                 Prop("note", "", "info", "Domains need optical properties: their Material's Optical Properties or "
                      "a user defined Optical Medium. With an ambient exterior, sources may lie outside the objects; "
                      "model air as a domain only when it absorbs or scatters.",
                      section="Exterior")])

_phys_tbl = Prop("physics", "", "physics_table", {}, section="Physics and Variables Selection")
register(NodeType("study.raytrace", "Ray Tracing", "ray", "optical_trace", props=[
    Prop("mode", "Trace:", "choice", "production", section="Study Settings",
         choices=[("production", "Production (all packets)"), ("preview", "Preview (2000 packets, 100 rays)")],
         tip="Preview checks the model quickly; its fields are marked PREVIEW and are not converged"),
    Prop("spectral_mode", "Spectral mode:", "choice", "legacy", section="Spectrum",
         choices=[("legacy", "Legacy study spectrum"), ("mono", "Monochromatic"),
                  ("range", "Automatic wavelength range"), ("edges", "Explicit band edges"),
                  ("centres", "Manual centres or exact lines")]),
    Prop("monochromatic_nm", "Monochromatic wavelength:", "string", "550", unit="nm", section="Spectrum",
         visible=lambda p: p.get("spectral_mode") == "mono"),
    Prop("range_min_nm", "Minimum wavelength:", "string", "200", unit="nm", section="Spectrum",
         visible=lambda p: p.get("spectral_mode") == "range"),
    Prop("range_max_nm", "Maximum wavelength:", "string", "310", unit="nm", section="Spectrum",
         visible=lambda p: p.get("spectral_mode") == "range"),
    Prop("band_max_nm", "Maximum band width:", "string", "5", unit="nm", section="Spectrum",
         visible=lambda p: p.get("spectral_mode") == "range"),
    Prop("wavelengths", "Wavelength centres:", "string", "550", unit="nm", section="Spectrum",
         enabled_if=lambda p: p.get("spectral_mode", "legacy") == "centres" or (
             p.get("spectral_mode", "legacy") == "legacy" and not str(p.get("spectral_edges") or "").strip()),
         tip="Increasing, space separated. Include exact line wavelengths if you want each traced separately."),
    Prop("spectral_edges", "Band edges:", "string", "", unit="nm", section="Spectrum",
         visible=lambda p: p.get("spectral_mode", "legacy") in ("legacy", "edges"),
         tip="Increasing edges. The solver traces at bin midpoints and integrates source power over each bin."),
    Prop("bandwidths", "Manual band widths (optional):", "string", "", unit="nm", section="Spectrum",
         enabled_if=lambda p: p.get("spectral_mode", "legacy") == "centres" or (
             p.get("spectral_mode", "legacy") == "legacy" and not str(p.get("spectral_edges") or "").strip()),
         tip="One width per centre. Applies to relative spectra sampled at the study centres."),
    Prop("packets", "Rays per wavelength:", "int", 100000, section="Rays"),
    Prop("batches", "Independent batches:", "int", 16, section="Rays",
         tip="Statistical batches; the standard error comes from their spread"),
    Prop("seed", "Random seed:", "int", 1, section="Rays"),
    Prop("max_events", "Maximum events per ray:", "int", 10000, section="Rays"),
    Prop("histories", "Rays saved for display:", "int", 200, section="Rays"),
    Prop("path_depth", "Path sorting depth (0 = off):", "int", 16, section="Rays",
         tip="Record each ray's sequence of surface and volume events (up to this many) and rank the paths by the "
             "power they deliver; see Optical Report > Path sort"),
    Prop("threads", "CPU threads:", "int", max(1, min(8, os.cpu_count() or 1)), section="Computation",
         tip="The number of processors of this computer, at most 8, when the step is created."),
    Prop("memory_mode", "Memory budget:", "choice", "automatic", legacy="manual", section="Computation",
         choices=[("automatic", "Automatic (runtime headroom)"), ("manual", "Manual limit")],
         tip="Estimate Resources reports the current budget. Preview and Compute measure it again."),
    Prop("memory_reserve_mb", "Minimum memory reserve:", "int", DEFAULT_RESERVE_MIB, unit="MiB",
         section="Computation", visible=lambda p: p.get("memory_mode") == "automatic",
         tip="Leave at least this much available memory, or 10% of measured headroom when greater."),
    Prop("memory_limit_mb", "Manual memory limit:", "int", 2048, unit="MiB", section="Computation",
         visible=lambda p: p.get("memory_mode") == "manual"),
    Prop("mesh", "Optical mesh:", "choice", "preset", section="Optical Mesh",
         choices=[("preset", "Physics-controlled size"), ("component", "Component mesh sequence (linear)")]),
    Prop("mesh_size", "Element size (1 extremely fine – 9 extremely coarse):", "int", 5, section="Optical Mesh",
         visible=lambda p: p.get("mesh", "preset") == "preset"),
    Prop("grid", "Voxel grid:", "choice", "none", section="Voxel Grid",
         choices=[("none", "None (tetrahedral cells only)"), ("fit", "Fit to geometry bounds"),
                  ("box", "Box (corners)")],
         tip="Independent Cartesian scoring voxels: direct track-length estimates, not interpolated"),
    _vec3("grid_lo", "Lower corner:", "0 0 0", "Voxel Grid", visible=lambda p: p.get("grid") == "box",
          tip="x y z in metres"),
    _vec3("grid_hi", "Upper corner:", "1 1 1", "Voxel Grid", visible=lambda p: p.get("grid") == "box",
          tip="x y z in metres"),
    Prop("grid_by", "Resolution by:", "choice", "counts", section="Voxel Grid",
         choices=[("counts", "Voxel counts"), ("pitch", "Voxel pitch")], visible=lambda p: p.get("grid", "none") != "none"),
    Prop("grid_counts", "Voxels (nx ny nz):", "string", "20 20 20", section="Voxel Grid",
         visible=lambda p: p.get("grid", "none") != "none" and p.get("grid_by", "counts") == "counts"),
    Prop("grid_pitch", "Voxel pitch:", "string", "1e-3", unit="m", section="Voxel Grid",
         visible=lambda p: p.get("grid", "none") != "none" and p.get("grid_by") == "pitch",
         tip="Cubic pitch, or three values; counts round up so the grid covers the box"),
    _phys_tbl]))

register(NodeType("dset.optical", "Ray Tracing", "dset", "optical_dataset", props=[
    Prop("study", "Study:", "study_ref", "", section="Data"),
    Prop("run_id", "Optical run:", "optical_run", "", section="Data"),
    Prop("sweep_case", "Parameter case:", "int", 0, section="Data",
         tip="Parametric sweep: case number 1, 2, ...; 0 = the last case (or the optimum of an optimization)"),
    Prop("info", "", "info", "Monte Carlo optical result of the study's Ray Tracing step.", section="Data")]))
_SURFACE_QUANTITIES = [("incident", "Incident irradiance (both sides)"), ("absorbed", "Absorbed surface flux"),
                       ("escaped", "Exitance leaving the model"), ("forward", "Transmitted, low→high cell"),
                       ("backward", "Transmitted, high→low cell"), ("entered", "Entering from the ambient")]
_VOXEL_VIEWS = ("grid", "orthogonal", "volume", "isosurfaces")
register(NodeType("raytrace.plot", "Optical Plot", "opg", "optical_field", props=[
    Prop("data", "Dataset:", "raytrace_dataset", "", section="Data", tip="Select a production Ray Tracing dataset."),
    Prop("view", "Plot:", "choice", "slice", section="Plot",
         choices=[("slice", "Field slice (optical mesh cells)"), ("grid", "Voxel grid slice"),
                  ("orthogonal", "Orthogonal voxel slices"), ("volume", "Volume rendering"),
                  ("isosurfaces", "Voxel isosurfaces"),
                  ("surface", "Surface irradiance map"), ("rays", "Ray paths")]),
    Prop("quantity", "Field:", "choice", "fluence_rate", section="Plot",
         visible=lambda p: p.get("view", "slice") in ("slice", *_VOXEL_VIEWS),
         choices=[("fluence_rate", "Fluence rate (W/m²)"), ("absorbed_power_density", "Absorbed power density (W/m³)"),
                  ("standard_error", "Fluence rate standard error (W/m²)"),
                  ("absorption_error", "Absorbed power density standard error (W/m³)"),
                  ("relative_error", "Fluence rate relative standard error")]),
    Prop("surface_quantity", "Surface quantity:", "choice", "incident", section="Plot",
         visible=lambda p: p.get("view") == "surface", choices=_SURFACE_QUANTITIES),
    Prop("band", "Wavelength band:", "string", "all", section="Plot",
         tip="'all' sums the bands; otherwise the band index (1, 2, ...)"),
    Prop("slice_axis", "Slice normal:", "choice", "z", section="Plot",
         choices=[("x", "x"), ("y", "y"), ("z", "z")], visible=lambda p: p.get("view", "slice") in ("slice", "grid")),
    Prop("slice_fraction", "Slice position (0–1 of bounds):", "string", "0.5", section="Plot",
         visible=lambda p: p.get("view", "slice") in ("slice", "grid")),
    Prop("slice_axes", "Visible slice normals:", "string", "xyz", section="Plot",
         visible=lambda p: p.get("view") == "orthogonal", tip="Any of x, y, z. For example, xz shows two planes."),
    Prop("slice_positions", "Slice positions (x y z):", "string", "0.5 0.5 0.5", section="Plot",
         visible=lambda p: p.get("view") == "orthogonal", tip="Three fractions strictly between 0 and 1."),
    Prop("iso_values", "Iso-values (field units):", "string", "", section="Plot",
         visible=lambda p: p.get("view") == "isosurfaces", tip="Space separated. Blank selects the midpoint of the field."),
    Prop("render_opacity", "Opacity (0–1):", "string", "0.65", section="Plot",
         visible=lambda p: p.get("view") in ("volume", "isosurfaces")),
    Prop("opacity_curve", "Volume transfer function:", "choice", "ramp", section="Plot",
         visible=lambda p: p.get("view") == "volume",
         choices=[("ramp", "Linear ramp"), ("high", "Emphasize high values"), ("uniform", "Uniform opacity")]),
    Prop("cutaway_axis", "Cutaway:", "choice", "none", section="Plot",
         visible=lambda p: p.get("view") == "volume",
         choices=[("none", "None"), ("x", "Along x"), ("y", "Along y"), ("z", "Along z")]),
    Prop("cutaway_fraction", "Remove lower fraction:", "string", "0.25", section="Plot",
         visible=lambda p: p.get("view") == "volume" and p.get("cutaway_axis", "none") != "none"),
    Prop("optical_mesh_context", "Show translucent optical mesh outline", "bool", False, section="Plot",
         visible=lambda p: p.get("view") in _VOXEL_VIEWS),
    Prop("color_limits", "Color limits:", "choice", "auto", section="Coloring",
         choices=[("auto", "Automatic"), ("fixed", "Fixed physical limits")]),
    Prop("color_min", "Lower color limit (field units):", "string", "0", section="Coloring",
         visible=lambda p: p.get("color_limits") == "fixed"),
    Prop("color_max", "Upper color limit (field units):", "string", "1", section="Coloring",
         visible=lambda p: p.get("color_limits") == "fixed"),
    Prop("log", "Logarithmic colour scale", "bool", False, section="Coloring"),
    Prop("cmap", "Color table:", "choice", "viridis", section="Coloring",
         choices=[(c, c) for c in ("viridis", "plasma", "inferno", "magma", "cividis", "turbo", "jet", "gray")])]))
register(NodeType("raytrace.report", "Optical Report", "orep", "optical_report", props=[
    Prop("data", "Dataset:", "raytrace_dataset", "", section="Data", tip="Select a production Ray Tracing dataset."),
    Prop("content", "Report:", "choice", "summary", section="Report",
         choices=[("summary", "Energy balance, sources and detectors"), ("paths", "Path sort"),
                  ("sweep", "Parametric sweep / optimization table")]),
    Prop("top", "Paths shown:", "int", 25, section="Report", visible=lambda p: p.get("content") == "paths")]))
register(NodeType("study.opticopt", "Optical Optimization", "opt", "parametric_sweep", props=[
    Prop("params", "Parameters:", "table", [], section="Optimization",
         columns=[("name", "Parameter name"), ("lower", "Lower bound"), ("upper", "Upper bound")],
         tip="Global parameters varied within bounds; their current values are the starting point"),
    Prop("detector", "Objective detector:", "string", "", section="Objective",
         tip="Label (or tag) of a Ray Optics Detector; its measured power is the objective"),
    Prop("goal", "Goal:", "choice", "maximize", section="Objective",
         choices=[("maximize", "Maximize"), ("minimize", "Minimize"), ("target", "Reach target")]),
    Prop("target", "Target power:", "string", "1", unit="W", section="Objective",
         visible=lambda p: p.get("goal") == "target"),
    Prop("max_evals", "Maximum evaluations:", "int", 30, section="Method"),
    Prop("eval_packets", "Rays per evaluation:", "int", 20000, section="Method",
         tip="Every evaluation uses the same random seed (common random numbers), so differences between "
             "designs are not dominated by Monte Carlo noise; the optimum is then traced with the step's rays"),
    Prop("xtol", "Parameter tolerance (fraction of range):", "string", "0.01", section="Method"),
    Prop("info", "", "info", "One parameter: golden-section search; several: bounded Nelder-Mead simplex. "
         "Monte Carlo objectives are noisy: verify the optimum with more rays.", section="Method")]))


# =========================================================================== model -> optical case
def optics_physics(model, step=None):
    """Enabled Ray Optics interfaces (selected in *step*'s physics table)."""
    from .builder import all_physics
    sel = (step.props.get("physics", {}) or {}) if step is not None else {}
    return [ph for ph in all_physics(model) if ph.kind == "physics.optics" and ph.enabled and sel.get(ph.tag, True)]


def raytrace_step(study):
    steps = [c for c in study.children if c.kind == "study.raytrace" and c.enabled]
    if len(steps) != 1:
        raise ValueError(f"{study.label}: a ray tracing study needs exactly one enabled Ray Tracing step.")
    return steps[0]


def _component(model, study):
    step = raytrace_step(study)
    phys = optics_physics(model, step)
    if len(phys) != 1:
        raise ValueError(f"{step.label}: select exactly one Ray Optics interface "
                         f"(found {len(phys)}); add Ray Optics to a 3D component.")
    comp = phys[0].ancestor("component")
    if comp is None or space_dim(comp) != 3 or comp.get("sdim") != "3D":
        raise ValueError("Ray Optics requires a Cartesian 3D component.")
    return step, phys[0], comp


def input_signature(model, study, *, legacy=False):
    """Hash of everything a ray trace depends on (geometry, materials, Ray Optics, the step, parameters)."""
    step, ph, comp = _component(model, study)

    def record(n):
        props = dict(n.props)
        if n is step:
            props.pop("mode", None)
            props.pop("memory_reserve_mb", None)
            if props.get("memory_mode", "manual") == "manual":
                props.pop("memory_mode", None)  # match archived M4 signatures
            else:
                props.pop("memory_limit_mb", None)
            mode = props.get("spectral_mode", "legacy")
            active = {"legacy": {"wavelengths", "spectral_edges", "bandwidths"},
                      "centres": {"wavelengths", "bandwidths"}, "edges": {"spectral_edges"},
                      "mono": {"monochromatic_nm"}, "range": {"range_min_nm", "range_max_nm", "band_max_nm"}}
            # Keep the previous hash for unchanged legacy studies, including saved M3 results.
            if mode == "legacy":
                props.pop("spectral_mode", None)
            for key in set().union(*active.values()) - active[mode]:
                props.pop(key, None)
        elif n.kind in ("optics.surfsrc", "optics.regsrc") and (step.get("spectral_mode") not in ("range", "edges")
                                                               or props.get("power_kind") == "bands"):
            props.pop("power_reference", None)
        if props.get("spectral_basis") == "unknown":
            props.pop("spectral_basis", None)
        if props.get("cone_deg") == "90" or props.get("angular") not in ("Lambertian", "isotropic"):
            props.pop("cone_deg", None)
        for prop in REGISTRY[n.kind].props:
            if prop.kind == "file" and props.get(prop.key) and os.path.isfile(props[prop.key]):
                props[prop.key] = hashlib.sha256(Path(props[prop.key]).read_bytes()).hexdigest()
        selection = n.selection.to_dict() if n.selection else None
        if selection and not legacy:
            # CAD refresh caches remapping hints even on an unchanged selection. Only the
            # resolved entities, level, named selection and scope enter the transport case.
            selection.pop("sig", None)
        return (n.kind, n.tag, n.enabled, props, selection)

    mats = comp.child("materials")
    nodes = [*step.walk(), *ph.walk(), *comp.child("geometry").walk(), *(mats.walk() if mats else []),
             *model.global_defs.walk(),
             *[c for c in study.children if c.kind in ("study.sweep", "study.opticopt") and c.enabled]]
    if step.get("mesh") == "component":
        nodes += list(comp.child("mesh").walk())
    return hashlib.sha256(json.dumps([record(n) for n in nodes], sort_keys=True, default=str).encode()).hexdigest()


class _Values:
    def __init__(self, model, overrides=None):
        self.params = model.parameters(overrides)

    def number(self, text, name="value"):
        try:
            return float(units.evaluate(str(text), self.params))
        except Exception as exc:
            raise ValueError(f"{name}: cannot evaluate {text!r} ({exc}).") from None

    def vector(self, text, name="vector", size=None):
        out = [self.number(t, name) for t in str(text).replace(",", " ").split()]
        if size is not None and len(out) != size:
            raise ValueError(f"{name}: needs {size} values, got {len(out)}.")
        return out

    def spectral(self, text, name):
        raw = parse_spectral(text)
        return raw if isinstance(raw, (list, dict)) else self.number(raw, name)


def _domain_materials(comp, domains):
    """Material node per domain; a later Material overrides an earlier one (as in the Materials list)."""
    out = {}
    mats = comp.child("materials")
    for mat in (mats.children if mats else []):
        if mat.enabled and mat.kind == "material" and mat.selection is not None:
            for d in mat.selection.resolve(domains):
                out[d] = mat
    return out


def _medium_material(values, feature, mat, domain):
    if feature.get("src", "mat") == "user":
        get = feature.get
        provenance = feature.get("provenance")
        name = feature.label
        kappa = get("kappa")
    else:
        if mat is None:
            raise ValueError(f"{feature.label}: domain {domain} has no material. Assign a material with Optical "
                             "Properties, or choose User defined.")
        if not str(mat.props.get("opt_n", "")).strip():
            raise ValueError(f"{mat.label} (domain {domain}) has no optical refractive index. Enter its Optical "
                             "Properties, add an optical material from the library, or choose User defined.")
        get = lambda k: mat.props.get(f"opt_{k}", "0") or "0"  # noqa: E731
        provenance = mat.props.get("opt_provenance", "")
        name = mat.label
        kappa = ""
    props = {k: values.spectral(get(k), f"{name}: {k}") for k in OPTICAL_MATERIAL_KEYS}
    phase = feature.get("phase", "auto")
    if phase == "auto":
        g = props["g"]
        phase = "HG" if (isinstance(g, (int, float)) and g != 0) or not isinstance(g, (int, float)) else "isotropic"
    table = feature.get("phase_table").strip() if phase == "tabulated" else ""
    return Material(name=name, phase=phase, provenance=provenance, **props,
                    kappa=values.spectral(kappa, f"{name}: kappa") if str(kappa).strip() else None,
                    phase_table=json.loads(table) if table else None)


def _source_powers(values, feature, wavelengths, bandwidths, area=None, edges=None, *, clip=False):
    label = feature.label
    kind = feature.get("power_kind", "total")
    if kind == "bands":
        out = values.vector(feature.get("band_powers"), f"{label}: band powers")
        if len(out) != len(wavelengths):
            raise ValueError(f"{label}: give one band power per wavelength ({len(wavelengths)}).")
        return out, {"power_reference": "Explicit band powers"}
    if kind == "exitance" and area is None:
        raise ValueError(f"{label}: radiant exitance needs a surface source.")
    total = (values.number(feature.get("exitance"), f"{label}: exitance") * area if kind == "exitance"
             else values.number(feature.get("power"), f"{label}: power"))
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{label}: source power must be finite and positive.")
    line = str(feature.get("line_nm") or "").strip()
    mode = feature.get("spectrum_mode")
    convention = feature.get("power_reference", "full") if clip else "legacy"
    full, support = None, None
    try:
        if line or mode in ("lines", "density"):
            if line:
                wavelength = values.number(line, f"{label}: line wavelength")
                table, mode = [[wavelength, 1.0]], "lines"
                if not clip and wavelength not in wavelengths:
                    raise ValueError(f"add the {wavelength:g} nm line to the study wavelengths.")
            else:
                table = values.spectral(feature.get("spectrum"), f"{label}: spectrum")
            if clip:
                weights, full, support = window_weights(table, mode, wavelengths, edges)
            else:
                weights = band_weights(table, mode, wavelengths, edges if not line else None)
                x = np.asarray(table)[:, 0]
                support = [float(x[0]), float(x[-1])]
        else:
            if clip and convention == "full":
                raise ValueError("the sampled-at-centres spectrum has no defined full-spectrum integral. "
                                 "Choose Selected study interval power, or identify the table as density or lines.")
            weights = spectral(values.spectral(feature.get("spectrum"), f"{label}: spectrum"), wavelengths,
                               f"{label}: spectrum")
            if bandwidths is not None:
                weights = weights * np.asarray(bandwidths, float)
        retained = float(weights.sum())
        if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isfinite(retained):
            raise ValueError("relative spectrum must be finite and nonnegative.")
        if not retained and (convention != "full" or full is None):
            raise ValueError("no source power falls in the requested spectrum. Check the interval and source.")
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    fraction = min(1.0, retained / full) if full is not None else None
    launched = total * fraction if convention == "full" else total
    excluded = (total * (1.0 - fraction) if convention == "full" else
                total * (1.0 - fraction) / fraction if fraction else None)
    if excluded is not None and not np.isfinite(excluded):
        raise ValueError(f"{label}: inferred excluded power exceeds the numerical range.")
    powers = (weights / retained * launched).tolist() if retained else weights.tolist()
    return powers, {
        "power_reference": {"full": "Full source spectrum", "interval": "Selected study interval",
                            "legacy": "Original study normalization"}[convention],
        "source_range_nm": support, "retained_fraction": fraction, "specified_power_W": total,
        "excluded_power_W": excluded, "launched_power_W": launched,
    }


def evaluation_grid(values, step, mesh):
    mode = step.get("grid", "none")
    if mode == "none":
        return None
    if mode == "fit":
        lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
    else:
        lo = np.asarray(values.vector(step.get("grid_lo"), "Voxel grid lower corner", 3))
        hi = np.asarray(values.vector(step.get("grid_hi"), "Voxel grid upper corner", 3))
    if np.any(hi <= lo):
        raise ValueError("Voxel grid: the upper corner must exceed the lower corner in x, y and z.")
    if step.get("grid_by", "counts") == "pitch":
        pitch = values.vector(step.get("grid_pitch"), "Voxel pitch")
        pitch = np.asarray(pitch*3 if len(pitch) == 1 else pitch, float)
        if pitch.shape != (3,) or np.any(pitch <= 0):
            raise ValueError("Voxel pitch needs one or three positive values.")
        shape = np.ceil((hi-lo)/pitch - 1e-9).astype(int)
        return EvaluationGrid(lo.tolist(), pitch.tolist(), shape.tolist())
    counts = [int(c) for c in str(step.get("grid_counts")).split()]
    if len(counts) != 3 or min(counts) <= 0:
        raise ValueError("Voxel grid needs three positive voxel counts.")
    return EvaluationGrid(lo.tolist(), ((hi-lo)/counts).tolist(), counts)


def _finish_surface(v, f):
    """The optics.Surface of a Surface Finish feature (fractions, thin-film coating, ABg scatter)."""
    preset = f.get("finish", "mirror")
    spec = {k: v.spectral(f.get(k), f"{f.label}: {k}") for k in ("R", "specular", "diffuse", "absorption")}
    if preset in ("mirror", "diffuse"):
        r = spec["R"]
        absorbed = 1 - r if isinstance(r, float) else (
            [[w, 1 - x] for w, x in r] if isinstance(r, list) else
            {"formula": f"1 - ({r['formula']})", "range_nm": r["range_nm"]})
        surface = Surface(**{"specular" if preset == "mirror" else "diffuse": r, "absorption": absorbed})
    elif preset == "absorber":
        surface = Surface(absorption=1.0)
    else:
        surface = Surface(specular=spec["specular"], diffuse=spec["diffuse"], absorption=spec["absorption"])
    if preset == "absolute":
        surface.transmission = v.spectral(f.get("transmission"), f"{f.label}: transmission")
    if f.get("film") and preset != "absorber":
        rows = [r for r in (f.get("layers") or []) if any(str(r.get(k, "")).strip() for k in ("n", "k", "thickness"))]
        layers = []
        for i, row in enumerate(rows, 1):
            layers.append([v.spectral(row.get("n", ""), f"{f.label}: layer {i} n"),
                           v.spectral(str(row.get("k", "")).strip() or "0", f"{f.label}: layer {i} k"),
                           v.number(row.get("thickness", ""), f"{f.label}: layer {i} thickness (nm)")])
        front = str(f.get("front_domain")).strip()
        surface.coating = {"layers": layers,
                           "front_domain": int(v.number(front, f"{f.label}: front domain")) if front else None}
    scatter = f.get("scatter", "none")
    if preset != "absorber":
        for kind in ("brdf", "btdf"):
            if scatter in (kind, "both"):
                setattr(surface, kind, {k: v.number(f.get(f"{kind}_{k}"), f"{f.label}: {kind.upper()} {k}")
                                        for k in ("A", "B", "g")})
    return surface


def study_spectrum(values, step):
    """Return the wavelengths and integration intervals the optical study will actually use."""
    v = values
    mode = step.get("spectral_mode", "legacy")
    edges, bandwidths = None, None
    if mode == "range":
        edges = automatic_edges(*(v.number(step.get(k), label) for k, label in (
            ("range_min_nm", "Minimum wavelength"), ("range_max_nm", "Maximum wavelength"),
            ("band_max_nm", "Maximum band width"))))
    elif mode == "edges" or (mode == "legacy" and str(step.get("spectral_edges") or "").strip()):
        edges = np.asarray(v.vector(step.get("spectral_edges"), "Spectral edges"))
    if edges is not None:
        if len(edges) < 2 or not np.isfinite(edges).all() or edges[0] <= 0 or np.any(np.diff(edges) <= 0):
            raise ValueError("Spectral edges must be finite, positive and strictly increasing.")
        bandwidths = np.diff(edges).tolist()
        wavelengths = (edges[:-1] + np.diff(edges) / 2).tolist()
    elif mode == "mono":
        wavelengths = [v.number(step.get("monochromatic_nm"), "Monochromatic wavelength")]
    else:
        wavelengths = v.vector(step.get("wavelengths"), "Wavelength centres")
        if str(step.get("bandwidths") or "").strip():
            bandwidths = v.vector(step.get("bandwidths"), "Band widths")
    if not len(wavelengths) or not np.isfinite(wavelengths).all() or wavelengths[0] <= 0 or np.any(
            np.diff(wavelengths) <= 0):
        raise ValueError("Wavelength centres must be finite, positive and strictly increasing.")
    return wavelengths, bandwidths, edges


def case_from_physics(model, study, mesh, overrides=None):
    """Map the Ray Optics interface and Ray Tracing step of *study* onto an optical mesh."""
    step, ph, comp = _component(model, study)
    v = _Values(model, overrides)
    wavelengths, bandwidths, edges = study_spectrum(v, step)
    domains = sorted(set(mesh.domains.tolist()))
    mats = _domain_materials(comp, domains)
    media, surfaces, sources, detectors = {}, {}, [], []
    for f in ph.children:
        if not f.enabled:
            continue
        if f.kind == "optics.medium":
            for d in f.selection.resolve(domains):
                media[d] = f                               # later features override earlier ones
        elif f.kind == "optics.finish":
            labels = f.selection.resolve(sorted(set(mesh.face_labels.tolist())))
            if not labels:
                raise ValueError(f"{f.label}: select boundaries.")
            surface = _finish_surface(v, f)
            for label in labels:
                surfaces[label] = surface                  # later finishes override earlier ones
        elif f.kind in ("optics.surfsrc", "optics.regsrc", "optics.raysrc"):
            sources.append(f)
        elif f.kind == "optics.detector":
            detectors.append(f)
    missing = [d for d in domains if d not in media]
    if missing:
        raise ValueError(f"{ph.label}: domains {missing} have no Optical Medium.")
    materials = {d: _medium_material(v, media[d], mats.get(d), d) for d in domains}
    clip = step.get("spectral_mode") in ("range", "edges")
    built, power_notes = [], []
    for f in sources:
        basis = f.get("spectral_basis", "unknown")
        origin = (f.meta.get("optical_profile", {}).get("origin") or {}).get("original")
        if isinstance(origin, dict):
            from .tracepro_import import source_spectral_basis
            if source_spectral_basis(origin) == "reference_weighted":
                basis = "external_weighted"
        if basis not in ("physical", "unknown"):
            raise ValueError(f"{f.label}: response-weighted spectra are reference data, not physical radiation.")
        note = {"power_reference": "Absolute ray file powers"}
        if f.kind == "optics.surfsrc":
            labels = f.selection.resolve(sorted(set(mesh.face_labels.tolist())))
            if not labels:
                raise ValueError(f"{f.label}: select the emitting boundaries.")
            medium = str(f.get("medium")).strip()
            src = Source(name=f.label, kind="surface", boundaries=[int(x) for x in labels],
                         medium=int(v.number(medium, f"{f.label}: domain")) if medium else None,
                         angular=f.get("angular"),
                         cone_deg=v.number(f.get("cone_deg", "90"), f"{f.label}: cone half-angle")
                         if f.get("angular") in ("Lambertian", "isotropic") else 90.,
                         direction=v.vector(f.get("direction"), f"{f.label}: direction", 3))
            area = float(surface_emitters(mesh, src)[3].sum()) if f.get("power_kind") == "exitance" else None
            src.power, note = _source_powers(v, f, wavelengths, bandwidths, area, edges, clip=clip)
        elif f.kind == "optics.raysrc":
            name = str(f.get("file")).strip()
            if not name:
                raise ValueError(f"{f.label}: choose a ray file.")
            src = Source(name=f.label, kind="rays", file=name, unit=v.number(f.get("unit"), f"{f.label}: unit"),
                         scale=v.number(f.get("scale"), f"{f.label}: power scale"), power=[])
        else:
            powers, note = _source_powers(v, f, wavelengths, bandwidths, edges=edges, clip=clip)
            src = Source(name=f.label, angular=f.get("angular"), power=powers,
                         **{k: v.vector(f.get(k), f"{f.label}: {k}", 3)
                            for k in ("position", "direction", "edge_u", "edge_v", "edge_w")})
        built.append(src)
        power_notes.append(dict(note, spectral_basis=basis))
    mode = step.get("mode", "production")
    packets, batches, histories = int(step.get("packets")), int(step.get("batches")), int(step.get("histories"))
    if mode == "preview":
        packets, batches, histories = 2000, 4, 100
    manual = step.get("memory_mode", "manual") == "manual"
    reserve = 0 if manual else int(step.get("memory_reserve_mb", DEFAULT_RESERVE_MIB))
    budget = (memory_budget(manual_mib=int(step.get("memory_limit_mb"))) if manual
              else memory_budget(reserve_mib=reserve))
    if budget.limit_mib == 0:
        raise ValueError(f"No automatic optical memory budget remains after reserving {budget.reserve_mib} MiB "
                         f"({budget.limiting_source}). Free memory or review the study's memory reserve.")
    settings = Settings(packets=packets, batches=batches, seed=int(step.get("seed")), threads=int(step.get("threads")),
                        max_events=int(step.get("max_events")), histories=min(histories, packets),
                        memory_limit_mb=budget.limit_mib,
                        outside_index=v.number(ph.get("outside_index"), "Exterior refractive index"),
                        ambient=ph.get("exterior", "void") == "ambient",
                        path_depth=max(0, min(256, int(step.get("path_depth", 0)))))
    case = Case(mesh, materials, built, wavelengths, surfaces, settings,
                evaluation_grid=evaluation_grid(v, step, mesh), bandwidths_nm=bandwidths)
    detector_notes = []
    for detector in detectors:
        label = detector.label
        boundaries = detector.selection.resolve(sorted(set(mesh.face_labels.tolist())))
        if not boundaries:
            raise ValueError(f"{label}: select detector boundaries present in the optical mesh.")
        measurement = detector.get("measurement", "escaped")
        axis = v.vector(detector.get("axis"), f"{label}: axis", 3)
        if measurement in ("forward", "backward", "net") and not np.linalg.norm(axis):
            raise ValueError(f"{label}: directional detector needs a nonzero reference axis.")
        response = spectral(v.spectral(detector.get("response"), f"{label}: response"), wavelengths,
                            f"{label}: response")
        if np.any(response < 0):
            raise ValueError(f"{label}: detector response must be nonnegative.")
        detector_notes.append(dict(label=label, tag=detector.tag, boundaries=boundaries,
                                   measurement=measurement, axis=axis, response=response.tolist()))
    case.metadata.update(memory_budget=dict(budget.metadata(), minimum_reserve_mib=reserve),
        spectral_edges_nm=edges.tolist() if edges is not None else None,
        allow_dark_bands=clip, spectral_mode=step.get("spectral_mode", "legacy"),
        preview=mode == "preview", study=study.tag, physics=ph.tag, component=comp.tag,
        detectors=detector_notes,
        sources=[{**note, "label": s.name, "power_W": list(map(float, p)), "kind": s.kind,
                  "launched_power_W": float(sum(p))}
                 for s, p, note in zip(built, case.band_powers(), power_notes)],
        spectral_weighting="physical" if built and all(n["spectral_basis"] == "physical" for n in power_notes) else "unknown",
        parameters={k: float(x) for k, x in (overrides or {}).items()},
        domain_media={str(d): m.name for d, m in materials.items()})
    case.validate()
    return case


def optical_mesh(model, study, progress=None, overrides=None):
    """An independent linear tetrahedral mesh of the component's CAD (the model itself is never modified)."""
    from .meshing import build_mesh
    snapshot = Model.from_dict(model.to_dict())
    step, _ph, comp = _component(snapshot, snapshot.by_tag(study.tag))
    snapshot.set_active(comp)
    mesh_node = comp.child("mesh")
    if step.get("mesh", "preset") == "preset":
        preset = int(step.get("mesh_size"))
        if not 1 <= preset <= 9:
            raise ValueError("Optical element size must be between 1 and 9.")
        mesh_node.props.update(size=str(preset), mesher="gmsh", sequence="physics")
        mesh_node.children.clear()
    mesh_node.props["order"] = "1"
    prepared = build_mesh(snapshot, overrides or None, progress=progress)
    return OpticalMesh.from_studio(prepared), prepared


def configuration(model, study, progress=None, overrides=None, mesh=None):
    """The optics.Case of *study* (with parameter *overrides*); *mesh* = (OpticalMesh, MeshResult) to reuse."""
    signature = input_signature(model, study)
    mesh, prepared = mesh or optical_mesh(model, study, progress, overrides)
    case = case_from_physics(model, study, mesh, overrides)
    case.metadata.update(input_signature=signature, geometry_units=prepared.unit)
    return case


def _geometry_parameters(model, study):
    """Global parameters the optical mesh may depend on: referenced by geometry or mesh nodes, directly or through
    the definitions of referenced parameters."""
    _step, _ph, comp = _component(model, study)
    text = json.dumps([n.props for n in (*comp.child("geometry").walk(), *comp.child("mesh").walk())], default=str)
    rows = dict(model.parameter_rows())
    refers = lambda name, txt: re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", txt) is not None  # noqa: E731
    used = {name for name in rows if refers(name, text)}
    pending = list(used)
    while pending:
        expr = str(rows[pending.pop()])
        for name in rows:
            if name not in used and refers(name, expr):
                used.add(name)
                pending.append(name)
    return used


# =========================================================================== study runner and results
def result_folder(workdir, study_tag, run_id="") -> Path:
    root = Path(workdir) / study_tag / "optical"
    if not run_id and (root / "current.json").exists():
        run_id = json.loads((root / "current.json").read_text())["run_id"]
    if not run_id:
        return root                       # pre-run-identity projects
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Invalid optical run identifier.")
    return root / "runs" / run_id


class OpticalStudy:
    """The Ray Tracing backend behind StudyRunner (GUI Compute, headless runs, batch jobs)."""

    def __init__(self, runner):
        self.r = runner

    def run(self) -> list[str]:
        from .builder import study_step_conflict

        r, study = self.r, self.r.study
        if reason := study_step_conflict(study):
            raise RuntimeError(f"{study.label}: {reason}")
        sweep = next((c for c in study.children if c.kind == "study.sweep" and c.enabled), None)
        opt = next((c for c in study.children if c.kind == "study.opticopt" and c.enabled), None)
        if sweep is not None and opt is not None:
            raise RuntimeError(f"{study.label}: disable either the Parametric Sweep or the Optical Optimization.")
        root = Path(r.workdir) / study.tag / "optical"
        root.mkdir(parents=True, exist_ok=True)
        preview = raytrace_step(study).get("mode") == "preview"
        run_id = uuid.uuid4().hex
        destination = root / "runs" / run_id
        destination.parent.mkdir(exist_ok=True)
        staging_root = Path(r.workdir) / "_optical_staging"
        staging_root.mkdir(exist_ok=True)
        # The root manifest lets project archives include the pointer and legacy result, if any.
        if not (root / "meta.json").exists():
            (root / "meta.json").write_text(json.dumps({"kind": "optical"}))
        with tempfile.TemporaryDirectory(dir=staging_root) as staging:
            folder = Path(staging) / "result"
            folder.mkdir()
            try:
                self._run_into(folder, None if preview else sweep, None if preview else opt, run_id)
                meta = json.loads((folder / "meta.json").read_text())
                if meta["cancelled"]:
                    state = "partial"
                elif preview:
                    state = "preview"
                else:
                    state = "production"
                meta.update(run_id=run_id, state=state)
                (folder / "meta.json").write_text(json.dumps(meta))
                os.replace(folder, destination)
            except Exception as exc:
                # Failed or pre-batch cancelled runs have diagnostic metadata and no field.
                if not destination.exists():
                    destination.mkdir()
                    (destination / "meta.json").write_text(json.dumps({
                        "kind": "optical", "run_id": run_id, "study": study.tag,
                        "state": "cancelled" if r._stop.is_set() else "failed", "error": str(exc),
                    }))
                raise
            if state == "production":
                pointer = Path(staging) / "current.json"
                pointer.write_text(json.dumps({"run_id": run_id}))
                os.replace(pointer, root / "current.json")
        return [str(destination)]

    def _run_into(self, folder, sweep, opt, run_id):
        r, study = self.r, self.r.study
        if opt is not None:
            return self._optimize(opt, folder, run_id)
        if sweep is None or not sweep.get("pname", "").strip():
            r.emit("progress", (0.01, "Meshing optical geometry"))
            result = self._trace(configuration(r.model, study), (0.05, 1.0), run_id)
            self._store(result, folder)
            return [str(folder)]
        combos = study_sweep_cases(r.model, study)
        geometric = _geometry_parameters(r.model, study)
        mesh, cases = None, []
        for i, overrides in enumerate(combos):
            span = (i / len(combos), (i + 1) / len(combos))
            label = ", ".join(f"{k}={x:g}" for k, x in overrides.items())
            r.emit("progress", (span[0], f"Sweep case {i+1}/{len(combos)}: {label}"))
            if mesh is None or geometric & set(overrides):
                mesh = optical_mesh(r.model, study, overrides=overrides)
            case = configuration(r.model, study, overrides=overrides, mesh=mesh)
            r.emit("message", f"{study.label}: sweep case {i+1}/{len(combos)} ({label})")
            result = self._trace(case, span, run_id, case_index=i + 1)
            sub = folder / f"sweep_{i+1:03d}"
            sub.mkdir()
            result.save(sub / "result.npz")
            cases.append(_case_summary(result, overrides, sub.name))
            (folder / "sweep.json").write_text(json.dumps({"parameters": list(overrides), "cases": cases}, indent=1))
            if result.metadata.get("cancelled"):
                break
        self._store(result, folder)
        return [str(folder)]

    def _trace(self, case, span, run_id, quiet=False, case_index=0):
        r, study = self.r, self.r.study
        est = case.estimate_resources()
        if not quiet:
            r.emit("message", f"{study.label}: optical mesh {case.mesh.n_cells} tetrahedra, {len(case.mesh.faces)} "
                              f"faces; {est['launched_packets']} rays, ≈{est['working_memory_bytes']/2**20:.0f} MiB"
                              f" of {case.settings.memory_limit_mb} MiB ({case.metadata['memory_budget']['mode']})"
                              + (" (PREVIEW)" if case.metadata.get("preview") else ""))
        a, b = span
        def preparing(message):
            r.emit("progress", (a, message))
            r.emit("message", message)

        try:
            result = solve(case, cancel=r._stop.is_set, preparation=preparing, progress=lambda n, total: r.emit(
                "progress", (a + (b - a) * n / total, f"Ray tracing: {n}/{total} batches")))
        except InterruptedError as exc:
            from .study_runner import StudyCancelled
            raise StudyCancelled() from exc
        if not case.metadata.get("preview") and not result.metadata.get("cancelled"):
            if not result.diagnostics()["transport_resolved"]:
                raise ValueError("Ray tracing left unresolved power. Increase the event limit or inspect the geometry.")
        result.metadata.update(run_id=run_id, case_index=case_index)
        result.metadata["input_signature"] = case.metadata["input_signature"]
        if not quiet:
            energy = result.energy_balance()
            r.emit("message", f"{study.label}: ray tracing {result.metadata['seconds']:.2f} s; emitted "
                              f"{energy['emitted_W']:.6g} W, escaped {energy['escaped_W']:.6g} W, absorbed "
                              f"{energy['volume_absorbed_W'] + energy['surface_absorbed_W']:.6g} W, closure "
                              f"{energy['closure_W']:.2e} W")
        return result

    def _store(self, result, folder):
        r, study = self.r, self.r.study
        result.save(folder / "result.npz.part")
        os.replace(folder / "result.npz.part", folder / "result.npz")
        (folder / "meta.json").write_text(json.dumps({"kind": "optical", "study": study.tag,
                                                      "input_signature": result.metadata["input_signature"],
                                                      "cancelled": bool(result.metadata.get("cancelled"))}))
        if result.metadata.get("cancelled"):
            r.emit("warning", f"{study.label}: stopped by the user; the stored result is PARTIAL.")

    def _optimize(self, node, folder, run_id):
        from .bounded_search import Cancelled, minimise
        r, study, model = self.r, self.r.study, self.r.model
        problem = optimization_problem(model, study, node)
        names, lower, upper = problem["names"], problem["lower"], problem["upper"]
        geometric = _geometry_parameters(model, study) & set(names)
        mesh = None if geometric else optical_mesh(model, study)
        history = []
        budget = problem["max_evals"]

        def overrides(x):
            return {n: float(lo + (hi - lo) * xi) for n, lo, hi, xi in zip(names, lower, upper, x)}

        def objective(x):
            ov = overrides(x)
            r.emit("progress", (0.9 * len(history) / budget, f"Optimization evaluation {len(history)+1}/{budget}: "
                                + ", ".join(f"{k}={v:.6g}" for k, v in ov.items())))
            case = configuration(model, study, overrides=ov, mesh=mesh)
            st = case.settings
            st.packets, st.batches, st.histories, st.path_depth = max(4, problem["packets"] // 4 * 4), 4, 0, 0
            case.evaluation_grid = None
            result = self._trace(case, (0.9 * len(history) / budget, 0.9 * (len(history) + 1) / budget), run_id, quiet=True)
            if result.metadata.get("cancelled"):
                raise Cancelled
            result.require_resolved()
            power, error = _detector_power(result, _objective_detector(case, problem))
            value = problem["objective"](power)
            history.append({"parameters": ov, "power_W": power, "standard_error_W": error, "objective": value})
            (folder / "optimization.json").write_text(json.dumps(
                {"parameters": names, "lower": lower, "upper": upper, "detector": problem["detector"]["label"],
                 "goal": problem["goal"], "target_W": problem["target"], "history": history}, indent=1))
            return value
        x0 = [(problem["start"][n] - lo) / (hi - lo) for n, lo, hi in zip(names, lower, upper)]
        try:
            best, _value, converged = minimise(objective, x0, problem["xtol"], budget)
        except Cancelled:
            raise RuntimeError(f"{study.label}: optimization stopped by the user after {len(history)} evaluations; "
                               "their history is in optimization.json, no optimum was traced.") from None
        bestrow = min(history, key=lambda h: h["objective"])
        ov = overrides(best)
        r.emit("message", f"{study.label}: optimum after {len(history)} evaluations"
                          f"{'' if converged else ' (budget reached, not converged)'}: "
                          + ", ".join(f"{k}={v:.6g}" for k, v in ov.items())
                          + f"; {problem['detector']['label']} {bestrow['power_W']:.6g} W")
        r.emit("progress", (0.9, "Tracing the optimum"))
        case = configuration(model, study, overrides=ov, mesh=mesh)
        result = self._trace(case, (0.9, 1.0), run_id)
        power, error = _detector_power(result, _objective_detector(case, problem))
        report = json.loads((folder / "optimization.json").read_text())
        report.update(optimum={"parameters": ov, "power_W": power, "standard_error_W": error,
                               "packets": case.settings.packets * len(case.wavelengths_nm)},
                      converged=bool(converged), evaluations=len(history))
        (folder / "optimization.json").write_text(json.dumps(report, indent=1))
        self._store(result, folder)
        return [str(folder)]


def study_sweep_cases(model, study):
    from .builder import study_sweep
    from .study_runner import sweep_combinations
    return sweep_combinations(model, study_sweep(study))


def _detector_power(result, detector):
    res = result.detector(detector["boundaries"], detector["response"], measurement=detector["measurement"],
                          axis=detector["axis"])
    return res["power"], res["standard_error"]


def _objective_detector(case, problem):
    return next(d for d in case.metadata["detectors"] if d["tag"] == problem["detector"]["tag"])


def _case_summary(result, overrides, folder):
    meta = result.metadata.get("case", {}).get("metadata", {})
    detectors = {}
    for d in meta.get("detectors", []):
        power, error = _detector_power(result, d)
        detectors[d["label"]] = {"power_W": power, "standard_error_W": error}
    return {"parameters": overrides, "folder": folder, "energy": result.energy_balance(), "detectors": detectors,
            "cancelled": bool(result.metadata.get("cancelled"))}


def optimization_problem(model, study, node):
    """Validated parameters, bounds, objective detector and method settings of an Optical Optimization node."""
    v = _Values(model)
    known = dict(model.parameter_rows())
    names, lower, upper = [], [], []
    for row in node.get("params") or []:
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        if name not in known:
            raise ValueError(f"{node.label}: '{name}' is not a global parameter.")
        lo, hi = v.number(row.get("lower"), f"{name}: lower bound"), v.number(row.get("upper"), f"{name}: upper bound")
        if not hi > lo:
            raise ValueError(f"{node.label}: the upper bound of '{name}' must exceed the lower bound.")
        names.append(name)
        lower.append(lo)
        upper.append(hi)
    if not names:
        raise ValueError(f"{node.label}: add at least one parameter with bounds.")
    if len(set(names)) != len(names):
        raise ValueError(f"{node.label}: a parameter is listed twice.")
    _step, ph, _comp = _component(model, study)
    key = str(node.get("detector")).strip()
    feats = [f for f in ph.children if f.kind == "optics.detector" and f.enabled and key in (f.label, f.tag)]
    if len(feats) != 1:
        raise ValueError(f"{node.label}: the objective must name exactly one enabled Detector of {ph.label} "
                         f"(by label or tag); {key!r} matches {len(feats)}.")
    goal = node.get("goal", "maximize")
    target = v.number(node.get("target"), "Target power") if goal == "target" else None
    objective = {"maximize": lambda p: -p, "minimize": lambda p: p,
                 "target": lambda p: (p - target) ** 2}[goal]
    max_evals, packets = int(node.get("max_evals")), int(node.get("eval_packets"))
    xtol = v.number(node.get("xtol"), "Parameter tolerance")
    if max_evals < 2 or packets < 100 or not 0 < xtol < 1:
        raise ValueError(f"{node.label}: need at least 2 evaluations, 100 rays per evaluation and a tolerance "
                         "between 0 and 1.")
    start = model.parameters()
    start = {n: min(max(float(start[n]), lo), hi) for n, lo, hi in zip(names, lower, upper)}
    detector = feats[0]
    return {"names": names, "lower": lower, "upper": upper, "start": start, "goal": goal, "target": target,
            "objective": objective, "max_evals": max_evals, "packets": packets, "xtol": xtol,
            "detector": {"label": detector.label, "tag": detector.tag}}


def result_path(workdir, study, case=0, run_id=""):
    folder = result_folder(workdir, study.tag, run_id)
    return (folder / f"sweep_{int(case):03d}" if case else folder) / "result.npz"


def load_result(model, workdir, study, check=True, case=0, run_id="") -> OpticalResult:
    """The stored ray trace of *study*: the last sweep case (or the traced optimum) unless *case* >= 1 picks a
    sweep case."""
    path = result_path(workdir, study, case, run_id)
    if case and not path.is_file():
        raise ValueError(f"{study.label} has no parametric sweep case {case}.")
    if not path.is_file():
        raise ValueError(f"{study.label} has no ray tracing result; compute it first.")
    return _load_result_path(model, study, path, check)


def _load_result_path(model, study, path, check=True):
    result = OpticalResult.load(path)
    result.validate_physical()
    # M1/M2 archives included the remapping hints. Accept their original digest too.
    stored = result.metadata.get("input_signature")
    if check and stored != input_signature(model, study) and stored != input_signature(model, study, legacy=True):
        raise ValueError(f"The Ray Optics model of {study.label} changed after it was traced; compute it again.")
    return result


def sweep_table(workdir, study, run_id=""):
    """(headers, rows) of a parametric sweep or optimization of *study*; None when it has neither."""
    folder = result_folder(workdir, study.tag, run_id)
    if (folder / "sweep.json").is_file():
        data = json.loads((folder / "sweep.json").read_text())
        names = data["parameters"]
        dets = list(dict.fromkeys(k for c in data["cases"] for k in c["detectors"]))
        headers = ["Case", *names, "Escaped (W)", "Absorbed (W)", *[f"{d} (W)" for d in dets],
                   *[f"{d} ± (W)" for d in dets]]
        rows = []
        for i, c in enumerate(data["cases"], 1):
            e = c["energy"]
            rows.append([i, *[c["parameters"][n] for n in names], e["escaped_W"],
                         e["volume_absorbed_W"] + e["surface_absorbed_W"],
                         *[c["detectors"].get(d, {}).get("power_W") for d in dets],
                         *[c["detectors"].get(d, {}).get("standard_error_W") for d in dets]])
        return "Parametric sweep", headers, rows
    if (folder / "optimization.json").is_file():
        data = json.loads((folder / "optimization.json").read_text())
        names = data["parameters"]
        headers = ["Evaluation", *names, f"{data['detector']} (W)", "± (W)", "Objective"]
        rows = [[i, *[h["parameters"][n] for n in names], h["power_W"], h["standard_error_W"], h["objective"]]
                for i, h in enumerate(data["history"], 1)]
        if "optimum" in data:
            o = data["optimum"]
            rows.append([f"Optimum ({o['packets']} rays{'' if data.get('converged') else ', not converged'})",
                         *[o["parameters"][n] for n in names], o["power_W"], o["standard_error_W"], ""])
        return f"Optimization ({data['goal']})", headers, rows
    return None


def path_rows(model, result, top=25):
    """(headers, rows) of the path sort: distinct event sequences ranked by the power they deliver at their end.
    Boundaries are named after the Ray Optics features that select them, domains after their optical medium."""
    labels, domains = {}, {}
    meta = result.metadata.get("case", {}).get("metadata", {})
    ph = model.by_tag(meta.get("physics", "")) if model is not None else None
    if ph is not None:
        present = sorted(set(result.mesh.face_labels.tolist()))
        names = {}
        for f in ph.children:
            if f.enabled and f.selection is not None and f.kind in ("optics.finish", "optics.surfsrc",
                                                                    "optics.detector"):
                for b in f.selection.resolve(present):
                    names.setdefault(int(b), []).append(f.label)
        labels = {b: f"boundary {b} ({', '.join(n)})" for b, n in names.items()}
    for d, mat in (meta.get("domain_media") or {}).items():
        domains[int(d)] = f"domain {d} ({mat})"
    ranked = result.paths(top=top, labels=labels, domains=domains)
    headers = ["Rank", "Power (W)", "± (W)", "Fraction of emitted", "Rays", "Events", "Ends", "Path"]
    rows = [[p["rank"], p["power_W"], p["standard_error_W"], p["fraction_of_emitted"], p["rays"], p["events"],
             p["ends"], p["path"]] for p in ranked]
    return headers, rows


def dataset_study(model, dset):
    return model.by_tag(dset.get("study")) if dset is not None else None


def production_runs(workdir, study):
    """Stored production run manifests in newest-first order."""
    root = Path(workdir) / study.tag / "optical" / "runs"
    runs = []
    for path in sorted(root.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("state") == "production" and (path.parent / "result.npz").is_file():
            runs.append((path.parent.name, path.stat().st_mtime))
    return runs


def dataset_location(model, workdir, dataset):
    """Resolve production paths without loading quantitative arrays."""
    study = dataset_study(model, dataset)
    if study is None:
        raise ValueError("The Ray Tracing dataset names no study.")
    case = int(dataset.get("sweep_case") or 0)
    run_id = dataset.get("run_id") or ""
    root = result_folder(workdir, study.tag, run_id)
    path = (root / f"sweep_{case:03d}" if case else root) / "result.npz"
    if not path.is_file():
        raise ValueError(f"{study.label}: the selected optical result or parameter case is unavailable.")
    manifest = root / "meta.json"
    state = json.loads(manifest.read_text(encoding="utf-8")).get("state") if manifest.is_file() else None
    if state != "production" and (state is not None or run_id):
        raise ValueError(f"{dataset.label}: select a verified production optical run.")
    return study, run_id, case, path


def resolve_dataset(model, workdir, dataset):
    study, run_id, case, path = dataset_location(model, workdir, dataset)
    # Latest follows the current inputs. A pinned run describes historical inputs.
    result = _load_result_path(model, study, path, check=not run_id)
    if run_id and result.metadata.get("run_id") != run_id:
        raise ValueError("Archived optical run identity does not match the selected dataset.")
    if case and result.metadata.get("case_index", None if run_id else case) != case:
        raise ValueError("Archived optical sweep case does not match the selected dataset.")
    return result, path


def ensure_results(model, study):
    """Dataset, default Optical Plot (fluence slice), surface map, rays and Optical Report of *study*."""
    dsets = model.results.child("results.datasets")
    ds = next((d for d in dsets.children if d.kind == "dset.optical" and d.get("study") == study.tag), None)
    made = []
    if ds is None:
        ds = model.create("dset.optical", dsets, tag=model.new_tag("dset"))
        ds.props["study"] = study.tag
        ds.label = f"{study.label}/Ray Tracing {ds.tag[4:]}"
    existing = {(n.kind, n.get("data"), n.get("view", "")) for n in model.results.children}
    for kind, view, label in (("raytrace.plot", "slice", "Fluence Rate"), ("raytrace.plot", "surface", "Surface Irradiance"),
                              ("raytrace.plot", "rays", "Ray Paths"), ("raytrace.report", "", "Optical Report")):
        if (kind, ds.tag, view) in existing:
            continue
        n = model.create(kind, model.results, tag=model.new_tag("opg" if kind == "raytrace.plot" else "orep"))
        n.props["data"] = ds.tag
        if view:
            n.props["view"] = view
        n.label = f"{label} ({study.tag})"
        made.append(n)
    return ds, made


def source_power_rows(source):
    """Same source accounting for setup, resource estimation and result reports."""
    yield "power per band (W)", " ".join(f"{p:.6g}" for p in source["power_W"])
    for key, label in (("power_reference", "power convention"), ("spectral_basis", "spectral provenance"), ("source_range_nm", "full range (nm)"),
                       ("retained_fraction", "retained fraction"), ("specified_power_W", "specified power (W)"),
                       ("excluded_power_W", "excluded power (W)"), ("launched_power_W", "launched power (W)")):
        if key in source:
            value = source[key]
            yield label, ("—" if value is None else " – ".join(f"{x:g}" for x in value)
                          if isinstance(value, list) else value)


def report_rows(model, result):
    """Energy balance, diagnostics, sources and detectors of a ray tracing result as (quantity, value) rows."""
    rows = []
    if result.metadata.get("run_id"):
        rows.extend([["Optical run", result.metadata["run_id"]],
                     ["Parameter case", result.metadata.get("case_index", 0)]])
    if result.metadata.get("case", {}).get("metadata", {}).get("preview"):
        rows.append(["Status", "PREVIEW — not converged"])
    if result.metadata.get("cancelled"):
        rows.append(["Status", "PARTIAL — stopped by the user"])
    rows += [[k, v] for k, v in result.energy_balance().items() if k != "standard_error_W"]
    rows += [[k, v] for k, v in result.diagnostics().items() if k not in ("energy", "events")]
    meta = result.metadata.get("case", {}).get("metadata", {})
    if meta.get("spectral_edges_nm"):
        edges = meta["spectral_edges_nm"]
        rows.extend([["Selected study interval (nm)", f"{edges[0]:g} – {edges[-1]:g}"],
                     ["spectral_edges_nm", " ".join(f"{edge:g}" for edge in edges)]])
    rows.append(["spectral_wavelengths_nm", " ".join(f"{x:g}" for x in result.wavelengths_nm)])
    for s in meta.get("sources", []):
        rows.extend([[f"Source {s['label']}: {label}", value] for label, value in source_power_rows(s)])
    for d in meta.get("detectors", []):
        res = result.detector(d["boundaries"], d["response"], measurement=d["measurement"], axis=d["axis"])
        rows.extend([f"Detector {d['label']}: {k}", val] for k, val in res.items())
    return rows


def convert_legacy(model, node, comp=None):
    """Create a Ray Optics interface and Ray Tracing study equivalent to a Results > Optical Transport node."""
    from .builder import add_physics, add_study
    comp = comp or model.by_tag(node.get("component"))
    if comp is None or comp.kind != "component":
        raise ValueError("The Optical Transport node does not name an existing component.")
    with model.scoped(comp):
        if any(c.kind == "physics.optics" for c in comp.children):
            raise ValueError("This component already has Ray Optics. Convert on a copy without an existing interface.")
        ph = add_physics(model, "optics", comp)
    ph.props["outside_index"] = node.get("outside_index")
    for child in node.children:
        if child.kind == "optical.material":
            f = model.create("optics.medium", ph, label=child.label)
            f.props.update(src="user", phase=child.get("phase"), phase_table=child.get("phase_table"),
                           provenance=child.get("provenance"),
                           **{k: child.get(k) for k in ("n", "absorption", "scattering", "g", "kappa")})
            f.selection = Selection.from_dict(child.selection.to_dict())
        elif child.kind == "optical.source":
            f = model.create("optics.regsrc", ph, label=child.label)
            powers = child.get("power").split()
            f.props.update(power_kind="bands", band_powers=" ".join(powers), angular=child.get("angular"),
                           **{k: child.get(k) for k in ("position", "direction", "edge_u", "edge_v", "edge_w")})
        elif child.kind == "optical.surface":
            f = model.create("optics.finish", ph, label=child.label)
            f.props.update(finish="coating", **{k: child.get(k) for k in ("specular", "diffuse", "absorption")})
            f.selection = Selection.from_dict(child.selection.to_dict())
        elif child.kind == "optical.detector":
            f = model.create("optics.detector", ph, label=child.label)
            f.props.update(measurement="escaped" if child.get("escaped") else "incident",
                           response=child.get("response").strip() or "1")
            f.selection = Selection.from_dict(child.selection.to_dict())
        else:
            continue
        f.enabled = child.enabled
    st = add_study(model, "raytrace", label=f"{node.label} (Ray Tracing)")
    step = raytrace_step(st)
    step.props.update(memory_mode="manual", mesh_size=node.get("mesh_size"), wavelengths=node.get("wavelengths"),
                      bandwidths=node.get("bandwidths"),
                      **{k: node.get(k) for k in ("packets", "batches", "threads", "seed", "max_events",
                                                  "histories", "memory_limit_mb")})
    shape = str(node.get("grid_shape")).split()
    if shape:
        step.props.update(grid="fit", grid_by="counts", grid_counts=" ".join(shape))
    return ph, st
