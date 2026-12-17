"""Steady, incoherent, unpolarised 3D radiative transport, independent of Qt and CFD.

Powers are W, coordinates m, wavelengths nm and coefficients 1/m. Fluence rate
is a tetrahedron average of integral(P ds)/volume, not surface irradiance.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import optical_native, optical_surfaces

CAPABILITIES = {
    "backend": "elmerstudio-cpu-tracklength-v2",
    "geometry": "conforming linear tetrahedra, SI; optional homogeneous ambient exterior with ray re-entry "
                "(several disjoint objects), or explicit air domains",
    "transport": ["steady", "3D", "unpolarised", "continuous absorption", "multiple scattering",
                  "Snell", "Fresnel", "TIR", "specular", "Lambertian", "surface absorption",
                  "thin-film coatings (transfer matrix, s/p averaged)", "ABg BRDF/BTDF scatter",
                  "ray-file sources", "ambient exterior", "path sorting"],
    "phase_functions": ["isotropic", "HG", "Rayleigh", "tabulated"],
    "fields": ["cell-average scalar fluence rate", "band power fluence rate", "absorbed power density",
               "radiation flux vector", "independent-batch standard error"],
    "parallel": "OpenMP CPU, independent fixed batch streams, thread-count reproducible",
    "unsupported": ["GPU", "polarisation state tracking (Stokes/Jones)", "coherence beyond thin-film stacks",
                    "GRIN", "fluorescence", "moving geometry", "photon time of flight",
                    "complex-index bulk Fresnel", "measured tabulated BSDF", "importance sampling / ray splitting"],
}
ENERGY_COLUMNS = ("emitted_W", "escaped_W", "volume_absorbed_W", "surface_absorbed_W",
                  "event_limited_W", "numerically_lost_W")


def _finite(value, name, minimum=None):
    a = np.asarray(value, float)
    if not np.isfinite(a).all() or (minimum is not None and np.any(a < minimum)):
        raise ValueError(f"{name} must be finite" + (f" and >= {minimum}." if minimum is not None else "."))
    return a


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


_FORMULA_FUNCTIONS = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log, "log10": np.log10, "abs": np.abs}


def evaluate_formula(expression, wavelengths_nm):
    """Evaluate a dispersion formula in lambda_um / lambda_nm with a whitelisted syntax tree (no eval of names)."""
    import ast
    import operator
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow}
    w = np.asarray(wavelengths_nm, float)
    names = {"lambda_um": w / 1000, "lambda_nm": w, "pi": np.pi, "e": np.e}

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORMULA_FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            return _FORMULA_FUNCTIONS[node.func.id](walk(node.args[0]))
        raise ValueError(f"Unsupported formula syntax: {ast.dump(node)[:60]}. Use lambda_um, lambda_nm, numbers, "
                         "+ - * / **, sqrt, exp, log, log10, abs.")
    try:
        tree = ast.parse(str(expression), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Formula syntax error: {exc.msg}") from None
    with np.errstate(all="raise"):
        try:
            value = walk(tree)
        except FloatingPointError:
            raise ValueError("Formula is not finite at a requested wavelength.") from None
    return np.broadcast_to(np.asarray(value, float), w.shape).copy()


def spectral(value, wavelengths, name):
    """Constant, [[wavelength_nm, value], ...] (linear interpolation) or
    {"formula": expression in lambda_um/lambda_nm, "range_nm": [low, high]}; never extrapolated."""
    if isinstance(value, dict):
        if "formula" not in value or "range_nm" not in value:
            raise ValueError(f"{name}: a formula needs 'formula' and its validity 'range_nm'.")
        low, high = _finite(value["range_nm"], f"{name} formula range")
        if min(wavelengths) < low or max(wavelengths) > high:
            raise ValueError(f"{name}: study wavelengths {min(wavelengths):g}–{max(wavelengths):g} nm exceed "
                             f"formula validity {low:g}–{high:g} nm. Adjust the study or supply a supported property. "
                             "extrapolation is not permitted.")
        out = evaluate_formula(value["formula"], wavelengths)
        if not np.isfinite(out).all():
            raise ValueError(f"{name}: formula is not finite at a requested wavelength.")
        return out
    a = _finite(value, name)
    if a.ndim == 0:
        return np.full(len(wavelengths), float(a))
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or np.any(a[:, 0] <= 0) or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(f"{name}: use a constant or strictly increasing [wavelength_nm, value] pairs.")
    if min(wavelengths) < a[0, 0] or max(wavelengths) > a[-1, 0]:
        raise ValueError(f"{name}: study wavelengths {min(wavelengths):g}–{max(wavelengths):g} nm outside "
                         f"tabulated range {a[0, 0]:g}–{a[-1, 0]:g} nm. Adjust the study or supply a supported "
                         "property. Wavelength extrapolation is not permitted.")
    return np.interp(wavelengths, a[:, 0], a[:, 1])


@dataclass
class Material:
    """Measured/synthetic properties. kappa and explicit absorption are mutually exclusive."""
    name: str = "Unspecified"
    n: object = 1.0
    absorption: object = 0.0
    scattering: object = 0.0
    g: object = 0.0
    phase: str = "isotropic"
    kappa: object | None = None
    provenance: str = "User supplied; not a built-in material claim"
    phase_table: list | None = None

    def coefficients(self, wavelengths):
        if self.phase not in CAPABILITIES["phase_functions"]:
            raise ValueError(f"Unsupported phase function: {self.phase}")
        n, mua, mus, g = [spectral(v, wavelengths, k) for k, v in
                          (("n", self.n), ("absorption", self.absorption),
                           ("scattering", self.scattering), ("g", self.g))]
        if self.kappa is not None:
            if np.any(mua != 0):
                raise ValueError("Specify absorption OR kappa, not both.")
            mua = 4 * np.pi * spectral(self.kappa, wavelengths, "kappa") / (np.asarray(wavelengths) * 1e-9)
        if not np.isfinite([n, mua, mus, g]).all():
            raise ValueError("Optical material coefficients must be finite.")
        if np.any(n <= 0) or np.any(mua < 0) or np.any(mus < 0) or np.any(np.abs(g) >= 1):
            raise ValueError("Require n>0, absorption/scattering>=0 and -1<g<1.")
        if self.phase != "HG" and np.any(g != 0):
            raise ValueError("Anisotropy g is only applicable to the HG phase function.")
        return np.column_stack((n, mua, mus, g, np.full(len(n), CAPABILITIES["phase_functions"].index(self.phase)),
                                np.zeros((len(n), 2))))

    def phase_distribution(self):
        """Input [cos(theta), phase per steradian]; piecewise-linear solid-angle density."""
        if self.phase != "tabulated":
            if self.phase_table is not None:
                raise ValueError("A phase table requires the tabulated phase model.")
            return np.empty((0, 3))
        table = _finite(self.phase_table, "phase table")
        if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or
                table[0, 0] != -1 or table[-1, 0] != 1 or np.any(np.diff(table[:, 0]) <= 0)
                or np.any(table[:, 1] < 0)):
            raise ValueError("Phase table needs increasing cosines from -1 to 1 and nonnegative density per sr.")
        marginal = 2*np.pi*table[:, 1]
        cdf = np.r_[0, np.cumsum(np.diff(table[:, 0])*(marginal[1:]+marginal[:-1])/2)]
        if not np.isclose(cdf[-1], 1, rtol=1e-6, atol=0):
            raise ValueError("Phase table must integrate to one over solid angle (2*pi*dcos(theta)).")
        return np.column_stack((table[:, 0], marginal/cdf[-1], cdf/cdf[-1]))


SURFACE_ANGULAR = ("normal", "collimated", "Lambertian", "isotropic")


@dataclass
class Source:
    """Band-integrated powers, never spectral density. Launch positions must be inside the mesh.

    kind="region": position + U*edge_u + V*edge_v + W*edge_w defines the emitting parallelepiped;
    zero edges yield a point, one edge a line, two edges a rectangular surface.

    kind="surface": area-weighted emission from labelled mesh boundary triangles into ``medium``
    (domain id; optional on exterior faces; 0 = outwards into the ambient exterior). Angular laws:
    "normal" (collimated along the emitting normal), "collimated" (along ``direction``, which must enter
    the medium), "Lambertian" (cosine about the emitting normal), "isotropic" (uniform hemisphere).

    kind="rays": an external ray file (see :func:`load_ray_file`); ``file``, ``unit`` (metres per file
    length unit) and ``scale`` (multiplies every ray power). Band powers come from the file, ``power`` is ignored.
    """
    power: list = field(default_factory=lambda: [1.0])
    position: list = field(default_factory=lambda: [0.5, 0.5, 0.5])
    direction: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    angular: str = "isotropic"
    edge_u: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    edge_v: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    edge_w: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    name: str = "Source"
    kind: str = "region"
    boundaries: list = field(default_factory=list)
    medium: int | None = None
    file: str = ""
    unit: float = 1.0
    scale: float = 1.0
    cone_deg: float = 90.0

    def description(self):
        result = asdict(self)
        if self.cone_deg == 90:
            result.pop("cone_deg")
        return result

    def validate(self, bands):
        if self.kind == "rays":
            if not self.file or not Path(self.file).is_file():
                raise ValueError(f"{self.name}: ray file {self.file!r} does not exist.")
            if not math.isfinite(self.unit) or self.unit <= 0:
                raise ValueError(f"{self.name}: ray file length unit must be positive (metres per unit).")
            if not math.isfinite(self.scale) or self.scale <= 0:
                raise ValueError(f"{self.name}: ray power scale must be positive.")
            return
        p = _finite(self.power, "Source band powers", 0)
        if p.shape != (bands,):
            raise ValueError(f"{self.name}: each source needs one band-integrated power per wavelength.")
        if self.kind == "surface":
            if not self.boundaries:
                raise ValueError(f"{self.name}: select emitting boundaries for the surface source.")
            if self.angular not in SURFACE_ANGULAR:
                raise ValueError(f"{self.name}: surface angular law must be one of {', '.join(SURFACE_ANGULAR)}.")
            if not math.isfinite(self.cone_deg) or not 0 < self.cone_deg <= 90:
                raise ValueError(f"{self.name}: emission cone half-angle must be in (0, 90] degrees.")
            if self.cone_deg != 90 and self.angular not in ("Lambertian", "isotropic"):
                raise ValueError(f"{self.name}: an emission cone requires a Lambertian or uniform angular law.")
            if self.angular == "collimated" and (_finite(self.direction, "direction").shape != (3,)
                                                  or np.linalg.norm(self.direction) == 0):
                raise ValueError(f"{self.name}: collimated surface emission needs a nonzero direction.")
            return
        if self.kind != "region":
            raise ValueError(f"{self.name}: unknown source kind {self.kind!r}.")
        for name in ("position", "direction", "edge_u", "edge_v", "edge_w"):
            if _finite(getattr(self, name), name).shape != (3,):
                raise ValueError(f"{name} needs three SI components.")
        if self.angular not in ("collimated", "isotropic", "Lambertian"):
            raise ValueError("Source angular model must be collimated, isotropic or Lambertian.")
        if np.linalg.norm(self.direction) == 0:
            raise ValueError("Source direction cannot be zero.")


def surface_emitters(mesh, source):
    """(face ids, emitting cells, emitting unit normals, triangle areas) of a surface source.

    Each selected triangle emits into its adjacent cell in ``source.medium``; exterior triangles
    have one cell, so the medium may be omitted there. Medium 0 emits outwards from exterior
    triangles into the ambient (cell -1). Ambiguity is an error, never a guess.
    """
    labels = [int(b) for b in source.boundaries]
    missing = sorted(set(labels) - set(mesh.face_labels.tolist()))
    if missing:
        raise ValueError(f"{source.name}: boundaries {missing} are not in the optical mesh.")
    faces = np.flatnonzero(np.isin(mesh.face_labels, labels))
    if source.medium is not None and int(source.medium) == 0:
        if np.any(mesh.exterior[faces, 0] < 0):
            raise ValueError(f"{source.name}: only exterior boundaries can emit into the ambient.")
        owner, side = mesh.exterior[faces, 0], mesh.exterior[faces, 1]
        return faces, np.full(len(faces), -1, np.int64), mesh.planes[owner, side, :3], mesh.face_areas[faces]
    cells, sides = np.nonzero(np.isin(mesh.face_ids, faces))
    face_of = mesh.face_ids[cells, sides]
    if source.medium is not None:
        keep = mesh.domains[cells] == int(source.medium)
    else:
        counts = np.bincount(face_of, minlength=len(mesh.faces))
        if np.any(counts[faces] != 1):
            raise ValueError(f"{source.name}: interior boundaries emit into two media; choose the emitting domain.")
        keep = np.ones(len(cells), bool)
    cells, sides, face_of = cells[keep], sides[keep], face_of[keep]
    if len(np.unique(face_of)) != len(faces):
        raise ValueError(f"{source.name}: some selected triangles do not border domain {source.medium}.")
    order = np.argsort(face_of)
    cells, sides, face_of = cells[order], sides[order], face_of[order]
    return face_of, cells, -mesh.planes[cells, sides, :3], mesh.face_areas[face_of]


def load_ray_file(filename, unit=1.0):
    """Rays ``(position m, unit direction, power W, wavelength nm or None)`` from a ray file.

    Text/CSV: whitespace or comma separated ``x y z dx dy dz power [wavelength_nm]`` rows; rows that are
    not numeric (headers, comments) are skipped. NPZ: arrays ``position``, ``direction``, ``power`` and
    optionally ``wavelength_nm``. Coordinates are multiplied by *unit* (metres per file unit).
    """
    path = Path(filename)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            position, direction, power = (np.asarray(z[k], float) for k in ("position", "direction", "power"))
            wavelength = np.asarray(z["wavelength_nm"], float) if "wavelength_nm" in z else None
    else:
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.replace(",", " ").replace(";", " ").split()
            try:
                values = [float(v) for v in parts]
            except ValueError:
                continue
            if values:
                rows.append(values)
        widths = {len(r) for r in rows}
        if not rows or len(widths) != 1 or widths.pop() not in (7, 8):
            raise ValueError(f"{path.name}: ray rows need 7 or 8 numeric columns "
                             "(x y z dx dy dz power [wavelength_nm]).")
        a = np.array(rows)
        position, direction, power = a[:, :3], a[:, 3:6], a[:, 6]
        wavelength = a[:, 7] if a.shape[1] == 8 else None
    if position.ndim != 2 or position.shape[1] != 3 or direction.shape != position.shape or \
            power.shape != (len(position),) or (wavelength is not None and wavelength.shape != power.shape):
        raise ValueError(f"{path.name}: inconsistent ray array shapes.")
    _finite(position, "ray positions"), _finite(direction, "ray directions"), _finite(power, "ray powers", 0)
    norm = np.linalg.norm(direction, axis=1)
    if not len(power) or np.any(norm == 0) or power.sum() <= 0:
        raise ValueError(f"{path.name}: rays need nonzero directions and positive total power.")
    if wavelength is not None:
        _finite(wavelength, "ray wavelengths", 0)
    return position * float(unit), direction / norm[:, None], power, wavelength


def _hemisphere(axis, mu, rng):
    """Directions with cosine ``mu`` about per-sample unit ``axis`` rows."""
    phi = 2*np.pi*rng.random(len(mu))
    helper = np.where(np.abs(axis[:, 2:3]) > 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(axis, u)
    s = np.sqrt(np.maximum(0, 1-mu*mu))
    return mu[:, None]*axis + s[:, None]*(np.cos(phi)[:, None]*u + np.sin(phi)[:, None]*v)


@dataclass
class Surface:
    """Surface property of a labelled boundary: explicit specular/diffuse/absorbed fractions, optional ABg
    scatter (``brdf``/``btdf`` = ``{"A", "B", "g"}``), and an interface that is either bare Fresnel or a
    thin-film ``coating`` (``{"layers": [[n, k, thickness_nm], ...], "front_domain": id or None}``, layers
    listed from the front side; None = ambient/outside for exterior faces). n and k may be spectral.

    Per interaction the fractions partition the arriving power: absorbed, Lambertian, specular, ABg-reflected
    TIS_R(angle), ABg-transmitted TIS_T(angle), and the remainder sees the (coated) interface.
    """
    specular: object = 0.0
    diffuse: object = 0.0
    absorption: object = 0.0
    coating: dict | None = None
    brdf: dict | None = None
    btdf: dict | None = None
    transmission: object = None  # Absolute residual through an index-matched boundary.

    def coefficients(self, wavelengths):
        a = np.column_stack([spectral(getattr(self, k), wavelengths, k)
                             for k in ("specular", "diffuse", "absorption")])
        if self.transmission is not None:
            transmission = spectral(self.transmission, wavelengths, "absolute transmission")
            if (self.coating is not None or self.brdf is not None or self.btdf is not None
                    or np.any(a < 0) or np.any(transmission < 0) or np.any(a[:, :2].sum(axis=1) > 1)
                    or not np.allclose(a.sum(axis=1) + transmission, 1, atol=1e-10, rtol=0)):
                raise ValueError("Absolute surface fractions must sum to one and cannot include a film or ABg law.")
            # Store the closed partition after rejecting deviations above the table tolerance.
            a[:, 2] = np.maximum(0, 1 - a[:, :2].sum(axis=1) - transmission)
            return a
        if np.any(a < 0) or np.any(a.sum(axis=1) > 1):
            raise ValueError("Surface fractions must be nonnegative and sum to at most one.")
        tis = sum(float(self.scatter(k).table()[2:2+optical_surfaces.ABG_ANGLES].max())
                  for k in ("brdf", "btdf") if self.scatter(k) is not None)
        if np.any(a.sum(axis=1) + tis > 1 + 1e-9):
            raise ValueError(f"Surface fractions plus the maximum ABg total integrated scatter ({tis:.4g}) exceed "
                             "one; reduce A or the explicit fractions.")
        return a

    def scatter(self, kind):
        value = getattr(self, kind)
        if value is None:
            return None
        if not isinstance(value, dict) or set(value) - {"A", "B", "g"} or "A" not in value:
            raise ValueError(f"{kind} must be {{'A': .., 'B': .., 'g': ..}}.")
        return optical_surfaces.ABg(value["A"], value.get("B", 0.0), value.get("g", 0.0))

    def layers(self, wavelengths):
        """Per band ``[(n, k, thickness_nm), ...]`` of the coating, front side first."""
        if self.coating is None:
            return None
        layers = self.coating.get("layers", [])
        if not isinstance(layers, (list, tuple)):
            raise ValueError("Coating layers must be a list of [n, k, thickness_nm].")
        out = [[] for _ in wavelengths]
        for i, layer in enumerate(layers):
            if len(layer) != 3:
                raise ValueError(f"Coating layer {i+1} needs n, k and thickness_nm.")
            n, k = spectral(layer[0], wavelengths, "layer n"), spectral(layer[1], wavelengths, "layer k")
            thickness = float(_finite(layer[2], "layer thickness", 0))
            if np.any(n <= 0) or np.any(k < 0):
                raise ValueError(f"Coating layer {i+1}: require n > 0 and k >= 0.")
            for band in range(len(wavelengths)):
                out[band].append((float(n[band]), float(k[band]), thickness))
        return out


@dataclass
class Settings:
    packets: int = 100000
    batches: int = 16
    seed: int = 1
    threads: int = 1
    max_events: int = 10000
    histories: int = 0
    outside_index: float = 1.0
    memory_limit_mb: int = 1024
    ambient: bool = False      # homogeneous exterior of index outside_index: rays leaving may re-enter
    path_depth: int = 0        # >0: record up to this many path events per ray for path sorting

    def validate(self):
        for name in ("packets", "batches", "threads", "max_events", "memory_limit_mb"):
            _integer(getattr(self, name), name)
        _integer(self.seed, "seed", 0)
        _integer(self.histories, "histories", 0)
        if self.batches < 4 or self.packets % self.batches:
            raise ValueError("Use >=4 independent batches and a packet count divisible by batches.")
        if self.packets < self.batches or self.histories > self.packets:
            raise ValueError("Require packets >= batches and histories <= packets.")
        if not math.isfinite(self.outside_index) or self.outside_index <= 0:
            raise ValueError("Outside refractive index must be positive and finite.")
        _integer(self.path_depth, "path depth", 0)
        if self.path_depth > 256:
            raise ValueError("Path depth is limited to 256 events.")
        if not isinstance(self.ambient, (bool, np.bool_)):
            raise ValueError("ambient must be true or false.")


@dataclass
class EvaluationGrid:
    """Independent Cartesian scoring volumes. Averages use FULL voxel volume, including any void.

    This is direct segment scoring, not resampling tetrahedral averages. At curved/material
    boundaries a voxel may contain several domains; use tetrahedral fields for coupling.
    """
    origin: list
    spacing: list
    shape: list

    def validate(self):
        if _finite(self.origin, "grid origin").shape != (3,) or _finite(
                self.spacing, "grid spacing").shape != (3,) or np.any(np.asarray(self.spacing) <= 0):
            raise ValueError("Evaluation grid needs three finite origins and positive spacings.")
        if len(self.shape) != 3:
            raise ValueError("Evaluation grid needs three cell counts.")
        for n in self.shape:
            _integer(n, "evaluation grid cell count")

    @property
    def volume(self):
        return float(np.prod(self.spacing))


class OpticalMesh:
    """Conforming optical tetrahedra with per-cell domain and shared face labels.

    Optical resolution is independent of the CFD mesh. Faceted normals are exact for this
    discrete geometry, not for its source CAD; curved optics require geometric convergence.
    """
    def __init__(self, points, tetrahedra, domains=None, boundary_faces=None, boundary_labels=None):
        import pyvista as pv
        import vtk
        self.points = _finite(points, "mesh points")
        self.tetrahedra = np.asarray(tetrahedra, np.int64)
        if (self.points.ndim != 2 or self.points.shape[1] != 3 or
                self.tetrahedra.ndim != 2 or self.tetrahedra.shape[1] != 4 or not len(self.tetrahedra)):
            raise ValueError("Optics requires N x 3 points and M x 4 linear tetrahedral connectivity.")
        if self.tetrahedra.min() < 0 or self.tetrahedra.max() >= len(self.points):
            raise ValueError("Invalid tetrahedron node indices.")
        self.n_cells = len(self.tetrahedra)
        self.domains = np.ones(self.n_cells, np.int64) if domains is None else np.asarray(domains, np.int64)
        if self.domains.shape != (self.n_cells,):
            raise ValueError("One optical domain ID is required per tetrahedron.")
        vertices = self.points[self.tetrahedra]
        self.volumes = np.abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 6
        self.length = np.linalg.norm(np.ptp(self.points, axis=0))
        self.tolerance = self.length * 1e-11
        if np.any(self.volumes <= self.length**3 * 1e-18):
            raise ValueError("Degenerate or excessively ill-conditioned optical tetrahedron.")
        self.centers = vertices.mean(axis=1)
        self.planes = np.empty((self.n_cells, 4, 4))
        self.neighbours = np.full((self.n_cells, 4), -1, np.int64)
        self.face_ids = np.empty((self.n_cells, 4), np.int64)
        faces, owners = [], {}
        self.face_areas = []
        for i, tet in enumerate(self.tetrahedra):
            for j in range(4):
                ids = tuple(sorted(np.delete(tet, j)))
                p = self.points[list(ids)]
                normal = np.cross(p[1] - p[0], p[2] - p[0])
                area = np.linalg.norm(normal) / 2
                normal /= 2 * area
                if np.dot(normal, vertices[i, j] - p[0]) > 0:
                    normal = -normal
                self.planes[i, j] = [*normal, np.dot(normal, p[0])]
                if ids in owners:
                    other, side, face = owners[ids]
                    if self.neighbours[other, side] >= 0:
                        raise ValueError("Non-manifold optical face has more than two cells.")
                    if np.dot(self.planes[other, side, :3], normal) > -0.999999:
                        raise ValueError("Overlapping tetrahedra or inconsistent interface topology.")
                    self.neighbours[i, j], self.neighbours[other, side] = other, i
                else:
                    face = len(faces)
                    faces.append(ids)
                    self.face_areas.append(area)
                    owners[ids] = (i, j, face)
                self.face_ids[i, j] = face
        self.faces = np.asarray(faces, np.int64)
        self.face_areas = np.asarray(self.face_areas)
        self.exterior = np.full((len(faces), 2), -1, np.int64)
        cells, sides = np.nonzero(self.neighbours < 0)
        self.exterior[self.face_ids[cells, sides]] = np.column_stack((cells, sides))
        self.face_labels = np.full(len(faces), -1, np.int64)
        if boundary_faces is not None:
            if boundary_labels is None or len(boundary_faces) != len(boundary_labels):
                raise ValueError("Boundary faces need matching labels.")
            for face, label in zip(boundary_faces, boundary_labels):
                key = tuple(sorted(face))
                if key not in owners:
                    raise ValueError("Labelled face does not belong to the optical mesh.")
                self.face_labels[owners[key][2]] = label
        self.grid = pv.UnstructuredGrid(np.column_stack((np.full(self.n_cells, 4), self.tetrahedra)).ravel(),
                                        np.full(self.n_cells, 10, np.uint8), self.points)
        self.grid.cell_data["domain_id"] = self.domains
        self.grid.cell_data["volume_m3"] = self.volumes
        self._locator = vtk.vtkStaticCellLocator()
        self._locator.SetDataSet(self.grid)
        self._locator.BuildLocator()

    def locate(self, points):
        import vtk
        p = _finite(points, "evaluation positions")
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("Evaluation positions must be N x 3, in metres.")
        cell, sub, pc, weights = vtk.vtkGenericCell(), vtk.reference(0), [0.0]*3, [0.0]*4
        ids = np.array([self._locator.FindCell(point, 0.0, cell, sub, pc, weights) for point in p], np.int64)
        # vtkTetra's parametric inside test has its own tolerance even when FindCell's tol2=0.
        # Correct its candidate through the conforming face adjacency using physical half-spaces.
        for _ in range(self.n_cells):
            rows = np.flatnonzero(ids >= 0)
            planes = self.planes[ids[rows]]
            distance = np.einsum("nkj,nj->nk", planes[:, :, :3], p[rows]) - planes[:, :, 3]
            side = distance.argmax(axis=1)
            bad = distance[np.arange(len(rows)), side] > self.length * 1e-14
            if not bad.any():
                break
            rows = rows[bad]
            ids[rows] = self.neighbours[ids[rows], side[bad]]
        else:
            raise ValueError("Optical point location did not converge; check mesh topology.")
        return ids

    @classmethod
    def box(cls, size=(1, 1, 1), divisions=(4, 4, 4), origin=(0, 0, 0)):
        """Conforming 3D demonstration mesh; labels 1..6 = x-/x+/y-/y+/z-/z+."""
        from itertools import permutations
        size, origin = _finite(size, "box size"), _finite(origin, "box origin")
        if size.shape != (3,) or origin.shape != (3,) or np.any(size <= 0) or len(divisions) != 3:
            raise ValueError("Box needs three positive sizes and three divisions.")
        for n in divisions:
            _integer(n, "box divisions")
        nx, ny, nz = divisions
        shape = (nx+1, ny+1, nz+1)
        points = np.stack(np.meshgrid(*(np.linspace(origin[k], origin[k]+size[k], shape[k])
                                       for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)
        tetrahedra = []
        for base in np.ndindex(*divisions):
            for order in permutations(range(3)):
                p = np.array(base)
                ids = [np.ravel_multi_index(p, shape)]
                for k in order:
                    p[k] += 1
                    ids.append(np.ravel_multi_index(p, shape))
                tetrahedra.append(ids)
        mesh = cls(points, tetrahedra)
        for k in range(3):
            for side in (0, 1):
                value = origin[k] + side*size[k]
                mask = np.all(np.abs(points[mesh.faces, k]-value) <= mesh.tolerance, axis=1)
                mesh.face_labels[mask] = 1+2*k+side
        return mesh

    @classmethod
    def from_studio(cls, mesh):
        if mesh.sdim != 3 or mesh.order != 1:
            raise ValueError("Optics requires a 3D linear tetrahedral mesh; set optical mesh order to 1.")
        cells, domains, faces, labels = [], [], [], []
        for domain, blocks in mesh.bulk.items():
            for kind, conn in blocks:
                if kind != 4:
                    raise ValueError("Optical backend only supports linear tetrahedra.")
                cells.extend(conn)
                domains.extend([domain] * len(conn))
        for label, blocks in mesh.bnd.items():
            for kind, conn in blocks:
                if kind != 2:
                    raise ValueError("Optical boundary must contain linear triangles.")
                faces.extend(conn)
                labels.extend([label] * len(conn))
        return cls(mesh.nodes * mesh.scale, cells, domains, faces, labels)


def ambient_grid(mesh, faces_per_voxel=4, max_axis=128):
    """Uniform acceleration voxels over the exterior triangles (TracePro "compute voxels" analogue).

    Returns ``{"shape", "box" = [origin, spacing], "start", "items"}`` with CSR lists of the exterior faces
    whose bounding boxes overlap each voxel. Cached on the mesh.
    """
    cached = getattr(mesh, "_ambient_grid", None)
    if cached is not None:
        return cached
    faces = np.flatnonzero(mesh.exterior[:, 0] >= 0)
    tri = mesh.points[mesh.faces[faces]]
    pad = mesh.length * 1e-6
    lo, hi = tri.min(axis=(0, 1)) - pad, tri.max(axis=(0, 1)) + pad
    extent = hi - lo
    target = max(1.0, len(faces) / faces_per_voxel)
    scale = (target / np.prod(extent)) ** (1 / 3)
    shape = np.clip(np.round(extent * scale), 1, max_axis).astype(np.int64)
    spacing = extent / shape
    i0 = np.clip(np.floor((tri.min(axis=1) - lo) / spacing), 0, shape - 1).astype(np.int64)
    i1 = np.clip(np.floor((tri.max(axis=1) - lo) / spacing), 0, shape - 1).astype(np.int64)
    span = i1 - i0 + 1
    counts = span.prod(axis=1)
    owner = np.repeat(np.arange(len(faces)), counts)
    local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    sy, sz = span[owner, 1], span[owner, 2]
    ijk = i0[owner] + np.column_stack((local // (sy * sz), (local // sz) % sy, local % sz))
    voxel = (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
    order = np.argsort(voxel, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(voxel, minlength=int(np.prod(shape))))].astype(np.int64)
    mesh._ambient_grid = {"shape": tuple(int(v) for v in shape), "box": np.r_[lo, spacing],
                          "start": start, "items": faces[owner[order]].astype(np.int64)}
    return mesh._ambient_grid


PATH_TYPES = ("transmitted", "specular", "Lambertian", "ABg reflected", "ABg transmitted", "volume scatter",
              "escaped", "entered", "absorbed")


def describe_path(codes, labels=None, domains=None):
    """Readable description of kernel path codes ``(id + 1) * 16 + type``."""
    labels, domains = labels or {}, domains or {}
    words = []
    for code in codes:
        ident, kind = int(code) // 16 - 1, int(code) % 16
        name = PATH_TYPES[kind] if kind < len(PATH_TYPES) else f"event {kind}"
        if kind == 5:
            where = domains.get(ident, f"domain {ident}")
        elif ident < 0:
            where = "ambient" if kind == 6 else "unlabelled face"
        else:
            where = labels.get(ident, f"boundary {ident}")
        words.append(f"{name} @ {where}")
    return " -> ".join(words) if words else "(no events)"


@dataclass
class Case:
    mesh: OpticalMesh
    materials: dict
    sources: list
    wavelengths_nm: list = field(default_factory=lambda: [254.0])
    surfaces: dict = field(default_factory=dict)
    settings: Settings = field(default_factory=Settings)
    metadata: dict = field(default_factory=dict)
    evaluation_grid: EvaluationGrid | None = None
    bandwidths_nm: list | None = None

    def refresh_memory_budget(self, *, ceiling_mib=None):
        """Resolve an automatic budget on this worker when a compiled case is submitted."""
        from .resources import DEFAULT_RESERVE_MIB, memory_budget

        previous = self.metadata.get("memory_budget", {})
        if previous.get("mode") != "automatic":
            return
        minimum = previous.get("minimum_reserve_mib", DEFAULT_RESERVE_MIB)
        budget = memory_budget(reserve_mib=minimum)
        if budget.limit_mib == 0:
            raise ValueError(f"No automatic optical memory budget remains ({budget.limiting_source}). "
                             "Free memory or review the memory reserve.")
        limit = min(budget.limit_mib, ceiling_mib) if ceiling_mib is not None else budget.limit_mib
        self.settings.memory_limit_mb = limit
        self.metadata["memory_budget"] = dict(
            budget.metadata(), limit_mib=limit, minimum_reserve_mib=minimum,
            limiting_source="Optical worker limit" if limit < budget.limit_mib else budget.limiting_source)

    def validate(self):
        self.settings.validate()
        w = _finite(self.wavelengths_nm, "wavelengths")
        if w.ndim != 1 or not len(w) or np.any(w <= 0) or np.any(np.diff(w) <= 0):
            raise ValueError("Wavelengths must be positive and strictly increasing, in nm.")
        if self.bandwidths_nm is not None:
            widths = _finite(self.bandwidths_nm, "spectral bandwidths")
            if widths.shape != w.shape or np.any(widths <= 0) or np.any(
                    w[:-1]+widths[:-1]/2 > w[1:]-widths[1:]/2 + 8*np.spacing(w[1:])) or np.any(w-widths/2 <= 0):
                raise ValueError("Spectral bands must have positive widths and nonoverlapping positive ranges.")
        if self.evaluation_grid is not None:
            self.evaluation_grid.validate()
        estimate = self.estimate_resources()
        if estimate["working_memory_bytes"] > self.settings.memory_limit_mb * 1024**2:
            budget = self.metadata.get("memory_budget", {})
            source = budget.get("limiting_source", "Case memory limit")
            working = estimate["working_memory_bytes"] / 2**20
            raise ValueError(f"Optical allocation exceeds memory limit: estimated {working:.1f} MiB, "
                             f"budget {self.settings.memory_limit_mb} MiB ({source}). "
                             "Free memory, reduce the ray workload, or review the mesh, bands, grid and memory settings.")
        if set(self.mesh.domains) != set(self.materials):
            raise ValueError("Assign exactly one optical material to every mesh domain.")
        properties = np.empty((len(w), self.mesh.n_cells, 7))
        tables = []
        offset = 0
        for domain, material in self.materials.items():
            try:
                properties[:, self.mesh.domains == domain] = material.coefficients(w)[:, None, :]
            except ValueError as exc:
                raise ValueError(f"Domain {domain} ({material.name}): {exc}") from exc
            table = material.phase_distribution()
            properties[:, self.mesh.domains == domain, 5:7] = [offset, offset+len(table)]
            tables.extend(table)
            offset += len(table)
        surfaces, surface_tables = self._surface_records(w, properties)
        if not self.sources:
            raise ValueError("Define at least one radiation source.")
        for i, source in enumerate(self.sources):
            source.validate(len(w))
            if source.kind == "surface":
                _faces, _owner, normals, _areas = self.emitters(i)
                if source.angular == "collimated" and np.any(normals @ np.asarray(source.direction) <= 0):
                    raise ValueError(f"{source.name}: the collimated direction must enter the receiving medium "
                                     "on every selected triangle.")
                if source.medium is not None and int(source.medium) == 0 and not self.settings.ambient:
                    raise ValueError(f"{source.name}: emission into the ambient (medium 0) needs the ambient "
                                     "exterior enabled.")
        active = self.active_bands()
        if not np.any(active):
            raise ValueError("No source emits power in the study wavelengths. Check spectra and interval.")
        if not self.metadata.get("allow_dark_bands") and not active.all():
            raise ValueError("Each wavelength needs positive total source power.")
        exterior = self.mesh.face_ids[self.mesh.neighbours < 0]
        for band in np.flatnonzero(active):
            if (not np.any(properties[band, :, 1] > 0)
                    and np.all(surfaces[band, exterior, :2].sum(axis=1) == 1)):
                raise ValueError("Closed non-absorbing reflective domain: no finite steady-state fluence rate.")
        return properties, surfaces, np.asarray(tables, float).reshape(-1, 3), surface_tables

    def _surface_records(self, w, properties):
        """Per-band face records (``optical_native.SURFACE_RECORD``) and their coating/ABg tables."""
        m = self.mesh
        surfaces = np.zeros((len(w), len(m.faces), optical_native.SURFACE_RECORD))
        surfaces[:, :, 3:] = -1
        tables = [[] for _ in w]

        def append(band, table):
            offset = sum(len(t) for t in tables[band])
            tables[band].append(np.asarray(table, float))
            return offset
        cells, sides = np.nonzero(m.face_ids >= 0)
        adjacent = np.full((len(m.faces), 2), -1, np.int64)
        first = np.full(len(m.faces), True)
        for cell, face in zip(cells, m.face_ids[cells, sides]):
            adjacent[face, 0 if first[face] else 1] = cell
            first[face] = False
        for label, surface in self.surfaces.items():
            if label not in m.face_labels:
                raise ValueError(f"Unknown optical surface label: {label}")
            faces = np.flatnonzero(m.face_labels == label)
            try:
                surfaces[:, faces, :3] = surface.coefficients(w)[:, None, :]
                layers = surface.layers(w)
            except ValueError as exc:
                raise ValueError(f"Surface {label}: {exc}") from exc
            if surface.transmission is not None:
                pair = adjacent[faces]
                indices = np.where(pair[None, :, :] >= 0,
                                   properties[:, np.maximum(pair, 0), 0], self.settings.outside_index)
                positive = spectral(surface.transmission, w, "absolute transmission") > 0
                if np.any(indices[positive, :, 0] != indices[positive, :, 1]):
                    raise ValueError(f"Surface {label}: absolute transmission requires index matching on both sides.")
            for column, kind in ((6, "brdf"), (7, "btdf")):
                model = surface.scatter(kind)
                if model is not None:
                    table = model.table()
                    for band in range(len(w)):
                        surfaces[band, faces, column] = append(band, table)
            if layers is None:
                continue
            front_domain = surface.coating.get("front_domain")
            pair = adjacent[faces]
            dom = np.where(pair >= 0, m.domains[np.maximum(pair, 0)], -1)
            if front_domain is None:
                if np.any(pair[:, 1] >= 0):
                    raise ValueError(f"Coated boundary {label} has interior faces; set its front (incidence) domain.")
                front = np.full(len(faces), -1, np.int64)
            else:
                hit = dom == int(front_domain)
                if not np.all(hit.any(axis=1)):
                    raise ValueError(f"Coated boundary {label}: front domain {front_domain} is not adjacent to "
                                     "every face.")
                front = np.where(hit[:, 0], pair[:, 0], pair[:, 1])
            back = np.where(pair[:, 0] == front, pair[:, 1], pair[:, 0])
            surfaces[:, faces, 5] = front
            for band in range(len(w)):
                index = lambda cell: self.settings.outside_index if cell < 0 else properties[band, cell, 0]
                groups = {}
                for i, (f, b) in enumerate(zip(front, back)):
                    groups.setdefault((index(f), index(b)), []).append(i)
                for (n_front, n_back), rows in groups.items():
                    stack = layers[band]
                    rows = faces[rows]
                    surfaces[band, rows, 3] = append(band, optical_surfaces.coating_table(
                        n_front, stack, n_back, w[band]))
                    surfaces[band, rows, 4] = append(band, optical_surfaces.coating_table(
                        n_back, stack[::-1], n_front, w[band]))
        return surfaces, [np.concatenate(t) if t else np.zeros(0) for t in tables]

    def rays(self, index):
        """Cached ``(position, direction, power, band)`` of ray-file source *index*."""
        source = self.sources[index]
        key = ("rays", index, source.file, source.unit, source.scale)
        cache = self.__dict__.setdefault("_emitters", {})
        if key not in cache:
            position, direction, power, wavelength = load_ray_file(source.file, source.unit)
            power = power * float(source.scale)
            w = np.asarray(self.wavelengths_nm, float)
            if wavelength is None:
                if len(w) != 1:
                    raise ValueError(f"{source.name}: the ray file has no wavelength column; use one band or add "
                                     "wavelengths.")
                band = np.zeros(len(power), np.int64)
            else:
                band = np.full(len(power), -1, np.int64)
                if self.bandwidths_nm is not None:
                    widths = np.asarray(self.bandwidths_nm, float)
                    for i in range(len(w)):
                        band[(wavelength >= w[i] - widths[i] / 2) & (wavelength < w[i] + widths[i] / 2)] = i
                else:
                    nearest = np.abs(wavelength[:, None] - w[None]).argmin(axis=1)
                    band = np.where(np.abs(wavelength - w[nearest]) <= 0.5, nearest, -1)
                if np.any(band < 0):
                    raise ValueError(f"{source.name}: {np.count_nonzero(band < 0)} rays lie outside every spectral "
                                     "band; add the bands or remove the rays (none are silently dropped).")
            cache[key] = (position, direction, power, band)
        return cache[key]

    def band_powers(self):
        """Band-integrated power (W) of each source, sources x bands."""
        out = np.zeros((len(self.sources), len(self.wavelengths_nm)))
        for i, source in enumerate(self.sources):
            if source.kind == "rays":
                _, _, power, band = self.rays(i)
                out[i] = np.bincount(band, power, minlength=len(self.wavelengths_nm))
            else:
                out[i] = source.power
        return out

    def active_bands(self):
        return self.band_powers().sum(axis=0) > 0

    def emitters(self, index):
        """Cached emitting triangles of surface source *index* (see :func:`surface_emitters`)."""
        source = self.sources[index]
        key = (index, id(source), tuple(source.boundaries), source.medium)
        cache = self.__dict__.setdefault("_emitters", {})
        if key not in cache:
            cache[key] = surface_emitters(self.mesh, source)
        return cache[key]

    def estimate_resources(self):
        s, m = self.settings, self.mesh
        # Retained independent batch tallies plus one native wave and launch buffers.
        voxels = math.prod(self.evaluation_grid.shape) if self.evaluation_grid is not None else 0
        channels = optical_native.SURFACE_CHANNELS
        tally = s.batches * len(self.wavelengths_nm) * ((m.n_cells+voxels) * 5 + len(m.faces) * channels + 6) * 8
        wave = min(s.threads, s.batches) * (
            s.packets // s.batches * 256 + ((m.n_cells+voxels)*5+len(m.faces)*channels)*16)
        properties = len(self.wavelengths_nm)*(m.n_cells*7+len(m.faces)*optical_native.SURFACE_RECORD)*8
        wave += min(s.threads, s.batches) * s.packets // s.batches * (s.path_depth * 4 + 16)
        geometry = sum(a.nbytes for a in (m.points, m.tetrahedra, m.domains, m.volumes, m.centers,
                                         m.planes, m.neighbours, m.face_ids, m.faces, m.face_areas, m.face_labels))
        active = (int(np.count_nonzero(self.active_bands())) if self.metadata.get("allow_dark_bands")
                  else len(self.wavelengths_nm))
        return {"working_memory_bytes": int(tally*2 + wave + properties + geometry*2
                                             + s.histories*(s.max_events+1)*64),
                "illuminated_bands": active,
                "launched_packets": s.packets * active,
                "maximum_events": s.packets * active * s.max_events}

    def description(self):
        return {"schema": 1, "backend": CAPABILITIES["backend"], "wavelengths_nm": self.wavelengths_nm,
                "bandwidths_nm": self.bandwidths_nm,
                "evaluation_grid": asdict(self.evaluation_grid) if self.evaluation_grid is not None else None,
                "materials": {str(k): asdict(v) for k, v in self.materials.items()},
                "sources": [s.description() for s in self.sources],
                "surfaces": {str(k): asdict(v) for k, v in self.surfaces.items()},
                "settings": asdict(self.settings), "metadata": self.metadata}

    def digest(self):
        description = self.description()
        description["metadata"] = metadata = dict(description["metadata"])
        budget = metadata.pop("memory_budget", {})
        if budget.get("mode") == "automatic":
            description["settings"].pop("memory_limit_mb")
        h = hashlib.sha256(json.dumps(description, sort_keys=True).encode())
        for a in (self.mesh.points, self.mesh.tetrahedra, self.mesh.domains, self.mesh.face_labels):
            h.update(np.ascontiguousarray(a).tobytes())
        for source in self.sources:
            if source.kind == "rays" and Path(source.file).is_file():
                h.update(Path(source.file).read_bytes())
        return h.hexdigest()

    def save(self, filename):
        _save_arrays(filename, self.mesh, {"case": self.description()})

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as z:
            info = json.loads(str(z["metadata"]))["case"]
            mesh = _load_mesh(z)
        if info["schema"] != 1:
            raise ValueError("Unsupported optical case schema.")
        return cls(mesh, {int(k): Material(**v) for k, v in info["materials"].items()},
                   [Source(**s) for s in info["sources"]], info["wavelengths_nm"],
                   {int(k): Surface(**v) for k, v in info["surfaces"].items()},
                   Settings(**info["settings"]), info["metadata"],
                   EvaluationGrid(**info["evaluation_grid"]) if info.get("evaluation_grid") else None,
                   info.get("bandwidths_nm"))


def _launch(case, band, batch):
    count = case.settings.packets // case.settings.batches
    rng = np.random.default_rng(np.random.SeedSequence([case.settings.seed, band, batch, 0]))
    powers = case.band_powers()[:, band]
    selected = rng.choice(len(powers), count, p=powers / powers.sum())
    out = np.empty((count, 7))
    cells = np.full(count, -1, np.int64)
    for i, source in enumerate(case.sources):
        rows = np.flatnonzero(selected == i)
        n = len(rows)
        if source.kind == "rays":
            position, direction, power, ray_band = case.rays(i)
            weight = np.where(ray_band == band, power, 0.0)
            if not n:
                continue
            pick = rng.choice(len(weight), n, p=weight/weight.sum())
            # Ray-file origins often lie on a surface: start just along the ray.
            out[rows, :3] = position[pick] + 1e-9*case.mesh.length*direction[pick]
            out[rows, 3:6] = direction[pick]
            cells[rows] = case.mesh.locate(out[rows, :3])
            continue
        if source.kind == "surface":
            faces, owner, normal, area = case.emitters(i)
            pick = rng.choice(len(faces), n, p=area/area.sum())
            r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
            tri = case.mesh.points[case.mesh.faces[faces[pick]]]
            point = ((1-r1)[:, None]*tri[:, 0] + (r1*(1-r2))[:, None]*tri[:, 1] + (r1*r2)[:, None]*tri[:, 2])
            if np.all(owner < 0):
                # Into the ambient: start just outside the emitting face.
                out[rows, :3] = point + 1e-9*case.mesh.length*normal[pick]
            else:
                # Start strictly inside the emitting cell: never on the boundary plane or a shared edge.
                out[rows, :3] = point + 1e-7*(case.mesh.centers[owner[pick]] - point)
            cells[rows] = owner[pick]
            inward = normal[pick]
            if source.angular == "normal":
                d = inward
            elif source.angular == "collimated":
                axis = np.asarray(source.direction, float) / np.linalg.norm(source.direction)
                if np.any(inward @ axis <= 0):
                    raise ValueError(f"{source.name}: collimated direction does not enter the emitting medium "
                                     "on every selected triangle.")
                d = np.tile(axis, (n, 1))
            else:
                mu_min = math.cos(math.radians(source.cone_deg)) if source.cone_deg != 90 else 0.
                if source.angular == "Lambertian":
                    mu = np.sqrt(mu_min**2 + (1-mu_min**2)*rng.random(n))
                else:
                    mu = 1-(1-mu_min)*rng.random(n)
                d = _hemisphere(inward, mu, rng)
            out[rows, 3:6] = d
            continue
        out[rows, :3] = np.asarray(source.position) + rng.random((n, 3)) @ np.array(
            [source.edge_u, source.edge_v, source.edge_w])
        axis = np.array(source.direction, float)
        axis /= np.linalg.norm(axis)
        d = np.tile(axis, (n, 1))
        if source.angular != "collimated":
            mu = (2*rng.random(n)-1) if source.angular == "isotropic" else np.sqrt(rng.random(n))
            d = _hemisphere(np.tile(axis, (n, 1)), mu, rng)
        out[rows, 3:6] = d
        if n:
            cells[rows] = case.mesh.locate(out[rows, :3])
    out[:, 6] = powers.sum() / count
    if np.any(cells < 0) and not case.settings.ambient:
        raise ValueError("Source samples are outside the optical domain; enable the ambient exterior or include "
                         "an explicit air volume.")
    return out, cells


def solve(case: Case, *, cancel=lambda: False, progress=lambda done, total: None,
          preparation=lambda message: None):
    """Independent equal-size Monte Carlo batches; cancellation occurs between native waves.

    Each batch estimates the FULL source power. Results average completed batches, with
    standard errors between them. No roulette or ray splitting is used in this backend.
    """
    properties, surfaces, phase_tables, surface_tables = case.validate()
    library = optical_native.prepare(cancel=cancel, progress=preparation)
    started = time.perf_counter()
    s, m = case.settings, case.mesh
    ambient = ambient_grid(m) if s.ambient else None
    records, surface_records, balances, event_records, histories, grid_records = [], [], [], [], [], []
    paths = _PathTally(s.batches, len(case.wavelengths_nm), s.path_depth) if s.path_depth else None
    complete = 0
    active = case.active_bands()
    display_band = int(np.flatnonzero(active)[0])
    voxels = math.prod(case.evaluation_grid.shape) if case.evaluation_grid else 0
    # Finish all wavelengths of each batch before publishing partial results.
    for first in range(0, s.batches, s.threads):
        if cancel():
            break
        batches = list(range(first, min(first + s.threads, s.batches)))
        scores_w, faces_w, balance_w, events_w, grids_w = [], [], [], [], []
        for band in range(len(case.wavelengths_nm)):
            if not active[band]:
                scores_w.append(np.zeros((len(batches), m.n_cells, 5)))
                faces_w.append(np.zeros((len(batches), len(m.faces), optical_native.SURFACE_CHANNELS)))
                balance_w.append(np.zeros((len(batches), 6)))
                events_w.append(np.zeros((len(batches), 3), np.int64))
                grids_w.append(np.zeros((len(batches), voxels, 5)))
                continue
            inputs = [_launch(case, band, batch) for batch in batches]
            launch = np.concatenate([a for a, _ in inputs])
            cells = np.concatenate([a for _, a in inputs])
            seeds = np.array([np.random.SeedSequence([s.seed, band, b, 1]).generate_state(1, np.uint64)[0]
                              for b in batches], np.uint64)
            count = min(s.histories-len(histories), len(launch)) if band == display_band else 0
            score, sf, eb, events, hist, grid_score, codes, depth, terminal = optical_native.run(
                m, properties[band], surfaces[band], launch, cells, seeds, s, count, case.evaluation_grid,
                phase_tables, surface_tables[band], ambient, s.path_depth, library=library)
            if paths is not None:
                paths.add(codes, depth, terminal, batches, band)
            grids_w.append(grid_score)
            scores_w.append(score)
            faces_w.append(sf)
            balance_w.append(eb)
            events_w.append(events)
            if count:
                histories.extend(hist)
        records.extend(np.stack(scores_w, axis=1))
        grid_records.extend(np.stack(grids_w, axis=1))
        surface_records.extend(np.stack(faces_w, axis=1))
        balances.extend(np.stack(balance_w, axis=1))
        event_records.extend(np.stack(events_w, axis=1))
        complete += len(batches)
        progress(complete, s.batches)
    if not complete:
        raise ValueError("Optical calculation cancelled before any complete batch; no field was produced.")
    metadata = {"schema": 1, "case": case.description(), "case_sha256": case.digest(),
                "completed_batches": complete, "requested_batches": s.batches,
                "display_ray_band": display_band, "active_bands": active.tolist(), "cancelled": complete != s.batches, "seconds": time.perf_counter() - started,
                "kernel_sha256": hashlib.sha256(Path(optical_native.__file__).with_name(
                    "optical_kernel.cpp").read_bytes()).hexdigest(),
                "estimator": "continuous-absorption track length / tetrahedral volume",
                "units": {"fluence_rate": "W/m^2", "absorbed_power_density": "W/m^3",
                          "flux": "W/m^2", "wavelength": "nm", "coordinates": "m"},
                "representation": "piecewise-constant volume averages; not pointwise radiance",
                "uncertainty": "standard error of independent batches; excludes geometry/discretization error"}
    result = OpticalResult(m, np.array(records), np.array(surface_records), np.array(balances),
                           np.array(event_records), metadata, np.array(histories), np.array(grid_records))
    if paths is not None:
        result.path_codes, result.path_power, result.path_rays = paths.arrays(complete)
    result.validate_physical()
    return result


class _PathTally:
    """Terminal power of each distinct event sequence, per batch and band (path sorting)."""
    LIMIT = 10000

    def __init__(self, batches, bands, depth):
        self.batches, self.bands, self.depth = batches, bands, depth
        self.power, self.rays = {}, {}

    def add(self, codes, count, terminal, batches, band):
        per_batch = len(codes) // len(batches)
        # Overflowed paths keep their first `depth` events and are marked with count depth+1.
        count = np.minimum(count, self.depth + 1)
        keys = np.where(np.arange(self.depth)[None] < count[:, None], codes, 0)
        keys = np.column_stack((keys, count)).astype(np.int32)
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        batch = np.repeat(np.asarray(batches), per_batch)
        power = np.zeros((len(unique), self.batches))
        np.add.at(power, (inverse, batch), terminal)
        rays = np.bincount(inverse, minlength=len(unique))
        for row, key in enumerate(map(tuple, unique)):
            if key not in self.power:
                self.power[key] = np.zeros((self.batches, self.bands))
                self.rays[key] = np.zeros(self.bands, np.int64)
            self.power[key][:, band] += power[row]
            self.rays[key][band] += rays[row]

    def arrays(self, complete):
        keys = list(self.power)
        total = np.array([self.power[k].sum() for k in keys])
        order = np.argsort(-total, kind="stable")
        keep, rest = order[:self.LIMIT], order[self.LIMIT:]
        codes = np.array([keys[i] for i in keep], np.int32).reshape(-1, self.depth + 1)
        power = np.array([self.power[keys[i]][:complete] for i in keep]).reshape(-1, complete, self.bands)
        rays = np.array([self.rays[keys[i]] for i in keep], np.int64).reshape(-1, self.bands)
        if len(rest):
            other = np.zeros((1, self.depth + 1), np.int32)
            other[0, -1] = -1
            codes = np.vstack((codes, other))
            power = np.concatenate((power, [sum(self.power[keys[i]][:complete] for i in rest)]))
            rays = np.vstack((rays, [sum(self.rays[keys[i]] for i in rest)]))
        return codes, power.transpose(1, 2, 0), rays


def _save_arrays(filename, mesh, metadata, **arrays):
    with open(filename, "wb") as f:
        np.savez_compressed(f, points=mesh.points, tetrahedra=mesh.tetrahedra, domains=mesh.domains,
                            faces=mesh.faces, face_labels=mesh.face_labels,
                            metadata=json.dumps(metadata), **arrays)


def _load_mesh(z):
    return OpticalMesh(z["points"], z["tetrahedra"], z["domains"], z["faces"], z["face_labels"])


class OpticalResult:
    def __init__(self, mesh, scores, surfaces, balances, events, metadata, histories, grid_scores=None):
        self.mesh, self.scores, self.surfaces = mesh, scores, surfaces
        self.balances, self.events, self.metadata, self.histories = balances, events, metadata, histories
        self.grid_scores = grid_scores
        self.path_codes = self.path_power = self.path_rays = None

    def paths(self, top=20, band=None, labels=None, domains=None):
        """Path sorting: distinct event sequences ranked by the power they deliver at their END (escape from the
        model/ambient, or complete absorption at a surface). Partial surface absorption along a path and volume
        absorption are not attributed to paths; use detectors and the energy balance for those."""
        if self.path_codes is None:
            raise ValueError("This result has no path records; set a path depth and recompute.")
        power = self.path_power.sum(axis=1) if band is None else self.path_power[:, band]
        mean = power.mean(axis=0)
        se = power.std(axis=0, ddof=1) / np.sqrt(len(power)) if len(power) > 1 else np.full(len(mean), np.nan)
        rays = self.path_rays.sum(axis=1) if band is None else self.path_rays[:, band]
        emitted = self.energy_balance()["emitted_W"] if band is None else float(
            self.balances[:, band, 0].mean())
        rows = []
        for i in np.argsort(-mean, kind="stable")[:top]:
            count = int(self.path_codes[i, -1])
            codes = self.path_codes[i, :max(0, min(count, self.path_codes.shape[1] - 1))]
            description = ("(all remaining paths)" if count < 0 else describe_path(codes, labels, domains)
                           + (" -> ... (truncated)" if count > self.path_codes.shape[1] - 1 else ""))
            ending = "" if count <= 0 else PATH_TYPES[int(codes[-1]) % 16] if len(codes) else ""
            rows.append({"rank": len(rows) + 1, "path": description, "power_W": float(mean[i]),
                         "standard_error_W": float(se[i]), "fraction_of_emitted": float(mean[i] / emitted)
                         if emitted else float("nan"), "rays": int(rays[i]), "events": count, "ends": ending,
                         "codes": codes.tolist()})
        return rows

    @property
    def wavelengths_nm(self):
        return np.array(self.metadata["case"]["wavelengths_nm"])

    def _samples(self, quantity, band=None):
        if quantity == "fluence_rate":
            a = self.scores[:, :, :, 0] / self.mesh.volumes
        elif quantity == "absorbed_power_density":
            a = self.scores[:, :, :, 1] / self.mesh.volumes
        elif quantity == "flux":
            a = self.scores[:, :, :, 2:] / self.mesh.volumes[:, None]
        else:
            raise ValueError(f"Unknown optical quantity: {quantity}")
        return a.sum(axis=1) if band is None else a[:, band]

    def values(self, quantity="fluence_rate", band=None):
        return self._samples(quantity, band).mean(axis=0)

    def spectral_density(self, quantity="fluence_rate"):
        """Band-average density per nm; undefined for monochromatic lines without specified widths."""
        widths = self.metadata["case"].get("bandwidths_nm")
        if widths is None:
            raise ValueError("Spectral density requires explicit finite band widths; lines have band-integrated power.")
        return np.array([self.values(quantity, i)/width for i, width in enumerate(widths)])

    def grid_values(self, quantity="fluence_rate", band=None):
        description = self.metadata["case"].get("evaluation_grid")
        if description is None or self.grid_scores is None:
            raise ValueError("No independent evaluation grid was requested.")
        column = {"fluence_rate": 0, "absorbed_power_density": 1}.get(quantity)
        if column is None:
            raise ValueError("Grid quantity must be fluence_rate or absorbed_power_density.")
        raw = self.grid_scores[..., column]
        a = (raw.sum(axis=1) if band is None else raw[:, band]) / EvaluationGrid(**description).volume
        return a.mean(axis=0), a.std(axis=0, ddof=1)/np.sqrt(len(a)) if len(a) > 1 else np.full(a.shape[1:], np.nan)

    def export_volume(self, filename, band=None, *, all_bands=False, quantity="fluence_rate"):
        """Export the scored means and standard errors in NumPy index order."""
        path = Path(filename)
        description = self.metadata["case"].get("evaluation_grid")
        if description is None or self.grid_scores is None:
            raise ValueError("No independent evaluation grid was requested.")
        grid = EvaluationGrid(**description)
        if band is not None and (all_bands or not 0 <= band < len(self.wavelengths_nm)):
            raise ValueError("Choose an integrated, single-band or complete spectral volume.")
        if path.suffix.lower() not in (".npz", ".npy"):
            raise ValueError("Choose an NPZ archive or NPY array.")
        fields = ("fluence_rate", "absorbed_power_density")
        units = {"fluence_rate": "W/m^2", "absorbed_power_density": "W/m^3"}
        shape = (len(self.wavelengths_nm), *grid.shape) if all_bands else tuple(grid.shape)
        out = {}
        if path.suffix.lower() == ".npz":
            for name in fields:
                out[name] = np.empty(shape)
                out[name + "_se"] = np.empty(shape)
        else:
            if quantity not in (*fields, "fluence_rate_se", "absorbed_power_density_se", "relative_error"):
                raise ValueError("Unknown optical volume quantity.")
            out[quantity] = np.empty(shape)
        standard_error_fields = ["fluence_rate_se", "absorbed_power_density_se"]
        units.update({key: units[key[:-3]] for key in standard_error_fields}, relative_error="1")
        for ib in range(len(self.wavelengths_nm)) if all_bands else [band]:
            for name in fields:
                if not ({name, name + "_se"} & out.keys()
                        or name == "fluence_rate" and "relative_error" in out):
                    continue
                mean, se = self.grid_values(name, ib)
                values = {name: mean, name + "_se": se}
                if name == "fluence_rate" and "relative_error" in out:
                    values["relative_error"] = np.divide(se, np.abs(mean), where=mean != 0,
                                                         out=np.full_like(mean, np.nan))
                for key in values.keys() & out.keys():
                    target = out[key][ib] if all_bands else out[key]
                    target[:] = values[key].reshape(grid.shape)
        metadata = {
            "schema": 1, "representation": "direct-scored full-voxel cell averages",
            "axis_order": ["band", "x", "y", "z"] if all_bands else ["x", "y", "z"],
            "array_shape": list(shape), "voxel_counts": list(grid.shape), "origin_m": list(grid.origin),
            "pitch_m": list(grid.spacing), "centre_coordinates": "origin_m + (index + 0.5) * pitch_m",
            "wavelength_centres_nm": self.wavelengths_nm.tolist(),
            "band_edges_nm": self.metadata["case"].get("metadata", {}).get("spectral_edges_nm"),
            "bandwidths_nm": self.metadata["case"].get("bandwidths_nm"),
            "spectral_selection": "all_bands" if all_bands else "integrated" if band is None else "one_band",
            "band_index_zero_based": band, "units": {key: units[key] for key in out},
            "run_id": self.metadata.get("run_id"), "case_index": self.metadata.get("case_index", 0),
            "case_sha256": self.metadata.get("case_sha256"), "result_identity": self.identity(),
            "preview": bool(self.metadata["case"].get("metadata", {}).get("preview")),
            "partial": bool(self.metadata.get("cancelled")), "batches": len(self.grid_scores),
            "uncertainty": "Sample standard deviation across independent batches divided by sqrt(batch count). "
                           "For integrated values, bands are summed within each batch first. Undefined values "
                           "are NaN. Does not include spectral, spatial or model error.",
        }
        if path.suffix.lower() == ".npz":
            np.savez(path, metadata_json=np.asarray(json.dumps(metadata)), **out)
        else:
            np.save(path, out[quantity], allow_pickle=False)
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def export_grid(self, filename, band=None):
        import pyvista as pv
        description = self.metadata["case"].get("evaluation_grid")
        if description is None:
            raise ValueError("No independent evaluation grid was requested.")
        grid = EvaluationGrid(**description)
        image = pv.ImageData(dimensions=np.array(grid.shape)+1, origin=grid.origin, spacing=grid.spacing)
        for name in ("fluence_rate", "absorbed_power_density"):
            mean, se = self.grid_values(name, band)
            image.cell_data[name] = mean.reshape(grid.shape).ravel(order="F")
            image.cell_data[name+"_se"] = se.reshape(grid.shape).ravel(order="F")
        image.save(filename)
        Path(filename).with_suffix(".json").write_text(json.dumps({
            **self.metadata, "export_band_index": band,
            "export_wavelength_nm": float(self.wavelengths_nm[band]) if band is not None else None,
            "representation": "full-voxel averages, including ambient segments when ambient is enabled. "
            "May span multiple materials. Use tetrahedral results for discontinuity-preserving evaluation."}),
            encoding="utf-8")

    def standard_error(self, quantity="fluence_rate", band=None):
        a = self._samples(quantity, band)
        return np.full(a.shape[1:], np.nan) if len(a) < 2 else a.std(axis=0, ddof=1) / np.sqrt(len(a))

    def relative_error(self, quantity="fluence_rate", band=None):
        mean, se = self.values(quantity, band), self.standard_error(quantity, band)
        return np.divide(se, np.abs(mean), out=np.full_like(se, np.nan), where=mean != 0)

    def energy_balance(self):
        a = self.balances.sum(axis=1)
        mean = a.mean(axis=0)
        out = dict(zip(ENERGY_COLUMNS, map(float, mean)))
        out["closure_W"] = float(mean[0] - mean[1:].sum())
        out["standard_error_W"] = dict(zip(ENERGY_COLUMNS, map(float,
            a.std(axis=0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.full(6, np.nan))))
        return out

    def validate_physical(self):
        """Reject invalid physical arrays. Display histories may contain NaN padding."""
        arrays = (self.scores, self.surfaces, self.balances, self.grid_scores, self.path_power)
        if any(a is not None and not np.isfinite(a).all() for a in arrays):
            raise ValueError("Optical result contains nonfinite physical tallies.")
        emitted = self.balances[..., 0]
        active = np.asarray(self.metadata.get("active_bands", np.ones(emitted.shape[-1], bool)), bool)
        if (active.shape != (emitted.shape[-1],) or not active.any()
                or np.any((emitted > 0) != active) or np.any(self.balances < 0)):
            raise ValueError("Optical result contains invalid powers or an illuminated band with no emitted power.")
        if not np.allclose(emitted, self.balances[..., 1:].sum(axis=-1), rtol=1e-8, atol=0):
            raise ValueError("Optical result exceeds the power closure tolerance.")

    def identity(self):
        run_id = self.metadata.get("run_id")
        if run_id:
            return f"{run_id}/{self.metadata.get('case_index', 0)}"
        return self.metadata["case_sha256"]

    def diagnostics(self):
        energy = self.energy_balance()
        emitted = energy["emitted_W"]
        unresolved = ((energy["event_limited_W"] + energy["numerically_lost_W"]) / emitted
                      if np.isfinite(emitted) and emitted > 0 else float("inf"))
        try:
            self.validate_physical()
            valid = True
        except ValueError:
            valid = False
        return {"execution_complete": not self.metadata["cancelled"],
                "transport_resolved": valid and unresolved <= 1e-8,
                "unresolved_power_fraction": unresolved,
                "uncertainty_available": len(self.scores) >= 4,
                "zero_tally_cells": int(np.count_nonzero(self.values() == 0)),
                "statistical_convergence": "Assess requested observables and their standard errors",
                "spatial_convergence": "Not established by a single calculation",
                "energy": energy, "events": self.events.sum(axis=(0, 1)).tolist()}

    def require_resolved(self):
        if self.metadata.get("case", {}).get("metadata", {}).get("preview"):
            raise ValueError("Optical preview cannot be used as a quantitative field.")
        self.validate_physical()
        if self.metadata["cancelled"] or len(self.scores) < 4 or not self.diagnostics()["transport_resolved"]:
            raise ValueError("Optical result is partial or has unresolved power; inspect diagnostics before use.")

    def evaluate(self, points, quantity="fluence_rate", band=None):
        """Containing-cell average, no nodal smoothing and no spatial extrapolation."""
        self.require_resolved()
        cells = self.mesh.locate(points)
        if np.any(cells < 0):
            raise ValueError("Optical field requested outside its valid spatial domain.")
        return self.values(quantity, band)[cells]

    def detector(self, labels, response=None, escaped_only=True, measurement=None, axis=None):
        """Non-perturbing surface tally, W.

        measurement: "escaped" (power transmitted out of the model, default), "incident" (two-sided arrivals,
        repeat visits included), "entered" (power transmitted into the model from the ambient), or with a reference ``axis``: "forward"/"backward" (power transmitted
        across the faces along/against the axis) and "net" (forward - backward). Response is a
        dimensionless per-band efficiency (or A/W for photocurrent, explicitly labelled by caller).
        """
        measurement = measurement or ("escaped" if escaped_only else "incident")
        mask = np.isin(self.mesh.face_labels, labels)
        if not mask.any() or not set(labels).issubset(set(self.mesh.face_labels)):
            raise ValueError("Detector refers to absent boundary labels.")
        r = np.ones(len(self.wavelengths_nm)) if response is None else _finite(response, "detector response", 0)
        if r.shape != (len(self.wavelengths_nm),):
            raise ValueError("Detector response needs one value per spectral band.")
        if measurement in ("escaped", "incident", "entered"):
            if measurement == "entered" and self.surfaces.shape[-1] < 6:
                raise ValueError("This result has no ambient re-entry tallies; recompute it.")
            per_face = self.surfaces[:, :, :, {"escaped": 2, "incident": 0, "entered": 5}[measurement]]
        elif measurement in ("forward", "backward", "net"):
            if self.surfaces.shape[-1] < 5:
                raise ValueError("This result has no directional surface tallies; recompute it.")
            a = _finite(axis, "detector axis")
            if a.shape != (3,) or not np.linalg.norm(a):
                raise ValueError("Directional detectors need a nonzero reference axis.")
            sign = np.sign(self.face_normals() @ a)
            exterior = np.zeros(len(self.mesh.faces), bool)
            exterior[self.mesh.face_ids[self.mesh.neighbours < 0]] = True
            low_high, high_low = self.surfaces[..., 3], self.surfaces[..., 4]
            # Exterior faces: escape leaves along the owner's outward normal; ambient re-entry comes back.
            low_high = np.where(exterior, self.surfaces[..., 2], low_high)
            if self.surfaces.shape[-1] > 5:
                high_low = np.where(exterior, self.surfaces[..., 5], high_low)
            forward = np.where(sign > 0, low_high, high_low)
            backward = np.where(sign > 0, high_low, low_high)
            per_face = {"forward": forward, "backward": backward, "net": forward-backward}[measurement]
        else:
            raise ValueError(f"Unknown detector measurement: {measurement}")
        batch = (per_face[:, :, mask].sum(axis=2) * r).sum(axis=1)
        return {"power": float(batch.mean()), "standard_error": float(batch.std(ddof=1)/np.sqrt(len(batch)))
                if len(batch) > 1 else None, "area_m2": float(self.mesh.face_areas[mask].sum()),
                "measurement": {"escaped": "escaped power", "incident": "two-sided incident crossings",
                                "entered": "power entering from the ambient",
                                "forward": "transmitted along axis", "backward": "transmitted against axis",
                                "net": "net transmitted along axis"}[measurement]}

    def face_normals(self):
        """Unit normal of every face, pointing out of its lowest-index adjacent cell (the kernel's
        "lower->higher" transmission direction; outward for exterior faces)."""
        cells, sides = np.nonzero(self.mesh.face_ids >= 0)
        faces = self.mesh.face_ids[cells, sides]
        _, first = np.unique(faces, return_index=True)
        return self.mesh.planes[cells[first], sides[first], :3]

    def surface_mesh(self, band=None):
        """Labelled and exterior face tallies; internal irradiance counts BOTH incident sides."""
        import pyvista as pv
        exterior = np.zeros(len(self.mesh.faces), bool)
        exterior[self.mesh.face_ids[self.mesh.neighbours < 0]] = True
        selected = np.flatnonzero(exterior | (self.mesh.face_labels >= 0))
        faces = self.mesh.faces[selected]
        poly = pv.PolyData(self.mesh.points, np.column_stack((np.full(len(faces), 3), faces)).ravel())
        poly.cell_data["boundary_id"] = self.mesh.face_labels[selected]
        poly.cell_data["exterior"] = exterior[selected].astype(np.uint8)
        poly.cell_data["area_m2"] = self.mesh.face_areas[selected]
        for column, name in enumerate(("incident", "absorbed", "escaped", "forward", "backward",
                                       "entered")[:self.surfaces.shape[-1]]):
            scores = self.surfaces[..., column][:, :, selected]
            batch = scores.sum(axis=1) if band is None else scores[:, band]
            poly.cell_data[name+"_W"] = batch.mean(axis=0)
            poly.cell_data[name+"_W_m2"] = batch.mean(axis=0)/self.mesh.face_areas[selected]
            poly.cell_data[name+"_se_W"] = (batch.std(axis=0, ddof=1)/np.sqrt(len(batch))
                                           if len(batch) > 1 else np.full(len(selected), np.nan))
        poly.field_data["interpretation"] = ["Internal faces: two-sided incident crossings, not net flux. forward/backward: "
                                             "power transmitted from the lower- to the higher-numbered cell and back."]
        return poly

    def ray_polydata(self):
        """Selected first-band histories only; statistical estimators never depend on stored histories."""
        import pyvista as pv
        points, lines, ids, power, offset = [], [], [], [], 0
        for i, history in enumerate(self.histories):
            h = history[np.isfinite(history[:, 0])]
            if len(h) < 2:
                continue
            points.extend(h[:, :3])
            lines.extend([len(h), *range(offset, offset+len(h))])
            ids.extend([i]*len(h))
            power.extend(h[:, 3])
            offset += len(h)
        if not points:
            raise ValueError("No photon histories were stored; request histories and recompute.")
        poly = pv.PolyData(np.array(points), lines=np.array(lines))
        poly.point_data["photon_id"] = np.array(ids)
        poly.point_data["batch_packet_power_W"] = np.array(power)
        poly.field_data["wavelength_nm"] = [self.wavelengths_nm[self.metadata.get("display_ray_band", 0)]]
        return poly

    def save(self, filename):
        paths = {} if self.path_codes is None else {"path_codes": self.path_codes, "path_power": self.path_power,
                                                     "path_rays": self.path_rays}
        _save_arrays(filename, self.mesh, self.metadata, scores=self.scores, surfaces=self.surfaces,
                     balances=self.balances, events=self.events, histories=self.histories,
                     grid_scores=self.grid_scores if self.grid_scores is not None else np.empty(0), **paths)

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            if meta["schema"] != 1:
                raise ValueError("Unsupported optical result schema.")
            result = cls(_load_mesh(z), z["scores"], z["surfaces"], z["balances"], z["events"], meta,
                         z["histories"], z["grid_scores"] if "grid_scores" in z else None)
            if "path_codes" in z:
                result.path_codes, result.path_power, result.path_rays = (z["path_codes"], z["path_power"],
                                                                          z["path_rays"])
            return result

    def export(self, filename):
        """CSV cell averages or VTU; JSON companion always records units, case and diagnostics."""
        path = Path(filename)
        columns = {"domain_id": self.mesh.domains, "volume_m3": self.mesh.volumes}
        for k in ("fluence_rate", "absorbed_power_density"):
            columns[k] = self.values(k)
            columns[k + "_se"] = self.standard_error(k)
            for i, wavelength in enumerate(self.wavelengths_nm):
                columns[f"{k}_{wavelength:g}nm_band"] = self.values(k, i)
                columns[f"{k}_{wavelength:g}nm_band_se"] = self.standard_error(k, i)
        for i, axis in enumerate("xyz"):
            columns["flux_" + axis] = self.values("flux")[:, i]
        if path.suffix.lower() == ".vtu":
            grid = self.mesh.grid.copy()
            for k, v in columns.items():
                grid.cell_data[k] = v
            grid.save(path)
        elif path.suffix.lower() == ".csv":
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["cell_id", "x", "y", "z", *columns])
                for i, center in enumerate(self.mesh.centers):
                    writer.writerow([i, *center, *(v[i] for v in columns.values())])
        else:
            raise ValueError("Optical export supports .csv and .vtu; use save() for complete .npz results.")
        path.with_suffix(".json").write_text(json.dumps({**self.metadata, "diagnostics": self.diagnostics()},
                                                       indent=2), encoding="utf-8")


def fresnel(n1, n2, incidence_radians):
    """Unpolarised Fresnel power reflectance and transmitted angle; None for TIR."""
    _finite([n1, n2, incidence_radians], "Fresnel inputs")
    if n1 <= 0 or n2 <= 0 or not 0 <= incidence_radians < np.pi/2:
        raise ValueError("Require positive indices and incidence in [0, pi/2).")
    s = n1/n2 * np.sin(incidence_radians)
    if s >= 1:
        return 1.0, None
    ct, ci = np.sqrt(1-s*s), np.cos(incidence_radians)
    rs, rp = (n1*ci-n2*ct)/(n1*ci+n2*ct), (n2*ci-n1*ct)/(n2*ci+n1*ct)
    return float((rs*rs+rp*rp)/2), float(np.arcsin(s))


def absorption_from_transmittance(transmittance, path_m, *, nonscattering=False):
    if not nonscattering:
        raise ValueError("Transmission measures extinction; explicitly confirm negligible scattering first.")
    if not 0 < transmittance <= 1 or not math.isfinite(path_m) or path_m <= 0:
        raise ValueError("Require 0<T<=1 and positive finite path length.")
    return -math.log(transmittance)/path_m
