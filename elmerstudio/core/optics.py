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

from . import optical_native

CAPABILITIES = {
    "backend": "elmerstudio-cpu-tracklength-v1",
    "geometry": "conforming linear tetrahedra, SI; include ambient spaces as explicit domains",
    "transport": ["steady", "3D", "unpolarised", "continuous absorption", "multiple scattering",
                  "Snell", "Fresnel", "TIR", "specular", "Lambertian", "surface absorption"],
    "phase_functions": ["isotropic", "HG", "Rayleigh", "tabulated"],
    "fields": ["cell-average scalar fluence rate", "band power fluence rate", "absorbed power density",
               "radiation flux vector", "independent-batch standard error"],
    "parallel": "OpenMP CPU, independent fixed batch streams, thread-count reproducible",
    "unsupported": ["GPU", "polarisation", "coherence", "GRIN", "fluorescence", "moving geometry",
                    "photon time of flight", "complex-index Fresnel"],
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
            raise ValueError(f"{name}: wavelength outside the formula validity range {low:g}-{high:g} nm; "
                             "extrapolation is not permitted.")
        out = evaluate_formula(value["formula"], wavelengths)
        if not np.isfinite(out).all():
            raise ValueError(f"{name}: formula is not finite at a requested wavelength.")
        return out
    a = _finite(value, name)
    if a.ndim == 0:
        return np.full(len(wavelengths), float(a))
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(f"{name}: use a constant or strictly increasing [wavelength_nm, value] pairs.")
    if min(wavelengths) < a[0, 0] or max(wavelengths) > a[-1, 0]:
        raise ValueError(f"{name}: wavelength outside tabulated range; extrapolation is not permitted.")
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
    (domain id; optional on exterior faces). Angular laws: "normal" (collimated along the inward
    normal), "collimated" (along ``direction``, which must enter the medium), "Lambertian" (cosine
    about the inward normal), "isotropic" (uniform over the inward hemisphere).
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

    def validate(self, bands):
        p = _finite(self.power, "Source band powers", 0)
        if p.shape != (bands,):
            raise ValueError(f"{self.name}: each source needs one band-integrated power per wavelength.")
        if self.kind == "surface":
            if not self.boundaries:
                raise ValueError(f"{self.name}: select emitting boundaries for the surface source.")
            if self.angular not in SURFACE_ANGULAR:
                raise ValueError(f"{self.name}: surface angular law must be one of {', '.join(SURFACE_ANGULAR)}.")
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
    """(face ids, emitting cells, inward unit normals, triangle areas) of a surface source.

    Each selected triangle emits into its adjacent cell in ``source.medium``; exterior triangles
    have one cell, so the medium may be omitted there. Ambiguity is an error, never a guess.
    """
    labels = [int(b) for b in source.boundaries]
    missing = sorted(set(labels) - set(mesh.face_labels.tolist()))
    if missing:
        raise ValueError(f"{source.name}: boundaries {missing} are not in the optical mesh.")
    faces = np.flatnonzero(np.isin(mesh.face_labels, labels))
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
    """Explicit diffuse/specular/absorbed fractions; remaining power sees the dielectric interface.

    This is a coating followed by Fresnel, not a measured total BSDF. Same properties on both sides.
    """
    specular: object = 0.0
    diffuse: object = 0.0
    absorption: object = 0.0

    def coefficients(self, wavelengths):
        a = np.column_stack([spectral(getattr(self, k), wavelengths, k)
                             for k in ("specular", "diffuse", "absorption")])
        if np.any(a < 0) or np.any(a.sum(axis=1) > 1):
            raise ValueError("Surface fractions must be nonnegative and sum to at most one.")
        return a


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

    def validate(self):
        self.settings.validate()
        w = _finite(self.wavelengths_nm, "wavelengths")
        if w.ndim != 1 or not len(w) or np.any(w <= 0) or np.any(np.diff(w) <= 0):
            raise ValueError("Wavelengths must be positive and strictly increasing, in nm.")
        if self.bandwidths_nm is not None:
            widths = _finite(self.bandwidths_nm, "spectral bandwidths")
            if widths.shape != w.shape or np.any(widths <= 0) or np.any(
                    w[:-1]+widths[:-1]/2 > w[1:]-widths[1:]/2) or np.any(w-widths/2 <= 0):
                raise ValueError("Spectral bands must have positive widths and nonoverlapping positive ranges.")
        if self.evaluation_grid is not None:
            self.evaluation_grid.validate()
        estimate = self.estimate_resources()
        if estimate["working_memory_bytes"] > self.settings.memory_limit_mb * 1024**2:
            raise ValueError(f"Optical allocation exceeds memory limit: {estimate}")
        if set(self.mesh.domains) != set(self.materials):
            raise ValueError("Assign exactly one optical material to every mesh domain.")
        properties = np.empty((len(w), self.mesh.n_cells, 7))
        tables = []
        offset = 0
        for domain, material in self.materials.items():
            properties[:, self.mesh.domains == domain] = material.coefficients(w)[:, None, :]
            table = material.phase_distribution()
            properties[:, self.mesh.domains == domain, 5:7] = [offset, offset+len(table)]
            tables.extend(table)
            offset += len(table)
        surfaces = np.zeros((len(w), len(self.mesh.faces), 3))
        for label, surface in self.surfaces.items():
            if label not in self.mesh.face_labels:
                raise ValueError(f"Unknown optical surface label: {label}")
            surfaces[:, self.mesh.face_labels == label] = surface.coefficients(w)[:, None, :]
        if not self.sources:
            raise ValueError("Define at least one radiation source.")
        for i, source in enumerate(self.sources):
            source.validate(len(w))
            if source.kind == "surface":
                self.emitters(i)
        if np.any(np.sum([s.power for s in self.sources], axis=0) <= 0):
            raise ValueError("Each wavelength needs positive total source power.")
        exterior = self.mesh.face_ids[self.mesh.neighbours < 0]
        for band in range(len(w)):
            if (not np.any(properties[band, :, 1] > 0)
                    and np.all(surfaces[band, exterior, :2].sum(axis=1) == 1)):
                raise ValueError("Closed non-absorbing reflective domain: no finite steady-state fluence rate.")
        return properties, surfaces, np.asarray(tables, float).reshape(-1, 3)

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
        tally = s.batches * len(self.wavelengths_nm) * ((m.n_cells+voxels) * 5 + len(m.faces) * 5 + 6) * 8
        wave = min(s.threads, s.batches) * (
            s.packets // s.batches * 256 + ((m.n_cells+voxels)*5+len(m.faces)*5)*16)
        properties = len(self.wavelengths_nm)*(m.n_cells*7+len(m.faces)*3)*8
        geometry = sum(a.nbytes for a in (m.points, m.tetrahedra, m.domains, m.volumes, m.centers,
                                         m.planes, m.neighbours, m.face_ids, m.faces, m.face_areas, m.face_labels))
        return {"working_memory_bytes": int(tally*2 + wave + properties + geometry*2
                                             + s.histories*(s.max_events+1)*64),
                "launched_packets": s.packets * len(self.wavelengths_nm),
                "maximum_events": s.packets * len(self.wavelengths_nm) * s.max_events}

    def description(self):
        return {"schema": 1, "backend": CAPABILITIES["backend"], "wavelengths_nm": self.wavelengths_nm,
                "bandwidths_nm": self.bandwidths_nm,
                "evaluation_grid": asdict(self.evaluation_grid) if self.evaluation_grid is not None else None,
                "materials": {str(k): asdict(v) for k, v in self.materials.items()},
                "sources": [asdict(s) for s in self.sources],
                "surfaces": {str(k): asdict(v) for k, v in self.surfaces.items()},
                "settings": asdict(self.settings), "metadata": self.metadata}

    def digest(self):
        h = hashlib.sha256(json.dumps(self.description(), sort_keys=True).encode())
        for a in (self.mesh.points, self.mesh.tetrahedra, self.mesh.domains, self.mesh.face_labels):
            h.update(np.ascontiguousarray(a).tobytes())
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
    powers = np.array([s.power[band] for s in case.sources])
    selected = rng.choice(len(powers), count, p=powers / powers.sum())
    out = np.empty((count, 7))
    cells = np.full(count, -1, np.int64)
    for i, source in enumerate(case.sources):
        rows = np.flatnonzero(selected == i)
        n = len(rows)
        if source.kind == "surface":
            faces, owner, normal, area = case.emitters(i)
            pick = rng.choice(len(faces), n, p=area/area.sum())
            r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
            tri = case.mesh.points[case.mesh.faces[faces[pick]]]
            point = ((1-r1)[:, None]*tri[:, 0] + (r1*(1-r2))[:, None]*tri[:, 1] + (r1*r2)[:, None]*tri[:, 2])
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
                mu = np.sqrt(rng.random(n)) if source.angular == "Lambertian" else 1-rng.random(n)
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
    if np.any(cells < 0):
        raise ValueError("Source samples are outside the optical domain; include an explicit ambient volume.")
    return out, cells


def solve(case: Case, *, cancel=lambda: False, progress=lambda done, total: None):
    """Independent equal-size Monte Carlo batches; cancellation occurs between native waves.

    Each batch estimates the FULL source power. Results average completed batches, with
    standard errors between them. No roulette or ray splitting is used in this backend.
    """
    properties, surfaces, phase_tables = case.validate()
    started = time.perf_counter()
    s, m = case.settings, case.mesh
    records, surface_records, balances, event_records, histories, grid_records = [], [], [], [], [], []
    complete = 0
    # Finish all wavelengths of each batch before publishing partial results.
    for first in range(0, s.batches, s.threads):
        if cancel():
            break
        batches = list(range(first, min(first + s.threads, s.batches)))
        scores_w, faces_w, balance_w, events_w, grids_w = [], [], [], [], []
        for band in range(len(case.wavelengths_nm)):
            inputs = [_launch(case, band, batch) for batch in batches]
            launch = np.concatenate([a for a, _ in inputs])
            cells = np.concatenate([a for _, a in inputs])
            seeds = np.array([np.random.SeedSequence([s.seed, band, b, 1]).generate_state(1, np.uint64)[0]
                              for b in batches], np.uint64)
            count = min(s.histories-len(histories), len(launch)) if band == 0 else 0
            score, sf, eb, events, hist, grid_score = optical_native.run(
                m, properties[band], surfaces[band], launch, cells, seeds, s, count, case.evaluation_grid, phase_tables)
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
                "cancelled": complete != s.batches, "seconds": time.perf_counter() - started,
                "kernel_sha256": hashlib.sha256(Path(optical_native.__file__).with_name(
                    "optical_kernel.cpp").read_bytes()).hexdigest(),
                "estimator": "continuous-absorption track length / tetrahedral volume",
                "units": {"fluence_rate": "W/m^2", "absorbed_power_density": "W/m^3",
                          "flux": "W/m^2", "wavelength": "nm", "coordinates": "m"},
                "representation": "piecewise-constant volume averages; not pointwise radiance",
                "uncertainty": "standard error of independent batches; excludes geometry/discretization error"}
    return OpticalResult(m, np.array(records), np.array(surface_records), np.array(balances),
                         np.array(event_records), metadata, np.array(histories), np.array(grid_records))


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

    def grid_values(self, quantity="fluence_rate"):
        description = self.metadata["case"].get("evaluation_grid")
        if description is None or self.grid_scores is None:
            raise ValueError("No independent evaluation grid was requested.")
        column = {"fluence_rate": 0, "absorbed_power_density": 1}.get(quantity)
        if column is None:
            raise ValueError("Grid quantity must be fluence_rate or absorbed_power_density.")
        a = self.grid_scores[:, :, :, column].sum(axis=1)/EvaluationGrid(**description).volume
        return a.mean(axis=0), a.std(axis=0, ddof=1)/np.sqrt(len(a)) if len(a) > 1 else np.full(a.shape[1:], np.nan)

    def export_grid(self, filename):
        import pyvista as pv
        description = self.metadata["case"].get("evaluation_grid")
        if description is None:
            raise ValueError("No independent evaluation grid was requested.")
        grid = EvaluationGrid(**description)
        image = pv.ImageData(dimensions=np.array(grid.shape)+1, origin=grid.origin, spacing=grid.spacing)
        for name in ("fluence_rate", "absorbed_power_density"):
            mean, se = self.grid_values(name)
            image.cell_data[name] = mean.reshape(grid.shape).ravel(order="F")
            image.cell_data[name+"_se"] = se.reshape(grid.shape).ravel(order="F")
        image.save(filename)
        Path(filename).with_suffix(".json").write_text(json.dumps({
            **self.metadata, "representation": "full-voxel averages, zero contribution outside optical domain; "
            "may span multiple materials; use tetrahedral result for discontinuity-preserving evaluation"}), encoding="utf-8")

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

    def diagnostics(self):
        energy = self.energy_balance()
        unresolved = (energy["event_limited_W"] + energy["numerically_lost_W"]) / energy["emitted_W"]
        return {"execution_complete": not self.metadata["cancelled"],
                "transport_resolved": unresolved <= 1e-8,
                "unresolved_power_fraction": unresolved,
                "uncertainty_available": len(self.scores) >= 4,
                "zero_tally_cells": int(np.count_nonzero(self.values() == 0)),
                "statistical_convergence": "Assess requested observables and their standard errors",
                "spatial_convergence": "Not established by a single calculation",
                "energy": energy, "events": self.events.sum(axis=(0, 1)).tolist()}

    def require_resolved(self):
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

        measurement: "escaped" (exterior transmitted power, default), "incident" (two-sided arrivals,
        repeat visits included), or with a reference ``axis``: "forward"/"backward" (power transmitted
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
        if measurement in ("escaped", "incident"):
            per_face = self.surfaces[:, :, :, 2 if measurement == "escaped" else 0]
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
            # Exterior faces: escape leaves along the owner's outward normal.
            low_high = np.where(exterior, self.surfaces[..., 2], low_high)
            forward = np.where(sign > 0, low_high, high_low)
            backward = np.where(sign > 0, high_low, low_high)
            per_face = {"forward": forward, "backward": backward, "net": forward-backward}[measurement]
        else:
            raise ValueError(f"Unknown detector measurement: {measurement}")
        batch = (per_face[:, :, mask].sum(axis=2) * r).sum(axis=1)
        return {"power": float(batch.mean()), "standard_error": float(batch.std(ddof=1)/np.sqrt(len(batch)))
                if len(batch) > 1 else None, "area_m2": float(self.mesh.face_areas[mask].sum()),
                "measurement": {"escaped": "escaped power", "incident": "two-sided incident crossings",
                                "forward": "transmitted along axis", "backward": "transmitted against axis",
                                "net": "net transmitted along axis"}[measurement]}

    def face_normals(self):
        """Unit normal of every face, pointing out of its lowest-index adjacent cell (the kernel's
        "lower->higher" transmission direction; outward for exterior faces)."""
        cells, sides = np.nonzero(self.mesh.face_ids >= 0)
        faces = self.mesh.face_ids[cells, sides]
        _, first = np.unique(faces, return_index=True)
        return self.mesh.planes[cells[first], sides[first], :3]

    def surface_mesh(self):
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
        for column, name in enumerate(("incident", "absorbed", "escaped", "forward", "backward")[:self.surfaces.shape[-1]]):
            batch = self.surfaces[:, :, selected, column].sum(axis=1)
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
        poly.field_data["wavelength_nm"] = [self.wavelengths_nm[0]]
        return poly

    def save(self, filename):
        _save_arrays(filename, self.mesh, self.metadata, scores=self.scores, surfaces=self.surfaces,
                     balances=self.balances, events=self.events, histories=self.histories,
                     grid_scores=self.grid_scores if self.grid_scores is not None else np.empty(0))

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            if meta["schema"] != 1:
                raise ValueError("Unsupported optical result schema.")
            return cls(_load_mesh(z), z["scores"], z["surfaces"], z["balances"], z["events"], meta, z["histories"],
                       z["grid_scores"] if "grid_scores" in z else None)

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
