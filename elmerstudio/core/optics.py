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
    "phase_functions": ["isotropic", "HG", "Rayleigh"],
    "fields": ["cell-average scalar fluence rate", "band power fluence rate", "absorbed power density",
               "radiation flux vector", "independent-batch standard error"],
    "parallel": "OpenMP CPU, independent fixed batch streams, thread-count reproducible",
    "unsupported": ["GPU", "polarisation", "coherence", "GRIN", "fluorescence", "moving geometry",
                    "photon time of flight", "complex-index Fresnel", "tabulated phase functions"],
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


def spectral(value, wavelengths, name):
    """Scalar or [[wavelength_nm, value], ...]; linear interpolation, no extrapolation."""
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
        return np.column_stack((n, mua, mus, g, np.full(len(n), CAPABILITIES["phase_functions"].index(self.phase))))


@dataclass
class Source:
    """Band-integrated powers, never spectral density. Launch positions must be inside the mesh.

    Position + U*edge_u + V*edge_v + W*edge_w defines the emitting parallelepiped;
    zero edges yield a point, one edge a line, two edges a rectangular surface.
    """
    power: list = field(default_factory=lambda: [1.0])
    position: list = field(default_factory=lambda: [0.5, 0.5, 0.5])
    direction: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    angular: str = "isotropic"
    edge_u: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    edge_v: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    edge_w: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    name: str = "Source"

    def validate(self, bands):
        p = _finite(self.power, "Source band powers", 0)
        if p.shape != (bands,):
            raise ValueError("Each source needs one band-integrated power per wavelength.")
        for name in ("position", "direction", "edge_u", "edge_v", "edge_w"):
            if _finite(getattr(self, name), name).shape != (3,):
                raise ValueError(f"{name} needs three SI components.")
        if self.angular not in ("collimated", "isotropic", "Lambertian"):
            raise ValueError("Source angular model must be collimated, isotropic or Lambertian.")
        if np.linalg.norm(self.direction) == 0:
            raise ValueError("Source direction cannot be zero.")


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

    def validate(self):
        self.settings.validate()
        w = _finite(self.wavelengths_nm, "wavelengths")
        if w.ndim != 1 or not len(w) or np.any(w <= 0) or np.any(np.diff(w) <= 0):
            raise ValueError("Wavelengths must be positive and strictly increasing, in nm.")
        if set(self.mesh.domains) != set(self.materials):
            raise ValueError("Assign exactly one optical material to every mesh domain.")
        properties = np.empty((len(w), self.mesh.n_cells, 5))
        for domain, material in self.materials.items():
            properties[:, self.mesh.domains == domain] = material.coefficients(w)[:, None, :]
        surfaces = np.zeros((len(w), len(self.mesh.faces), 3))
        for label, surface in self.surfaces.items():
            if label not in self.mesh.face_labels:
                raise ValueError(f"Unknown optical surface label: {label}")
            surfaces[:, self.mesh.face_labels == label] = surface.coefficients(w)[:, None, :]
        if not self.sources:
            raise ValueError("Define at least one radiation source.")
        for source in self.sources:
            source.validate(len(w))
        if np.any(np.sum([s.power for s in self.sources], axis=0) <= 0):
            raise ValueError("Each wavelength needs positive total source power.")
        exterior = self.mesh.face_ids[self.mesh.neighbours < 0]
        for band in range(len(w)):
            if (not np.any(properties[band, :, 1] > 0)
                    and np.all(surfaces[band, exterior, :2].sum(axis=1) == 1)):
                raise ValueError("Closed non-absorbing reflective domain: no finite steady-state fluence rate.")
        estimate = self.estimate_resources()
        if estimate["working_memory_bytes"] > self.settings.memory_limit_mb * 1024**2:
            raise ValueError(f"Optical allocation exceeds memory limit: {estimate}")
        return properties, surfaces

    def estimate_resources(self):
        s, m = self.settings, self.mesh
        # Retained independent batch tallies plus one native wave and launch buffers.
        tally = s.batches * len(self.wavelengths_nm) * (m.n_cells * 5 + len(m.faces) * 3 + 6) * 8
        wave = min(s.threads, s.batches) * (s.packets // s.batches * 96 + (m.n_cells*5+len(m.faces)*3)*8)
        return {"working_memory_bytes": int(tally * 2 + wave + s.histories*(s.max_events+1)*32),
                "launched_packets": s.packets * len(self.wavelengths_nm),
                "maximum_events": s.packets * len(self.wavelengths_nm) * s.max_events}

    def description(self):
        return {"schema": 1, "backend": CAPABILITIES["backend"], "wavelengths_nm": self.wavelengths_nm,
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
                   Settings(**info["settings"]), info["metadata"])


def _launch(case, band, batch):
    count = case.settings.packets // case.settings.batches
    rng = np.random.default_rng(np.random.SeedSequence([case.settings.seed, band, batch, 0]))
    powers = np.array([s.power[band] for s in case.sources])
    selected = rng.choice(len(powers), count, p=powers / powers.sum())
    out = np.empty((count, 7))
    for i, source in enumerate(case.sources):
        rows = np.flatnonzero(selected == i)
        n = len(rows)
        out[rows, :3] = np.asarray(source.position) + rng.random((n, 3)) @ np.array(
            [source.edge_u, source.edge_v, source.edge_w])
        axis = np.array(source.direction, float)
        axis /= np.linalg.norm(axis)
        d = np.tile(axis, (n, 1))
        if source.angular != "collimated":
            mu = (2*rng.random(n)-1) if source.angular == "isotropic" else np.sqrt(rng.random(n))
            phi = 2*np.pi*rng.random(n)
            u = np.cross(axis, [1, 0, 0] if abs(axis[2]) > 0.9 else [0, 0, 1])
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            d = mu[:, None]*axis + np.sqrt(1-mu*mu)[:, None]*(
                np.cos(phi)[:, None]*u + np.sin(phi)[:, None]*v)
        out[rows, 3:6] = d
    out[:, 6] = powers.sum() / count
    cells = case.mesh.locate(out[:, :3])
    if np.any(cells < 0):
        raise ValueError("Source samples are outside the optical domain; include an explicit ambient volume.")
    return out, cells


def solve(case: Case, *, cancel=lambda: False, progress=lambda done, total: None):
    """Independent equal-size Monte Carlo batches; cancellation occurs between native waves.

    Each batch estimates the FULL source power. Results average completed batches, with
    standard errors between them. No roulette or ray splitting is used in this backend.
    """
    properties, surfaces = case.validate()
    started = time.perf_counter()
    s, m = case.settings, case.mesh
    records, surface_records, balances, event_records, histories = [], [], [], [], []
    complete = 0
    # Finish all wavelengths of each batch before publishing partial results.
    for first in range(0, s.batches, s.threads):
        if cancel():
            break
        batches = list(range(first, min(first + s.threads, s.batches)))
        scores_w, faces_w, balance_w, events_w = [], [], [], []
        for band in range(len(case.wavelengths_nm)):
            inputs = [_launch(case, band, batch) for batch in batches]
            launch = np.concatenate([a for a, _ in inputs])
            cells = np.concatenate([a for _, a in inputs])
            seeds = np.array([np.random.SeedSequence([s.seed, band, b, 1]).generate_state(1, np.uint64)[0]
                              for b in batches], np.uint64)
            count = min(s.histories, len(launch)) if first == 0 and band == 0 else 0
            score, sf, eb, events, hist = optical_native.run(m, properties[band], surfaces[band],
                                                           launch, cells, seeds, s, count)
            scores_w.append(score)
            faces_w.append(sf)
            balance_w.append(eb)
            events_w.append(events)
            if count:
                histories.extend(hist)
        records.extend(np.stack(scores_w, axis=1))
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
                         np.array(event_records), metadata, np.array(histories))


def _save_arrays(filename, mesh, metadata, **arrays):
    with open(filename, "wb") as f:
        np.savez_compressed(f, points=mesh.points, tetrahedra=mesh.tetrahedra, domains=mesh.domains,
                            faces=mesh.faces, face_labels=mesh.face_labels,
                            metadata=json.dumps(metadata), **arrays)


def _load_mesh(z):
    return OpticalMesh(z["points"], z["tetrahedra"], z["domains"], z["faces"], z["face_labels"])


class OpticalResult:
    def __init__(self, mesh, scores, surfaces, balances, events, metadata, histories):
        self.mesh, self.scores, self.surfaces = mesh, scores, surfaces
        self.balances, self.events, self.metadata, self.histories = balances, events, metadata, histories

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

    def detector(self, labels, response=None, escaped_only=True):
        """Non-perturbing surface tally, W; default detects power escaping exterior faces.

        Internal incident tallies count repeated visits from both sides, not net transmitted power.
        Response is dimensionless per-band efficiency (or A/W for photocurrent, explicitly labelled by caller).
        """
        mask = np.isin(self.mesh.face_labels, labels)
        if not mask.any() or not set(labels).issubset(set(self.mesh.face_labels)):
            raise ValueError("Detector refers to absent boundary labels.")
        r = np.ones(len(self.wavelengths_nm)) if response is None else _finite(response, "detector response", 0)
        if r.shape != (len(self.wavelengths_nm),):
            raise ValueError("Detector response needs one value per spectral band.")
        batch = (self.surfaces[:, :, mask, 2 if escaped_only else 0].sum(axis=2) * r).sum(axis=1)
        return {"power": float(batch.mean()), "standard_error": float(batch.std(ddof=1)/np.sqrt(len(batch)))
                if len(batch) > 1 else None, "area_m2": float(self.mesh.face_areas[mask].sum()),
                "measurement": "escaped power" if escaped_only else "two-sided incident crossings"}

    def save(self, filename):
        _save_arrays(filename, self.mesh, self.metadata, scores=self.scores, surfaces=self.surfaces,
                     balances=self.balances, events=self.events, histories=self.histories)

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            if meta["schema"] != 1:
                raise ValueError("Unsupported optical result schema.")
            return cls(_load_mesh(z), z["scores"], z["surfaces"], z["balances"], z["events"], meta, z["histories"])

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
