"""Massless pathlines on a fixed finite-element mesh. All public coordinates and times are SI.

No Qt dependency. A MeshField owns its VTK locators and must only be used by one thread.
The solution adapter evaluates existing result expressions at nodes, then interpolates with
the containing cell's shape functions (not nearest neighbours or a triangulated point cloud).
"""
from __future__ import annotations

import csv
import json
import math
import time as clock
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


STATUSES = ("outlet", "open_boundary", "max_time", "end_of_data", "wall", "stagnated",
            "numerical_failure", "cancelled")
SAMPLE_COLUMNS = ("particle_id", "sample_index", "release_time", "time", "elapsed_time",
                  "x", "y", "z", "vx", "vy", "vz", "speed", "path_length", "statistical_weight")


def _points(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Coordinates must be a nonempty finite N x 2 or N x 3 array (metres).")
    return np.column_stack((p, np.zeros(len(p)))) if p.shape[1] == 2 else p.copy()


class MeshField:
    """Cached spatial search, finite-element interpolation and linear physical-time interpolation.

    ``loader(frame)`` returns N x (3 + n_scalars) nodal values: velocity followed by scalars.
    ``times=None`` means stationary. Boundary grid cells carry integer ``bnd`` labels.
    Unlabelled exterior faces are retained with label -1; material interfaces are not exits.
    """

    def __init__(self, grid, loader, *, times=None, boundary=None, scalars=(), metadata=None):
        import vtk
        import pyvista as pv
        self.grid = grid.copy(deep=True)
        if not self.grid.n_cells or not self.grid.n_points:
            raise ValueError("Particle tracing needs a nonempty volume or planar mesh.")
        self.dimension = self.grid.GetCell(0).GetCellDimension()
        if self.dimension not in (2, 3):
            raise ValueError("Particle tracing supports 2D and 3D meshes.")
        if any(self.grid.GetCell(i).GetCellDimension() != self.dimension for i in range(self.grid.n_cells)):
            raise ValueError("The bulk mesh must not contain mixed spatial dimensions.")
        self.length = float(np.linalg.norm(np.ptp(self.grid.points, axis=0)))
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("The tracing mesh has zero or invalid extent.")
        self.loader, self.scalars = loader, tuple(scalars)
        if len(set(self.scalars)) != len(self.scalars):
            raise ValueError("Integrated scalar names must be unique.")
        self.metadata = dict(metadata or {})
        self.times = None if times is None else np.asarray(times, float)
        if self.times is not None and (self.times.ndim != 1 or len(self.times) < 2
                                      or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Transient tracing needs at least two strictly increasing saved physical times.")
        self._frames = OrderedDict()
        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(self.grid)
        self.locator.BuildLocator()
        self._cell = vtk.vtkGenericCell()
        self._pc = [0.0] * 3
        self._weights = [0.0] * self.grid.GetMaxCellSize()
        self._sub = vtk.reference(0)
        self._cell_nodes = np.empty((self.grid.n_cells, len(self._weights)), dtype=np.int64)
        self._cell_sizes = np.empty(self.grid.n_cells, dtype=int)
        # A chord with both ends in one convex (linear simplex) cell cannot cross an exterior face.
        self._convex = np.isin(np.asarray(self.grid.celltypes), (vtk.VTK_TRIANGLE, vtk.VTK_TETRA))

        # Match complete FE faces, including midside nodes, so internal material interfaces disappear.
        labels = {}
        if boundary is not None and boundary.n_cells:
            if boundary.n_points != self.grid.n_points or not np.allclose(boundary.points, self.grid.points,
                                                                         rtol=0, atol=self.length * 1e-12):
                raise ValueError("Boundary and bulk grids must use the same point numbering.")
            if "bnd" not in boundary.cell_data:
                raise ValueError("Boundary cells need integer 'bnd' labels.")
            source_labels = np.asarray(boundary.cell_data["bnd"])
            for i in range(boundary.n_cells):
                c = boundary.GetCell(i)
                labels[tuple(sorted(c.GetPointId(j) for j in range(c.GetNumberOfPoints())))] = int(
                    source_labels[i])
        faces = {}
        for i in range(self.grid.n_cells):
            cell = self.grid.GetCell(i)
            ids = [cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())]
            self._cell_nodes[i] = ids[0]
            self._cell_nodes[i, :len(ids)] = ids
            self._cell_sizes[i] = len(ids)
            center = np.mean([cell.GetPoints().GetPoint(j) for j in range(cell.GetNumberOfPoints())], axis=0)
            for j in range(cell.GetNumberOfEdges() if self.dimension == 2 else cell.GetNumberOfFaces()):
                face = cell.GetEdge(j) if self.dimension == 2 else cell.GetFace(j)
                ids = tuple(face.GetPointId(k) for k in range(face.GetNumberOfPoints()))
                key = tuple(sorted(ids))
                if key in faces:
                    faces[key] = None
                else:
                    faces[key] = (face.GetCellType(), ids, center.copy())
        cells, types, bids, centers = [], [], [], []
        for key, face in faces.items():
            if face is not None:
                vt, ids, center = face
                if vt == 8:  # vtkTessellatorFilter does not accept voxel-face pixels.
                    vt, ids = 9, tuple(ids[k] for k in (0, 1, 3, 2))
                cells.extend((len(ids), *ids))
                types.append(vt)
                bids.append(labels.get(key, -1))
                centers.append(center)
        if not cells:
            raise ValueError("No exterior mesh boundary found.")
        self.boundary = pv.UnstructuredGrid(np.array(cells), np.array(types, np.uint8), self.grid.points.copy())
        self.boundary.cell_data["bnd"] = np.array(bids, int)
        self._boundary_labels = np.array(bids, int)
        self._inside_centers = np.asarray(centers)
        self.boundary_locator = vtk.vtkStaticCellLocator()
        self.boundary_locator.SetDataSet(self.boundary)
        self.boundary_locator.BuildLocator()
        self._hit_cell = vtk.vtkGenericCell()
        self._hit_fraction, self._hit_sub, self._hit_id = vtk.reference(0.0), vtk.reference(0), vtk.reference(0)
        self._hit_x, self._hit_pc = [0.0] * 3, [0.0] * 3

        # Lipschitz lower bound on distance from any point of a linear cell to the exterior boundary:
        # max_v dist(v) - diam(cell). Chords shorter than this cannot cross a boundary face.
        closest, cid, sub, d2 = [0.0] * 3, vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        node_distance = np.empty(self.grid.n_points)
        for k, point in enumerate(self.grid.points):
            self.boundary_locator.FindClosestPoint(point, closest, self._hit_cell, cid, sub, d2)
            node_distance[k] = math.sqrt(float(d2))
        linear = np.isin(np.asarray(self.grid.celltypes), (vtk.VTK_TRIANGLE, vtk.VTK_QUAD, vtk.VTK_PIXEL,
                                                           vtk.VTK_TETRA, vtk.VTK_HEXAHEDRON, vtk.VTK_VOXEL,
                                                           vtk.VTK_WEDGE, vtk.VTK_PYRAMID))
        mask = np.arange(self._cell_nodes.shape[1]) < self._cell_sizes[:, None]
        nodes = self.grid.points[self._cell_nodes]
        lo = np.where(mask[..., None], nodes, np.inf).min(axis=1)
        hi = np.where(mask[..., None], nodes, -np.inf).max(axis=1)
        diameter = np.linalg.norm(hi - lo, axis=1)
        far = np.where(mask, node_distance[self._cell_nodes], -np.inf).max(axis=1)
        self._clearance = np.where(linear, (far - diameter) * (1 - 1e-9) - self.length * 1e-12, -np.inf)

        # Vectorised point location for linear simplices (planar xy triangles, tetrahedra).
        self._simplex_inverse, self._plane_z = None, 0.0
        z = self.grid.points[:, 2]
        self._dimension_axes = self.dimension
        simplex_type = vtk.VTK_TRIANGLE if self.dimension == 2 else vtk.VTK_TETRA
        self._simplex = np.asarray(self.grid.celltypes) == simplex_type
        if self._simplex.any() and (self.dimension == 3 or np.ptp(z) == 0):
            self._plane_z = float(z[0])
            d = self.dimension
            v = self.grid.points[self._cell_nodes[:, :d + 1]][:, :, :d]
            edges = np.transpose(v[:, 1:] - v[:, :1], (0, 2, 1))
            det = np.linalg.det(edges)
            scale = np.maximum(diameter, 1e-300) ** d
            self._simplex &= np.abs(det) > 1e-12 * scale
            matrices = np.where(self._simplex[:, None, None], edges, np.eye(d))
            self._simplex_inverse = np.linalg.inv(matrices)
        else:
            self._simplex[:] = False

    @classmethod
    def from_solution(cls, solution, velocity="spf.u_vec", scalars=None):
        """Adapt an ElmerStudio Solution; scalar mapping is {export_name: result_expression}."""
        if getattr(solution, "moving", False):
            raise ValueError("Particle tracing does not yet support moving or remeshed solutions.")
        if solution.kind not in ("study.stationary", "study.time"):
            raise ValueError("Select a stationary or time-dependent solution, not a frequency/eigenvalue dataset.")
        if solution.meta.get("axi"):
            raise ValueError("Axisymmetric tracing is not yet supported; use a Cartesian 2D/3D solution.")
        if not solution.frames:
            raise ValueError("The selected solution has no saved velocity frames.")
        exprs = dict(scalars or {})
        grid, bnd = solution.bulk_grid().copy(), solution.boundary_grid().copy()
        fluid_domains = (solution.meta.get("var_domains") or {}).get("velocity")
        if fluid_domains and velocity == "spf.u_vec":
            # Keep the original point table: loaders and boundary numbering stay aligned.
            grid = solution.topo._grid({d: blocks for d, blocks in solution.topo.bulk.items()
                                        if d in fluid_domains}, "dom")
        grid.points = np.asarray(grid.points, float) * solution.scale
        bnd.points = np.asarray(bnd.points, float) * solution.scale

        def load(i):
            v = np.asarray(solution.evaluate_vector(velocity, i), float)
            cols = [v] + [np.asarray(solution.evaluate(e, i), float)[:, None] for e in exprs.values()]
            return np.column_stack(cols)

        times = None
        if solution.kind == "study.time":
            times = solution.meta.get("times")
            if times is None or len(times) != len(solution.frames):
                raise ValueError("Every transient frame must have an explicit saved physical time in metadata.")
        return cls(grid, load, times=times, boundary=bnd, scalars=exprs,
                   metadata={"source": str(solution.folder), "velocity": velocity, "scalars": exprs,
                             "scalar_units": {k: solution.describe(e)[1] for k, e in exprs.items()},
                             "solution": solution.meta, "mesh_points": grid.n_points, "mesh_cells": grid.n_cells,
                             "fluid_domains": fluid_domains if velocity == "spf.u_vec" else None,
                             "coordinate_unit": "m", "time_unit": "s",
                             "interpretation": "Deterministic passive transport in the resolved/mean velocity field; "
                                               "no turbulent dispersion, diffusion, inertia or particle feedback."})

    def frame(self, i):
        if i not in self._frames:
            a = np.asarray(self.loader(int(i)), float)
            if a.shape != (self.grid.n_points, 3 + len(self.scalars)):
                raise ValueError(f"Frame {i}: expected N x {3 + len(self.scalars)} nodal field values, got {a.shape}.")
            self._frames[i] = a.copy()
            while len(self._frames) > 2:
                self._frames.popitem(last=False)
        self._frames.move_to_end(i)
        return self._frames[i]

    def sample(self, points, times, return_cells=False, hint=None):
        """N x (velocity, scalars); outside points/undefined fields are NaN, never extrapolated.

        With ``return_cells`` also return the containing cell id of each point (-1 outside).
        ``hint`` holds a likely containing cell per point (e.g. the previous one); it only speeds up the search."""
        p = np.asarray(points, float)
        if not len(p):
            empty = np.empty((0, 3 + len(self.scalars)))
            return (empty, np.empty(0, int)) if return_cells else empty
        p = _points(p)
        t = np.broadcast_to(np.asarray(times, float), (len(p),))
        if not np.isfinite(t).all():
            raise ValueError("Sampling times must be finite.")
        if self.times is not None and (np.any(t < self.times[0]) or np.any(t > self.times[-1])):
            raise ValueError("Cannot extrapolate velocity beyond the saved transient time range.")
        lo = np.zeros(len(p), int) if self.times is None else np.clip(
            np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        out = np.full((len(p), 3 + len(self.scalars)), np.nan)
        found, all_weights = self._locate(p, hint)
        for fi in np.unique(lo):
            a = self.frame(int(fi))
            b = a if self.times is None else self.frame(int(fi + 1))
            selected = np.flatnonzero(lo == fi)
            cell_ids, weights = found[selected], all_weights[selected]
            valid = cell_ids >= 0
            indices, w = self._cell_nodes[cell_ids[valid]], weights[valid]
            va = np.einsum("ni,nij->nj", w, a[indices])
            if self.times is None:
                out[selected[valid]] = va
            else:
                alpha = ((t[selected[valid]] - self.times[fi]) / (self.times[fi + 1] - self.times[fi]))[:, None]
                vb = np.einsum("ni,nij->nj", w, b[indices])
                out[selected[valid]] = (1 - alpha) * va + alpha * vb
        return (out, found) if return_cells else out

    def _locate(self, p, hint=None):
        """Containing cell ids (-1 outside) and FE interpolation weights for points p."""
        cell_ids = np.full(len(p), -1, dtype=int)
        weights = np.zeros((len(p), len(self._weights)))
        todo = np.ones(len(p), bool)
        if hint is not None and self._simplex_inverse is not None:
            hint = np.asarray(hint, int)
            candidates = np.flatnonzero((hint >= 0) & self._simplex[np.maximum(hint, 0)])
            if len(candidates):
                c = hint[candidates]
                d = self._dimension_axes
                rel = (p[candidates] - self.grid.points[self._cell_nodes[c, 0]])[:, :d]
                lam = np.einsum("nij,nj->ni", self._simplex_inverse[c], rel)
                bary = np.column_stack((1 - lam.sum(axis=1), lam))
                inside = (bary >= 0).all(axis=1)
                if d == 2:
                    inside &= np.abs(p[candidates, 2] - self._plane_z) <= self.length * 1e-12
                rows = candidates[inside]
                cell_ids[rows] = c[inside]
                weights[rows, :d + 1] = bary[inside]
                todo[rows] = False
        for j in np.flatnonzero(todo):
            cid = self.locator.FindCell(p[j], 0.0, self._cell, self._sub, self._pc, self._weights)
            if cid >= 0:
                cell_ids[j] = cid
                weights[j, :self._cell_sizes[cid]] = self._weights[:self._cell_sizes[cid]]
        return cell_ids, weights

    def hydraulic_residence_time(self, outlets):
        """Nominal V/Q for a stationary field: domain volume (area per unit depth in 2D) over outlet outflow.

        Q integrates u.n over the selected outlet faces with the face-midpoint rule (velocity sampled just inside)."""
        if self.times is not None or not outlets:
            return None
        sizes = self.grid.compute_cell_sizes(length=False, area=self.dimension == 2, volume=self.dimension == 3)
        volume = float(np.sum(np.abs(sizes.cell_data["Area" if self.dimension == 2 else "Volume"])))
        chosen = np.flatnonzero(np.isin(self._boundary_labels, list(outlets)))
        if not len(chosen):
            return None
        faces = self.boundary.extract_cells(chosen)
        measure = faces.compute_cell_sizes(length=self.dimension == 2, area=self.dimension == 3, volume=False)
        measure = np.abs(measure.cell_data["Length" if self.dimension == 2 else "Area"])
        centers = faces.cell_centers().points
        normals = []
        for k in range(faces.n_cells):
            pts = faces.get_cell(k).points
            if self.dimension == 2:
                tangent = pts[1] - pts[0]
                n = np.array([tangent[1], -tangent[0], 0.0])
            else:
                n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            n /= np.linalg.norm(n)
            if np.dot(centers[k] - self._inside_centers[chosen[k]], n) < 0:
                n = -n
            normals.append(n)
        normals = np.asarray(normals)
        nudge = centers - normals * self.length * 1e-6
        velocity = self.sample(nudge, 0.0)[:, :3]
        flux = float(np.nansum(np.einsum("ij,ij->i", velocity, normals) * measure))
        if not np.isfinite(flux) or flux <= 0:
            return None
        return {"volume": volume, "outflow": flux, "time": volume / flux,
                "units": "m^2, m^2/s (per unit depth)" if self.dimension == 2 else "m^3, m^3/s"}

    def hit(self, start, end):
        """First exterior FE face intersected by a segment, even if its endpoint is back inside."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        d = end - start
        length = math.sqrt(float(d @ d))
        if length == 0:
            return None
        # vtkLine's intersection algebra treats very short segments as degenerate.
        # Extend only the geometric query, then discard intersections beyond the real segment.
        extension = max(1.0, self.length * 1e-3 / length)
        query_end = start + d * extension
        f, sub, cid = self._hit_fraction, self._hit_sub, self._hit_id
        x, pc = self._hit_x, self._hit_pc
        ok = self.boundary_locator.IntersectWithLine(
            start, query_end, self.length * 1e-12, f, x, pc, sub, cid, self._hit_cell)
        if ok and float(f) * extension <= 1 + self.length * 1e-12 / length:
            return min(1.0, float(f) * extension), np.array(x), int(self._boundary_labels[int(cid)])
        return None


@dataclass
class Release:
    positions: np.ndarray
    times: np.ndarray | float = 0.0
    weights: np.ndarray | float = 1.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.positions = _points(self.positions)
        self.times = np.broadcast_to(np.asarray(self.times, float), (len(self.positions),)).copy()
        self.weights = np.broadcast_to(np.asarray(self.weights, float), (len(self.positions),)).copy()
        if not np.isfinite(self.times).all() or not np.isfinite(self.weights).all() or np.any(self.weights < 0):
            raise ValueError("Release times and nonnegative statistical weights must be finite.")
        if not np.any(self.weights > 0):
            raise ValueError("At least one particle must have positive statistical weight.")


def release_times(start=0.0, duration=0.0, frequency=1.0):
    """Inclusive pulse schedule; count means particles PER pulse, frequency is pulses/second."""
    if not np.isfinite([start, duration, frequency]).all() or duration < 0 or frequency <= 0:
        raise ValueError("Injection duration must be nonnegative and frequency must be positive (Hz).")
    return start + np.arange(int(math.floor(duration * frequency + 1e-12)) + 1) / frequency


def make_release(field, *, mode="point", count=100, point=(0, 0, 0), end=(1, 0, 0),
                 boundaries=(), distribution="uniform", seed=0, start=0.0, duration=0.0,
                 frequency=1.0, filename=None):
    """Point, line, box region, selected boundary/surface or CSV (x,y[,z], metres) release.

    Boundary uniform/random samples represent area, flux samples represent inward volume flux.
    All have equal weights within a pulse. Uniform/random RTD is an area distribution, NOT a
    volumetric RTD unless weighted separately. Box regions reject points outside the mesh.
    """
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("Number of particles per pulse must be a positive integer.")
    if mode not in ("point", "line", "region", "boundary", "file"):
        raise ValueError(f"Unknown release mode: {mode}")
    if distribution not in ("uniform", "random", "flux"):
        raise ValueError(f"Unknown release distribution: {distribution}")
    if distribution == "flux" and mode != "boundary":
        raise ValueError("Flow-weighted release requires selected boundaries.")
    schedule = release_times(start, duration, frequency)
    if field.times is not None and (schedule[0] < field.times[0] or schedule[-1] > field.times[-1]):
        raise ValueError("All injection pulses must lie within the saved transient time range.")
    rng = np.random.default_rng(seed)
    p0, p1 = _points([point])[0], _points([end])[0]

    def seed_values(points, time):
        values = field.sample(points, time)
        valid = np.isfinite(values).all(axis=1)
        if any(field.locator.FindCell(p) >= 0 for p in points[~valid]):
            raise ValueError("Velocity or an integrated scalar is undefined inside the selected release region.")
        return values, valid

    surface = None
    if mode == "boundary":
        unknown = set(boundaries) - set(map(int, field.boundary.cell_data["bnd"]))
        if unknown:
            raise ValueError(f"Release boundary IDs absent from the exterior mesh: {sorted(unknown)}")
        chosen = np.isin(field.boundary.cell_data["bnd"], list(boundaries))
        if not chosen.any():
            raise ValueError("Select at least one exterior release boundary.")
        surface = field.boundary.extract_cells(np.flatnonzero(chosen))
        surface.cell_data["_parent"] = np.flatnonzero(chosen)
        # Tessellation is used only for seeding area quadrature; tracking uses original FE cells.
        surface = surface.tessellate(max_n_subdivide=3).extract_surface()
        surface = surface.triangulate() if field.dimension == 3 else surface
        pieces, normals, measures, parents = [], [], [], []
        for i in range(surface.n_cells):
            c = surface.GetCell(i)
            q = np.array([c.GetPoints().GetPoint(j) for j in range(c.GetNumberOfPoints())])
            if len(q) not in (2, 3):
                raise ValueError("Release boundary tessellation must contain lines or triangles.")
            tangent = q[1] - q[0]
            normal = np.cross(tangent, q[2] - q[0]) if len(q) == 3 else np.cross(tangent, [0, 0, 1])
            measure = np.linalg.norm(normal) / (2 if len(q) == 3 else 1)
            if measure <= 0:
                continue
            normal /= np.linalg.norm(normal)
            parent = int(surface.cell_data["_parent"][i])
            if np.dot(normal, field._inside_centers[parent] - q.mean(axis=0)) < 0:
                normal *= -1
            pieces.append(q)
            normals.append(normal)
            measures.append(measure)
            parents.append(parent)
        if not pieces:
            raise ValueError("Release boundaries have zero measure.")
        measures = np.array(measures)
        cumulative = np.cumsum(measures) / sum(measures)
    if mode == "file":
        a = np.genfromtxt(filename, delimiter=",", names=True, dtype=float, encoding="utf-8")
        if a.dtype.names is None or not {"x", "y"}.issubset(a.dtype.names):
            raise ValueError("Release CSV requires x,y columns and optional z, in metres.")
        imported = _points(np.column_stack([np.atleast_1d(a[k]) for k in ("x", "y", "z") if k in a.dtype.names]))
    batches = []
    for t in schedule:
        flux_bound = None
        if distribution == "flux":
            fi = 0 if field.times is None else int(np.clip(
                np.searchsorted(field.times, t) - 1, 0, len(field.times) - 2))
            frames = (fi,) if field.times is None else (fi, fi + 1)
            vmax = 0.0
            for k in frames:
                speeds = np.linalg.norm(field.frame(k)[:, :3], axis=1)
                finite = speeds[np.isfinite(speeds)]
                if len(finite):
                    vmax = max(vmax, float(finite.max()))
            # Conservative bound for linear/quadratic FE shape functions (|N_i| <= 1).
            flux_bound = vmax * field.grid.GetMaxCellSize()
            if flux_bound <= 0:
                raise ValueError("No finite inward velocity on the release boundaries.")
        if mode == "point":
            points = np.tile(p0, (count, 1))
        elif mode == "line":
            u = (np.arange(count) + 0.5) / count if distribution == "uniform" else rng.random(count)
            points = p0 + u[:, None] * (p1 - p0)
        elif mode == "file":
            points = imported.copy()
        else:
            accepted = []
            total = 0
            region_shift = rng.random(3)
            for attempt in range(100):
                n = max(32, 2 * (count - total))
                if mode == "boundary" and distribution == "uniform":
                    n = count - total
                if mode == "region":
                    if np.any(p1 < p0) or not np.any(p1 > p0):
                        raise ValueError("Region end must be above its start and have positive extent.")
                    if distribution == "uniform":
                        sequence = np.arange(attempt * n, (attempt + 1) * n)[:, None] + 0.5
                        q = p0 + np.mod(sequence * np.sqrt([2, 3, 5]) + region_shift, 1) * (p1 - p0)
                    else:
                        q = rng.uniform(p0, p1, (n, 3))
                    values, keep = seed_values(q, t)
                else:
                    u = rng.random(n)
                    if distribution == "uniform":
                        u = (np.arange(n) + 0.5) / n
                    idx = np.searchsorted(cumulative, u)
                    q, ns = [], []
                    for qi, j in enumerate(idx):
                        poly = pieces[j]
                        a, b = rng.random(2)
                        if distribution == "uniform":
                            before = cumulative[j - 1] if j else 0
                            a = (u[qi] - before) / (cumulative[j] - before)
                            b = ((qi + 0.5) * (math.sqrt(5) - 1) / 2) % 1
                        if len(poly) == 3:
                            a = math.sqrt(a)
                            x = (1 - a) * poly[0] + a * (1 - b) * poly[1] + a * b * poly[2]
                        else:
                            x = poly[0] + a * (poly[1] - poly[0])
                        # Project the tessellated sample to its original (possibly curved) FE face.
                        import vtk
                        cell = field.boundary.GetCell(parents[j])
                        closest, pc, d2, sub = [0.0] * 3, [0.0] * 3, vtk.reference(0.0), vtk.reference(0)
                        w = [0.0] * cell.GetNumberOfPoints()
                        cell.EvaluatePosition(x, closest, sub, pc, d2, w)
                        cell.EvaluateLocation(sub, pc, closest, w)
                        x = np.asarray(closest)
                        x = x + (field._inside_centers[parents[j]] - x) * 1e-7
                        q.append(x)
                        ns.append(normals[j])
                    q = np.asarray(q)
                    values, keep = seed_values(q, t)
                    if distribution == "flux":
                        flux = np.maximum(0, np.einsum("ij,ij->i", values[:, :3], ns))
                        if np.any(flux[keep] > flux_bound * (1 + 1e-10)):
                            raise ValueError("Flux rejection bound exceeded; unsupported shape functions.")
                        keep &= rng.random(n) * flux_bound < flux
                accepted.extend(q[keep])
                total = len(accepted)
                if total >= count:
                    break
            if total < count:
                raise ValueError(f"Only {total}/{count} valid injection points found; check region/inward flow.")
            points = np.array(accepted[:count])
        if not np.isfinite(field.sample(points, t)).all():
            raise ValueError("Release points lie outside the fluid mesh or in an undefined field.")
        batches.append(points)
    positions = np.vstack(batches)
    return Release(positions, np.repeat(schedule, [len(b) for b in batches]), 1.0,
                   {"mode": mode, "distribution": distribution, "seed": int(seed), "start": start,
                    "duration": duration, "frequency": frequency, "count_per_pulse": len(batches[0]),
                    "boundaries": list(map(int, boundaries)),
                    "weight_interpretation": "equal inward-flux parcels" if distribution == "flux"
                    else "equal spatial samples (not flux weighted)"})


@dataclass
class TrackingSettings:
    max_time: float = 100.0
    max_step: float = 0.1
    min_step: float = 1e-12
    rtol: float = 1e-5
    atol: float = 1e-8
    stagnation_speed: float = 1e-12
    max_steps: int = 100000
    outlets: tuple[int, ...] = ()
    walls: tuple[int, ...] = ()

    def validate(self):
        for k in ("max_time", "max_step", "min_step", "rtol", "atol"):
            if not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError(f"{k} must be finite and positive.")
        if self.min_step > self.max_step or self.max_steps <= 0:
            raise ValueError("min_step must not exceed max_step; max_steps must be positive.")
        if not np.isfinite(self.stagnation_speed) or self.stagnation_speed < 0:
            raise ValueError("stagnation_speed must be finite and nonnegative.")
        if set(self.outlets) & set(self.walls):
            raise ValueError("A boundary cannot be both an outlet and a wall.")


@dataclass
class Trajectory:
    particle_id: int
    release_time: float
    statistical_weight: float
    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    path_length: np.ndarray
    integrals: dict[str, np.ndarray]
    status: str
    boundary: int | None = None
    diagnostic: str = ""

    @property
    def residence_time(self):
        return float(self.time[-1] - self.release_time)

    def summary(self):
        return {"particle_id": self.particle_id,
                **dict(zip(("initial_x", "initial_y", "initial_z"), map(float, self.position[0]))),
                **dict(zip(("final_x", "final_y", "final_z"), map(float, self.position[-1]))),
                "release_time": self.release_time, "termination_time": float(self.time[-1]),
                "residence_time": self.residence_time, "path_length": float(self.path_length[-1]),
                "termination_status": self.status, "termination_boundary": self.boundary,
                "statistical_weight": self.statistical_weight, "diagnostic": self.diagnostic,
                **{f"integral_{k}": float(v[-1]) for k, v in self.integrals.items()}}


@dataclass
class TraceResult:
    trajectories: list[Trajectory]
    metadata: dict

    def statistics(self, bins=20, *, integral=None):
        """Outlet-conditional residence time or named exposure distribution, weighted by ALL releases."""
        if bins <= 0:
            raise ValueError("Histogram bin count must be positive.")
        if integral is not None and any(integral not in p.integrals or
                                         not np.isfinite(p.integrals[integral][-1]) for p in self.trajectories):
            raise ValueError(f"Undefined trajectory integral: {integral}")
        total = sum(p.statistical_weight for p in self.trajectories)
        complete = [p for p in self.trajectories if p.status == "outlet" and p.statistical_weight > 0]
        recovered = sum(p.statistical_weight for p in complete)
        fractions = {s: sum(p.statistical_weight for p in self.trajectories if p.status == s) / total
                     for s in STATUSES}
        out = {"released_weight": total, "outlet_weight": recovered, "outlet_recovery_fraction": recovered / total,
               "incomplete_fraction": 1 - recovered / total, "status_fractions": fractions,
               "counts": dict(Counter(p.status for p in self.trajectories)),
               "mean": None, "median": None, "std": None, "min": None, "max": None, "percentiles": {},
               "bin_edges": [], "histogram_weight": [], "pdf": [], "cdf": [],
               "normalisation": "All released statistical weight; moments conditional on recovered outlets only.",
               "hydraulic_residence_time": (self.metadata.get("hydraulic_residence") or {}).get("time")}
        if not complete:
            return out
        t = np.array([p.residence_time if integral is None else p.integrals[integral][-1] for p in complete])
        w = np.array([p.statistical_weight for p in complete])
        idx = np.argsort(t)
        quant = np.cumsum(w[idx]) / recovered
        percentiles = {str(q): float(t[idx[min(np.searchsorted(quant, q / 100), len(idx) - 1)]])
                       for q in (5, 10, 25, 50, 75, 90, 95, 99)}
        mean = float(np.average(t, weights=w))
        lo, hi = float(t.min()), float(t.max())
        # Nearly identical transit times can have fewer representable values
        # than the requested bins. Collapse repeated edges without altering
        # the samples, their weight, or any of the distribution moments.
        edges = np.unique(np.linspace(lo, hi, bins + 1)) if hi > lo else bins
        hist, edges = np.histogram(t, bins=edges, weights=w)
        out.update(mean=mean, median=percentiles["50"], std=float(np.sqrt(np.average((t - mean) ** 2, weights=w))),
                   min=float(t.min()), max=float(t.max()), percentiles=percentiles, bin_edges=edges.tolist(),
                   histogram_weight=hist.tolist(), pdf=(hist / total / np.diff(edges)).tolist(),
                   cdf=(np.cumsum(hist) / total).tolist())
        return out

    def sample_rows(self):
        for p in self.trajectories:
            for j, t in enumerate(p.time):
                yield (p.particle_id, j, p.release_time, t, t - p.release_time, *p.position[j], *p.velocity[j],
                       np.linalg.norm(p.velocity[j]), p.path_length[j], p.statistical_weight,
                       *(v[j] for v in p.integrals.values()))

    def sample_columns(self):
        """Column arrays of all trajectory samples (same columns as the CSV)."""
        names = list(self.trajectories[0].integrals) if self.trajectories else []
        parts = {c: [] for c in (*SAMPLE_COLUMNS, *(f"integral_{k}" for k in names))}
        for p in self.trajectories:
            n = len(p.time)
            parts["particle_id"].append(np.full(n, p.particle_id))
            parts["sample_index"].append(np.arange(n))
            parts["release_time"].append(np.full(n, p.release_time))
            parts["time"].append(p.time)
            parts["elapsed_time"].append(p.time - p.release_time)
            for k, axis in enumerate("xyz"):
                parts[axis].append(p.position[:, k])
                parts["v" + axis].append(p.velocity[:, k])
            parts["speed"].append(np.linalg.norm(p.velocity, axis=1))
            parts["path_length"].append(p.path_length)
            parts["statistical_weight"].append(np.full(n, p.statistical_weight))
            for k in names:
                parts[f"integral_{k}"].append(p.integrals[k])
        return {c: np.concatenate(v) if v else np.empty(0) for c, v in parts.items()}

    def export_parquet(self, filename):
        """Optional Parquet samples plus <stem>_particles.parquet; metadata/RTD as JSON companions."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet export needs the optional 'pyarrow' package; "
                             "use CSV, VTP or NPZ instead.") from exc
        path = Path(filename)
        meta = {b"elmerstudio_particle_metadata": json.dumps(self.metadata).encode()}
        samples = pa.table(self.sample_columns()).replace_schema_metadata(meta)
        pq.write_table(samples, path)
        rows = [p.summary() for p in self.trajectories]
        summary = pa.table({k: [r[k] for r in rows] for k in rows[0]}).replace_schema_metadata(meta)
        pq.write_table(summary, path.with_name(path.stem + "_particles.parquet"))
        path.with_name(path.stem + "_metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        path.with_name(path.stem + "_rtd.json").write_text(json.dumps(self.statistics(), indent=2), encoding="utf-8")

    def export_csv(self, filename):
        """Trajectory CSV plus <stem>_particles.csv, _metadata.json and _rtd.json."""
        path = Path(filename)
        scalar_names = list(self.trajectories[0].integrals)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow((*SAMPLE_COLUMNS, *(f"integral_{k}" for k in scalar_names)))
            writer.writerows(self.sample_rows())
        with path.with_name(path.stem + "_particles.csv").open("w", newline="", encoding="utf-8") as f:
            rows = [p.summary() for p in self.trajectories]
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        path.with_name(path.stem + "_metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        path.with_name(path.stem + "_rtd.json").write_text(json.dumps(self.statistics(), indent=2), encoding="utf-8")

    def polydata(self, ids=None):
        import pyvista as pv
        selected = None if ids is None else set(ids)
        chosen = self.trajectories if selected is None else [p for p in self.trajectories if p.particle_id in selected]
        if not chosen:
            return pv.PolyData()
        points, lines, verts, offset = [], [], [], 0
        arrays = {k: [] for k in ("particle_id", "time", "elapsed_time", "residence_time", "speed", "path_length",
                                 "statistical_weight", "release_time", "termination_status", "termination_boundary",
                                 *("integral_" + k for k in chosen[0].integrals))}
        velocities = []
        for p in chosen:
            n = len(p.time)
            points.append(p.position)
            if n > 1:
                lines.extend((n, *range(offset, offset + n)))
            else:
                verts.extend((1, offset))
            offset += n
            vals = {"particle_id": p.particle_id, "time": p.time, "elapsed_time": p.time - p.release_time,
                    "residence_time": p.residence_time, "speed": np.linalg.norm(p.velocity, axis=1),
                    "path_length": p.path_length, "statistical_weight": p.statistical_weight,
                    "release_time": p.release_time, "termination_status": STATUSES.index(p.status),
                    "termination_boundary": -1 if p.boundary is None else p.boundary,
                    **{"integral_" + k: v for k, v in p.integrals.items()}}
            for k, v in vals.items():
                arrays[k].append(np.broadcast_to(v, (n,)))
            velocities.append(p.velocity)
        poly = pv.PolyData(np.vstack(points), lines=np.array(lines, int), verts=np.array(verts, int))
        for k, v in arrays.items():
            poly.point_data[k] = np.concatenate(v)
        poly.point_data["velocity"] = np.vstack(velocities)
        poly.field_data["termination_status_names"] = np.array(STATUSES)
        poly.field_data["metadata_json"] = [json.dumps(self.metadata)]
        return poly

    def positions_at(self, time, ids=None):
        selected = None if ids is None else set(ids)
        chosen = self.trajectories if selected is None else [p for p in self.trajectories if p.particle_id in selected]
        pts, pids = [], []
        for p in chosen:
            if p.release_time <= time <= p.time[-1]:
                pts.append([np.interp(time, p.time, p.position[:, k]) for k in range(3)])
                pids.append(p.particle_id)
        return np.asarray(pts, float).reshape(-1, 3), np.array(pids, int)

    def save(self, filename):
        """Compressed, pickle-free structured data; also used for model persistence."""
        arrays = {}
        summaries = []
        for p in self.trajectories:
            prefix = f"p{p.particle_id}_"
            arrays.update({prefix + "time": p.time, prefix + "position": p.position,
                           prefix + "velocity": p.velocity, prefix + "length": p.path_length})
            for i, v in enumerate(p.integrals.values()):
                arrays[prefix + f"a{i}"] = v
            summaries.append({**p.summary(), "integral_names": list(p.integrals)})
        arrays["metadata"] = np.array(json.dumps({"tracking": self.metadata, "particles": summaries}))
        with open(filename, "wb") as f:
            np.savez_compressed(f, **arrays)

    @classmethod
    def load(cls, filename):
        particles = []
        with np.load(filename, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            for s in meta["particles"]:
                prefix = f"p{s['particle_id']}_"
                particles.append(Trajectory(s["particle_id"], s["release_time"], s["statistical_weight"],
                                            z[prefix + "time"], z[prefix + "position"], z[prefix + "velocity"],
                                            z[prefix + "length"],
                                            {k: z[prefix + f"a{i}"] for i, k in enumerate(s["integral_names"])},
                                            s["termination_status"], s["termination_boundary"], s["diagnostic"]))
        return cls(particles, meta["tracking"])


def trace(field: MeshField, release: Release, settings=None, *,
          cancel: Callable[[], bool] = lambda: False, progress: Callable[[int, int], None] = lambda n, total: None):
    """Batched adaptive Bogacki-Shampine RK3(2), integrating length and scalar exposure as ODE states.

    Every RK stage chord and accepted step is checked against the exterior FE boundary.
    Suspected crossings shrink the step to the spatial tolerance before event localisation,
    preventing tunnelling through thin obstacles even when the endpoint is inside the mesh.
    Partial/cancelled/failed particles are kept, with their original weight.
    """
    settings = settings or TrackingSettings()
    settings.validate()
    if field.times is not None and (np.any(release.times < field.times[0]) or np.any(release.times > field.times[-1])):
        raise ValueError("Release times must lie within the saved transient data range.")
    known = set(map(int, field.boundary.cell_data["bnd"]))
    if not set(settings.outlets).union(settings.walls).issubset(known):
        raise ValueError("Outlet/wall selection contains boundary IDs absent from the exterior mesh.")
    started = clock.perf_counter()
    n = len(release.positions)
    t = release.times.copy()
    y = np.zeros((n, 4 + len(field.scalars)))
    y[:, :3] = release.positions
    values, cells = field.sample(y[:, :3], t, return_cells=True)
    status = np.full(n, "", dtype=object)
    diagnostic = np.full(n, "", dtype=object)
    boundaries = [None] * n
    history = [[(t[i], y[i].copy(), values[i, :3].copy())] for i in range(n)]
    invalid = ~np.isfinite(values).all(axis=1)
    status[invalid], diagnostic[invalid] = "numerical_failure", "Invalid release location or undefined nodal field."
    limit = t + settings.max_time
    unresolved = (limit <= t) & ~invalid
    if field.times is not None:
        unresolved &= t < field.times[-1]
        limit = np.minimum(limit, field.times[-1])
    status[unresolved] = "numerical_failure"
    diagnostic[unresolved] = "Tracking time limit is below physical-time floating-point resolution."
    h = np.full(n, settings.max_step, dtype=float)
    steps = np.zeros(n, int)
    rejected = 0
    last_progress = -1
    progress_stamp = started

    def rhs(v):
        return np.column_stack((v[:, :3], np.linalg.norm(v[:, :3], axis=1), v[:, 3:]))

    while np.any(status == ""):
        active = np.flatnonzero(status == "")
        if cancel():
            status[active] = "cancelled"
            break
        remaining = limit[active] - t[active]
        done = remaining <= 0
        for i in active[done]:
            status[i] = "end_of_data" if field.times is not None and limit[i] == field.times[-1] else "max_time"
        active = active[~done]
        if not len(active):
            break
        if field.times is None:
            slow = np.linalg.norm(values[active, :3], axis=1) <= settings.stagnation_speed
            status[active[slow]] = "stagnated"
            active = active[~slow]
        if not len(active):
            continue
        steps[active] += 1
        too_many = steps[active] > settings.max_steps
        status[active[too_many]] = "numerical_failure"
        diagnostic[active[too_many]] = "Maximum integration attempts exceeded."
        active = active[~too_many]
        if not len(active):
            continue
        dt = np.minimum(h[active], limit[active] - t[active])
        if field.times is not None:
            next_frame = np.searchsorted(field.times, t[active], side="right")
            dt = np.minimum(dt, field.times[np.minimum(next_frame, len(field.times) - 1)] - t[active])
        stuck = t[active] + dt <= t[active]
        status[active[stuck]] = "numerical_failure"
        diagnostic[active[stuck]] = "Time step is below physical-time floating-point resolution."
        active, dt = active[~stuck], dt[~stuck]
        if not len(active):
            continue
        old, now = y[active], t[active]
        k1 = rhs(values[active])
        bad = np.zeros(len(active), bool)

        def stage(candidate, fraction):
            nonlocal bad
            bad |= ~np.isfinite(candidate).all(axis=1)
            v = np.full((len(active), 3 + len(field.scalars)), np.nan)
            cid = np.full(len(active), -1, dtype=int)
            ok = ~bad
            v[ok], cid[ok] = field.sample(candidate[ok, :3], np.minimum(now[ok] + dt[ok] * fraction,
                                                                         limit[active[ok]]), return_cells=True,
                                          hint=cells[active[ok]])
            bad |= ~np.isfinite(v).all(axis=1)
            start = cells[active]
            known = start >= 0
            safe_start = np.maximum(start, 0)
            chord = np.linalg.norm(candidate[:, :3] - old[:, :3], axis=1)
            same = known & (((cid == start) & field._convex[safe_start]) | (chord < field._clearance[safe_start]))
            for j in np.flatnonzero(~bad & ~same):
                if field.hit(old[j, :3], candidate[j, :3]) is not None:
                    bad[j] = True
            return rhs(v), v, cid

        k2, _, _ = stage(old + dt[:, None] * 0.5 * k1, 0.5)
        k3, _, _ = stage(old + dt[:, None] * 0.75 * k2, 0.75)
        new = old + dt[:, None] * (2 * k1 / 9 + k2 / 3 + 4 * k3 / 9)
        k4, vnew, cnew = stage(new, 1.0)
        low = old + dt[:, None] * (7 * k1 / 24 + k2 / 4 + k3 / 3 + k4 / 8)
        scale = settings.atol + settings.rtol * np.maximum(np.abs(old), np.abs(new))
        error = np.max(np.abs(new - low) / scale, axis=1)
        good = ~bad
        nonfinite = good & ~np.isfinite(error)
        status[active[nonfinite]] = "numerical_failure"
        diagnostic[active[nonfinite]] = "Nonfinite integration error estimate."
        good &= ~nonfinite
        accept = good & (error <= 1)
        refuse = good & ~accept
        rejected += int(np.count_nonzero(refuse))
        tiny = refuse & (dt <= settings.min_step)
        status[active[tiny]] = "numerical_failure"
        diagnostic[active[tiny]] = "Accuracy requires a step below min_step."
        ia = active[accept]
        y[ia], t[ia], values[ia], cells[ia] = new[accept], now[accept] + dt[accept], vnew[accept], cnew[accept]
        for i in ia:
            history[i].append((t[i], y[i].copy(), values[i, :3].copy()))
        with np.errstate(divide="ignore", over="ignore"):
            factor = np.where(error[good] == 0, 4.0, np.clip(0.9 * error[good] ** (-1 / 3), 0.2, 4.0))
        h[active[good]] = np.maximum(settings.min_step, np.minimum(settings.max_step, dt[good] * factor))
        for j in np.flatnonzero(bad):
            i = active[j]
            rejected += 1
            speed = np.linalg.norm(values[i, :3])
            event_step = max(settings.min_step, settings.atol / max(speed, 1e-300))
            hit = field.hit(y[i, :3], y[i, :3] + dt[j] * values[i, :3])
            if hit is not None and dt[j] <= event_step * 2:
                frac, point, boundary = hit
                elapsed = dt[j] * frac
                y[i] += elapsed * k1[j]
                y[i, :3] = point
                t[i] += elapsed
                boundaries[i] = boundary
                status[i] = ("outlet" if boundary in settings.outlets else
                             "wall" if boundary in settings.walls else "open_boundary")
                row = (t[i], y[i].copy(), values[i, :3].copy())
                if t[i] > history[i][-1][0]:
                    history[i].append(row)
                else:
                    history[i][-1] = row
            elif dt[j] <= settings.min_step:
                status[i] = "numerical_failure"
                diagnostic[i] = "Cannot resolve an RK stage near a boundary or an undefined field."
            else:
                h[i] = max(settings.min_step, dt[j] * 0.5)
        finished = int(np.count_nonzero(status != ""))
        stamp = clock.perf_counter()
        if finished != last_progress or stamp - progress_stamp >= 0.2:
            progress(finished, n)
            last_progress, progress_stamp = finished, stamp
    try:
        hydraulic = field.hydraulic_residence_time(settings.outlets)
    except Exception as exc:  # A diagnostic must never discard computed trajectories.
        hydraulic = {"error": str(exc)}
    particles = []
    for i, rows in enumerate(history):
        ts = np.array([r[0] for r in rows])
        states = np.array([r[1] for r in rows])
        particles.append(Trajectory(i, float(release.times[i]), float(release.weights[i]), ts, states[:, :3],
                                    np.array([r[2] for r in rows]), states[:, 3],
                                    {k: states[:, 4 + j] for j, k in enumerate(field.scalars)},
                                    str(status[i]), boundaries[i], str(diagnostic[i])))
    progress(n, n)
    return TraceResult(particles, {**field.metadata, "settings": asdict(settings), "release": release.metadata,
                                  "release_coordinates_m": release.positions.tolist(),
                                  "release_times_s": release.times.tolist(), "weights": release.weights.tolist(),
                                  "method": "adaptive Bogacki-Shampine RK3(2), FE spatial / linear temporal",
                                  "hydraulic_residence": hydraulic,
                                  "duration_s": clock.perf_counter() - started, "rejected_steps": rejected,
                                  "integration_attempts": int(sum(steps))})
