"""The mesh of a case read back from constant/polyMesh, and Studio's topology (mesh.npz) of a blockMesh mesh.

Face and cell centres are computed as OpenFOAM computes them (primitiveMeshFaceCentresAndAreas, primitiveMeshCellCentresAndVols),
because boundary values and wall distances must belong to the same points.
"""
from __future__ import annotations

import os
from functools import cached_property

import numpy as np

from . import dicts
from .blocks import BlockLayout

# hexahedron corner order (OpenFOAM/VTK/Gmsh) from the low/high bits (x, y, z) of a corner in an axis-aligned box
_HEX_OF_BITS = [0, 1, 3, 2, 4, 5, 7, 6]


class PolyMesh:
    def __init__(self, case: str):
        pm = os.path.join(case, "constant", "polyMesh")
        self.points = dicts.read_list(os.path.join(pm, "points"), 3)
        self.faces = dicts.read_faces(os.path.join(pm, "faces"))
        self.owner = dicts.read_list(os.path.join(pm, "owner"), 1, np.int64)
        self.neighbour = dicts.read_list(os.path.join(pm, "neighbour"), 1, np.int64)
        self.patches = dicts.read_boundary(os.path.join(pm, "boundary"))
        self.zones = dicts.read_cell_zones(os.path.join(pm, "cellZones"))
        self.n_cells = int(self.owner.max()) + 1 if len(self.owner) else 0
        self.n_internal = len(self.neighbour)
        self.face_centres, self.face_areas = self._face_geometry()
        self.cell_centres, self.volumes = self._cell_geometry()

    def patch(self, name: str) -> dict | None:
        return next((p for p in self.patches if p["name"] == name), None)

    def patch_faces(self, name: str) -> np.ndarray:
        p = self.patch(name)
        return np.arange(p["startFace"], p["startFace"] + p["nFaces"]) if p else np.zeros(0, np.int64)

    def _face_geometry(self):
        """Centre and area vector of every face, from the triangles between its edges and the mean of its corners."""
        has = self.faces >= 0
        size = has.sum(axis=1)
        P = np.where(has[:, :, None], self.points[self.faces], 0.0)
        mid = P.sum(axis=1) / size[:, None]
        nxt = np.where((np.arange(P.shape[1]) + 1)[None, :] < size[:, None], np.arange(P.shape[1]) + 1, 0)
        Q = np.take_along_axis(P, nxt[:, :, None], axis=1)
        tri = 0.5 * np.cross(Q - P, mid[:, None, :] - P) * has[:, :, None]
        area = tri.sum(axis=1)
        w = np.linalg.norm(tri, axis=2)
        total = w.sum(axis=1)
        centre = np.einsum("ij,ijk->ik", w, P + Q + mid[:, None, :]) / 3 / np.where(total > 0, total, 1)[:, None]
        return np.where((total > 0)[:, None], centre, mid), area

    def _cell_geometry(self):
        """Centre and volume of every cell, from the pyramids between its faces and the mean of their centres."""
        n, ni = self.n_cells, self.n_internal
        cell = np.concatenate([self.owner, self.neighbour])
        C = np.concatenate([self.face_centres, self.face_centres[:ni]])
        S = np.concatenate([self.face_areas, -self.face_areas[:ni]])

        def total(v):
            return np.column_stack([np.bincount(cell, v[:, i], n) for i in range(3)])
        mid = total(C) / np.bincount(cell, minlength=n)[:, None]
        pyr = np.einsum("ij,ij->i", S, C - mid[cell]) / 3
        vol = np.bincount(cell, pyr, n)
        return total(pyr[:, None] * (0.75 * C + 0.25 * mid[cell])) / np.where(vol != 0, vol, 1)[:, None], vol

    def non_orthogonality(self) -> float:
        """The largest angle (degrees) between a face's normal and the line between the two cells it separates."""
        ni = self.n_internal
        if not ni:
            return 0.0
        d = self.cell_centres[self.neighbour] - self.cell_centres[self.owner[:ni]]
        S = self.face_areas[:ni]
        c = np.einsum("ij,ij->i", d, S) / (np.linalg.norm(d, axis=1) * np.linalg.norm(S, axis=1))
        return float(np.degrees(np.arccos(np.clip(c.min(), -1, 1))))

    @cached_property
    def hexes(self) -> np.ndarray:
        """Corner points of every (axis-aligned box) cell in hexahedron order."""
        nf = len(self.faces)
        cell_of = np.concatenate([self.owner, self.neighbour])
        face_of = np.concatenate([np.arange(nf), np.arange(self.n_internal)])
        order = np.argsort(cell_of, kind="stable")
        counts = np.bincount(cell_of, minlength=self.n_cells)
        if np.any(counts != 6):
            raise ValueError("blockMesh produced cells that are not hexahedra")
        pts = self.faces[face_of[order]].reshape(self.n_cells, 24)
        P = self.points[pts]
        mid = 0.5 * (P.min(axis=1) + P.max(axis=1))
        bits = ((P[:, :, 0] > mid[:, None, 0]).astype(int) + 2 * (P[:, :, 1] > mid[:, None, 1])
                + 4 * (P[:, :, 2] > mid[:, None, 2]))
        hexes = np.zeros((self.n_cells, 8), np.int64)
        for b in range(8):
            j = np.argmax(bits == b, axis=1)
            if not np.all(bits[np.arange(self.n_cells), j] == b):
                raise ValueError("a blockMesh cell is not an axis-aligned box")
            hexes[:, _HEX_OF_BITS[b]] = pts[np.arange(self.n_cells), j]
        return hexes

    def cell_zone(self) -> np.ndarray:
        """Studio domain number per cell, from the dom<N> cell zones."""
        dom = np.zeros(self.n_cells, np.int64)
        for name, cells in self.zones.items():
            if name.startswith("dom"):
                if np.any((cells < 0) | (cells >= self.n_cells)):
                    raise ValueError(f"OpenFOAM domain zone {name} contains an out-of-range cell label")
                if np.unique(cells).size != cells.size or np.any(dom[cells]):
                    raise ValueError(f"OpenFOAM domain zone {name} contains repeated or already assigned cells")
                dom[cells] = int(name[3:])
        if np.any(dom == 0):
            raise ValueError("blockMesh left cells outside every domain zone")
        return dom


def topology(pm: PolyMesh, L: BlockLayout):
    """A MeshResult on the blockMesh mesh, numbered like the geometry.

    2D: the front plane (z = 0) as quadrilaterals and its boundary edges; 3D: hexahedra and boundary quadrilaterals.
    Also returns the node index -> polyMesh point index map."""
    from ...meshing import MeshResult
    geo, sd = L.geo, L.sdim
    pts = pm.points / geo.scale
    dom = pm.cell_zone()
    if sd == 2:
        t = L.coords[2][1]
        front = np.nonzero(np.abs(pts[:, 2]) < 0.5 * t)[0]
        new = np.full(len(pts), -1, np.int64)
        new[front] = np.arange(len(front))
        nodes = pts[front].copy()
        nodes[:, 2] = 0.0
        quads = new[pm.hexes[:, :4]]                 # corners 0-3 are z-low (counter-clockwise in x, y)
        bulk = {int(d): [(3, quads[dom == d])] for d in np.unique(dom)}
        point_map = front
    else:
        nodes = pts.copy()
        bulk = {int(d): [(5, pm.hexes[dom == d])] for d in np.unique(dom)}
        new = np.arange(len(pts))
        point_map = np.arange(len(pts))
    bnd = {}
    centres = pm.face_centres / geo.scale
    for b, faces in L.faces.items():
        if b in L.interior:
            fl = _faces_at(pm, centres, L, faces, internal=True)
        else:
            fl = pm.patch_faces(f"bnd{b}")
        conn = pm.faces[fl]
        if sd == 2:                                  # the two front-plane points of each side face
            keep = np.abs(pts[conn, 2]) < 0.5 * L.coords[2][1]
            conn = np.array([new[row[k]] for row, k in zip(conn, keep)], np.int64).reshape(-1, 2)
            bnd[b] = [(1, conn)]
        else:
            bnd[b] = [(3, conn)]
    point_nodes = {}
    for num, bb in geo.bbox_of["point"].items():
        p = np.array(bb[:3])
        j = int(np.argmin(np.linalg.norm(nodes - p, axis=1)))
        point_nodes[num] = j
    m = MeshResult(sd, geo.unit, geo.scale, nodes, bulk=bulk, bnd=bnd,
                   quality={d: np.ones(sum(len(c) for _t, c in blocks)) for d, blocks in bulk.items()},
                   point_nodes=point_nodes, geometry=geo, order=1)
    m.stats.update({"nodes": len(nodes), "elements": pm.n_cells,
                    "boundary_elements": int(sum(len(c) for v in bnd.values() for _t, c in v)),
                    "types": {"Quadrilateral" if sd == 2 else "Hexahedron": pm.n_cells}, "order": 1,
                    "min_quality": 1.0, "avg_quality": 1.0, "mesher": "blockMesh"})
    return m, point_map


def _faces_at(pm: PolyMesh, centres, L: BlockLayout, faces, internal=False) -> np.ndarray:
    """polyMesh faces lying on the grid faces *faces* (an interior boundary, which has no patch)."""
    out = []
    lim = range(pm.n_internal) if internal else range(len(pm.faces))
    cand = np.asarray(list(lim))
    C = centres[cand]
    for a, p in faces:
        lo = [L.coords[b][p[b]] for b in range(3)]
        hi = [L.coords[b][p[b] + 1] if b != a else L.coords[b][p[b]] for b in range(3)]
        tol = 1e-9 * (max(L.coords[0][-1] - L.coords[0][0], 1e-300))
        sel = np.abs(C[:, a] - lo[a]) <= tol
        for b in range(3):
            if b != a:
                sel &= (C[:, b] > lo[b] - tol) & (C[:, b] < hi[b] + tol)
        out.append(cand[sel])
    return np.concatenate(out) if out else np.zeros(0, np.int64)
