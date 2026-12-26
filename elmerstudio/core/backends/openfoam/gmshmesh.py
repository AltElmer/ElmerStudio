"""The component's own mesh (Gmsh or ElmerGrid) written as an OpenFOAM mesh, for geometry that blockMesh cannot make.

OpenFOAM describes a mesh by its faces: points, faces, the cell on each side (owner, neighbour), the patches of the
boundary and the cell zones.  This module writes those files itself instead of calling gmshToFoam, whose names and options
differ between the versions, so patches, zones and numbers are Studio's own: bnd<N> for boundary N, dom<N> for domain N.

A 2D mesh becomes one layer of cells, its front and back faces an ``empty`` patch.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import dicts
from .blocks import BlockLayout, BlockRefusal, analyse
from .polymesh import PolyMesh

# the faces of each Gmsh element type, their normals pointing out of a positively oriented element (-1: a triangle)
FACES = {
    4: [(0, 2, 1, -1), (0, 1, 3, -1), (1, 2, 3, -1), (0, 3, 2, -1)],
    5: [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    6: [(0, 2, 1, -1), (3, 4, 5, -1), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    7: [(0, 3, 2, 1), (0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)],
}
NODES = {4: 4, 5: 8, 6: 6, 7: 5}
_FLIP = {4: [0, 2, 1, 3], 5: [4, 5, 6, 7, 0, 1, 2, 3], 6: [3, 4, 5, 0, 1, 2], 7: [0, 3, 2, 1, 4]}
_EXTRUDED = {2: (6, 3), 3: (5, 4)}                      # triangle -> prism, quadrilateral -> hexahedron


@dataclass
class MeshLayout:
    """What the case writer needs of a component meshed by Studio (the counterpart of blocks.BlockLayout)."""
    geo: object
    sdim: int
    mesh: object                                        # MeshResult, first-order elements
    why: str = ""                                       # why blockMesh was not used


def lay_out(model, study, overrides=None, inst=None) -> BlockLayout | MeshLayout:
    """The mesh of the active component for *study*: blocks where the geometry allows it, or the component's own mesh
    (the study's setting "OpenFOAM mesh").  *inst* is the Elmer installation whose ElmerGrid may be the mesher."""
    choice, why = study.get("foam_mesh", "auto"), ""
    if choice != "component":
        try:
            return analyse(model, overrides)
        except BlockRefusal as exc:
            if choice == "blocks":
                raise
            why = str(exc)
    from ...meshing import build_mesh
    m = build_mesh(model, overrides, inst=inst, order=1)
    return MeshLayout(m.geometry, m.sdim, m, why)


def _solid_cells(L: MeshLayout):
    """(points in metres, [(domain, 3D element type, connectivity)]); a 2D mesh is extruded by one cell."""
    m = L.mesh
    pts = m.nodes * L.geo.scale
    cells = []
    if L.sdim == 3:
        for dom, blocks in sorted(m.bulk.items()):
            cells += [(dom, t, c) for t, c in blocks if len(c)]
        return pts, cells
    pts = pts.copy()
    pts[:, 2] = 0.0
    n = len(pts)
    area = count = 0.0
    for _dom, blocks in m.bulk.items():
        for t, c in blocks:
            p = pts[c[:, :_EXTRUDED[t][1]]]
            x, y = p[:, :, 0], p[:, :, 1]
            area += 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1), axis=1)).sum()
            count += len(c)
    back = pts.copy()
    back[:, 2] = np.sqrt(area / count)                 # as thick as the cells are wide
    for dom, blocks in sorted(m.bulk.items()):
        cells += [(dom, _EXTRUDED[t][0], np.hstack([c, c + n])) for t, c in blocks if len(c)]
    return np.vstack([pts, back]), cells


def _oriented(pts, t, conn):
    """The elements with a positive volume."""
    a, b, c, d = (conn[:, i] for i in {4: (0, 1, 2, 3), 5: (0, 1, 3, 4), 6: (0, 1, 2, 3), 7: (0, 1, 3, 4)}[t])
    vol = np.einsum("ij,ij->i", np.cross(pts[b] - pts[a], pts[c] - pts[a]), pts[d] - pts[a])
    out = conn.copy()
    out[vol < 0] = conn[vol < 0][:, _FLIP[t]]
    return out


def _key(faces) -> np.ndarray:
    """One comparable value per face, whatever its orientation and starting point."""
    s = np.sort(faces, axis=1)
    return np.ascontiguousarray(s).view([("", s.dtype)] * 4).ravel()


def write_mesh(L: MeshLayout, case: str, patch_types: dict) -> "PolyMesh":
    """constant/polyMesh of the component; returns it read back, as OpenFOAM will see it."""
    pts, blocks = _solid_cells(L)
    faces, cell, zones, n = [], [], {}, 0
    for dom, t, conn in blocks:
        conn = _oriented(pts, t, conn[:, :NODES[t]])
        ids = np.arange(n, n + len(conn))
        n += len(conn)
        zones.setdefault(dom, []).append(ids)
        for f in FACES[t]:
            fc = np.where(np.array(f) < 0, -1, conn[:, np.maximum(f, 0)])
            faces.append(fc)
            cell.append(ids)
    faces, cell = np.vstack(faces).astype(np.int64), np.concatenate(cell)
    # number the cells along the longest side of the model: neighbours get close numbers, which the solvers converge by
    axis = int(np.argmax(np.ptp(pts, axis=0)))
    has = faces >= 0
    x = np.where(has, pts[faces, axis], 0.0).sum(axis=1) / has.sum(axis=1)
    rank = np.empty(n, np.int64)
    rank[np.argsort(np.bincount(cell, x, n) / np.bincount(cell, minlength=n), kind="stable")] = np.arange(n)
    cell = rank[cell]
    zones = {dom: np.sort(rank[np.concatenate(ids)]) for dom, ids in zones.items()}
    key, first, inverse, count = np.unique(_key(faces), return_index=True, return_inverse=True, return_counts=True)
    if count.max() > 2:
        raise ValueError("the mesh has a face with more than two cells")
    order = np.argsort(inverse.ravel(), kind="stable")          # the one or two cells of each different face
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    one = order[start]
    two = order[start + count - 1]
    lower = np.where(cell[one] <= cell[two], one, two)
    own, other = cell[lower], np.maximum(cell[one], cell[two])
    face = faces[lower]                                        # its normal points out of the owner
    inner = np.nonzero(count == 2)[0]
    inner = inner[np.lexsort((other[inner], own[inner]))]      # the order OpenFOAM asks for: by owner, then neighbour
    # the patches: Studio's boundary elements, found among the faces
    outer, patch_of = np.nonzero(count == 1)[0], np.full(len(key), -1, np.int64)
    m = L.mesh
    np2 = len(m.nodes)
    for b, bl in sorted(m.bnd.items()):
        for _t, c in bl:
            if not len(c):
                continue
            if L.sdim == 2:
                f = np.column_stack([c[:, 0], c[:, 1], c[:, 1] + np2, c[:, 0] + np2])
            else:
                f = np.full((len(c), 4), -1, np.int64)
                f[:, :min(4, c.shape[1])] = c[:, :4]
            k = _key(f.astype(np.int64))
            i = np.searchsorted(key, k)
            if np.any(i >= len(key)) or np.any(key[np.minimum(i, len(key) - 1)] != k):
                raise ValueError(f"boundary {b} has mesh elements that are no face of a domain element")
            patch_of[i] = b
    groups, info = [inner], []
    pos = len(inner)

    def patch(name, kind, idx):
        nonlocal pos
        idx = idx[np.argsort(own[idx], kind="stable")]
        info.append((name, kind, len(idx), pos))
        groups.append(idx)
        pos += len(idx)
    for b in sorted({int(x) for x in patch_of[outer] if x >= 0}):
        patch(f"bnd{b}", patch_types.get(b, "patch"), outer[patch_of[outer] == b])
    rest = outer[patch_of[outer] < 0]
    if L.sdim == 2:
        patch("frontAndBack", "empty", rest)
    elif len(rest):
        patch("unassigned", "patch", rest)
    seq = np.concatenate(groups)
    F, O, N = face[seq], own[seq], other[inner]
    d = os.path.join(case, "constant", "polyMesh")
    note = f"nPoints:{len(pts)}  nCells:{n}  nFaces:{len(F)}  nInternalFaces:{len(N)}"

    def listing(name, cls, rows, extra=""):
        head = dicts.header(cls, name, "constant/polyMesh")
        if extra:
            head = head.replace("    object ", f'    note        "{extra}";\n    object ')
        dicts.write(os.path.join(d, name), f"{head}{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n")
    listing("points", "vectorField", [f"({x:.17g} {y:.17g} {z:.17g})" for x, y, z in pts])
    listing("faces", "faceList", [f"3({a} {b} {c})" if e < 0 else f"4({a} {b} {c} {e})" for a, b, c, e in F.tolist()])
    listing("owner", "labelList", [str(x) for x in O.tolist()], note)
    listing("neighbour", "labelList", [str(x) for x in N.tolist()], note)
    listing("boundary", "polyBoundaryMesh",
            [f"    {name}\n    {{\n        type            {kind};\n        nFaces          {k};\n"
             f"        startFace       {s};\n    }}" for name, kind, k, s in info])
    listing("cellZones", "regIOobject",
            [f"dom{dom}\n{{\n    type cellZone;\n    cellLabels List<label>\n{len(ids)}\n(\n"
             + "\n".join(map(str, ids.tolist())) + "\n);\n}" for dom, ids in sorted(zones.items())])
    return PolyMesh(case)


def topology(L: MeshLayout):
    """(the mesh for mesh.npz, the OpenFOAM point of each of its nodes): the mesh is Studio's already."""
    m = L.mesh
    m.stats["mesher"] = m.stats.get("mesher", "Gmsh")
    return m, np.arange(len(m.nodes))
