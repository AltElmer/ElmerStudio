"""Meshing of the solid model: line divisions, mapped and free areas, swept, mapped and free volumes.

Lines are divided here, areas and volumes are filled from the nodes already on their boundary.  Two entities meshed at
different times therefore always share the nodes between them.  gmsh fills the free areas and volumes; the regular meshes
(mapped, swept, extruded) are computed here.

A mesh record of an entity holds "nodes" (the ones inside it), "cells" (corner nodes; 2, 3, 4 on lines and areas, 4 tetrahedron,
5 pyramid, 6 wedge, 8 brick in volumes) and "elems" (the APDL elements made from them, none on a boundary that only
carries nodes).  Midside nodes belong to the edge between two corners and are shared through SolidModel.mids.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from .geom import division
from .prep import add_element, add_node
from .solid import DIM, NAMES, model
from .values import ApdlError, Unsupported

DEFAULTS = {"esize": 0.0, "ndiv": 0, "shape2": None, "shape3": None, "key": None, "mid": 0, "smrt": 0,
            "minl": 3, "minh": 2, "mxel": 15, "angl": 15.0, "angh": 28.0, "edgmn": 0.0, "edgmx": 0.0,
            "ext_div": 0, "ext_space": 1.0, "ext_attr": (0, 0, 0, 0), "ext_clear": False, "ext_tets": False}


def opts(s) -> dict:
    if not hasattr(s.db, "mesh_opts"):
        s.db.mesh_opts = dict(DEFAULTS)
    return s.db.mesh_opts


@contextmanager
def _gmsh_options(**kw):
    """Options are global to the process: put them back, or the next mesh of the Studio would inherit them."""
    import gmsh
    names = {k.replace("_", ".", 1): v for k, v in kw.items()}
    old = {k: gmsh.option.getNumber(k) for k in names}
    try:
        for k, v in names.items():
            gmsh.option.setNumber(k, v)
        yield gmsh.model
    finally:
        for k, v in old.items():
            gmsh.option.setNumber(k, v)


# --------------------------------------------------------------------------- attributes
def attributes(s, kind, i) -> dict:
    """What the elements of an entity get: its own attributes (LATT, AATT, VATT), else the current ones."""
    d = s.db.attr | {k: v for k, v in model(s).attr.get((kind, i), {}).items() if v and k in s.db.attr}
    return {"type": d["TYPE"], "mat": d["MAT"], "real": d["REAL"], "sec": d["SECNUM"], "esys": d["ESYS"]}


def _spec(s, kind, i):
    at = attributes(s, kind, i)
    t = s.db.etype(at["type"])
    sp = t.spec
    if sp is None:
        raise Unsupported(f"element type {t.name} is not translated yet")
    fits = {"KP": ("point",), "LINE": ("line",), "AREA": ("quad", "tri"), "VOLU": ("hex", "tet")}[kind]
    if sp.shape not in fits:
        raise ApdlError(f"element type {at['type']} ({t.name}) cannot mesh {NAMES[kind]} {i}")
    return sp


def _order(s, sp) -> int:
    return 1 if opts(s)["mid"] == 2 else sp.order


# --------------------------------------------------------------------------- nodes
def _new_node(s, xyz, kind, i) -> int:
    first = max(1, getattr(s.db, "numstr", {}).get("NODE", 1))
    free = getattr(s.db, "next_node", first)
    if not first <= free <= first + len(s.db.nodes) or free in s.db.nodes:
        free = first
        while free in s.db.nodes:
            free += 1
    n = free
    add_node(s, n, xyz)
    s.db.node_solid[n] = (kind, i)
    s.db.next_node = n + 1
    return n


def _record(m, kind, i) -> dict:
    return m.mesh.setdefault((kind, i), {"nodes": [], "cells": [], "elems": []})


def kp_node(s, k: int) -> int:
    m = model(s)
    rec = m.mesh.get(("KP", k))
    if rec and rec["nodes"]:
        return rec["nodes"][0]
    n = _new_node(s, m.centre("KP", k), "KP", k)
    _record(m, "KP", k)["nodes"] = [n]
    return n


def project(m, area: int, pts: np.ndarray) -> np.ndarray:
    """Points moved onto an area when it is curved."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if len(pts) == 0 or m.shape("AREA", area) == "Plane":
        return pts
    c, _uv = m.g.getClosestPoint(2, m.tag["AREA"][area], pts.ravel())
    return np.array(c).reshape(-1, 3)


def on_curve(m, line: int, t: np.ndarray) -> np.ndarray:
    """Points of a line at fractions of its length."""
    u, _p, d = m.curve(line)
    at = np.interp(np.asarray(t) * d[-1], d, u)
    return np.array(m.g.getValue(1, m.tag["LINE"][line], at)).reshape(-1, 3)


def mid_node(s, a: int, b: int, kind, i) -> int:
    m = model(s)
    key = frozenset((a, b))
    if key not in m.mids or m.mids[key] not in s.db.nodes:
        x = (s.db.nodes[a].xyz + s.db.nodes[b].xyz) / 2
        if kind == "AREA" and opts(s)["mid"] == 0:
            x = project(m, i, x)[0]
        n = _new_node(s, x, kind, i)
        m.mids[key] = n
        _record(m, kind, i)["nodes"].append(n)
    return m.mids[key]


EDGES = {(1, 2): ((0, 1),), (2, 3): ((0, 1), (1, 2), (2, 0)), (2, 4): ((0, 1), (1, 2), (2, 3), (3, 0)),
         (3, 4): ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
         (3, 5): ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
         (3, 6): ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
         (3, 8): ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))}


def add_mids(s, kind, i):
    """Midside nodes on every edge of an entity that has none yet; what bounds the entity comes first."""
    m = model(s)
    low = [(k, j) for k, j in m.below(kind, [i]) if k != "KP" and (k, j) in m.mesh]
    for k, j in sorted(low, key=lambda x: DIM[x[0]]) + [(kind, i)]:
        cells = m.mesh[(k, j)]["cells"]
        if k == "LINE" and cells:
            missing = [c for c in cells if m.mids.get(frozenset(c)) not in s.db.nodes]
            if missing and opts(s)["mid"] == 0:                         # on the curve, half way along each division
                _u, p, d = m.curve(j)
                ends = [c[0] for c in cells] + [cells[-1][1]]
                at = m.mesh[(k, j)]["at"]
                x = on_curve(m, j, (at[:-1] + at[1:]) / 2)
                for q, (a, b) in enumerate(zip(ends, ends[1:])):
                    if m.mids.get(frozenset((a, b))) not in s.db.nodes:
                        n = m.mids[frozenset((a, b))] = _new_node(s, x[q], k, j)
                        m.mesh[(k, j)]["nodes"].append(n)
                continue
        for c in cells:
            for a, b in EDGES[(DIM[k], len(c))]:
                mid_node(s, c[a], c[b], k, j)


# --------------------------------------------------------------------------- line divisions
def _ceil(x):
    return max(1, math.ceil(x - 1e-6))


def requested(s, line: int, order: int, area_size=0.0):
    """(divisions, spacing, hard) that the size commands ask for, or None when only the defaults apply."""
    m, o = model(s), opts(s)
    length = m.measure("LINE", line)
    z = m.size.get(("LINE", line), {})
    space = z.get("space", 1.0)
    if z.get("ndiv"):
        return z["ndiv"], space, z.get("hard", True)
    if z.get("size"):
        return _ceil(length / z["size"]), space, z.get("hard", True)
    if z.get("ang"):
        return _ceil(m.turning(line) / z["ang"]), space, z.get("hard", True)
    ends = [m.size.get(("KP", k), {}).get("size", 0.0) for k in m.kps(line)]
    if any(ends):
        a, b = (e or o["esize"] or max(ends) for e in ends)
        n = length / a if abs(a - b) < 1e-9 * a else length * math.log(b / a) / (b - a)
        return _ceil(n), b / a if space == 1.0 else space, False
    if area_size:
        return _ceil(length / area_size), space, False
    if o["esize"]:
        return _ceil(length / o["esize"]), space, False
    if o["ndiv"]:
        return o["ndiv"], space, False
    return None


SMART = {1: (0.2, 10, 15), 2: (0.3, 10, 15), 3: (0.4, 12, 18), 4: (0.5, 15, 22), 5: (0.65, 15, 28), 6: (1.0, 22.5, 30),
         7: (1.4, 26, 36), 8: (2.0, 30, 45), 9: (3.0, 38, 45), 10: (5.0, 45, 45)}         # level: factor, angles


def _default(s, lines, order) -> dict[int, tuple]:
    """DESIZE: the shortest line gets the least number of divisions, the others follow its size up to a limit."""
    m, o = model(s), opts(s)
    length = {i: m.measure("LINE", i) for i in lines}
    real = [v for v in length.values() if v > 0]
    if not real:
        return {}
    least, ang = (o["minl"], o["angl"]) if order == 1 else (o["minh"], o["angh"])
    h = min(real) / least
    if o["smrt"]:
        f, al, ah = SMART[o["smrt"]]
        h, ang, least = f * max(min(real) / least, max(real) / 12), al if order == 1 else ah, 1
    h = max(h, o["edgmn"])
    if o["edgmx"]:
        h = min(h, o["edgmx"])
    out = {}
    for i, v in length.items():
        n = min(max(_ceil(v / h), least), o["mxel"]) if v > 0 else 0
        out[i] = (max(n, _ceil(m.turning(i) / ang)) if v > 0 else 0, m.size.get(("LINE", i), {}).get("space", 1.0), False)
    return out


class Plan:
    """Divisions of all lines that one meshing command touches, with the conditions a regular mesh needs."""

    def __init__(self, s, lines, order, sizes=None):
        m = model(s)
        self.s, self.m = s, m
        self.lines = [i for i in dict.fromkeys(lines) if m.measure("LINE", i) > 1e-12 * m.scale()]
        ask = {i: requested(s, i, order, (sizes or {}).get(i, 0.0)) for i in self.lines}
        rest = _default(s, self.lines, order)
        self.n = {i: list(ask[i] or rest[i]) for i in self.lines}
        for i in self.lines:
            if (rec := m.mesh.get(("LINE", i))) and rec["cells"]:
                self.n[i] = [len(rec["cells"]), 1.0, "meshed"]
        self.up = {i: i for i in self.lines}
        self.sums, self.even = [], []

    def root(self, i):
        while self.up[i] != i:
            i = self.up[i]
        return i

    def equal(self, a, b):
        """Two sides (lists of lines) with the same number of divisions."""
        if len(a) == len(b) == 1:
            self.up[self.root(a[0])] = self.root(b[0])
        else:
            self.sums.append((a, b))

    def count(self, side):
        return sum(self.n[i][0] for i in side)

    def solve(self):
        groups: dict = {}
        for i in self.lines:
            groups.setdefault(self.root(i), []).append(i)
        for g in groups.values():
            for level in ("meshed", True, False):
                have = {self.n[i][0]: i for i in g if self.n[i][2] == level}
                if have:
                    break
            if len(have) > 1 and level:
                (a, i), (b, j) = list(have.items())[:2]
                raise ApdlError(f"a mapped mesh needs equal divisions on opposite sides: line {i} has {a}, line {j} has {b}")
            top = max(have)
            for i in g:
                self.n[i][0] = top
                self.n[i][2] = level if len(have) else self.n[i][2]
        for _ in range(8):
            wrong = [(a, b) for a, b in self.sums if self.count(a) != self.count(b)]
            if not wrong:
                break
            for a, b in wrong:
                if self.count(a) > self.count(b):
                    a, b = b, a
                self._grow(groups, a, self.count(b) - self.count(a), b)
        for side, k in self.even:
            r = self.count(side) % k
            if r:
                try:
                    self._grow(groups, side, k - r, side)
                except ApdlError:
                    pass                                              # a triangle takes up the odd division
        return self.n

    def _grow(self, groups, side, by, other):
        free = [i for i in side if not self.n[i][2]]
        if not free:
            raise ApdlError(f"a mapped mesh needs equal divisions on opposite sides: lines {', '.join(map(str, side))} have "
                            f"{self.count(side)}, lines {', '.join(map(str, other))} have {self.count(other)}")
        i = max(free, key=self.m.length)
        for j in groups[self.root(i)]:
            self.n[j][0] += by


def mesh_line(s, line: int, n: int, space=1.0):
    m = model(s)
    if ("LINE", line) in m.mesh:
        return
    k1, k2 = m.kps(line)
    t = division(n, space)
    x = on_curve(m, line, t[1:-1]) if n > 1 else np.zeros((0, 3))
    rec = _record(m, "LINE", line)
    ids = [_new_node(s, p, "LINE", line) for p in x]
    ends = [kp_node(s, k1), *ids, kp_node(s, k2)]
    rec.update(nodes=ids, cells=list(zip(ends, ends[1:])), at=t)


def _mesh_lines(s, plan: Plan):
    for i, (n, space, _hard) in plan.solve().items():
        mesh_line(s, i, n, space)


def chain(m, path) -> list[int]:
    """Corner nodes along lines given with their direction."""
    out: list[int] = []
    for i, sign in path:
        c = m.mesh[("LINE", i)]["cells"]
        ids = [c[0][0]] + [q[1] for q in c]
        first = m.mesh[("KP", m.kps(i)[0 if sign > 0 else 1])]["nodes"][0]
        if ids[0] != ids[-1]:
            ids = ids if ids[0] == first else ids[::-1]
        else:
            ids = ids[::sign]
        out += ids if not out else ids[1:]
    return out


# --------------------------------------------------------------------------- areas
def sides_of(s, area: int, corners=()) -> list | None:
    """The sides of an area for a mapped mesh: its lines, with concatenated ones (LCCAT) joined, or split at *corners*."""
    m = model(s)
    try:
        loops = m.loops(area)
    except ApdlError:
        return None
    if len(loops) != 1:
        return None
    loop = [x for x in loops[0] if m.length(x[0]) > 1e-12 * m.scale()]
    first = [m.kps(i)[0 if sg > 0 else 1] for i, sg in loop]
    if corners:
        at = [k for k, p in enumerate(first) if p in corners]
        if len(at) != len(set(corners)):
            raise ApdlError(f"the corners given are not all keypoints of area {area}")
        loop = loop[at[0]:] + loop[:at[0]]
        cut = [k - at[0] for k in at] + [len(loop)]
        return [loop[a:b] for a, b in zip(cut, cut[1:])]

    def joined(a, b):
        return any(a in g and b in g for g in m.concat)
    start = next((k for k in range(len(loop)) if not joined(loop[k - 1][0], loop[k][0])), 0)
    loop = loop[start:] + loop[:start]
    out = [[loop[0]]]
    for prev, x in zip(loop, loop[1:]):
        if joined(prev[0], x[0]):
            out[-1].append(x)
        else:
            out.append([x])
    return out


def _corner_angles(m, sides) -> list[float]:
    """The angle between neighbouring sides, in degrees."""
    out = []
    for a, b in zip(sides, sides[1:] + sides[:1]):
        pa, pb = m.curve(a[-1][0], 65)[1][::a[-1][1]], m.curve(b[0][0], 65)[1][::b[0][1]]
        u, v = pa[-2] - pa[-1], pb[1] - pb[0]
        out.append(math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    return out


def mappable(s, area, corners=()) -> list | None:
    """The sides, when the area has three or four of them that meet at usable angles."""
    m = model(s)
    sd = sides_of(s, area, corners)
    if sd is None or len(sd) not in (3, 4):
        return None
    ang = _corner_angles(m, sd)
    return sd if all(15 < x < 165 for x in ang) else None


def _constrain(plan: Plan, sides):
    names = [[i for i, _sg in sd] for sd in sides]
    if len(sides) == 4:
        plan.equal(names[0], names[2])
        plan.equal(names[1], names[3])
    else:
        plan.equal(names[0], names[1])
        plan.equal(names[1], names[2])
        plan.even.append((names[0], 2))


def fill_grid(s, area, bottom, right, top, left) -> list[list[int]]:
    """Nodes of a regular grid inside four sides (lists of nodes; bottom and top run left to right, the others upwards)."""
    m = model(s)
    n1, n2 = len(bottom) - 1, len(left) - 1

    def pos(ids):
        return np.array([s.db.nodes[n].xyz for n in ids])

    def frac(p):
        d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(p))
    b, r, t, le = pos(bottom), pos(right), pos(top), pos(left)
    sb, st, sl, sr = (x[:, None] if k < 2 else x[None, :] for k, x in enumerate((frac(b), frac(t), frac(le), frac(r))))
    den = 1 - (st - sb) * (sr - sl)
    u = (sb + sl * (st - sb)) / den
    v = sl + u * (sr - sl)
    u, v = u[..., None], v[..., None]
    x = ((1 - v) * b[:, None] + v * t[:, None] + (1 - u) * le[None] + u * r[None]
         - (1 - u) * (1 - v) * b[0] - u * (1 - v) * b[-1] - (1 - u) * v * t[0] - u * v * t[-1])
    inner = x[1:-1, 1:-1].reshape(-1, 3)
    inner = project(m, area, inner)
    ids = [_new_node(s, p, "AREA", area) for p in inner]
    _record(m, "AREA", area)["nodes"] += ids
    grid = [[0] * (n1 + 1) for _ in range(n2 + 1)]
    grid[0], grid[-1] = list(bottom), list(top)
    for j in range(n2 + 1):
        grid[j][0], grid[j][-1] = left[j], right[j]
    k = 0
    for i in range(1, n1):
        for j in range(1, n2):
            grid[j][i] = ids[k]
            k += 1
    return grid


def grid_cells(grid) -> list[tuple]:
    out = []
    for lo, hi in zip(grid, grid[1:]):
        for i in range(len(lo) - 1):
            c = tuple(dict.fromkeys((lo[i], lo[i + 1], hi[i + 1], hi[i])))
            if len(c) > 2:
                out.append(c)
    return out


def _mapped(s, area, sides) -> list[tuple]:
    m = model(s)
    p = [chain(m, sd) for sd in sides]
    if len(p) == 4:
        return grid_cells(fill_grid(s, area, p[0], p[1], p[2][::-1], p[3][::-1]))
    n = len(p[0]) - 1
    if n % 2:
        raise ApdlError(f"a mapped mesh of area {area}, which has three sides, needs an even number of divisions, not {n}")
    h = n // 2
    half = [q[h] for q in p]                                            # the middle of each side joined to the centre
    c = project(m, area, np.mean([s.db.nodes[n].xyz for n in [q[0] for q in p]], axis=0))[0]
    centre = _new_node(s, c, "AREA", area)
    rec = _record(m, "AREA", area)
    rec["nodes"].append(centre)
    spokes = []
    for a in half:
        t = np.linspace(0, 1, h + 1)[1:-1, None]
        x = project(m, area, s.db.nodes[a].xyz * (1 - t) + c * t)
        ids = [_new_node(s, q, "AREA", area) for q in x]
        rec["nodes"] += ids
        spokes.append([a, *ids, centre])
    cells = []
    for k in range(3):
        prev = p[k - 1]
        cells += grid_cells(fill_grid(s, area, p[k][:h + 1], spokes[k], spokes[k - 1], prev[h:][::-1]))
    return cells


def _inject(s, mm, kind, i, dims):
    """Give gmsh the mesh on what bounds an entity; returns its node numbers -> ours."""
    m = model(s)
    here: dict[int, int] = {}
    for k, j in sorted(m.below(kind, [i]), key=lambda x: DIM[x[0]]):
        if DIM[k] not in dims or (k, j) not in m.mesh:
            continue
        rec, t = m.mesh[(k, j)], m.tag[k][j]
        used = {n for c in rec["cells"] for n in c}
        ids = [n for n in rec["nodes"] if k == "KP" or n in used]
        new = list(range(len(here) + 1, len(here) + len(ids) + 1))
        here.update(zip(ids, new))
        x = np.array([s.db.nodes[n].xyz for n in ids]).ravel()
        if ids:
            par = m.g.getParametrization(DIM[k], t, x) if k == "LINE" else []
            mm.mesh.addNodes(DIM[k], t, new, x, par)
        for size, code in ((2, 1), (3, 2), (4, 3)):
            c = [here[n] for q in rec["cells"] if len(q) == size for n in q]
            if c:
                mm.mesh.addElementsByType(t, code, [], c)
    return {v: k for k, v in here.items()}


def _free(s, kind, i, quads: bool, size=0.0) -> list[tuple]:
    """Fill an area or a volume with gmsh from the nodes on its boundary."""
    m, d = model(s), DIM[kind]
    m.sync()
    t = m.tag[kind][i]
    kw = dict(Mesh_MeshOnlyEmpty=1, Mesh_MeshOnlyVisible=1, Mesh_Algorithm=8 if quads else 6, Mesh_Algorithm3D=1,
              Mesh_ElementOrder=1, Mesh_RecombineAll=0, Mesh_MeshSizeFromPoints=0, Mesh_MeshSizeExtendFromBoundary=1,
              Mesh_MeshSizeFromCurvature=0, Mesh_MeshSizeFactor=1, Mesh_MeshSizeMin=0,
              Mesh_MeshSizeMax=size or 1e22, General_NumThreads=1, Mesh_Renumber=0,
              General_AbortOnError=0)          # an exception out of generate() would leave gmsh locked for good
    import gmsh
    with _gmsh_options(**kw) as mm:
        gmsh.logger.start()
        mm.mesh.clear()
        ours = _inject(s, mm, kind, i, range(d))
        mm.setVisibility(mm.getEntities(), 0)
        mm.setVisibility([(d, t)], 1)
        if quads and d == 2:
            mm.mesh.setRecombine(2, t)
        try:
            mm.mesh.generate(d)
            tags, x, _p = mm.mesh.getNodes(d, t)
            split = _split_lines(m, mm, kind, i, ours) if d == 2 else {}
            types, _e, conn = mm.mesh.getElements(d, t)
            said = [x.split(": ", 1)[-1] for x in gmsh.logger.get() if x.startswith("Error")]
        except Exception as exc:                                       # gmsh raises plain exceptions
            raise ApdlError(f"{NAMES[kind]} {i} could not be meshed: {exc}") from None
        finally:
            gmsh.logger.stop()
            if quads and d == 2:
                mm.mesh.removeConstraints([(2, t)])
            mm.mesh.clear()
            mm.setVisibility(mm.getEntities(), 1)
    known = {2: 3, 3: 4, 4: 4}
    if said or not len(types) or any(k not in known for k in types):
        raise ApdlError(f"{NAMES[kind]} {i} could not be meshed: {said[0] if said else 'no elements were made'}")
    for line, new in split.items():
        _adopt_split(s, line, i, new, ours)
    ids = [_new_node(s, p, kind, i) for p in np.array(x).reshape(-1, 3)]
    ours.update(zip((int(n) for n in tags), ids))
    _record(m, kind, i)["nodes"] += ids
    cells = []
    for k, c in zip(types, conn):
        cells += [tuple(ours[int(n)] for n in q) for q in np.array(c).reshape(-1, known[k])]
    return cells


def _split_lines(m, mm, kind, i, ours) -> dict[int, list]:
    """Lines whose divisions gmsh has split, with the new nodes as (its number, parameter).  It does so on the seam of a
    sphere or a cone when the divisions are too coarse for the surface."""
    out = {}
    for k, j in m.below(kind, [i]):
        if k == "LINE":
            tags, _x, u = mm.mesh.getNodes(1, m.tag[k][j])
            new = [(int(n), float(p)) for n, p in zip(tags, u) if int(n) not in ours]
            if new:
                out[j] = new
    return out


def _adopt_split(s, line, area, new, ours):
    m = model(s)
    if any(m.mesh.get(("AREA", a), {}).get("cells") for a in m.owners("LINE", line) if a != area) or m.mesh[("LINE", line)]["elems"]:
        raise ApdlError(f"area {area} needs more divisions on line {line}, which is meshed already: divide it finer (LESIZE)")
    u, _p, d = m.curve(line)
    if u[0] > u[-1]:
        u, d = u[::-1], d[::-1]
    rec = m.mesh[("LINE", line)]
    at = dict(zip(chain(m, [(line, 1)])[1:-1], rec["at"][1:-1] if rec["cells"][0][0] == chain(m, [(line, 1)])[0] else 1 - rec["at"][::-1][1:-1]))
    for tag, par in new:
        f = float(np.interp(par, u, d) / max(d[0], d[-1]))
        n = _new_node(s, on_curve(m, line, np.array([f]))[0], "LINE", line)
        ours[tag], at[n] = n, f
    order = sorted(at, key=at.get)
    k1, k2 = m.kps(line)
    ends = [kp_node(s, k1), *order, kp_node(s, k2)]
    rec.update(nodes=order, cells=list(zip(ends, ends[1:])), at=np.array([0.0, *(at[n] for n in order), 1.0]))


def _orient_area(s, area, cells) -> list[tuple]:
    """Cells turned to the positive side of their area; quadrilaterals that fold over are split."""
    m = model(s)
    x = s.db.nodes
    out = []
    for c in cells:
        if len(c) == 4:
            p = [x[n].xyz for n in c]
            nrm = [np.cross(p[(k + 1) % 4] - p[k], p[k - 1] - p[k]) for k in range(4)]
            tot = np.cross(p[2] - p[0], p[3] - p[1])
            low = [v @ tot / max(np.linalg.norm(tot), 1e-300) / max(np.linalg.norm(p[(k + 1) % 4] - p[k]) * np.linalg.norm(p[k - 1] - p[k]), 1e-300)
                   for k, v in enumerate(nrm)]
            if min(low) < 0.05:
                k = int(np.argmin(low))
                out += [(c[k], c[(k + 1) % 4], c[(k + 2) % 4]), (c[k], c[(k + 2) % 4], c[(k + 3) % 4])]
                continue
        out.append(tuple(c))

    def normal(c):
        p = [x[n].xyz for n in c]
        return np.cross(p[1] - p[0], p[2] - p[0]) if len(p) == 3 else np.cross(p[2] - p[0], p[3] - p[1])
    plane = m.shape("AREA", area) == "Plane"
    c0 = max(out, key=lambda c: np.linalg.norm(normal(c)))
    if plane:
        n0 = m.area_normal(area)
    else:
        q = np.mean([x[n].xyz for n in c0], axis=0)
        q = np.array(m.g.getClosestPoint(2, m.tag["AREA"][area], q)[1])
        n0 = np.array(m.g.getNormal(m.tag["AREA"][area], q))
    return [c[::-1] for c in out] if normal(c0) @ n0 < 0 else out


def fill_area(s, area, quads: bool, key, corners=(), size=0.0):
    """The nodes and cells of an area whose lines are meshed.  key: 0 free, 1 mapped, 2 mapped if possible."""
    m = model(s)
    if (rec := m.mesh.get(("AREA", area))) and rec["cells"]:
        return
    sides = mappable(s, area, corners)
    regular = False
    if sides and quads:
        n = [len(chain(m, sd)) - 1 for sd in sides]
        regular = n[0] == n[2] and n[1] == n[3] if len(n) == 4 else n[0] == n[1] == n[2] and n[0] % 2 == 0
    if quads and key == 1 and not regular:
        raise ApdlError(f"area {area} cannot get a mapped mesh: " + (
            "it needs three or four sides that meet at usable angles (join lines with LCCAT, or use AMAP)" if not sides else
            f"the divisions of its sides are {', '.join(map(str, n))}"))
    if regular and (key != 0 or len(sides) == 4):                       # a free mesh between matching sides is regular too
        cells = _mapped(s, area, sides)
    elif not quads and key == 1 and sides and len(sides) == 4:
        q = _mapped(s, area, sides)
        cells = [t for a, b, c, d in q for t in ((a, b, c), (a, c, d))]
    else:
        cells = _free(s, "AREA", area, quads, size)
    _record(m, "AREA", area)["cells"] = _orient_area(s, area, cells)


# --------------------------------------------------------------------------- elements
def element_nodes(s, sp, cell, order) -> list[int]:
    """Nodes in APDL's order, with the repeated nodes of the collapsed shapes."""
    m = model(s)
    c = list(cell)

    def q(a, b):
        return m.mids.get(frozenset((c[a], c[b])), 0) if order == 2 else 0
    if sp.shape == "point":
        return c
    if sp.shape == "line":
        return c + ([q(0, 1)] if order == 2 else [])
    if sp.shape == "tri":
        return c + ([q(0, 1), q(1, 2), q(2, 0)] if order == 2 else [])
    if sp.shape == "quad":
        if len(c) == 3:
            return c + [c[2]] + ([q(0, 1), q(1, 2), c[2], q(2, 0)] if order == 2 else [])
        return c + ([q(0, 1), q(1, 2), q(2, 3), q(3, 0)] if order == 2 else [])
    if sp.shape == "tet":
        return c + ([q(0, 1), q(1, 2), q(2, 0), q(0, 3), q(1, 3), q(2, 3)] if order == 2 else [])
    if len(c) == 8:
        return c + ([q(*e) for e in EDGES[(3, 8)]] if order == 2 else [])
    if len(c) == 6:
        i, j, k, mm, n, o = c
        v = [i, j, k, k, mm, n, o, o]
        return v + ([q(0, 1), q(1, 2), k, q(2, 0), q(3, 4), q(4, 5), o, q(5, 3), q(0, 3), q(1, 4), q(2, 5), q(2, 5)]
                    if order == 2 else [])
    if len(c) == 5:
        a = c[4]
        return c[:4] + [a] * 4 + ([q(0, 1), q(1, 2), q(2, 3), q(3, 0), a, a, a, a, q(0, 4), q(1, 4), q(2, 4), q(3, 4)]
                                  if order == 2 else [])
    i, j, k, a = c
    return [i, j, k, k] + [a] * 4 + ([q(0, 1), q(1, 2), k, q(2, 0), a, a, a, a, q(0, 3), q(1, 3), q(2, 3), q(2, 3)]
                                     if order == 2 else [])


def emit(s, kind, i, at=None):
    """Make the elements of a meshed entity."""
    m = model(s)
    at = at or attributes(s, kind, i)
    t = s.db.etype(at["type"])
    sp = t.spec
    rec = m.mesh[(kind, i)]
    if rec["elems"]:
        s.warn(f"{NAMES[kind]} {i} is already meshed")
        return
    order = _order(s, sp)
    if order == 2:
        add_mids(s, kind, i)
    sizes = {len(c) for c in rec["cells"]}
    if sp.shape == "tri" and sizes != {3} or sp.shape == "tet" and sizes != {4}:
        raise ApdlError(f"{t.name} has no such shape: {NAMES[kind]} {i} has a mesh of {'quadrilaterals' if sp.shape == 'tri' else 'bricks or wedges'}")
    cells = rec["cells"]
    if kind == "AREA" and sp.dim == 2:                                  # plane elements run counter-clockwise
        x = s.db.nodes
        a, b, c = (x[n].xyz for n in cells[0][:3])
        if np.cross(b - a, c - a)[2] < 0:
            cells = [c[::-1] for c in cells]
    extra = []
    if kind == "LINE":
        kb = m.attr.get((kind, i), {}).get("KB")
        if kb:
            extra = [kp_node(s, kb)]
    n = max(max(s.db.elems, default=0), getattr(s.db, "numstr", {}).get("ELEM", 1) - 1)
    for c in cells:
        n += 1
        add_element(s, n, element_nodes(s, sp, c, order) + extra, (kind, i), **at)
        rec["elems"].append(n)


def _report(s, kind, ids, before):
    n, e = len(s.db.nodes) - before[0], len(s.db.elems) - before[1]
    s.out(f" {len(ids)} {NAMES[kind]}{'s' if len(ids) != 1 else ''} meshed: {n} new nodes, {e} new elements")


def _count(s):
    return len(s.db.nodes), len(s.db.elems)


def _unmeshed(s, kind, ids):
    m = model(s)
    done = [i for i in ids if m.mesh.get((kind, i), {}).get("elems")]
    if done:
        s.warn(f"{NAMES[kind]}s {', '.join(map(str, done[:5]))} are already meshed and were left as they are")
    return [i for i in ids if i not in done]


def mesh_points(s, ids):
    before = _count(s)
    for k in _unmeshed(s, "KP", ids):
        _spec(s, "KP", k)
        rec = model(s).mesh.get(("KP", k)) or {}
        n = rec.get("nodes") or [kp_node(s, k)]
        _record(model(s), "KP", k)["cells"] = [(n[0],)]
        emit(s, "KP", k)
    _report(s, "KP", ids, before)


def mesh_lines(s, ids):
    before, ids = _count(s), _unmeshed(s, "LINE", ids)
    if not ids:
        return
    order = max(_order(s, _spec(s, "LINE", i)) for i in ids)
    _mesh_lines(s, Plan(s, ids, order))
    for i in ids:
        emit(s, "LINE", i)
    _report(s, "LINE", ids, before)


def _lines_of(m, kind, ids):
    return sorted(j for k, j in m.below(kind, ids) if k == "LINE")


def _area_sizes(m, areas) -> dict:
    out: dict = {}
    for a in areas:
        z = m.size.get(("AREA", a), {}).get("size", 0.0)
        for j in _lines_of(m, "AREA", [a]) if z else ():
            out[j] = min(z, out.get(j, z))
    return out


def mesh_areas(s, ids, corners=(), key=None):
    m, o = model(s), opts(s)
    before, ids = _count(s), _unmeshed(s, "AREA", ids)
    if not ids:
        return
    specs = {i: _spec(s, "AREA", i) for i in ids}
    order = max(_order(s, sp) for sp in specs.values())
    key = (o["key"] or 0) if key is None else key
    quads = {i: sp.shape == "quad" and o["shape2"] != 1 for i, sp in specs.items()}
    plan = Plan(s, _lines_of(m, "AREA", ids), order, _area_sizes(m, ids))
    for i in ids:
        sides = mappable(s, i, corners) if quads[i] or key == 1 else None
        if key and sides:
            _constrain(plan, sides)
        elif quads[i]:
            plan.even.append(([j for j in _lines_of(m, "AREA", [i]) if j in plan.n], 2))
    _mesh_lines(s, plan)
    for i in ids:
        fill_area(s, i, quads[i], key, corners, m.size.get(("AREA", i), {}).get("size", 0.0))
        emit(s, "AREA", i)
    _report(s, "AREA", ids, before)


# --------------------------------------------------------------------------- sweeping
class Sweep:
    """A volume between a source and a target area: every line of the source faces one of the target across a side area."""

    def __init__(self, source, target):
        self.source, self.target = source, target
        self.sides = []                       # (source line, target line, side area, {source keypoint: rail line or 0})
        self.hinge = set()                    # lines that source and target share


def sweeps(s, vol) -> list[Sweep]:
    m = model(s)
    areas = sorted(j for k, j in m.below("VOLU", [vol]) if k == "AREA")
    lines = {q: {j for j in _lines_of(m, "AREA", [q]) if m.length(j) > 1e-12 * m.scale()} for q in areas}
    parts = {q: sides_of(s, q) for q in areas}
    out = []
    if len(areas) > 60:
        return out
    for a in areas:
        for b in areas:
            if a == b or len(lines[a]) != len(lines[b]):
                continue
            w = Sweep(a, b)
            w.hinge = lines[a] & lines[b]
            seen_a, seen_b = set(w.hinge), set(w.hinge)
            for q in areas:
                if q in (a, b):
                    continue
                la, lb, sd = lines[q] & lines[a], lines[q] & lines[b], parts[q]
                if len(la) != 1 or len(lb) != 1 or sd is None or len(lines[q]) != len(sd) or len(sd) not in (3, 4):
                    break
                x, y = la.pop(), lb.pop()
                rails = lines[q] - {x, y}
                ends = {k: next((r for r in rails if k in m.kps(r)), 0) for k in m.kps(x)}
                if len(rails) != len(sd) - 2 or len(sd) == 4 and (0 in ends.values() or len(set(ends.values())) != 2):
                    break
                if any(r == 0 and k not in m.kps(y) for k, r in ends.items()):
                    break
                w.sides.append((x, y, q, ends))
                seen_a.add(x)
                seen_b.add(y)
            else:
                if w.sides and seen_a == lines[a] and seen_b == lines[b]:
                    out.append(w)
    return out


def _edges(cells):
    out: dict = {}
    for k, c in enumerate(cells):
        for a, b in zip(c, c[1:] + c[:1]):
            out.setdefault(frozenset((a, b)), []).append(k)
    return out


def _march(s, area, base, left, right) -> list[list[int]]:
    """Read the rows of a regular mesh that an area already has, starting from the nodes of one side."""
    cells = model(s).mesh[("AREA", area)]["cells"]
    edges, used, grid = _edges(cells), set(), [list(base)]
    fail = ApdlError(f"area {area} already has a mesh that is not regular, so the volume behind it cannot be swept: clear it (ACLEAR)")
    for j in range(1, len(left)):
        row = [left[j]]
        for a, b in zip(grid[-1], grid[-1][1:]):
            hit = [k for k in edges.get(frozenset((a, b)), ()) if k not in used]
            if len(hit) != 1:
                raise fail
            used.add(hit[0])
            c = cells[hit[0]]
            rest = [n for n in c if n not in (a, b)]
            if len(c) == 4:
                k = c.index(b)
                nxt = c[(k + 1) % 4] if c[(k + 1) % 4] != a else c[k - 1]
            else:
                nxt = b if b in (right[j],) and right[j] == right[0] else rest[0]
            row.append(nxt)
        if row[-1] != right[j]:
            raise fail
        grid.append(row)
    return grid


def _match(s, src_cells, dst_cells, start: dict, where) -> dict:
    """Pair the nodes of two meshes with the same pattern, starting from the paired nodes on their edges."""
    pair, e1, e2 = dict(start), _edges(src_cells), _edges(dst_cells)
    fail = ApdlError(f"the meshes on areas {where[0]} and {where[1]} do not have the same pattern, so the volume between them cannot be swept")
    if len(src_cells) != len(dst_cells):
        raise fail
    done1, done2 = set(), set()
    todo = [e for e in e1 if len(e1[e]) == 1 and all(n in pair for n in e)]
    while todo:
        e = todo.pop()
        k1 = [k for k in e1[e] if k not in done1]
        k2 = [k for k in e2.get(frozenset(pair[n] for n in e), ()) if k not in done2]
        if not k1:
            continue
        if len(k1) != 1 or len(k2) != 1 or len(src_cells[k1[0]]) != len(dst_cells[k2[0]]):
            raise fail
        c, d = src_cells[k1[0]], dst_cells[k2[0]]
        done1.add(k1[0])
        done2.add(k2[0])
        a, b = tuple(e)
        n = len(c)
        i, j = c.index(a), d.index(pair[a])
        di = 1 if c[(i + 1) % n] == b else -1
        dj = 1 if d[(j + 1) % n] == pair[b] else -1
        for q in range(n):
            x, y = c[(i + di * q) % n], d[(j + dj * q) % n]
            if pair.setdefault(x, y) != y:
                raise fail
        todo += [frozenset((x, y)) for x, y in zip(c, c[1:] + c[:1]) if any(k not in done1 for k in e1[frozenset((x, y))])]
    if len(done1) != len(src_cells):
        raise fail
    return pair


def _relax(cells, inner, ring, value) -> np.ndarray:
    """Spread values given on the ring over the inner nodes (each the mean of its neighbours), by conjugate gradients."""
    at = {n: k for k, n in enumerate(inner)}
    rg = {n: k for k, n in enumerate(ring)}
    pairs = np.array([tuple(e) for e in _edges(cells)])
    deg, rhs = np.zeros(len(inner)), np.zeros((len(inner), 3))
    ii = []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            if x in at:
                deg[at[x]] += 1
                if y in at:
                    ii.append((at[x], at[y]))
                else:
                    rhs[at[x]] += value[rg[y]]
    ii = np.array(ii).reshape(-1, 2)

    def mul(v):
        r = deg[:, None] * v
        np.subtract.at(r, ii[:, 0], v[ii[:, 1]])
        return r
    x = np.zeros_like(rhs)
    r = rhs - mul(x)
    p, rr, stop = r.copy(), (r * r).sum(axis=0), 1e-20 * max((rhs * rhs).sum(), 1e-300)
    for _ in range(4 * len(inner) + 10):
        if rr.sum() <= stop:
            break
        ap = mul(p)
        al = rr / np.maximum((p * ap).sum(axis=0), 1e-300)
        x += al * p
        r -= al * ap
        new = (r * r).sum(axis=0)
        p = r + new / np.maximum(rr, 1e-300) * p
        rr = new
    return x


def _loop_normal(pts, loops):
    c = pts.mean(axis=0)
    v = np.zeros(3)
    for a, b in loops:
        v += np.cross(pts[a] - c, pts[b] - c)
    return c, v / max(np.linalg.norm(v), 1e-300)


def solid_cell(bot, top) -> tuple:
    """A brick or a wedge between two layers, or what is left of it where the layers meet."""
    n = len(bot)
    same = [k for k in range(n) if bot[k] == top[k]]
    if not same:
        return (*bot, *top)
    if n == 4 and len(same) == 2 and (same[1] - same[0]) in (1, 3):
        k = same[1] if same[1] - same[0] == 1 else same[0]                # turned so that corners 0 and 3 are on the axis
        b, t = bot[k:] + bot[:k], top[k:] + top[:k]
        return (b[0], b[1], t[1], b[3], b[2], t[2])
    if n == 3 and len(same) == 1:
        k = same[0]
        b, t = bot[k:] + bot[:k], top[k:] + top[:k]
        return (b[1], b[2], t[2], t[1], b[0])
    if n == 3 and len(same) == 2:
        k = ({0, 1, 2} - set(same)).pop()
        return (bot[(k + 1) % 3], bot[(k + 2) % 3], bot[k], top[k])
    raise ApdlError("an element touches the axis of the rotation with one corner only: mesh the area so that it has an edge there")


def turn_out(s, c) -> tuple:
    """A volume cell with its node order made right-handed."""
    p = [s.db.nodes[n].xyz for n in c]
    if len(c) == 4:
        v = np.cross(p[1] - p[0], p[2] - p[0]) @ (p[3] - p[0])
        return c if v > 0 else (c[0], c[2], c[1], c[3])
    if len(c) == 5:
        v = np.cross(p[2] - p[0], p[3] - p[1]) @ (p[4] - (p[0] + p[2]) / 2)
        return c if v > 0 else (c[0], c[3], c[2], c[1], c[4])
    h = len(c) // 2
    nrm = np.cross(p[1] - p[0], p[2] - p[0]) if h == 3 else np.cross(p[2] - p[0], p[3] - p[1])
    return c if nrm @ (np.mean(p[h:], axis=0) - np.mean(p[:h], axis=0)) > 0 else (*c[h:], *c[:h])


def sweep_volume(s, vol, w: Sweep):
    """Carry the mesh of the source area through the volume, layer by layer."""
    m, x = model(s), s.db.nodes
    src = m.mesh[("AREA", w.source)]["cells"]
    col: dict[int, list[int]] = {}                                      # source node -> its node on every layer
    rails = {r for *_q, ends in w.sides for r in ends.values() if r}
    layers = {len(m.mesh[("LINE", r)]["cells"]) for r in rails}
    if len(layers) != 1:
        raise ApdlError(f"volume {vol} cannot be swept: the lines between source and target have {sorted(layers)} divisions")
    layers = layers.pop()
    for ls, lt, q, ends in w.sides:
        ka, kb = m.kps(ls)
        base, top = chain(m, [(ls, 1)]), chain(m, [(lt, 1)])
        far = {}
        for k, r in ends.items():
            if r == 0:
                far[k] = [kp_node(s, k)] * (layers + 1)
            else:
                far[k] = chain(m, [(r, 1 if m.kps(r)[0] == k else -1)])
        left, right = far[ka], far[kb]
        if top[0] != left[-1]:
            top = top[::-1]
        if m.mesh.get(("AREA", q), {}).get("cells"):
            grid = _march(s, q, base, left, right)
        else:
            grid = fill_grid(s, q, base, right, top, left)
            m.mesh[("AREA", q)]["cells"] = _orient_area(s, q, grid_cells(grid))
        for i, n in enumerate(base):
            col[n] = [row[i] for row in grid]
    for h in w.hinge:
        for n in chain(m, [(h, 1)]):
            col.setdefault(n, [n] * (layers + 1))
    ring = list(col)
    where = {n: k for k, n in enumerate(ring)}
    inner = sorted({n for c in src for n in c} - set(ring))
    edges = _edges(src)
    rim = []
    for c in src:
        for a, b in zip(c, c[1:] + c[:1]):
            if len(edges[frozenset((a, b))]) == 1:
                rim.append((where[a], where[b]))
    r0 = np.array([x[n].xyz for n in ring])
    p0 = np.array([x[n].xyz for n in inner]).reshape(-1, 3)
    c0, n0 = _loop_normal(r0, rim)
    size = np.ptp(r0, axis=0).max()

    def layer(k):
        """Inner nodes carried by the motion of the edge: the best linear map, plus what it misses spread smoothly."""
        rk = np.array([x[col[n][k]].xyz for n in ring])
        ck, nk = _loop_normal(rk, rim)
        a = np.vstack([r0 - r0.mean(axis=0), n0 * size])
        b = np.vstack([rk - rk.mean(axis=0), nk * size])
        t = np.linalg.lstsq(a, b, rcond=None)[0]
        q = (p0 - r0.mean(axis=0)) @ t + rk.mean(axis=0)
        miss = rk - ((r0 - r0.mean(axis=0)) @ t + rk.mean(axis=0))
        if np.abs(miss).max() > 1e-9 * size and len(inner):
            q = q + _relax(src, inner, ring, miss)
        return q
    last = layer(layers) if len(inner) else p0
    if m.mesh.get(("AREA", w.target), {}).get("cells"):
        pair = _match(s, src, m.mesh[("AREA", w.target)]["cells"], {n: col[n][-1] for n in ring}, (w.source, w.target))
        end = [pair[n] for n in inner]
    else:
        end = [_new_node(s, p, "AREA", w.target) for p in project(m, w.target, last)] if len(inner) else []
        for n, e in zip(inner, end):
            col[n] = [e]
        rec = _record(m, "AREA", w.target)
        rec["nodes"] += end
        rec["cells"] = _orient_area(s, w.target, [tuple(col[n][-1] for n in c) for c in src])
    rec = _record(m, "VOLU", vol)
    if len(inner):
        off = np.array([x[n].xyz for n in end]) - last
        rail = chain(m, [(max(rails), 1)])
        d = np.concatenate([[0.0], np.cumsum([np.linalg.norm(x[b].xyz - x[a].xyz) for a, b in zip(rail, rail[1:])])])
        frac = d / d[-1]
        if m.kps(max(rails))[0] not in {k for ls, *_r in w.sides for k in m.kps(ls)}:
            frac = 1 - frac[::-1]
        mids = []
        for k in range(1, layers):
            ids = [_new_node(s, p, "VOLU", vol) for p in layer(k) + frac[k] * off]
            rec["nodes"] += ids
            mids.append(ids)
        for j, n in enumerate(inner):
            col[n] = [n] + [ids[j] for ids in mids] + [end[j]]
    rec["cells"] = [turn_out(s, solid_cell(tuple(col[n][k] for n in c), tuple(col[n][k + 1] for n in c)))
                    for k in range(layers) for c in src]


def _regular_area(m, area) -> bool:
    return bool(m.mesh.get(("AREA", area), {}).get("cells"))


def _best(m, options: list[Sweep]) -> Sweep:
    """The sweep that starts from an area that is meshed already, if there is one."""
    return max(options, key=lambda w: (_regular_area(m, w.source), not _regular_area(m, w.target)))


def mesh_volumes(s, ids, mode="mesh", source=0, target=0):
    """mode: mesh (VMESH) or sweep (VSWEEP)."""
    m, o = model(s), opts(s)
    before, ids = _count(s), _unmeshed(s, "VOLU", ids)
    if not ids:
        return
    specs = {i: _spec(s, "VOLU", i) for i in ids}
    order = max(_order(s, sp) for sp in specs.values())
    how: dict[int, list] = {}
    for i, sp in specs.items():
        ways = []
        if sp.shape == "hex" and (mode == "sweep" or o["shape3"] != 1 and o["key"] != 0 or o["shape3"] == 0 and o["key"] != 0):
            ways = sweeps(s, i)
            if source:
                ways = [w for w in ways if w.source == source and target in (0, w.target)]
            if mode == "mesh":
                ways = [w for w in ways if mappable(s, w.source)]
        if not ways:
            if mode == "sweep" and not o["ext_tets"]:
                if len(ids) == 1:
                    raise ApdlError(f"volume {i} cannot be swept: it has no source and target area joined by regular sides")
                s.warn(f"volume {i} cannot be swept and is left without a mesh (EXTOPT,VSWE,TETS,ON would fill it with tetrahedra)")
                continue
            if mode == "mesh" and sp.shape == "hex" and o["shape3"] == 0:
                raise ApdlError(f"volume {i} cannot get a mesh of bricks: " + (
                    "bricks need MSHKEY,1 or VSWEEP" if o["key"] == 0 else "its faces do not form a regular block"))
            if mode == "mesh" and o["key"] == 1 and o["shape3"] != 1 and sp.shape == "hex":
                raise ApdlError(f"volume {i} cannot get a mapped mesh: its faces do not form a regular block")
            if sp.shape == "hex" and o["shape3"] is None and mode == "mesh" and o["key"] is None:
                s.note(f"volume {i} is not a regular block and is filled with tetrahedra")
        how[i] = ways
    if not how:
        return
    areas = {i: sorted(j for k, j in m.below("VOLU", [i]) if k == "AREA") for i in how}
    plan = Plan(s, _lines_of(m, "VOLU", list(how)), order, _area_sizes(m, {a for q in areas.values() for a in q}))
    ext = o["ext_div"]
    for i, ways in how.items():
        if not ways:
            continue
        w = _best(m, ways)
        for ls, lt, _q, ends in w.sides:
            plan.equal([ls], [lt])
            r = [x for x in ends.values() if x]
            for a, b in zip(r, r[1:]):
                plan.equal([a], [b])
            for x in r if ext and mode == "sweep" else ():
                if not plan.n[x][2]:
                    plan.n[x] = [ext, o["ext_space"], True]
        sd = mappable(s, w.source)
        if sd:
            _constrain(plan, sd)
        else:
            plan.even.append(([j for j in _lines_of(m, "AREA", [w.source]) if j in plan.n], 2))
    # neighbouring rails meet in side areas, so all of them end up equal; sides that share a rail join their groups above
    _mesh_lines(s, plan)
    for i, ways in how.items():
        if ways:
            w = _best(m, ways)
            fill_area(s, w.source, o["shape2"] != 1 or mode == "mesh", 2)
            sweep_volume(s, i, w)
        else:
            for a in areas[i]:
                if any(len(c) == 4 for c in m.mesh.get(("AREA", a), {}).get("cells", ())):
                    raise Unsupported(f"volume {i} needs tetrahedra, but its area {a} is meshed with quadrilaterals; the pyramids "
                                      "between them (MOPT,PYRA) are not supported yet")
                fill_area(s, a, False, 0, size=m.size.get(("AREA", a), {}).get("size", 0.0))
            cells = _free(s, "VOLU", i, False)
            _record(m, "VOLU", i)["cells"] = [turn_out(s, c) for c in cells]
        emit(s, "VOLU", i)
        if o["ext_clear"] and ways and mode == "sweep":
            drop_elements(s, "AREA", w.source)
    _report(s, "VOLU", list(how), before)


def extrude_mesh(s, area, vol, top):
    """VEXT, VROTAT, VOFFST, VDRAG of a meshed area: elements in the new volume."""
    m, o = model(s), opts(s)
    if not m.mesh.get(("AREA", area), {}).get("cells"):
        return
    t = s.db.etype(s.db.attr["TYPE"]).spec
    if t is None or t.shape != "hex":
        s.warn(f"volume {vol} gets no elements: the current element type (TYPE) does not fill volumes")
        return
    w = next((w for w in sweeps(s, vol) if (w.source, w.target) == (area, top)), None)
    if w is None:
        raise ApdlError(f"the mesh of area {area} cannot be carried through volume {vol}")
    rails = sorted({r for *_q, ends in w.sides for r in ends.values() if r})
    plan = Plan(s, _lines_of(m, "VOLU", [vol]), _order(s, t))
    n = o["ext_div"] or o["ndiv"]
    for r in rails:
        if n and plan.n[r][2] != "meshed":
            plan.n[r] = [n, o["ext_space"], True]
        plan.equal([rails[0]], [r])
    for ls, lt, *_r in w.sides:
        plan.equal([ls], [lt])
    before = _count(s)
    _mesh_lines(s, plan)
    sweep_volume(s, vol, w)
    pat = m.mesh[("AREA", area)]["elems"]
    at = attributes(s, "VOLU", vol) | {"type": s.db.attr["TYPE"]}
    for name, key, on in zip(("mat", "real", "esys", "sec"), ("MAT", "REAL", "ESYS", "SECNUM"), o["ext_attr"]):
        at[name] = getattr(s.db.elems[pat[0]], name) if on and pat else s.db.attr[key]
    emit(s, "VOLU", vol, at)
    if o["ext_clear"]:
        drop_elements(s, "AREA", area)
    _report(s, "VOLU", [vol], before)


# --------------------------------------------------------------------------- copies
def _mirror_cell(kind, c):
    if DIM[kind] < 3:
        return c[::-1] if DIM[kind] == 2 else c
    return {4: lambda: (c[0], c[2], c[1], c[3]), 5: lambda: (c[0], c[3], c[2], c[1], c[4]), 6: lambda: (*c[3:], *c[:3]),
            8: lambda: (*c[4:], *c[:4])}[len(c)]()


def copy_mesh(s, kind, i, new, f, mirrored=False):
    """Give a copied entity the mesh of the original; *f* moves a point from one to the other."""
    m = model(s)
    twin = {(kind, i): (kind, new)}
    low = m.below(kind, [new])
    for k, j in m.below(kind, [i]):
        here = m.signature(k, j)
        here = np.concatenate([f(here[:3]), here[3:]])
        q, off = min(((q, np.abs(m.signature(k, q) - here).max()) for kk, q in low if kk == k), key=lambda t: t[1])
        if off > 1e-6 * m.scale():
            raise ApdlError(f"the mesh of {NAMES[kind]} {i} cannot be copied: its {NAMES[k]} {j} was not found again")
        twin[(k, j)] = (k, q)
    nodes: dict = {}
    for (k, j), (k2, j2) in sorted(twin.items(), key=lambda t: DIM[t[0][0]]):
        old = m.mesh.get((k, j))
        if not old:
            continue
        if (k2, j2) in m.mesh:                                          # shared with an earlier copy: the nodes are there
            have = m.mesh[(k2, j2)]["nodes"]
            for n in old["nodes"]:
                p = f(s.db.nodes[n].xyz)
                nodes[n] = min(have, key=lambda q: np.linalg.norm(s.db.nodes[q].xyz - p))
            continue
        for n in old["nodes"]:
            nodes[n] = _new_node(s, f(s.db.nodes[n].xyz), k2, j2)
        rec = _record(m, k2, j2)
        rec["nodes"] = [nodes[n] for n in old["nodes"]]
        cells = [tuple(nodes[n] for n in c) for c in old["cells"]]
        rec["cells"] = [_mirror_cell(k, c) for c in cells] if mirrored else cells
        if k == "LINE":
            rec["at"] = old["at"]
            a = s.db.nodes[cells[0][0]].xyz
            ends = [m.centre("KP", q) for q in m.kps(j2)]
            if np.linalg.norm(a - ends[0]) > np.linalg.norm(a - ends[1]):
                rec["cells"] = [c[::-1] for c in cells[::-1]]
                rec["at"] = 1 - old["at"][::-1]
    for key, n in list(m.mids.items()):
        if n in nodes and all(q in nodes for q in key):
            m.mids[frozenset(nodes[q] for q in key)] = nodes[n]
    for (k, j), (k2, j2) in twin.items():
        old = m.mesh.get((k, j), {}).get("elems")
        if old and not m.mesh[(k2, j2)]["elems"] and (k, j) == (kind, i):
            e = s.db.elems[old[0]]
            emit(s, k2, j2, {"type": e.type, "mat": e.mat, "real": e.real, "sec": e.sec, "esys": e.esys})


# --------------------------------------------------------------------------- clearing
def drop_elements(s, kind, i):
    m = model(s)
    rec = m.mesh.get((kind, i))
    for e in rec["elems"] if rec else ():
        s.db.elems.pop(e, None)
        s.db.sel["ELEM"].discard(e)
        s.db.bfe.pop(e, None)
        for key in [k for k in s.db.sfe if k[0] == e]:
            del s.db.sfe[key]
    if rec:
        rec["elems"] = []


def clear(s, kind, ids):
    """KCLEAR, LCLEAR, ACLEAR, VCLEAR: elements go, and the nodes that nothing else needs."""
    m = model(s)
    for i in ids:
        if (kind, i) not in m.mesh:
            continue
        drop_elements(s, kind, i)
        # an entity keeps its nodes while it has elements or bounds something that is meshed
        family = sorted({(kind, i)} | m.below(kind, [i]), key=lambda x: -DIM[x[0]])
        for k, j in family:
            rec = m.mesh.get((k, j))
            if not rec or rec["elems"]:
                continue
            if any((k, j) in m.below(k2, [j2]) for k2, j2 in list(m.mesh) if DIM[k2] > DIM[k]):
                continue
            used = {n for e in s.db.elems.values() for n in e.nodes} if rec["nodes"] else set()
            for n in rec["nodes"]:
                if n in used:
                    continue
                s.db.nodes.pop(n, None)
                s.db.node_solid.pop(n, None)
                s.db.sel["NODE"].discard(n)
                for table in (s.db.d, s.db.f, s.db.bf):
                    table.pop(n, None)
            del m.mesh[(k, j)]
        m.mids = {k: n for k, n in m.mids.items() if n in s.db.nodes and all(q in s.db.nodes for q in k)}
        s.db.next_node = 1
