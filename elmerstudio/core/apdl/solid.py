"""The solid model: keypoints, lines, areas and volumes in OpenCASCADE (through gmsh), under APDL's numbers.

APDL numbers and OpenCASCADE tags are kept apart.  A boolean operation may give an old tag to another shape, so after every
operation that changes shapes the entities are recognised by their geometry (centre, size, bounding box), never by tag.
New entities get the lowest numbers that were free before the operation, as in APDL: VSBV,1,2 leaves volume 3.
"""
from __future__ import annotations

import math

import numpy as np

from ..gmsh_session import session
from .values import ApdlError, Unsupported

DIM = {"KP": 0, "LINE": 1, "AREA": 2, "VOLU": 3}
KIND = {v: k for k, v in DIM.items()}


class SolidModel:
    def __init__(self, s):
        import gmsh
        self.s = s
        self._session = session("apdl")
        self._session.__enter__()
        self.g, self.occ = gmsh.model, gmsh.model.occ
        gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 0)
        self.tag: dict[str, dict[int, int]] = {k: {} for k in DIM}
        self.num: dict[str, dict[int, int]] = {k: {} for k in DIM}
        self.xyz: dict[int, np.ndarray] = {}                # keypoint positions
        self.attr: dict[tuple, dict] = {}                   # (kind, number) -> KATT, LATT, AATT, VATT
        self.size: dict[tuple, dict] = {}                   # (kind, number) -> LESIZE, KESIZE, AESIZE
        self.normal: dict[int, np.ndarray] = {}             # area -> the positive side given by its keypoint order
        self.loads: dict[tuple, dict] = {}                  # (kind, number) -> label -> value (solid model loads)
        self.mesh: dict[tuple, dict] = {}                   # filled by mesher.py
        self.mids: dict[frozenset, int] = {}                # edge (two corner nodes) -> its midside node
        self.concat: list[set] = []                         # lines joined by LCCAT
        self._scale = 0.0
        self.flipped: set[int] = set()                      # lines that run against the kernel's curve
        self.dirty = False
        self._below: dict = {}
        self._point: dict = {}

    def close(self):
        if self._session is not None:
            self._session.__exit__(None, None, None)
            self._session = None

    # ------------------------------------------------------------------ bookkeeping
    def sync(self):
        if self.dirty:
            self.occ.synchronize()
            self.dirty = False

    def changed(self):
        self.dirty = True
        self._below.clear()
        self._point.clear()
        self._scale = 0.0

    def ids(self, kind: str):
        return self.tag[kind].keys()

    def dt(self, kind: str, i: int) -> tuple[int, int]:
        if i not in self.tag[kind]:
            raise ApdlError(f"{NAMES[kind]} {i} does not exist")
        return DIM[kind], self.tag[kind][i]

    def add(self, kind: str, tag: int, number: int = 0, taken=()) -> int:
        have = self.tag[kind]
        if not number:
            number = getattr(self.s.db, "numstr", {}).get(kind, 1)
            while number in have or number in taken:
                number += 1
        have[number] = tag
        self.num[kind][tag] = number
        self.s.db.sel[kind].add(number)
        return number

    def adopt(self, dimtags, taken=None):
        """Number the shapes and everything that bounds them, lowest dimension first."""
        self.sync()
        todo: dict[int, list] = {0: [], 1: [], 2: [], 3: []}
        level = [tuple(d) for d in dimtags]
        while level:
            low = []
            for d, t in level:
                if t not in todo[d]:
                    todo[d].append(t)
                    if d:
                        low += self.g.getBoundary([(d, t)], combined=False, oriented=False)
            level = list(dict.fromkeys(low))
        for d in range(4):
            for t in sorted(todo[d]):
                if t not in self.num[KIND[d]] and not self.collapsed(d, t):
                    n = self.add(KIND[d], t, taken=(taken or {}).get(KIND[d], ()))
                    if d == 0:
                        self.xyz[n] = np.array(self.g.getValue(0, t, []))
        return [self.num[KIND[d]][t] for d, t in dimtags if t in self.num[KIND[d]] or not self.collapsed(d, t)]

    def collapsed(self, d, t) -> bool:
        """The kernel closes a sphere or a cone tip with a line of no length; it is not a line of the model."""
        return d == 1 and self.occ.getMass(1, t) < 1e-12 * self.scale()

    def forget(self, kind, i):
        t = self.tag[kind].pop(i)
        self.num[kind].pop(t, None)
        self.s.db.sel[kind].discard(i)
        for table in (self.attr, self.size, self.loads):
            table.pop((kind, i), None)
        if kind == "KP":
            self.xyz.pop(i, None)
        if kind == "AREA":
            self.normal.pop(i, None)
        if kind == "LINE":
            self.flipped.discard(i)

    def _signature(self, d, t) -> np.ndarray:
        if d == 0:
            return np.array(self.g.getValue(0, t, []))
        m = self.occ.getMass(d, t)
        return np.array([*self.occ.getCenterOfMass(d, t), m ** (1 / d)])

    def signature(self, kind: str, i: int) -> np.ndarray:
        """Centre of mass and size: what tells two entities apart whatever their numbers."""
        self.sync()
        return self._signature(*self.dt(kind, i))

    def change(self, fn, parents=()):
        """Run *fn*, which changes existing shapes, and find every entity again.  *parents*: (kind, number) whose attributes
        the pieces inherit through the map fn returns: (result, [(parent, [dimtags])])."""
        self.sync()
        for key in self.mesh:
            if key in parents or key[0] != "KP" and any(key in self.below(k, [i]) for k, i in parents):
                raise ApdlError(f"{NAMES[key[0]]} {key[1]} is meshed: clear the mesh first (VCLEAR, ACLEAR, LCLEAR)")
        old = {k: {n: (t, self._signature(DIM[k], t)) for n, t in v.items()} for k, v in self.tag.items()}
        ends = {i: self.kps(i) for i in self.tag["LINE"]}
        result, children = fn(self.occ)
        self.changed()
        self.sync()
        bb = self.g.getBoundingBox(-1, -1) if self.g.getEntities() else (0,) * 6
        tol = 1e-6 * (math.dist(bb[:3], bb[3:]) or 1.0)
        taken = {k: set(v) for k, v in old.items()}
        fresh = []
        for kind, d in DIM.items():
            tags = [t for _d, t in self.g.getEntities(d)]
            sig = {t: self._signature(d, t) for t in tags}
            self.tag[kind], self.num[kind] = {}, {}
            left = dict(sig)
            missing = []
            for n, (t, v) in old[kind].items():             # first the same shape under the same tag, then under another
                if t in left and np.abs(left[t] - v).max() <= tol:
                    self.tag[kind][n], self.num[kind][t] = t, n
                    del left[t]
                else:
                    missing.append((n, v))
            if missing and left:
                keys = list(left)
                m = np.array([left[t] for t in keys])
                for n, v in missing:
                    e = np.abs(m - v).max(axis=1)
                    k = int(np.argmin(e))
                    if e[k] <= tol and keys[k] in left:
                        self.tag[kind][n], self.num[kind][keys[k]] = keys[k], n
                        del left[keys[k]]
            for n in old[kind]:
                if n not in self.tag[kind]:
                    self.tag[kind][n] = -1
                    self.forget(kind, n)
            fresh += [(d, t) for t in left]
        self.xyz = {n: np.array(self.g.getValue(0, t, [])) for n, t in self.tag["KP"].items()}
        for i, (a, b) in ends.items():                              # a rebuilt line can run the other way
            if a != b and i in self.tag["LINE"] and self.kps(i) == (b, a):
                self.flipped ^= {i}
        keep = {p: self.attr[p] for p in parents if p in self.attr} | getattr(self, "_parent_attr", {})
        self.adopt(fresh, taken)
        for parent, dts in children:
            for d, t in dts:
                key = (KIND[d], self.num[KIND[d]].get(t))
                if parent in keep and key not in self.attr:
                    self.attr[key] = dict(keep[parent])
        return [self.num[KIND[d]][t] for d, t in result if t in self.num[KIND[d]]]

    # ------------------------------------------------------------------ questions
    def below(self, kind: str, ids) -> set[tuple]:
        """(kind, number) of everything that bounds the entities."""
        out = set()
        self.sync()
        for i in ids:
            if (kind, i) not in self._below:
                here, level = set(), [self.dt(kind, i)]
                while level and level[0][0] > 0:
                    level = list({b for dt in level for b in self.g.getBoundary([dt], combined=False, oriented=False)})
                    here |= {(KIND[d], self.num[KIND[d]][t]) for d, t in level if t in self.num[KIND[d]] or not self.collapsed(d, t)}
                self._below[(kind, i)] = here
            out |= self._below[(kind, i)]
        return out

    def owners(self, kind: str, i: int) -> list[int]:
        """Entities one dimension higher that this one bounds."""
        up = KIND[DIM[kind] + 1]
        return [j for j in self.ids(up) if (kind, i) in self.below(up, [j])]

    def exterior(self, kind: str) -> set[int]:
        up = {"LINE": "AREA", "AREA": "VOLU"}[kind]
        count: dict = {}
        for j in self.s.db.sel[up]:
            for k, i in self.below(up, [j]):
                if k == kind:
                    count[i] = count.get(i, 0) + 1
        return {i for i, c in count.items() if c == 1}

    def kps(self, line: int) -> tuple[int, int]:
        """First and second keypoint of a line, in its direction."""
        self.sync()
        d, t = self.dt("LINE", line)
        ends = [self.num["KP"][p] for _d, p in self.g.getBoundary([(d, t)], combined=False, oriented=False)]
        if len(ends) < 2:
            return (ends[0], ends[0]) if ends else (0, 0)
        lo, _hi = self.g.getParametrizationBounds(1, t)
        a = np.array(self.g.getValue(1, t, [lo[0]]))
        near = np.linalg.norm(self.xyz[ends[0]] - a) <= np.linalg.norm(self.xyz[ends[1]] - a)
        return tuple(ends) if near != (line in self.flipped) else tuple(ends[::-1])

    def measure(self, kind: str, i: int) -> float:
        return float(self.occ.getMass(*self.dt(kind, i)))

    def length(self, line: int) -> float:
        return self.measure("LINE", line)

    def shape(self, kind: str, i: int) -> str:
        """The kernel's name of the geometry: Line, Circle, Plane, Cylinder ..."""
        self.sync()
        return self.g.getType(*self.dt(kind, i))

    def scale(self) -> float:
        """The size of the whole model."""
        if not self._scale:
            self.sync()
            bb = self.g.getBoundingBox(-1, -1)
            self._scale = math.dist(bb[:3], bb[3:]) or 1.0
        return self._scale

    def curve(self, line: int, n: int = 201):
        """Points along a line at even steps of its parameter: (parameters, points, arc length up to each)."""
        self.sync()
        _d, t = self.dt("LINE", line)
        if self.g.getType(1, t) == "Line":
            n = 2
        lo, hi = self.g.getParametrizationBounds(1, t)
        u = np.linspace(lo[0], hi[0], n)[::-1 if line in self.flipped else 1]
        p = np.array(self.g.getValue(1, t, u)).reshape(-1, 3)
        return u, p, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])

    def turning(self, line: int) -> float:
        """The angle a line turns through, in degrees."""
        _u, p, _s = self.curve(line, 65)
        v = np.diff(p, axis=0)
        v = v / np.linalg.norm(v, axis=1)[:, None]
        if len(v) < 2:
            return 0.0
        # n chords make n - 1 corners; the two half chords at the ends turn as much again as one corner
        return float(np.degrees(np.arccos(np.clip((v[1:] * v[:-1]).sum(axis=1), -1, 1)).sum())) * len(v) / (len(v) - 1)

    def radius(self, line: int) -> float | None:
        """The radius of a circular line, None for others."""
        _u, p, _s = self.curve(line, 9)
        if len(p) < 9:
            return None
        c = circle(p[0], p[3], p[6])
        r = np.linalg.norm(p - c[0], axis=1) if c is not None else np.array([0, 1])
        return float(r[0]) if np.ptp(r) < 1e-6 * r[0] else None

    def centre(self, kind: str, i: int) -> np.ndarray:
        """The place an entity is selected by (LOC): the middle of a line, a point on an area, the centre of a volume."""
        if kind == "KP":
            if i not in self.xyz:
                raise ApdlError(f"keypoint {i} does not exist")
            return self.xyz[i]
        if (kind, i) not in self._point:
            d, t = self.dt(kind, i)
            self.sync()
            if kind == "LINE":
                _u, p, s = self.curve(i)
                x = np.array([np.interp(s[-1] / 2, s, p[:, k]) for k in range(3)])
            elif kind == "AREA" and self.g.getType(2, t) != "Plane":
                lo, hi = self.g.getParametrizationBounds(2, t)
                x = np.array(self.g.getValue(2, t, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]))
            else:
                x = np.array(self.occ.getCenterOfMass(d, t))
            self._point[(kind, i)] = x
        return self._point[(kind, i)]

    def attribute(self, kind, i, item) -> int:
        return int(self.attr.get((kind, i), {}).get({"SEC": "SECNUM"}.get(item, item), 0))

    def area_normal(self, i: int) -> np.ndarray:
        if i in self.normal:
            return self.normal[i]
        _d, t = self.dt("AREA", i)
        self.sync()
        lo, hi = self.g.getParametrizationBounds(2, t)
        return np.array(self.g.getNormal(t, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]))

    def select_below(self, kind, how, found):
        """KSWP of LSEL, ASEL, VSEL: the entities below go with them."""
        parts = self.below(kind, found)
        for k in DIM:
            if DIM[k] < DIM[kind]:
                self.s.db.apply(how, k, {i for kk, i in parts if kk == k})

    def loops(self, area: int) -> list[list[tuple[int, int]]]:
        """The closed loops of an area: lists of (line, +1 or -1), each line ending where the next begins."""
        lines = sorted(i for k, i in self.below("AREA", [area]) if k == "LINE")
        ends = {i: self.kps(i) for i in lines}
        out, left = [], list(lines)
        while left:
            i = left.pop(0)
            loop, at, first = [(i, 1)], ends[i][1], ends[i][0]
            while at != first:
                j = next((j for j in left if at in ends[j]), None)
                if j is None:
                    raise ApdlError(f"the lines of area {area} do not close")
                left.remove(j)
                sign = 1 if ends[j][0] == at else -1
                loop.append((j, sign))
                at = ends[j][1] if sign == 1 else ends[j][0]
            out.append(loop)
        size = [max(np.ptp([self.xyz[k] for i, _s in lp for k in ends[i]] + [self.centre("LINE", i) for i, _s in lp], axis=0))
                for lp in out]
        return [out[k] for k in np.argsort(size)[::-1]]                 # the outer loop first

    # ------------------------------------------------------------------ construction
    def keypoint(self, p, number: int = 0) -> int:
        p = np.asarray(p, float)
        if number in self.tag["KP"]:
            if self.owners_of_kp(number):
                raise ApdlError(f"keypoint {number} is attached to a line and cannot be moved")
            self.occ.remove([self.dt("KP", number)])
            self.forget("KP", number)
        t = self.occ.addPoint(*p)
        self.changed()
        n = self.add("KP", t, number)
        self.xyz[n] = p
        return n

    def owners_of_kp(self, n) -> list[int]:
        return self.owners("KP", n) if self.tag["LINE"] else []

    def find_line(self, a: int, b: int, straight=False) -> int | None:
        for i in self.owners_of_kp(a):
            if set(self.kps(i)) == {a, b} and (not straight or self.shape("LINE", i) == "Line"):
                return i
        return None

    def _line(self, tag, number=0) -> int:
        self.changed()
        return self.add("LINE", tag, number)

    def straight(self, a: int, b: int) -> int:
        if a == b or np.linalg.norm(self.centre("KP", a) - self.centre("KP", b)) == 0:
            raise ApdlError(f"a line from keypoint {a} to {b} has no length")
        old = self.find_line(a, b, True)
        return old if old else self._line(self.occ.addLine(self.tag["KP"][a], self.tag["KP"][b]))

    def arc(self, a: int, b: int, through) -> int:
        """Circular arc from keypoint *a* to *b* through a point."""
        m = self.occ.addPoint(*through)
        t = self.occ.addCircleArc(self.tag["KP"][a], m, self.tag["KP"][b], center=False)
        self.occ.remove([(0, m)])
        return self._line(t)

    def spline(self, a: int, pts, b: int) -> int:
        mid = [self.occ.addPoint(*p) for p in pts]
        t = self.occ.addSpline([self.tag["KP"][a], *mid, self.tag["KP"][b]])
        self.occ.remove([(0, m) for m in mid])
        return self._line(t)

    def line_in(self, cs, a: int, b: int) -> int:
        """A line in a coordinate system: straight in its coordinates, so an arc or a spiral in a cylindrical one."""
        if cs.kind == 0:
            return self.straight(a, b)
        old = self.find_line(a, b)
        if old:
            return old
        p, q = cs.to_local(self.centre("KP", a)), cs.to_local(self.centre("KP", b))
        for k in ((1,) if cs.kind == 1 else (1, 2)):                    # the short way round
            q[k] = p[k] + (q[k] - p[k] + 180) % 360 - 180 or q[k]
            if abs(q[k] - p[k]) == 180:
                q[k] = p[k] + 180
        if p[0] < 1e-12:
            p[1:3] = [q[1], p[2] if cs.kind == 1 else q[2]]
        if q[0] < 1e-12:
            q[1:3] = [p[1], q[2] if cs.kind == 1 else p[2]]
        if cs.kind == 2:                                                # the poles have no angle of their own
            if abs(abs(p[2]) - 90) < 1e-9:
                p[1] = q[1]
            elif abs(abs(q[2]) - 90) < 1e-9:
                q[1] = p[1]
        at = [cs.to_global(p + (q - p) * t) for t in np.linspace(0, 1, 17)]
        c = circle(at[0], at[8], at[16])
        chord = np.linalg.norm(at[16] - at[0])
        off = max(np.linalg.norm(np.cross(x - at[0], (at[16] - at[0]) / chord)) for x in at)
        if off < 1e-9 * chord:
            return self.straight(a, b)
        if c is not None and np.ptp(np.linalg.norm(np.array(at) - c[0], axis=1)) < 1e-9 * c[1] and \
                abs(np.dot(np.array(at) - c[0], c[2])).max() < 1e-9 * c[1]:
            return self.arc(a, b, at[8])
        return self.spline(a, at[1:-1], b)

    def area(self, lines: list[int], number=0, normal=None) -> int:
        """An area inside a loop of lines, in any order; more than one loop makes holes."""
        groups, left = [], list(dict.fromkeys(abs(i) for i in lines))
        for i in left:
            self.dt("LINE", i)
        ends = {i: self.kps(i) for i in left}
        while left:
            i = left.pop(0)
            loop, at = [i], ends[i][1]
            while at != ends[i][0]:
                j = next((j for j in left if at in ends[j]), None)
                if j is None:
                    raise ApdlError(f"lines {', '.join(map(str, sorted(ends)))} do not form a closed loop")
                left.remove(j)
                loop.append(j)
                at = ends[j][0] if ends[j][1] == at else ends[j][1]
            groups.append(loop)
        pts = np.vstack([self.curve(i, 9)[1] for g in groups for i in g])
        c = pts.mean(axis=0)
        _u, w, v = np.linalg.svd(pts - c)
        if w[1] <= 1e-9 * w[0]:
            raise ApdlError("the lines of an area lie on one straight line")
        loops = [self.occ.addCurveLoop([self.tag["LINE"][i] for i in g]) for g in groups]
        if w[2] <= 1e-7 * w[0]:
            t = self.occ.addPlaneSurface(loops)
            if normal is None:                                         # right-hand rule along the first line's direction
                g = groups[0]
                p = [self.curve(i, 9)[1] for i in g]
                path = [p[0]]
                for q in p[1:]:
                    path.append(q if np.linalg.norm(q[0] - path[-1][-1]) <= np.linalg.norm(q[-1] - path[-1][-1]) else q[::-1])
                path = np.vstack(path)
                normal = np.cross(path[:-1] - c, path[1:] - c).sum(axis=0)
        elif len(groups) == 1:
            t = self._swept_surface(groups[0])
            if t:                                                      # it came with its own copies of the lines
                n = self._join(t, groups[0])
                return n
            t = self.occ.addSurfaceFilling(loops[0])
        else:
            raise Unsupported("a curved area with holes made from lines is not supported: subtract the holes instead")
        self.changed()
        n = self.add("AREA", t, number)
        if normal is not None:
            self.normal[n] = np.asarray(normal, float) / np.linalg.norm(normal)
        return n

    def _join(self, tag: int, lines) -> int:
        """Make a new area share the lines it was built on, and with them everything attached to those lines."""
        def run(occ):
            tops: list = []
            for i in lines:
                level = [("LINE", i)]
                while level:
                    up = [(KIND[DIM[k] + 1], j) for k, j in level if k != "VOLU" for j in self.owners(k, j)]
                    tops += [x for x in level if x[0] == "VOLU" or not self.owners(*x)]
                    level = list(dict.fromkeys(up))
            _out, mp = occ.fragment([(2, tag)], [self.dt(*x) for x in dict.fromkeys(tops)])
            if len(mp[0]) != 1:
                raise ApdlError("the new area crosses another one that shares a line with it")
            return mp[0], []
        return self.change(run)[0]

    def _swept_surface(self, loop) -> int | None:
        """The exact cylinder, cone, sphere or other swept surface through the lines of a loop, when there is one: one side is
        moved along straight neighbours or turned along round ones.  The kernel's filling is only an approximation."""
        if len(loop) not in (3, 4):
            return None
        tol = 1e-6 * self.scale()
        pts = {i: self.curve(i, 33)[1] for i in loop}

        def off(p, i):
            return min(np.linalg.norm(pts[i][0] - p), np.linalg.norm(pts[i][-1] - p))
        for k in range(len(loop)):
            side, rail = loop[k], loop[(k + 1) % len(loop)]
            q = pts[rail] if off(pts[rail][0], side) < tol else pts[rail][::-1]
            copy = None
            if len(q) == 2 and len(loop) == 4:
                copy = self.occ.copy([self.dt("LINE", side)])
                out = self.occ.extrude(copy, *(q[1] - q[0]))
            elif len(q) > 2 and (c := circle(q[0], q[11], q[22])) and np.ptp(np.linalg.norm(q - c[0], axis=1)) < tol:
                copy = self.occ.copy([self.dt("LINE", side)])
                out = self.occ.revolve(copy, *c[0], *c[2], math.radians(self.turning(rail)))
            if copy is None:
                continue
            self.dirty = True
            base = next((t for d, t in out if d == 2), None)
            if base is None:
                self.occ.remove(copy, recursive=True)
                continue
            self.occ.synchronize()
            want = np.vstack([pts[i] for i in loop if i != side])
            near = np.array(self.g.getClosestPoint(2, base, want.ravel())[0]).reshape(-1, 3)
            size = sum(self.measure("LINE", i) for i in loop)
            got = sum(self.occ.getMass(1, e) for _d, e in self.g.getBoundary([(2, base)], combined=False, oriented=False))
            if np.linalg.norm(near - want, axis=1).max() < tol and abs(size - got) < tol:
                return base
            self.occ.remove([(2, base)], recursive=True)
        return None

    def volume(self, areas: list[int], number=0) -> int:
        self.sync()
        edges: dict = {}
        for i in areas:
            self.dt("AREA", i)
            for k, j in self.below("AREA", [i]):
                if k == "LINE":
                    edges[j] = edges.get(j, 0) + 1
        loose = [j for j, c in edges.items() if c != 2]
        if loose:
            raise ApdlError(f"the areas do not enclose a volume: line {loose[0]} belongs to {edges[loose[0]]} of them")
        before = {i: self.owners("AREA", i) for i in areas}
        t = self.occ.addVolume([self.occ.addSurfaceLoop([self.tag["AREA"][i] for i in areas])])
        self.changed()
        self.sync()
        fresh = [b for _d, b in self.g.getBoundary([(3, t)], combined=False, oriented=False) if b not in self.num["AREA"]]
        join: list[int] = []
        for b in fresh:                                                 # the kernel remakes some curved faces for a volume
            v = self._signature(2, b)
            i = min(areas, key=lambda i: np.abs(self.signature("AREA", i) - v).max())
            if before[i]:
                join += before[i]
                continue
            old = self.tag["AREA"][i]
            self.tag["AREA"][i] = b
            self.num["AREA"][b] = i
            del self.num["AREA"][old]
            self.occ.remove([(2, old)])
            self.changed()
        if not join:
            return self.add("VOLU", t, number)

        def run(occ):
            _out, mp = occ.fragment([(3, t)], [self.dt("VOLU", j) for j in dict.fromkeys(join)])
            if len(mp[0]) != 1:
                raise ApdlError("the new volume overlaps one that it shares an area with")
            return mp[0], []
        return self.change(run)[0]

    def delete(self, kind: str, ids: list[int], sweep: bool):
        for i in ids:
            if kind != "VOLU" and (o := self.owners(kind, i)):
                up = NAMES[KIND[DIM[kind] + 1]]
                self.s.warn(f"{NAMES[kind]} {i} is attached to {up} {o[0]} and was not deleted")
                continue
            if (kind, i) in self.mesh:
                raise ApdlError(f"{NAMES[kind]} {i} is meshed: clear the mesh first")
            low = self.below(kind, [i]) if sweep else set()
            self.occ.remove([self.dt(kind, i)])
            self.forget(kind, i)
            self.changed()
            for k in sorted({k for k, _i in low}, key=lambda k: -DIM[k]):      # what nothing else uses goes too
                for kk, j in sorted(low):
                    if kk == k and (k, j) not in self.mesh and not self.owners(k, j):
                        self.occ.remove([self.dt(k, j)])
                        self.forget(k, j)
                        self.changed()


NAMES = {"KP": "keypoint", "LINE": "line", "AREA": "area", "VOLU": "volume"}


def circle(a, b, c):
    """(centre, radius, normal) of the circle through three points, None when they lie on one line."""
    u, v = np.asarray(b) - a, np.asarray(c) - a
    n = np.cross(u, v)
    nn = n @ n
    if nn <= 1e-20 * (u @ u) * (v @ v) or nn == 0:
        return None
    o = np.asarray(a) + (np.cross(n, u) * (v @ v) + np.cross(v, n) * (u @ u)) / (2 * nn)
    return o, float(np.linalg.norm(o - a)), n / math.sqrt(nn)


def model(s) -> SolidModel:
    if s.db.solid is None:
        s.db.solid = SolidModel(s)
    return s.db.solid
