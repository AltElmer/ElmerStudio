"""The APDL model database: entities, attributes, coordinate systems, selections and components.

The solid model (keypoints, lines, areas, volumes) lives in OpenCASCADE through gmsh and is owned by ``solid.py``; this
module holds everything else, and the selection logic that all entity kinds share.
"""
from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field

import numpy as np

from .commands import command
from .elements import own_nodes
from .values import ApdlError, Unsupported, nint

KINDS = ("VOLU", "AREA", "LINE", "KP", "ELEM", "NODE")
SELECT = {"NSEL": "NODE", "ESEL": "ELEM", "KSEL": "KP", "LSEL": "LINE", "ASEL": "AREA", "VSEL": "VOLU"}


@dataclass
class Csys:
    """A coordinate system: kind 0 Cartesian, 1 cylindrical, 2 spherical, 3 toroidal; *rot* holds its axes as columns."""
    kind: int = 0
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    par1: float = 1.0
    par2: float = 1.0

    def to_global(self, p) -> np.ndarray:
        x, y, z = (float(v) for v in p)
        if self.kind == 1:
            t = math.radians(y)
            x, y = x * math.cos(t), self.par1 * x * math.sin(t)
        elif self.kind == 2:
            t, f = math.radians(y), math.radians(z)
            x, y, z = (x * math.cos(f) * math.cos(t), self.par1 * x * math.cos(f) * math.sin(t),
                       self.par2 * x * math.sin(f))
        return self.origin + self.rot @ np.array([x, y, z])

    def to_local(self, p) -> np.ndarray:
        x, y, z = self.rot.T @ (np.asarray(p, float) - self.origin)
        if self.kind == 1:
            y /= self.par1
            return np.array([math.hypot(x, y), math.degrees(math.atan2(y, x)), z])
        if self.kind == 2:
            y, z = y / self.par1, z / self.par2
            r = math.sqrt(x * x + y * y + z * z)
            return np.array([r, math.degrees(math.atan2(y, x)), math.degrees(math.asin(z / r)) if r else 0.0])
        return np.array([x, y, z])

    def axes_at(self, p) -> np.ndarray:
        """The directions of this system at a global point, as columns (radial, hoop, axial for a cylinder)."""
        if self.kind == 0:
            return self.rot
        _r, t, f = self.to_local(p)
        t = math.radians(t)
        c, s = math.cos(t), math.sin(t)
        if self.kind == 1:
            return self.rot @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        f = math.radians(f)
        return self.rot @ np.array([[math.cos(f) * c, -s, -math.sin(f) * c], [math.cos(f) * s, c, -math.sin(f) * s],
                                    [math.sin(f), 0, math.cos(f)]])


def rotation(thxy: float, thyz: float, thzx: float) -> np.ndarray:
    """APDL's rotation order: about Z, then the new X, then the new Y (degrees)."""
    a, b, c = (math.radians(v) for v in (thxy, thyz, thzx))
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return rz @ rx @ ry


def frame(origin, on_x, in_xy) -> np.ndarray:
    """Axes from three points: the origin, one on +X and one in the XY plane on the +Y side."""
    x = np.asarray(on_x, float) - origin
    v = np.asarray(in_xy, float) - origin
    z = np.cross(x, v)
    if np.linalg.norm(x) == 0 or np.linalg.norm(z) <= 1e-12 * np.linalg.norm(x) * max(np.linalg.norm(v), 1e-300):
        raise ApdlError("the three points of a coordinate system lie on one line")
    x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z])


@dataclass
class Node:
    xyz: np.ndarray
    rot: np.ndarray | None = None              # nodal axes (columns), None: global


@dataclass
class Element:
    type: int
    mat: int
    real: int
    sec: int
    esys: int
    nodes: list[int]
    solid: tuple | None = None                 # (kind, number) of the line, area or volume it meshes
    alive: bool = True
    sub: object = None                         # the matrices of a superelement (substructure.py)


class Database:
    def __init__(self, s):
        self.s = s
        self.nodes: dict[int, Node] = {}
        self.elems: dict[int, Element] = {}
        self.node_solid: dict[int, tuple] = {}  # node -> (kind, number) of the entity it lies on (interior)
        self.solid = None                       # solid.SolidModel, made on first use
        self.sel: dict[str, set] = {k: set() for k in KINDS}
        self.comps: dict[str, tuple] = {}       # name -> (kind, frozenset) or ("CMGRP", (names...))
        self.csys: dict[int, Csys] = {0: Csys(0), 1: Csys(1), 2: Csys(2), 5: Csys(1, rot=rotation(0, -90, 0)),
                                      6: Csys(1, rot=rotation(0, 0, 90))}
        self.active = 0
        self.wp = Csys(0)
        self.dofsel: set | None = None          # DOFSEL: None means all labels
        self.attr = {"TYPE": 1, "MAT": 1, "REAL": 1, "SECNUM": 1, "ESYS": 0}
        self.flst: dict[int, list[int]] = {}
        self.types: dict = {}                   # element types (ET)
        self.mats: dict[int, dict] = {}         # material -> label -> number, ("poly", c0..c4) or ("table", {T: value})
        self.reals: dict[int, list] = {}
        self.sections: dict[int, dict] = {}
        self.mptemp: dict[int, float] = {}
        self.d: dict[int, dict] = {}            # node -> label -> value
        self.f: dict[int, dict] = {}
        self.di: dict[tuple, float] = {}        # (node, label) -> the imaginary part of D, and of F
        self.fi: dict[tuple, float] = {}
        self.cp: dict[int, tuple] = {}          # coupled set -> (label, [nodes])
        self.ce: dict[int, dict] = {}           # equation -> {"const": value, "terms": {(node, label): factor}}
        self.last_elem = self.last_real = self.last_sec = 0
        self.last_nodes: list[int] = []                # the last two of N, the defaults of FILL
        self.tref = self.toffst = 0.0
        self.sfe: dict[tuple, dict] = {}        # (element, face) -> label -> (value, second value)
        self.bf: dict[int, dict] = {}
        self.bfe: dict[int, dict] = {}
        self.tunif = None
        self.hgen = None                        # BFUNIF,HGEN
        self.ic: dict[int, dict] = {}           # node -> label -> (value, its rate)
        self.state = None                       # (kind of analysis, stepping.State): where the last load step ended
        self.prestress = None                   # what PSTRES keeps of a static solution
        self.acel, self.omega = np.zeros(3), np.zeros(3)
        self.cum: dict[str, tuple] = {}         # DCUM, FCUM ...: (REPL | ADD | IGNO, factor)
        self.an: dict = {}                      # analysis settings
        self.steps: dict[int, dict] = {}        # LSWRITE
        self.result = None                      # SET: (solution, mode)
        self.first = 0                          # the first solution of the analysis whose results are read
        self.fresh = True                       # the next SOLVE begins a new analysis
        self.modal = None                       # the last modal analysis: see modal.py
        self.masters: dict[int, set] = {}       # M: node -> labels
        self.part = "REAL"                      # which part of complex results
        self.nsort = None
        self.etable: dict = {}                  # label -> (how it was filled, {element: value})
        self.esort = None
        self.ssum: dict = {}
        self.sabs = False
        self.shell_layer = "TOP"                # SHELL: where in the thickness the stresses of shells are read
        self.sorted: dict = {}
        self.fsum: dict = {}

    def etype(self, t: int):
        if t not in self.types:
            raise ApdlError(f"element type {t} is not defined (ET)")
        return self.types[t]

    def mat(self, m: int) -> dict:
        return self.mats.setdefault(m, {})

    def close(self):
        if self.solid is not None:
            self.solid.close()
            self.solid = None

    # ------------------------------------------------------------------ entities
    def all_ids(self, kind: str):
        if kind == "NODE":
            return self.nodes.keys()
        if kind == "ELEM":
            return self.elems.keys()
        return self.solid.ids(kind) if self.solid is not None else ()

    def selected(self, kind: str) -> list[int]:
        return sorted(self.sel[kind])

    def exists(self, kind: str, i: int) -> bool:
        return i in self.all_ids(kind)

    def on_solid(self, kind: str, i: int) -> bool:
        """Nodes and elements that mesh the solid model leave with xCLEAR only."""
        if self.solid is None:
            return False
        return self.elems[i].solid is not None if kind == "ELEM" else self.node_solid.get(i) in self.solid.mesh

    def lowest_free(self, kind: str) -> int:
        have, i = self.all_ids(kind), 1
        while i in have:
            i += 1
        return i

    def component(self, name: str, kind: str) -> set:
        """The members of a component, or of an assembly, that are of *kind*."""
        k, items = self.comps[name]
        if k == "CMGRP":
            return set().union(*(self.component(n, kind) for n in items if n in self.comps)) if items else set()
        return {i for i in items if self.exists(kind, i)} if k == kind else set()

    def pick(self, a, i: int, kind: str, need=True) -> list[int]:
        """The entities a field names: ALL (the selected ones), a component, P51X (an FITEM list) or a number."""
        a.picking(i)
        raw = a.raw(i).upper()
        if raw == "ALL":
            return self.selected(kind)
        if raw == "P51X":
            return [n for v in self.flst.values() for n in v]
        name = a.label(i) if not a.blank(i) and not a.is_num(i) else ""
        if name in self.comps:
            return sorted(self.component(name, kind))
        if name:
            raise ApdlError(f"{a.name}: there is no component '{name}'")
        n = a.int(i, 0)
        if n == 0:
            return []
        if need and not self.exists(kind, abs(n)):
            raise ApdlError(f"{a.name}: {kind.lower()} {n} does not exist")
        return [n]

    def span(self, a, i: int, kind: str) -> list[int]:
        """The existing entities of three fields: first, last, increment (or ALL, or a component)."""
        first = self.pick(a, i, kind, need=a.blank(i + 1))
        if not first or not a.is_num(i) or a.blank(i + 1):
            return first
        have = self.all_ids(kind)
        return [n for n in range(first[0], a.int(i + 1) + 1, max(1, abs(a.int(i + 2, 1)))) if n in have]

    def span_of(self, a, i: int, end: int, inc: int, kind: str) -> list[int]:
        """Like span, with the last entity and the increment in fields *end* and *inc*: D,1,UX,0,,9,2."""
        first = self.pick(a, i, kind, need=a.blank(end))
        if not first or not a.is_num(i) or a.blank(end):
            return first
        have = self.all_ids(kind)
        return [n for n in range(first[0], a.int(end) + 1, max(1, abs(a.int(inc, 1)))) if n in have]

    def cs(self, n: int | None = None) -> Csys:
        n = self.active if n is None else n
        if n == 4:
            return self.wp
        if n not in self.csys:
            raise ApdlError(f"coordinate system {n} is not defined")
        return self.csys[n]

    def node_xyz(self, n: int) -> np.ndarray:
        if n not in self.nodes:
            raise ApdlError(f"node {n} does not exist")
        return self.nodes[n].xyz

    def location(self, kind: str, i: int) -> np.ndarray:
        if kind == "NODE":
            return self.node_xyz(i)
        if kind == "ELEM":
            e = self.elems[i]
            own = own_nodes(self.types[e.type].spec if e.type in self.types else None, e.nodes)
            return np.mean([self.node_xyz(n) for n in dict.fromkeys(own)], axis=0)
        return self.solid.centre(kind, i)

    # ------------------------------------------------------------------ selections
    def apply(self, how: str, kind: str, found):
        """S: a new set, R: out of the current set, A: added, U: removed."""
        found = set(found)
        cur = self.sel[kind]
        self.sel[kind] = {"S": found, "R": cur & found, "A": cur | found, "U": cur - found}[how]

    def select_all(self, *kinds):
        for k in kinds or KINDS:
            self.sel[k] = set(self.all_ids(k))


def tolerance(vmin: float, vmax: float) -> float:
    """The documented default: 0.5 % of a single value (1e-6 at zero), 1e-8 of the span of a range."""
    if vmin == vmax:
        return 0.005 * abs(vmin) or 1e-6
    return 1e-8 * abs(vmax - vmin)


def _by_location(s, a, kind, pool):
    axis = {"X": 0, "Y": 1, "Z": 2}[a.label(3, "X", "Y", "Z", default="X")]
    lo = a.num(4, 0.0)
    hi = lo if a.blank(5) else a.num(5)
    tol = tolerance(lo, hi)
    cs, period = s.db.cs(), 360.0 if s.db.cs().kind and axis == 1 else 0.0
    out = []
    for i in pool:
        v = cs.to_local(s.db.location(kind, i))[axis]
        if any(lo - tol <= v + t <= hi + tol for t in ((0.0, period, -period) if period else (0.0,))):
            out.append(i)
    return out


def _attribute(s, kind, item, i):
    e = s.db.elems[i] if kind == "ELEM" else None
    if e is None:
        return s.db.solid.attribute(kind, i, item)
    return {"TYPE": e.type, "MAT": e.mat, "REAL": e.real, "SEC": e.sec, "ESYS": e.esys}[item]


@command(*SELECT)
def _select(s, a):
    db, kind = s.db, SELECT[a.name]
    how = a.label(1, "S", "R", "A", "U", "ALL", "NONE", "INVE", "STAT", default="S")
    everything = set(db.all_ids(kind))
    if how in ("ALL", "NONE", "INVE"):
        db.sel[kind] = {"ALL": everything, "NONE": set(), "INVE": everything - db.sel[kind]}[how]
        return
    if how == "STAT":
        s.out(f" {len(db.sel[kind])} of {len(everything)} {kind.lower()} entities are selected")
        return
    pool = db.sel[kind] if how in ("R", "U") else everything
    own = {"NODE": "NODE", "ELEM": "ELEM", "KP": "KP", "LINE": "LINE", "AREA": "AREA", "VOLU": "VOLU"}[kind]
    item = a.label(2, default=own)
    name = a.label(4) if not a.blank(4) and not a.is_num(4) else ""
    if item in db.comps:
        found = db.component(item, kind)
    elif item == own or (item, own) == ("ELEMENT", "ELEM"):
        if name in db.comps:
            found = db.component(name, kind) & set(pool)
        elif a.raw(4).upper() == "ALL":
            found = set(pool)
        else:
            lo = a.int(4, 0)
            found = {i for i in pool if lo <= i <= a.int(5, lo) and (i - lo) % max(1, a.int(6, 1)) == 0}
    elif item in ("LOC", "CENT"):
        found = _by_location(s, a, kind, pool)
    elif item in ("TYPE", "MAT", "REAL", "SEC", "ESYS") and kind != "NODE":
        lo = a.int(4, 0)
        found = {i for i in pool if lo <= _attribute(s, kind, item, i) <= a.int(5, lo)}
    elif item == "EXT" and kind in ("NODE", "LINE", "AREA"):
        from .topology import exterior
        found = exterior(s, kind) & set(pool)
    elif item == "ENAME" and kind == "ELEM":
        lo = a.int(4, 0)
        found = {i for i in pool if s.db.etype(db.elems[i].type).number in range(lo, a.int(5, lo) + 1)}
    elif item == "LIVE" and kind == "ELEM":
        found = {i for i in pool if db.elems[i].alive}
    else:
        from .topology import by_value
        found = by_value(s, a, kind, item, pool)       # loads, results, element table, lengths, radii
    db.apply(how, kind, found)
    if kind != "LINE" and a.name in ("KSEL", "LSEL", "ASEL", "VSEL") and how == "S" and not found:
        s.warn(f"{a.name} selected nothing")
    if kind in ("LINE", "AREA", "VOLU") and a.int(7, 0) == 1 and s.db.solid is not None:
        s.db.solid.select_below(kind, how, found)


@command("ALLSEL")
def _allsel(s, a):
    lab = a.label(1, "ALL", "BELOW", default="ALL")
    entity = a.label(2, "ALL", "VOLU", "AREA", "LINE", "KP", "ELEM", "NODE", default="ALL")
    if entity == "ALL":
        s.db.select_all()
    elif lab == "ALL":
        s.db.select_all(*KINDS[KINDS.index(entity):])
    else:
        from .topology import select_below
        select_below(s, entity)


@command("DOFSEL")
def _dofsel(s, a):
    how = a.label(1, "S", "A", "U", "ALL", "STAT", default="ALL")
    if how == "ALL":
        s.db.dofsel = None
        return
    if how == "STAT":
        s.out(f" selected degrees of freedom: {'all' if s.db.dofsel is None else ', '.join(sorted(s.db.dofsel))}")
        return
    groups = {"U": ("UX", "UY", "UZ"), "ROT": ("ROTX", "ROTY", "ROTZ"), "F": ("FX", "FY", "FZ"), "M": ("MX", "MY", "MZ"),
              "V": ("VX", "VY", "VZ"), "A": ("AX", "AY", "AZ")}
    labs = {x for i in range(2, 8) if not a.blank(i) for x in groups.get(a.label(i), (a.label(i),))}
    if how == "S":
        s.db.dofsel = labs
    elif how == "A":
        s.db.dofsel = None if s.db.dofsel is None else s.db.dofsel | labs
    else:
        from .elements import DOF_LABELS
        s.db.dofsel = (set(DOF_LABELS) if s.db.dofsel is None else s.db.dofsel) - labs


# --------------------------------------------------------------------------- picked lists
@command("FLST")
def _flst(s, a):
    s.db.flst = {a.int(1): []}


@command("FITEM")
def _fitem(s, a):
    """A negative item ends a range that began with the item before it."""
    if not s.db.flst:
        raise ApdlError("FITEM without FLST")
    items = next(iter(s.db.flst.values()))
    n = a.int(2, 0)
    if n < 0 and items:
        items += range(items[-1] + 1, abs(n) + 1)
    else:
        items.append(n)


# --------------------------------------------------------------------------- components
@command("CM")
def _cm(s, a):
    name = a.label(1)
    if not name:
        raise ApdlError("CM needs a component name")
    kind = a.label(2, "VOLU", "AREA", "LINE", "KP", "ELEM", "NODE")
    s.db.comps[name] = (kind, frozenset(s.db.sel[kind]))


@command("CMGRP")
def _cmgrp(s, a):
    s.db.comps[a.label(1)] = ("CMGRP", tuple(a.label(i) for i in range(2, len(a) + 1) if not a.blank(i)))


@command("CMDELE")
def _cmdele(s, a):
    if s.db.comps.pop(a.label(1), None) is None:
        s.warn(f"CMDELE: there is no component '{a.label(1)}'")


@command("CMEDIT")
def _cmedit(s, a):
    name, oper = a.label(1), a.label(2, "ADD", "DELE")
    if s.db.comps.get(name, ("",))[0] != "CMGRP":
        raise ApdlError(f"CMEDIT: '{name}' is not an assembly (CMGRP)")
    have = list(s.db.comps[name][1])
    for i in range(3, len(a) + 1):
        n = a.label(i)
        have = [h for h in have if h != n] + ([n] if oper == "ADD" and n else [])
    s.db.comps[name] = ("CMGRP", tuple(have))


@command("CMMOD")
def _cmmod(s, a):
    name, key = a.label(1), a.label(2, "NAME", "NUMB", "COLO", default="NAME")
    if name not in s.db.comps:
        raise ApdlError(f"CMMOD: there is no component '{name}'")
    if key == "NAME":
        s.db.comps[a.label(3)] = s.db.comps.pop(name)


@command("CMSEL")
def _cmsel(s, a):
    db = s.db
    how = a.label(1, "S", "R", "A", "U", "ALL", "NONE", default="S")
    if how in ("ALL", "NONE"):
        for kind in KINDS:
            items = set().union(*[db.component(n, kind) for n in db.comps] or [set()])
            db.apply("A" if how == "ALL" else "U", kind, items)
        return
    name = a.label(2)
    names = fnmatch.filter(db.comps, name) if "*" in name else [name]
    if not names or any(n not in db.comps for n in names):
        raise ApdlError(f"CMSEL: there is no component '{name}'")
    only = a.label(3, *KINDS) if not a.blank(3) else ""
    for kind in ([only] if only else KINDS):
        if any(_holds(db, n, kind) for n in names):
            db.apply(how, kind, set().union(*(db.component(n, kind) for n in names)))


def _holds(db, name, kind) -> bool:
    k, items = db.comps.get(name, ("", ()))
    return any(_holds(db, n, kind) for n in items) if k == "CMGRP" else k == kind


@command("CMLIST")
def _cmlist(s, a):
    want = a.label(1)
    for n, (k, items) in sorted(s.db.comps.items()):
        if want in ("", "ALL", n):
            s.out(f" {n:<32s} {k:<6s} {', '.join(items) if k == 'CMGRP' else f'{len(items)} items'}")


@command("CMBLOCK")
def _cmblock(s, a):
    """CMBLOCK,name,type,count, a format line, then the items; a negative number ends a range."""
    name, kind = a.label(1), a.label(2, "NODE", "ELEM", "KP", "LINE", "AREA", "VOLU")
    items: list[int] = []
    for n in block_integers(s.stmt.data):
        if n < 0 and items:
            items += range(items[-1] + 1, -n + 1)
        else:
            items.append(n)
    s.db.comps[name] = (kind, frozenset(items))


def block_integers(lines: list[str]) -> list[int]:
    """The integers of a fixed-format block whose first line is its format, (8i10): the fields may touch each other."""
    import re
    m = re.search(r"\(\s*\d*\s*[iI](\d+)", lines[0]) if lines else None
    if not m:
        raise ApdlError("the block has no integer format such as (8i10)")
    w = int(m.group(1))
    return [int(ln[k:k + w]) for ln in lines[1:] for k in range(0, len(ln.rstrip()), w) if ln[k:k + w].strip()]


# --------------------------------------------------------------------------- coordinate systems
def _new_csys(s, n, cs, name):
    if n <= 10:
        raise ApdlError(f"{name}: the number of a local coordinate system must be above 10, not {n}")
    s.db.csys[n] = cs
    s.db.active = n


@command("CSYS")
def _csys(s, a):
    n = a.int(1, 0)
    s.db.cs(n)
    s.db.active = n


@command("LOCAL")
def _local(s, a):
    if a.revision:                                       # LOCAL,R5.0,LOC|ANG|PRM,n,kind,v1,v2,v3 of an archive
        part, n = a.label(1, "LOC", "ANG", "PRM"), a.int(2)
        cs = s.db.csys.setdefault(n, Csys(a.int(3, 0)))
        v = [a.num(i, 0.0) for i in (4, 5, 6)]
        if part == "LOC":
            cs.kind, cs.origin = a.int(3, 0), np.array(v)
        elif part == "ANG":
            cs.rot = rotation(*v)
        else:
            cs.par1, cs.par2 = v[0] or 1.0, v[1] or 1.0
        return
    cs = Csys(a.int(2, 0), np.array([a.num(i, 0.0) for i in (3, 4, 5)]), rotation(*(a.num(i, 0.0) for i in (6, 7, 8))),
              a.num(9, 1.0, True), a.num(10, 1.0, True))
    _new_csys(s, a.int(1), cs, "LOCAL")


@command("CLOCAL")
def _clocal(s, a):
    base = s.db.cs()
    origin = base.to_global([a.num(i, 0.0) for i in (3, 4, 5)])
    cs = Csys(a.int(2, 0), origin, base.axes_at(origin) @ rotation(*(a.num(i, 0.0) for i in (6, 7, 8))),
              a.num(9, 1.0, True), a.num(10, 1.0, True))
    _new_csys(s, a.int(1), cs, "CLOCAL")


@command("CS", "CSKP")
def _cs(s, a):
    at = s.db.node_xyz if a.name == "CS" else (lambda n: s.db.location("KP", n))
    o, x, y = (at(a.int(i)) for i in (3, 4, 5))
    _new_csys(s, a.int(1), Csys(a.int(2, 0), np.array(o), frame(o, x, y), a.num(6, 1.0, True), a.num(7, 1.0, True)), a.name)


@command("CSWPLA")
def _cswpla(s, a):
    w = s.db.wp
    _new_csys(s, a.int(1), Csys(a.int(2, 0), w.origin.copy(), w.rot.copy(), a.num(3, 1.0, True), a.num(4, 1.0, True)), "CSWPLA")


@command("CSDELE")
def _csdele(s, a):
    db = s.db
    local = [n for n in db.csys if n > 10]
    gone = local if a.raw(1).upper() == "ALL" else [n for n in range(a.int(1), a.int(2, a.int(1)) + 1, max(1, a.int(3, 1)))
                                                    if n in local]
    for n in gone:
        del db.csys[n]
    if db.active in gone:
        db.active = 0


@command("CSLIST")
def _cslist(s, a):
    for n, c in sorted(s.db.csys.items()):
        o = c.origin
        s.out(f" {n:6d}  {('Cartesian', 'cylindrical', 'spherical', 'toroidal')[c.kind]:<12s} origin {o[0]:.6g} {o[1]:.6g} {o[2]:.6g}"
              + ("   active" if n == s.db.active else ""))


@command("CSCIR")
def _cscir(s, a):
    """Where the angles of a system have their jump; selections here compare angles over a full turn."""
    s.db.cs(a.int(1))


# --------------------------------------------------------------------------- working plane
@command("WPOFFS")
def _wpoffs(s, a):
    w = s.db.wp
    w.origin = w.origin + w.rot @ np.array([a.num(i, 0.0) for i in (1, 2, 3)])


@command("WPROTA")
def _wprota(s, a):
    s.db.wp.rot = s.db.wp.rot @ rotation(*(a.num(i, 0.0) for i in (1, 2, 3)))


@command("WPCSYS")
def _wpcsys(s, a):
    c = s.db.cs(a.int(2, s.db.active, nonzero=False))
    s.db.wp = Csys(0, c.origin.copy(), c.rot.copy())


@command("WPAVE")
def _wpave(s, a):
    pts = [s.db.cs().to_global([a.num(i + k, 0.0) for k in range(3)]) for i in (1, 4, 7) if any(not a.blank(i + k) for k in range(3))]
    s.db.wp.origin = np.mean(pts, axis=0) if pts else s.db.cs().origin.copy()


@command("NWPAVE", "KWPAVE")
def _entity_wpave(s, a):
    kind = "NODE" if a.name == "NWPAVE" else "KP"
    pts = [s.db.location(kind, n) for i in range(1, len(a) + 1) for n in s.db.pick(a, i, kind)]
    if not pts:
        raise ApdlError(f"{a.name}: no {'nodes' if kind == 'NODE' else 'keypoints'} given")
    s.db.wp.origin = np.mean(pts, axis=0)


@command("NWPLAN", "KWPLAN", "WPLANE")
def _wplan(s, a):
    if a.name == "WPLANE":
        o, x, y = (np.array([a.num(i + k, 0.0) for k in range(3)]) for i in (2, 5, 8))
    else:
        kind = "NODE" if a.name == "NWPLAN" else "KP"
        if a.blank(3) or a.blank(4):
            raise Unsupported(f"{a.name} needs its three points here (origin, X axis, XY plane)")
        o, x, y = (s.db.location(kind, a.int(i)) for i in (2, 3, 4))
    s.db.wp = Csys(0, np.array(o, float), frame(o, x, y))


@command("WPSTYL")
def _wpstyl(s, a):
    """Snap, grid and display of the working plane; only its type (field 8) concerns the geometry."""
    if not a.blank(8):
        s.db.wp.kind = nint(a.num(8, 0.0))
