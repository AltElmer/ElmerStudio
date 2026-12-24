"""SOLVE: from the model database to a solver and back.

``Problem`` is the solver-neutral form.  Each target module turns it into its solver's input, runs it and returns nodal
displacements; stresses and reactions are recovered here (fe.py), the same way for every solver.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

from . import fe, frame, mixed, shell, warmth
from .material import free_strain
from .solu import ROT, U
from .topology import element_shape
from .values import ApdlError, NeedsModule, TableRef, Unsupported


@dataclass
class Cell:
    elem: int                     # APDL element number
    code: int                     # Elmer shape code
    nodes: list[int]              # positions in Problem.ids
    group: int                    # material and property group


@dataclass
class Group:
    family: str
    state: str
    mat: dict
    thickness: float = 1.0


@dataclass
class Problem:
    analysis: int
    dim: int
    axisymmetric: bool
    ids: list[int]                                    # APDL node numbers of the first positions; the rest are internal
    xyz: np.ndarray
    cells: list[Cell]
    groups: list[Group]
    fixed: dict = field(default_factory=dict)         # position -> {axis: value}
    force: dict = field(default_factory=dict)         # position -> vector (axisymmetric: over the full circle)
    pressure: list = field(default_factory=list)      # (cell index, face nodes as positions, value)
    acel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    modes: int = 0
    title: str = ""
    shell: bool = False                               # shell elements: see shell.py
    shells: dict = field(default_factory=dict)        # element -> (shape, positions of its nodes, positions along its cuts)
    facets: list = field(default_factory=list)        # (element, sheet, positions, place in the element, shape)
    of_shell: dict = field(default_factory=dict)      # element -> facets its results are read from
    support: set | None = None                        # positions the user holds, where a target needs further constraints
    frame: bool = False                               # beams, links, springs and masses: see frame.py
    parents: dict = field(default_factory=dict)       # internal position -> ((position, weight), ...) it lies between
    middle: dict = field(default_factory=dict)        # (position, position) -> the node halfway
    members: list = field(default_factory=list)       # beams, links and springs (frame.py): 6 displacements at every node
    masses: dict = field(default_factory=dict)        # position -> 6 masses
    springs: dict = field(default_factory=dict)       # position -> 6 stiffnesses to ground
    grounded: list = field(default_factory=list)      # (position, fixed position, axis, stiffness, element) of those springs
    hold: dict = field(default_factory=dict)          # position -> axes in which the elements have no stiffness
    facet_pressure: np.ndarray = field(default_factory=lambda: np.zeros(0))
    enriched: set = field(default_factory=set)        # numbers of the elements that were given midside nodes, or have extra shapes
    mixed: bool = False                               # solved from element matrices: see mixed.py
    why: str = ""                                     # the reason for that
    pyramids: set = field(default_factory=set)        # elements that are bricks with one face drawn together
    turned: dict = field(default_factory=dict)        # position -> the axes of the node as columns (NROTAT)
    pairs: list = field(default_factory=list)         # (position, position, 6 factors, stiffness, element, in nodal axes)
    heat: object = None                               # heat conduction: see thermal.py
    free: dict = field(default_factory=dict)          # cell index -> thermal strain at its nodes (n, 6)
    pull: np.ndarray | None = None                    # nodal forces of the thermal strain, where they are given to a solver
    sheets: list = field(default_factory=list)        # shells: materials and thicknesses, or mixed.Sheet

    @property
    def loaded(self) -> bool:
        """Whether the loads take part: not in a modal and not in a buckling analysis."""
        return self.analysis not in (1, 2)

    def fold(self, v: np.ndarray) -> np.ndarray:
        """Forces on internal nodes moved to the APDL nodes they lie between."""
        v = v.copy()
        for i, w in self.parents.items():
            for a, part in w:
                v[a] += v[i] * part
            v[i] = 0.0
        return v


@dataclass
class Solution:
    problem: Problem
    solver: str
    u: np.ndarray                                     # (nodes, 3); modal: the first mode
    stress: np.ndarray                                # (nodes, 6) averaged
    reaction: np.ndarray                              # (nodes, 3)
    applied: np.ndarray                               # the loads, as nodal forces
    imbalance: float                                  # largest out-of-balance force at a free node / largest force
    freqs: list = field(default_factory=list)
    shapes: list = field(default_factory=list)
    folder: str = ""
    time: float = 0.0
    table: dict = field(default_factory=dict)         # element -> {"SMISC": {number: value}, "LS": ..., ...}
    kind: str = "static"
    labels: list = field(default_factory=list)        # of the result sets: times, or frequencies, or load factors
    substeps: list = field(default_factory=list)
    temps: list = field(default_factory=list)         # temperatures of every set
    temp: np.ndarray | None = None
    flux: np.ndarray | None = None                    # heat flux and temperature gradient (nodes, 3)
    grad: np.ndarray | None = None
    detail: object = None                             # set -> what is worked out only when it is asked for
    job: str = ""
    views: dict = field(default_factory=dict)

    def sets(self) -> int:
        return len(self.labels) or len(self.shapes) or 1

    def label(self, k: int) -> float:
        return (self.labels or self.freqs or [self.time])[k]

    def view(self, k: int) -> Solution:
        """One result set as a solution of its own."""
        if self.detail is None and not self.shapes:
            return self
        if k not in self.views:
            new = {"stress": None} | (self.detail(k) if self.detail else {})
            if self.shapes:
                new = {"u": self.shapes[k]} | new
            if self.temps:
                new["temp"] = self.temps[k]
            self.views.clear()
            self.views[k] = replace(self, detail=None, views={}, time=self.label(k), **new)
        return self.views[k]

    def forces(self) -> np.ndarray:
        """What the elements put on the nodes, in global axes (reactions and loads are in the axes of the nodes)."""
        f = self.reaction + self.applied
        return mixed.to_global(self.problem, f) if self.problem.turned else f


def constant(props: dict, label: str, default=None) -> float:
    v = props.get(label, default)
    if isinstance(v, tuple):
        raise Unsupported(f"temperature-dependent {label} is not supported yet")
    return v


def build(s) -> Problem:
    db = s.db
    elems = {i: db.elems[i] for i in db.selected("ELEM")}
    if not elems:
        raise ApdlError("there are no selected elements to solve")
    kinds = {}
    for e in elems.values():
        t = db.etype(e.type)
        if t.spec is None:
            raise Unsupported(f"element type {t.name} is not translated yet")
        kinds.setdefault((t.spec.family, t.spec.dim, t.state), t.name)
    elems = {i: e for i, e in elems.items() if db.etype(e.type).spec.family != "mesh_only"}
    fams = {k[0] for k in kinds} - {"mesh_only"}
    if fams - {"solid", "shell", "axishell", *frame.FRAME}:
        raise Unsupported(f"solving {', '.join(sorted(fams - {'solid', 'shell', 'axishell', *frame.FRAME}))} elements is not translated yet")
    why = mixed.reason(s, elems, fams)
    if not why:
        try:
            if fams <= set(frame.FRAME):
                return _frame(s, elems, kinds)
            if fams in ({"shell"}, {"axishell"}):
                return _shell(s, elems, fams == {"axishell"})
            return _solid(s, elems, kinds)
        except NeedsModule as exc:
            why = str(exc)
    return mixed.build(s, elems, why)


def _solid(s, elems, kinds) -> Problem:
    db, an = s.db, analysis(s)
    if len({(k[1], k[2] == "axisymmetric") for k in kinds if k[0] == "solid"}) > 1:
        raise ApdlError("2D, axisymmetric and 3D elements cannot be solved together")
    dim, state = next((k[1], k[2]) for k in kinds if k[0] == "solid")
    ids = sorted({n for i in elems for n in element_shape(s, i)[1]})
    at = {n: k for k, n in enumerate(ids)}
    P = Problem(an.get("type", 0), dim, state == "axisymmetric", ids, np.array([db.nodes[n].xyz for n in ids]), [], [], title=s.title or s.jobname)
    solid_cells(s, P, elems, at)
    if (P.free or any("_T" in g.mat for g in P.groups)) and mixed.ready():
        raise NeedsModule("temperatures load it" if P.free else "its material depends on temperature")
    if P.free:
        P.pull = free_forces(P)
    if P.axisymmetric and P.xyz[:, 0].min() < -1e-9:
        raise ApdlError("an axisymmetric model must lie at X >= 0")
    constraints(s, P, at, U[:dim])
    between(P)
    nodal_loads(s, P, at, ("FX", "FY", "FZ")[:dim], 3)
    if P.analysis == 0:
        solid_pressure(s, P, at)
        P.acel = np.array(db.acel, float)
        if np.any(db.omega):
            raise Unsupported("OMEGA (spin) is not translated yet")
        if np.any(P.acel) and any(not constant(g.mat, "DENS", 0.0) for g in P.groups):
            s.warn("ACEL acts on a material without DENS, which has no weight")
    else:
        P.modes = modes(s)
        if any(not constant(g.mat, "DENS", 0.0) for g in P.groups):
            raise ApdlError("a modal analysis needs DENS for every material")
    return P


def solid_cells(s, P: Problem, elems, at: dict):
    """Fills in the solid elements, their materials and what belongs to their extra displacement shapes."""
    db, index, extra = s.db, {}, set()
    warm = warmth.strained(s, elems) if P.loaded else set()
    for i, e in elems.items():
        t = db.etype(e.type)
        if t.state.startswith("KEYOPT"):
            raise Unsupported(f"2D elements with {t.state} are not translated yet")
        code, nodes = element_shape(s, i)
        if code == 605:
            if not P.mixed:
                raise NeedsModule("it has pyramids")
            code, nodes = 808, [*nodes[:4], *[nodes[4]] * 4]
            P.pyramids.add(i)
        elif code == 613:
            raise Unsupported(f"element {i} is a pyramid with midside nodes, which is not translated yet")
        thick = 1.0
        if t.state == "thickness":
            r = db.reals.get(e.real)
            if not r or r[0] <= 0:
                raise ApdlError(f"element {i} needs a thickness (R,{e.real},...)")
            thick = r[0]
        m = warmth.material(s, i, e)
        key = (e.mat, t.state, thick, m.get("_T"))
        if key not in index:
            if constant(m, "EX") is None:
                raise ApdlError(f"material {e.mat} has no EX")
            if directional(m):
                if e.esys:
                    raise Unsupported(f"material {e.mat} with properties along the axes of the element (ESYS) is not translated yet")
                if not P.mixed:
                    raise NeedsModule("its material has different properties along X, Y and Z")
            index[key] = len(P.groups)
            P.groups.append(Group("solid", t.state, m, thick))
        if e.mat in warm:
            strain = free_strain(db.mats[e.mat], warmth.at_nodes(s, i, nodes, code), db.tref)
            if np.any(strain):
                P.free[len(P.cells)] = np.hstack([strain, np.zeros((len(nodes), 3))])
        P.cells.append(Cell(i, code, [at[n] for n in nodes], index[key]))
        if t.spec.extra and t.k(1 if t.spec.dim == 3 else 2) == 0:
            extra.add(i)
    if P.mixed:                                                       # the extra shapes themselves, which triangles do without
        P.enriched = {c.elem for c in P.cells if c.elem in extra and c.code in (404, 808) and c.elem not in P.pyramids}
    elif extra:
        add_midsides(s, P, extra)


def directional(m: dict) -> bool:
    """Whether a material differs along X, Y and Z."""
    if any(m.get(k, m["EX"]) != m["EX"] for k in ("EY", "EZ")):
        return True
    if any(k in m and m[k] != poisson(m) for k in ("PRYZ", "PRXZ", "NUYZ", "NUXZ")):
        return True
    G = m["EX"] / (2 * (1 + poisson(m)))
    return any(m.get(k) and abs(m[k] - G) > 0.02 * G for k in ("GXY", "GYZ", "GXZ"))


def stiffness(g: Group) -> np.ndarray:
    if not directional(g.mat):
        return fe.elasticity(constant(g.mat, "EX"), poisson(g.mat), g.state)
    try:
        return fe.orthotropic(g.mat, g.state)
    except ValueError as exc:
        raise ApdlError(str(exc)) from None


def free_forces(P: Problem) -> np.ndarray:
    """The nodal forces of the thermal strains (nodes, 3)."""
    out = np.zeros((len(P.xyz), 3))
    for (gi, code), which in by_shape(P, True).items():
        if any(k in P.free for k in which):
            free = np.array([P.free.get(k, np.zeros((len(P.cells[k].nodes), 6))) for k in which])
            nodes, g = np.array([P.cells[k].nodes for k in which]), P.groups[gi]
            _s, f = fe.element_results(code, P.xyz[nodes], np.zeros((*nodes.shape, P.dim)), stiffness(g), P.axisymmetric, g.thickness, free)
            np.subtract.at(out[:, :P.dim], nodes, f)
    return out


def solid_pressure(s, P: Problem, at: dict):
    from .topology import element_faces
    where = {c.elem: k for k, c in enumerate(P.cells)}
    for (i, face), loads in s.db.sfe.items():
        for lab, v in loads.items():
            if i not in where:
                continue
            if lab != "PRES":
                raise Unsupported(f"surface load {lab} on a structural element is not translated yet")
            f = element_faces(s, i)[face - 1]
            p = np.array([v[0][n] if isinstance(v[0], dict) else nodal_value(s, v[0], n) for n in f], float)
            face = [at[n] for n in f]
            if not P.mixed and P.cells[where[i]].elem in P.enriched and len(face) in (2, 3, 4):
                ends = list(zip(face, face[1:] + face[:1])) if len(face) > 2 else [tuple(face)]
                p = np.concatenate([p, [(p[face.index(a)] + p[face.index(b)]) / 2 for a, b in ends]])
                face = face + [P.middle[min(e), max(e)] for e in ends]
            if not P.mixed and np.ptp(p) <= 1e-12 * np.abs(p).max():
                P.pressure.append((where[i], face, float(p[0])))
            else:                                                 # a pressure that varies goes in as nodal forces
                for k, vec in face_forces(P, where[i], face, p).items():
                    P.force[k] = P.force.get(k, np.zeros(6 if P.mixed else 3))
                    P.force[k][:3] += vec


def analysis(s) -> dict:
    an = s.db.an
    if an.get("type", 0) not in (0, 2):
        raise Unsupported("only static and modal analyses are translated yet (ANTYPE,STATIC and ANTYPE,MODAL)")
    if an.get("nlgeom") or an.get("pstres"):
        raise Unsupported("large deflections and prestress (NLGEOM, PSTRES) are not translated yet")
    return an


def between(P: Problem):
    """An internal node is held where all the nodes it lies between are, as in the element without it."""
    for i, w in P.parents.items():
        both = set.intersection(*(set(P.fixed.get(a, ())) for a, _w in w))
        if both:
            P.fixed[i] = {ax: sum(P.fixed[a][ax] * part for a, part in w) for ax in both}


def modes(s) -> int:
    n = s.db.an.get("modopt", ("LANB", 0, 0.0, 0.0))[1]
    if not n:
        raise ApdlError("a modal analysis needs the number of modes: MODOPT,LANB,n")
    return n


def nodal_value(s, v, n) -> float:
    if isinstance(v, TableRef):
        x = s.db.nodes[n].xyz
        return v.at(X=x[0], Y=x[1], Z=x[2], NODE=float(n), TIME=s.db.an.get("time") or 1.0)
    return v


def constraints(s, P: Problem, at: dict, labels):
    for n, d in s.db.d.items():
        if n not in at:
            continue
        if s.db.nodes[n].rot is not None:
            raise NeedsModule("a node with rotated axes (NROTAT) is held")
        for lab, v in d.items():
            if (P.frame and P.dim == 2 or len(labels) == 3 and labels[-1] == "ROTZ") and lab in ("UZ", "ROTX", "ROTY") and nodal_value(s, v, n) == 0:
                continue                                      # out of the plane of a 2D model
            if lab in labels:
                P.fixed.setdefault(at[n], {})[(U + ROT).index(lab)] = nodal_value(s, v, n)
            elif lab not in ROT:
                raise ApdlError(f"D,{n},{lab}: the elements have no such degree of freedom")


def nodal_loads(s, P: Problem, at: dict, labels, size: int):
    lost = []
    for n, f in s.db.f.items():
        for lab, v in f.items():
            if n not in at or lab not in labels:
                if v:
                    lost.append(f"F,{n},{lab}")
                continue
            if v and s.db.nodes[n].rot is not None:
                raise NeedsModule("a node with rotated axes (NROTAT) is loaded")
            P.force.setdefault(at[n], np.zeros(size))["XYZ".index(lab[1]) + 3 * (lab[0] == "M")] += nodal_value(s, v, n)
    if lost:
        raise ApdlError(f"{lost[0]}{f' and {len(lost) - 1} more' if len(lost) > 1 else ''}: no element takes this load")


def _frame(s, elems, kinds) -> Problem:
    """A model of beams, pipes, links, springs and masses."""
    db, an = s.db, analysis(s)
    dims = {k[1] for k in kinds if k[0] in ("beam", "link")} or {3}
    if dims == {2, 3} and ("beam", 2) in {k[:2] for k in kinds}:
        raise NeedsModule("it has BEAM3 together with 3D elements")
    ids = sorted({n for i in elems for n in element_shape(s, i)[1]})
    at = {n: k for k, n in enumerate(ids)}
    P = Problem(an.get("type", 0), max(dims), False, ids, np.array([db.nodes[n].xyz for n in ids]), [], [], title=s.title or s.jobname, frame=True)
    if P.analysis == 0:
        P.acel = np.array(db.acel, float)
        if np.any(db.omega):
            raise Unsupported("OMEGA (spin) is not translated yet")
    else:
        P.modes = modes(s)
    constraints(s, P, at, (U + ROT) if P.dim == 3 else (U[0], U[1], ROT[2]))
    nodal_loads(s, P, at, ("FX", "FY", "FZ", "MX", "MY", "MZ") if P.dim == 3 else ("FX", "FY", "MZ"), 6)
    frame.build(s, P, elems, at)
    for k, d in P.fixed.items():
        P.hold[k] = P.hold.get(k, set()) - d.keys()
    return P


def _shell(s, elems, axisymmetric: bool) -> Problem:
    db, an = s.db, analysis(s)
    ids = sorted({n for i in elems for n in element_shape(s, i)[1]})
    at = {n: k for k, n in enumerate(ids)}
    P = Problem(an.get("type", 0), 3, False, ids, np.array([db.nodes[n].xyz for n in ids]), [], [], title=s.title or s.jobname)
    if P.analysis == 0:
        P.acel = np.array(db.acel, float)
        if np.any(db.omega):
            raise Unsupported("OMEGA (spin) is not translated yet")
        if warmth.strained(s, elems):
            raise NeedsModule("temperatures load its shells")
    else:
        P.modes = modes(s)
        if any(not constant(db.mats.get(e.mat, {}), "DENS", 0.0) for e in elems.values()):
            raise ApdlError("a modal analysis needs DENS for every material")
    if axisymmetric:
        constraints(s, P, at, (U[0], U[1], ROT[2]))
        nodal_loads(s, P, at, ("FX", "FY", "MZ"), 6)
        shell.build_axisymmetric(s, P, elems, at)
        return P
    constraints(s, P, at, U + ROT)
    nodal_loads(s, P, at, ("FX", "FY", "FZ", "MX", "MY", "MZ"), 6)
    shell.build(s, P, elems, at)
    between(P)
    return P


EDGES = {303: ((0, 1), (1, 2), (2, 0)), 404: ((0, 1), (1, 2), (2, 3), (3, 0)),
         504: ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
         706: ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
         808: ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4))}
QUADRATIC = {303: 306, 404: 408, 504: 510, 706: 715, 808: 820}


def add_midsides(s, P: Problem, extra: set[int]):
    """PLANE42 and SOLID45 have extra displacement shapes that let their sides bend.  Elmer has no such element; the same freedom
    comes from midside nodes, which stay internal: loads, constraints and results belong to the corner nodes."""
    for c in P.cells:
        if c.code not in QUADRATIC:
            for a, b, m in _midsides(c):
                P.middle[min(a, b), max(a, b)] = m
    plain = {c.elem for c in P.cells if c.code in QUADRATIC} - extra
    if plain:
        s.warn(f"{len(plain)} linear elements in a model with PLANE42 or SOLID45 are solved with sides that can bend, too: "
               "they come out less stiff than in APDL")
    xyz = list(P.xyz)
    here = {P.cells[k].elem: k for k in P.free}
    for c in P.cells:
        if c.code not in QUADRATIC:
            continue
        for a, b in EDGES[c.code]:
            e = min(c.nodes[a], c.nodes[b]), max(c.nodes[a], c.nodes[b])
            if e not in P.middle:
                P.middle[e] = len(xyz)
                P.parents[len(xyz)] = ((e[0], 0.5), (e[1], 0.5))
                xyz.append((P.xyz[e[0]] + P.xyz[e[1]]) / 2)
        if c.elem in here:
            strain = P.free[here[c.elem]]
            P.free[here[c.elem]] = np.vstack([strain, [(strain[a] + strain[b]) / 2 for a, b in EDGES[c.code]]])
        c.nodes = c.nodes + [P.middle[min(c.nodes[a], c.nodes[b]), max(c.nodes[a], c.nodes[b])] for a, b in EDGES[c.code]]
        c.code = QUADRATIC[c.code]
        P.enriched.add(c.elem)
    P.xyz = np.array(xyz)


def _midsides(c: Cell):
    lin = {v: k for k, v in QUADRATIC.items()}[c.code]
    n = int(c.code == 306) * 3 or {408: 4, 510: 4, 715: 6, 820: 8}[c.code]
    return [(c.nodes[a], c.nodes[b], c.nodes[n + k]) for k, (a, b) in enumerate(EDGES[lin])]


def poisson(mat) -> float:
    """PRXY, or NUXY, or APDL's default 0.3."""
    return constant(mat, "PRXY", constant(mat, "NUXY", 0.3))


def face_forces(P: Problem, ci: int, face: list[int], p) -> dict[int, np.ndarray]:
    """Consistent nodal forces of a pressure on one face, positive into the element; *p* holds its value at every node."""
    out: dict[int, np.ndarray] = {}
    c = P.cells[ci]
    t = P.groups[c.group].thickness
    x = P.xyz[face]
    inside = P.xyz[c.nodes].mean(axis=0)
    code = {2: 202, 3: 203}[len(face)] if P.dim == 2 else {3: 303, 4: 404, 6: 306, 8: 408}[len(face)]
    for xi, w in fe.points(code, True):
        n, dn = fe.shape(code, xi)
        if P.dim == 2:
            tg = dn[:, 0] @ x
            normal = np.array([tg[1], -tg[0], 0.0]) * (2 * np.pi * (n @ x[:, 0]) if P.axisymmetric else t)
        else:
            normal = np.cross(dn[:, 0] @ x, dn[:, 1] @ x)
        if normal @ (n @ x - inside) < 0:
            normal = -normal
        for k, i in enumerate(face):
            out[i] = out.get(i, np.zeros(3)) - (n @ p) * normal * w * n[k]
    return out


def pressure_forces(P: Problem) -> dict[int, np.ndarray]:
    """Consistent nodal forces of the uniform pressures."""
    out: dict[int, np.ndarray] = {}
    for ci, face, p in P.pressure:
        for i, f in face_forces(P, ci, face, np.full(len(face), p)).items():
            out[i] = out.get(i, np.zeros(3)) + f
    return out


def gravity_forces(P: Problem) -> np.ndarray:
    """ACEL accelerates the frame, so the body is pushed the other way: F = -rho * a."""
    out = np.zeros((len(P.xyz), 3))
    if not np.any(P.acel):
        return out
    for (gi, code), cells in by_shape(P).items():
        g = P.groups[gi]
        rho = constant(g.mat, "DENS", 0.0) or 0.0
        nodes = np.array([c.nodes for c in cells])
        x = P.xyz[nodes]
        for xi, w in fe.points(code, True):
            n, dn = fe.shape(code, xi)
            det = np.linalg.det(np.einsum("nk,eni->eki", dn, x[:, :, :P.dim])) * w * g.thickness * rho
            if P.axisymmetric:
                det = det * 2 * np.pi * (x[:, :, 0] @ n)
            np.subtract.at(out, nodes, np.einsum("e,n,k->enk", det, n, P.acel))
    return out


def by_shape(P: Problem, index=False) -> dict[tuple, list]:
    """(group, shape) -> cells, or their places in the list."""
    out: dict = {}
    for k, c in enumerate(P.cells):
        out.setdefault((c.group, c.code), []).append(k if index else c)
    return out


def recover(P: Problem, u: np.ndarray):
    """Averaged nodal stresses, reactions, and how well the solution is in balance."""
    own: dict = {}
    total, count, internal = np.zeros((len(P.xyz), 6)), np.zeros(len(P.xyz)), np.zeros((len(P.xyz), 3))
    el = [stiffness(g) for g in P.groups]
    for (gi, code), which in by_shape(P, True).items():
        cells = [P.cells[k] for k in which]
        nodes = np.array([c.nodes for c in cells])
        free = np.array([P.free.get(k, np.zeros((len(P.cells[k].nodes), 6))) for k in which]) if P.free else None
        try:
            sig, f = fe.element_results(code, P.xyz[nodes], u[nodes][:, :, :P.dim], el[gi], P.axisymmetric, P.groups[gi].thickness, free)
        except ValueError as exc:
            raise ApdlError(f"element {cells[exc.args[0]].elem} is turned inside out or badly distorted") from None
        for c, v in zip(cells, sig):
            own[c.elem] = {"S": v[:fe.CORNERS[code]]}
        np.add.at(total, nodes, sig)
        np.add.at(count, nodes, 1)
        np.add.at(internal[:, :P.dim], nodes, f)
    applied = gravity_forces(P)
    for src in (P.force, pressure_forces(P)):
        for i, f in src.items():
            applied[i] += f
    rest = internal - applied
    react, free = np.zeros_like(rest), rest.copy()
    for i, d in P.fixed.items():
        for ax in d:
            react[i, ax], free[i, ax] = rest[i, ax], 0.0
    scale = max(np.abs(applied).max(), np.abs(react).max(), 0.0 if P.pull is None else np.abs(P.pull).max(), 1e-300)
    return total / np.maximum(count, 1)[:, None], P.fold(react), P.fold(applied), float(np.abs(free[:, :P.dim]).max() / scale), own


def _thermal(s) -> dict:
    """The selected elements, if they conduct heat."""
    from .thermal import FAMILIES
    fam = {i: s.db.etype(s.db.elems[i].type).spec for i in s.db.selected("ELEM")}
    kinds = {sp.family for sp in fam.values() if sp is not None} - {"mesh_only"}
    if not kinds & FAMILIES:
        return {}
    if not kinds <= FAMILIES:
        raise ApdlError("thermal and structural elements cannot be solved together: solve one after the other (ETCHG, LDREAD)")
    return {i: s.db.elems[i] for i, sp in fam.items() if sp.family in FAMILIES}


def solve(s):
    if s.errors:
        raise ApdlError(f"SOLVE did not run: the input has {len(s.errors)} error(s) above, and the result would be wrong")
    heated = _thermal(s)
    if heated:
        from . import thermal
        return thermal.solve(s, heated)
    P = build(s)
    from . import target_elmer
    targets = {"elmer": target_elmer.run}
    if s.target not in targets:
        raise Unsupported(f"solving APDL input with {s.target} is not connected yet")
    if P.analysis == 0 and not (P.force or P.pressure or P.free or any(np.any(q.free) for q in P.sheets if P.mixed) or np.any(P.acel) or any(v for d in P.fixed.values() for v in d.values())
                                or any(np.any(m.q) or m.eps0 for m in P.members) or np.any(P.facet_pressure)):
        s.warn("the model has no loads: every result will be zero")
    if P.mixed:
        s.out(f" solved from element matrices, assembled by Elmer Studio's module in Elmer: {P.why}")
    folder = os.path.join(s.workdir, f"solve{len(s.solutions) + 1}")
    s.out(f" SOLVE: {len(P.ids)} nodes, {len(s.db.sel['ELEM'])} elements, {s.target}" + (
        f"; every shell is cut in {P.cut if P.axisymmetric else f'{P.cut} x {P.cut}'} for the solution" if P.shell and P.cut > 1 else ""))
    r = targets[s.target](P, folder, run=not s.check_only)
    if s.check_only:
        s.out(f" translated to {folder}; not solved")
        return
    if P.analysis == 2:
        none = np.zeros_like(r["modes"][0])
        sol = Solution(P, s.target, r["modes"][0], np.zeros((len(P.xyz), 6)), none, none, 0.0, r["freqs"], r["modes"], folder)
        s.out(" frequencies (Hz): " + "  ".join(f"{f:.6g}" for f in r["freqs"]))
    else:
        table: dict = {}
        if P.frame:
            stress, applied = None, frame.forces(P)
            react, imb, table = frame.recover(P, r["u"])
        elif P.shell:
            stress, react, applied, imb, table = shell.recover(P, r["u"], r["loads"])
        elif P.mixed:
            stress, react, applied, imb, table = mixed.recover(P, r["u"])
        else:
            stress, react, applied, imb, table = recover(P, r["u"])
        sol = Solution(P, s.target, r["u"], stress, react, applied, imb, folder=folder,
                       time=s.db.an.get("time") or len(s.solutions) + 1.0, table=table)
        s.out(f" solved; sum of reactions {react[:, :3].sum(axis=0)}; out of balance {imb:.2e}")
        if imb > 1e-4:
            s.diag("error", f"the solution is not in balance: {imb:.1e} of the largest force is left at a free node" + (
                "; a part of the structure can move freely (a mechanism)" if any(m.link for m in P.members) else
                ", because the solver leaves out the twist from the offset shear centre" if any(any(m.sc) for m in P.members) else ""))
    s.solutions.append(sol)
