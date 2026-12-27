"""Heat conduction and convection: PLANE55/77/35, SOLID70/87/90/278/279/291, SHELL57, LINK32/33/34 and MASS71, steady and transient.

Elmer's heat solver does the work.  Links go in as line elements that conduct as much as they do; a convection link, a lumped heat
capacity and coupled temperatures (CP) become line elements between nodes, too.  Heat fluxes and the heat flow at every node are
worked out here from the temperatures, which also checks that the solution is in balance."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import fe, stepping
from .material import Prop, need, prop
from .topology import element_faces, element_shape
from .values import ApdlError, TableRef, Unsupported

FAMILIES = {"thermal", "thermal_link", "convection_link", "thermal_mass", "thermal_shell"}
STIFF = 1e7                                       # how much better a line that stands for equal temperatures conducts


@dataclass
class Body:
    """Cells of one material: conductivity along x, y, z and heat capacity per volume, both times the thickness."""
    k: list                                       # three Props
    c: Prop | None
    cells: list = field(default_factory=list)     # indices in Problem.cells
    thickness: float = 1.0


@dataclass
class Line:
    elem: int
    ends: tuple[int, int]
    k: Prop                                       # heat flow per kelvin
    c: Prop | None = None                         # heat capacity of the whole line
    same: bool = False                            # keeps two temperatures equal


@dataclass
class Film:
    face: list[int]
    h: Prop
    bulk: np.ndarray                              # at the substeps
    thickness: float


@dataclass
class Heat:
    transient: bool
    steps: stepping.Steps
    start: np.ndarray
    theta: float = 1.0
    bodies: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    films: list = field(default_factory=list)
    flow: dict = field(default_factory=dict)      # position -> heat put in, at the substeps (axisymmetric: full circle)
    fixed: dict = field(default_factory=dict)     # position -> temperature at the substeps
    capacity: dict = field(default_factory=dict)  # position -> lumped heat capacity
    source: dict = field(default_factory=dict)    # cell index -> heat per volume at the substeps, the same all over the cell
    same: list = field(default_factory=list)      # coupled sets, as positions


def _const(s, t, e, index, need_, what):
    r = list(s.db.reals.get(e.real) or []) + [0.0] * 6
    if r[index] <= 0:
        raise ApdlError(f"element with {t.name} needs {what} (R,{e.real},...)") if need_ else ApdlError(what)
    return r[index]


def build(s, elems):
    from .solve import Cell, Problem
    db, an = s.db, s.db.an
    kind = an.get("type", 0)
    if kind not in (0, 4):
        raise ApdlError("thermal elements take part in a steady-state (ANTYPE,STATIC) or a transient analysis (ANTYPE,TRANS)")
    transient = kind == 4 and an.get("timint", {}).get("THERM", True)
    if any(any(n in elems_nodes(s, elems) for n, _l in q["terms"]) for q in db.ce.values()):
        raise Unsupported("constraint equations (CE) between temperatures are not translated yet")
    ids = sorted({n for i in elems for n in element_shape(s, i)[1] if n})
    at = {n: k for k, n in enumerate(ids)}
    kinds = {(db.etype(e.type).spec.dim, db.etype(e.type).state == "axisymmetric") for e in elems.values()
             if db.etype(e.type).spec.family == "thermal"}
    if len(kinds) > 1:
        raise ApdlError("2D, axisymmetric and 3D elements cannot be solved together")
    dim, axi = next(iter(kinds), (3, False))
    P = Problem(kind, dim, axi, ids, np.array([db.nodes[n].xyz for n in ids]), [], [], title=s.title or s.jobname)
    if axi and P.xyz[:, 0].min() < -1e-9 * (np.ptp(P.xyz) or 1.0):
        raise ApdlError("an axisymmetric model must lie at X >= 0")
    if dim == 2 and kinds and np.ptp(P.xyz[:, 2]) > 1e-9 * (np.ptp(P.xyz) or 1.0):
        raise ApdlError("a 2D model must lie in the X-Y plane")
    st = stepping.state(s, "thermal")
    H = P.heat = Heat(transient, stepping.plan(s, st, transient), _start(s, st, ids), an.get("tintp", {}).get("THETA", 1.0))
    index: dict = {}
    for i, e in elems.items():
        t = db.etype(e.type)
        mat, fam = db.mats.get(e.mat, {}), t.spec.family
        if fam in ("thermal", "thermal_shell"):
            _cell(s, P, index, i, e, t, mat, at, Cell)
            continue
        if axi:
            raise ApdlError(f"{t.name} cannot be a part of an axisymmetric model")
        n = [at[k] for k in element_shape(s, i)[1]]
        if fam == "thermal_mass":
            r = _const(s, t, e, 0, True, "a heat capacity or a volume")
            if any((db.reals.get(e.real) or [])[1:]):
                raise Unsupported(f"{t.name} with heat generation (real constants 2 to 7) is not translated yet")
            H.capacity[n[0]] = H.capacity.get(n[0], 0.0) + (r if t.k(3) == 1 else r * float(_capacity(mat, e.mat)(0.0)))
            continue
        A = _const(s, t, e, 0, True, "an area")
        if fam == "convection_link":
            if t.keyopt.get(3) or any((db.reals.get(e.real) or [])[1:]):
                raise Unsupported(f"{t.name} with KEYOPT(3) or an empirical exponent (real constants 2 to 4) is not translated yet")
            H.lines.append(Line(i, (n[0], n[1]), need(mat, e.mat, "HF") * A))
            continue
        L = float(np.linalg.norm(P.xyz[n[1]] - P.xyz[n[0]]))
        if not L:
            raise ApdlError(f"element {i} has no length")
        H.lines.append(Line(i, (n[0], n[1]), need(mat, e.mat, "KXX") * (A / L), _capacity(mat, e.mat) * (A * L) if transient else None))
    _loads(s, P, elems, at)
    P.fixed = {k: {0: float(v[-1])} for k, v in H.fixed.items()}
    if transient and not any(b.c is not None and np.any(b.c([0.0, 100.0])) for b in H.bodies) and not H.capacity \
            and not any(ln.c is not None and ln.c(0.0) for ln in H.lines):
        raise ApdlError("a transient thermal analysis needs heat capacity: C and DENS of the materials, or MASS71")
    return P


def elems_nodes(s, elems) -> set:
    return {n for i in elems for n in s.db.elems[i].nodes if n}


def _start(s, st, ids) -> np.ndarray:
    """The temperatures the step starts from: the last ones, or IC, or the uniform temperature."""
    base = s.db.tunif if s.db.tunif is not None else s.db.tref
    have = st.data.get("T", {})
    first = {n: v["TEMP"][0] for n, v in s.db.ic.items() if "TEMP" in v} if not have else {}
    return np.array([have.get(n, first.get(n, base)) for n in ids], float)


def _capacity(mat, number) -> Prop:
    if "ENTH" in mat:
        raise Unsupported("a change of phase (MP,ENTH) is not translated yet")
    return need(mat, number, "C") * need(mat, number, "DENS")


def _cell(s, P, index, i, e, t, mat, at, Cell):
    db, H = s.db, P.heat
    code, nodes = element_shape(s, i)
    if code in (605, 613):
        raise Unsupported(f"element {i} is a pyramid, which the heat solver does not take yet")
    if 0 in nodes:
        raise Unsupported(f"element {i} ({t.name}) without some of its midside nodes is not translated yet")
    thick = 1.0
    if t.state == "thickness" or t.spec.family == "thermal_shell":
        thick = _const(s, t, e, 0, True, "a thickness")
        if len({v for v in (db.reals.get(e.real) or [])[:4] if v}) > 1:
            raise Unsupported(f"{t.name} with a thickness that varies is not translated yet")
    key = (e.mat, thick)
    if key not in index:
        k = [need(mat, e.mat, "KXX")] + [prop(mat, x) or need(mat, e.mat, "KXX") for x in ("KYY", "KZZ")]
        index[key] = len(H.bodies)
        H.bodies.append(Body([p * thick for p in k], _capacity(mat, e.mat) * thick if H.transient else None, thickness=thick))
    if any(x in mat for x in ("KYY", "KZZ")) and (e.esys or t.spec.family == "thermal_shell"):
        raise Unsupported(f"element {i}: conductivities along the axes of the element (ESYS) are not translated yet")
    H.bodies[index[key]].cells.append(len(P.cells))
    P.cells.append(Cell(i, code, [at[n] for n in nodes], index[key]))


# ------------------------------------------------------------------------------------------------ loads
def _loads(s, P, elems, at):
    db, H = s.db, P.heat
    Q = H.steps
    uniform = db.tunif if db.tunif is not None else db.tref

    def put(k, v):
        H.flow[k] = H.flow.get(k, 0.0) + v
    for n, d in db.d.items():
        for lab, v in d.items() if n in at else ():
            if lab != "TEMP":
                raise ApdlError(f"D,{n},{lab}: the elements have no such degree of freedom")
            H.fixed[at[n]] = Q.series(s, ("D", n), v, n, float(H.start[at[n]]) if db.state[1].step else uniform)
    lost = []
    for n, f in db.f.items():
        for lab, v in f.items():
            if lab != "HEAT" or n not in at:
                lost += [f"F,{n},{lab}"] if v else []
            else:
                put(at[n], Q.series(s, ("F", n), v, n))
    if lost:
        raise ApdlError(f"{lost[0]}{f' and {len(lost) - 1} more' if len(lost) > 1 else ''}: no element takes this load")
    where = {c.elem: k for k, c in enumerate(P.cells)}
    for (i, face), loads in db.sfe.items():
        for lab, v in loads.items():
            if i not in elems:
                continue
            if i not in where or lab not in ("CONV", "HFLUX"):
                raise Unsupported(f"surface load {lab} on {db.etype(elems[i].type).name} is not translated yet")
            f = [n for n in element_faces(s, i)[face - 1] if n]
            _on_face(s, P, where[i], (i, face, lab), f, [at[n] for n in f], lab, v, put)
    for i, k in where.items():
        q = db.bfe.get(i, {}).get("HGEN", db.mats.get(elems[i].mat, {}).get("QRATE"))
        if q is None:
            continue
        if isinstance(q, tuple):
            raise Unsupported("QRATE that depends on temperature is not translated yet")
        H.source[k] = Q.series(s, ("G", i), q, db.location("ELEM", i))
    warm = {n: v["HGEN"] for n, v in db.bf.items() if "HGEN" in v and n in at}
    if warm or db.hgen is not None:
        base = Q.series(s, ("G",), db.hgen or 0.0)
        at_node = {at[n]: Q.series(s, ("g", n), v, n) for n, v in warm.items()}
        for k, c in enumerate(P.cells):
            if k in H.source:
                continue
            own = [at_node.get(m) for m in c.nodes]
            if all(v is None for v in own):
                H.source[k] = base
                continue
            q = np.array([base if v is None else v for v in own])
            for m, share in zip(c.nodes, _volume_shares(P, c, H.bodies[c.group].thickness, q)):
                put(m, share)
    H.source = {k: v for k, v in H.source.items() if np.any(v)}
    for num, (lab, nodes) in db.cp.items():
        on = [at[n] for n in nodes if n in at]
        if lab == "TEMP" and len(on) > 1:
            H.same.append(on)


def _face_code(P, n: int) -> int:
    return {2: 202, 3: 203}[n] if P.dim == 2 else {3: 303, 4: 404, 6: 306, 8: 408}[n]


def _face_points(P, face, thickness):
    """(shape functions, area) at the integration points of a face; axisymmetric: of the full circle."""
    code, x = _face_code(P, len(face)), P.xyz[face]
    for xi, w in fe.points(code, True):
        n, dn = fe.shape(code, xi)
        if P.dim == 2:
            size = np.linalg.norm(dn[:, 0] @ x) * (2 * np.pi * (n @ x[:, 0]) if P.axisymmetric else thickness)
        else:
            size = np.linalg.norm(np.cross(dn[:, 0] @ x, dn[:, 1] @ x))
        yield n, size * w


def _spread(P, face, thickness, q) -> np.ndarray:
    """Nodal heat flows (nodes, substeps) of a flux q (nodes, substeps) into the face."""
    return sum(np.outer(n, n @ q) * a for n, a in _face_points(P, face, thickness))


def _volume_shares(P, c, thickness, q) -> np.ndarray:
    x = P.xyz[c.nodes]
    out = 0.0
    for xi, w in fe.points(c.code, True):
        n, dn = fe.shape(c.code, xi)
        out = out + np.outer(n, n @ q) * _size(P, dn, x) * w * (2 * np.pi * (n @ x[:, 0]) if P.axisymmetric else thickness)
    return out


def _size(P, dn, x) -> float:
    if dn.shape[1] == 2 and P.dim == 3:
        return float(np.linalg.norm(np.cross(dn[:, 0] @ x, dn[:, 1] @ x)))
    return float(np.linalg.det(dn.T @ x[:, :P.dim]))


def _on_face(s, P, ci, key, nodes, face, lab, v, put):
    db, H = s.db, P.heat
    Q = H.steps
    c = P.cells[ci]
    flat = db.etype(db.elems[c.elem].type).spec.family == "thermal_shell"
    thick = H.bodies[c.group].thickness
    if flat and key[1] > 2:                                                  # the side of a shell: a line in space
        raise Unsupported(f"{lab} on the side of a thermal shell is not translated yet")
    t = 1.0 if flat else thick

    def values(x, tag):
        if isinstance(x, dict) or isinstance(x, TableRef):
            return np.array([Q.series(s, (*key, tag, n), x[n] if isinstance(x, dict) else x, n) for n in nodes])
        return np.tile(Q.series(s, (*key, tag), x), (len(nodes), 1))
    if lab == "HFLUX":
        for m, q in zip(face, _spread(P, face, t, values(v[0], "q"))):
            put(m, q)
        return
    start = db.tunif if db.tunif is not None else db.tref
    bulk = v[1]
    tb = np.array([Q.series(s, (*key, "b", n), bulk[n] if isinstance(bulk, dict) else bulk, n, start) for n in nodes])
    if isinstance(v[0], float) and v[0] < 0:                                 # -N: the film coefficient HF of material N
        number = int(round(-v[0]))
        h, how = need(db.mats.get(number, {}), number, "HF"), db.etype(db.elems[c.elem].type).k(1 if P.dim == 2 else 2)
        if not h.fixed and how != 1:
            if np.ptp(tb) > 1e-9 * (np.abs(tb).max() or 1.0):
                raise Unsupported("a film coefficient that depends on the film temperature together with a bulk temperature that varies "
                                  "is not translated yet: let it follow the surface (KEYOPT)")
            h = h.half_way(tb[0, 0]) if how == 0 else Prop(float(h(tb[0, 0]))) if how == 2 else None
            if h is None:
                raise Unsupported("film coefficients at the difference of surface and bulk temperature are not translated yet")
        film = np.full(len(Q.times), 1.0)
    else:
        film = values(v[0], "h").mean(axis=0)                                # over the face
        h = None
    if h is None and np.ptp(film) <= 1e-12 * np.abs(film).max():
        h, film = Prop(float(film[0])), np.ones(len(film))
    if h is None:
        raise Unsupported("a film coefficient that varies in time is not translated yet: use load steps, or KBC,1")
    if np.ptp(tb, axis=0).max() <= 1e-12 * (np.abs(tb).max() or 1.0):
        H.films.append(Film(face, h, tb[0], t))
        return
    if not h.fixed:
        raise Unsupported("a film coefficient that depends on temperature with a bulk temperature that varies over the face is not "
                          "translated yet")
    H.films.append(Film(face, h, np.zeros(len(film)), t))                    # the part of the bulk temperature as a flux
    for m, q in zip(face, _spread(P, face, t, float(h(0.0)) * tb)):
        put(m, q)


# ------------------------------------------------------------------------------------------------ for Elmer
def _over_time(name, H, v) -> list[str]:
    v = np.asarray(v, float)
    if np.ptp(v) <= 1e-14 * np.abs(v).max() or not H.transient:
        return [f"  {name} = Real {float(v[-1])!r}"]
    keep = [0]                                                               # leave out what lies on a straight line
    rows = list(zip(H.steps.times, v))
    for k in range(1, len(rows) - 1):
        (ta, a), (tb, b), (tc, c) = rows[keep[-1]], rows[k], rows[k + 1]
        if abs(b - a - (c - a) * (tb - ta) / (tc - ta)) > 1e-13 * np.abs(v).max():
            keep.append(k)
    keep.append(len(rows) - 1)
    return [f"  {name} = Variable Time", "    Real", *(f"      {float(rows[k][0])!r} {float(rows[k][1])!r}" for k in dict.fromkeys(keep)),
            "    End"]


def write_case(P, folder: str) -> str:
    from ..elmer import write_case as save
    from ..elmer_mesh import ElmerMesh
    from .target_elmer import _wrap
    H, Q = P.heat, P.heat.steps
    em = ElmerMesh()
    xyz = list(P.xyz)
    out = [f"! {P.title}", "Header", '  Mesh DB "." "mesh"', "End", "Simulation",
           f"  Coordinate System = {'Axi Symmetric' if P.axisymmetric else f'Cartesian {P.dim}D'}",
           *(["  Simulation Type = Transient", *(["  Timestepping Method = BDF", "  BDF Order = 1"] if H.theta == 1 else
                                                 ["  Timestepping Method = Newmark", f"  Newmark Beta = Real {H.theta!r}"]),
              f"  Timestep Intervals = {len(Q.times)}", f"  Timestep Sizes = {Q.dt!r}", "  Output Intervals = 1"]
             if H.transient else ["  Simulation Type = Steady State"]),
           "  Steady State Max Iterations = 1", '  Restart File = "start.result"', "  Restart Position = 0", '  Output File = "case.result"',
           "  Max Output Level = 5", "End", "", "Equation 1", "  Active Solvers(2) = 1 2", "End", ""]
    bodies: list = []                                                        # (code -> connectivity, conductivity, capacity, source)
    for b in H.bodies:
        by: dict = {}
        for k in b.cells:
            q = H.source.get(k)
            by.setdefault(None if q is None else tuple(float(f"{x:.12e}") for x in q), []).append(k)
        for q, cells in by.items():
            shapes: dict = {}
            for k in cells:
                shapes.setdefault(P.cells[k].code, []).append(P.cells[k].nodes)
            bodies.append((shapes, b.k, b.c, None if q is None else np.array(q) * b.thickness))
    size = float(np.ptp(P.xyz, axis=0).max()) or 1.0

    def add_line(a, c, G: Prop, cap: Prop | None):
        """A line whose conductivity makes it carry G (Tc - Ta); between nodes in one place it takes a way round."""
        L = float(np.linalg.norm(xyz[c] - xyz[a]))
        path = [a, c]
        if L < 1e-6 * size:
            xyz.append((xyz[a] + xyz[c]) / 2 + np.array([size, 0.0, 0.0]))
            path = [a, len(xyz) - 1, c]
        for p, q in zip(path, path[1:]):
            ln = float(np.linalg.norm(xyz[q] - xyz[p]))
            bodies.append(({202: [[p, q]]}, [G * (ln * (len(path) - 1))], None if cap is None else cap * (1 / (ln * (len(path) - 1))), None))
    for ln in H.lines:
        add_line(*ln.ends, ln.k, ln.c)
    strong = max([float(np.abs(b.k[0]([0.0, 100.0, 1000.0])).max()) * size for b in H.bodies]
                 + [float(ln.k(0.0)) for ln in H.lines] + [1e-30])
    for on in H.same:
        for m in on[1:]:
            add_line(on[0], m, Prop(strong * STIFF), None)
    if H.transient:
        for k, c in H.capacity.items():                                      # a node beside it that shares the capacity
            xyz.append(xyz[k] + np.array([size, 0.0, 0.0]))
            bodies.append(({202: [[k, len(xyz) - 1]]}, [Prop(max(strong, c / Q.dt) * STIFF * size)], Prop(c / size), None))
    for k, (shapes, cond, cap, source) in enumerate(bodies, 1):
        for code, conn in shapes.items():
            em.bulk.append((k, code, np.array(conn) + 1))
        out += [f"Body {k}", f"  Target Bodies(1) = {k}", "  Equation = 1", f"  Material = {k}"]
        out += [f"  Body Force = {k}"] if source is not None else []
        out += ["End", "", f"Material {k}", "  Density = Real 1.0"]
        out += cap.sif("Heat Capacity") if cap is not None else ["  Heat Capacity = Real 0.0"]
        out += _conductivity(cond[:P.dim]) + ["End", ""]
        if source is not None:
            out += [f"Body Force {k}", *_over_time("Heat Source", H, source), "End", ""]
    large = len(xyz) > 20000
    changes = any(not p.fixed for b in bodies for p in (*b[1], *([b[2]] if b[2] is not None else ()))) or any(not f.h.fixed for f in H.films)
    out += ["Solver 1", '  Equation = "Heat Equation"', '  Procedure = "HeatSolve" "HeatSolver"', '  Variable = "Temperature"',
            "  Stabilize = Logical False",
            f"  Nonlinear System Max Iterations = {100 if changes else 1}", "  Nonlinear System Convergence Tolerance = Real 1.0e-10",
            "  Nonlinear System Consistent Norm = Logical True",
            *(["  Linear System Solver = Iterative", "  Linear System Iterative Method = CG", "  Linear System Preconditioning = ILU0",
               "  Linear System Max Iterations = 5000", "  Linear System Convergence Tolerance = Real 1.0e-13"] if large else
              ["  Linear System Solver = Direct", "  Linear System Direct Method = Umfpack"]), "End", "",
            "Solver 2", '  Equation = "Output"', '  Procedure = "ResultOutputSolve" "ResultOutputSolver"',
            f"  Exec Solver = {'After Timestep' if H.transient else 'After Simulation'}", '  Output File Name = "case"',
            "  Vtu Format = True", "  Binary Output = True", "  Single Precision = False", "  Save Geometry Ids = False", "End", ""]
    bc, faces = 0, {}
    for f in H.films:
        key = (_same(f.h), f.thickness, tuple(f.bulk), len(f.face))
        faces.setdefault(key, (f, []))[1].append(f.face)
    for f, conn in faces.values():
        bc += 1
        em.boundary.append((bc, _face_code(P, len(conn[0])), np.array(conn) + 1))
        out += [f"Boundary Condition {bc}", f"  Target Boundaries(1) = {bc}", *(f.h * f.thickness).sif("Heat Transfer Coefficient"),
                *_over_time("External Temperature", H, f.bulk), "End", ""]
    same: dict = {}
    for k in sorted(set(H.fixed) | set(H.flow)):
        d = H.fixed.get(k)
        q = None if d is not None or k not in H.flow else np.broadcast_to(H.flow[k], len(Q.times)) / (2 * np.pi if P.axisymmetric else 1)
        if d is not None or np.any(q):
            same.setdefault((d is not None, tuple(d if d is not None else q)), []).append(k + 1)
    for (held, v), nodes in same.items():
        bc += 1
        out += [f"Boundary Condition {bc}", f"  Target Nodes({len(nodes)}) = " + _wrap(nodes),
                *_over_time("Temperature" if held else "Temperature Load", H, v), "End", ""]
    em.nodes = np.array(xyz)
    text = "\n".join(out)
    save(folder, em, text)
    P.meshed_xyz = em.nodes
    first = np.concatenate([H.start, [H.start.mean()] * (len(xyz) - len(P.xyz))])
    for k, c in enumerate(H.capacity) if H.transient else ():                # the nodes added last
        first[len(xyz) - len(H.capacity) + k] = H.start[c]
    _restart(os.path.join(folder, "mesh", "start.result"), first, Q.t0)
    return text


def _same(h: Prop):
    return tuple(h.c) if h.c is not None else tuple(h.t.ravel())


def _conductivity(k: list[Prop]) -> list[str]:
    if len({_same(p) for p in k}) == 1:
        return k[0].sif("Heat Conductivity")
    d = len(k)
    if all(p.fixed for p in k):
        rows = " \\\n    ".join(" ".join(repr(float(p.c[0])) if i == j else "0.0" for j in range(d)) for i, p in enumerate(k))
        return [f"  Heat Conductivity({d},{d}) = Real {rows}"]
    knots = np.unique(np.concatenate([p.t[:, 0] if p.c is None else np.linspace(-1000.0, 3000.0, 401) for p in k]))
    far = 1e6 + 10 * np.abs(knots).max()
    out = [f"  Heat Conductivity({d},{d}) = Variable Temperature", "    Real"]
    for T in (knots[0] - far, *knots, knots[-1] + far):
        out.append(f"      {float(T)!r} " + " ".join(repr(float(p(np.clip(T, knots[0], knots[-1])))) if i == j else "0.0"
                                                     for i, p in enumerate(k) for j in range(d)))
    return [*out, "    End"]


def _restart(path: str, T: np.ndarray, t0: float):
    n = len(T)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f" ASCII 3\n!File started at: 2000/01/01 00:00:00\n Degrees of freedom: \ntemperature              : {n:8d} {n:7d}   1 : heat equation\n"
                f" Total DOFs:            1\n Number Of Nodes: {n:12d}\nTime: {1:7d} {1:6d}  {t0:.16E}\ntemperature\nPerm: {n:12d} {n:12d}\n")
        f.writelines(f" {i:10d} {i:10d}\n" for i in range(1, n + 1))
        f.writelines(f" {v!r}\n" for v in map(float, T))


def run(P, folder: str, run=True) -> dict:
    import glob
    import shutil

    from ..elmer import find_elmer, run_case_blocking
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    write_case(P, folder)
    if not run:
        return {}
    inst = find_elmer()
    if inst is None:
        raise ApdlError("ElmerSolver was not found; install Elmer or choose another solver")
    rs = run_case_blocking(folder, inst, timeout=3600)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.vtu"), recursive=True))
    want = len(P.heat.steps.times) if P.heat.transient else 1
    if getattr(rs, "returncode", 0) != 0 or len(files) != want:
        raise ApdlError(f"ElmerSolver failed: {(rs.errors or [f'{len(files)} of {want} results were written'])[-1]} (case {folder})")
    import pyvista as pv

    def temperature(k):
        g = pv.read(files[k])
        if g.n_points != len(P.meshed_xyz) or not np.allclose(g.points, P.meshed_xyz, atol=1e-6 * (np.ptp(P.meshed_xyz) or 1.0)):
            raise ApdlError(f"Elmer's result does not have the model's nodes (case {folder})")
        name = next(k for k in g.point_data.keys() if k.lower() == "temperature")
        return np.asarray(g.point_data[name], float).reshape(-1)[:len(P.xyz)]
    return {"T": temperature}


# ------------------------------------------------------------------------------------------------ results
def recover(P, T: np.ndarray, before: np.ndarray, j: int) -> dict:
    """Heat fluxes and gradients at the nodes, reactions and heat put in, and how well the heat flows are in balance.

    *before*: the temperatures one substep earlier, which the stored heat comes from."""
    H, Q = P.heat, P.heat.steps
    n = len(P.xyz)
    inner, size, rough = np.zeros(n), np.zeros(n), np.zeros(n)               # rough: before opposite flows cancel
    rate = (T - before) / Q.dt if H.transient else np.zeros(n)

    def put(nodes, f):
        np.add.at(inner, nodes, f)
        np.add.at(size, nodes, np.abs(f))
    flux, count, table = np.zeros((n, 3)), np.zeros(n), {}
    grad = np.zeros((n, 3))
    by: dict = {}
    for k, c in enumerate(P.cells):
        by.setdefault((c.group, c.code), []).append(k)
    applied = np.zeros(n)
    for (g, code), which in by.items():
        b = H.bodies[g]
        nodes = np.array([P.cells[k].nodes for k in which])
        x, Te = P.xyz[nodes], T[nodes]
        kn = np.stack([p(Te) for p in b.k], axis=2)                          # as Elmer does: at the nodes, then between them
        cn = b.c(Te) if H.transient else None
        source = np.array([H.source[k][j] if k in H.source else 0.0 for k in which]) * b.thickness
        own = {}
        for full in (False, True):
            rows = []
            for xi, w in fe.points(code, full):
                N, dn = fe.shape(code, xi)
                G, det = _slopes(P, dn, x)
                if det.min() <= 0:
                    raise ApdlError(f"element {P.cells[which[int(np.argmin(det))]].elem} is turned inside out or badly distorted")
                dT = np.einsum("eni,en->ei", G, Te)
                q = -np.einsum("eni,n->ei", kn, N) * dT
                rows.append(np.hstack([q / b.thickness, dT]))
                if full:
                    vol = det * w * (2 * np.pi * (x[:, :, 0] @ N) if P.axisymmetric else 1.0)
                    put(nodes, -np.einsum("eni,ei,e->en", G, q, vol))
                    np.add.at(rough, nodes, np.einsum("eni,eni,eni,en,e->en", np.abs(G), np.abs(G), np.abs(kn), np.abs(Te), vol))
                    np.add.at(applied, nodes, np.outer(vol * source, N))
                    if H.transient:
                        put(nodes, (vol * (cn @ N) * (rate[nodes] @ N))[:, None] * N)
            own[full] = np.array(rows)
        at_nodes = np.einsum("ng,gek->enk", fe.extrapolation(code), own[False])
        for k, v in zip(which, at_nodes):
            table[P.cells[k].elem] = {"TF": v[:fe.CORNERS[code], :3], "TG": v[:fe.CORNERS[code], 3:]}
        np.add.at(flux, nodes, at_nodes[:, :, :3])
        np.add.at(grad, nodes, at_nodes[:, :, 3:])
        np.add.at(count, nodes, 1)
    for ln in H.lines:
        a, c = ln.ends
        q = float((ln.k(T[a]) + ln.k(T[c])) / 2 * (T[a] - T[c]))
        table[ln.elem] = {"SMISC": {1: q}}
        put(np.array([a, c]), np.array([q, -q]))
        if H.transient and ln.c is not None:
            for x, w in ((-3 ** -0.5, 0.5), (3 ** -0.5, 0.5)):
                N = np.array([(1 - x) / 2, (1 + x) / 2])
                put(np.array([a, c]), N * w * (N @ rate[[a, c]]) * (N @ ln.c(T[[a, c]])))
    for f in H.films:
        h, tf = f.h(T[f.face]), T[f.face]
        out = sum(N * a * (N @ h) * (N @ tf - f.bulk[j]) for N, a in _face_points(P, f.face, f.thickness))
        put(np.array(f.face), out)
    if H.transient:
        for k, c in H.capacity.items():
            put(np.array([k]), np.array([c * rate[k]]))
    for k, q in H.flow.items():
        applied[k] += np.broadcast_to(q, len(Q.times))[j]
    rest = inner - applied
    react = np.zeros(n)
    held = list(H.fixed)
    for on in H.same:                                                        # what flows between coupled nodes adds up to nothing
        to = next((m for m in on if m in H.fixed), on[0])
        total = rest[on].sum()
        rest[on] = 0.0
        rest[to] = total
    react[held] = rest[held]
    rest[held] = 0.0
    scale = max(size.max(initial=0.0), np.abs(applied).max(initial=0.0), 1e-9 * rough.max(initial=0.0), 1e-300)
    imb = float(np.abs(rest).max(initial=0.0) / scale) if H.theta == 1 or not H.transient else 0.0
    many = np.maximum(count, 1)[:, None]
    return {"flux": flux / many, "grad": grad / many, "reaction": react[:, None], "applied": applied[:, None], "imbalance": imb, "table": table}


def _slopes(P, dn, x):
    """Derivatives of the shape functions (e, n, 3) and the volume, or the area of a surface in space."""
    j = np.einsum("nk,eni->eki", dn, x if dn.shape[1] == 3 or P.dim == 3 else x[:, :, :2])
    out = np.zeros((len(x), len(dn), 3))
    if j.shape[1] == j.shape[2]:
        det = np.linalg.det(j)
        if det.min() > 0:
            out[:, :, :j.shape[2]] = np.einsum("nk,eik->eni", dn, np.linalg.inv(j))
        return out, det
    m = np.einsum("eki,eli->ekl", j, j)
    return np.einsum("nk,ekl,eli->eni", dn, np.linalg.inv(m), j), np.sqrt(np.linalg.det(m))


# ------------------------------------------------------------------------------------------------ SOLVE
def solve(s, elems):
    from . import stepping as st
    from .solve import Solution
    if s.target != "elmer":
        raise Unsupported(f"solving thermal APDL input with {s.target} is not connected yet")
    P = build(s, elems)
    H = P.heat
    folder = os.path.join(s.workdir, f"solve{len(s.solutions) + 1}")
    n = len(H.steps.times)
    s.out(f" SOLVE: {len(P.ids)} nodes, {len(elems)} elements, {s.target}; "
          + (f"transient heat, {n} time steps to {H.steps.times[-1]:g}" if H.transient else "steady heat"))
    r = run(P, folder, run=not s.check_only)
    if s.check_only:
        s.out(f" translated to {folder}; not solved")
        return
    keep = st.stored(s, n) if H.transient else [n - 1]
    T = {j: r["T"](j if H.transient else 0) for j in sorted({k for j in keep for k in (j - 1, j)} & set(range(n)) if H.transient else keep)}

    def detail(k):
        j = keep[k]
        return recover(P, T[j], T.get(j - 1, H.start), j)
    sol = Solution(P, s.target, None, None, None, None, 0.0, folder=folder, kind="thermal", labels=[float(H.steps.times[j]) for j in keep],
                   substeps=[j + 1 for j in keep], temps=[T[j] for j in keep], detail=detail, job=s.jobname)
    last = sol.view(len(keep) - 1)
    s.out(f" solved; temperatures {last.temp.min():.6g} to {last.temp.max():.6g}; heat of the reactions {last.reaction.sum():.6g}; "
          f"out of balance {last.imbalance:.2e}")
    worst = last.imbalance
    if worst > 1e-4:
        s.diag("error", f"the solution is not in balance: {worst:.1e} of the largest heat flow is left at a node")
    state = s.db.state[1]
    state.time, state.loads, state.step = float(H.steps.times[-1]), dict(H.steps.now), state.step + 1
    state.data["T"] = dict(zip(P.ids, map(float, last.temp)))
    s.solutions.append(sol)
