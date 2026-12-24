"""SOLVE: from the model database to a solver and back.

``Problem`` is the solver-neutral form.  Each target module turns it into its solver's input, runs it and returns nodal
displacements; stresses and reactions are recovered here (fe.py), the same way for every solver.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import fe
from .solu import ROT, U
from .topology import element_shape
from .values import ApdlError, TableRef, Unsupported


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
    ids: list[int]                                    # APDL node numbers
    xyz: np.ndarray
    cells: list[Cell]
    groups: list[Group]
    fixed: dict = field(default_factory=dict)         # position -> {axis: value}
    force: dict = field(default_factory=dict)         # position -> vector (axisymmetric: over the full circle)
    pressure: list = field(default_factory=list)      # (cell index, face nodes as positions, value)
    acel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    modes: int = 0
    title: str = ""


@dataclass
class Solution:
    problem: Problem
    solver: str
    u: np.ndarray                                     # (nodes, 3); modal: the first mode
    stress: np.ndarray                                # (nodes, 6) averaged
    reaction: np.ndarray                              # (nodes, 3)
    imbalance: float                                  # largest out-of-balance force at a free node / largest force
    freqs: list = field(default_factory=list)
    shapes: list = field(default_factory=list)
    folder: str = ""
    time: float = 0.0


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
    if fams != {"solid"}:
        raise Unsupported(f"solving {', '.join(sorted(fams - {'solid'}))} elements is not translated yet")
    if len({(k[1], k[2] == "axisymmetric") for k in kinds if k[0] == "solid"}) > 1:
        raise ApdlError("2D, axisymmetric and 3D elements cannot be solved together")
    dim, state = next((k[1], k[2]) for k in kinds if k[0] == "solid")
    if state.startswith("KEYOPT"):
        raise Unsupported(f"2D elements with {state} are not translated yet")
    an = db.an
    if an.get("type", 0) not in (0, 2):
        raise Unsupported("only static and modal analyses are translated yet (ANTYPE,STATIC and ANTYPE,MODAL)")
    if an.get("nlgeom") or an.get("pstres"):
        raise Unsupported("large deflections and prestress (NLGEOM, PSTRES) are not translated yet")
    ids = sorted({n for i in elems for n in element_shape(s, i)[1]})
    at = {n: k for k, n in enumerate(ids)}
    groups, index, cells = [], {}, []
    for i, e in elems.items():
        t = db.etype(e.type)
        code, nodes = element_shape(s, i)
        if code in (605, 613):
            raise Unsupported(f"element {i} is a pyramid, which is not translated yet")
        thick = 1.0
        if t.state == "thickness":
            r = db.reals.get(e.real)
            if not r or r[0] <= 0:
                raise ApdlError(f"element {i} needs a thickness (R,{e.real},...)")
            thick = r[0]
        key = (e.mat, t.state, thick)
        if key not in index:
            m = db.mats.get(e.mat, {})
            if constant(m, "EX") is None:
                raise ApdlError(f"material {e.mat} has no EX")
            index[key] = len(groups)
            groups.append(Group("solid", t.state, m, thick))
        cells.append(Cell(i, code, [at[n] for n in nodes], index[key]))
    extra = sorted({db.etype(e.type).name for e in elems.values() if db.etype(e.type).spec.extra and db.etype(e.type).k(1 if dim == 3 else 2) == 0})
    if extra:
        s.warn(f"{' and '.join(extra)} has extra displacement shapes in APDL; it is solved here as a plain linear element, which is "
               "too stiff in bending: refine the mesh there, or use PLANE183 or SOLID186")
    P = Problem(an.get("type", 0), dim, state == "axisymmetric", ids, np.array([db.nodes[n].xyz for n in ids]), cells, groups,
                title=s.title or s.jobname)
    if P.axisymmetric and P.xyz[:, 0].min() < -1e-9:
        raise ApdlError("an axisymmetric model must lie at X >= 0")

    def number(v, n):
        if isinstance(v, TableRef):
            x = db.nodes[n].xyz
            return v.at(X=x[0], Y=x[1], Z=x[2], NODE=float(n), TIME=an.get("time") or 1.0)
        return v
    for n, d in db.d.items():
        if n not in at:
            continue
        if db.nodes[n].rot is not None:
            raise Unsupported(f"node {n} has rotated axes (NROTAT); constraints in them are not translated yet")
        for lab, v in d.items():
            if lab in U[:dim]:
                P.fixed.setdefault(at[n], {})[U.index(lab)] = number(v, n)
            elif lab not in ROT:
                raise ApdlError(f"D,{n},{lab}: the elements have no such degree of freedom")
    lost = []
    for n, f in db.f.items():
        for lab, v in f.items():
            if n not in at or lab not in ("FX", "FY", "FZ")[:dim]:
                if v:
                    lost.append(f"F,{n},{lab}")
                continue
            P.force.setdefault(at[n], np.zeros(3))["XYZ".index(lab[1])] += number(v, n)
    if lost:
        raise ApdlError(f"{lost[0]}{f' and {len(lost) - 1} more' if len(lost) > 1 else ''}: no element takes this load")
    if P.analysis == 0:
        from .topology import element_faces
        where = {c.elem: k for k, c in enumerate(cells)}
        for (i, face), loads in db.sfe.items():
            for lab, v in loads.items():
                if i not in where:
                    continue
                if lab != "PRES":
                    raise Unsupported(f"surface load {lab} on a structural element is not translated yet")
                f = element_faces(s, i)[face - 1]
                p = np.array([v[0][n] if isinstance(v[0], dict) else number(v[0], n) for n in f], float)
                face = [at[n] for n in f]
                if np.ptp(p) <= 1e-12 * np.abs(p).max():
                    P.pressure.append((where[i], face, float(p[0])))
                else:                                                 # a pressure that varies goes in as nodal forces
                    for k, vec in face_forces(P, where[i], face, p).items():
                        P.force[k] = P.force.get(k, np.zeros(3)) + vec
        P.acel = np.array(db.acel, float)
        if np.any(db.omega):
            raise Unsupported("OMEGA (spin) is not translated yet")
        if db.bf or db.bfe or (db.tunif is not None and db.tunif != db.tref):
            if any(constant(g.mat, x, 0.0) for g in groups for x in ("ALPX", "CTEX")):
                raise Unsupported("thermal expansion loads are not translated yet")
        if np.any(P.acel) and any(not constant(g.mat, "DENS", 0.0) for g in groups):
            s.warn("ACEL acts on a material without DENS, which has no weight")
    else:
        method, n, *_ = an.get("modopt", ("LANB", 0, 0.0, 0.0))
        if not n:
            raise ApdlError("a modal analysis needs the number of modes: MODOPT,LANB,n")
        P.modes = n
        if any(not constant(g.mat, "DENS", 0.0) for g in groups):
            raise ApdlError("a modal analysis needs DENS for every material")
    return P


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
    out = np.zeros((len(P.ids), 3))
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


def by_shape(P: Problem) -> dict[tuple, list]:
    """(group, shape) -> cells."""
    out: dict = {}
    for c in P.cells:
        out.setdefault((c.group, c.code), []).append(c)
    return out


def recover(P: Problem, u: np.ndarray):
    """Averaged nodal stresses, reactions, and how well the solution is in balance."""
    total, count, internal = np.zeros((len(P.ids), 6)), np.zeros(len(P.ids)), np.zeros((len(P.ids), 3))
    el = [fe.elasticity(constant(g.mat, "EX"), poisson(g.mat), g.state) for g in P.groups]
    for (gi, code), cells in by_shape(P).items():
        nodes = np.array([c.nodes for c in cells])
        try:
            sig, f = fe.element_results(code, P.xyz[nodes], u[nodes][:, :, :P.dim], el[gi], P.axisymmetric, P.groups[gi].thickness)
        except ValueError as exc:
            raise ApdlError(f"element {cells[exc.args[0]].elem} is turned inside out or badly distorted") from None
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
    scale = max(np.abs(applied).max(), np.abs(react).max(), 1e-300)
    return total / np.maximum(count, 1)[:, None], react, float(np.abs(free[:, :P.dim]).max() / scale)


def solve(s):
    if s.errors:
        raise ApdlError(f"SOLVE did not run: the input has {len(s.errors)} error(s) above, and the result would be wrong")
    P = build(s)
    from . import target_elmer
    targets = {"elmer": target_elmer.run}
    if s.target not in targets:
        raise Unsupported(f"solving APDL input with {s.target} is not connected yet")
    folder = os.path.join(s.workdir, f"solve{len(s.solutions) + 1}")
    s.out(f" SOLVE: {len(P.ids)} nodes, {len(P.cells)} elements, {s.target}")
    r = targets[s.target](P, folder, run=not s.check_only)
    if s.check_only:
        s.out(f" translated to {folder}; not solved")
        return
    if P.analysis == 2:
        sol = Solution(P, s.target, r["modes"][0], np.zeros((len(P.ids), 6)), np.zeros((len(P.ids), 3)), 0.0, r["freqs"],
                       r["modes"], folder)
        s.out(" frequencies (Hz): " + "  ".join(f"{f:.6g}" for f in r["freqs"]))
    else:
        stress, react, imb = recover(P, r["u"])
        sol = Solution(P, s.target, r["u"], stress, react, imb, folder=folder, time=s.db.an.get("time") or len(s.solutions) + 1.0)
        s.out(f" solved; sum of reactions {react.sum(axis=0)}; out of balance {imb:.2e}")
        if imb > 1e-4:
            s.diag("error", f"the solution is not in balance: {imb:.1e} of the largest force is left at a free node")
    s.solutions.append(sol)
