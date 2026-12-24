"""Models that none of Elmer's structural solvers takes alone: elements of several kinds, coupled displacements, constraint
equations, sections and shells with offsets, and supports in rotated nodal axes.

Elmer Studio works out the matrices of the APDL elements (matrices.py) and Elmer assembles and solves them, with its module
ElementAssembly.  Every constraint is a linear relation between displacements; they are used to eliminate displacements, so that
they hold exactly.  All 6 displacements of a node are counted, in the node's own axes (NROTAT); those that no element has are left out."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import fe, frame, matrices, shell, warmth
from .material import free_strain
from .solu import ROT, U
from .topology import element_faces, element_shape
from .values import ApdlError, Unsupported

AXES = U + ROT
MODULE = "ElementAssembly"
SIDEWAYS = 1e-9                                      # of the axial stiffness: what a link has sideways, so that a chain can be solved


@dataclass
class Sheet:
    """All shell elements of one shape."""
    axisymmetric: bool
    code: int
    elems: list[int]
    nodes: np.ndarray                                # positions (e, n)
    E: np.ndarray
    nu: np.ndarray
    rho: np.ndarray
    h: np.ndarray                                    # (e, n)
    offset: np.ndarray
    parts: matrices.Plates | None = None
    free: np.ndarray | None = None                   # thermal strain at the nodes, bottom and top (e, n, 2)

    def dofs(self) -> np.ndarray:
        axes = np.array([0, 1, 5] if self.axisymmetric else range(6))
        return (6 * self.nodes[:, :, None] + axes).reshape(len(self.nodes), -1)


@dataclass
class Block:
    """Element matrices of one size in global axes."""
    dofs: np.ndarray
    K: np.ndarray
    M: np.ndarray | None = None
    held: bool = False                               # not a part of the model: keeps the matrix solvable
    f: np.ndarray | None = None                      # nodal forces of what strains the elements by itself: heat


# ------------------------------------------------------------------------------------------------ constraints
class Relations:
    """Linear relations between displacements, solved for one displacement each."""

    def __init__(self, known: dict[int, float]):
        self.known = known
        self.rows: dict[int, tuple[dict, dict, float]] = {}         # displacement -> ({free: factor}, {known: factor}, constant)
        self.uses: dict[int, set] = {}

    def add(self, terms, constant: float, name: str):
        """sum of factor * displacement = constant; the first displacement is eliminated when it can be."""
        free, held, c = {}, {}, float(constant)
        size = max((abs(v) for _d, v in terms), default=0.0)
        if not size:
            return
        for d, v in terms:
            if d in self.known:
                held[d] = held.get(d, 0.0) + v
            elif d in self.rows:
                f, h, k = self.rows[d]
                for x, w in f.items():
                    free[x] = free.get(x, 0.0) + v * w
                for x, w in h.items():
                    held[x] = held.get(x, 0.0) + v * w
                c -= v * k
            else:
                free[d] = free.get(d, 0.0) + v
        free = {d: v for d, v in free.items() if abs(v) > 1e-12 * size}
        if not free:
            left = sum(v * self.known[d] for d, v in held.items()) - c
            if abs(left) > 1e-9 * max(abs(c), *(abs(v * self.known[d]) for d, v in held.items()), 1e-12 * size):
                raise ApdlError(f"{name} contradicts the supports and the other constraints")
            return
        p = terms[0][0]
        if abs(free.get(p, 0.0)) < 1e-6 * size:
            p = max(free, key=lambda d: abs(free[d]))
        a = free.pop(p)
        row = ({d: -v / a for d, v in free.items()}, {d: -v / a for d, v in held.items()}, c / a)
        for q in self.uses.pop(p, set()):                              # earlier relations that lead to p
            f, h, k = self.rows[q]
            w = f.pop(p)
            for x, v in row[0].items():
                f[x] = f.get(x, 0.0) + w * v
                self.uses.setdefault(x, set()).add(q)
            for x, v in row[1].items():
                h[x] = h.get(x, 0.0) + w * v
            self.rows[q] = (f, h, k + w * row[2])
        self.rows[p] = row
        for d in row[0]:
            self.uses.setdefault(d, set()).add(p)

    def map(self, active: np.ndarray, constants=True):
        """(ptr, col, coef, const) from the unknowns to all displacements, and the displacements that are unknowns."""
        n = len(active)
        free = active.copy()
        free[list(self.known)] = False
        free[list(self.rows)] = False
        for f, _h, _c in self.rows.values():
            free[[d for d in f]] = True
        of = np.cumsum(free) - 1
        ptr, col, coef, const = np.zeros(n + 1, int), [], [], np.zeros(n)
        for d in range(n):
            if free[d]:
                col.append(of[d])
                coef.append(1.0)
            elif d in self.known:
                const[d] = self.known[d]
            elif d in self.rows:
                f, h, c = self.rows[d]
                const[d] = c + sum(v * self.known[x] for x, v in h.items())
                col.extend(of[x] for x in f)
                coef.extend(f.values())
            ptr[d + 1] = len(col)
        return ptr, np.array(col, int), np.array(coef, float), const * constants, np.flatnonzero(free)

    def forces(self, rest: np.ndarray) -> np.ndarray:
        """What the relations put on the displacements, from what is left of the equilibrium."""
        out = np.zeros_like(rest)
        for p, (f, h, _c) in self.rows.items():
            out[p] += rest[p]
            for part in (f, h):
                for d, v in part.items():
                    out[d] -= v * rest[p]
        return out


# ------------------------------------------------------------------------------------------------ building
def reason(s, elems, fams) -> str:
    """Why a model needs the module, or ''."""
    if len(fams) > 1 and not fams <= set(frame.FRAME):
        return f"it has {' and '.join(sorted(fams))} elements"
    on = {n for i in elems for n in s.db.elems[i].nodes}
    if any(len(on & set(nodes)) > 1 for _lab, nodes in s.db.cp.values()):
        return "it has coupled displacements (CP)"
    if any(on & {n for n, _l in q["terms"]} for q in s.db.ce.values()):
        return "it has constraint equations (CE)"
    return ""


def ready() -> bool:
    """Whether the installed Elmer has the module, or it can be compiled."""
    from ..elmer import find_elmer
    from ..elmer_modules import ModuleMissing, find
    inst = find_elmer()
    try:
        return inst is not None and bool(find(MODULE, inst))
    except (ModuleMissing, OSError):
        return False


def build(s, elems, why: str):
    from .solve import Problem, analysis, constant, modes, solid_cells, solid_pressure
    db, an = s.db, analysis(s)
    if np.any(db.omega):
        raise Unsupported("OMEGA (spin) is not translated yet")
    family = {i: db.etype(e.type).spec.family for i, e in elems.items()}
    solids = {i: e for i, e in elems.items() if family[i] == "solid"}
    kinds = {(db.etype(e.type).spec.dim, db.etype(e.type).state == "axisymmetric") for e in solids.values()}
    round_ = any(a for _d, a in kinds) or "axishell" in family.values()
    if len(kinds) > 1 or round_ and (set(family.values()) - {"solid", "axishell", "spring", "mass"} or any(not a for _d, a in kinds)):
        raise ApdlError("2D, axisymmetric and 3D elements cannot be solved together")
    ids = sorted({n for i in elems for n in element_shape(s, i)[1] if n})
    at = {n: k for k, n in enumerate(ids)}
    P = Problem(an.get("type", 0), next(iter(kinds))[0] if kinds else 3, round_, ids, np.array([db.nodes[n].xyz for n in ids]), [], [],
                title=s.title or s.jobname, mixed=True, why=why)
    P.turned = {at[n]: db.nodes[n].rot for n in ids if db.nodes[n].rot is not None}
    if P.analysis == 0:
        P.acel = np.array(db.acel, float)
    else:
        P.modes = modes(s)
    solid_cells(s, P, solids, at)
    if P.axisymmetric and P.xyz[:, 0].min() < -1e-9 * (np.ptp(P.xyz) or 1.0):
        raise ApdlError("an axisymmetric model must lie at X >= 0")
    if P.axisymmetric and (P.acel[0] or P.acel[2]):
        raise ApdlError("an axisymmetric model can be accelerated along its axis (ACEL,,Y) only")
    active = np.zeros(6 * len(ids), bool)
    for i, e in elems.items():
        axes = [AXES.index(x) for x in db.etype(e.type).dofs() if x in AXES]
        for n in element_shape(s, i)[1]:
            if n:
                active[[6 * at[n] + ax for ax in axes]] = True
    P.active = active
    _loads(s, P, at)
    if P.analysis == 0:
        solid_pressure(s, P, at)
    line = {i: e for i, e in elems.items() if family[i] in frame.FRAME}
    if line:
        frame.build(s, P, line, at)
    _sheets(s, P, {i: e for i, e in elems.items() if family[i] in ("shell", "axishell")}, at)
    if P.analysis and not any(np.any(m) for m in P.masses.values()) and not any(m.m for m in P.members) \
            and not any(constant(g.mat, "DENS", 0.0) for g in P.groups) and not any(np.any(q.rho) for q in P.sheets):
        raise ApdlError("a modal analysis needs mass: DENS of the materials, or MASS21")
    _relate(s, P, at)
    return P


def _loads(s, P, at):
    from .solve import nodal_value
    lost = []
    known = {}
    for n, d in s.db.d.items():
        for lab, v in d.items() if n in at else ():
            if lab in AXES and P.active[6 * at[n] + AXES.index(lab)]:
                value = nodal_value(s, v, n)
                known[6 * at[n] + AXES.index(lab)] = 0.0 if P.analysis else value
                P.fixed.setdefault(at[n], {})[AXES.index(lab)] = value
            elif lab not in AXES:
                raise ApdlError(f"D,{n},{lab}: the elements have no such degree of freedom")
    P.relations = Relations(known)
    for n, f in s.db.f.items() if P.analysis == 0 else ():
        v = np.zeros(6)
        for lab, x in f.items():
            ax = "XYZ".index(lab[1]) + 3 * (lab[0] == "M") if len(lab) == 2 and lab[1] in "XYZ" else -1
            x = nodal_value(s, x, n)
            if ax < 0 or n not in at or not P.active[6 * at[n] + ax]:
                lost += [f"F,{n},{lab}"] if x else []
            else:
                v[ax] += x
        if np.any(v):
            push(P, at[n], turn(P, at[n], v))
    if lost:
        raise ApdlError(f"{lost[0]}{f' and {len(lost) - 1} more' if len(lost) > 1 else ''}: no element takes this load")


def push(P, k: int, v):
    """Adds a force, or a force and a moment, in global axes."""
    P.force[k] = P.force.get(k, np.zeros(6))
    P.force[k][:len(v)] += v


def turn(P, k: int, v):
    """From the axes of a node to global ones."""
    R = P.turned.get(k)
    return v if R is None else np.concatenate([R @ v[:3], R @ v[3:]])


def to_nodal(P, v: np.ndarray) -> np.ndarray:
    v = v.copy()
    for k, R in P.turned.items():
        v[k] = np.concatenate([R.T @ v[k, :3], R.T @ v[k, 3:]])
    return v


def to_global(P, v: np.ndarray) -> np.ndarray:
    v = v.copy()
    for k, R in P.turned.items():
        v[k] = np.concatenate([R @ v[k, :3], R @ v[k, 3:]])
    return v


def _sheets(s, P, elems, at):
    db = s.db
    by: dict = {}
    warm = warmth.strained(s, elems) if P.loaded else set()
    for i, e in elems.items():
        t = db.etype(e.type)
        round_ = t.spec.family == "axishell"
        if t.k(1) or round_ and (t.k(2) or t.name == "SHELL51" and any(t.keyopt.values())):
            raise Unsupported(f"{t.name} with KEYOPT(1) or KEYOPT(2) is not translated yet")
        code, nodes = element_shape(s, i)
        if 0 in nodes:
            raise Unsupported(f"element {i} ({t.name}) without some of its midside nodes is not translated yet")
        E, nu, rho = shell._material(s, e, i)
        tk, loc = shell.thickness(s, e, t, offset=True)
        n = len(fe.REFERENCE[fe.LINEAR[code]])
        h = np.array([fe.shape(fe.LINEAR[code], p)[0] @ tk[:n] for p in fe.REFERENCE[code]])
        more = list(db.reals.get(e.real) or []) + [0.0] * 24
        add = more[19] if t.name == "SHELL63" else more[5] if t.name in ("SHELL181", "SHELL281") else 0.0
        free = free_strain(db.mats[e.mat], warmth.in_shell(s, i, nodes, code), db.tref)[:, :, 0] if e.mat in warm else np.zeros((len(nodes), 2))
        by.setdefault((round_, code), []).append((i, [at[k] for k in nodes], E, nu, rho + add / h.mean(), h, loc, free))
    P.sheets = []
    for (round_, code), rows in by.items():
        i, nodes, E, nu, rho, h, loc, free = (list(c) for c in zip(*rows))
        q = Sheet(round_, code, i, np.array(nodes), *(np.array(v, float) for v in (E, nu, rho, h, loc)), free=np.array(free))
        try:
            q.parts = (matrices.cone if round_ else matrices.shell)(code, P.xyz[q.nodes], q.h, q.E, q.nu, q.offset)
        except (ValueError, np.linalg.LinAlgError) as exc:
            k = exc.args[0] if exc.args and isinstance(exc.args[0], int) else 0
            raise ApdlError(f"element {i[k]} is turned inside out or badly distorted") from None
        P.sheets.append(q)
    where = {i: (q, k) for q in P.sheets for k, i in enumerate(q.elems)}
    for (i, face), loads in db.sfe.items() if P.analysis == 0 else ():
        for lab, v in loads.items() if i in where else ():
            if lab != "PRES":
                raise Unsupported(f"surface load {lab} on a shell is not translated yet")
            _press(s, P, *where[i], i, face, v[0], at)


def _press(s, P, q: Sheet, k: int, i: int, face: int, value, at):
    from .solve import nodal_value
    f = element_faces(s, i)[face - 1]
    p = {at[n]: value[n] if isinstance(value, dict) else nodal_value(s, value, n) for n in f}
    x = P.xyz[q.nodes[k]]
    if face > 2 and not q.axisymmetric:                                       # a force per length on a side, into the element
        side = [at[n] for n in f]
        y = P.xyz[side]
        for xi, w in fe.points(201 + len(side) - 1, True):
            N, dn = fe.shape(201 + len(side) - 1, xi)
            t = dn[:, 0] @ y
            inside = x.mean(axis=0) - N @ y
            inside = inside - (inside @ t) / (t @ t) * t
            inside /= np.linalg.norm(inside)
            load = N @ np.array([p[m] for m in side]) * np.linalg.norm(t) * w
            for m, share in zip(side, N):
                push(P, m, share * load * inside)
        return
    pv = np.array([p[m] for m in q.nodes[k]])
    sign = 1 if (face == 1) != q.axisymmetric else -1                          # face 1 of SHELL208 is on the side its normal points to
    for xi, w in fe.points(q.code, True):
        N, dn = fe.shape(q.code, xi)
        if q.axisymmetric:
            t = dn[:, 0] @ x
            normal = np.array([-t[1], t[0], 0.0]) * 2 * np.pi * (N @ x[:, 0])
        else:
            normal = np.cross(dn[:, 0] @ x, dn[:, 1] @ x)
        for m, share in zip(q.nodes[k], N):
            push(P, m, share * (N @ pv) * w * normal * sign)


def _relate(s, P, at):
    """CP and CE."""
    lost = 0
    for num, (lab, nodes) in sorted(s.db.cp.items()):
        ax = AXES.index(lab) if lab in AXES else -1
        d = [6 * at[n] + ax for n in nodes if n in at and ax >= 0 and P.active[6 * at[n] + ax]]
        for other in d[1:]:
            P.relations.add([(other, 1.0), (d[0], -1.0)], 0.0, f"the coupled set {num} ({lab})")
    for num, q in sorted(s.db.ce.items()):
        terms, missing = [], []
        for (n, lab), c in q["terms"].items():
            if n in at and lab in AXES and P.active[6 * at[n] + AXES.index(lab)]:
                terms.append((6 * at[n] + AXES.index(lab), c))
            elif c:
                missing.append((n, lab))
        first = next(iter(q["terms"]), None)
        if not terms or missing and first in missing:                         # the displacement it is to give does not exist
            lost += 1
            continue
        if missing:
            n, lab = missing[0]
            raise ApdlError(f"constraint equation {num} uses {lab} of node {n}, which no element there has: attach an element that has it "
                            "(a MASS21 without mass will do)")
        P.relations.add(terms, 0.0 if P.analysis else q["const"], f"constraint equation {num}")
    if lost:
        s.warn(f"{lost} constraint equation(s) give a displacement that no element at the node has; they have no effect")


# ------------------------------------------------------------------------------------------------ matrices of the whole model
def _solid_groups(P):
    """(cells, code, arguments of matrices.solid, densities) of the solids that go together."""
    from .solve import constant, stiffness
    by: dict = {}
    for k, c in enumerate(P.cells):
        by.setdefault((P.groups[c.group].thickness, c.code, c.elem in P.enriched), []).append(k)
    el = [stiffness(g) for g in P.groups]
    rho = [constant(g.mat, "DENS", 0.0) or 0.0 for g in P.groups]
    for (thick, code, extra), which in by.items():
        cells = [P.cells[k] for k in which]
        free = np.array([P.free.get(k, np.zeros((len(P.cells[k].nodes), 6))) for k in which]) if any(k in P.free for k in which) else None
        yield (cells, code, (np.array([el[c.group] for c in cells]), P.dim, P.axisymmetric, thick, extra, free),
               np.array([rho[c.group] for c in cells]))


def assemble(P) -> list[Block]:
    """All element matrices in global axes, and the loads as nodal forces (P.load)."""
    load = np.zeros((len(P.xyz), 6))
    for k, v in P.force.items():
        load[k, :len(v)] += v
    blocks: list[Block] = []
    P.solids = []
    for cells, code, how, rho in _solid_groups(P):
        nodes = np.array([c.nodes for c in cells])
        try:
            K, M, B, f, left = matrices.solid(code, P.xyz[nodes], *how)
        except ValueError as exc:
            raise ApdlError(f"element {cells[exc.args[0]].elem} is turned inside out or badly distorted") from None
        d = P.dim
        blocks.append(Block((6 * nodes[:, :, None] + np.arange(d)).reshape(len(nodes), -1), K, M * rho[:, None, None], f=f))
        P.solids.append((cells, nodes, code, how, B, left))
        if np.any(rho) and np.any(P.acel):
            weight = M.reshape(len(nodes), -1, d, len(nodes[0]), d).sum(axis=3)[:, :, range(d), range(d)] * rho[:, None, None]
            np.subtract.at(load, (nodes[:, :, None], np.arange(d)), weight * P.acel[:d])
    for q in P.sheets:
        dofs = q.dofs()
        blocks.append(Block(dofs, q.parts.K, q.parts.M * q.rho[:, None, None],
                            f=np.einsum("einz,enz->ei", q.parts.warm, q.free) if np.any(q.free) else None))
        if np.any(P.acel):
            np.subtract.at(load.reshape(-1), dofs, np.einsum("eik,k,e->ei", q.parts.push, P.acel, q.rho))
    dofs, K, M = [], [], []
    for m in P.members:
        ends = [6 * k + j for k in m.ends for j in range(6)]
        b, c = m.modes()
        T = frame.turn12(m.axes) @ m.arms()
        bt = b @ T
        dofs.append(ends)
        K.append(bt.T @ (bt * c[:, None]))
        M.append(T.T @ matrices.member_mass(m) @ T)
        f = m.arms().T @ frame.turn12(m.R).T @ m.loads()
        load[m.ends[0]] += f[:6]
        load[m.ends[1]] += f[6:]
    if dofs:
        blocks.append(Block(np.array(dofs), np.array(K), np.array(M)))
    links = [m for m in P.members if m.link]
    if links:
        x = np.array([m.R[0] for m in links])
        side = (np.eye(3) - np.einsum("ei,ej->eij", x, x)) * np.array([SIDEWAYS * m.E * m.A / m.L for m in links])[:, None, None]
        blocks.append(Block(np.array([[6 * k + j for k in m.ends for j in range(3)] for m in links]), np.block([[side, -side], [-side, side]]), held=True))
    one = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for i, j, v, k, _e, nodal in P.pairs:
        T = np.zeros((12, 12))
        for a, n in enumerate((i, j)):                                       # a spring along the axes of its nodes
            R = P.turned.get(n)
            w = v if R is None or not nodal else np.concatenate([R @ v[:3], R @ v[3:]])
            T[a, 6 * a:6 * a + 6] = w
        blocks.append(Block(np.array([[6 * n + a for n in (i, j) for a in range(6)]]), k * (T[:2].T @ one @ T[:2])[None]))
    for k, v in P.masses.items():
        blocks.append(Block(np.array([[6 * k + a for a in range(6)]]), np.zeros((1, 6, 6)), np.diag(v)[None]))
    P.load = load
    return blocks


def _nodal(P, b: Block) -> Block:
    """The matrices in the axes of the nodes."""
    if not P.turned:
        return b
    K, M = b.K, b.M
    node, axis = b.dofs // 6, b.dofs % 6
    turned = np.isin(node, list(P.turned))
    for e in np.flatnonzero(turned.any(axis=1)):
        T = np.eye(K.shape[1])
        for n in set(node[e][turned[e]]):
            R = np.kron(np.eye(2), P.turned[n])
            on = np.flatnonzero(node[e] == n)
            T[np.ix_(on, on)] = R[np.ix_(axis[e][on], axis[e][on])]
        if K is b.K:
            K, M = b.K.copy(), None if b.M is None else b.M.copy()
        K[e] = T.T @ K[e] @ T
        if M is not None:
            M[e] = T.T @ M[e] @ T
    return Block(b.dofs, K, M, b.held, b.f)


# ------------------------------------------------------------------------------------------------ to the module and back
def write(P, path: str, ask: int):
    """The assembly file of ElementAssembly.F90."""
    P.blocks = assemble(P)
    blocks = [_nodal(P, b) for b in P.blocks]
    n = 6 * len(P.xyz)
    own = np.zeros(n)
    for b in P.blocks:
        if b.f is not None:
            np.add.at(own, b.dofs, b.f)
    load = to_nodal(P, P.load + own.reshape(-1, 6)).reshape(-1)
    diag = np.zeros(n)
    for b in blocks:
        np.add.at(diag, b.dofs, np.abs(np.einsum("eii->ei", b.K)))
    related = {d for p, (f, _h, _c) in P.relations.rows.items() for d in (p, *f)}
    loose = [d for d in np.flatnonzero(P.active & (diag == 0)) if d not in related and d not in P.relations.known]
    lost = [d for d in loose if load[d]]
    if lost:
        raise ApdlError(f"node {P.ids[lost[0] // 6]} is loaded along {AXES[lost[0] % 6]}, where nothing gives it stiffness")
    active = P.active.copy()
    active[loose] = False                                                    # MASS21 turning on a solid: nothing resists it
    ptr, col, coef, const, P.unknown = P.relations.map(active)
    P.map = ptr, col, coef
    with open(path, "wb") as f:
        np.array([20261224, n, len(P.unknown), len(col), len(blocks), P.modes if P.analysis else 0, ask, 0], np.int32).tofile(f)
        (ptr + 1).astype(np.int32).tofile(f)
        (col + 1).astype(np.int32).tofile(f)
        for a in (coef, const, load):
            a.astype(float).tofile(f)
        for b in blocks:
            mass = P.analysis and b.M is not None
            np.array([*b.dofs.shape, int(bool(mass)), 0], np.int32).tofile(f)
            (b.dofs + 1).astype(np.int32).tofile(f)
            b.K.astype(float).tofile(f)
            if mass:
                b.M.astype(float).tofile(f)


def read(P, path: str) -> dict:
    with open(path, "rb") as f:
        kind, count = np.fromfile(f, np.int32, 2)
        v = np.fromfile(f, float)
    n = 6 * len(P.xyz)
    if kind == 1:
        if not np.all(np.isfinite(v)):
            raise ApdlError("the model cannot be solved: a part of it can move freely")
        return {"u": to_global(P, v.reshape(-1, 6))}
    v = v.reshape(count, n + 1)
    v = v[np.argsort(v[:, 0])][:P.modes]
    if not len(v) or not np.all(np.isfinite(v)):
        raise ApdlError("the model has no mode of vibration that could be found")
    modes = []
    for row in v:
        u = to_global(P, row[1:].reshape(-1, 6))
        flat = u.reshape(-1)
        m = sum(float(np.einsum("ei,eij,ej->", flat[b.dofs], b.M, flat[b.dofs])) for b in P.blocks if b.M is not None)
        modes.append(u / np.sqrt(m) if m > 0 else u)                         # as APDL scales them: unit modal mass
    return {"freqs": [float(np.sqrt(max(x, 0.0)) / (2 * np.pi)) for x in v[:, 0]], "modes": modes}


def recover(P, u: np.ndarray):
    """Stresses, reactions and loads in the axes of the nodes, how well everything is in balance, and results per element."""
    n, flat = len(P.xyz), u.reshape(-1)
    inner, size = np.zeros(6 * n), np.zeros(6 * n)
    for b in P.blocks:
        if not b.held:
            f = np.einsum("eij,ej->ei", b.K, flat[b.dofs])
            np.add.at(size, b.dofs, np.abs(f))
            np.add.at(inner, b.dofs, f if b.f is None else f - b.f)
    size = size + np.abs(P.load.reshape(-1))
    rest = to_nodal(P, (inner - P.load.reshape(-1)).reshape(n, 6)).reshape(-1)
    react = rest - P.relations.forces(rest)
    known = np.array(sorted(P.relations.known), int)
    keep = np.zeros(6 * n, bool)
    keep[known] = True
    react[~keep] = 0.0
    ptr, col, coef = P.map
    row = np.repeat(np.arange(6 * n), np.diff(ptr))
    left, scale = np.zeros(len(P.unknown)), np.zeros(len(P.unknown))
    np.add.at(left, col, coef * rest[row])
    np.add.at(scale, col, np.abs(coef) * size[row])
    imb = 0.0
    turning = P.unknown % 6 > 2
    for part in (~turning, turning):
        if part.any() and np.abs(left[part]).max() > 0:
            floor = 1e-9 * size.max() * (np.ptp(P.xyz, axis=0).max() if part is turning else 1.0)
            imb = max(imb, float(np.abs(left[part]).max() / max(scale[part].max(), floor, 1e-300)))

    table: dict = {}
    layers = ("BOT", "MID", "TOP") if P.sheets else ("TOP",)
    total, count = np.zeros((len(layers), n, 6)), np.zeros(n)
    for cells, nodes, code, (el, d, axi, thick, _x, free), B, left in P.solids:
        if B is None:
            sig, _f = fe.element_results(code, P.xyz[nodes], u[nodes][:, :, :d], el, axi, thick, free)
        else:
            eps = np.einsum("epkj,ej->epk", B, u[nodes][:, :, :d].reshape(len(nodes), -1))
            sig = np.einsum("npk,epk,ekl->enl", _spread(code), eps if left is None else eps + left, el, optimize=True)
        for c, v in zip(cells, sig):
            corners = 5 if c.elem in P.pyramids else fe.CORNERS[code]
            table[c.elem] = {"S": v[:corners]}
        np.add.at(total, (slice(None), nodes), sig)
        np.add.at(count, nodes, 1)
    for q in P.sheets:
        own, layer = _sheet_results(q, flat)
        fit = _spread_sheet(q)
        v = np.einsum("np,epkc->kenc", fit, layer)
        np.add.at(total, (slice(None), q.nodes), v)
        np.add.at(count, q.nodes, 1)
        for k, i in enumerate(q.elems):
            table[i] = {"SMISC": {j + 1: float(x) for j, x in enumerate(own[k])}, "S": dict(zip(layers, v[:, k]))}
    for m in P.members:
        frame.member_results(m, u, table)
    for i, j, v, k, e, nodal in P.pairs:
        a, b = (turn(P, n, v) if nodal else v for n in (i, j))
        table[e] = {"SMISC": {1: float(k * (b @ u[j] - a @ u[i]))}}
    stress = None
    if P.solids or P.sheets:
        total /= np.maximum(count, 1)[:, None]
        stress = dict(zip(layers, total)) if P.sheets else total[0]
    return stress, react.reshape(n, 6), to_nodal(P, P.load), imb, table


def _spread(code):
    """From the strains at the points of the full rule to those at the nodes, for elements with extra shapes: (node, point, 1)."""
    at = np.array([fe.shape(fe.LINEAR[code], p)[0] for p, _w in fe.points(code, True)])
    ref = np.array([fe.shape(fe.LINEAR[code], p)[0] for p in fe.REFERENCE[code]])
    return np.repeat((ref @ np.linalg.pinv(at))[:, :, None], 6, axis=2)


def _spread_sheet(q: Sheet):
    if q.axisymmetric:
        at = np.array([[1.0, p[0]] for p in q.parts.at])
        ref = np.array([[1.0, p[0]] for p in fe.REFERENCE[q.code]])
        return ref @ np.linalg.pinv(at) if len(at) > 1 else np.ones((len(ref), 1))
    lin = fe.LINEAR[q.code]
    at = np.array([fe.shape(lin, p)[0] for p in q.parts.at])
    return np.array([fe.shape(lin, p)[0] for p in fe.REFERENCE[q.code]]) @ np.linalg.pinv(at)


def _sheet_results(q: Sheet, flat):
    """Forces and moments per length (e, 8) in the element's axes, and stresses (e, points, layer, 6) in global ones."""
    g = np.einsum("epkm,em->epk", q.parts.B, flat[q.dofs()])
    two = q.axisymmetric                                                      # no shear in the surface
    N = np.array([fe.shape(q.code, p)[0] for p in q.parts.at])
    hot = np.einsum("pn,enz->epz", N, q.free)                                 # thermal strain at the bottom and the top
    g[:, :, :2 if two else 3] += np.einsum("epknz,enz->epk", q.parts.give, q.free)
    if two:
        g = np.stack([g[:, :, 0], g[:, :, 1], 0 * g[:, :, 0], g[:, :, 2], g[:, :, 3], 0 * g[:, :, 0], g[:, :, 4], 0 * g[:, :, 0]], axis=2)
    c = q.E / (1 - q.nu ** 2)

    def plane(e):
        nu = q.nu[:, None]
        return np.stack([e[..., 0] + nu * e[..., 1], e[..., 1] + nu * e[..., 0], (1 - nu) / 2 * e[..., 2]], axis=2) * c[:, None, None]
    h = q.parts.h[:, :, None]
    both = np.array([1.0, 1.0, 0.0])
    mean, slope = hot.mean(axis=2)[:, :, None] * both, ((hot[:, :, 1] - hot[:, :, 0]) / q.parts.h)[:, :, None] * both
    g = np.concatenate([g[:, :, :3] - mean, g[:, :, 3:6] - slope, g[:, :, 6:]], axis=2)
    own = np.concatenate([plane(g[:, :, :3]) * h, plane(g[:, :, 3:6]) * h ** 3 / 12, g[:, :, 6:] * h], axis=2).mean(axis=1)
    layers = []
    for side in (-0.5, 0.0, 0.5):
        s = plane(g[:, :, :3] + side * h * g[:, :, 3:6])
        t = np.zeros(s.shape[:2] + (3, 3))
        t[..., 0, 0], t[..., 1, 1] = s[..., 0], s[..., 1]
        t[..., 0, 1] = t[..., 1, 0] = s[..., 2]
        w = np.einsum("epji,epjk,epkl->epil", q.parts.frame, t, q.parts.frame, optimize=True)
        layers.append(np.stack([w[..., 0, 0], w[..., 1, 1], w[..., 2, 2], w[..., 0, 1], w[..., 1, 2], w[..., 0, 2]], axis=2))
    return own, np.stack(layers, axis=2)


def write_case(P, folder: str, module: str, ask: int):
    from ..elmer import write_case as save
    from ..elmer_mesh import ElmerMesh
    os.makedirs(folder, exist_ok=True)
    for name in ("assembly.bin", "solution.bin"):
        if os.path.exists(os.path.join(folder, name)):
            os.remove(os.path.join(folder, name))
    write(P, os.path.join(folder, "assembly.bin"), ask)
    mesh = ElmerMesh()                                                       # Elmer wants one; the model is in the assembly file
    mesh.nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mesh.bulk.append((1, 202, np.array([[1, 2]])))
    text = "\n".join([f"! {P.title}", "! the elements and constraints are in assembly.bin, written by Elmer Studio, because", f"! {P.why}",
                      "Header", '  Mesh DB "." "mesh"', "End", "Simulation", "  Coordinate System = Cartesian 1D",
                      "  Simulation Type = Steady State", "  Steady State Max Iterations = 1", "  Max Output Level = 5", "End", "",
                      "Body 1", "  Target Bodies(1) = 1", "  Equation = 1", "End", "", "Equation 1", "  Active Solvers(1) = 1", "End", "",
                      "Solver 1", '  Equation = "Element Assembly"', f'  Procedure = "{module}" "ElementAssemblySolver"',
                      "  Variable = -nooutput Unused", '  Assembly File = "assembly.bin"', '  Result File = "solution.bin"',
                      "  Linear System Solver = Direct", "  Linear System Direct Method = Umfpack", "End", ""])
    save(folder, mesh, text)

