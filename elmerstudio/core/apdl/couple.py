"""Coupled displacements (CP) and constraint equations (CE), and the commands that make them: CERIG, CPINTF, CEINTF, RBE3 ..."""
from __future__ import annotations

import numpy as np

from . import fe
from .commands import command
from .elements import DOF_LABELS
from .solu import ROT, U, node_dofs
from .topology import element_shape
from .values import ApdlError, Unsupported


def _all_dofs(s) -> set:
    """The degrees of freedom of the element types, and of superelements."""
    return {x for t in s.db.types.values() for x in t.dofs()} | {(U + ROT)[k] for e in s.db.elems.values() if e.sub is not None for k in e.sub.axis}


def _model_dofs(s) -> tuple[str, ...]:
    """The degrees of freedom of the defined element types."""
    have = _all_dofs(s)
    if s.db.dofsel is not None:
        have &= set(s.db.dofsel)
    return tuple(x for x in DOF_LABELS if x in have)


def _number(s, a, i: int, table: dict, default: str) -> int:
    """n, HIGH (the highest number in use) or NEXT."""
    top = max(table, default=0)
    if a.blank(i) or not a.is_num(i):
        how = a.label(i, "HIGH", "NEXT", default=default)
        return top + 1 if how == "NEXT" else top or 1
    return a.int(i)


def _label(name, lab):
    if lab not in DOF_LABELS:
        raise ApdlError(f"{name}: '{lab}' is not a degree of freedom")
    return lab


# ------------------------------------------------------------------------------------------------ coupled sets
def _couple(s, n: int, lab: str, nodes: list[int]):
    """Adds nodes to a set, or takes the negative ones out of it."""
    old = s.db.cp.get(n, (lab, []))
    have = dict.fromkeys(old[1])
    for k in nodes:
        if k < 0:
            have.pop(-k, None)
        elif k:
            have[k] = None
    s.db.cp[n] = (lab or old[0], list(have))


@command("CP")
def _cp(s, a):
    db = s.db
    lab = a.label(2, default="")
    nodes = []
    for i in range(3, 20):
        if not a.blank(i):
            nodes += db.pick(a, i, "NODE")
    if lab == "ALL":
        n = _number(s, a, 1, db.cp, "NEXT")
        for x in _model_dofs(s):
            while n in db.cp:
                n += 1
            _couple(s, n, x, nodes)
        return
    n = _number(s, a, 1, db.cp, "HIGH")
    lab = lab or db.cp.get(n, ("",))[0]
    _couple(s, n, _label("CP", lab), nodes)


@command("CPNGEN")
def _cpngen(s, a):
    n = _number(s, a, 1, s.db.cp, "HIGH")
    lab = a.label(2, default="") or s.db.cp.get(n, ("",))[0]
    nodes = s.db.span(a, 3, "NODE")
    if a.is_num(3) and a.num(3) < 0:
        nodes = [-k for k in range(-a.int(3), abs(a.int(4, -a.int(3))) + 1, max(1, abs(a.int(5, 1))))]
    _couple(s, n, _label("CPNGEN", lab), nodes)


@command("CPLGEN")
def _cplgen(s, a):
    n = a.int(1, 0)
    if n not in s.db.cp:
        raise ApdlError(f"CPLGEN: coupled set {n} does not exist")
    labs = [a.label(i) for i in range(2, 7) if not a.blank(i)]
    for lab in _model_dofs(s) if labs == ["ALL"] else labs:
        s.db.cp[max(s.db.cp) + 1] = (_label("CPLGEN", lab), list(s.db.cp[n][1]))


def _sets(a, table: dict, i: int) -> list[int]:
    """NSET1, NSET2, NINC: a negative first number means the last sets."""
    if a.raw(i).upper() == "ALL" or a.blank(i):
        return sorted(table)
    n1 = a.int(i)
    if n1 < 0:
        return sorted(table)[n1:]
    return [n for n in range(n1, a.int(i + 1, n1) + 1, max(1, abs(a.int(i + 2, 1)))) if n in table]


def _moved(s, nodes, d: int, name: str) -> list[int]:
    out = [n + d for n in nodes]
    for n in out:
        if n not in s.db.nodes:
            raise ApdlError(f"{name}: node {n} does not exist")
    return out


@command("CPSGEN", "CESGEN")
def _gen(s, a):
    table = s.db.cp if a.name == "CPSGEN" else s.db.ce
    for i in _sets(a, table, 3):
        for k in range(1, a.int(1, 1)):
            top = max(table) + 1
            d = k * a.int(2, 1)
            if a.name == "CPSGEN":
                table[top] = (table[i][0], _moved(s, table[i][1], d, "CPSGEN"))
            else:
                q = table[i]
                _moved(s, [n for n, _l in q["terms"]], d, "CESGEN")
                table[top] = {"const": q["const"], "terms": {(n + d, lab): c for (n, lab), c in q["terms"].items()}}


@command("CPDELE", "CEDELE")
def _delete(s, a):
    table = s.db.cp if a.name == "CPDELE" else s.db.ce
    test = {"ANY": any, "ALL": all}[a.label(4, "ANY", "ALL", default="ANY")]
    for i in _sets(a, table, 1):
        nodes = table[i][1] if a.name == "CPDELE" else [n for n, _l in table[i]["terms"]]
        if test(n in s.db.sel["NODE"] for n in nodes) or not nodes:
            del table[i]


@command("CPLIST")
def _cplist(s, a):
    test = {"ANY": any, "ALL": all}[a.label(4, "ANY", "ALL", default="ANY")]
    for i in _sets(a, s.db.cp, 1):
        lab, nodes = s.db.cp[i]
        if test(n in s.db.sel["NODE"] for n in nodes):
            s.out(f" COUPLED SET={i:6d}  DOF={lab:4s}  {len(nodes)} NODES= " + " ".join(map(str, nodes)))


@command("CPINTF")
def _cpintf(s, a):
    """Couples the coincident nodes of the selected set, the lowest number of each place to every other one."""
    tol = a.num(2, 1e-4, True)
    lab = a.label(1, default="ALL")
    dofs = node_dofs(s)
    labs = _model_dofs(s) if lab == "ALL" else (_label("CPINTF", lab),)
    made = 0
    for group in coincident(s, s.db.selected("NODE"), tol):
        for n in group[1:]:
            same = [s.db.nodes[k].rot if s.db.nodes[k].rot is not None else np.eye(3) for k in (group[0], n)]
            if not np.allclose(*same, atol=max(tol, 1e-9)):
                continue
            for x in labs:
                if all(x in dofs.get(k, ()) for k in (group[0], n)):
                    s.db.cp[max(s.db.cp, default=0) + 1] = (x, [group[0], n])
                    made += 1
    s.out(f" {made} coupled sets generated")


def coincident(s, nodes: list[int], tol: float) -> list[list[int]]:
    """Groups of two or more nodes at one place, each in ascending order."""
    if not nodes:
        return []
    p = np.array([s.db.nodes[n].xyz for n in nodes])
    cell = np.floor(p / tol).astype(np.int64)
    grid: dict = {}
    first: dict[int, list] = {}
    for k, n in enumerate(nodes):
        hit = None
        for d in np.ndindex(3, 3, 3):
            for j in grid.get(tuple(cell[k] + d - 1), ()):
                if np.abs(p[k] - p[j]).max() <= tol and (hit is None or j < hit):
                    hit = j
        if hit is None:
            grid.setdefault(tuple(cell[k]), []).append(k)
            first[k] = [n]
        else:
            first[hit].append(n)
    return [g for g in first.values() if len(g) > 1]


# ------------------------------------------------------------------------------------------------ constraint equations
def equation(s, terms: list[tuple[int, str, float]], const: float = 0.0) -> int:
    """A new equation; its first term is the displacement that is eliminated."""
    n = max(s.db.ce, default=0) + 1
    out: dict = {}
    for node, lab, c in terms:
        out[node, lab] = out.get((node, lab), 0.0) + c
    s.db.ce[n] = {"const": const, "terms": out}
    return n


@command("CE")
def _ce(s, a):
    n = _number(s, a, 1, s.db.ce, "HIGH")
    q = s.db.ce.setdefault(n, {"const": 0.0, "terms": {}})
    if not a.blank(2) or all(a.blank(i) for i in (3, 6, 9)):
        q["const"] = a.num(2, 0.0)
    for i in (3, 6, 9):
        if a.blank(i):
            continue
        node, lab, c = a.int(i), _label("CE", a.label(i + 1)), a.num(i + 2, 0.0)
        if abs(node) not in s.db.nodes:
            raise ApdlError(f"CE: node {abs(node)} does not exist")
        if node < 0:
            q["terms"].pop((-node, lab), None)
        elif c:
            q["terms"][node, lab] = c


@command("CECMOD")
def _cecmod(s, a):
    n = a.int(1)
    if n not in s.db.ce:
        raise ApdlError(f"CECMOD: constraint equation {n} does not exist")
    s.db.ce[n]["const"] = a.num(2, 0.0)


@command("CELIST")
def _celist(s, a):
    how = a.label(4, "ANY", "ALL", "INTE", "CONV", default="ANY")
    if how in ("INTE", "CONV"):
        raise Unsupported(f"CELIST with {how} is not supported yet")
    for i in _sets(a, s.db.ce, 1):
        q = s.db.ce[i]
        if {"ANY": any, "ALL": all}[how](n in s.db.sel["NODE"] for n, _l in q["terms"]):
            s.out(f" CONSTRAINT EQUATION NUMBER {i:6d}  CONSTANT TERM = {q['const']:14.6g}")
            for (n, lab), c in q["terms"].items():
                s.out(f"   NODE={n:8d}  DIRECTION= {lab:4s}  COEFFICIENT= {c:14.6g}")


def _axes(s, n: int) -> np.ndarray:
    r = s.db.nodes[n].rot
    return np.eye(3) if r is None else r


def _in_axes(s, n: int, group, v) -> list[tuple[int, str, float]]:
    """v . (displacement or rotation of node n), in the axes of the node."""
    return [(n, lab, float(c)) for lab, c in zip(group, _axes(s, n).T @ v)]


def _flat(s) -> bool:
    """A 2D model: UX, UY and ROTZ at most."""
    have = _all_dofs(s)
    return bool(have) and "UZ" not in have


@command("CERIG")
def _cerig(s, a):
    """The slaves move with the master as one rigid body, for small rotations."""
    db = s.db
    master = a.int(1)
    x0 = db.node_xyz(master)
    flat = _flat(s)
    every = ("UX", "UY", "ROTZ") if flat else U + ROT
    lab = a.label(3, default="ALL")
    labs = {"ALL": every, "UXYZ": [x for x in every if x in U], "RXYZ": [x for x in every if x in ROT]}.get(lab)
    if labs is None:
        labs = [lab] + [a.label(i) for i in range(4, 8) if not a.blank(i)]
        for x in labs:
            if x not in every:
                raise ApdlError(f"CERIG: '{x}' is not a displacement of this model")
    dofs = node_dofs(s)
    made = 0
    for n in db.pick(a, 2, "NODE"):
        if n == master:
            continue
        r = db.node_xyz(n) - x0
        have = dofs.get(n, every)
        for x in labs:
            if x not in have:
                continue
            e = _axes(s, n)[:, "XYZ".index(x[-1])]
            if x in U:                                                       # e.u_n = e.(u_0 + theta x r)
                terms = [(n, x, 1.0)] + _in_axes(s, master, U, -e) + _in_axes(s, master, ROT, -np.cross(r, e))
            else:
                terms = [(n, x, 1.0)] + _in_axes(s, master, ROT, -e)
            size = max(1.0, np.abs(r).max())
            equation(s, [t for t in terms if abs(t[2]) > 1e-14 * size and (not flat or t[1] in every)])
            made += 1
    s.out(f" {made} constraint equations generated")


@command("RBE3")
def _rbe3(s, a):
    """The master follows the weighted mean of the slaves, and a load on it is spread over them."""
    db = s.db
    master = a.int(1)
    flat = _flat(s)
    every = ("UX", "UY", "ROTZ") if flat else U + ROT
    labs = {"ALL": every, "UXYZ": [x for x in every if x in U], "RXYZ": [x for x in every if x in ROT]}.get(a.label(2, default="ALL"), [a.label(2)])
    for x in labs:
        if x not in every:
            raise ApdlError(f"RBE3: '{x}' is not a displacement of this model")
    if a.raw(3).upper() == "ALL" or a.label(3, default="") in db.comps:
        slaves = [n for n in db.pick(a, 3, "NODE") if n != master]
    else:
        slaves = [int(v) for v in _array(s, a, 3) if v]
    w = np.ones(len(slaves)) if a.blank(4) else np.array(_array(s, a, 4), float)[:len(slaves)]
    if len(w) < len(slaves) or not slaves:
        raise ApdlError("RBE3 needs as many weights as slaves")
    A, G = np.zeros((6, 6)), []
    for n, v in zip(slaves, w):
        r = db.node_xyz(n) - db.node_xyz(master)
        g = np.hstack([np.eye(3), [[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]]])
        A += v * g.T @ g
        G.append(v * g)
    use = [0, 1, 5] if flat else list(range(6))
    size = np.sqrt(np.maximum(np.diag(A), 1e-300))[use]
    B = A[np.ix_(use, use)] / np.outer(size, size)
    if np.linalg.eigvalsh(B)[0] < 1e-10:
        s.warn("RBE3: the slaves lie on one line, so they do not define all rotations of the master; the command is ignored, as in APDL")
        return
    back = np.zeros((6, 6))
    back[np.ix_(use, use)] = np.linalg.inv(B) / np.outer(size, size)
    R = np.kron(np.eye(2), _axes(s, master))
    for x in labs:
        row = R[:, (U + ROT).index(x)] @ back
        terms = [(master, x, 1.0)]
        for n, g in zip(slaves, G):
            terms += [t for t in _in_axes(s, n, U, -(g @ row)) if t[2] and (not flat or t[1] != "UZ")]
        equation(s, terms)


def _array(s, a, i: int) -> list[float]:
    """The values of an array parameter from its starting index on: LIST(1)."""
    from .values import Array
    name, _p, index = a.raw(i).upper().partition("(")
    v = s.par.vars.get(name.strip().strip("%"))
    if not isinstance(v, Array):
        raise ApdlError(f"{a.name}: '{a.raw(i)}' is not an array parameter")
    start = int(float(index.rstrip(")").split(",")[0] or 1)) if index else 1
    return [float(x) for x in np.asarray(v.data, float).ravel(order="F")[start - 1:]]


@command("CEINTF")
def _ceintf(s, a):
    """Ties the selected nodes to the selected elements, with the shape functions of the elements."""
    db = s.db
    tol = a.num(1, 0.25, True)
    if a.num(8, 0.0):
        raise Unsupported("CEINTF that moves nodes (MoveTol) is not supported yet")
    labs = [a.label(i) for i in range(2, 8) if not a.blank(i)]
    elems = []
    for i in db.selected("ELEM"):
        sp = db.etype(db.elems[i].type).spec
        if sp is not None and sp.shape not in ("line", "point"):
            code, nodes = element_shape(s, i)
            if code not in (605, 613):
                elems.append((code, nodes, np.array([db.nodes[n].xyz for n in nodes])))
    if not elems:
        raise ApdlError("CEINTF: no selected element has an area or a volume")
    box = np.array([[x.min(axis=0), x.max(axis=0)] for _c, _n, x in elems])
    reach = (box[:, 1] - box[:, 0]).max(axis=1) * (tol + 0.01)
    dofs, made, own = node_dofs(s), 0, {n for _c, nodes, _x in elems for n in nodes}
    for n in db.selected("NODE"):
        if n in own:
            continue
        p = db.nodes[n].xyz
        near = np.flatnonzero(np.all((p >= box[:, 0] - reach[:, None]) & (p <= box[:, 1] + reach[:, None]), axis=1))
        best = None
        for k in near:
            code, nodes, x = elems[k]
            xi, off, gap = _locate(code, x, p)
            if xi is not None and off <= tol and gap <= tol * np.ptp(x, axis=0).max() and (best is None or (off, gap) < best[0]):
                best = ((off, gap), k, xi)
        if best is None:
            continue
        code, nodes, x = elems[best[1]]
        N = fe.shape(code, best[2])[0]
        common = set(dofs.get(n, ())).intersection(*(dofs.get(m, ()) for m in nodes))
        for lab in (x_ for x_ in DOF_LABELS if x_ in common and (not labs or labs == ["ALL"] or x_ in labs)):
            if lab in U + ROT:
                group = U if lab in U else ROT
                e = _axes(s, n)[:, "XYZ".index(lab[-1])]
                terms = [t for m, v in zip(nodes, N) if abs(v) > 1e-9 for t in _in_axes(s, m, group, -v * e) if abs(t[2]) > 1e-12]
                terms = [t for t in terms if t[1] in common]
            else:
                terms = [(m, lab, -float(v)) for m, v in zip(nodes, N) if abs(v) > 1e-9]
            equation(s, [(n, lab, 1.0), *terms])
            made += 1
    s.out(f" {made} constraint equations generated")
    if not made:
        s.warn("CEINTF: no selected node lies on a selected element; nothing is tied")


def _locate(code: int, x: np.ndarray, p):
    """The parameters of the point of an element closest to p, how far they are outside the element, and the distance left."""
    d = len(fe.REFERENCE[code][0])
    tri = code in (303, 306, 504, 510, 706, 715)
    xi = np.array([1 / 3, 1 / 3, 0.0][:d]) if code in (303, 306, 706, 715) else np.full(d, 0.25) if tri else np.zeros(d)
    for _ in range(30):
        N, dn = fe.shape(code, xi)
        r, J = p - N @ x, dn.T @ x
        step = np.linalg.lstsq(J.T, r, rcond=None)[0]
        xi = xi + np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-10:
            break
    else:
        return None, np.inf, np.inf
    if code in (303, 306, 504, 510):
        off = max(-xi.min(), xi.sum() - 1, 0.0)
    elif tri:
        off = max(-xi[:2].min(), xi[:2].sum() - 1, abs(xi[2]) - 1, 0.0)
    else:
        off = max(np.abs(xi).max() - 1, 0.0)
    return xi, off, float(np.linalg.norm(p - fe.shape(code, xi)[0] @ x))


# ------------------------------------------------------------------------------------------------ joints
@command("ENDRELEASE")
def _endrelease(s, a):
    """Beams that meet at an angle get nodes of their own, which are coupled in what is not released."""
    from .db import Node
    db = s.db
    tol = a.num(2, 20.0, True)
    free: set[str] = set()
    for i in range(3, 7):
        if not a.blank(i):
            x = a.label(i, *U, *ROT, "WARP", "BALL")
            free |= {"WARP", *ROT} if x == "BALL" else {x}
    free = free or {"WARP"}
    if free == {"WARP"}:
        s.warn("ENDRELEASE of WARP has no effect: no beam here has the warping degree of freedom")
        return
    at: dict[int, list] = {}
    for i in db.selected("ELEM"):
        e = db.elems[i]
        if db.etype(e.type).name in ("BEAM188", "BEAM189", "PIPE288", "PIPE289"):
            for n in e.nodes[:2]:
                if n in db.sel["NODE"]:
                    at.setdefault(n, []).append(i)
    made = 0
    for n, elems in sorted(at.items()):
        def along(i, n=n):
            e = db.elems[i]
            other = e.nodes[1] if e.nodes[0] == n else e.nodes[0]
            d = db.node_xyz(other) - db.node_xyz(n)
            return d / np.linalg.norm(d)
        first = along(elems[0])
        for i in elems[1:]:
            bend = np.degrees(np.arccos(np.clip(abs(first @ along(i)), 0.0, 1.0)))
            if tol >= 0 and bend <= tol:
                continue
            new = max(db.nodes) + 1
            db.nodes[new] = Node(db.nodes[n].xyz.copy(), None if db.nodes[n].rot is None else db.nodes[n].rot.copy())
            db.sel["NODE"].add(new)
            e = db.elems[i]
            e.nodes = [new if k < 2 and m == n else m for k, m in enumerate(e.nodes)]
            for lab in U + ROT:
                if lab not in free:
                    db.cp[max(db.cp, default=0) + 1] = (lab, [n, new])
            made += 1
    s.out(f" {made} end releases generated")


@command("EINTF")
def _eintf(s, a):
    """Two-node elements between coincident nodes, or between nodes at a given distance."""
    from .prep import add_element
    db = s.db
    tol = a.num(1, 1e-4, True)
    if not a.blank(2) or a.int(8, 0):
        raise Unsupported("EINTF with a pretension node or rotated nodes is not supported yet")
    order = a.label(3, "LOW", "HIGH", "REVE", default="LOW")
    if order == "REVE":
        for i in db.selected("ELEM"):
            db.elems[i].nodes[:2] = db.elems[i].nodes[1::-1]
        return
    d = np.array([a.num(i, 0.0) for i in (5, 6, 7)])
    made = 0
    if np.any(d):
        cs = db.cs(a.int(4, 0))
        nodes = db.selected("NODE")
        p = np.array([db.nodes[n].xyz for n in nodes])
        for n in nodes:
            hit = np.flatnonzero(np.abs(p - cs.to_global(cs.to_local(db.node_xyz(n)) + d)).max(axis=1) <= tol)
            pairs = [(n, nodes[k]) for k in hit if nodes[k] != n]
            for i, j in pairs[:1]:
                add_element(s, max(db.elems, default=0) + 1, sorted((i, j), reverse=order == "HIGH"))
                made += 1
    else:
        for g in coincident(s, db.selected("NODE"), tol):
            for i, j in zip(g, g[1:]):
                add_element(s, max(db.elems, default=0) + 1, [i, j] if order == "LOW" else [j, i])
                made += 1
    s.out(f" {made} elements generated")
