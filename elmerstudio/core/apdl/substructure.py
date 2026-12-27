"""Substructures: a model is condensed to the displacements of its master nodes, used as one element (MATRIX50), and its inside
worked out again from what the master nodes did.

The files NAME.sub (matrices) and JOB.dsub (displacements of the superelements) are Elmer Studio's own, not APDL's binary ones."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np

from . import dynamics, mixed, stepping
from .commands import command
from .prep import add_element, add_node
from .solu import node_dofs
from .values import ApdlError, Unsupported

AXES = dynamics.AXES
FIELDS = ("nodes", "at", "axis", "xyz", "K", "M", "C", "F", "ids", "T", "U0", "total")


@dataclass
class Super:
    """A condensed model."""
    name: str
    nodes: np.ndarray                                    # master nodes
    at: np.ndarray                                       # of every displacement: which master node, and along which axis
    axis: np.ndarray
    xyz: np.ndarray
    K: np.ndarray
    M: np.ndarray
    C: np.ndarray
    F: np.ndarray                                        # (load vectors, displacements)
    ids: np.ndarray                                      # all nodes of the condensed model
    T: np.ndarray                                        # (displacements, 6 nodes): what moving one master does to them
    U0: np.ndarray                                       # (load vectors, 6 nodes): what the loads do with the masters held
    total: np.ndarray                                    # (load vectors, 6 nodes): the loads, in nodal axes
    moved: str = ""                                      # how SETRAN or SESYMM made it from another one

    def dofs(self, e, at: dict) -> np.ndarray:
        nodes = np.array([at[n] for n in e.nodes])
        return 6 * nodes[self.at] + self.axis


def _file(s, name: str) -> str:
    return os.path.join(s.workdir, f"{name}.sub")


def save(s, sub: Super):
    with open(_file(s, sub.name), "wb") as f:
        np.savez(f, moved=sub.moved, **{k: getattr(sub, k) for k in FIELDS})


def load(s, name: str, ext="") -> Super:
    p = s.find_file(name, ext or "sub")
    if not p:
        raise ApdlError(f"there is no superelement '{name}' ({name}.sub): it is written by a substructure analysis (ANTYPE,SUBSTR)")
    try:
        with open(p, "rb") as f, np.load(f, allow_pickle=False) as z:
            return Super(name, *(z[k] for k in FIELDS), moved=str(z["moved"]))
    except (ValueError, KeyError, OSError) as exc:
        raise ApdlError(f"{p} is not a superelement file of Elmer Studio ({exc})") from None


# ------------------------------------------------------------------------------------------------ the generation pass
def _with_masters(s, values: dict):
    """The model with its master displacements held at *values*."""
    d, kept = s.db.d, {n: dict(v) for n, v in s.db.d.items()}
    try:
        for (n, lab), v in values.items():
            if lab in d.get(n, {}):
                raise ApdlError(f"{lab} of node {n} is held (D) and a master at once")
            d.setdefault(n, {})[lab] = v
        return dynamics.problem(s, {})
    finally:
        s.db.d = kept


def solve(s):
    from .target_elmer import run_module
    if s.db.an.get("expass"):
        return expand(s)
    name, matrices = s.db.an.get("seopt", ("", 1))
    name = name or s.jobname
    if not s.db.masters:
        raise ApdlError("a substructure analysis needs master displacements: M,node,ALL")
    if s.db.an.get("cmsopt"):
        raise Unsupported("CMSOPT (component mode synthesis) is not supported yet")
    masters = [(n, lab) for n in sorted(s.db.masters) for lab in AXES if lab in s.db.masters[n]]
    P = _with_masters(s, {m: 0.0 for m in masters})
    if s.db.an.get("pstres"):
        dynamics.stiffened(s, P)
    mixed.prepare(P)
    at = {n: k for k, n in enumerate(P.ids)}
    lost = [f"{lab} of node {n}" for n, lab in masters if n not in at or 6 * at[n] + AXES.index(lab) not in P.relations.known]
    if lost:
        raise ApdlError(f"M: {lost[0]} is a master, but no selected element has it")
    if any(at[n] in P.turned for n, _l in masters):
        raise Unsupported("master nodes with rotated axes (NROTAT) are not translated yet")
    dofs = np.array([6 * at[n] + AXES.index(lab) for n, lab in masters])
    c = np.array([P.const, *(dynamics.known(P, {d: 1.0}) for d in dofs)])
    L = np.zeros_like(c)
    L[0] = P.total
    where = dynamics.begin(s, P, f"substructure '{name}' with {len(dofs)} master displacements")
    if len(P.unknown):
        tail = [np.array([len(c), len(c), 0, 0], np.int32), L, c, np.eye(len(c))]
        out = run_module(P, where, not s.check_only, kind=4, tail=tail)
        if not out:
            return s.out(f" translated to {where}; not solved")
        u = np.fromfile(out, float, offset=8).reshape(len(c), -1)
        if not np.all(np.isfinite(u)):
            raise ApdlError("a part of the model can move freely when the masters are held")
    else:
        u = c
    u = np.array([mixed.to_global(P, x.reshape(-1, 6)).reshape(-1) for x in u])
    U0, T = u[0], u[1:]
    total = mixed.to_global(P, P.total.reshape(-1, 6)).reshape(-1)

    def reduced(what):
        A = T @ np.array([mixed.times(P, what, x) for x in T]).T
        return (A + A.T) / 2
    K, M, C = reduced("K"), np.zeros((len(dofs),) * 2), np.zeros((len(dofs),) * 2)
    if matrices > 1:
        M = reduced("M")
    if matrices > 2 and dynamics.dampen(s, P):
        C = reduced("C")
    dynamics.undamp(P)
    F = T @ (total - mixed.times(P, "K", U0))
    nodes = sorted({n for n, _l in masters})
    sub = Super(name, np.array(nodes), np.array([nodes.index(n) for n, _l in masters]), np.array([AXES.index(lab) for _n, lab in masters]),
                np.array([s.db.nodes[n].xyz for n in nodes]), K, M, C, F[None], np.array(P.ids), T, U0[None], P.total[None])
    st = stepping.state(s, "substructure")
    was = st.data.get("sub")
    if was is not None and was.name == name and was.K.shape == K.shape and np.allclose(was.K, K, rtol=1e-9, atol=1e-9 * np.abs(K).max()):
        sub = replace(sub, F=np.vstack([was.F, sub.F]), U0=np.vstack([was.U0, sub.U0]), total=np.vstack([was.total, sub.total]))
    st.data, st.step = {"sub": sub}, st.step + 1
    save(s, sub)
    s.out(f" wrote {name}.sub: {'stiffness' if matrices < 2 else 'stiffness and mass' if matrices < 3 else 'stiffness, mass and damping'}, "
          f"load vector {len(sub.F)}")


# ------------------------------------------------------------------------------------------------ the use pass
def build(s, P, elems: dict, at: dict):
    """The superelements of a model: (element, Super, displacements, load)."""
    P.supers = []
    for i, e in elems.items():
        if e.sub is None:
            raise ApdlError(f"element {i} (MATRIX50) has no matrices: read it with SE")
        dofs, f = e.sub.dofs(e, at), np.zeros(len(e.sub.K))
        for (j, vector), loads in s.db.sfe.items() if P.loaded else ():
            if j == i and "SELV" in loads:
                if vector > len(e.sub.F):
                    raise ApdlError(f"superelement {e.sub.name} has {len(e.sub.F)} load vector(s), not {vector}")
                f += loads["SELV"][0] * e.sub.F[vector - 1]
        if P.loaded and np.any(P.acel):
            if not np.any(e.sub.M):
                raise ApdlError(f"ACEL acts on superelement {e.sub.name}, which has no mass: SEOPT,{e.sub.name},2")
            f -= e.sub.M @ np.where(e.sub.axis < 3, P.acel[np.minimum(e.sub.axis, 2)], 0.0)
        np.add.at(P.active, dofs, True)
        P.supers.append((i, e.sub, dofs, f))


def blocks(P, load: np.ndarray) -> list:
    out = []
    for i, sub, dofs, f in P.supers:
        np.add.at(load.reshape(-1), dofs, f)
        out.append(mixed.Block(dofs[None], sub.K[None], sub.M[None], elems=[i], given=sub.C[None] if np.any(sub.C) else None))
    return out


def keep(s, solutions: list):
    """Writes what the superelements of the last solutions did (JOB.dsub), for an expansion pass."""
    if not solutions:
        return
    r = solutions[-1]
    P, sets, labels = r.problem, [], []
    if not getattr(P, "supers", None):
        return
    for k in range(r.sets()):
        v = r.view(k, "whole").u if r.kind in ("harmonic", "damped") else r.view(k).u if r.shapes else r.u
        sets.append(v.reshape(-1))
        labels.append(r.label(k))
    out = {"labels": np.array(labels, float), "kind": r.kind, "names": np.array([sub.name for _i, sub, _d, _f in P.supers])}
    for j, (i, sub, dofs, _f) in enumerate(P.supers):
        scale = np.zeros(len(sub.F))
        for (e, vector), loads in s.db.sfe.items() if P.loaded else ():
            if e == i and "SELV" in loads:
                scale[vector - 1] = loads["SELV"][0]
        out |= {f"u{j}": np.array([v[dofs] for v in sets]), f"scale{j}": scale}
    with open(os.path.join(s.workdir, f"{s.jobname}.dsub"), "wb") as f:
        np.savez(f, **out)


# ------------------------------------------------------------------------------------------------ the expansion pass
def expand(s):
    from .solve import Solution
    name, use = s.db.an.get("seexp", ("", ""))
    if not name:
        raise ApdlError("an expansion pass needs the superelement and the use pass: SEEXP,Sename,Usefil")
    sub = load(s, name)
    if sub.moved:
        raise Unsupported(f"the expansion of a superelement made by {sub.moved} is not supported yet")
    p = s.find_file(use or s.jobname, "dsub")
    if not p:
        raise ApdlError(f"there are no results of superelements in '{use or s.jobname}.dsub': solve the use pass first")
    with open(p, "rb") as f, np.load(f, allow_pickle=False) as z:
        have = [j for j, n in enumerate(z["names"]) if str(n) == name]
        if len(have) != 1:
            raise ApdlError(f"the use pass has {len(have)} superelements '{name}'; one is needed" + ("" if not have else ": give them names of their own (SETRAN)"))
        um, scale, kind, labels = z[f"u{have[0]}"], z[f"scale{have[0]}"], str(z["kind"]), [float(x) for x in z["labels"]]
    if np.iscomplexobj(um):
        raise Unsupported("the expansion of a harmonic analysis is not supported yet")
    still = kind in ("static", "transient")
    masters = {(int(sub.nodes[k]), AXES[ax]): float(um[0][j]) for j, (k, ax) in enumerate(zip(sub.at, sub.axis))}
    P = _with_masters(s, masters)
    mixed.prepare(P)
    if len(P.ids) != len(sub.ids) or not np.array_equal(P.ids, sub.ids):
        raise ApdlError(f"the model is not the one superelement '{name}' was made from")
    if still and (len(scale) > 1 or scale[0] != 1) and dynamics.warm(P):
        raise Unsupported("the expansion with temperatures or loads along beams needs one load vector, taken once (SELV,,1)")
    if not still or scale[0] != 1:
        scale = scale if still else 0 * scale
        if dynamics.warm(P):
            raise Unsupported("temperatures or loads along beams in the expansion of this analysis are not translated yet")
    total = scale @ sub.total
    shapes = [(x @ sub.T + scale @ sub.U0).reshape(-1, 6) for x in um]

    def detail(k):
        u = shapes[k].reshape(-1)
        rest = mixed.to_nodal(P, mixed.times(P, "K", u).reshape(-1, 6)).reshape(-1) - total
        react, imb = mixed.balance(P, rest, np.abs(rest) + np.abs(total), mixed.rough(P, u))
        stress, table = mixed.stresses(P, shapes[k])
        return {"stress": stress, "table": table, "reaction": react, "applied": total.reshape(-1, 6), "imbalance": imb}
    modal = kind in ("modal", "buckling")
    sol = Solution(P, s.target, None, None, None, None, 0.0, labels if modal else [], shapes, "", kind=kind, labels=labels, detail=detail)
    if kind == "static":
        imb = sol.view(0).imbalance
        s.out(f" out of balance {imb:.2e}")
        if imb > 1e-4:
            raise ApdlError(f"the model is not the one superelement '{name}' was made from: the expansion is not in balance ({imb:.1e})")
    s.solutions.append(sol)
    s.out(f" expanded superelement '{name}': {len(shapes)} result set(s) at {len(P.ids)} nodes")


# ------------------------------------------------------------------------------------------------ commands
@command("SEOPT")
def _seopt(s, a):
    s.db.an["seopt"] = (a.text(1, s.jobname), a.int(2, 1) or 1)
    if s.db.an["seopt"][1] not in (1, 2, 3):
        raise ApdlError("SEOPT: SEMATR is 1 (stiffness), 2 (and mass) or 3 (and damping)")


@command("CMSOPT")
def _cmsopt(s, a):
    raise Unsupported("CMSOPT (component mode synthesis) is not supported yet: the masters alone carry the dynamics (Guyan)")


def _labels(s, a, first, more) -> list[str]:
    labs = [a.label(first)] + [a.label(k) for k in more if not a.blank(k)]
    if any(x not in (*AXES, "ALL", "") for x in labs):
        raise Unsupported(f"{a.name} with {next(x for x in labs if x not in (*AXES, 'ALL', ''))} is not supported yet")
    return list(AXES) if "ALL" in labs or labs[0] == "" else labs


@command("M")
def _m(s, a):
    """Master displacements."""
    labs, dofs = _labels(s, a, 2, range(5, 10)), node_dofs(s)
    for n in s.db.span_of(a, 1, 3, 4, "NODE"):
        on = {x for x in labs if x in dofs.get(n, ())}
        if on:
            s.db.masters.setdefault(n, set()).update(on)


@command("MDELE")
def _mdele(s, a):
    if a.raw(1).upper() == "ALL" and a.blank(2):
        s.db.masters.clear()
        return
    labs = _labels(s, a, 2, range(5, 10))
    for n in s.db.span_of(a, 1, 3, 4, "NODE"):
        s.db.masters.get(n, set()).difference_update(labs)
        if not s.db.masters.get(n, True):
            del s.db.masters[n]


@command("MGEN")
def _mgen(s, a):
    times, inc, dofs = a.int(1, 1), a.int(2, 0), node_dofs(s)
    for n in s.db.span_of(a, 3, 4, 5, "NODE"):
        for k in range(1, times):
            if n in s.db.masters and n + k * inc in dofs:
                s.db.masters.setdefault(n + k * inc, set()).update(s.db.masters[n] & dofs[n + k * inc])


@command("MLIST")
def _mlist(s, a):
    for n, labs in sorted(s.db.masters.items()):
        s.out(f" {n:9d}  " + " ".join(x for x in AXES if x in labs))


@command("SE")
def _se(s, a):
    """Reads a superelement; its master nodes are made where they do not exist."""
    sub = load(s, a.text(1, s.jobname))
    tol = a.num(4, 1e-4, nonzero=True)
    if s.db.etype(s.db.attr["TYPE"]).name != "MATRIX50":
        raise ApdlError("SE needs the element type MATRIX50 (ET and TYPE)")
    for n, x in zip(sub.nodes, sub.xyz):
        n = int(n)
        if n not in s.db.nodes:
            add_node(s, n, x)
        elif np.abs(np.asarray(s.db.nodes[n].xyz) - x).max() > tol:
            raise ApdlError(f"SE: node {n} lies elsewhere in superelement '{sub.name}': shift the superelement with SETRAN")
    add_element(s, max(s.db.elems, default=0) + 1, [int(n) for n in sub.nodes]).sub = sub


@command("SELIST")
def _selist(s, a):
    sub = load(s, a.text(1, s.jobname))
    s.out(f" superelement {sub.name}: {len(sub.K)} displacements of {len(sub.nodes)} nodes, {len(sub.F)} load vector(s), "
          f"{'mass' if np.any(sub.M) else 'no mass'}, {'damping' if np.any(sub.C) else 'no damping'}")
    if a.int(2, 0):
        for k in range(len(sub.K)):
            s.out(f" {int(sub.nodes[sub.at[k]]):9d} {AXES[sub.axis[k]]:5s}" + "".join(f"{x:14.6g}" for x in sub.K[k]))


@command("SETRAN")
def _setran(s, a):
    """A copy of a superelement at another place, with other node numbers."""
    if a.int(2, 0) != s.db.active or a.int(2, 0):
        raise Unsupported("SETRAN into another coordinate system is not supported yet; shifting works (DX, DY, DZ)")
    sub = load(s, a.text(1, s.jobname))
    save(s, replace(sub, name=a.text(4, s.jobname), nodes=sub.nodes + a.int(3, 0), xyz=sub.xyz + [a.num(k, 0.0) for k in (7, 8, 9)],
                    moved=sub.moved or "SETRAN"))


@command("SESYMM")
def _sesymm(s, a):
    """The mirror image of a superelement."""
    ax = "XYZ".index(a.label(2, "X", "Y", "Z", default="X"))
    sub = load(s, a.text(1, s.jobname))
    sign = np.where(sub.axis < 3, np.where(sub.axis == ax, -1.0, 1.0), np.where(sub.axis - 3 == ax, 1.0, -1.0))
    flip = np.where(np.arange(3) == ax, -1.0, 1.0)
    save(s, replace(sub, name=a.text(4, s.jobname), nodes=sub.nodes + a.int(3, 0), xyz=sub.xyz * flip, F=sub.F * sign,
                    moved="SESYMM", **{k: getattr(sub, k) * sign * sign[:, None] for k in ("K", "M", "C")}))


@command("SEEXP")
def _seexp(s, a):
    s.db.an["seexp"] = (a.text(1), a.text(2))
