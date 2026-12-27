"""The element table: ETABLE and the commands that calculate with it."""
from __future__ import annotations

import numpy as np

from . import fe
from .commands import command
from .post import COMPONENTS, component, current, displacement, temperature
from .values import ApdlError, Unsupported

NUMBERED = ("SMISC", "NMISC", "LS", "LEPEL")


def _volumes(s) -> dict[int, float]:
    P = current(s).problem
    out: dict[int, float] = {}
    if P.heat is not None:
        from .thermal import _volume_shares
        return {c.elem: float(_volume_shares(P, c, P.heat.bodies[c.group].thickness, np.ones((len(c.nodes), 1))).sum()) for c in P.cells}
    for m in P.members:
        out[m.elem] = out.get(m.elem, 0.0) + m.A * m.L
    if P.mixed:
        for q in P.sheets:
            for i, v in zip(q.elems, q.parts.push[:, 1::3 if q.axisymmetric else 6, 1].sum(axis=1)):
                out[i] = float(v)
    if P.shell:
        from .shell import area_vectors, by_size
        for k, nodes in by_size(P):
            size = np.linalg.norm(area_vectors(P.xyz[nodes]), axis=1)
            for j, a in zip(k, size):
                i, g = P.facets[j][:2]
                out[i] = out.get(i, 0.0) + float(a) * P.sheets[g][2]
    for c in P.cells:
        x = P.xyz[c.nodes]
        v = 0.0
        for xi, w in fe.points(c.code, True):
            n, dn = fe.shape(c.code, xi)
            v += np.linalg.det(dn.T @ x[:, :P.dim]) * w * (2 * np.pi * n @ x[:, 0] if P.axisymmetric else P.groups[c.group].thickness)
        out[c.elem] = float(v)
    return out


def _fill(s, item: str, comp, option: str) -> dict[int, float]:
    r = current(s)
    t, elems = r.table, s.db.selected("ELEM")
    pick = {"AVG": np.mean, "MIN": np.min, "MAX": np.max}[option]
    if item in NUMBERED:
        n = int(comp)
        if not any(n in t.get(i, {}).get(item, {}) for i in elems):
            raise Unsupported(f"no selected element has the result {item},{n}")
        return {i: float(t.get(i, {}).get(item, {}).get(n, 0.0)) for i in elems}
    if item == "VOLU":
        v = _volumes(s)
        return {i: v.get(i, 0.0) for i in elems}
    if item == "CENT":
        return {i: float(s.db.location("ELEM", i)["XYZ".index(comp)]) for i in elems}
    if item == "S":
        layer = s.db.shell_layer
        out = {}
        if r.kind == "psd" and comp not in COMPONENTS:
            raise Unsupported(f"ETABLE,,S,{comp} of random vibration is not supported yet: PRNSOL,S gives the equivalent stress")
        for i in elems:
            own = t.get(i, {}).get("S")
            if own is None:
                out[i] = 0.0
                continue
            v, _names = component(own[layer] if isinstance(own, dict) else own, comp)
            if v.shape[1] != 1:
                raise ApdlError(f"ETABLE,,S,{comp}: name one component")
            out[i] = float(pick(v[:, 0]))
        if elems and not any("S" in t.get(i, {}) for i in elems):
            raise Unsupported("beams and links have their stresses under LS: ETABLE,label,LS,n")
        return out
    if item in ("TF", "TG"):
        own = {i: t.get(i, {}).get(item) for i in elems}
        k = "XYZ".find(comp) if comp != "SUM" else 3
        if k < 0:
            raise ApdlError(f"ETABLE,,{item}: name X, Y, Z or SUM")
        return {i: 0.0 if v is None else float(pick(np.linalg.norm(v, axis=1) if k == 3 else v[:, k])) for i, v in own.items()}
    if item == "TEMP":
        T, at = temperature(s), {n: j for j, n in enumerate(r.problem.ids)}
        return {i: float(pick([T[at[n]] for n in s.db.elems[i].nodes if n in at] or [0.0])) for i in elems}
    if item in ("U", "ROT"):
        u = displacement(s)
        k = "XYZ".index(comp) + (3 if item == "ROT" else 0)
        if k >= u.shape[1]:
            raise ApdlError("the elements have no rotations")
        at = {n: j for j, n in enumerate(r.problem.ids)}
        return {i: float(pick([u[at[n], k] for n in s.db.elems[i].nodes if n in at] or [0.0])) for i in elems}
    raise Unsupported(f"ETABLE item {item},{comp} is not available yet")


def column(s, lab: str) -> dict[int, float]:
    if lab not in s.db.etable:
        raise ApdlError(f"the element table has no item '{lab}': fill it with ETABLE")
    return s.db.etable[lab][1]


@command("ETABLE")
def _etable(s, a):
    first = a.label(1) if not a.blank(1) else ""
    if first == "ERAS" or a.raw(2).upper() == "ERAS":
        for k in ([first] if first != "ERAS" else list(s.db.etable)):
            s.db.etable.pop(k, None)
        return
    if first == "STAT":
        _print(s, list(s.db.etable))
        return
    if first == "REFL":
        for lab, (how, _v) in list(s.db.etable.items()):
            if how is not None:
                s.db.etable[lab] = (how, _fill(s, *how))
        return
    item = a.label(2)
    comp = a.int(3) if item in NUMBERED else a.label(3, default="") if not a.is_num(3) else str(a.int(3))
    how = (item, comp, a.label(4, "AVG", "MIN", "MAX", default="AVG"))
    s.db.etable[first or f"{item[:4]}{str(comp)[:4]}"] = (how, _fill(s, *how))


def _order(s) -> list[int]:
    ids = s.db.selected("ELEM")
    if s.db.esort is None:
        return ids
    lab, up, size = s.db.esort
    c = column(s, lab)
    return sorted(ids, key=lambda i: (abs(c.get(i, 0.0)) if size else c.get(i, 0.0)) * (1 if up else -1))


def _print(s, labs):
    cols = [column(s, x) for x in labs]
    s.out("    ELEM " + "".join(f"{x:>14s}" for x in labs))
    ids = _order(s)
    for i in ids:
        s.out(f" {i:8d}" + "".join(f"{c.get(i, 0.0):14.6g}" for c in cols))
    if not ids or not cols:
        return
    for word, best in (("MINIMUM", min), ("MAXIMUM", max)):
        at = [best(ids, key=lambda i, c=c: c.get(i, 0.0)) for c in cols]
        s.out(f" {word} VALUES")
        s.out("    ELEM " + "".join(f"{i:14d}" for i in at))
        s.out("   VALUE " + "".join(f"{c.get(i, 0.0):14.6g}" for c, i in zip(cols, at)))


@command("PRETAB")
def _pretab(s, a):
    labs = [a.label(i) for i in range(1, 10) if not a.blank(i)] or ["GRP1"]
    out = []
    for x in labs:
        out += list(s.db.etable)[10 * int(x[3]) - 10:10 * int(x[3])] if x.startswith("GRP") and x[3:].isdigit() else [x]
    if not out:
        raise ApdlError("PRETAB: the element table is empty")
    _print(s, out)


@command("SABS")
def _sabs(s, a):
    s.db.sabs = a.int(1, 0) == 1


@command("SADD", "SMULT", "SMAX", "SMIN", "SEXP")
def _calculate(s, a):
    ids = s.db.selected("ELEM")
    size = np.abs if s.db.sabs or a.name == "SEXP" else np.asarray

    def col(i):
        if a.blank(i):
            return None
        c = column(s, a.label(i))
        return size(np.array([c.get(k, 0.0) for k in ids]))
    x, y = col(2), col(3)
    if x is None:
        raise ApdlError(f"{a.name} needs an item of the element table")
    f, g = a.num(4, 0.0), a.num(5, 0.0)
    if a.name == "SEXP":
        with np.errstate(divide="ignore", invalid="ignore"):
            v = x ** f * (y ** g if y is not None else 1.0)
        v = np.where(np.isfinite(v), v, 0.0)
    else:
        x = x * (f or 1.0)
        y = y * (g or 1.0) if y is not None else None
        if a.name == "SADD":
            v = x + (0.0 if y is None else y) + a.num(6, 0.0)
        elif y is None:
            v = x
        else:
            v = {"SMULT": np.multiply, "SMAX": np.maximum, "SMIN": np.minimum}[a.name](x, y)
    s.db.etable[a.label(1)] = (None, {i: float(q) for i, q in zip(ids, v)})


@command("SSUM")
def _ssum(s, a):
    ids = s.db.selected("ELEM")
    s.db.ssum = {k: float(sum(abs(c.get(i, 0.0)) if s.db.sabs else c.get(i, 0.0) for i in ids)) for k, (_h, c) in s.db.etable.items()}
    s.out(" SUM ALL THE ACTIVE ENTRIES IN THE ELEMENT TABLE")
    for k, v in s.db.ssum.items():
        s.out(f" {k:8s} {v:14.6g}")


@command("ESORT")
def _esort(s, a):
    a.label(1, "ETAB", default="ETAB")
    lab = a.label(2)
    column(s, lab)
    s.db.esort = (lab, a.int(3, 0) == 1, a.int(4, 0) == 1)
    ids = _order(s)
    if ids:
        c = [column(s, lab).get(i, 0.0) for i in ids]
        k = [int(np.argmax(c)), int(np.argmin(c))]
        s.db.sorted = {"MAX": float(c[k[0]]), "MIN": float(c[k[1]]), "IMAX": float(ids[k[0]]), "IMIN": float(ids[k[1]])}


@command("EUSORT")
def _eusort(s, a):
    s.db.esort = None


@command("SHELL")
def _shell(s, a):
    s.db.shell_layer = a.label(1, "TOP", "MID", "BOT", default="TOP")
