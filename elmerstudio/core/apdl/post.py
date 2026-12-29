"""POST1: result sets, listings, sorting and sums."""
from __future__ import annotations

import numpy as np

from . import fe
from .commands import command
from .values import ApdlError, Unsupported

COMPONENTS = {"X": 0, "Y": 1, "Z": 2, "XY": 3, "YZ": 4, "XZ": 5}
PRINCIPAL = {"1": 0, "2": 1, "3": 2}


def current(s):
    """The result set in use: the one of SET, else the last one solved."""
    if not s.solutions:
        raise ApdlError("there are no results: SOLVE first")
    if s.db.result:
        return s.solutions[s.db.result[0]].view(s.db.result[1], s.db.part)
    r = s.solutions[-1]
    return r.view(0 if r.freqs else r.sets() - 1)


def displacement(s) -> np.ndarray:
    r = current(s)
    if r.u is None:
        raise ApdlError("a thermal analysis has temperatures (TEMP), no displacements")
    return r.u


def temperature(s) -> np.ndarray:
    r = current(s)
    if r.temp is None:
        raise ApdlError("these results have no temperatures")
    return r.temp


def forces_of(r) -> tuple:
    return ("HEAT",) if r.kind == "thermal" else ("FX", "FY", "FZ", "MX", "MY", "MZ")[:r.reaction.shape[1]]


def component(stress: np.ndarray, comp: str) -> tuple[np.ndarray, list[str]]:
    if comp in COMPONENTS:
        return stress[:, [COMPONENTS[comp]]], ["S" + comp]
    p, q = fe.principal(stress), fe.equivalent(stress)[:, None]
    if comp in PRINCIPAL:
        return p[:, [PRINCIPAL[comp]]], ["S" + comp]
    if comp in ("EQV", "INT"):
        return (q, ["SEQV"]) if comp == "EQV" else ((p[:, 0] - p[:, 2])[:, None], ["SINT"])
    if comp == "PRIN":
        return np.hstack([p, (p[:, 0] - p[:, 2])[:, None], q]), ["S1", "S2", "S3", "SINT", "SEQV"]
    if comp in ("", "COMP"):
        return stress, ["SX", "SY", "SZ", "SXY", "SYZ", "SXZ"]
    raise Unsupported(f"stress component {comp} is not available yet")


def nodal(s, item: str, comp: str) -> tuple[np.ndarray, list[str]]:
    """The columns of a nodal result for all nodes of the solution."""
    r = current(s)
    if item == "TEMP" or item == "DOF" and r.temp is not None:
        return temperature(s)[:, None], ["TEMP"]
    if item in ("TF", "TG"):
        temperature(s)
        v = r.flux if item == "TF" else r.grad
        if comp in ("X", "Y", "Z"):
            return v[:, ["XYZ".index(comp)]], [item + comp]
        total = np.linalg.norm(v, axis=1)[:, None]
        return (total, [item + "SUM"]) if comp == "SUM" else (np.hstack([v, total]), [item + x for x in ("X", "Y", "Z", "SUM")])
    if item in ("V", "A"):
        v = r.vel if item == "V" else r.acc
        if v is None:
            raise ApdlError("these results have no velocities and accelerations")
        if comp in ("X", "Y", "Z"):
            return v[:, ["XYZ".index(comp)]], [item + comp]
        total = np.linalg.norm(v[:, :3], axis=1)[:, None]
        return (total, [item + "SUM"]) if comp == "SUM" else (np.hstack([v[:, :3], total]), [item + x for x in ("X", "Y", "Z", "SUM")])
    u = displacement(s)
    if item in ("U", "UX", "UY", "UZ"):
        comp = comp or (item[1:] if len(item) > 1 else "")
        if comp in ("X", "Y", "Z"):
            return u[:, ["XYZ".index(comp)]], ["U" + comp]
        total = np.linalg.norm(u[:, :3], axis=1)[:, None]
        return (total, ["USUM"]) if comp == "SUM" else (np.hstack([u[:, :3], total]), ["UX", "UY", "UZ", "USUM"])
    if item in ("ROT", "ROTX", "ROTY", "ROTZ"):
        if u.shape[1] < 6:
            raise ApdlError("the elements have no rotations")
        comp = comp or item[3:]
        if comp in ("X", "Y", "Z"):
            return u[:, [3 + "XYZ".index(comp)]], ["ROT" + comp]
        total = np.linalg.norm(u[:, 3:], axis=1)[:, None]
        return (total, ["RSUM"]) if comp == "SUM" else (np.hstack([u[:, 3:], total]), ["ROTX", "ROTY", "ROTZ", "RSUM"])
    if item == "DOF":
        return u, ["UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"][:u.shape[1]]
    if item == "S":
        if r.stress is None:
            raise Unsupported("beams and links have no stresses at nodes here: read them with ETABLE,label,LS,n")
        if r.kind == "psd" and comp not in COMPONENTS and comp not in ("", "COMP"):
            if comp != "EQV":
                raise Unsupported("principal stresses of random vibration have no meaning: read the components, or S,EQV")
            return (r.eqv[s.db.shell_layer] if isinstance(r.eqv, dict) else r.eqv)[:, None], ["SEQV"]
        return component(r.stress[s.db.shell_layer] if isinstance(r.stress, dict) else r.stress, comp)
    raise Unsupported(f"result item {item},{comp} is not available yet")


def rows(s) -> tuple[list[int], np.ndarray]:
    """Selected nodes that have results: their numbers and rows in the solution."""
    ids = current(s).problem.ids
    sel = s.db.sel["NODE"]
    at = [k for k, n in enumerate(ids) if n in sel]
    return [ids[k] for k in at], np.array(at, int)


def _table(s, ids, v, names):
    s.out("    NODE " + "".join(f"{n:>14s}" for n in names))
    for n, row in zip(ids, v):
        s.out(f" {n:8d}" + "".join(f"{x:14.6g}" for x in row))
    if len(v):
        k = np.argmax(np.abs(v), axis=0)
        s.out(" MAXIMUM ABSOLUTE VALUES")
        s.out("    NODE " + "".join(f"{ids[i]:14d}" for i in k))
        s.out("   VALUE " + "".join(f"{v[i, j]:14.6g}" for j, i in enumerate(k)))


@command("SET")
def _set(s, a):
    if not s.solutions:
        raise ApdlError("SET: there are no results: SOLVE first")
    first = a.label(1, "FIRST", "LAST", "NEXT", "PREVIOUS", "NEAR", "LIST") if not a.blank(1) and not a.is_num(1) else ""
    sets = [(i, k) for i, r in enumerate(s.solutions) for k in range(r.sets()) if i >= s.db.first]
    if first == "LIST":
        for n, (i, k) in enumerate(sets, 1):
            r = s.solutions[i]
            s.out(f" {n:5d}  {r.label(k):14.6g}  load step {i - s.db.first + 1}  substep {r.substeps[k] if r.substeps else k + 1}")
        return
    cur = sets.index(s.db.result) if s.db.result in sets else len(sets) - 1
    if a.num(3, 1.0) != 1.0:
        raise Unsupported("SET with a scale factor is not supported yet")
    s.db.part = {"": "REAL", "0": "REAL", "REAL": "REAL", "1": "IMAG", "IMAG": "IMAG", "2": "AMPL", "AMPL": "AMPL", "3": "PHAS", "PHAS": "PHAS"}.get(
        str(a.int(4)) if a.is_num(4) and not a.blank(4) else a.raw(4).upper(), "REAL")
    if first == "NEAR" or not first and a.blank(1) and not a.blank(5):       # by time or frequency
        t = a.num(5, 0.0)
        pos = int(np.argmin([abs(s.solutions[i].label(k) - t) for i, k in sets]))
    elif not a.blank(7):
        pos = a.int(7) - 1
    elif first:
        pos = {"FIRST": 0, "LAST": len(sets) - 1, "NEXT": cur + 1, "PREVIOUS": cur - 1}[first]
    else:
        step, sub = s.db.first + a.int(1, 1) - 1, None if a.blank(2) or a.raw(2).upper() == "LAST" else a.int(2, 1)
        own = [n for n, (i, _k) in enumerate(sets) if i == step]
        if not own:
            pos = -1
        elif sub is None:
            pos = own[0] if s.solutions[step].freqs and a.blank(2) else own[-1]
        else:
            names = s.solutions[step].substeps or list(range(1, len(own) + 1))
            pos = own[names.index(sub)] if sub in names else -1
    if not 0 <= pos < len(sets):
        raise ApdlError("SET: there is no such result set")
    s.db.result = sets[pos]


@command("PRNSOL")
def _prnsol(s, a):
    v, names = nodal(s, a.label(1), a.label(2))
    ids, at = rows(s)
    if s.db.nsort is not None:
        ids, at = _sorted(s, ids, at)
    _table(s, ids, v[at], names)


@command("PRDISP")
def _prdisp(s, a):
    ids, at = rows(s)
    v, names = nodal(s, "U", "")
    _table(s, ids, v[at], names)


@command("PRRSOL")
def _prrsol(s, a):
    r = current(s)
    labs = forces_of(r)
    lab = a.label(1, *labs, "F", "M") if not a.blank(1) else ""
    ids, at = rows(s)
    keep = [k for k in range(len(ids)) if at[k] in (r.problem.fixed if r.problem.support is None else r.problem.support)]
    cols = [k for k, x in enumerate(labs) if x.startswith(lab)]
    v = r.reaction[at[keep]][:, cols] if keep else np.zeros((0, len(cols)))
    s.out("    NODE " + "".join(f"{labs[c]:>14s}" for c in cols))
    for k, row in zip(keep, v):
        s.out(f" {ids[k]:8d}" + "".join(f"{x:14.6g}" for x in row))
    s.out(" TOTAL   " + "".join(f"{x:14.6g}" for x in v.sum(axis=0)))


@command("PRNLD")
def _prnld(s, a):
    """The loads the elements put on the nodes: the reactions and the applied loads together."""
    r = current(s)
    if s.db.sel["ELEM"] != set(s.db.elems):
        raise Unsupported("PRNLD of a part of the elements is not supported yet")
    labs = forces_of(r)
    lab = a.label(1, *labs, "F", "M") if not a.blank(1) else ""
    cols = [k for k, x in enumerate(labs) if x.startswith(lab)]
    ids, at = rows(s)
    v = (r.reaction + r.applied)[at][:, cols]
    keep = np.abs(v).max(axis=1) > a.num(2, 1e-9) * np.abs(v).max() if len(v) else []
    s.out("    NODE " + "".join(f"{labs[c]:>14s}" for c in cols))
    for n, row in zip(np.array(ids)[keep], v[keep]):
        s.out(f" {n:8d}" + "".join(f"{x:14.6g}" for x in row))
    s.out(" TOTAL   " + "".join(f"{x:14.6g}" for x in v.sum(axis=0)))


@command("PRESOL")
def _presol(s, a):
    """Stresses at the nodes of every element, or the numbered results of beams, links and shells."""
    r, item = current(s), a.label(1)
    if item in ("SMISC", "NMISC", "LS", "LEPEL"):
        n = a.int(2)
        s.out(f"    ELEM {item + str(n):>14s}")
        for i in s.db.selected("ELEM"):
            v = r.table.get(i, {}).get(item, {}).get(n)
            if v is not None:
                s.out(f" {i:8d}{v:14.6g}")
        return
    if item not in ("S", "TF", "TG"):
        raise Unsupported(f"PRESOL,{item} is not available yet")
    from .topology import element_shape
    for i in s.db.selected("ELEM"):
        own = r.table.get(i, {}).get(item)
        if own is None:
            continue
        if item == "S":
            v, names = component(own[s.db.shell_layer] if isinstance(own, dict) else own, a.label(2, default=""))
        else:
            v, names = np.hstack([own, np.linalg.norm(own, axis=1)[:, None]]), [item + x for x in ("X", "Y", "Z", "SUM")]
        s.out(f" ELEMENT {i}\n    NODE " + "".join(f"{x:>14s}" for x in names))
        for n, row in zip(element_shape(s, i)[1], v):
            s.out(f" {n:8d}" + "".join(f"{x:14.6g}" for x in row))


def _sorted(s, ids, at):
    item, comp, order, kabs = s.db.nsort
    v = nodal(s, item, comp)[0][at, 0]
    k = np.argsort(np.abs(v) if kabs else v, kind="stable")
    k = k if order == 1 else k[::-1]
    return [ids[i] for i in k], at[k]


@command("NSORT")
def _nsort(s, a):
    """ORDER 0 descending, 1 ascending; KABS 1 sorts by absolute value."""
    s.db.nsort = (a.label(1), a.label(2), a.int(3, 0), a.int(4, 0) == 1)
    ids, at = _sorted(s, *rows(s))
    if not ids:
        raise ApdlError("NSORT: no selected node has results")
    v = nodal(s, s.db.nsort[0], s.db.nsort[1])[0][at, 0]
    k = [int(np.argmax(v)), int(np.argmin(v))]
    s.db.sorted = {"MAX": float(v[k[0]]), "MIN": float(v[k[1]]), "IMAX": float(ids[k[0]]), "IMIN": float(ids[k[1]])}


@command("NUSORT")
def _nusort(s, a):
    s.db.nsort = None


@command("FSUM")
def _fsum(s, a):
    """Sum of the forces the selected elements put on the selected nodes: here the reactions and applied loads there."""
    r = current(s)
    P = r.problem
    if set(P.ids) - s.db.sel["NODE"] and s.db.sel["ELEM"] != set(s.db.elems):
        raise Unsupported("FSUM of a part of the elements is not supported yet")
    if r.kind == "thermal":
        s.db.fsum = {"HEAT": float((r.reaction + r.applied)[rows(s)[1]].sum())}
        s.out(f" TOTAL HEAT FLOW = {s.db.fsum['HEAT']:.6g}")
        return
    f = r.forces()
    _ids, at = rows(s)
    total, moment = f[at, :3].sum(axis=0), np.cross(P.xyz[at], f[at, :3]).sum(axis=0)
    if f.shape[1] == 6:
        moment = moment + f[at, 3:].sum(axis=0)
    s.db.fsum = {k: float(v) for k, v in zip(("FX", "FY", "FZ", "MX", "MY", "MZ"), [*total, *moment])}
    s.out(" SUM OF FORCES " + "  ".join(f"{k} = {v:.6g}" for k, v in s.db.fsum.items()))
