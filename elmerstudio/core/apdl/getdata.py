"""*GET, *VGET, *VPUT and the get functions such as NX(5) and NODE(x,y,z)."""
from __future__ import annotations

import numpy as np

from .commands import command
from .interp import _store
from .post import current, nodal
from .values import ApdlError, Unsupported

ENTITY = {"NODE": "NODE", "ELEM": "ELEM", "KP": "KP", "LINE": "LINE", "AREA": "AREA", "VOLU": "VOLU"}
_SELECT_FN = {"NSEL": "NODE", "ESEL": "ELEM", "KSEL": "KP", "LSEL": "LINE", "ASEL": "AREA", "VSEL": "VOLU"}
_NEXT_FN = {"NDNEXT": "NODE", "ELNEXT": "ELEM", "KPNEXT": "KP", "LSNEXT": "LINE", "ARNEXT": "AREA", "VLNEXT": "VOLU"}


def _result(s, n: int, item: str, comp: str) -> float:
    ids = current(s).problem.ids
    if n not in ids:
        raise ApdlError(f"node {n} has no results")
    v, _names = nodal(s, item, comp)
    if v.shape[1] != 1:
        raise ApdlError(f"{item},{comp}: name one component")
    return float(v[ids.index(n), 0])


def get_function(s, name: str, args: list):
    db = s.db
    n = int(round(args[0])) if args and isinstance(args[0], float) else 0
    if name in _SELECT_FN:
        kind = _SELECT_FN[name]
        return float((n in db.sel[kind]) - (n not in db.sel[kind])) if db.exists(kind, n) else 0.0
    if name in _NEXT_FN:
        return float(min((i for i in db.sel[_NEXT_FN[name]] if i > n), default=0))
    if name in ("NX", "NY", "NZ", "KX", "KY", "KZ", "CENTRX", "CENTRY", "CENTRZ"):
        kind = {"N": "NODE", "K": "KP", "C": "ELEM"}[name[0]]
        return float(db.location(kind, n)["XYZ".index(name[-1])])
    if name in ("NODE", "KP"):
        p = db.cs().to_global([a or 0.0 for a in (args + [0.0] * 3)[:3]])
        sel = db.selected(name)
        if not sel:
            return 0.0
        d = [np.linalg.norm(db.location(name, i) - p) for i in sel]
        return float(sel[int(np.argmin(d))])
    if name in ("DISTND", "DISTKP"):
        kind = "NODE" if name == "DISTND" else "KP"
        return float(np.linalg.norm(db.location(kind, int(args[1])) - db.location(kind, n)))
    if name in ("NNEAR", "KNEAR"):
        kind = "NODE" if name == "NNEAR" else "KP"
        p = db.location(kind, n)
        return float(min((i for i in db.sel[kind] if i != n), key=lambda i: np.linalg.norm(db.location(kind, i) - p), default=0))
    if name == "NELEM":
        nodes, k = db.elems[n].nodes, int(args[1])
        return float(nodes[k - 1]) if 0 < k <= len(nodes) else 0.0
    if name in ("UX", "UY", "UZ"):
        return _result(s, n, "U", name[1])
    if name in ("ROTX", "ROTY", "ROTZ"):
        return _result(s, n, "ROT", name[3])
    if name == "TEMP":
        return _result(s, n, "TEMP", "")
    return None


def fetch(s, entity: str, n: int, item1: str, it1, item2: str, it2):
    db = s.db
    if entity in ENTITY and n == 0:
        kind = ENTITY[entity]
        sel = db.selected(kind)
        if item1 == "COUNT":
            return float(len(sel))
        if item1 == "NUM":
            what = str(it1)
            every = sorted(db.all_ids(kind))
            return float({"MAX": sel[-1] if sel else 0, "MIN": sel[0] if sel else 0, "MAXD": every[-1] if every else 0,
                          "MIND": every[0] if every else 0}[what])
        if item1 in ("MXLOC", "MNLOC") and sel:
            v = [db.cs().to_local(db.location(kind, i))["XYZ".index(str(it1))] for i in sel]
            return float(max(v) if item1 == "MXLOC" else min(v))
        if item1 in ("LENG", "AREA", "VOLU", "CENT") and kind in getattr(db, "geomsum", {}):    # after LSUM, ASUM, VSUM
            total, c = db.geomsum[kind]
            return float(c["XYZ".index(str(it1))]) if item1 == "CENT" else float(total)
    elif entity == "NODE":
        if item1 == "LOC":
            return float(db.cs().to_local(db.node_xyz(n))["XYZ".index(str(it1))])
        if item1 == "RF":
            r = current(s)
            if (str(it1) == "HEAT") != (r.kind == "thermal"):
                raise ApdlError(f"these results have no reaction {it1}")
            return float(r.reaction[r.problem.ids.index(n), 0 if it1 == "HEAT" else "XYZ".index(str(it1)[-1]) + 3 * (str(it1)[0] == "M")])
        if item1 == "NXTH":
            return get_function(s, "NDNEXT", [float(n)])
        if item1 == "NSEL":
            return get_function(s, "NSEL", [float(n)])
        if item1 in ("TEMP", "NTEMP"):
            return _result(s, n, "TEMP", "")
        if item1 in ("U", "S", "ROT", "TF", "TG", "V", "A"):
            return _result(s, n, item1, str(it1) if isinstance(it1, str) else f"{it1:g}")
    elif entity == "ELEM":
        e = db.elems.get(n)
        if e is None:
            raise ApdlError(f"element {n} does not exist")
        if item1 == "NODE":
            return float(e.nodes[int(it1) - 1]) if 0 < int(it1) <= len(e.nodes) else 0.0
        if item1 == "ETAB":
            from .etable import column
            return column(s, str(it1)).get(n, 0.0)
        if item1 in ("SMISC", "NMISC", "LS", "LEPEL"):
            v = current(s).table.get(n, {}).get(item1, {}).get(int(it1))
            if v is None:
                raise Unsupported(f"element {n} has no result {item1},{it1}")
            return float(v)
        if item1 == "CENT":
            return float(db.location("ELEM", n)["XYZ".index(str(it1))])
        if item1 == "ATTR":
            return float({"MAT": e.mat, "TYPE": e.type, "REAL": e.real, "ESYS": e.esys, "SECN": e.sec}[str(it1)])
        if item1 == "NXTH":
            return get_function(s, "ELNEXT", [float(n)])
    elif entity in ("KP", "KPOI") and item1 == "LOC":
        return float(db.cs().to_local(db.location("KP", n))["XYZ".index(str(it1))])
    elif entity in ("LINE", "AREA", "VOLU", "KP") and n and db.solid is not None:
        m = db.solid
        if item1 in ("LENG", "AREA", "VOLU") and item1[:4] == {"LINE": "LENG"}.get(entity, entity):
            return m.measure(entity, n)
        if item1 == "KP" and entity == "LINE":
            return float(m.kps(n)[int(it1) - 1])
        if item1 == "CENT":
            return float(np.array(m.occ.getCenterOfMass(*m.dt(entity, n)))["XYZ".index(str(it1))])
        if item1 == "ATTR":
            what = str(it1)
            rec = m.mesh.get((entity, n), {"nodes": [], "elems": [], "cells": []})
            if what in ("NNOD", "NELM", "NDIV"):
                return float(len(rec[{"NNOD": "nodes", "NELM": "elems", "NDIV": "cells"}[what]]))
            return float(m.attribute(entity, n, {"SECN": "SECNUM"}.get(what, what)))
        if item1 == "NXTH":
            return float(min((i for i in db.sel[entity] if i > n), default=0))
        if item1 == {"LINE": "LSEL", "AREA": "ASEL", "VOLU": "VSEL", "KP": "KSEL"}[entity]:
            return get_function(s, item1, [float(n)])
        if item1 == "LOOP" and entity == "AREA" and item2 == "LINE":
            return float(m.loops(n)[int(it1) - 1][int(it2) - 1][0])
    elif entity == "SORT":
        return db.sorted[item1]
    elif entity == "SSUM":
        if str(it1) not in db.ssum:
            raise ApdlError(f"*GET,,SSUM: there is no sum of '{it1}': issue SSUM first")
        return db.ssum[str(it1)]
    elif entity == "FSUM":
        return db.fsum[str(it1)]
    elif entity == "MODE" and item1 in ("PFACT", "EFFM", "GENM", "DAMP", "MCOEF"):
        from . import modal
        M = modal.modes_of(s, f"*GET,,MODE,{n},{item1}")
        have = s.db.modal.get("spectrum")
        if not 0 < n <= len(M.freqs):
            raise ApdlError(f"*GET: there is no mode {n}")
        if item1 == "GENM":
            return 1.0
        if item1 == "DAMP":
            return float(modal.ratios(s, M)[n - 1])
        if item1 == "MCOEF" or it1 != "DIREC":
            if have is None:
                raise ApdlError(f"*GET,,MODE,{n},{item1} needs a direction (DIREC,X) or a response spectrum solved before")
            return float(have.cache[item1][n - 1])
        g = float(M.factor(str(item2))[n - 1])
        return g if item1 == "PFACT" else g * g
    elif entity == "MODE" and item1 == "STAB":
        r = current(s)
        if r.stability and 0 < n <= len(r.stability):
            return r.stability[n - 1]
    elif entity == "MODE":
        r = current(s)
        if item1 == "FREQ" and 0 < n <= len(r.freqs):
            return float(r.freqs[n - 1])
    elif entity == "ACTIVE":
        if item1 == "ROUT":
            return float({"": 0, "PREP7": 17, "SOLU": 21, "POST1": 31, "POST26": 36}.get(s.routine, 0))
        if item1 == "CSYS":
            return float(db.active)
        if item1 == "SET" and it1 == "NSET":
            return float(sum(r.sets() for r in s.solutions[s.db.first:]))
        if item1 == "SET" and it1 in ("TIME", "FREQ"):
            return float(current(s).time)
        if item1 in ("MAT", "TYPE", "REAL", "ESYS"):
            return float(db.attr[item1])
        if item1 == "JOBNAM":
            return s.jobname
    elif entity in MATERIAL_ITEMS and n:
        v = db.mats.get(n, {}).get(entity)
        if isinstance(v, float):
            return v
    raise Unsupported(f"*GET of {entity},{n or ''},{item1},{it1 if it1 is not None else ''} is not supported yet")


MATERIAL_ITEMS = ("EX", "EY", "EZ", "PRXY", "NUXY", "GXY", "DENS", "ALPX", "KXX", "C", "HF")


def _plain(a, i):
    """An item field: a label stays a label also when a parameter has the same name."""
    raw = a.raw(i).upper()
    if raw in ("", "X", "Y", "Z", "XY", "YZ", "XZ", "SUM", "EQV", "MAX", "MIN", "MAXD", "MIND", "COUNT", "FX", "FY", "FZ"):
        return raw
    v = a.value(i)
    return a.label(i) if a.field(i).expr is None or not a.is_num(i) else v


@command("*GET")
def _get(s, a):
    entity = a.label(2)
    n = 0 if a.blank(3) else a.int(3, 0)
    named = entity == "SSUM" or a.label(4, default="") == "ETAB"             # the label of a table item, never a parameter
    v = fetch(s, entity, n, a.label(4), a.label(5) if named else _plain(a, 5) or None, a.label(6), _plain(a, 7) or None)
    t = a.field(1).expr
    if t is None or not hasattr(t, "name"):
        raise ApdlError(f"*GET: '{a.raw(1)}' is not a parameter name")
    s.par.assign(t.name, t.args, [v])


@command("*VGET")
def _vget(s, a):
    kind = a.label(2, *ENTITY)
    n1, item, it1 = a.int(3, 1), a.label(4), _plain(a, 5) or None
    last = max(s.db.all_ids(kind), default=0)
    count = s.vec["len"][0] if s.vec["len"] else last - n1 + 1
    out = np.zeros(max(0, count))
    for k in range(len(out)):
        i = n1 + k
        if s.db.exists(kind, i):
            if item in ("NSEL", "ESEL", "KSEL", "LSEL", "ASEL", "VSEL"):
                out[k] = 1.0 if i in s.db.sel[kind] else -1.0
            elif item in ("NLIST", "ELIST", "KLIST", "LLIST", "ALIST", "VLIST"):
                sel = s.db.selected(kind)
                out = np.array((sel + [0] * count)[:count], float)
                break
            else:
                out[k] = fetch(s, kind, i, item, it1, "", None)
    _store(s, a.field(1), out)
