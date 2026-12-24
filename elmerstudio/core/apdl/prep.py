"""PREP7, direct generation: nodes, elements, element types, materials, real constants, sections, archive blocks."""
from __future__ import annotations

import re

import numpy as np

from .commands import command
from .db import Element, Node, block_integers, rotation
from .elements import ElementType, element_name
from .values import ApdlError, Unsupported

MP_LABELS = ("EX", "EY", "EZ", "ALPX", "ALPY", "ALPZ", "CTEX", "CTEY", "CTEZ", "THSX", "THSY", "THSZ", "REFT", "PRXY", "PRYZ",
             "PRXZ", "NUXY", "NUYZ", "NUXZ", "GXY", "GYZ", "GXZ", "ALPD", "BETD", "DMPR", "DMPS", "MU", "DENS", "C", "ENTH",
             "KXX", "KYY", "KZZ", "HF", "EMIS", "QRATE", "VISC", "SONC", "RSVX", "RSVY", "RSVZ", "PERX", "PERY", "PERZ",
             "MURX", "MURY", "MURZ", "MGXX", "MGYY", "MGZZ", "LSST", "LSSM", "SBKX", "SBKY", "SBKZ", "DXX", "DYY", "DZZ",
             "CREF", "CSAT", "DAMP")
SAME = {"DAMP": "BETD"}                                                      # the older name of the stiffness multiplier


# --------------------------------------------------------------------------- nodes
def add_node(s, n: int, xyz, rot=None):
    s.db.nodes[n] = Node(np.asarray(xyz, float), rot)
    s.db.sel["NODE"].add(n)


@command("N")
def _n(s, a):
    if a.revision:                                         # the end mark of an NBLOCK: N,R5.3,LOC,-1,
        return
    n = a.int(1, 0) or max(s.db.nodes, default=0) + 1
    p = s.db.cs().to_global([a.num(i, 0.0) for i in (2, 3, 4)])
    ang = [a.num(i, 0.0) for i in (5, 6, 7)]
    add_node(s, n, p, rotation(*ang) if any(ang) else None)
    s.db.last_nodes = [*s.db.last_nodes, n][-2:]


@command("NDELE")
def _ndele(s, a):
    used = {n for e in s.db.elems.values() for n in e.nodes}
    for n in s.db.span(a, 1, "NODE"):
        if n in used:
            s.warn(f"NDELE: node {n} belongs to an element and stays")
            continue
        if s.db.on_solid("NODE", n):
            s.warn(f"NDELE: node {n} belongs to the mesh of the solid model and stays: clear it with VCLEAR, ACLEAR or LCLEAR")
            continue
        s.db.nodes.pop(n, None)
        s.db.sel["NODE"].discard(n)


@command("NMODIF")
def _nmodif(s, a):
    cs = s.db.cs()
    for n in s.db.pick(a, 1, "NODE"):
        p = cs.to_local(s.db.node_xyz(n))
        for k in range(3):
            p[k] = a.num(k + 2, p[k])
        s.db.nodes[n].xyz = cs.to_global(p)
        if any(not a.blank(i) for i in (5, 6, 7)):
            s.db.nodes[n].rot = rotation(*(a.num(i, 0.0) for i in (5, 6, 7)))


@command("NROTAT")
def _nrotat(s, a):
    """Turn the nodal axes into the active coordinate system."""
    cs = s.db.cs()
    for n in s.db.span(a, 1, "NODE"):
        r = cs.axes_at(s.db.node_xyz(n))
        s.db.nodes[n].rot = None if np.allclose(r, np.eye(3)) else r


@command("FILL")
def _fill(s, a):
    db, cs = s.db, s.db.cs()
    last = s.db.last_nodes
    if (a.blank(1) or a.blank(2)) and len(last) < 2:
        raise ApdlError("FILL needs two nodes, or two N commands before it")
    n1, n2 = a.int(1) if not a.blank(1) else last[0], a.int(2) if not a.blank(2) else last[1]
    if n1 == n2:
        raise ApdlError("FILL needs two different nodes")
    nfill = a.int(3, abs(n2 - n1) - 1)
    start, inc = a.int(4, 0), a.int(5, 0)
    if not start:
        start = n1 + (inc or (n2 - n1) // (nfill + 1))
    inc = inc or (n2 - n1) // (nfill + 1) or 1
    space = a.num(8, 1.0, True)
    d = np.array([space ** (k / nfill) if nfill else 1.0 for k in range(nfill + 1)])
    t = np.cumsum(d)[:-1] / d.sum()
    for j in range(max(1, a.int(6, 1))):
        off = j * a.int(7, 1)
        p, q = cs.to_local(db.node_xyz(n1 + off)), cs.to_local(db.node_xyz(n2 + off))
        for k in range(nfill):
            add_node(s, start + k * inc + off, cs.to_global(p + (q - p) * t[k]))


@command("NGEN")
def _ngen(s, a):
    cs, times, inc = s.db.cs(), a.int(1, 1), a.int(2, 0)
    base, space = s.db.span(a, 3, "NODE"), a.num(9, 1.0, True)
    d = np.array([a.num(i, 0.0) for i in (6, 7, 8)])
    for k in range(1, times):
        f = k if space == 1.0 else sum(space ** (i / max(1, times - 2)) for i in range(k))
        for n in base:
            add_node(s, n + k * inc, cs.to_global(cs.to_local(s.db.node_xyz(n)) + f * d), s.db.nodes[n].rot)


@command("NSYM")
def _nsym(s, a):
    cs, ax = s.db.cs(), "XYZ".index(a.label(1, "X", "Y", "Z", default="X"))
    for n in s.db.span(a, 3, "NODE"):
        p = cs.to_local(s.db.node_xyz(n))
        p[ax] = -p[ax]
        add_node(s, n + a.int(2, 0), cs.to_global(p))


@command("NLIST")
def _nlist(s, a):
    for n in (s.db.span(a, 1, "NODE") if len(a) else s.db.selected("NODE")):
        p = s.db.cs(0).to_local(s.db.node_xyz(n))
        s.out(f" {n:9d} {p[0]:14.6g} {p[1]:14.6g} {p[2]:14.6g}")


# --------------------------------------------------------------------------- element types and attributes
@command("ET")
def _et(s, a):
    t = a.int(1, 0) or max(s.db.types, default=0) + 1
    text = a.text(2) if not a.is_num(2) else str(a.int(2))
    if text in ("", "0"):
        s.db.types.pop(t, None)
        return
    name = element_name(text)
    s.db.types[t] = ElementType(name or text.upper(), {i - 2: a.int(i, 0) for i in range(3, 9) if not a.blank(i)})
    if name is None:
        raise Unsupported(f"element type {text.upper()} is not translated yet")


@command("KEYOPT")
def _keyopt(s, a):
    t = a.int(1)
    if t not in s.db.types:
        raise ApdlError(f"KEYOPT: element type {t} is not defined")
    s.db.types[t].keyopt[a.int(2)] = a.int(3, 0)


@command("ETDELE")
def _etdele(s, a):
    for t in (list(s.db.types) if a.raw(1).upper() == "ALL" else range(a.int(1), a.int(2, a.int(1)) + 1, max(1, a.int(3, 1)))):
        s.db.types.pop(t, None)


@command("ETLIST")
def _etlist(s, a):
    for t, e in sorted(s.db.types.items()):
        s.out(f" {t:6d}  {e.name}  " + " ".join(f"KEYOPT({k})={v}" for k, v in sorted(e.keyopt.items()) if v))


@command("ETBLOCK")
def _etblock(s, a):
    for ln in s.stmt.data[1:]:
        v = ln.split()
        if v[0] == "-1":
            break
        t, name = int(v[0]), element_name(v[1])
        s.db.types[t] = ElementType(name or v[1], {k: int(float(x)) for k, x in enumerate(v[2:], 1) if float(x)})
        if name is None:
            s.diag("error", f"element type {v[1]} is not translated yet", "unsupported")


@command("TYPE", "MAT", "REAL", "SECNUM", "ESYS")
def _attr(s, a):
    s.db.attr[a.name] = a.int(1, 0 if a.name == "ESYS" else 1)


# --------------------------------------------------------------------------- elements
def add_element(s, i, nodes, solid=None, **at):
    d = s.db.attr
    e = Element(at.get("type", d["TYPE"]), at.get("mat", d["MAT"]), at.get("real", d["REAL"]), at.get("sec", d["SECNUM"]),
                at.get("esys", d["ESYS"]), nodes, solid, sub=at.get("sub"))
    s.db.elems[i] = e
    s.db.sel["ELEM"].add(i)
    s.db.last_elem = i
    return e


@command("E", "EN")
def _e(s, a):
    if a.revision:                                         # EN,R5.5,ATTR,n,type,... then EN,R5.5,NODE,... of old archives
        raise Unsupported("element archives without EBLOCK (EN,R5.5,...) are not read: write the archive with CDWRITE,DB")
    k = 1 if a.name == "E" else 2
    i = (max(s.db.elems, default=0) + 1) if a.name == "E" else a.int(1)
    nodes = [a.int(j, 0) for j in range(k, len(a) + 1)]
    missing = [n for n in nodes if n and n not in s.db.nodes]
    if missing or not nodes:
        raise ApdlError(f"{a.name}: node {missing[0]} does not exist" if missing else f"{a.name} needs nodes")
    add_element(s, i, nodes)


@command("EMORE")
def _emore(s, a):
    e = s.db.elems.get(s.db.last_elem)
    if e is None:
        raise ApdlError("EMORE without an element before it")
    e.nodes += [0] * (-len(e.nodes) % 8) + [a.int(j, 0) for j in range(1, len(a) + 1)]


_BRICK_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
MID_EDGES = {"quad": (4, ((0, 1), (1, 2), (2, 3), (3, 0))), "tri": (3, ((0, 1), (1, 2), (2, 0))),
             "tet": (4, ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))), "hex": (8, _BRICK_EDGES), "line": (2, ((0, 1),))}


@command("EMID")
def _emid(s, a):
    """Adds midside nodes to the selected quadratic elements, or removes them.  Elements that share an edge share its node."""
    remove = a.label(1, "ADD", "REMOVE", "-1", default="ADD") != "ADD" if a.raw(1) != "-1" else True
    edges = a.label(2, "BOTH", "STRA", "CURV", default="BOTH")
    if edges != "BOTH" and remove:
        raise Unsupported(f"EMID,REMOVE,{edges} is not supported yet")
    db, middle, todo = s.db, {}, []
    for i, e in db.elems.items():
        sp = db.etype(e.type).spec
        if sp is None or sp.order != 2 or sp.shape not in MID_EDGES:
            continue
        n, pairs = MID_EDGES[sp.shape]
        e_nodes = e.nodes + [0] * (n + len(pairs) - len(e.nodes))
        if i in db.sel["ELEM"]:
            todo.append((e, n, pairs, e_nodes))
        for k, (p, q) in enumerate(pairs):
            if e_nodes[n + k] and e_nodes[p] != e_nodes[q]:
                middle[frozenset((e_nodes[p], e_nodes[q]))] = e_nodes[n + k]
    for e, n, pairs, nodes in todo:
        if remove:
            e.nodes = nodes[:n]
            continue
        for k, (p, q) in enumerate(pairs):
            p, q = nodes[p], nodes[q] or nodes[p]
            if nodes[n + k] or edges == "CURV":
                continue
            key = frozenset((p, q))
            if p == q:                                         # the edge of a collapsed element
                middle[key] = p
            elif key not in middle:
                m = middle[key] = max(db.nodes) + 1
                add_node(s, m, (db.node_xyz(p) + db.node_xyz(q)) / 2)
            nodes[n + k] = middle[key]
        e.nodes = nodes


@command("EGEN")
def _egen(s, a):
    db, times, ninc = s.db, a.int(1, 1), a.int(2, 0)
    if a.raw(3).startswith("-"):                           # the last |IEL1| elements
        ids = sorted(db.elems)[a.int(3):]
    else:
        ids = db.span(a, 3, "ELEM") if not a.blank(3) else sorted(db.elems)[-1:]
    inc = {"mat": a.int(6, 0), "type": a.int(7, 0), "real": a.int(8, 0), "esys": a.int(9, 0)}
    einc = a.int(10, 0)
    for k in range(1, times):
        for i in ids:
            e = db.elems[i]
            nodes = [n + k * ninc if n else 0 for n in e.nodes]
            bad = [n for n in nodes if n and n not in db.nodes]
            if bad:
                raise ApdlError(f"EGEN: node {bad[0]} does not exist")
            add_element(s, i + k * einc if einc else max(db.elems) + 1, nodes, sec=e.sec, sub=e.sub,
                        **{t: getattr(e, t) + k * v for t, v in inc.items()})


@command("EDELE")
def _edele(s, a):
    for i in s.db.span(a, 1, "ELEM"):
        if s.db.on_solid("ELEM", i):
            s.warn(f"EDELE: element {i} meshes the solid model and stays: clear it with VCLEAR, ACLEAR or LCLEAR")
            continue
        s.db.elems.pop(i, None)
        s.db.sel["ELEM"].discard(i)


@command("EMODIF")
def _emodif(s, a):
    for i in s.db.pick(a, 1, "ELEM"):
        e = s.db.elems[i]
        if a.is_num(2):
            for k in range(3, len(a) + 1):
                p = a.int(2) + k - 3
                e.nodes[p - 1:p] = [a.int(k)]
        else:
            t = {"MAT": "mat", "TYPE": "type", "REAL": "real", "ESYS": "esys", "SECNUM": "sec"}[
                a.label(2, "MAT", "TYPE", "REAL", "ESYS", "SECNUM")]
            setattr(e, t, a.int(3, s.db.attr[{"sec": "SECNUM"}.get(t, t.upper())]))


@command("ELIST")
def _elist(s, a):
    for i in (s.db.span(a, 1, "ELEM") if len(a) else s.db.selected("ELEM")):
        e = s.db.elems[i]
        s.out(f" {i:8d} {e.mat:4d} {e.type:4d} {e.real:4d} {e.esys:4d} {e.sec:4d}  " + "".join(f"{n:8d}" for n in e.nodes))


# --------------------------------------------------------------------------- materials
@command("MP")
def _mp(s, a):
    lab, m = a.label(1, *MP_LABELS), a.int(2, 1)
    if a.raw(3).upper() in ("", "DELE"):
        raise ApdlError("MP needs a value")
    c = [a.num(i, 0.0) for i in range(3, 8)]
    s.db.mat(m)[SAME.get(lab, lab)] = ("poly", c) if any(c[1:]) else c[0]


@command("MPTEMP")
def _mptemp(s, a):
    v = [a.num(i, 0.0) for i in range(2, len(a) + 1)]
    if a.blank(1) or a.int(1, 0) == 0:
        s.db.mptemp = {}
        return
    if a.revision:                                         # MPTEMP,R5.0,count,first,t1,t2,...
        a.f.pop(0)
        v = v[1:]
    for k, t in enumerate(v):
        s.db.mptemp[a.int(1) + k] = t


@command("MPDATA")
def _mpdata(s, a):
    if a.revision:                                         # MPDATA,R5.0,count,label,material,first,c1,...
        a.f.pop(0)
    lab, m, first = a.label(1, *MP_LABELS), a.int(2, 1), a.int(3, 1)
    lab = SAME.get(lab, lab)
    cur = s.db.mat(m).get(lab)
    table = dict(cur[1]) if isinstance(cur, tuple) and cur[0] == "table" else {}
    for k in range(4, len(a) + 1):
        t = s.db.mptemp.get(first + k - 4)
        if t is None:
            raise ApdlError(f"MPDATA: temperature {first + k - 4} is not defined with MPTEMP")
        table[t] = a.num(k, 0.0)
    s.db.mat(m)[lab] = ("table", table) if len(table) > 1 else next(iter(table.values()), 0.0)


@command("MPDELE")
def _mpdele(s, a):
    lab = a.label(1, "ALL", *MP_LABELS)
    mats = list(s.db.mats) if a.raw(2).upper() == "ALL" else range(a.int(2), a.int(3, a.int(2)) + 1, max(1, a.int(4, 1)))
    for m in mats:
        if m in s.db.mats:
            s.db.mats[m] = {} if lab == "ALL" else {k: v for k, v in s.db.mats[m].items() if k != lab}


@command("MPCOPY")
def _mpcopy(s, a):
    if a.int(2) not in s.db.mats:
        raise ApdlError(f"MPCOPY: material {a.int(2)} is not defined")
    s.db.mats[a.int(3)] = dict(s.db.mats[a.int(2)])


@command("MPCHG")
def _mpchg(s, a):
    for i in s.db.pick(a, 2, "ELEM"):
        s.db.elems[i].mat = a.int(1)


@command("MPLIST")
def _mplist(s, a):
    for m, props in sorted(s.db.mats.items()):
        for lab, v in props.items():
            s.out(f" material {m:5d}  {lab:<5s} {v if isinstance(v, float) else v[1]}")


@command("TREF", "TOFFST")
def _tref(s, a):
    setattr(s.db, a.name.lower(), a.num(1, 0.0))


# --------------------------------------------------------------------------- real constants
@command("R")
def _r(s, a):
    n = s.db.last_real = a.int(1, 1)
    s.db.reals[n] = [a.num(i, 0.0) for i in range(2, 8)]


@command("RMORE")
def _rmore(s, a):
    if s.db.last_real not in s.db.reals:
        raise ApdlError("RMORE without R")
    r = s.db.reals[s.db.last_real]
    r += [0.0] * (-len(r) % 6) + [a.num(i, 0.0) for i in range(1, 7)]


@command("RMODIF")
def _rmodif(s, a):
    r, at = s.db.reals.setdefault(a.int(1), [0.0] * 6), a.int(2, 1)
    for i in range(3, len(a) + 1):
        k = at + i - 4
        r += [0.0] * (k + 1 - len(r))
        r[k] = a.num(i, 0.0)


@command("RDELE")
def _rdele(s, a):
    for n in (list(s.db.reals) if a.raw(1).upper() == "ALL" else range(a.int(1), a.int(2, a.int(1)) + 1, max(1, a.int(3, 1)))):
        s.db.reals.pop(n, None)


@command("RLIST")
def _rlist(s, a):
    for n, r in sorted(s.db.reals.items()):
        s.out(f" {n:6d}  " + " ".join(f"{v:.6g}" for v in r))


@command("RLBLOCK")
def _rlblock(s, a):
    """Two format lines, then per set: number, count and six values, followed by lines of seven."""
    lines = s.stmt.data[2:]
    m = re.search(r"\(\s*2i(\d+)\s*,\s*6g(\d+)", s.stmt.data[0], re.IGNORECASE)
    if not m:
        raise ApdlError(f"RLBLOCK: format {s.stmt.data[0].strip()} is not (2i..,6g..)")
    wi, wg = int(m.group(1)), int(m.group(2))
    i = 0
    while i < len(lines):
        ln, i = lines[i], i + 1
        n, count = int(ln[:wi]), int(ln[wi:2 * wi])
        text = ln[2 * wi:]
        while len(text.rstrip()) < count * wg - wg + 1 and i < len(lines):
            text, i = text.rstrip("\n").ljust(max(6 * wg, len(text))) + lines[i], i + 1
        s.db.reals[n] = [float(text[k * wg:(k + 1) * wg] or 0) for k in range(count)]


# --------------------------------------------------------------------------- sections
@command("SECTYPE")
def _sectype(s, a):
    n = s.db.last_sec = a.int(1, 0) or max(s.db.sections, default=0) + 1
    s.db.sections[n] = {"type": a.label(2), "sub": a.label(3), "name": a.text(4), "data": [], "offset": ("CENT", 0.0, 0.0)}


def _section(s):
    if s.db.last_sec not in s.db.sections:
        raise ApdlError("SECTYPE must come first")
    return s.db.sections[s.db.last_sec]


@command("SECDATA")
def _secdata(s, a):
    _section(s)["data"].append([a.num(i, 0.0) for i in range(1, 13)])


@command("SECOFFSET")
def _secoffset(s, a):
    if _section(s)["type"] == "PIPE":                          # the two offsets come first
        _section(s)["offset"] = ("USER", a.num(1, 0.0), a.num(2, 0.0))
        return
    _section(s)["offset"] = (a.label(1, "CENT", "SHRC", "ORIGIN", "USER", "TOP", "MID", "BOT", default="CENT"),
                             a.num(2, 0.0), a.num(3, 0.0))


@command("SLIST")
def _slist(s, a):
    """Sections, with the properties calculated for those of beams."""
    from .section import of
    n1 = a.int(1, 0)
    for n, sec in sorted(s.db.sections.items()):
        if n1 and not n1 <= n <= (a.int(2, n1) or n1):
            continue
        s.out(f" SECTION ID NUMBER {n}  TYPE {sec['type']}  SUBTYPE {sec['sub']}  NAME {sec['name']}")
        if sec["type"] in ("BEAM", "PIPE"):
            p = of(sec)
            for name, v in (("AREA", p.A), ("IYY", p.Iy), ("IYZ", p.Iyz), ("IZZ", p.Iz), ("TORSION CONSTANT", p.J), ("CENTROID Y", p.cy),
                            ("CENTROID Z", p.cz), ("SHEAR CENTER Y", p.cy + p.sy), ("SHEAR CENTER Z", p.cz + p.sz),
                            ("SHEAR CORRECTION-XY", p.ky), ("SHEAR CORRECTION-XZ", p.kz)):
                s.out(f"   {name:20s} = {v:.6g}")
        else:
            for r in sec["data"]:
                s.out("   " + " ".join(f"{v:.6g}" for v in r))


@command("SECCONTROL")
def _seccontrol(s, a):
    v = [a.num(i, 0.0) for i in range(1, 9)]
    if any(v):
        raise Unsupported("SECCONTROL overrides the section's stiffness or adds mass, which is not translated yet")


@command("SECBLOCK")
def _secblock(s, a):
    rows = [ln.replace(",", " ").split() for ln in s.stmt.data if not ln.lstrip().startswith("(")]
    _section(s)["data"] += [[float(x) for x in r] for r in rows]


@command("SECDELETE")
def _secdelete(s, a):
    for n in (list(s.db.sections) if a.raw(1).upper() == "ALL" else range(a.int(1), a.int(2, a.int(1)) + 1)):
        s.db.sections.pop(n, None)


# --------------------------------------------------------------------------- archive blocks
@command("NBLOCK")
def _nblock(s, a):
    """A format line such as (3i9,6e21.13e3), then number, solid model reference, line position, x, y, z, angles."""
    m = re.match(r"\s*\(\s*(\d+)i(\d+)\s*,\s*(\d+)e(\d+)", s.stmt.data[0], re.IGNORECASE) if s.stmt.data else None
    if not m:
        raise ApdlError("NBLOCK: the format line is not of the form (3i9,6e21.13e3)")
    ni, wi, nf, wf = (int(v) for v in m.groups())
    for ln in s.stmt.data[1:]:
        n = int(ln[:wi])
        if n < 0:
            break
        text = ln[ni * wi:]
        v = [float(text[k * wf:(k + 1) * wf]) if text[k * wf:(k + 1) * wf].strip() else 0.0 for k in range(nf)]
        v += [0.0] * (6 - len(v))
        add_node(s, n, v[:3], rotation(*v[3:6]) if any(v[3:6]) else None)


@command("EBLOCK")
def _eblock(s, a):
    if a.label(2) != "SOLID":
        raise Unsupported("EBLOCK without the key SOLID (the short form) is not read")
    fields = block_rows(s.stmt.data)
    k = 0
    while k < len(fields):
        r = fields[k]
        k += 1
        if r[0] == -1:
            break
        mat, typ, real, sec, esys, death, _sm, _shape, count, _x, num = r[:11]
        nodes = r[11:]
        while len(nodes) < count and k < len(fields):
            nodes, k = nodes + fields[k], k + 1
        e = add_element(s, num, nodes[:count], type=typ, mat=mat, real=real, sec=sec, esys=esys)
        e.alive = not death


def block_rows(lines: list[str]) -> list[list[int]]:
    return [block_integers([lines[0], ln]) for ln in lines[1:]]


@command("NUMOFF", "DOF", "SHPP")
def _archive_settings(s, a):
    if a.name == "NUMOFF":
        lab, off = a.label(1, "NODE", "ELEM", "KP", "LINE", "AREA", "VOLU", "MAT", "TYPE", "REAL", "CSYS", "SECN", "CP", "CE",
                           default="NODE"), a.int(2, 0)
        have = {"NODE": s.db.nodes, "ELEM": s.db.elems, "MAT": s.db.mats, "TYPE": s.db.types, "REAL": s.db.reals}.get(lab)
        # an archive raises the numbers above those already in use; an empty model has nothing to raise
        if off and (have or lab in ("KP", "LINE", "AREA", "VOLU") and any(True for _ in s.db.all_ids(lab))):
            raise Unsupported("NUMOFF on a model that already has entities is not supported yet")



_TWINS = {"PLANE55": "PLANE182", "PLANE77": "PLANE183", "PLANE35": "PLANE2", "SOLID70": "SOLID185", "SOLID278": "SOLID185",
          "SOLID90": "SOLID186", "SOLID279": "SOLID186", "SOLID87": "SOLID187", "SOLID291": "SOLID187", "SHELL57": "SHELL181",
          "LINK32": "LINK1", "LINK33": "LINK180", "MASS71": "MASS21"}
_BACK = {"PLANE182": "PLANE55", "PLANE42": "PLANE55", "PLANE183": "PLANE77", "PLANE82": "PLANE77", "PLANE2": "PLANE35",
         "SOLID185": "SOLID70", "SOLID45": "SOLID70", "SOLID186": "SOLID90", "SOLID95": "SOLID90", "SOLID187": "SOLID87",
         "SOLID92": "SOLID87", "SHELL181": "SHELL57", "SHELL63": "SHELL57", "LINK1": "LINK32", "LINK8": "LINK33", "LINK180": "LINK33",
         "MASS21": "MASS71"}


@command("ETCHG")
def _etchg(s, a):
    """From thermal to structural elements (TTS) and back (STT)."""
    how = a.label(1, "ETI", "ITE", "TTE", "TTS", "STT", "MTT", "FTS", "ETS")
    if how not in ("TTS", "STT"):
        raise Unsupported(f"ETCHG,{how} is not supported yet")
    for t, e in s.db.types.items():
        to = (_TWINS if how == "TTS" else _BACK).get(e.name)
        if to is None:
            continue
        if e.name in ("PLANE82", "PLANE42", "PLANE182", "PLANE183") and e.k(3) == 2:
            e.keyopt[3] = 0                                                  # plane strain: no thickness for the heat, either
        flat = e.k(3) if to.startswith("PLANE") else 0
        s.db.types[t] = ElementType(to, {3: flat} if flat else {})
        s.out(f" element type {t}: {e.name} is now {to}; check its KEYOPTs, materials and real constants")
