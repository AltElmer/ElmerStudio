"""SOLUTION: constraints, forces, surface and body loads, analysis settings, load steps."""
from __future__ import annotations

import copy

import numpy as np

from .commands import command
from .elements import DOF_LABELS, FORCE_OF
from .topology import element_faces, exterior_faces
from .values import ApdlError, TableRef, Unsupported

U, ROT = ("UX", "UY", "UZ"), ("ROTX", "ROTY", "ROTZ")
FORCES = tuple(FORCE_OF.values()) + ("CHRG",)
SURFACE = ("PRES", "CONV", "HFLUX", "RAD", "RDSF", "FSI", "IMPD", "SHLD", "MXWF", "INF", "CHRGS", "MCI", "DFLUX", "SELV")


def _allowed(s, labels):
    return [x for x in labels if s.db.dofsel is None or x in s.db.dofsel]


def node_dofs(s) -> dict[int, set]:
    """Degrees of freedom each node has through its elements."""
    out: dict = {}
    for e in s.db.elems.values():
        labs = s.db.etype(e.type).dofs()
        for k, ax in zip(e.sub.at, e.sub.axis) if e.sub is not None else ():
            out.setdefault(e.nodes[k], set()).add((U + ROT)[ax])
        for n in e.nodes:
            if n:
                out.setdefault(n, set()).update(labs)
    return out


def _accumulate(s, group, old, new):
    how, fact = s.db.cum.get(group, ("REPL", 1.0))
    if isinstance(new, TableRef):
        if how == "ADD" or fact != 1.0:
            raise Unsupported("accumulating a tabular load")
        return new
    new = new * fact
    if how == "IGNO" and old is not None:
        return old
    return new + (old or 0.0) if how == "ADD" and not isinstance(old, TableRef) else new


# --------------------------------------------------------------------------- nodal loads
@command("D")
def _d(s, a):
    first = a.label(2)
    extra = [a.label(i) for i in range(7, 12) if not a.blank(i)]
    value = a.load(3, 0.0)
    imag = a.num(4, 0.0)
    nodes = s.db.span_of(a, 1, 5, 6, "NODE")
    dofs = node_dofs(s) if first in ("ALL", "") else None
    for n in nodes:
        if first in ("ALL", ""):
            labs = [x for x in DOF_LABELS if x in dofs.get(n, U + ROT)]
        else:
            labs = [first] + extra
        for lab in _allowed(s, labs):
            if lab not in DOF_LABELS:
                raise ApdlError(f"D: '{lab}' is not a degree of freedom")
            old = s.db.d.get(n, {}).get(lab)
            s.db.d.setdefault(n, {})[lab] = _accumulate(s, "D", old, value)
            s.db.di.pop((n, lab), None)
            if imag:
                s.db.di[n, lab] = imag


@command("F")
def _f(s, a):
    lab = a.label(2, *FORCES)
    for n in s.db.span_of(a, 1, 5, 6, "NODE"):
        s.db.fi.pop((n, lab), None)
        if a.num(4, 0.0):
            s.db.fi[n, lab] = a.num(4)
        old = s.db.f.get(n, {}).get(lab)
        s.db.f.setdefault(n, {})[lab] = _accumulate(s, "F", old, a.load(3, 0.0))


@command("DDELE", "FDELE")
def _dele(s, a):
    table = s.db.d if a.name == "DDELE" else s.db.f
    lab = a.label(2, default="ALL")
    for n in s.db.span_of(a, 1, 3, 4, "NODE"):
        if lab == "ALL":
            table.pop(n, None)
        else:
            table.get(n, {}).pop(lab, None)


@command("DCUM", "FCUM", "SFCUM", "BFCUM")
def _cum(s, a):
    if a.name in ("SFCUM", "BFCUM"):
        group, how, fact = a.name[:2] + ":" + a.label(1, default="ALL"), a.label(2, "REPL", "ADD", "IGNO", default="REPL"), a.num(3, 1.0, True)
    else:
        group, how, fact = a.name[0], a.label(1, "REPL", "ADD", "IGNO", default="REPL"), a.num(2, 1.0, True)
    s.db.cum[group] = (how, fact)


@command("DSYM")
def _dsym(s, a):
    """Symmetry or antisymmetry on the selected nodes, normal to an axis of a coordinate system."""
    kind, ax, cs = a.label(1, "SYMM", "ASYM"), "XYZ".index(a.label(2, "X", "Y", "Z", default="X")), s.db.cs(a.int(3, 0))
    dofs = node_dofs(s)
    for n in s.db.selected("NODE"):
        r = cs.axes_at(s.db.node_xyz(n))
        if not np.allclose(r, np.eye(3)):
            s.db.nodes[n].rot = r
        t = [k for k in range(3) if k != ax]
        labs = [U[ax]] + [ROT[k] for k in t] if kind == "SYMM" else [U[k] for k in t] + [ROT[ax]]
        for lab in labs:
            if lab in dofs.get(n, ()):
                s.db.d.setdefault(n, {})[lab] = 0.0


@command("DLIST", "FLIST")
def _list(s, a):
    for n, v in sorted((s.db.d if a.name == "DLIST" else s.db.f).items()):
        for lab, x in v.items():
            s.out(f" {n:9d}  {lab:<5s} {x if isinstance(x, TableRef) else format(x, '14.6g')}")


# --------------------------------------------------------------------------- surface loads: (element, face) -> label -> values
# a value is a number, a table, or {node: number} when it varies over the face
@command("SFGRAD")
def _sfgrad(s, a):
    """A slope that is added to every surface load given while it is active."""
    if a.raw(1).upper() == "STAT":
        s.out(f" SFGRAD {s.db.an.get('sfgrad') or 'not active'}")
    elif a.blank(1) or not a.num(5, 0.0):
        s.db.an.pop("sfgrad", None)
    else:
        s.db.an["sfgrad"] = (a.label(1, *SURFACE), a.int(2, 0), "XYZ".index(a.label(3, "X", "Y", "Z", default="X")), a.num(4, 0.0),
                             a.num(5))


def gradient(s, lab):
    """What SFGRAD adds at a point, or None."""
    g = s.db.an.get("sfgrad")
    if not g or g[0] != lab:
        return None
    if lab == "CONV":
        raise Unsupported("SFGRAD of the bulk temperature (CONV) is not supported yet")
    cs = s.db.cs(g[1])
    return lambda x: g[4] * (cs.to_local(x)[g[2]] - g[3])


def _graded(s, lab, value, nodes):
    g = gradient(s, lab)
    if g is None or isinstance(value, TableRef):
        return value
    return {n: (value[n] if isinstance(value, dict) else value) + g(s.db.nodes[n].xyz) for n in nodes}


@command("SF")
def _sf(s, a):
    """On every outside face of the selected elements whose nodes are all in the set."""
    lab = a.label(2, *SURFACE)
    nodes = set(s.db.pick(a, 1, "NODE"))
    v = (a.load(3, 0.0), a.load(4, 0.0))
    hit = [(i, k) for i, k, f in exterior_faces(s, s.db.sel["ELEM"]) if set(f) <= nodes]
    if not hit:
        s.warn("SF: no element face has all its nodes in the set; the load is applied nowhere")
    for key in hit:
        s.db.sfe.setdefault(key, {})[lab] = (_graded(s, lab, v[0], element_faces(s, key[0])[key[1] - 1]), v[1])


@command("SFE")
def _sfe(s, a):
    lab, kval = a.label(3, *SURFACE), a.int(4, 0)
    face = a.int(2, 1)
    v = a.load(5, 0.0)
    if lab == "SELV":
        if isinstance(v, TableRef) or kval == 2:
            raise Unsupported("SFE,,,SELV with a table or an imaginary part is not supported yet")
        for i in s.db.pick(a, 1, "ELEM"):
            if s.db.etype(s.db.elems[i].type).spec.family == "super":
                s.db.sfe.setdefault((i, face), {})[lab] = (v, 0.0)
        return
    varies = any(not a.blank(i) and a.num(i) != a.num(5) for i in (6, 7, 8))
    for i in s.db.pick(a, 1, "ELEM"):
        if s.db.etype(s.db.elems[i].type).spec.family not in ("beam", "link") and face > len(element_faces(s, i)):
            raise ApdlError(f"SFE: element {i} has no face {face}")
        old = s.db.sfe.setdefault((i, face), {}).get(lab, (0.0, 0.0))
        s.db.sfe[(i, face)][lab] = (old[0], v) if kval == 2 and lab == "CONV" else (_over_face(s, a, i, face, lab, v, varies), old[1])


def _over_face(s, a, i, face, lab, v, varies):
    """VAL1 to VAL4 belong to the corners of the face in APDL's order; a 2D side runs from J to I."""
    if s.db.etype(s.db.elems[i].type).spec.family in ("beam", "link"):
        if varies:
            raise Unsupported("SFE with a value that varies along a beam is not supported: use SFBEAM")
        return v
    f = element_faces(s, i)[face - 1]
    if varies:
        family = s.db.etype(s.db.elems[i].type).spec.family
        if family == "axishell" or family == "shell" and face > 2:            # the side J-I of a shell runs from J to I already
            corners, mids = [f[0], f[1]], {f[2]: (0, 1)} if len(f) > 2 else {}
        elif s.db.etype(s.db.elems[i].type).spec.dim == 2:
            corners, mids = [f[1], f[0]], {f[2]: (0, 1)} if len(f) > 2 else {}
        else:
            k = 3 if len(f) in (3, 6) else 4
            corners, mids = list(f[:k]), {n: (j, (j + 1) % k) for j, n in enumerate(f[k:])}
        v1 = a.num(5, 0.0)
        v2 = v1 if a.blank(6) else a.num(6)
        v3, v4 = (v2, v1) if a.blank(7) and a.blank(8) else (a.num(7, 0.0), a.num(8, 0.0))
        at = (v1, v2, v3, v4)
        v = {n: at[j] for j, n in enumerate(corners)} | {n: (at[p] + at[q]) / 2 for n, (p, q) in mids.items()}
    return _graded(s, lab, v, f)


@command("SFBEAM")
def _sfbeam(s, a):
    if a.num(8, 0.0) or a.num(9, 0.0):
        raise Unsupported("SFBEAM with offsets is not supported yet")
    lab = a.label(3, "PRES")
    vi = a.num(4, 0.0)
    for i in s.db.pick(a, 1, "ELEM"):
        s.db.sfe.setdefault((i, a.int(2, 1)), {})[lab] = (vi, vi if a.blank(5) else a.num(5))


@command("SFELIST", "SFLIST")
def _sfelist(s, a):
    pool = set(s.db.pick(a, 1, "ELEM")) if a.name == "SFELIST" and not a.blank(1) else s.db.sel["ELEM"]
    lab = a.label(2, default="ALL")
    for (i, face), loads in sorted(s.db.sfe.items()):
        for k, v in loads.items() if i in pool else ():
            if lab in ("ALL", k):
                text = v[0] if isinstance(v[0], (dict, TableRef)) else f"{v[0]:.6g} {v[1]:.6g}"
                s.out(f" ELEMENT {i:8d}  LKEY {face:2d}  {k:5s} {text}")


@command("SFDELE", "SFEDELE")
def _sfdele(s, a):
    if a.name == "SFDELE":
        lab, nodes = a.label(2, default="ALL"), set(s.db.pick(a, 1, "NODE"))
        keys = [k for k in s.db.sfe if set(element_faces(s, k[0])[k[1] - 1]) <= nodes]
    else:
        lab, elems = a.label(3, default="ALL"), set(s.db.pick(a, 1, "ELEM"))
        keys = [k for k in s.db.sfe if k[0] in elems and (a.raw(2).upper() == "ALL" or k[1] == a.int(2, 1))]
    for k in keys:
        if lab == "ALL":
            del s.db.sfe[k]
        else:
            s.db.sfe[k].pop(lab, None)


# --------------------------------------------------------------------------- body loads
@command("BF", "BFE")
def _bf(s, a):
    kind = "NODE" if a.name == "BF" else "ELEM"
    lab = a.label(2, "TEMP", "FLUE", "HGEN", "JS", "MVDI", "CHRGD", "FORC")
    table = s.db.bf if kind == "NODE" else s.db.bfe
    value = a.load(3 if kind == "NODE" else 4, 0.0)
    first = a.int(3, 1) if kind == "ELEM" else 1
    if kind == "ELEM" and (first > 1 or any(not a.blank(i) for i in (5, 6, 7))):       # BFE,elem,lab,STLOC,VAL1 to VAL4
        if lab != "TEMP":
            raise Unsupported(f"BFE,,{lab} with several values is not supported yet")
        more = {first + i - 4: a.num(i, 0.0) for i in range(4, 8) if not a.blank(i)}
        for i in s.db.pick(a, 1, kind):
            old = table.setdefault(i, {}).get(lab)
            old = {} if old is None or first == 1 else old if isinstance(old, dict) else {1: old}
            table[i][lab] = old | more
        return
    for i in s.db.pick(a, 1, kind):
        table.setdefault(i, {})[lab] = value


@command("BFUNIF", "TUNIF")
def _bfunif(s, a):
    if a.name == "TUNIF":
        s.db.tunif = a.num(1, 0.0)
        return
    lab = a.label(1, "TEMP", "FLUE", "HGEN")
    if lab == "HGEN":
        s.db.hgen = a.num(2, 0.0)
        return
    if lab != "TEMP":
        raise Unsupported(f"BFUNIF,{lab} is not supported yet")
    # an archive writes _TINY for "not set"
    s.db.tunif = None if a.raw(2).upper() == "_TINY" else a.num(2, 0.0)


@command("BFDELE", "BFEDELE")
def _bfdele(s, a):
    kind, table = ("NODE", s.db.bf) if a.name == "BFDELE" else ("ELEM", s.db.bfe)
    lab = a.label(2, default="ALL")
    for i in s.db.pick(a, 1, kind):
        if lab == "ALL":
            table.pop(i, None)
        else:
            table.get(i, {}).pop(lab, None)


@command("ACEL", "OMEGA")
def _acel(s, a):
    setattr(s.db, a.name.lower(), np.array([a.num(i, 0.0) for i in (1, 2, 3)]))


# --------------------------------------------------------------------------- analysis settings
_KINDS = {"STATIC": 0, "BUCKLE": 1, "MODAL": 2, "HARMIC": 3, "TRANS": 4, "SUBSTR": 7, "SPECTR": 8}


@command("ANTYPE")
def _antype(s, a):
    if a.blank(1):
        kind = 0
    elif a.is_num(1):
        kind = a.int(1, 0)
    else:
        kind = _KINDS[a.label(1, *_KINDS)]
    if a.label(2, "NEW", "REST", default="NEW") == "REST":
        raise Unsupported("ANTYPE,,REST (restart) is not supported yet")
    s.db.an["type"] = kind
    s.db.fresh = True
    s.db.state = None                                                        # a new analysis starts at time zero
    s.db.an.pop("time", None)


@command("NLGEOM", "SSTIF", "PSTRES", "LUMPM", "KBC")
def _switch(s, a):
    raw = a.raw(1).upper()
    s.db.an[a.name.lower()] = raw in ("ON", "1", "YES") or a.is_num(1) and a.int(1, 0) == 1


def _all_take_part(s, a):
    if a.raw(1).upper().startswith("REDU"):
        s.out(f" {a.name},REDUC: every displacement takes part, not the masters alone; that is more exact")


@command("MODOPT")
def _modopt(s, a):
    _all_take_part(s, a)
    s.db.an["modopt"] = (a.label(1, default="LANB"), a.int(2, 1), a.num(3, 0.0), a.num(4, 0.0), a.raw(6).upper() in ("ON", "1"))


@command("MXPAND")
def _mxpand(s, a):
    s.db.an["mxpand"] = a.int(1, 0)


@command("BUCOPT")
def _bucopt(s, a):
    s.db.an["bucopt"] = (a.label(1, default="LANB"), a.int(2, 1), a.num(3, 0.0), a.num(4, 0.0))


@command("HARFRQ")
def _harfrq(s, a):
    if not a.blank(4) or not a.blank(5):
        raise Unsupported("HARFRQ with octave bands or an array of frequencies is not supported yet")
    s.db.an["harfrq"] = (a.num(1, 0.0), a.num(2, 0.0))


@command("HROPT")
def _hropt(s, a):
    _all_take_part(s, a)
    how = a.label(1, "AUTO", "FULL", "REDUC", "MSUP", "VT", "KRYLOV", default="AUTO")
    s.db.an["hropt"] = ("MSUP" if how == "MSUP" else "FULL", a.int(2, 0), a.int(3, 0) or 1)


@command("HROUT")
def _hrout(s, a):
    """How complex results are listed, and frequencies in clusters around the natural ones."""
    s.db.an["hrout"] = (a.raw(1).upper() not in ("OFF", "0"), a.raw(2).upper() in ("ON", "1"))


@command("ALPHAD", "BETAD", "DMPRAT", "DMPSTR")
def _damping(s, a):
    if a.name == "DMPSTR" and not a.blank(2):
        raise Unsupported("DMPSTR with a table over frequency is not supported yet")
    s.db.an[a.name.lower()] = a.num(1, 0.0)


@command("MDAMP")
def _mdamp(s, a):
    """Damping ratios of single modes."""
    own = s.db.an.setdefault("mdamp", {})
    first = a.int(1, 1)
    for k in range(2, 8):
        if not a.blank(k):
            own[first + k - 2] = a.num(k)


@command("TRNOPT")
def _trnopt(s, a):
    _all_take_part(s, a)
    how = a.label(1, "FULL", "REDUC", "MSUP", "VT", default="FULL")
    s.db.an["trnopt"] = {"method": "MSUP" if how == "MSUP" else "FULL", "last": a.int(2, 0), "first": a.int(4, 0) or 1,
                         "rule": a.raw(6).upper() or "NMK"}


@command("TIME", "DELTIM", "NSUBST")
def _time(s, a):
    s.db.an[a.name.lower()] = tuple(a.num(i, 0.0) for i in (1, 2, 3)) if a.name != "TIME" else a.num(1, 0.0)
    if a.name != "TIME":                                                     # the later of the two counts
        s.db.an.pop({"DELTIM": "nsubst", "NSUBST": "deltim"}[a.name], None)


@command("TIMINT")
def _timint(s, a):
    on, lab = a.raw(1).upper() not in ("OFF", "0"), a.label(2, "STRUC", "THERM", "ELECT", "MAG", "ALL", default="ALL")
    s.db.an.setdefault("timint", {}).update({x: on for x in (("STRUC", "THERM") if lab == "ALL" else (lab,))})


@command("TINTP")
def _tintp(s, a):
    keep = {k: a.num(i) for i, k in ((1, "GAMMA"), (2, "ALPHA"), (3, "DELTA"), (4, "THETA"), (10, "ALPHAF"), (11, "ALPHAM"))
            if not a.blank(i)}
    if not 0.5 <= keep.get("THETA", 1.0) <= 1.0:
        raise ApdlError("TINTP: THETA lies between 0.5 and 1")
    s.db.an["tintp"] = keep


@command("IC")
def _ic(s, a):
    """The value at the start of a transient analysis, and its rate."""
    first, dofs = a.label(2, default="ALL"), node_dofs(s)
    for n in s.db.span_of(a, 1, 5, 6, "NODE"):
        for lab in [x for x in DOF_LABELS if x in dofs.get(n, ())] if first == "ALL" else [first]:
            if lab not in DOF_LABELS:
                raise ApdlError(f"IC: '{lab}' is not a degree of freedom")
            s.db.ic.setdefault(n, {})[lab] = (a.num(3, 0.0), a.num(4, 0.0))


@command("ICDELE")
def _icdele(s, a):
    s.db.ic.clear()


@command("ICLIST")
def _iclist(s, a):
    for n, v in sorted(s.db.ic.items()):
        for lab, (x, rate) in v.items():
            s.out(f" {n:9d}  {lab:<5s} {x:14.6g} {rate:14.6g}")


@command("LDREAD")
def _ldread(s, a):
    """Temperatures of a thermal analysis as body loads, or its heat reactions as loads."""
    lab = a.label(1, "TEMP", "HGEN", "HFLU", "PRES", "FORC", "REAC")
    if lab not in ("TEMP", "REAC"):
        raise Unsupported(f"LDREAD,{lab} is not supported yet")
    name = a.text(6, s.jobname) or s.jobname
    have = [r for r in s.solutions if r.kind == "thermal" and r.job.upper() == name.upper()]
    if not have:
        raise ApdlError(f"LDREAD: there are no thermal results of the job '{name}' in this run")
    if a.num(4, 0.0):
        t = a.num(4)
        r = min(have, key=lambda r: min(abs(x - t) for x in r.labels))
        k = int(np.argmin([abs(x - t) for x in r.labels]))
        if abs(r.labels[k] - t) > 1e-6 * max(1.0, abs(t)):
            s.warn(f"LDREAD: there is no result at time {t:g}; the one at {r.labels[k]:g} is used")
    else:
        step = a.raw(2).upper()
        if step not in ("", "LAST") and not 1 <= a.int(2) <= len(have):
            raise ApdlError(f"LDREAD: load step {a.raw(2)} does not exist")
        r = have[-1] if step in ("", "LAST") else have[a.int(2) - 1]
        k = -1 if a.blank(3) or a.raw(3).upper() == "LAST" else r.substeps.index(a.int(3)) if a.int(3) in r.substeps else None
        if k is None:
            raise ApdlError(f"LDREAD: substep {a.raw(3)} was not stored (OUTRES)")
    v = r.view(k % len(r.labels))
    for n, T, q in zip(r.problem.ids, v.temp, v.reaction[:, 0]):
        if n in s.db.nodes and n in s.db.sel["NODE"]:
            if lab == "TEMP":
                s.db.bf.setdefault(n, {})["TEMP"] = float(T)
            elif q:
                s.db.f.setdefault(n, {})["HEAT"] = float(q)


@command("AUTOTS", "NEQIT", "NROPT", "CNVTOL", "OUTRES", "OUTPR", "SOLCONTROL", "ERESX")
def _control(s, a):
    """Kept with the analysis; they steer a nonlinear or stepped solution and leave one linear step as it is."""
    s.db.an.setdefault("control", {})[a.name] = [a.raw(i) for i in range(1, len(a) + 1)]


LOADS = ("d", "f", "di", "fi", "sfe", "bf", "bfe", "tunif", "hgen", "acel", "omega")


@command("LSWRITE")
def _lswrite(s, a):
    from .solidload import transfer
    transfer(s)
    n = a.int(1, 0) or max(s.db.steps, default=0) + 1
    s.db.steps[n] = {k: copy.deepcopy(getattr(s.db, k)) for k in LOADS} | {"time": s.db.an.get("time", 0.0)}


@command("LSREAD")
def _lsread(s, a):
    if a.int(1, 1) not in s.db.steps:
        raise ApdlError(f"LSREAD: load step {a.int(1, 1)} was not written")
    st = s.db.steps[a.int(1, 1)]
    for k in LOADS:
        setattr(s.db, k, copy.deepcopy(st[k]))
    s.db.an["time"] = st["time"]
    s.db.an.pop("sfgrad", None)


@command("LSSOLVE")
def _lssolve(s, a):
    from .solve import solve
    for n in range(a.int(1, 1), a.int(2, a.int(1, 1)) + 1, max(1, a.int(3, 1))):
        if n not in s.db.steps:
            raise ApdlError(f"LSSOLVE: load step {n} was not written")
        for k in LOADS:
            setattr(s.db, k, copy.deepcopy(s.db.steps[n][k]))
        s.db.an["time"] = s.db.steps[n]["time"]
        solve(s)


@command("SOLVE")
def _solve(s, a):
    from .solidload import transfer
    from .solve import solve
    transfer(s)
    solve(s)
