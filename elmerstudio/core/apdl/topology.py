"""Which entities belong together: nodes of elements, elements of nodes, the outside of a mesh, and the solid model below."""
from __future__ import annotations

from collections import Counter

from .commands import command
from . import shell
from .elements import FACES, own_nodes, shape_of
from .values import ApdlError, Unsupported


def element_shape(s, i: int):
    """(Elmer code, node numbers) of element *i*."""
    e = s.db.elems[i]
    sp = s.db.etype(e.type).spec
    if sp is None:
        raise Unsupported(f"element type {s.db.etype(e.type).name} is not translated yet")
    try:
        return shape_of(sp, e.nodes)
    except ValueError as exc:
        raise ApdlError(f"element {i}: {exc}") from None


def element_faces(s, i: int) -> list[tuple[int, ...]]:
    code, nodes = element_shape(s, i)
    if s.db.etype(s.db.elems[i].type).spec.family in ("shell", "axishell", "thermal_shell"):
        return shell.faces(nodes, code)
    return [tuple(nodes[p] for p in f) for f in FACES.get(code, ())]


def exterior_faces(s, elems) -> list[tuple[int, int, tuple]]:
    """(element, face number from 1, nodes) of the faces that belong to one element of the set only."""
    count, faces = Counter(), []
    for i in elems:
        for k, f in enumerate(element_faces(s, i), 1):
            if not f:
                continue
            key = frozenset(f)
            count[key] += 1
            faces.append((i, k, f, key))
    return [(i, k, f) for i, k, f, key in faces if count[key] == 1]


def exterior(s, kind: str) -> set:
    if kind == "NODE":
        return {n for _i, _k, f in exterior_faces(s, s.db.sel["ELEM"]) for n in f}
    return s.db.solid.exterior(kind) if s.db.solid is not None else set()


def by_value(s, a, kind, item, pool) -> set:
    """Selection by a load, a result or a measure: NSEL,S,D,UX or NSEL,S,S,EQV,100,1E9."""
    comp = a.label(3)
    lo = a.num(4, None)
    hi = a.num(5, None) if not a.blank(5) else None

    def inside(v):
        if v is None:
            return False
        if lo is None:
            return True
        tol = 0.005 * abs(lo) or 1e-6
        return abs(v - lo) <= tol if hi is None else min(lo, hi) - 1e-12 <= v <= max(lo, hi) + 1e-12
    if kind == "NODE" and item in ("D", "F"):
        table = s.db.d if item == "D" else s.db.f
        labels = {"U": ("UX", "UY", "UZ"), "ROT": ("ROTX", "ROTY", "ROTZ"), "F": ("FX", "FY", "FZ"),
                  "M": ("MX", "MY", "MZ"), "": None}.get(comp, (comp,))
        return {n for n in pool for lab, v in table.get(n, {}).items()
                if (labels is None or lab in labels) and inside(v if isinstance(v, float) else None if lo is not None else 0.0)}
    if kind == "LINE" and item == "LENGTH" or kind == "LINE" and item == "RADIUS":
        return {i for i in pool if inside(s.db.solid.measure(kind, i) if item == "LENGTH" else s.db.solid.radius(i))}
    if kind == "ELEM" and item == "ETAB":
        from .etable import column
        c = column(s, comp)
        return {i for i in pool if inside(c.get(i, 0.0))}
    if kind == "NODE" and item in ("U", "ROT", "S", "TEMP", "TF", "TG"):
        from .post import current, nodal
        v, at = nodal(s, item, comp)[0], {n: k for k, n in enumerate(current(s).problem.ids)}
        if v.shape[1] != 1:
            raise ApdlError(f"{a.name}: selection by {item} needs one component")
        return {n for n in pool if n in at and inside(float(v[at[n], 0]))}
    raise Unsupported(f"{a.name}: selection by item {item} is not supported yet")


def nodes_of(s, elems) -> set:
    return {n for i in elems for n in s.db.elems[i].nodes if n}


@command("NSLE")
def _nsle(s, a):
    how = a.label(1, "S", "R", "A", "U", default="S")
    kind = a.label(2, "ALL", "ACTIVE", "INACTIVE", "CORNER", "MID", "POS", "FACE", default="ALL")
    out = set()
    for i in s.db.sel["ELEM"]:
        code, nodes = element_shape(s, i)
        corners = {303: 3, 306: 3, 404: 4, 408: 4, 504: 4, 510: 4, 605: 5, 613: 5, 706: 6, 715: 6, 808: 8, 820: 8, 202: 2,
                   203: 2, 101: 1}[code]
        own = own_nodes(s.db.etype(s.db.elems[i].type).spec, s.db.elems[i].nodes)
        if kind in ("ACTIVE", "INACTIVE"):                     # an orientation node is not active
            out |= set(own) if kind == "ACTIVE" else {n for n in s.db.elems[i].nodes if n} - set(own)
        elif kind == "CORNER":
            out |= set(nodes[:corners])
        elif kind == "MID":
            out |= set(nodes[corners:])
        elif kind == "POS":
            k = a.int(3)
            out |= {s.db.elems[i].nodes[k - 1]} if 0 < k <= len(s.db.elems[i].nodes) else set()
        elif kind == "FACE":
            f = element_faces(s, i)
            out |= set(f[a.int(3) - 1]) if 0 < a.int(3) <= len(f) else set()
        else:
            out |= {n for n in s.db.elems[i].nodes if n}
    s.db.apply(how, "NODE", out)


@command("ESLN")
def _esln(s, a):
    """Elements attached to the selected nodes: any node (EKEY 0) or all of them (EKEY 1)."""
    how, key = a.label(1, "S", "R", "A", "U", default="S"), a.int(2, 0)
    sel = s.db.sel["NODE"]
    test = (lambda ns: ns <= sel) if key == 1 else (lambda ns: bool(ns & sel))
    s.db.apply(how, "ELEM", {i for i, e in s.db.elems.items() if test({n for n in e.nodes if n})})


def _on_solid(s, kind, ids, boundary: bool) -> set:
    """Nodes on solid entities; *boundary*: those of the entities that bound them as well."""
    want = {(kind, i) for i in ids}
    if boundary and s.db.solid is not None:
        want |= s.db.solid.below(kind, ids)
    return {n for n, at in s.db.node_solid.items() if at in want and n in s.db.nodes}


@command("NSLK", "NSLL", "NSLA", "NSLV")
def _nsl(s, a):
    kind = {"K": "KP", "L": "LINE", "A": "AREA", "V": "VOLU"}[a.name[3]]
    s.db.apply(a.label(1, "S", "R", "A", "U", default="S"), "NODE", _on_solid(s, kind, s.db.sel[kind], a.int(2, 0) == 1))


@command("ESLL", "ESLA", "ESLV")
def _esl(s, a):
    kind = {"L": "LINE", "A": "AREA", "V": "VOLU"}[a.name[3]]
    s.db.apply(a.label(1, "S", "R", "A", "U", default="S"), "ELEM",
               {i for i, e in s.db.elems.items() if e.solid and e.solid[0] == kind and e.solid[1] in s.db.sel[kind]})


@command("KSLL", "LSLA", "ASLV")
def _down(s, a):
    up, down = {"KSLL": ("LINE", "KP"), "LSLA": ("AREA", "LINE"), "ASLV": ("VOLU", "AREA")}[a.name]
    s.db.apply(a.label(1, "S", "R", "A", "U", default="S"), down,
               {i for k, i in s.db.solid.below(up, s.db.sel[up]) if k == down} if s.db.solid else set())


@command("LSLK", "ASLL", "VSLA")
def _up(s, a):
    down, up = {"LSLK": ("KP", "LINE"), "ASLL": ("LINE", "AREA"), "VSLA": ("AREA", "VOLU")}[a.name]
    how, key = a.label(1, "S", "R", "A", "U", default="S"), a.int(2, 0)
    sel, out = s.db.sel[down], set()
    for i in s.db.all_ids(up):
        parts = {j for k, j in s.db.solid.below(up, [i]) if k == down}
        if parts and (parts <= sel if key == 1 else parts & sel):
            out.add(i)
    s.db.apply(how, up, out)


@command("KSLN")
def _ksln(s, a):
    s.db.apply(a.label(1, "S", "R", "A", "U", default="S"), "KP",
               {i for n in s.db.sel["NODE"] for k, i in [s.db.node_solid.get(n, ("", 0))] if k == "KP"})


def select_below(s, entity: str):
    """ALLSEL,BELOW,AREA: everything that belongs to the selected entities."""
    db = s.db
    solid = ("VOLU", "AREA", "LINE", "KP")
    if entity in solid:
        parts = db.solid.below(entity, db.sel[entity]) if db.solid else set()
        for k in solid[solid.index(entity) + 1:]:
            db.sel[k] = {i for kk, i in parts if kk == k}
        own = {(k, i) for k in solid for i in db.sel[k]}
        db.sel["ELEM"] = {i for i, e in db.elems.items() if e.solid in own}
        db.sel["NODE"] = {n for n, at in db.node_solid.items() if at in own and n in db.nodes} | nodes_of(s, db.sel["ELEM"])
    elif entity == "ELEM":
        db.sel["NODE"] = nodes_of(s, db.sel["ELEM"])
