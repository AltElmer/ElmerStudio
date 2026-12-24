"""Loads on keypoints, lines, areas and volumes, and their transfer to nodes and elements.

They stay with the solid model, so clearing and refining a mesh keeps them.  SOLVE, LSWRITE and the ...TRAN commands transfer
the loads of the selected entities to the selected nodes and elements: areas first, then lines, then keypoints, as in APDL,
where the lower entity wins.
"""
from __future__ import annotations

import numpy as np

from .commands import command
from .elements import DOF_LABELS
from .geom import LETTER, _pick
from .solid import DIM, NAMES, model
from .solu import FORCES, ROT, SURFACE, U, _allowed, gradient, node_dofs
from .topology import exterior_faces
from .values import ApdlError, TableRef, Unsupported


def _put(s, kind, i, group, lab, value):
    model(s).loads.setdefault((kind, i), {}).setdefault(group, {})[lab] = value


# --------------------------------------------------------------------------- constraints and forces
@command("DK", "DL", "DA")
def _dof(s, a):
    kind = LETTER[a.name[1]]
    first = {"DK": 2, "DL": 3, "DA": 2}[a.name]
    lab = a.label(first)
    value = a.load(first + 1, 0.0)
    labs = [lab]
    expand = 0
    if kind == "KP":
        expand = a.int(5, 0)
        labs += [a.label(i) for i in range(6, 11) if not a.blank(i)]
    for x in labs:
        if x not in DOF_LABELS and x not in ("ALL", "") and not (x in ("SYMM", "ASYM") and kind != "KP"):
            raise ApdlError(f"{a.name}: '{x}' is not a degree of freedom")
    ids = _pick(s, a, 1, kind)
    if not ids:
        s.warn(f"{a.name}: there are no {NAMES[kind]}s to constrain")
    for i in ids:
        for x in labs:
            _put(s, kind, i, "D", x or "ALL", (value, a.int(2, 0) if kind == "LINE" else expand))


@command("FK")
def _fk(s, a):
    lab = a.label(2, *FORCES)
    if a.num(4, 0.0):
        raise Unsupported("FK: an imaginary part (harmonic analysis) is not supported yet")
    for i in _pick(s, a, 1, "KP"):
        _put(s, "KP", i, "F", lab, a.load(3, 0.0))


@command("SFL")
def _sfl(s, a):
    lab = a.label(2, *SURFACE)
    vi, v2 = a.load(3, 0.0), a.load(5, 0.0)
    vj = vi if a.blank(4) else a.load(4, 0.0)
    for i in _pick(s, a, 1, "LINE"):
        _put(s, "LINE", i, "SF", lab, {"i": vi, "j": vj, "second": v2, "grad": gradient(s, lab), "face": 1})


@command("SFA")
def _sfa(s, a):
    lab = a.label(3, *SURFACE)
    v = a.load(4, 0.0)
    for i in _pick(s, a, 1, "AREA"):
        _put(s, "AREA", i, "SF", lab, {"i": v, "j": v, "second": a.load(5, 0.0), "grad": gradient(s, lab), "face": a.int(2, 1)})


@command("BFK", "BFL", "BFA", "BFV")
def _bfs(s, a):
    kind = LETTER[a.name[2]]
    lab = a.label(2, "TEMP", "FLUE", "HGEN", "JS", "MVDI", "CHRGD", "FORC")
    for i in _pick(s, a, 1, kind):
        _put(s, kind, i, "BF", lab, a.load(3, 0.0))


_WHAT = {"DKDELE": ("KP", "D", 2), "DLDELE": ("LINE", "D", 2), "DADELE": ("AREA", "D", 2), "FKDELE": ("KP", "F", 2),
         "SFLDELE": ("LINE", "SF", 2), "SFADELE": ("AREA", "SF", 3), "BFKDELE": ("KP", "BF", 2), "BFLDELE": ("LINE", "BF", 2),
         "BFADELE": ("AREA", "BF", 2), "BFVDELE": ("VOLU", "BF", 2)}


@command(*_WHAT)
def _delete(s, a):
    """The loads also leave the nodes and elements they were transferred to."""
    kind, group, at = _WHAT[a.name]
    lab = a.label(at, default="ALL")
    m = model(s)
    for i in _pick(s, a, 1, kind):
        have = m.loads.get((kind, i), {}).get(group, {})
        for x in list(have):
            if lab in ("ALL", "", x):
                del have[x]
        if group == "D":
            for n in _nodes(s, kind, i):
                got = s.db.d.get(n, {})
                for x in [x for x in got if lab in ("ALL", "", "SYMM", "ASYM", x)]:
                    del got[x]
        elif group == "F":
            for n in _nodes(s, kind, i):
                s.db.f.get(n, {}).pop(lab, None) if lab not in ("ALL", "") else s.db.f.pop(n, None)
        elif group == "SF":
            for key, _f in _faces(s, kind, i, 1):
                got = s.db.sfe.get(key, {})
                for x in [x for x in got if lab in ("ALL", "", x)]:
                    del got[x]


@command("DKLIST", "DLLIST", "DALIST", "FKLIST", "SFLLIST", "SFALIST", "BFKLIST", "BFLLIST", "BFALIST", "BFVLIST")
def _list(s, a):
    kind, group, _at = _WHAT[a.name[:-4] + "DELE"]
    for (k, i), g in sorted(model(s).loads.items(), key=lambda t: (t[0][0], t[0][1])):
        for lab, v in g.get(group, {}).items() if k == kind else ():
            v = f"{v['i']} {v['j']}" if group == "SF" else v[0] if group == "D" else v
            s.out(f" {NAMES[kind]} {i:7d}  {lab:<5s} {v}")


# --------------------------------------------------------------------------- transfer
def _nodes(s, kind, i) -> list[int]:
    """The selected nodes on an entity and on what bounds it."""
    m = model(s)
    out = [n for key in [(kind, i), *m.below(kind, [i])] for n in m.mesh.get(key, {}).get("nodes", ())]
    return [n for n in out if n in s.db.sel["NODE"]]


def _faces(s, kind, i, face):
    """((element, face), corner nodes) of the selected elements that lie on a line or an area."""
    m = model(s)
    cells = {frozenset(c) for c in m.mesh.get((kind, i), {}).get("cells", ())}
    if not cells:
        return []
    top = getattr(s, "_outside", None)
    if top is None:
        top = {}
        for e, k, f in exterior_faces(s, s.db.sel["ELEM"]):
            spec = s.db.etype(s.db.elems[e].type).spec
            side = spec.dim == 2 or spec.family in ("shell", "thermal_shell") and k > 2
            corners = 2 if side else {2: 2, 3: 3, 4: 4, 6: 3, 8: 4}[len(f)]
            top[frozenset(f[:corners])] = ((e, k), f)
        s._outside = top
    out = [top[c] for c in cells if c in top]
    if kind == "AREA" and not out:                                      # shells and beams carry it on the entity itself
        out = [((e, face), tuple(s.db.elems[e].nodes)) for e in m.mesh[(kind, i)]["elems"] if e in s.db.sel["ELEM"]]
    return out


def _normal(s, kind, i, area, n) -> np.ndarray:
    """Normal of a symmetry plane at node *n*: of the area, or in the area and square to the line."""
    m, x = model(s), s.db.nodes[n].xyz
    a = i if kind == "AREA" else area
    ta = m.tag["AREA"][a]
    uv = m.g.getClosestPoint(2, ta, x)[1]
    nrm = np.array(m.g.getNormal(ta, uv))
    if kind == "LINE":
        tl = m.tag["LINE"][i]
        u = m.g.getClosestPoint(1, tl, x)[1]
        nrm = np.cross(np.array(m.g.getDerivative(1, tl, u)), nrm)
    return nrm / np.linalg.norm(nrm)


def _symmetry(s, lab, kind, i, area, dofs):
    from .db import frame
    m = model(s)
    if kind == "LINE" and not area:
        own = [j for j in m.owners("LINE", i) if j in s.db.sel["AREA"]]
        if not own:
            raise ApdlError(f"DL: line {i} bounds no selected area, so its symmetry plane is unknown")
        area = own[0]
    for n in _nodes(s, kind, i):
        nrm = _normal(s, kind, i, area, n)
        ax = int(np.argmax(np.abs(nrm)))
        if abs(nrm[ax]) < 1 - 1e-9:                                      # an oblique plane turns the axes of its nodes
            o = np.eye(3)[int(np.argmin(np.abs(nrm)))]
            rot = frame(np.zeros(3), nrm, o)
            old = s.db.nodes[n].rot
            if old is not None and not np.allclose(old, rot):
                raise Unsupported(f"node {n} lies on two oblique symmetry planes; that is not supported yet")
            s.db.nodes[n].rot, ax = rot, 0
        rest = [k for k in range(3) if k != ax]
        labs = [U[ax]] + [ROT[k] for k in rest] if lab == "SYMM" else [U[k] for k in rest] + [ROT[ax]]
        for x in labs:
            if x in dofs.get(n, ()):
                s.db.d.setdefault(n, {})[x] = 0.0


def _constrain(s, n, lab, value, dofs):
    labs = [x for x in DOF_LABELS if x in dofs.get(n, ())] if lab == "ALL" else [lab]
    for x in _allowed(s, labs):
        s.db.d.setdefault(n, {})[x] = value


def transfer(s, groups=("D", "F", "SF", "BF")):
    db = s.db
    if db.solid is None or not any(db.solid.loads.values()):
        return
    m = db.solid
    s._outside = None
    todo = sorted((k for k in m.loads if k[1] in db.sel[k[0]]), key=lambda k: (-DIM[k[0]], k[1]))
    bare = [f"{NAMES[k]} {i}" for k, i in todo if any(m.loads[(k, i)].get(g) for g in groups)
            and not any(key in m.mesh for key in [(k, i), *m.below(k, [i])])]
    if bare:
        s.warn(f"loads on {', '.join(bare[:4])}{' and others' if len(bare) > 4 else ''} act on nothing: there is no mesh")
    dofs = node_dofs(s) if "D" in groups else {}
    expand: dict = {}
    for kind, i in todo:
        load = m.loads[(kind, i)]
        for lab, (value, extra) in load.get("D", {}).items() if "D" in groups else ():
            if lab in ("SYMM", "ASYM"):
                _symmetry(s, lab, kind, i, extra, dofs)
                continue
            if kind == "KP" and extra:
                expand.setdefault(lab, {})[i] = value
            for n in _nodes(s, kind, i):
                _constrain(s, n, lab, value, dofs)
        for lab, value in load.get("F", {}).items() if "F" in groups else ():
            for n in _nodes(s, kind, i):
                db.f.setdefault(n, {})[lab] = value
        for lab, v in load.get("SF", {}).items() if "SF" in groups else ():
            _surface(s, kind, i, lab, v)
        for lab, value in load.get("BF", {}).items() if "BF" in groups else ():
            if kind == "KP":
                for n in _nodes(s, kind, i):
                    db.bf.setdefault(n, {})[lab] = value
            else:
                for e in m.mesh.get((kind, i), {}).get("elems", ()):
                    if e in db.sel["ELEM"]:
                        db.bfe.setdefault(e, {})[lab] = value
    for lab, at in expand.items():                                       # DK with KEXPND: what lies between the keypoints
        for kind in ("LINE", "AREA", "VOLU"):
            for i in db.selected(kind):
                k = {j for kk, j in m.below(kind, [i]) if kk == "KP"}
                if not k or not k <= at.keys() or (kind, i) not in m.mesh:
                    continue
                if len({repr(at[j]) for j in k}) == 1:
                    for n in _nodes(s, kind, i):
                        _constrain(s, n, lab, at[next(iter(k))], dofs)
                elif kind == "LINE":
                    a, b = (at[j] for j in m.kps(i))
                    for n, t in _fractions(s, i).items():
                        if n in db.sel["NODE"]:
                            _constrain(s, n, lab, a + (b - a) * t, dofs)
                else:
                    raise Unsupported(f"DK with KEXPND and different values over {NAMES[kind]} {i} is not supported yet")
    s._outside = None


def _fractions(s, line) -> dict[int, float]:
    """Node -> part of the line's length from its first keypoint."""
    from .mesher import chain
    m = model(s)
    ids = chain(m, [(line, 1)])
    t = m.mesh[("LINE", line)]["at"]
    if m.mesh[("LINE", line)]["cells"][0][0] != ids[0]:
        t = 1 - t[::-1]
    out = dict(zip(ids, t))
    for a, b, ta, tb in zip(ids, ids[1:], t, t[1:]):
        q = m.mids.get(frozenset((a, b)))
        if q:
            out[q] = (ta + tb) / 2
    return out


def _surface(s, kind, i, lab, v):
    db = s.db
    faces = _faces(s, kind, i, v["face"])
    if not faces and any(e in db.sel["ELEM"] for e in db.elems):
        s.warn(f"{lab} on {NAMES[kind]} {i} acts on no selected element")
    along = None
    if kind == "LINE" and not isinstance(v["i"], TableRef) and v["i"] != v["j"]:
        along = _fractions(s, i)
    for key, nodes in faces:
        value = v["i"]
        if along is not None or v["grad"]:
            value = {n: v["i"] + ((v["j"] - v["i"]) * along[n] if along else 0.0) for n in nodes if n}
            if v["grad"]:
                value = {n: x + v["grad"](db.nodes[n].xyz) for n, x in value.items()}
        db.sfe.setdefault(key, {})[lab] = (value, v["second"])


@command("SBCTRAN", "DTRAN", "FTRAN", "SFTRAN", "BFTRAN")
def _tran(s, a):
    transfer(s, {"SBCTRAN": ("D", "F", "SF", "BF"), "DTRAN": ("D",), "FTRAN": ("F",), "SFTRAN": ("SF",), "BFTRAN": ("BF",)}[a.name])
