"""PREP7 meshing commands: attributes, sizes, shapes, and the meshing and clearing of solid entities."""
from __future__ import annotations

from .commands import command
from .geom import LETTER, _list, _one, _pick
from .mesher import DEFAULTS, clear, mesh_areas, mesh_lines, mesh_points, mesh_volumes, opts
from .solid import NAMES, model
from .values import ApdlError, Unsupported


# --------------------------------------------------------------------------- attributes
@command("KATT", "LATT", "AATT", "VATT")
def _att(s, a):
    m, kind = model(s), LETTER[a.name[0]]
    at = {"MAT": a.int(1, 0), "REAL": a.int(2, 0), "TYPE": a.int(3, 0)}
    if kind == "LINE":
        at |= {"KB": a.int(5, 0), "KE": a.int(6, 0), "SECNUM": a.int(7, 0)}
        if at["KE"]:
            raise Unsupported("LATT with a second orientation keypoint (KE) is not supported yet")
    else:
        at |= {"ESYS": a.int(4, 0), "SECNUM": a.int(5, 0) if kind != "KP" else 0}
    for i in s.db.selected(kind):
        if (kind, i) in m.mesh and m.mesh[(kind, i)]["elems"]:
            raise ApdlError(f"{a.name}: {NAMES[kind]} {i} is already meshed")
        m.attr[(kind, i)] = dict(at)


# --------------------------------------------------------------------------- sizes
@command("ESIZE")
def _esize(s, a):
    opts(s).update(esize=abs(a.num(1, 0.0)), ndiv=0 if a.num(1, 0.0) else a.int(2, 0))


@command("LESIZE")
def _lesize(s, a):
    m = model(s)
    every, force = a.raw(1).upper() == "ALL", a.int(6, 0)
    if not a.blank(7) and a.raw(7).upper() != "OFF" and a.num(7, 0.0) or not a.blank(8) and a.num(8, 0.0):
        raise Unsupported("LESIZE with layers (LAYER1, LAYER2) is not supported yet")
    free = a.raw(5).upper() == "FREE"
    new = {"size": a.num(2, 0.0), "ang": a.num(3, 0.0), "ndiv": a.int(4, 0), "space": 1.0 if free else a.num(5, 1.0, True),
           "hard": a.raw(9).upper() not in ("1", "YES", "ON")}
    for i in _pick(s, a, 1, "LINE"):
        old = m.size.get(("LINE", i), {})
        if every and force == 0 and any(old.get(k) for k in ("size", "ang", "ndiv")):
            continue
        if every and force in (2, 3) and new["ndiv"]:
            n = old.get("ndiv", 0)
            if force == 2 and n >= new["ndiv"] or force == 3 and n <= new["ndiv"]:
                continue
        if force == 4:
            m.size[("LINE", i)] = old | {k: v for k, v in new.items() if v and not (k == "space" and a.blank(5))}
        else:
            m.size[("LINE", i)] = dict(new)


@command("KESIZE")
def _kesize(s, a):
    m = model(s)
    for i in _pick(s, a, 1, "KP"):
        old = m.size.get(("KP", i), {}).get("size", 0.0)
        m.size[("KP", i)] = {"size": a.num(2, 0.0) or old * a.num(3, 1.0, True)}


@command("AESIZE")
def _aesize(s, a):
    for i in _pick(s, a, 1, "AREA"):
        model(s).size[("AREA", i)] = {"size": a.num(2, 0.0)}


@command("SMRTSIZE")
def _smrt(s, a):
    """Levels 1 (fine) to 10 (coarse): the sizes follow the level's order of magnitude, not Ansys's own table."""
    if not a.is_num(1) and a.raw(1).upper() in ("STAT",):
        s.out(f" SMRTSIZE {opts(s)['smrt'] or 'OFF'}")
        return
    level = 0 if a.raw(1).upper() in ("OFF", "") else 6 if a.raw(1).upper() in ("DEFA", "ON") else a.int(1, 6)
    if not 0 <= level <= 10:
        raise ApdlError(f"SMRTSIZE: the level must be from 1 to 10, not {level}")
    if any(not a.blank(i) for i in range(2, 12)):
        raise Unsupported("SMRTSIZE with single factors is not supported yet: give a level from 1 to 10")
    opts(s)["smrt"] = level
    if level:
        s.note("SMRTSIZE is translated to a similar element size, not to the same mesh")


@command("DESIZE")
def _desize(s, a):
    keys = ("minl", "minh", "mxel", "angl", "angh", "edgmn", "edgmx")
    first = a.raw(1).upper()
    if first == "DEFA":
        opts(s).update({k: DEFAULTS[k] for k in keys})
    elif first == "STAT":
        s.out(" DESIZE " + ", ".join(f"{k.upper()}={opts(s)[k]}" for k in keys))
    elif first not in ("ON", "OFF"):
        for i, k in enumerate(keys, 1):
            if not a.blank(i):
                opts(s)[k] = a.int(i) if i < 4 else a.num(i)


@command("MSHKEY")
def _mshkey(s, a):
    k = a.int(1, 0)
    if k not in (0, 1, 2):
        raise ApdlError(f"MSHKEY takes 0, 1 or 2, not {k}")
    opts(s)["key"] = k


@command("MSHAPE")
def _mshape(s, a):
    k, dim = a.int(1, 0), a.raw(2).upper()
    if k not in (0, 1):
        raise ApdlError(f"MSHAPE takes 0 or 1, not {k}")
    if dim in ("", "2D", "2"):
        opts(s)["shape2"] = k
    if dim in ("", "3D", "3"):
        opts(s)["shape3"] = k


@command("MSHMID")
def _mshmid(s, a):
    opts(s)["mid"] = a.int(1, 0)


@command("ESHAPE")
def _eshape(s, a):
    """The old form of MSHAPE and MSHKEY: 0 and 1 leave it open, 2 asks for regular meshes."""
    opts(s)["key"] = {2: 1, 3: 2}.get(a.int(1, 0), 0)
    opts(s)["shape2"] = 1 if a.int(1, 0) == 1 else 0


@command("MOPT")
def _mopt(s, a):
    s.note(f"MOPT,{a.raw(1).upper()} steers Ansys's own mesher and changes nothing here")


@command("EXTOPT")
def _extopt(s, a):
    o = opts(s)
    lab = a.label(1, "ON", "OFF", "STAT", "ATTR", "ESIZE", "ACLEAR", "VSWE")
    if lab == "ON":
        o.update(ext_attr=(1, 1, 1, 1), ext_clear=True)
    elif lab == "OFF":
        o.update(ext_attr=(0, 0, 0, 0), ext_clear=False, ext_div=0, ext_space=1.0)
    elif lab == "ATTR":
        o["ext_attr"] = tuple(a.int(i, 0) for i in (2, 3, 4, 5))
    elif lab == "ESIZE":
        o.update(ext_div=a.int(2, 0), ext_space=a.num(3, 1.0, True))
    elif lab == "ACLEAR":
        o["ext_clear"] = a.int(2, 0) == 1
    elif lab == "VSWE":
        if a.label(2, "AUTO", "TETS") == "TETS":
            o["ext_tets"] = a.raw(3).upper() in ("ON", "1")
    else:
        s.out(" EXTOPT " + ", ".join(f"{k[4:]}={v}" for k, v in o.items() if k.startswith("ext_")))


@command("LCCAT")
def _lccat(s, a):
    ids = _list(s, a, 1, "LINE")
    if len(ids) < 2:
        raise ApdlError("LCCAT needs two lines")
    m = model(s)
    joined = set(ids)
    for g in [g for g in m.concat if g & joined]:
        joined |= g
        m.concat.remove(g)
    m.concat.append(joined)


# --------------------------------------------------------------------------- meshing
@command("KMESH", "LMESH", "AMESH", "VMESH")
def _mesh(s, a):
    kind = LETTER[a.name[0]]
    ids = [abs(i) for i in s.db.span(a, 1, kind)]
    if not ids:
        raise ApdlError(f"{a.name}: there are no {NAMES[kind]}s to mesh")
    {"KP": mesh_points, "LINE": mesh_lines, "AREA": mesh_areas, "VOLU": mesh_volumes}[kind](s, ids)


@command("AMAP")
def _amap(s, a):
    corners = [_one(s, a, i, "KP") for i in range(2, 6) if not a.blank(i)]
    if len(corners) not in (3, 4):
        raise ApdlError("AMAP needs three or four corner keypoints")
    mesh_areas(s, [_one(s, a, 1, "AREA")], corners, 1)


@command("VSWEEP")
def _vsweep(s, a):
    ids = _pick(s, a, 1, "VOLU")
    if not ids:
        raise ApdlError("VSWEEP: there are no volumes to mesh")
    one = len(ids) == 1
    mesh_volumes(s, ids, "sweep", a.int(2, 0) if one else 0, a.int(3, 0) if one else 0)


@command("KCLEAR", "LCLEAR", "ACLEAR", "VCLEAR")
def _clear(s, a):
    kind = LETTER[a.name[0]]
    clear(s, kind, [abs(i) for i in s.db.span(a, 1, kind)])


@command("MODMSH")
def _modmsh(s, a):
    """DETACH: nodes and elements forget the solid model; CHECK reports how they belong together."""
    if a.label(1, "STAT", "NOCHECK", "CHECK", "DETACH") == "DETACH":
        if s.db.solid is not None:
            s.db.solid.mesh.clear()
            s.db.solid.mids.clear()
        s.db.node_solid.clear()
        for e in s.db.elems.values():
            e.solid = None
