"""Writing the model: APDL archives (CDWRITE), geometry files, and meshes for Gmsh, Elmer and others."""
from __future__ import annotations

import math
import os

import numpy as np

from ..elmer_mesh import GMSH_TO_ELMER, ElmerMesh
from .commands import command
from .solid import model
from .topology import element_shape, exterior_faces
from .values import ApdlError, TableRef, Unsupported

GEOMETRY = (".step", ".stp", ".brep", ".iges", ".igs")
MESHES = (".msh", ".unv", ".vtk", ".bdf", ".nas", ".inp")


# --------------------------------------------------------------------------- APDL archive
def _g(v) -> str:
    return repr(float(v))


def _angles(r) -> tuple[float, float, float]:
    """THXY, THYZ, THZX of a rotation, the reverse of db.rotation."""
    b = math.asin(max(-1.0, min(1.0, r[2, 1])))
    if abs(math.cos(b)) < 1e-9:
        return math.degrees(math.atan2(r[1, 0], r[0, 0])), math.degrees(b), 0.0
    return math.degrees(math.atan2(-r[0, 1], r[1, 1])), math.degrees(b), math.degrees(math.atan2(-r[2, 0], r[2, 2]))


def _ranges(items) -> list[int]:
    """1,2,3,7 as 1,-3,7: the way component blocks shorten runs."""
    out: list[int] = []
    items = sorted(items)
    k = 0
    while k < len(items):
        j = k
        while j + 1 < len(items) and items[j + 1] == items[j] + 1:
            j += 1
        out += [items[k]] if j == k else [items[k], -items[j]]
        k = j + 1
    return out


def _corner_order(s, e, face):
    """Corners of a face in the order of SFE's VAL1 to VAL4."""
    from .topology import element_faces
    f = element_faces(s, e)[face - 1]
    if s.db.etype(s.db.elems[e].type).spec.dim == 2:
        return [f[1], f[0]]
    return list(f[:3 if len(f) in (3, 6) else 4])


def archive_lines(s, what="DB") -> list[str]:
    db = s.db
    every, out = what in ("DB", "ALL", "COMB"), ["/COM,ANSYS RELEASE  Elmer Studio archive"]
    if any(t.spec is None for t in db.types.values()):
        raise Unsupported("an archive of element types that are not translated yet")
    out += ["/PREP7", "/NOPR"]
    if every and s.title:
        out.append(f"/TITLE,{s.title}")
    if every:
        for lab, have in (("NODE", db.nodes), ("ELEM", db.elems), ("MAT", db.mats), ("REAL", db.reals), ("SECN", db.sections),
                          ("TYPE", db.types)):
            if have:
                out.append(f"NUMOFF,{lab},{max(have):9d}")
        for t, e in sorted(db.types.items()):
            out.append(f"ET,{t:9d},{e.number}")
            out += [f"KEYOP,{t:9d},{k:2d},{v:9d}" for k, v in sorted(e.keyopt.items()) if v]
        for n, c in sorted(db.csys.items()):
            if n > 10:
                o, w = c.origin, _angles(c.rot)
                out += [f"LOCAL,R5.0,LOC,{n:9d},{c.kind:3d}," + ",".join(map(_g, o)),
                        f"LOCAL,R5.0,ANG,{n:9d},{c.kind:3d}," + ",".join(map(_g, w)),
                        f"LOCAL,R5.0,PRM,{n:9d},{c.kind:3d},{_g(c.par1)},{_g(c.par2)}"]
        out.append("CSYS,0")
        for n, r in sorted(db.reals.items()):
            for k in range(0, len(r), 6):
                out.append(("R," + str(n) if k == 0 else "RMORE") + "," + ",".join(map(_g, r[k:k + 6])))
    if every or what in ("GEOM", "CM"):
        out += _nodes(db) + _elements(db)
    if every or what == "CM":
        for name, (kind, items) in sorted(db.comps.items()):
            if kind not in ("NODE", "ELEM"):
                continue                                                 # like the original: solid components stay out
            v = _ranges(i for i in items if db.exists(kind, i))
            out += [f"CMBLOCK,{name},{kind},{len(v):8d}", "(8i10)"] + ["".join(f"{n:10d}" for n in v[k:k + 8]) for k in range(0, len(v), 8)]
        out += [f"CMGRP,{n}," + ",".join(items) for n, (k, items) in sorted(db.comps.items()) if k == "CMGRP"] if every else []
    if every or what == "SECT":
        for n, sec in sorted(db.sections.items()):
            out.append(f"SECTYPE,{n},{sec['type']},{sec['sub']},{sec['name']}")
            out += ["SECDATA," + ",".join(map(_g, _trim(r))) for r in sec["data"]]
            o = sec["offset"]
            if sec["type"] == "PIPE":
                out += [f"SECOFFSET,{_g(o[1])},{_g(o[2])}"] if o[1] or o[2] else []
            else:
                out += [f"SECOFFSET,{o[0]},{_g(o[1])},{_g(o[2])}"] if o[0] != "CENT" else []
    if every:
        for n, (lab, nodes) in sorted(db.cp.items()):
            out += [f"CP,{n},{lab}," + ",".join(map(str, nodes[k:k + 17])) for k in range(0, len(nodes), 17)]
        for n, q in sorted(db.ce.items()):
            terms = [f"{k},{lab},{_g(c)}" for (k, lab), c in q["terms"].items()]
            out += [f"CE,{n},{_g(q['const'])}," + ",".join(terms[k:k + 3]) for k in range(0, len(terms) or 1, 3)]
    if every or what == "MAT":
        for n, m in sorted(db.mats.items()):
            for lab, v in sorted(m.items()):
                if isinstance(v, tuple) and v[0] == "table":
                    t = sorted(v[1].items())
                    out.append("MPTEMP")
                    for k in range(0, len(t), 6):
                        out.append(f"MPTEMP,{k + 1}," + ",".join(_g(x) for x, _y in t[k:k + 6]))
                    for k in range(0, len(t), 6):
                        out.append(f"MPDATA,{lab},{n},{k + 1}," + ",".join(_g(y) for _x, y in t[k:k + 6]))
                else:
                    out.append(f"MP,{lab},{n}," + ",".join(map(_g, _trim(v[1]) if isinstance(v, tuple) else [v])))
    if every or what == "LOAD":
        out += _loads(s)
    return out + ["/GO", "FINISH"]


def _trim(v):
    v = list(v)
    while len(v) > 1 and v[-1] == 0:
        v.pop()
    return v


def _nodes(db) -> list[str]:
    if not db.nodes:
        return []
    out = [f"NBLOCK,6,SOLID,{max(db.nodes):9d},{len(db.nodes):9d}", "(3i9,6e25.16e3)"]
    for n, v in sorted(db.nodes.items()):
        vals = [*v.xyz, *(_angles(v.rot) if v.rot is not None else ())]
        out.append(f"{n:9d}{0:9d}{0:9d}" + "".join(_e25(x) for x in vals))
    return out + ["N,R5.3,LOC,       -1,"]


def _e25(x) -> str:
    m, e = f"{float(x):.16E}".split("E")
    return f"{m}E{int(e):+04d}".rjust(25)


def _elements(db) -> list[str]:
    if not db.elems:
        return []
    out = [f"EBLOCK,19,SOLID,{max(db.elems):9d},{len(db.elems):9d}", "(19i9)"]
    for i, e in sorted(db.elems.items()):
        head = [e.mat, e.type, e.real, e.sec, e.esys, 0 if e.alive else 1, 0, 0, len(e.nodes), 0, i]
        n = list(e.nodes)
        out.append("".join(f"{v:9d}" for v in head + n[:8]))
        out += ["".join(f"{v:9d}" for v in n[k:k + 19]) for k in range(8, len(n), 19)]
    return out + [f"{-1:9d}"]


def _loads(s) -> list[str]:
    db, out = s.db, []

    def val(v):
        return repr(v) if isinstance(v, TableRef) else _g(v)
    tables = {v.name: v.table for t in (db.d, db.f, db.bf) for x in t.values() for v in x.values() if isinstance(v, TableRef)}
    tables |= {v[0].name: v[0].table for x in db.sfe.values() for v in x.values() if isinstance(v[0], TableRef)}
    if tables:
        raise Unsupported(f"an archive with the tabular load %{next(iter(tables))}% is not supported yet")
    out.append(f"ACEL,{','.join(map(_g, db.acel))}")
    if np.any(db.omega):
        out.append(f"OMEGA,{','.join(map(_g, db.omega))}")
    if db.tref:
        out.append(f"TREF,{_g(db.tref)}")
    if db.tunif is not None:
        out.append(f"BFUNIF,TEMP,{_g(db.tunif)}")
    if db.hgen is not None:
        out.append(f"BFUNIF,HGEN,{_g(db.hgen)}")
    for n, d in sorted(db.d.items()):
        out += [f"D,{n},{lab},{val(v)}" for lab, v in d.items()]
    for n, d in sorted(db.f.items()):
        out += [f"F,{n},{lab},{val(v)}" for lab, v in d.items()]
    for (e, face), d in sorted(db.sfe.items()):
        for lab, (v, second) in d.items():
            if isinstance(v, dict):
                out.append(f"SFE,{e},{face},{lab},1," + ",".join(_g(v[n]) for n in _corner_order(s, e, face)))
            else:
                out.append(f"SFE,{e},{face},{lab},1,{_g(v)}")
            if second:
                out.append(f"SFE,{e},{face},{lab},2,{_g(second)}")
    for n, d in sorted(db.bf.items()):
        out += [f"BF,{n},{lab},{val(v)}" for lab, v in d.items()]
    for n, d in sorted(db.bfe.items()):
        for lab, v in d.items():
            if not isinstance(v, dict):
                out.append(f"BFE,{n},{lab},1,{val(v)}")
                continue
            for k in range(1, max(v) + 1, 4):                               # four values to a command
                out.append(f"BFE,{n},{lab},{k}," + ",".join(_g(v[j]) if j in v else "" for j in range(k, k + 4)))
    return out


@command("CDOPT")
def _cdopt(s, a):
    if a.label(1, "IGES", "ANF", "STAT", default="IGES") == "ANF":
        raise Unsupported("CDOPT,ANF is not supported: geometry is written as IGES")


@command("CDWRITE")
def _cdwrite(s, a):
    what = a.label(1, "ALL", "COMB", "DB", "SOLID", "GEOM", "CM", "MAT", "LOAD", "SECT", default="ALL")
    if a.raw(7).upper().startswith("UNB"):
        s.note("CDWRITE writes the blocked format, which every reader of archives takes")
    solid = s.db.solid is not None and any(s.db.solid.tag.values())
    if what == "COMB" and solid:
        raise Unsupported("CDWRITE,COMB (mesh and geometry in one file) is not supported: use CDWRITE,ALL")
    if what != "SOLID":
        from .solidload import transfer
        transfer(s)
        write_archive(s, s.out_path(a.text(2), a.text(3) or "cdb"), what)
    if what in ("ALL", "SOLID") and solid:
        write_geometry(s, s.out_path(a.text(5) or a.text(2), a.text(6) or "iges"))


def write_archive(s, path: str, what="DB"):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(archive_lines(s, what)) + "\n")
    s.out(f" model written to {path}")


# --------------------------------------------------------------------------- geometry
def _occ_raw_units(gmsh):
    """Context manager keeping OpenCASCADE CAD I/O in raw coordinates (1:1) even if a prior Gmsh session set
    Geometry.OCCTargetUnit to 'M' (which otherwise scales OCCT's default MM IGES/STEP units by 1e-3)."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        prev = gmsh.option.getString("Geometry.OCCTargetUnit")
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        try:
            yield
        finally:
            gmsh.option.setString("Geometry.OCCTargetUnit", prev)

    return _ctx()


def write_geometry(s, path: str):
    import gmsh
    if s.db.solid is None:
        raise ApdlError("there is no solid model to write")
    s.db.solid.sync()
    with _occ_raw_units(gmsh):
        gmsh.write(path)
    s.out(f" geometry written to {path}")


@command("IGESOUT")
def _igesout(s, a):
    write_geometry(s, s.out_path(a.text(1), a.text(2) or "iges"))


@command("IGESIN", "~SATIN", "~PARAIN")
def _igesin(s, a):
    import gmsh
    if a.name != "IGESIN":
        raise Unsupported(f"{a.name}: this CAD format needs a licensed reader; export the part as STEP or IGES and use IGESIN")
    path = s.find_file(a.text(1), a.text(2) or "iges", a.text(3))
    if path is None:
        raise ApdlError(f"IGESIN: there is no file {a.text(1)}.{a.text(2) or 'iges'}")
    m = model(s)
    with _occ_raw_units(gmsh):
        got = m.occ.importShapes(path, highestDimOnly=True)
    if got and all(d == 2 for d, _t in got):                             # IGES carries loose faces: sew them into a solid
        try:
            v = m.occ.addVolume([m.occ.addSurfaceLoop([t for _d, t in got], sewing=True)])
        except Exception:                                                # gmsh raises plain exceptions; the faces stay faces
            s.warn(f"IGESIN: the {len(got)} faces in the file do not close one volume and were read as areas")
        else:
            m.occ.remove(got, recursive=True)
            got = [(3, v)]
    m.changed()
    m.adopt(got)
    s.out(f" {len(got)} shapes read from {path}")


# --------------------------------------------------------------------------- meshes
def write_mesh(s, path: str):
    """The finite element mesh: .msh and other formats through gmsh, or an Elmer mesh folder for a path without an ending.

    Elements are grouped by material.  Components become named groups, and so do the faces on areas (or lines, in 2D) of the
    solid model, which is where the other tools put their boundary conditions."""
    db = s.db
    if not db.elems:
        raise ApdlError("there are no elements to write")
    ids = sorted(db.nodes)
    bulk: dict = {}
    codes = {}
    for i, e in sorted(db.elems.items()):
        code, nodes = codes[i] = element_shape(s, i)
        bulk.setdefault((_dim(code), e.mat), {}).setdefault(code, []).append((i, nodes))
    top = max(d for d, _m in bulk)
    faces = [f for _i, _k, f in exterior_faces(s, [i for i, (c, _n) in codes.items() if _dim(c) == top])]
    skin = _skin(s, faces, top)
    if os.path.splitext(path)[1].lower() in MESHES:
        _gmsh_write(s, path, ids, bulk, skin, top)
    else:
        em = ElmerMesh()
        at = {n: k for k, n in enumerate(ids, 1)}
        em.nodes = np.array([db.nodes[n].xyz for n in ids])
        for (d, mat), by in sorted(bulk.items()):
            for code, cells in by.items():
                if d == top:
                    em.bulk.append((mat, code, np.array([[at[n] for n in c] for _i, c in cells])))
        names = {}
        for b, (name, fs) in enumerate(sorted(skin.items()), 1):
            names[b] = name
            for size in sorted({len(f) for f in fs}):
                em.boundary.append((b, _face_code(size, top), np.array([[at[n] for n in f] for f in fs if len(f) == size])))
        em.write(path)
        with open(os.path.join(path, "mesh.names"), "w", encoding="utf-8") as f:
            f.write("! ----- names for bodies -----\n")
            f.writelines(f"$ mat{m} = {m}\n" for d, m in sorted(bulk) if d == top)
            f.write("! ----- names for boundaries -----\n")
            f.writelines(f"$ {n} = {b}\n" for b, n in names.items())
    s.out(f" mesh written to {path}")


def _dim(code) -> int:
    return {1: 0, 2: 1, 3: 2, 4: 2}.get(code // 100, 3)


def _face_code(size, top) -> int:
    return {2: 202, 3: 203}[size] if top == 2 else {3: 303, 4: 404, 6: 306, 8: 408}[size]


def _skin(s, faces, top) -> dict[str, list]:
    """Outside faces by name: node components first, then the areas or lines of the solid model, the rest as 'outside'."""
    db, out = s.db, {}
    comps = [(n, set(items)) for n, (k, items) in sorted(db.comps.items()) if k == "NODE"]
    where: dict = {}
    if db.solid is not None:
        kind = "AREA" if top == 3 else "LINE"
        for (k, i), rec in db.solid.mesh.items():
            if k == kind:
                where |= {frozenset(c): f"{kind}{i}" for c in rec["cells"]}
    for f in faces:
        corners = frozenset(f[:2 if top == 2 else 3 if len(f) in (3, 6) else 4])
        name = next((n for n, items in comps if items.issuperset(f)), None) or where.get(corners, "outside")
        out.setdefault(name, []).append(f)
    return out


def _to_gmsh() -> dict:
    out = {}
    for g, (e, perm) in GMSH_TO_ELMER.items():
        out[e] = (g, None if perm is None else np.argsort(perm))
    out[715] = (18, np.array([0, 1, 2, 3, 4, 5, 6, 8, 12, 7, 13, 14, 9, 11, 10]))
    out[613] = (19, np.array([0, 1, 2, 3, 4, 5, 8, 9, 6, 10, 7, 11, 12]))
    return out


def _gmsh_write(s, path, ids, bulk, skin, top):
    import gmsh

    from ..gmsh_session import session
    here = gmsh.model if s.db.solid is not None else None
    if here is None:                                                     # no solid model: a session of its own
        with session("mesh"):
            _fill(s, path, ids, bulk, skin, top)
        return
    s.db.solid.sync()
    home = here.getCurrent()
    here.add("mesh out")
    try:
        _fill(s, path, ids, bulk, skin, top)
    finally:
        here.remove()
        here.setCurrent(home)


def _fill(s, path, ids, bulk, skin, top):
    import gmsh
    g, table = gmsh.model, _to_gmsh()
    first, tag, num = True, 0, 0

    def put(d, name, by_code):
        nonlocal first, tag, num
        tag += 1
        g.addDiscreteEntity(d, tag)
        if first:                                                        # nodes belong to some entity; the first takes them all
            g.mesh.addNodes(d, tag, ids, np.array([s.db.nodes[n].xyz for n in ids]).ravel())
            first = False
        for code, conn in by_code.items():
            if code not in table:
                raise Unsupported(f"elements of shape {code} cannot be written to this format yet")
            kind, perm = table[code]
            c = np.array(conn)
            c = c if perm is None else c[:, perm]
            g.mesh.addElementsByType(tag, kind, list(range(num + 1, num + len(c) + 1)), c.ravel())
            num += len(c)
        g.addPhysicalGroup(d, [tag], name=name)
    for (d, mat), by in sorted(bulk.items(), reverse=True):
        put(d, f"MAT{mat}", {c: [n for _i, n in cells] for c, cells in by.items()})
    for name, fs in sorted(skin.items()):
        put(top - 1, name, {_face_code(k, top): [f for f in fs if len(f) == k] for k in sorted({len(f) for f in fs})})
    gmsh.write(path)


def save(s, path: str):
    """Write the model to a file the user names; the ending picks the format."""
    ext = os.path.splitext(path)[1].lower()
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    if ext in GEOMETRY:
        write_geometry(s, path)
    elif ext == ".cdb":
        from .solidload import transfer
        transfer(s)
        write_archive(s, path)
    elif ext in MESHES or ext == "":
        write_mesh(s, path)
    else:
        raise ApdlError(f"cannot write {ext} files: use {', '.join(('.cdb',) + MESHES + GEOMETRY)}, or a folder name for an Elmer mesh")
