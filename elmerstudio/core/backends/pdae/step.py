"""STEP files for pdae-asymp: one per domain, its edges (2D) or faces (3D) named after Elmer Studio's boundaries.

OpenCASCADE writes the exact shape (circles stay circles), so the solver sees the outline of the geometry and not a
polygon.  It writes neither the names of the boundaries nor the length unit of the component; both are added here.
Boundary 3 becomes the STEP name ``b3``, so a condition on it reads ``on(D1.b3): ...`` in the model.

Everything here runs inside ``gmsh_session.session()`` on the geometry that GeometryBuilder has just built.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np

from .refusal import PdaeRefusal

SI_PREFIX = {1.0: "$", 1e-1: ".DECI.", 1e-2: ".CENTI.", 1e-3: ".MILLI.", 1e-6: ".MICRO.", 1e-9: ".NANO.",
             1e3: ".KILO.", 1e6: ".MEGA."}


# --------------------------------------------------------------------------- reading
class Ref(int):
    """A reference to another record, #12."""


_TOKEN = re.compile(r"\s*(?:(#\d+)|('(?:[^']|'')*')|([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)|(\.\w+\.)|([(),$*])|([A-Z_][A-Z0-9_]*))")
_RECORD = re.compile(r"#(\d+)\s*=\s*(.*?);(?=\s*(?:#\d+\s*=|ENDSEC))", re.S)


def parse(text: str) -> dict[int, list]:
    """The records of a STEP file: number -> [(entity name, arguments)], several for a complex record."""
    out = {}
    for m in _RECORD.finditer(text[text.index("DATA;"):]):
        tokens = [next(g for g in t.groups() if g is not None) for t in _TOKEN.finditer(m.group(2).replace("\n", ""))]
        pos = 0

        def value():
            nonlocal pos
            t = tokens[pos]
            pos += 1
            if t == "(":
                items = []
                while tokens[pos] != ")":
                    if tokens[pos] == ",":
                        pos += 1
                        continue
                    items.append(value())
                pos += 1
                return items
            if t[0] == "#":
                return Ref(t[1:])
            if t[0] == "'":
                return t[1:-1]
            if t[0] in "+-0123456789":
                return float(t)
            if t[0].isalpha() and pos < len(tokens) and tokens[pos] == "(":        # an entity, or a typed value
                return (t, value())
            return t
        first = value()
        out[int(m.group(1))] = first if isinstance(first, list) else [first]
    return out


def _args(rec: dict, ref: int, *names: str) -> list | None:
    for part in rec.get(int(ref), []):
        if isinstance(part, tuple) and part[0] in names:
            return part[1]
    return None


def _point(rec, ref) -> np.ndarray:
    p = [float(v) for v in _args(rec, ref, "CARTESIAN_POINT", "DIRECTION")[1]]
    return np.array(p + [0.0] * (3 - len(p)))


def _vertex(rec, ref) -> np.ndarray:
    return _point(rec, _args(rec, ref, "VERTEX_POINT")[1])


def _basis(rec, ref) -> int:
    """The curve behind a SURFACE_CURVE, SEAM_CURVE or TRIMMED_CURVE."""
    while True:
        a = _args(rec, ref, "SURFACE_CURVE", "SEAM_CURVE", "TRIMMED_CURVE", "INTERSECTION_CURVE")
        if a is None:
            return int(ref)
        ref = a[1]


def _spline_middle(degree: int, poles: np.ndarray, weights: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """The point of a (rational) B-spline curve at the middle of its parameter range, by de Boor's scheme."""
    n = len(poles) - 1
    t = 0.5 * (knots[degree] + knots[n + 1])
    k = int(np.clip(np.searchsorted(knots, t, side="right") - 1, degree, n))
    d = np.column_stack([poles * weights[:, None], weights])[k - degree:k + 1].copy()
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            lo, hi = knots[j + k - degree], knots[j + 1 + k - r]
            a = (t - lo) / (hi - lo) if hi > lo else 0.0
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[degree, :3] / d[degree, 3]


def edge_points(rec: dict, eid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start, end and a point in between of an EDGE_CURVE."""
    a = _args(rec, eid, "EDGE_CURVE")
    p, q, curve = _vertex(rec, a[1]), _vertex(rec, a[2]), _basis(rec, a[3])
    conic = _args(rec, curve, "CIRCLE", "ELLIPSE")
    if conic is not None:
        frame = _args(rec, conic[1], "AXIS2_PLACEMENT_3D", "AXIS2_PLACEMENT_2D")
        c = _point(rec, frame[1])
        z = _point(rec, frame[2]) if len(frame) > 3 and isinstance(frame[2], Ref) else np.array([0.0, 0.0, 1.0])
        x = _point(rec, frame[3]) if len(frame) > 3 and isinstance(frame[3], Ref) else np.array([1.0, 0.0, 0.0])
        y = np.cross(z, x)
        ra = float(conic[2])
        rb = float(conic[3]) if len(conic) > 3 else ra
        at = lambda v: math.atan2(np.dot(v - c, y) / rb, np.dot(v - c, x) / ra)  # noqa: E731
        s, e = at(p), at(q)
        forward = a[4] != ".F."
        span = (e - s) % (2 * math.pi) if forward else -((s - e) % (2 * math.pi))
        if abs(span) < 1e-9 or np.allclose(p, q, rtol=0, atol=1e-9 * ra):
            span = 2 * math.pi
        m = s + 0.5 * span
        return p, q, c + ra * math.cos(m) * x + rb * math.sin(m) * y
    spline = _args(rec, curve, "B_SPLINE_CURVE_WITH_KNOTS")
    if spline is not None:
        whole = _args(rec, curve, "B_SPLINE_CURVE")         # a complex record keeps poles and knots apart
        head = whole if whole is not None else spline[1:]
        mult, knots = [v for v in spline if isinstance(v, list)][-2:]
        poles = np.array([_point(rec, r) for r in head[1]])
        rational = _args(rec, curve, "RATIONAL_B_SPLINE_CURVE")
        w = np.array([float(v) for v in rational[0]]) if rational else np.ones(len(poles))
        full = np.repeat([float(v) for v in knots], [int(v) for v in mult])
        return p, q, _spline_middle(int(head[0]), poles, w, full)
    return p, q, 0.5 * (p + q)


# --------------------------------------------------------------------------- naming
def _curve_tags(rec: dict, edges: list[int], tags: list[int], tol: float) -> dict[int, int]:
    """Which gmsh curve each EDGE_CURVE is: the one that all three of its points lie on."""
    import gmsh
    found, left = {}, []
    for e in edges:
        pts = edge_points(rec, e)
        on = []
        for t in tags:
            near, _ = gmsh.model.getClosestPoint(1, t, np.concatenate(pts).tolist())
            ends = [gmsh.model.getValue(0, p, []) for _d, p in gmsh.model.getBoundary([(1, t)], oriented=False)]
            if np.max(np.abs(np.reshape(near, (-1, 3)) - pts)) <= tol and \
                    all(min(np.max(np.abs(v - p)) for v in pts[:2]) <= tol for p in ends):
                on.append(t)
        if len(on) == 1:
            found[e] = on[0]
        else:
            left.append(e)
    rest = [t for t in tags if t not in found.values()]
    if len(left) == 1 and len(rest) == 1:
        found[left[0]] = rest[0]
    return found


def _faces(rec: dict) -> dict[int, tuple[str, set[int]]]:
    """ADVANCED_FACE -> (kind of its surface, its EDGE_CURVE numbers)."""
    out = {}
    for fid in rec:
        a = _args(rec, fid, "ADVANCED_FACE")
        if a is None:
            continue
        edges = set()
        for bound in a[1]:
            loop = _args(rec, _args(rec, bound, "FACE_BOUND", "FACE_OUTER_BOUND")[1], "EDGE_LOOP")
            for oe in (loop[1] if loop else []):
                edges.add(int(_args(rec, oe, "ORIENTED_EDGE")[3]))
        kinds = [p[0] for p in rec.get(int(a[2]), []) if isinstance(p, tuple)]
        out[fid] = (kinds[0] if kinds else "", edges)
    return out


_SURFACES = {"Plane": "PLANE", "Cylinder": "CYLINDRICAL_SURFACE", "Sphere": "SPHERICAL_SURFACE",
             "Cone": "CONICAL_SURFACE", "Torus": "TOROIDAL_SURFACE"}


def _face_tags(rec: dict, tags: list[int], tol: float) -> dict[int, int]:
    """Which gmsh surface each ADVANCED_FACE is: the one with the same edges, then the same kind of surface."""
    import gmsh
    faces = _faces(rec)
    skin = {t: {abs(c) for _d, c in gmsh.model.getBoundary([(2, t)], combined=False, oriented=False)} for t in tags}
    curves = sorted(set().union(*skin.values())) if skin else []
    edge = _curve_tags(rec, sorted(set().union(*(e for _k, e in faces.values()))), curves, tol)
    found, left = {}, []
    for f, (kind, edges) in faces.items():
        mine = {edge[e] for e in edges if e in edge}
        same = [t for t in tags if skin[t] == mine]
        if len(same) > 1:
            same = [t for t in same if _SURFACES.get(gmsh.model.getType(2, t), "") == kind]
        if len(same) == 1 and same[0] not in found.values():
            found[f] = same[0]
        else:
            left.append(f)
    rest = [t for t in tags if t not in found.values()]
    if len(left) == 1 and len(rest) == 1:
        found[left[0]] = rest[0]
    return found


def _with_unit(text: str, scale: float) -> str:
    """The length unit of the component in place of the one OpenCASCADE wrote (the numbers are in this unit)."""
    metre = re.compile(r"LENGTH_UNIT\(\)\s+NAMED_UNIT\(\*\)\s+SI_UNIT\(\s*[.\w$]+\s*,\s*\.METRE\.\s*\)")
    key = next((v for k, v in SI_PREFIX.items() if math.isclose(scale, k, rel_tol=1e-9)), None)
    if key is None:                     # inch, foot, ...: the model carries the factor, the file is without a prefix
        key = "$"
    return metre.sub(f"LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({key},.METRE.)", text)


def _circles(text: str) -> str:
    """OpenCASCADE writes some full circles as ellipses with equal axes; a circle is what the solver knows best."""
    def repl(m):
        a, b = float(m.group(3)), float(m.group(4))
        return f"{m.group(1)}CIRCLE({m.group(2)},{m.group(3)})" if math.isclose(a, b, rel_tol=1e-12) else m.group(0)
    return re.sub(r"(=\s*)ELLIPSE\((\s*'[^']*'\s*,\s*#\d+)\s*,\s*([-+.\dE]+)\s*,\s*([-+.\dE]+)\s*\)", repl, text)


def boundary_name(b: int) -> str:
    return f"b{b}"


def write_domain(geo, domain: int, path: str) -> dict[int, str]:
    """Write *domain* of the geometry in the current gmsh model to *path*; returns boundary number -> its STEP name."""
    import gmsh
    sd = geo.sdim
    tag = geo.tag_of["domain"][domain]
    skin = [t for _d, t in gmsh.model.getBoundary([(sd, tag)], combined=False, oriented=False)]
    if len(skin) != len(set(skin)) and sd == 2:
        twice = sorted({geo.num_of["boundary"][t] for t in skin if skin.count(t) > 1})
        raise PdaeRefusal(f"boundary {', '.join(map(str, twice))} lies inside domain {domain} (a slit): a polynomial has "
                          "one value on both of its sides")
    gmsh.model.setVisibility(gmsh.model.getEntities(), 0)
    gmsh.model.setVisibility([(sd, tag)], 1, recursive=True)
    gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 1)
    unit = gmsh.option.getString("Geometry.OCCTargetUnit")
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")       # or it multiplies the numbers by the unit
    try:
        gmsh.write(path)
    finally:
        gmsh.option.setString("Geometry.OCCTargetUnit", unit)
        gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 0)
        gmsh.model.setVisibility(gmsh.model.getEntities(), 1)
    with open(path, encoding="utf-8", errors="replace") as f:
        text = _circles(_with_unit(f.read(), geo.scale))
    rec = parse(text)
    tol = max(1e-7 * geo.diag, 1e-12)
    tags = sorted(set(skin))
    if sd == 2:
        edges = [i for i in rec if _args(rec, i, "EDGE_CURVE") is not None]
        found, kind = _curve_tags(rec, edges, tags, tol), "EDGE_CURVE"
    else:
        found, kind = _face_tags(rec, tags, tol), "ADVANCED_FACE"
        edges = list(_faces(rec))
    if len(found) != len(edges) or set(found.values()) != set(tags):
        raise PdaeRefusal(f"the boundaries of domain {domain} could not be recognised in the STEP file that was written "
                          f"for it ({len(found)} of {len(edges)})")
    names = {}
    for i, t in found.items():
        b = geo.num_of["boundary"][t]
        names[b] = boundary_name(b)
        text, n = re.subn(rf"(#{i}\s*=\s*{kind}\s*\(\s*)'[^']*'", rf"\g<1>'{names[b]}'", text, count=1)
        if n != 1:
            raise PdaeRefusal(f"boundary {b} could not be named in the STEP file of domain {domain}")
    text = re.sub(r"FILE_NAME\(.*?\);", f"FILE_NAME('{os.path.basename(path)}','',(''),(''),'','Elmer Studio','');", text,
                  count=1, flags=re.S)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return names
