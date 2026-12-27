"""PREP7 solid modelling commands: keypoints, lines, areas, volumes, primitives, booleans, copies and extrusions."""
from __future__ import annotations

import math

import numpy as np

from .commands import command
from .solid import DIM, KIND, NAMES, circle, model
from .values import ApdlError, Unsupported

LETTER = {"K": "KP", "L": "LINE", "A": "AREA", "V": "VOLU"}


def _pick(s, a, i, kind):
    """Numbers of field *i*: ALL, a component, or one entity (a sign is dropped)."""
    return [abs(n) for n in s.db.pick(a, i, kind)]


def _list(s, a, first, kind, last=None):
    out = []
    for i in range(first, (last or len(a)) + 1):
        if not a.blank(i):
            out += _pick(s, a, i, kind)
    return list(dict.fromkeys(out))


def _numbering_note(s):
    if not getattr(s, "_numbering_told", False):
        s._numbering_told = True
        s.note("lines, areas and volumes made by primitives, extrusions and booleans can have other numbers than in Mechanical "
               "APDL: select them by location or attribute, not by number")


# --------------------------------------------------------------------------- keypoints
@command("K")
def _k(s, a):
    model(s).keypoint(s.db.cs().to_global([a.num(i, 0.0) for i in (2, 3, 4)]), a.int(1, 0))


@command("KNODE")
def _knode(s, a):
    model(s).keypoint(s.db.node_xyz(a.int(2)), a.int(1, 0))


@command("KBETW")
def _kbetw(s, a):
    m, cs = model(s), s.db.cs()
    p, q = (cs.to_local(m.centre("KP", a.int(i))) for i in (1, 2))
    v = a.num(5, 0.5)
    if a.label(4, "RATIO", "DIST", default="RATIO") == "DIST":
        if cs.kind:
            raise ApdlError("KBETW,,,,DIST needs a Cartesian coordinate system")
        v /= np.linalg.norm(q - p)
    m.keypoint(cs.to_global(p + (q - p) * v), a.int(3, 0))


@command("KCENTER")
def _kcenter(s, a):
    m = model(s)
    if a.label(1, "KP", "LINE") == "KP":
        p = [m.centre("KP", a.int(i)) for i in (2, 3, 4)]
        c = _arc_centre(*p, a.num(5, 0.0)) if a.num(5, 0.0) else circle(*p)
        c = c[0] if isinstance(c, tuple) else c
    else:
        _u, p, _s = m.curve(a.int(2), 9)
        c = circle(p[0], p[len(p) // 2], p[-2]) if len(p) > 4 else None
        c = c[0] if c else None
    if c is None:
        raise ApdlError("KCENTER: the three locations lie on one line")
    m.keypoint(c, a.int(6, 0))


@command("KFILL")
def _kfill(s, a):
    m, cs = model(s), s.db.cs()
    n1, n2 = a.int(1), a.int(2)
    n = a.int(3, abs(n2 - n1) - 1)
    inc = a.int(5, 0) or int((n2 - n1) / (n + 1)) or 1
    start, space = a.int(4, n1 + inc), a.num(6, 1.0, True)
    p, q = cs.to_local(m.centre("KP", n1)), cs.to_local(m.centre("KP", n2))
    for k, t in enumerate(division(n + 1, space)[1:-1]):
        m.keypoint(cs.to_global(p + (q - p) * t), start + k * inc)


@command("KL")
def _kl(s, a):
    m = model(s)
    _u, p, d = m.curve(a.int(1))
    r = a.num(2, 0.5)
    m.keypoint([np.interp(r * d[-1], d, p[:, k]) for k in range(3)], a.int(3, 0))


@command("KMODIF")
def _kmodif(s, a):
    m, cs = model(s), s.db.cs()
    for n in _pick(s, a, 1, "KP"):
        p = cs.to_local(m.centre("KP", n))
        m.keypoint(cs.to_global([a.num(i + 2, p[i]) for i in range(3)]), n)


@command("KDIST")
def _kdist(s, a):
    d = model(s).centre("KP", a.int(2)) - model(s).centre("KP", a.int(1))
    s.par.vars["_RETURN"] = float(np.linalg.norm(d))
    s.out(f" distance {np.linalg.norm(d):.8g}  dx {d[0]:.8g}  dy {d[1]:.8g}  dz {d[2]:.8g}")


def division(n: int, space: float) -> np.ndarray:
    """n + 1 positions from 0 to 1.  *space* is last over first division; negative: middle over end division."""
    if n < 2 or abs(space) in (0.0, 1.0):
        return np.linspace(0, 1, n + 1)
    if space > 0:
        d = space ** (np.arange(n) / (n - 1))
    else:
        half = (n + 1) // 2
        d = abs(space) ** (np.arange(half) / max(1, half - 1))
        d = np.concatenate([d, d[::-1][n % 2:]])
    return np.concatenate([[0.0], np.cumsum(d) / d.sum()])


# --------------------------------------------------------------------------- lines
def _divisions(s, a, line, i):
    if not a.blank(i):
        model(s).size[("LINE", line)] = {"ndiv": a.int(i, 1), "space": a.num(i + 1, 1.0, True), "hard": True}


@command("L")
def _l(s, a):
    if any(not a.blank(i) for i in range(5, 11)):
        raise Unsupported("L with end slopes is not supported yet")
    m = model(s)
    _divisions(s, a, m.line_in(s.db.cs(), *(_one(s, a, i, "KP") for i in (1, 2))), 3)


@command("LSTR")
def _lstr(s, a):
    model(s).straight(_one(s, a, 1, "KP"), _one(s, a, 2, "KP"))


def _one(s, a, i, kind) -> int:
    n = _pick(s, a, i, kind)
    if len(n) != 1:
        raise ApdlError(f"{a.name}: field {i} needs one {NAMES[kind]}")
    return n[0]


def _arc_centre(p, q, side, rad):
    chord, mid = q - p, (p + q) / 2
    n = np.cross(chord, side - p)
    if np.linalg.norm(n) == 0:
        raise ApdlError("the third point of an arc must not lie on the line through its ends")
    h2 = rad * rad - chord @ chord / 4
    if h2 < -1e-9 * rad * rad:
        raise ApdlError(f"an arc of radius {abs(rad):g} does not reach between points {np.linalg.norm(chord):g} apart")
    v = np.cross(n, chord)
    return mid + v / np.linalg.norm(v) * math.sqrt(max(h2, 0)) * (1 if rad > 0 else -1)


@command("LARC")
def _larc(s, a):
    m = model(s)
    k1, k2 = _one(s, a, 1, "KP"), _one(s, a, 2, "KP")
    p, q, c = m.centre("KP", k1), m.centre("KP", k2), m.centre("KP", _one(s, a, 3, "KP"))
    if a.num(4, 0.0) == 0:
        if circle(p, c, q) is None:
            raise ApdlError("LARC: the three keypoints lie on one line")
        m.arc(k1, k2, c)
        return
    o = _arc_centre(p, q, c, a.num(4))
    d = (p + q) / 2 - o
    if np.linalg.norm(d) < 1e-9 * abs(a.num(4)):                       # half a circle, away from the third point
        n = np.cross(q - p, c - p)
        d = -np.cross(n, q - p) * (1 if a.num(4) > 0 else -1)
    m.arc(k1, k2, o + d / np.linalg.norm(d) * abs(a.num(4)))


def _ring(m, o, x, y, r, a0, a1, nseg=0) -> tuple[list[int], list[int]]:
    """Keypoints and arcs of a circle or a sector (degrees), in pieces of at most 90 degrees."""
    full = abs(abs(a1 - a0) - 360) < 1e-9
    n = nseg or max(1, math.ceil(abs(a1 - a0) / 90 - 1e-9))

    def at(t):
        t = math.radians(t)
        return o + r * (math.cos(t) * x + math.sin(t) * y)
    ang = np.linspace(a0, a1, n + 1)
    if full and n == 1:
        raise Unsupported("a full circle in one line is not supported: use at least two segments")
    k = [m.keypoint(at(t)) for t in (ang[:-1] if full else ang)]
    lines = [m.arc(k[i], k[(i + 1) % len(k)], at((ang[i] + ang[i + 1]) / 2)) for i in range(n)]
    return k, lines


@command("CIRCLE")
def _circle(s, a):
    m, wp = model(s), s.db.wp
    o = m.centre("KP", _one(s, a, 1, "KP"))
    z = wp.rot[:, 2] if a.blank(3) else m.centre("KP", _one(s, a, 3, "KP")) - o
    z = z / np.linalg.norm(z)
    x = wp.rot[:, 0] if a.blank(4) else m.centre("KP", _one(s, a, 4, "KP")) - o
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-12:
        x = wp.rot[:, 1] - (wp.rot[:, 1] @ z) * z
    x = x / np.linalg.norm(x)
    _ring(m, o, x, np.cross(z, x), a.num(2), 0.0, a.num(5, 360.0, True), a.int(6, 0))


@command("BSPLIN")
def _bsplin(s, a):
    m = model(s)
    if any(not a.blank(i) for i in range(7, 13)):
        raise Unsupported("BSPLIN with end slopes is not supported yet")
    k = _list(s, a, 1, "KP", 6)
    if len(k) < 2:
        raise ApdlError("BSPLIN needs two keypoints or more")
    m.straight(*k) if len(k) == 2 else m.spline(k[0], [m.centre("KP", n) for n in k[1:-1]], k[-1])


def _rebuild(s, line, a_kp, b_kp):
    """Replace a free line by the part of itself between two keypoints that lie on it."""
    m = model(s)
    if m.owners("LINE", line):
        raise Unsupported(f"line {line} bounds an area; changing it is not supported yet")
    t = m.shape("LINE", line)
    keep = {k: v.get(("LINE", line)) for k, v in (("attr", m.attr),)}
    if t != "Line":
        _u, p, d = m.curve(line)
        s0, s1 = (float(d[np.argmin(np.linalg.norm(p - m.centre("KP", k), axis=1))]) for k in (a_kp, b_kp))
        mid = np.array([np.interp((s0 + s1) / 2, d, p[:, k]) for k in range(3)])
        if m.radius(line) is None:
            raise Unsupported("dividing a spline is not supported yet")
    m.occ.remove([m.dt("LINE", line)])
    m.forget("LINE", line)
    m.changed()
    new = m._line(m.occ.addLine(m.tag["KP"][a_kp], m.tag["KP"][b_kp]), line) if t == "Line" else None
    if new is None:
        new = m.arc(a_kp, b_kp, mid)
        if new != line:
            m.tag["LINE"][line] = m.tag["LINE"].pop(new)
            m.num["LINE"][m.tag["LINE"][line]] = line
            s.db.sel["LINE"] = s.db.sel["LINE"] - {new} | {line}
    if keep["attr"]:
        m.attr[("LINE", line)] = keep["attr"]


@command("LFILLT")
def _lfillt(s, a):
    m = model(s)
    l1, l2, r = _one(s, a, 1, "LINE"), _one(s, a, 2, "LINE"), a.num(3)
    e1, e2 = m.kps(l1), m.kps(l2)
    common = set(e1) & set(e2)
    if len(common) != 1:
        raise ApdlError(f"LFILLT: lines {l1} and {l2} do not meet in one keypoint")
    if any(m.shape("LINE", i) != "Line" for i in (l1, l2)):
        raise Unsupported("LFILLT between curved lines is not supported yet")
    c = common.pop()
    p1, p2 = (e1[0] if e1[1] == c else e1[1]), (e2[0] if e2[1] == c else e2[1])
    o = m.centre("KP", c)
    u, v = m.centre("KP", p1) - o, m.centre("KP", p2) - o
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    u, v = u / lu, v / lv
    half = math.acos(np.clip(u @ v, -1, 1)) / 2
    d = r / math.tan(half)
    if not 0 < d < min(lu, lv):
        raise ApdlError(f"LFILLT: a radius of {r:g} does not fit on lines {l1} and {l2}")
    t1, t2 = m.keypoint(o + d * u), m.keypoint(o + d * v)
    b = (u + v) / np.linalg.norm(u + v)
    centre = o + b * r / math.sin(half)
    _rebuild(s, l1, *((p1, t1) if e1[0] == p1 else (t1, p1)))
    _rebuild(s, l2, *((p2, t2) if e2[0] == p2 else (t2, p2)))
    m.arc(t1, t2, centre - b * r)
    if not a.blank(4):
        m.keypoint(centre, a.int(4))
    if not m.owners("KP", c):
        m.occ.remove([m.dt("KP", c)])
        m.forget("KP", c)
        m.changed()


@command("LDIV")
def _ldiv(s, a):
    m = model(s)
    n = a.int(4, 2)
    for line in _pick(s, a, 1, "LINE"):
        k1, k2 = m.kps(line)
        if a.raw(1).startswith("-"):
            k1, k2 = k2, k1
        _u, p, d = m.curve(line)
        if k1 != m.kps(line)[0]:
            p, d = p[::-1], d[-1] - d[::-1]
        cut = [a.num(2, 0.5, True)] if n == 2 else [k / n for k in range(1, n)]
        k = [k1] + [m.keypoint([np.interp(t * d[-1], d, p[:, j]) for j in range(3)], a.int(3, 0) if n == 2 else 0)
                    for t in cut] + [k2]
        pieces = []
        rad, straight = m.radius(line), m.shape("LINE", line) == "Line"
        if not straight and rad is None:
            raise Unsupported("dividing a spline is not supported yet")
        bounds = [0.0, *cut, 1.0]
        for j in range(1, n):
            mid = (bounds[j] + bounds[j + 1]) / 2 * d[-1]
            pieces.append((k[j], k[j + 1], [np.interp(mid, d, p[:, q]) for q in range(3)]))
        _rebuild(s, line, k[0], k[1])
        for x, y, mid in pieces:
            if straight:
                m.straight(x, y)
            else:                                                       # the interpolated middle, put back on the circle
                c = circle(p[0], p[len(p) // 3], p[2 * len(p) // 3])
                mid = c[0] + (mid - c[0]) / np.linalg.norm(mid - c[0]) * c[1]
                m.arc(x, y, mid)


@command("LCOMB")
def _lcomb(s, a):
    m = model(s)
    l1, l2 = _one(s, a, 1, "LINE"), _one(s, a, 2, "LINE")
    e1, e2 = m.kps(l1), m.kps(l2)
    c = set(e1) & set(e2)
    if len(c) != 1:
        raise ApdlError(f"LCOMB: lines {l1} and {l2} do not meet in one keypoint")
    c = c.pop()
    p, q = (e1[0] if e1[1] == c else e1[1]), (e2[0] if e2[1] == c else e2[1])
    if m.owners("LINE", l1) or m.owners("LINE", l2):
        raise Unsupported("LCOMB of lines that bound an area is not supported yet")
    if any(m.shape("LINE", i) != "Line" for i in (l1, l2)) or \
            np.linalg.norm(np.cross(m.centre("KP", c) - m.centre("KP", p), m.centre("KP", q) - m.centre("KP", c))) > 1e-9:
        raise Unsupported("LCOMB of lines that do not lie on one straight line is not supported yet")
    m.delete("LINE", [l1, l2], False)
    m._line(m.occ.addLine(m.tag["KP"][p], m.tag["KP"][q]), min(l1, l2))
    if a.int(3, 0) == 0 and not m.owners("KP", c):
        m.delete("KP", [c], False)


@command("LAREA")
def _larea(s, a):
    m = model(s)
    k1, k2, area = _one(s, a, 1, "KP"), _one(s, a, 2, "KP"), _one(s, a, 3, "AREA")
    t = m.tag["AREA"][area]
    m.sync()
    if m.shape("AREA", area) == "Plane":
        m.straight(k1, k2)
        return
    p, q = (np.array(m.g.getParametrization(2, t, m.centre("KP", k))) for k in (k1, k2))
    m.spline(k1, [np.array(m.g.getValue(2, t, p + (q - p) * x)) for x in np.linspace(0, 1, 17)[1:-1]], k2)


# --------------------------------------------------------------------------- areas and volumes from below
@command("A")
def _a(s, a):
    m, k = model(s), _list(s, a, 1, "KP", 18)
    if len(k) < 3:
        raise ApdlError("A needs three keypoints or more")
    lines = [m.line_in(s.db.cs(), x, y) for x, y in zip(k, k[1:] + k[:1])]
    p = np.array([m.centre("KP", n) for n in k])
    m.area(lines, normal=np.cross(p - p.mean(axis=0), np.roll(p, -1, axis=0) - p.mean(axis=0)).sum(axis=0))


@command("AL")
def _al(s, a):
    model(s).area(_list(s, a, 1, "LINE", 10))


@command("V")
def _v(s, a):
    """Eight keypoints, bottom then top; repeated ones make a prism or a tetrahedron."""
    m = model(s)
    k = [_one(s, a, i, "KP") for i in range(1, 9) if not a.blank(i)]
    if len(k) == 4:
        k = [k[0], k[1], k[2], k[2]] + [k[3]] * 4
    elif len(k) == 6:
        k = [k[0], k[1], k[2], k[2], k[3], k[4], k[5], k[5]]
    if len(k) != 8:
        raise ApdlError("V needs 4, 6 or 8 keypoints")
    faces = [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)]
    areas = []
    for f in faces:
        n = list(dict.fromkeys(k[i] for i in f))
        if len(n) < 3:
            continue
        lines = [m.line_in(s.db.cs(), x, y) for x, y in zip(n, n[1:] + n[:1])]
        old = next((i for i in m.owners("LINE", lines[0]) if {j for kk, j in m.below("AREA", [i]) if kk == "LINE"} == set(lines)), None)
        areas.append(old or m.area(lines))
    m.volume(areas)


@command("VA")
def _va(s, a):
    model(s).volume(_list(s, a, 1, "AREA", 10))


@command("ASKIN")
def _askin(s, a):
    m = model(s)
    lines = _list(s, a, 1, "LINE", 9)
    wires = [m.occ.addWire([m.tag["LINE"][i]]) for i in lines]
    out = m.occ.addThruSections(wires, makeSolid=False, makeRuled=len(lines) == 2)
    m.changed()
    made = m.adopt([dt for dt in out if dt[0] == 2])
    _share(s, "AREA", made, [("LINE", i) for i in lines])


# --------------------------------------------------------------------------- primitives, on the working plane
def _wp(s, x, y, z=0.0):
    w = s.db.wp
    return w.origin + w.rot @ np.array([x, y, z], float)


def _polygon(s, pts, z=0.0):
    m = model(s)
    k = [m.keypoint(_wp(s, x, y, z)) for x, y in pts]
    lines = [m._line(m.occ.addLine(m.tag["KP"][i], m.tag["KP"][j])) for i, j in zip(k, k[1:] + k[:1])]
    p = np.array(pts, float)
    area = float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())
    if abs(area) < 1e-300:
        raise ApdlError("the shape has no area")
    return m.area(lines, normal=s.db.wp.rot[:, 2] * np.sign(area))


def _sector(s, xc, yc, r1, r2, a0, a1, z=0.0):
    """Disk, ring, or a part of either."""
    m, w = model(s), s.db.wp
    r1, r2 = sorted((abs(r1), abs(r2)))
    a0, a1 = sorted((a0, a1))
    if r2 <= 0:
        raise ApdlError("a circle needs a radius")
    if r1 == r2:
        r1 = 0.0
    o, x, y = _wp(s, xc, yc, z), w.rot[:, 0], w.rot[:, 1]
    full = abs(a1 - a0 - 360) < 1e-9
    k2, l2 = _ring(m, o, x, y, r2, a0, a1)
    if full:
        inner = _ring(m, o, x, y, r1, a0, a1)[1] if r1 else []
        return m.area(l2 + inner, normal=w.rot[:, 2])
    if r1:
        k1, l1 = _ring(m, o, x, y, r1, a0, a1)
        return m.area([*l2, m.straight(k2[-1], k1[-1]), *l1, m.straight(k1[0], k2[0])], normal=w.rot[:, 2])
    c = m.keypoint(o)
    return m.area([*l2, m.straight(k2[-1], c), m.straight(c, k2[0])], normal=w.rot[:, 2])


def _prism(s, area, depth):
    """Extrude an area of the working plane, and turn it into a volume when there is a depth."""
    m = model(s)
    if not depth:
        return area
    _numbering_note(s)
    v = s.db.wp.rot[:, 2] * depth
    out = m.occ.extrude([m.dt("AREA", area)], *v)
    m.changed()
    return m.adopt([dt for dt in out if dt[0] == 3])[0]


@command("RECTNG")
def _rectng(s, a):
    x1, x2, y1, y2 = (a.num(i, 0.0) for i in range(1, 5))
    x1, x2, y1, y2 = *sorted((x1, x2)), *sorted((y1, y2))
    _polygon(s, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


@command("BLC4", "BLC5")
def _blc(s, a):
    x, y, w, h, d = (a.num(i, 0.0) for i in range(1, 6))
    if a.name == "BLC5":
        x, y = x - w / 2, y - h / 2
    x1, x2, y1, y2 = *sorted((x, x + w)), *sorted((y, y + h))
    _box(s, x1, x2, y1, y2, *sorted((0.0, d)))


def _box(s, x1, x2, y1, y2, z1, z2):
    """Areas in the order bottom, top, y low, y high, x low, x high."""
    m = model(s)
    if z1 == z2:
        _polygon(s, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], z1)
        return
    if x1 == x2 or y1 == y2:
        raise ApdlError("a block needs a length in every direction")
    k = [m.keypoint(_wp(s, x, y, z)) for z in (z1, z2) for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]

    def ln(i, j):
        return m._line(m.occ.addLine(m.tag["KP"][k[i]], m.tag["KP"][k[j]]))
    b, t, v = [ln(i, (i + 1) % 4) for i in range(4)], [ln(i + 4, (i + 1) % 4 + 4) for i in range(4)], [ln(i, i + 4) for i in range(4)]
    r = s.db.wp.rot
    m.volume([m.area(b, normal=-r[:, 2]), m.area(t, normal=r[:, 2]), m.area([b[0], v[1], t[0], v[0]], normal=-r[:, 1]),
              m.area([b[2], v[3], t[2], v[2]], normal=r[:, 1]), m.area([b[3], v[0], t[3], v[3]], normal=-r[:, 0]),
              m.area([b[1], v[2], t[1], v[1]], normal=r[:, 0])])


@command("BLOCK")
def _block(s, a):
    v = [a.num(i, 0.0) for i in range(1, 7)]
    if v[4] == v[5]:
        raise ApdlError("BLOCK needs a thickness: use RECTNG for an area")
    _box(s, *sorted(v[:2]), *sorted(v[2:4]), *sorted(v[4:]))


@command("PCIRC")
def _pcirc(s, a):
    _sector(s, 0, 0, a.num(1, 0.0), a.num(2, 0.0), a.num(3, 0.0), a.num(4, 360.0, True))


@command("CYL4")
def _cyl4(s, a):
    _prism(s, _sector(s, a.num(1, 0.0), a.num(2, 0.0), a.num(3, 0.0), a.num(5, 0.0), a.num(4, 0.0), a.num(6, 360.0, True)), a.num(7, 0.0))


@command("CYL5")
def _cyl5(s, a):
    x1, y1, x2, y2 = (a.num(i, 0.0) for i in range(1, 5))
    _prism(s, _sector(s, (x1 + x2) / 2, (y1 + y2) / 2, 0.0, math.hypot(x2 - x1, y2 - y1) / 2, 0.0, 360.0), a.num(5, 0.0))


@command("CYLIND")
def _cylind(s, a):
    z1, z2 = sorted((a.num(3, 0.0), a.num(4, 0.0)))
    _prism(s, _sector(s, 0, 0, a.num(1, 0.0), a.num(2, 0.0), a.num(5, 0.0), a.num(6, 360.0, True), z1), z2 - z1)


@command("PTXY")
def _ptxy(s, a):
    if not hasattr(s.db, "ptxy"):
        s.db.ptxy = []
    v = [a.num(i, 0.0) for i in range(1, len(a) + 1)]
    s.db.ptxy += list(zip(v[::2], v[1::2] + [0.0] * (len(v) % 2)))


@command("POLY", "PRISM")
def _poly(s, a):
    pts, s.db.ptxy = getattr(s.db, "ptxy", []), []
    if len(pts) < 3:
        raise ApdlError(f"{a.name} needs its corners from PTXY first")
    z1, z2 = (a.num(1, 0.0), a.num(2, 0.0)) if a.name == "PRISM" else (0.0, 0.0)
    _prism(s, _polygon(s, pts, z1), z2 - z1)


def _regular(n, r, theta, x=0.0, y=0.0):
    return [(x + r * math.cos(math.radians(theta + 360 * i / n)), y + r * math.sin(math.radians(theta + 360 * i / n))) for i in range(n)]


@command("RPOLY", "RPRISM", "RPR4")
def _rpoly(s, a):
    if a.name == "RPR4":
        n, x, y, r, th, d = a.int(1), a.num(2, 0.0), a.num(3, 0.0), a.num(4), a.num(5, 0.0), a.num(6, 0.0)
        _prism(s, _polygon(s, _regular(n, r, th, x, y)), d)
        return
    k = 1 if a.name == "RPOLY" else 3
    z1, z2 = (0.0, 0.0) if k == 1 else (a.num(1, 0.0), a.num(2, 0.0))
    n, side, major, minor = a.int(k), a.num(k + 1, 0.0), a.num(k + 2, 0.0), a.num(k + 3, 0.0)
    r = side / 2 / math.sin(math.pi / n) if side else major or minor / math.cos(math.pi / n)
    if n < 3 or not r:
        raise ApdlError(f"{a.name} needs at least three sides and a length or a radius")
    _prism(s, _polygon(s, _regular(n, r, 0.0), z1), z2 - z1)


@command("SPHERE", "SPH4", "SPH5", "CONE", "CON4", "TORUS")
def _round(s, a):
    """Solids of revolution from the kernel, placed on the working plane."""
    m, w = model(s), s.db.wp
    _numbering_note(s)

    def ball(x, y, r1, r2, t1=0.0, t2=360.0):
        r1, r2 = sorted((abs(r1), abs(r2)))
        c, ang = _wp(s, x, y), math.radians(t2 - t1)
        big = m.occ.addSphere(*c, r2, angle3=ang)
        if r1 and r1 != r2:
            m.occ.cut([(3, big)], [(3, m.occ.addSphere(*c, r1, angle3=ang))], tag=-1)
            m.occ.synchronize()
            big = max(t for d, t in m.occ.getEntities(3) if t not in m.num["VOLU"])
        return big, c, t1

    def place(t, c, turn):
        """The kernel builds about global axes through the point c; turn them into the working plane's."""
        ang, ax = _axis_angle(w.rot)
        if turn:
            m.occ.rotate([(3, t)], *c, 0, 0, 1, math.radians(turn))
        if ang:
            m.occ.rotate([(3, t)], *c, *ax, ang)
        m.changed()
        m.adopt([(3, t)])
    if a.name == "SPHERE":
        place(*ball(0, 0, a.num(1, 0.0), a.num(2, 0.0), *sorted((a.num(3, 0.0), a.num(4, 360.0, True)))))
    elif a.name == "SPH4":
        place(*ball(a.num(1, 0.0), a.num(2, 0.0), a.num(3, 0.0), a.num(4, 0.0)))
    elif a.name == "SPH5":
        x1, y1, x2, y2 = (a.num(i, 0.0) for i in range(1, 5))
        place(*ball((x1 + x2) / 2, (y1 + y2) / 2, 0.0, math.hypot(x2 - x1, y2 - y1) / 2))
    elif a.name in ("CONE", "CON4"):
        if a.name == "CONE":
            x = y = 0.0
            rb, rt, z1, z2 = (a.num(i, 0.0) for i in range(1, 5))
            t1, t2 = sorted((a.num(5, 0.0), a.num(6, 360.0, True)))
        else:
            x, y, rb, rt, z2 = (a.num(i, 0.0) for i in range(1, 6))
            z1, t1, t2 = 0.0, 0.0, 360.0
        c = _wp(s, x, y, z1)
        place(m.occ.addCone(*c, 0, 0, z2 - z1, rb, rt, angle=math.radians(t2 - t1)), c, t1)
    else:
        r = sorted((a.num(1, 0.0), a.num(2, 0.0), a.num(3, 0.0)))
        t1, t2 = sorted((a.num(4, 0.0), a.num(5, 360.0, True)))
        rmaj = a.num(3, 0.0)
        outer, inner = max(a.num(1, 0.0), a.num(2, 0.0)), min(a.num(1, 0.0), a.num(2, 0.0))
        if not 0 < outer < rmaj:
            raise ApdlError(f"TORUS: the major radius must exceed the outer radius ({r})")
        c = _wp(s, 0, 0)
        t = m.occ.addTorus(*c, rmaj, outer, angle=math.radians(t2 - t1))
        if inner:
            out, _ = m.occ.cut([(3, t)], [(3, m.occ.addTorus(*c, rmaj, inner, angle=math.radians(t2 - t1)))])
            t = out[0][1]
        place(t, c, t1)


def _axis_angle(r):
    ang = math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-12:
        return 0.0, (0, 0, 1)
    if abs(ang - math.pi) < 1e-9:
        v = np.linalg.eigh(r + r.T)[1][:, -1]
    else:
        v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return ang, v / np.linalg.norm(v)


# --------------------------------------------------------------------------- booleans
@command("BOPTN")
def _boptn(s, a):
    lab = a.label(1, "DEFA", "STAT", "KEEP", "NUMB", "NWARN", "VERSION")
    if lab == "KEEP":
        s.db.bkeep = a.label(2, "NO", "YES", default="NO") == "YES"
    elif lab == "DEFA":
        s.db.bkeep = False


@command("BTOL")
def _btol(s, a):
    import gmsh
    model(s)
    gmsh.option.setNumber("Geometry.ToleranceBoolean", 0.0 if a.raw(1).upper() == "DEFA" else a.num(1, 0.0))


def boolean(s, op, kind, objects, tool_kind=None, tools=(), keep=None):
    """op: cut, fuse, intersect or fragment.  Returns the numbers of the results of the first kind."""
    m = model(s)
    keep_o, keep_t = keep or ((s.db.bkeep,) * 2 if hasattr(s.db, "bkeep") else (False, False))
    _numbering_note(s)
    tool_kind = tool_kind or kind
    if not objects or op != "fragment" and not tools:
        raise ApdlError("the operation needs entities to work on")
    parents = [(kind, i) for i in objects] + [(tool_kind, i) for i in tools]
    m._parent_attr = {p: m.attr[p] for p in parents if p in m.attr}
    normal = {i: m.normal[i] for i in objects if i in m.normal} if kind == "AREA" else {}

    def run(occ):
        o, t = [m.dt(kind, i) for i in objects], [m.dt(tool_kind, i) for i in tools]
        kw = {"removeObject": not keep_o, "removeTool": not keep_t}
        out, mp = getattr(occ, op)(o, t, **kw)
        kids = list(zip(parents, mp)) if mp else [(parents[0], out)]
        return out, kids
    ids = m.change(run, () if keep_o and keep_t else parents)
    m._parent_attr = {}
    if kind == "AREA" and normal:
        n0 = next(iter(normal.values()))
        for i in ids:
            if i not in m.normal and i in m.tag["AREA"] and all(np.allclose(v, n0) for v in normal.values()):
                m.normal[i] = n0
    if not ids:
        s.warn("the boolean operation left nothing")
    return ids


def _sepo(s, a, i):
    """SEPO, KEEP1, KEEP2 of the subtraction commands."""
    if a.label(i, "SEPO", default="") == "SEPO":
        raise Unsupported("SEPO (separate boundaries after a subtraction) is not supported yet")
    base = getattr(s.db, "bkeep", False)
    return tuple({"KEEP": True, "DELETE": False, "": base}[a.label(j, "DELETE", "KEEP", default="")] for j in (i + 1, i + 2))


@command("VSBV", "ASBA", "ASBV", "LSBA", "LSBV", "LSBL")
def _subtract(s, a):
    k1, k2 = LETTER[a.name[0]], LETTER[a.name[3]]
    o, t = _pick(s, a, 1, k1), _pick(s, a, 2, k2)
    if k1 == k2:
        t = [i for i in t if i not in o] if a.raw(2).upper() == "ALL" else t
        o = [i for i in o if i not in t] if a.raw(1).upper() == "ALL" else o
        if set(o) & set(t):
            raise ApdlError(f"{a.name}: an entity cannot be subtracted from itself")
    boolean(s, "cut", k1, o, k2, t, _sepo(s, a, 3))


def _split(s, kind, objects, tool, keep_objects, drop_tool=True):
    """Divide entities by a surface, given as a dimtag."""
    m = model(s)
    if not objects:
        raise ApdlError("the operation needs entities to work on")
    parents = [(kind, i) for i in objects]
    m._parent_attr = {p: m.attr[p] for p in parents if p in m.attr}
    normal = {i: m.normal.get(i) for i in objects} if kind == "AREA" else {}

    def run(occ):
        o = [m.dt(kind, i) for i in objects]
        _out, mp = occ.fragment(o, tool, removeObject=not keep_objects, removeTool=drop_tool)
        pieces = list(dict.fromkeys(dt for x in mp[:len(o)] for dt in x))
        rest = [dt for x in mp[len(o):] for dt in x if dt not in pieces]
        if rest:
            occ.remove(rest, recursive=True)
        return pieces, list(zip(parents, mp))
    _numbering_note(s)
    ids = m.change(run, () if keep_objects else parents)
    m._parent_attr = {}
    n = next((v for v in normal.values() if v is not None), None)
    for i in ids:
        if n is not None and i not in m.normal:
            m.normal[i] = n
    return ids


@command("VSBW", "ASBW", "LSBW")
def _by_plane(s, a):
    m, kind = model(s), LETTER[a.name[0]]
    o = _pick(s, a, 1, kind)
    keep = a.label(3, "DELETE", "KEEP", default="KEEP" if getattr(s.db, "bkeep", False) else "DELETE") == "KEEP"
    m.sync()
    bb = np.array(m.g.getBoundingBox(-1, -1))
    size = 4 * (np.linalg.norm(bb[3:] - bb[:3]) + np.linalg.norm(s.db.wp.origin - (bb[3:] + bb[:3]) / 2))
    t = m.occ.addRectangle(-size, -size, 0, 2 * size, 2 * size)
    ang, ax = _axis_angle(s.db.wp.rot)
    if ang:
        m.occ.rotate([(2, t)], 0, 0, 0, *ax, ang)
    m.occ.translate([(2, t)], *s.db.wp.origin)
    _split(s, kind, o, [(2, t)], keep)


@command("VSBA", "ASBL")
def _by_lower(s, a):
    m = model(s)
    k1, k2 = LETTER[a.name[0]], LETTER[a.name[3]]
    o, t = _pick(s, a, 1, k1), _pick(s, a, 2, k2)
    keep = _sepo(s, a, 3)
    tool = m.occ.copy([m.dt(k2, i) for i in t])
    m.changed()
    _split(s, k1, o, tool, keep[0])
    if not keep[1]:
        m.delete(k2, [i for i in t if i in m.ids(k2) and not (k2 != "VOLU" and m.owners(k2, i))], True)


@command("VADD", "AADD")
def _add(s, a):
    kind = LETTER[a.name[0]]
    ids = _list(s, a, 1, kind)
    if len(ids) < 2:
        raise ApdlError(f"{a.name} needs two {NAMES[kind]}s or more")
    boolean(s, "fuse", kind, ids[:1], kind, ids[1:])


@command("VGLUE", "AGLUE", "LGLUE", "VOVLAP", "AOVLAP", "LOVLAP", "VPTN", "APTN", "LPTN")
def _fragment(s, a):
    kind = LETTER[a.name[0]]
    ids = _list(s, a, 1, kind)
    if len(ids) < 2:
        raise ApdlError(f"{a.name} needs two {NAMES[kind]}s or more")
    boolean(s, "fragment", kind, ids[:1], kind, ids[1:])


@command("VINV", "AINA", "LINL", "AINV", "LINV", "LINA")
def _common(s, a):
    k1, k2 = LETTER[a.name[0]], LETTER[a.name[3]]
    if k1 != k2:
        boolean(s, "intersect", k1, _pick(s, a, 1, k1), k2, _pick(s, a, 2, k2))
        return
    ids = _list(s, a, 1, k1)
    while len(ids) > 1:                                                 # what is common to all of them
        got = boolean(s, "intersect", k1, ids[:1], k1, ids[1:2])
        if not got:
            return
        ids = got + ids[2:]


# --------------------------------------------------------------------------- deletion and numbers
@command("KDELE", "LDELE", "ADELE", "VDELE")
def _dele(s, a):
    kind = LETTER[a.name[0]]
    ids = s.db.span(a, 1, kind)
    if ids:
        model(s).delete(kind, ids, a.int(4, 0) == 1)


def _merge(s, tol=None):
    """Merge coincident keypoints, lines, areas and volumes; the lowest number stays."""
    m = model(s)
    if tol:
        import gmsh
        gmsh.option.setNumber("Geometry.Tolerance", tol)
    m.sync()

    before = {k: set(v) for k, v in m.tag.items()}

    def run(occ):
        occ.removeAllDuplicates()
        return [], []
    m.change(run)
    for k, have in before.items():
        if new := set(m.tag[k]) - have:
            raise ApdlError(f"merging would cut entities that overlap (a new {NAMES[k]} {min(new)} came out): glue them with VGLUE or AGLUE")


def _share(s, kind, ids, others=()):
    """Make new neighbours share what lies between them.  Only the entities named take part: whatever else they touch or
    cross stays apart, as in APDL."""
    m = model(s)
    if len(ids) + len(others) < 2:
        return

    def run(occ):
        occ.fragment([m.dt(kind, ids[0])], [m.dt(kind, i) for i in ids[1:]] + [m.dt(*o) for o in others])
        return [], []
    m.change(run)


@command("NUMMRG")
def _nummrg(s, a):
    lab = a.label(1, "NODE", "ELEM", "KP", "MAT", "TYPE", "REAL", "SECT", "CP", "CE", "ALL")
    if a.label(4, "SELE", default="") == "SELE":
        raise Unsupported("NUMMRG,,,,SELE is not supported yet")
    high = a.label(5, "LOW", "HIGH", default="LOW") == "HIGH"
    if high:
        raise Unsupported("NUMMRG,,,,,HIGH is not supported yet")
    tol = a.num(2, 1e-4, True)
    if lab in ("NODE", "ALL"):
        merge_nodes(s, tol)
    if lab in ("ELEM", "ALL"):
        seen: dict = {}
        for i in sorted(s.db.sel["ELEM"]):
            e = s.db.elems[i]
            key = (tuple(sorted(e.nodes)), e.type, e.mat, e.real, e.sec, e.esys)
            if key in seen:
                del s.db.elems[i]
                s.db.sel["ELEM"].discard(i)
            seen.setdefault(key, i)
    if lab in ("KP", "ALL") and s.db.solid is not None:
        if any(k[0] != "KP" for k in s.db.solid.mesh):
            if lab == "KP":
                raise ApdlError("NUMMRG,KP: the solid model is meshed; merge before meshing")
        else:
            _merge(s, tol if not a.blank(2) else None)
    if lab in ("CP", "CE", "ALL"):
        for table, key in ((s.db.cp, lambda v: (v[0], tuple(sorted(v[1])))), (s.db.ce, lambda v: (v["const"], tuple(sorted(v["terms"].items()))))):
            if lab == ("CE" if table is s.db.cp else "CP"):
                continue
            have = set()
            for k in sorted(table):
                if key(table[k]) in have:
                    del table[k]
                else:
                    have.add(key(table[k]))
    if lab in ("MAT", "TYPE", "REAL", "SECT"):
        raise Unsupported(f"NUMMRG,{lab} is not supported yet")


def merge_nodes(s, tol) -> int:
    db = s.db
    ids = sorted(db.sel["NODE"])
    if not ids:
        return 0
    p = np.array([db.nodes[n].xyz for n in ids])
    cell = np.floor(p / tol).astype(np.int64)
    grid: dict = {}
    new = {}
    for k, n in enumerate(ids):
        hit = None
        for d in np.ndindex(3, 3, 3):
            for j in grid.get(tuple(cell[k] + d - np.array([1, 1, 1])), ()):
                if np.abs(p[k] - p[j]).max() <= tol and (hit is None or j < hit):
                    hit = j
        if hit is None:
            grid.setdefault(tuple(cell[k]), []).append(k)
        else:
            new[n] = ids[hit]
    if not new:
        return 0
    for e in db.elems.values():
        e.nodes = [new.get(n, n) for n in e.nodes]
    for table in (db.d, db.f, db.bf):
        for n in list(table):
            if n in new:
                for lab, v in table.pop(n).items():
                    table.setdefault(new[n], {}).setdefault(lab, v)
    _renumber_relations(db, new)
    for n in new:
        db.nodes.pop(n)
        db.node_solid.pop(n, None)
        db.sel["NODE"].discard(n)
    for name, (k, items) in list(db.comps.items()):
        if k == "NODE":
            db.comps[name] = (k, frozenset(new.get(n, n) for n in items))
    if db.solid is not None:
        for rec in db.solid.mesh.values():
            rec["nodes"] = [new.get(n, n) for n in rec["nodes"]]
            rec["cells"] = [tuple(new.get(n, n) for n in c) for c in rec["cells"]]
        db.solid.mids = {frozenset(new.get(q, q) for q in k): new.get(n, n) for k, n in db.solid.mids.items()}
    s.out(f" {len(new)} nodes merged")
    return len(new)


@command("NUMSTR")
def _numstr(s, a):
    lab = a.label(1, "NODE", "ELEM", "KP", "LINE", "AREA", "VOLU", "DEFA")
    if not hasattr(s.db, "numstr") or lab == "DEFA":
        s.db.numstr = {}
    if lab != "DEFA":
        s.db.numstr[lab] = a.int(2, 1)


@command("NUMCMP")
def _numcmp(s, a):
    db = s.db
    lab = a.label(1, "NODE", "ELEM", "KP", "LINE", "AREA", "VOLU", "MAT", "TYPE", "REAL", "CP", "SECN", "CE", "ALL")
    if lab in ("NODE", "ALL"):
        new = {n: k for k, n in enumerate(sorted(db.nodes), 1)}
        _renumber_nodes(db, new)
    if lab in ("ELEM", "ALL"):
        new = {n: k for k, n in enumerate(sorted(db.elems), 1)}
        db.elems = {new[i]: e for i, e in sorted(db.elems.items())}
        db.sel["ELEM"] = {new[i] for i in db.sel["ELEM"]}
        db.sfe = {(new[i], f): v for (i, f), v in db.sfe.items() if i in new}
        db.bfe = {new[i]: v for i, v in db.bfe.items() if i in new}
        _renumber_comps(db, "ELEM", new)
    for kind in DIM:
        if lab in (kind, "ALL") and db.solid is not None:
            m = db.solid
            new = {n: k for k, n in enumerate(sorted(m.ids(kind)), 1)}
            m.tag[kind] = {new[n]: t for n, t in m.tag[kind].items()}
            m.num[kind] = {t: n for n, t in m.tag[kind].items()}
            for name in ("attr", "size", "loads", "mesh"):
                setattr(m, name, {((k, new[n]) if k == kind else (k, n)): v for (k, n), v in getattr(m, name).items()})
            if kind == "KP":
                m.xyz = {new[n]: p for n, p in m.xyz.items()}
            if kind == "LINE":
                m.flipped = {new[n] for n in m.flipped}
                m.concat = [{new[n] for n in g if n in new} for g in m.concat]
            if kind == "AREA":
                m.normal = {new[n]: p for n, p in m.normal.items()}
            m._below.clear()
            m._point.clear()
            db.sel[kind] = {new[n] for n in db.sel[kind]}
            db.node_solid = {n: ((k, new[i]) if k == kind else (k, i)) for n, (k, i) in db.node_solid.items()}
            for e in db.elems.values():
                if e.solid and e.solid[0] == kind:
                    e.solid = (kind, new[e.solid[1]])
            _renumber_comps(db, kind, new)
    if lab in ("CP", "ALL"):
        db.cp = {k: v for k, (_n, v) in enumerate(sorted(db.cp.items()), 1)}
    if lab in ("CE", "ALL"):
        db.ce = {k: v for k, (_n, v) in enumerate(sorted(db.ce.items()), 1)}
    if lab in ("MAT", "TYPE", "REAL", "SECN"):
        raise Unsupported(f"NUMCMP,{lab} is not supported yet")


def _renumber_comps(db, kind, new):
    for name, (k, items) in list(db.comps.items()):
        if k == kind:
            db.comps[name] = (k, frozenset(new[i] for i in items if i in new))


def _renumber_relations(db, new):
    """Coupled sets and constraint equations after nodes got new numbers."""
    db.cp = {k: (lab, list(dict.fromkeys(new.get(n, n) for n in nodes))) for k, (lab, nodes) in db.cp.items()}
    for q in db.ce.values():
        terms: dict = {}
        for (n, lab), c in q["terms"].items():
            terms[new.get(n, n), lab] = terms.get((new.get(n, n), lab), 0.0) + c
        q["terms"] = terms


def _renumber_nodes(db, new):
    _renumber_relations(db, new)
    db.nodes = {new[n]: v for n, v in sorted(db.nodes.items())}
    db.sel["NODE"] = {new[n] for n in db.sel["NODE"]}
    db.node_solid = {new[n]: v for n, v in db.node_solid.items() if n in new}
    db.d, db.f, db.bf = ({new[n]: v for n, v in t.items() if n in new} for t in (db.d, db.f, db.bf))
    for e in db.elems.values():
        e.nodes = [new.get(n, 0) for n in e.nodes]
    if db.solid is not None:
        for rec in db.solid.mesh.values():
            rec["nodes"] = [new[n] for n in rec["nodes"]]
            rec["cells"] = [tuple(new[n] for n in c) for c in rec["cells"]]
        db.solid.mids = {frozenset(new[q] for q in k): new[n] for k, n in db.solid.mids.items() if n in new and k <= new.keys()}
    _renumber_comps(db, "NODE", new)


# --------------------------------------------------------------------------- copies
def _move(m, cs, dts, d):
    """Move shapes by (d1, d2, d3) of a coordinate system: a turn and a shift in a cylindrical one."""
    if cs.kind == 0:
        m.occ.translate(dts, *(cs.rot @ np.asarray(d, float)))
    elif cs.kind == 1 and d[0] == 0:
        if d[1]:
            m.occ.rotate(dts, *cs.origin, *cs.rot[:, 2], math.radians(d[1]))
        if d[2]:
            m.occ.translate(dts, *(cs.rot[:, 2] * d[2]))
    else:
        raise Unsupported("copies with a radial or spherical offset are not supported yet")


@command("KGEN")
def _kgen(s, a):
    m, cs = model(s), s.db.cs()
    ids, inc = s.db.span(a, 2, "KP"), a.int(8, 0)
    d = np.array([a.num(i, 0.0) for i in (5, 6, 7)])
    if a.int(10, 0) == 1:
        for n in ids:
            m.keypoint(cs.to_global(cs.to_local(m.centre("KP", n)) + d), n)
        return
    for k in range(1, a.int(1, 2)):
        for n in ids:
            m.keypoint(cs.to_global(cs.to_local(m.centre("KP", n)) + k * d), n + k * inc if inc else 0)


@command("LGEN", "AGEN", "VGEN")
def _gen(s, a):
    m, cs, kind = model(s), s.db.cs(), LETTER[a.name[0]]
    ids = s.db.span(a, 2, kind)
    d = np.array([a.num(i, 0.0) for i in (5, 6, 7)])
    if not ids:
        raise ApdlError(f"{a.name}: no {NAMES[kind]}s to copy")
    if a.int(10, 0) == 1:
        if any(m.owners(kind, i) for i in ids if kind != "VOLU") or any((kind, i) in m.mesh for i in ids):
            raise Unsupported(f"{a.name} that moves attached or meshed entities is not supported yet")
        dts = [m.dt(kind, i) for i in ids]

        m.sync()
        _move(m, cs, dts, d)                                          # moved shapes keep their tags and numbers
        m.changed()
        m.sync()
        for k, dim in DIM.items():
            if set(m.num[k]) != {t for _d, t in m.g.getEntities(dim)}:
                raise ApdlError(f"{a.name}: the moved shapes could not be recognised")
        m.xyz = {n: np.array(m.g.getValue(0, t, [])) for n, t in m.tag["KP"].items()}
        return
    from .mesher import copy_mesh
    for k in range(1, a.int(1, 2)):
        for i in ids:
            out = m.occ.copy([m.dt(kind, i)])
            _move(m, cs, out, k * d)
            m.changed()
            new = m.adopt(out)[0]
            if (kind, i) in m.attr:
                m.attr[(kind, new)] = dict(m.attr[(kind, i)])
            if kind == "AREA" and i in m.normal and cs.kind == 0:
                m.normal[new] = m.normal[i]
            if a.int(9, 0) == 0 and (kind, i) in m.mesh:
                copy_mesh(s, kind, i, new, lambda p, k=k: cs.to_global(cs.to_local(p) + k * d))


@command("KSYMM", "LSYMM", "ARSYM", "VSYMM")
def _symm(s, a):
    m, cs = model(s), s.db.cs()
    kind = {"K": "KP", "L": "LINE", "A": "AREA", "V": "VOLU"}[a.name[0]]
    if cs.kind:
        raise ApdlError(f"{a.name} needs a Cartesian coordinate system")
    ax = "XYZ".index(a.label(1, "X", "Y", "Z", default="X"))
    n = cs.rot[:, ax]
    ids = s.db.span(a, 2, kind)
    if a.int(7, 0) == 1:
        raise Unsupported(f"{a.name} that moves the original is not supported yet")

    def mirror(p):
        return p - 2 * ((p - cs.origin) @ n) * n
    from .mesher import copy_mesh
    for i in ids:
        if kind == "KP":
            m.keypoint(mirror(m.centre("KP", i)), i + a.int(5, 0) if a.int(5, 0) else 0)
            continue
        out = m.occ.copy([m.dt(kind, i)])
        m.occ.mirror(out, *n, -float(n @ cs.origin))
        m.changed()
        new = m.adopt(out)[0]
        if (kind, i) in m.attr:
            m.attr[(kind, new)] = dict(m.attr[(kind, i)])
        if kind == "AREA" and i in m.normal:
            v = m.normal[i]
            m.normal[new] = v if abs(v @ n) < 0.5 else -(v - 2 * (v @ n) * n)
        if a.int(6, 0) == 0 and (kind, i) in m.mesh:
            copy_mesh(s, kind, i, new, mirror, mirrored=True)


@command("KPSCALE", "LSSCALE", "ARSCALE", "VLSCALE")
def _scale(s, a):
    m, cs = model(s), s.db.cs()
    kind = {"KPS": "KP", "LSS": "LINE", "ARS": "AREA", "VLS": "VOLU"}[a.name[:3]]
    if cs.kind:
        raise Unsupported(f"{a.name} in a cylindrical or spherical system is not supported yet")
    if not np.allclose(cs.rot, np.eye(3)):
        raise Unsupported(f"{a.name} in a rotated system is not supported yet")
    r = [a.num(i, 1.0, True) for i in (4, 5, 6)]
    ids = s.db.span(a, 1, kind)
    out = m.occ.copy([m.dt(kind, i) for i in ids])
    m.occ.dilate(out, *cs.origin, *r)
    m.changed()
    m.adopt(out)
    if a.int(9, 0) == 1:
        m.delete(kind, ids, True)


# --------------------------------------------------------------------------- extrusions
def _extrude(s, area, shift=None, spin=None):
    """One extrusion step of a whole area; returns the volume and the far area."""
    m = model(s)
    if shift is not None:
        out = m.occ.extrude([m.dt("AREA", area)], *shift)
    else:
        out = m.occ.revolve([m.dt("AREA", area)], *spin)
    m.changed()
    vol = next(dt for dt in out if dt[0] == 3)
    v = m.adopt([vol])[0]
    top = m.num["AREA"][out[0][1]]
    m.attr[("VOLU", v)] = dict(m.attr[("AREA", area)]) if ("AREA", area) in m.attr else {}
    if not m.attr[("VOLU", v)]:
        del m.attr[("VOLU", v)]
    return v, top


def _sweep(s, area, vol, top):
    """Carry the area's elements along (EXTOPT)."""
    from .mesher import extrude_mesh
    extrude_mesh(s, area, vol, top)


@command("VOFFST", "VEXT")
def _voffst(s, a):
    m, cs = model(s), s.db.cs()
    _numbering_note(s)
    if a.name == "VOFFST":
        area = _one(s, a, 1, "AREA")
        if m.shape("AREA", area) != "Plane":
            raise Unsupported("VOFFST of a curved area is not supported yet")
        jobs, d, spin = [area], m.area_normal(area) * a.num(2), None
    else:
        jobs = s.db.span(a, 1, "AREA")
        v = [a.num(i, 0.0) for i in (4, 5, 6)]
        if any(a.num(i, 0.0) not in (0.0, 1.0) for i in (7, 8, 9)):
            raise Unsupported("VEXT with scale factors (tapered) is not supported yet")
        spin = d = None
        if cs.kind == 0:
            d = cs.rot @ np.array(v)
        elif cs.kind == 1 and v[0] == 0 and (v[1] == 0 or v[2] == 0):
            if v[1]:
                spin = v[1]
            else:
                d = cs.rot[:, 2] * v[2]
        else:
            raise Unsupported("VEXT along a spiral or a radius is not supported yet")
    if not jobs:
        raise ApdlError(f"{a.name}: no areas to extrude")
    made = []
    for area in jobs:
        if spin is None:
            if np.linalg.norm(d) == 0:
                raise ApdlError(f"{a.name}: the extrusion has no length")
            vol, top = _extrude(s, area, shift=d)
            made.append(vol)
            _sweep(s, area, vol, top)
        else:
            made += _turn(s, area, cs.origin, cs.rot[:, 2], spin, 1)
    if len(jobs) > 1:
        _share_free(s, "VOLU", made)


def _share_free(s, kind, ids):
    """Neighbouring extrusions share their sides, as long as they are not meshed yet."""
    if not any((kind, i) in model(s).mesh for i in ids):
        _share(s, kind, ids)


def _turn(s, area, origin, axis, angle, nseg):
    vols, cur = [], area
    for _ in range(nseg):
        step = angle / nseg
        vol, top = _extrude(s, cur, spin=(*origin, *axis, math.radians(step)))
        _sweep(s, cur, vol, top)
        vols.append(vol)
        cur = top
    return vols


def rotate(p, origin, axis, deg):
    t, v, k = math.radians(deg), np.asarray(p) - origin, np.asarray(axis) / np.linalg.norm(axis)
    return origin + v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * (k @ v) * (1 - math.cos(t))


@command("VROTAT")
def _vrotat(s, a):
    m = model(s)
    _numbering_note(s)
    areas = _list(s, a, 1, "AREA", 6)
    p, q = (m.centre("KP", _one(s, a, i, "KP")) for i in (7, 8))
    arc = a.num(9, 360.0, True)
    n = a.int(10, 0) or max(1, math.ceil(abs(arc) / 90 - 1e-9))
    full = abs(abs(arc) - 360) < 1e-9
    if full and any(("AREA", i) in m.mesh for i in areas):
        raise Unsupported("VROTAT of a meshed area through 360 degrees is not supported yet: turn 180 degrees twice and use NUMMRG")
    if full and n < 2:
        raise ApdlError("VROTAT through 360 degrees needs two segments or more")
    made = []
    for i in areas:
        made += _turn(s, i, p, (q - p) / np.linalg.norm(q - p), arc, n)
    if full or len(areas) > 1:
        _share_free(s, "VOLU", made)


@command("AROTAT")
def _arotat(s, a):
    m = model(s)
    lines = _list(s, a, 1, "LINE", 6)
    p, q = (m.centre("KP", _one(s, a, i, "KP")) for i in (7, 8))
    arc = a.num(9, 360.0, True)
    n = a.int(10, 0) or max(1, math.ceil(abs(arc) / 90 - 1e-9))
    made = []
    for i in lines:
        cur = m.dt("LINE", i)
        for _ in range(n):
            out = m.occ.revolve([cur], *p, *(q - p), math.radians(arc / n))
            m.changed()
            made += [dt for dt in out if dt[0] == 2]
            cur = out[0]
    _share_free(s, "AREA", m.adopt(made))


@command("LROTAT")
def _lrotat(s, a):
    m = model(s)
    p, q = (m.centre("KP", _one(s, a, i, "KP")) for i in (7, 8))
    arc = a.num(9, 360.0, True)
    n = a.int(10, 0) or max(1, math.ceil(abs(arc) / 90 - 1e-9))
    for k in _list(s, a, 1, "KP", 6):
        x, cur = m.centre("KP", k), k
        for j in range(n):
            end = k if j == n - 1 and abs(abs(arc) - 360) < 1e-9 else m.keypoint(rotate(x, p, q - p, arc / n * (j + 1)))
            m.arc(cur, end, rotate(x, p, q - p, arc / n * (j + 0.5)))
            cur = end


@command("LEXTND")
def _lextnd(s, a):
    m = model(s)
    line, k, dist = _one(s, a, 1, "LINE"), _one(s, a, 2, "KP"), a.num(3)
    e = m.kps(line)
    if m.shape("LINE", line) != "Line":
        raise Unsupported("LEXTND of a curved line is not supported yet")
    o = e[0] if e[1] == k else e[1]
    d = m.centre("KP", k) - m.centre("KP", o)
    n = m.keypoint(m.centre("KP", k) + d / np.linalg.norm(d) * dist)
    m._line(m.occ.addLine(m.tag["KP"][o], m.tag["KP"][n]))
    if a.int(4, 0) == 0:
        m.delete("LINE", [line], False)


@command("ADRAG", "VDRAG")
def _drag(s, a):
    m = model(s)
    kind = "LINE" if a.name == "ADRAG" else "AREA"
    src, path = _list(s, a, 1, kind, 6), _list(s, a, 7, "LINE", 12)
    if not path:
        raise ApdlError(f"{a.name} needs a path of lines")
    _numbering_note(s)
    if len(path) == 1 and m.shape("LINE", path[0]) == "Line":
        k1, k2 = (m.centre("KP", k) for k in m.kps(path[0]))
        near = m.centre(kind, src[0])
        d = k2 - k1 if np.linalg.norm(k1 - near) <= np.linalg.norm(k2 - near) else k1 - k2
        if kind == "AREA":
            made = []
            for i in src:
                vol, top = _extrude(s, i, shift=d)
                _sweep(s, i, vol, top)
                made.append(vol)
            _share_free(s, "VOLU", made)
        else:
            out = m.occ.extrude([m.dt("LINE", i) for i in src], *d)
            m.changed()
            _share_free(s, "AREA", m.adopt([dt for dt in out if dt[0] == 2]))
        return
    if any((kind, i) in m.mesh for i in src):
        raise Unsupported(f"{a.name} of a meshed {NAMES[kind]} along a curved path is not supported yet")
    wire = m.occ.addWire([m.tag["LINE"][i] for i in path])
    out = m.occ.addPipe([m.dt(kind, i) for i in src], wire)
    m.changed()
    _share_free(s, KIND[DIM[kind] + 1], m.adopt([dt for dt in out if dt[0] == DIM[kind] + 1]))


@command("AOFFST")
def _aoffst(s, a):
    m = model(s)
    for i in _pick(s, a, 1, "AREA"):
        if m.shape("AREA", i) != "Plane":
            raise Unsupported("AOFFST of a curved area is not supported yet")
        n = m.area_normal(i)
        out = m.occ.copy([m.dt("AREA", i)])
        m.occ.translate(out, *(n * a.num(2)))
        m.changed()
        m.normal[m.adopt(out)[0]] = n


# --------------------------------------------------------------------------- lists and sums
@command("KLIST", "LLIST", "ALIST", "VLIST")
def _lists(s, a):
    m, kind = model(s), LETTER[a.name[0]]
    for i in (s.db.span(a, 1, kind) if len(a) else s.db.selected(kind)):
        c = m.centre(kind, i)
        if kind == "KP":
            s.out(f" {i:7d} {c[0]:14.6g} {c[1]:14.6g} {c[2]:14.6g}")
        else:
            low = sorted(j for k, j in m.below(kind, [i]) if DIM[k] == DIM[kind] - 1)
            what = {"LINE": "length", "AREA": "area", "VOLU": "volume"}[kind]
            s.out(f" {i:7d}  {what} {m.measure(kind, i):.8g}  {NAMES[KIND[DIM[kind] - 1]]}s {' '.join(map(str, low))}")


@command("KSUM", "LSUM", "ASUM", "VSUM", "GSUM")
def _sums(s, a):
    m = model(s)
    for kind in ([LETTER[a.name[0]]] if a.name != "GSUM" else ["LINE", "AREA", "VOLU"]):
        ids = s.db.selected(kind)
        if kind == "KP":
            s.out(f" {len(ids)} keypoints, centroid {np.mean([m.xyz[i] for i in ids], axis=0) if ids else '-'}")
            continue
        total = sum(m.measure(kind, i) for i in ids)
        c = sum((m.measure(kind, i) * np.array(m.occ.getCenterOfMass(*m.dt(kind, i))) for i in ids), np.zeros(3)) / (total or 1)
        s.db.geomsum = {**getattr(s.db, "geomsum", {}), kind: (total, c)}
        s.out(f" {len(ids)} {NAMES[kind]}s, total {total:.8g}, centroid {c[0]:.6g} {c[1]:.6g} {c[2]:.6g}")
