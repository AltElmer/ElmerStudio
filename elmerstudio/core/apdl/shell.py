"""Shells: SHELL63, SHELL181, SHELL43, SHELL93 and SHELL281 as flat facets with six displacements at every node.

Every APDL element is cut into several facets.  A flat linear facet alone is too stiff when a plate bends in its own plane, which the
APDL elements avoid with extra displacement shapes; cutting takes that error away.  The added nodes stay internal."""
from __future__ import annotations

import numpy as np

from . import fe
from .values import ApdlError, NeedsModule, Unsupported

ROUND = 0.0054                            # error times R/t of a facet angle: half a per cent
MOST = 12000                              # facets, when the mesh is cut finer than APDL's own


def faces(nodes, code: int) -> list[tuple[int, ...]]:
    if code in (202, 203):                                            # SHELL208: the top and the bottom of the meridian
        return [tuple(nodes), tuple(nodes)]
    """Faces 1 and 2 are the bottom and the top; the sides follow as J-I, K-J, L-K, I-L (a triangle has no L-K)."""
    n = 3 if code in (303, 306) else 4
    corner, mid = list(nodes[:n]), list(nodes[n:])
    sides = [(corner[(k + 1) % n], corner[k], *([mid[k]] if mid else [])) for k in range(n)]
    if n == 3:
        sides = [sides[0], sides[1], (), sides[2]]
    return [tuple(nodes), tuple(nodes), *sides]


def thickness(s, e, t, offset=False):
    """At the corners; with *offset* also where the middle surface lies along the normal from the nodes."""
    loc = 0.0
    db = s.db
    sec = db.sections.get(e.sec)
    legacy = t.name in ("SHELL63", "SHELL43", "SHELL93", "SHELL51")
    if sec is not None and sec["type"] == "SHELL" and sec["data"] and not legacy:
        layers = [r + [0.0] * 4 for r in sec["data"] if r and r[0]]
        if any(int(r[1]) not in (0, e.mat) for r in layers):
            raise Unsupported(f"{t.name}: layers of different materials are not translated yet")
        h = sum(r[0] for r in layers)
        loc = {"TOP": -h / 2, "BOT": h / 2, "USER": -sec["offset"][1]}.get(sec["offset"][0], 0.0)
        if loc and not offset:
            raise NeedsModule(f"{t.name} has an offset (SECOFFSET)")
        return (np.full(4, h), loc) if offset else np.full(4, h)
    r = list(db.reals.get(e.real) or []) + [0.0] * 24
    if r[0] <= 0:
        raise ApdlError(f"{t.name} needs a thickness (" + ("R" if legacy else "SECTYPE,,SHELL and SECDATA") + ")")
    if t.name == "SHELL51":
        h = np.array([r[0], r[1] or r[0]] * 2)
        return (h, loc) if offset else h
    if legacy and r[4]:
        raise Unsupported(f"{t.name}: the elastic foundation (EFS) is not translated yet")
    if t.name == "SHELL63" and any(r[6:9]):
        raise Unsupported("SHELL63: RMI, CTOP and CBOT are not translated yet")
    h = np.array([v or r[0] for v in r[:4]])
    return (h, loc) if offset else h


def _grid(code: int, r: int):
    """Points of an element cut r times: parameters (n, 2), and the facets as indices."""
    if code in (404, 408):
        p = [(-1 + 2 * i / r, -1 + 2 * j / r) for j in range(r + 1) for i in range(r + 1)]
        at = lambda i, j: j * (r + 1) + i                                                     # noqa: E731
        return np.array(p), [[at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)] for j in range(r) for i in range(r)]
    index = {}
    for j in range(r + 1):
        for i in range(r + 1 - j):
            index[i, j] = len(index)
    cells = [[index[i, j], index[i + 1, j], index[i, j + 1]] for j in range(r) for i in range(r - j)]
    cells += [[index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]] for j in range(r) for i in range(r - j - 1)]
    return np.array([(i / r, j / r) for i, j in index]), cells


def build(s, P, elems, at):
    from .topology import element_shape
    db = s.db
    P.shell = True
    quadratic = any(db.etype(e.type).spec.order == 2 for e in elems.values())
    r = next((k for k in ((8, 6, 4, 2) if quadratic else (8, 6, 4, 3, 2)) if len(elems) * k * k <= MOST), 2 if quadratic else 1)
    P.cut = r
    xyz, number = list(P.xyz), {}
    groups: dict = {}
    for i, e in elems.items():
        t = db.etype(e.type)
        if t.k(1):
            raise Unsupported(f"{t.name} with KEYOPT(1)={t.k(1)} is not translated yet")
        E, nu, rho = _material(s, e, i)
        code, nodes = element_shape(s, i)
        if code not in (303, 306, 404, 408) or 0 in nodes:
            raise Unsupported(f"element {i} ({t.name}) without some of its midside nodes is not translated yet")
        nodes = [at[n] for n in nodes]
        tk = thickness(s, e, t)
        more = list(db.reals.get(e.real) or []) + [0.0] * 24
        add = more[19] if t.name == "SHELL63" else more[5] if t.name in ("SHELL181", "SHELL281") else 0.0
        p, cells = _grid(code, r)
        n = np.array([fe.shape(code, q)[0] for q in p])
        where = n @ P.xyz[nodes]
        lin = np.array([fe.shape(fe.LINEAR[code], q)[0] for q in p])
        c = 4 if code in (404, 408) else 3
        points = []
        for k, (row, x) in enumerate(zip(n, where)):
            on = [nodes[j] for j in np.flatnonzero(np.abs(row) > 1e-12)]
            if len(on) == 1:
                points.append(on[0])
                continue
            ends = [nodes[j] for j in np.flatnonzero(lin[k] > 1e-12)]
            key = (i, k)
            if len(ends) == 2:                                        # on a side: shared with the neighbour
                a, b = sorted(ends)
                key = (a, b, int(round(lin[k][nodes[:c].index(a)] * 1000)))
            if key not in number:
                number[key] = len(xyz)
                P.parents[len(xyz)] = tuple((nodes[j], float(row[j])) for j in np.flatnonzero(np.abs(row) > 1e-12))
                xyz.append(x)
            points.append(number[key])
        P.shells[i] = (code, nodes, points)
        for f in cells:
            h = float(lin[f].mean(axis=0) @ tk[:c])
            key = (E, nu, float(f"{h:.10e}"), rho + add / h)
            P.facets.append((i, groups.setdefault(key, len(groups)), [points[j] for j in f], p[f].mean(axis=0), code))
    P.sheets = list(groups)
    P.xyz = np.array(xyz)
    for k, f in enumerate(P.facets):
        P.of_shell.setdefault(f[0], []).append(k)
    P.facet_pressure = np.zeros(len(P.facets))
    if P.analysis:
        return
    from .solve import nodal_value
    for (i, face), loads in db.sfe.items():
        if i not in P.shells:
            continue
        for lab, v in loads.items():
            if lab != "PRES":
                raise Unsupported(f"surface load {lab} on a shell is not translated yet")
            code, nodes, points = P.shells[i]
            f = faces([P.ids[k] for k in nodes], code)[face - 1]
            p = {n: v[0][n] if isinstance(v[0], dict) else nodal_value(s, v[0], n) for n in f}
            if face > 2:
                _side(P, f, p, at)
                continue
            q = np.array([p[P.ids[k]] for k in nodes[:4 if code in (404, 408) else 3]]) * (1 if face == 1 else -1)
            for k in P.of_shell[i]:
                P.facet_pressure[k] += fe.shape(fe.LINEAR[code], P.facets[k][3])[0] @ q


def _material(s, e, i: int) -> tuple[float, float, float]:
    from .solve import constant, directional, poisson
    from .warmth import material
    mat = material(s, i, e)
    E = constant(mat, "EX")
    if E is None:
        raise ApdlError(f"material {e.mat} has no EX")
    if directional(mat):
        raise Unsupported("shells of a material with different properties along X, Y and Z are not translated yet")
    return E, poisson(mat), constant(mat, "DENS", 0.0) or 0.0


def build_axisymmetric(s, P, elems, at):
    """SHELL208, SHELL209 and SHELL51: a quarter turn of the meridian about Y, between two planes of symmetry.

    P holds the meridian of the model first; everything it says (forces over the full circle, constraints along the radius, the
    axis and about the hoop) is spread over the rings that its nodes sweep."""
    from .solve import between, nodal_value
    from .topology import element_shape
    db = s.db
    if P.analysis:
        raise NeedsModule("Elmer has no axisymmetric shell for a modal analysis")
    if P.acel[0] or P.acel[2]:
        raise ApdlError("an axisymmetric model can be accelerated along its axis (ACEL,,Y) only")
    if P.xyz[:, 0].min() < -1e-9 or np.abs(P.xyz[:, 2]).max() > 1e-9 * (np.ptp(P.xyz) or 1.0):
        raise ApdlError("an axisymmetric model must lie in the X-Y plane at X >= 0")
    P.shell = P.axisymmetric = True
    # flat facets around a circle shear in their plane where the meridian bends: relative to the bending that is as large as the
    # square of their angle times R/t, which decides how many are needed
    slender = max(P.xyz[at[n], 0] / thickness(s, e, db.etype(e.type)).min() for e in elems.values() for n in e.nodes[:2] if n)
    turns = min(max(16, int(np.ceil(np.pi / 4 * np.sqrt(slender / ROUND)))), 200, max(16, 2 * MOST // (2 * len(elems))))
    if turns < np.pi / 4 * np.sqrt(slender / (4 * ROUND)):
        s.warn(f"axisymmetric shell with R/t = {slender:.0f}: {4 * turns} facets around are too few for less than about 2 % error where "
               "the meridian bends")
    r = next((k for k in (8, 6, 4) if len(elems) * k * turns <= MOST), 2)
    P.cut, xyz, line = r, list(P.xyz), []
    groups: dict = {}
    for i, e in elems.items():
        t = db.etype(e.type)
        if t.k(1) or t.k(2) or (t.name == "SHELL51" and any(t.keyopt.values())):
            raise Unsupported(f"{t.name} with KEYOPT(1) or KEYOPT(2) is not translated yet")
        code, nodes = element_shape(s, i)
        nodes = [at[n] for n in nodes]
        E, nu, rho = _material(s, e, i)
        tk = thickness(s, e, t)
        points = [nodes[0]]
        for k in range(1, r):
            w = fe.shape(code, (-1 + 2 * k / r,))[0]
            on = np.flatnonzero(np.abs(w) > 1e-12)
            if len(on) == 1:
                points.append(nodes[on[0]])
                continue
            P.parents[len(xyz)] = tuple((nodes[j], float(w[j])) for j in on)
            points.append(len(xyz))
            xyz.append(w @ P.xyz[nodes])
        points.append(nodes[1])
        P.shells[i] = (code, nodes, points)
        for k in range(r):
            s0 = (k + 0.5) / r
            h = float((1 - s0) * tk[0] + s0 * tk[1])
            g = groups.setdefault((E, nu, float(f"{h:.10e}"), rho), len(groups))
            line.append((i, g, points[k], points[k + 1], np.array([2 * s0 - 1]), code))
    P.sheets = list(groups)
    P.xyz = np.array(xyz)
    between(P)
    P.support = set(P.fixed)
    n, angle = len(xyz), np.linspace(0, np.pi / 2, turns + 1)
    held, load = P.fixed, P.force
    P.fixed, P.force, P.ring = {}, {}, []                              # ring: for every position, [(position, angle)]
    size = np.ptp(P.xyz) or 1.0
    for k in range(n):
        x, y, _z = P.xyz[k]
        ring = [(k, 0.0)]
        d = held.get(k, {})
        if x <= 1e-9 * size:                                           # on the axis
            P.fixed[k] = {0: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0} | ({1: d[1]} if 1 in d else {})
        else:
            for a in angle[1:]:
                ring.append((len(xyz), a))
                xyz.append(np.array([x * np.cos(a), y, x * np.sin(a)]))
            for (q, a), j in zip(ring, range(turns + 1)):
                c, z = np.cos(a), np.sin(a)
                f = {2: 0.0, 3: 0.0, 4: 0.0} if j == 0 else {0: 0.0, 4: 0.0, 5: 0.0} if j == turns else {}
                if 0 in d:
                    f |= {0: d[0] * c, 2: d[0] * z}
                if 1 in d:
                    f[1] = d[1]
                if 5 in d:
                    f |= {3: -d[5] * z, 4: 0.0, 5: d[5] * c}
                if f:
                    P.fixed[q] = f
        P.ring.append(ring)
        if k in load:
            v = load[k] / 4
            for j, (q, a) in enumerate(ring):
                w = 1.0 if len(ring) == 1 else (0.5 if j in (0, turns) else 1.0) / turns
                c, z = np.cos(a), np.sin(a)
                P.force[q] = w * np.array([v[0] * c, v[1], v[0] * z, -v[5] * z, 0.0, v[5] * c])
    P.xyz = np.array(xyz)
    P.facet_angle, press = [], []
    top: dict = {}
    for (i, face), loads in db.sfe.items():
        for lab, v in loads.items() if i in P.shells else ():
            if lab != "PRES":
                raise Unsupported(f"surface load {lab} on a shell is not translated yet")
            nodes = [P.ids[k] for k in P.shells[i][1][:2]]
            p = np.array([v[0][m] if isinstance(v[0], dict) else nodal_value(s, v[0], m) for m in nodes])
            top[i] = top.get(i, 0.0) + p * (-1 if face == 1 else 1)
    for j in range(turns):
        for i, g, a, b, where, code in line:
            ra, rb = P.ring[a], P.ring[b]
            q = [ra[j + 1][0] if len(ra) > 1 else None, rb[j + 1][0] if len(rb) > 1 else None, rb[j if len(rb) > 1 else 0][0],
                 ra[j if len(ra) > 1 else 0][0]]
            q = [m for m in q if m is not None]
            if len(q) < 3:
                raise ApdlError(f"element {i} lies on the axis of symmetry")
            if j == 0:
                P.of_shell.setdefault(i, []).append(len(P.facets))
            P.facets.append((i, g, q, where, code))
            P.facet_angle.append((angle[j] + angle[j + 1]) / 2)
            press.append(fe.shape(202, where)[0] @ top[i] if i in top else 0.0)
    P.facet_pressure, P.facet_angle = np.array(press), np.array(P.facet_angle)


def _around(P, v):
    """Forces on the rings as APDL gives them for an axisymmetric node: radial, axial, and the moment about the hoop, all around."""
    out = np.zeros_like(v)
    for k, ring in enumerate(P.ring):
        for q, a in ring:
            c, z = np.cos(a), np.sin(a)
            out[k] += 4 * np.array([v[q, 0] * c + v[q, 2] * z, v[q, 1], 0, 0, 0, v[q, 5] * c - v[q, 3] * z])
    return out


def _side(P, f, p, at):
    """A pressure on the edge of a shell: a force per length, towards the inside of the element."""
    a, b = at[f[0]], at[f[1]]
    chain = {k: w for k, w in P.parents.items() if {n for n, _ in w} <= {at[n] for n in f} and len(w) >= 2}
    line = sorted([(0.0, a), (1.0, b)] + [(dict(w).get(b, 0.0) if len(f) == 2 else _along(P, k, a, b), k) for k, w in chain.items()])
    elem = next(x for x in P.shells.values() if {at[n] for n in f} <= set(x[1]))
    inside = P.xyz[elem[1]].mean(axis=0)
    for (s0, i), (s1, j) in zip(line, line[1:]):
        d = P.xyz[j] - P.xyz[i]
        ln = np.linalg.norm(d)
        to = inside - P.xyz[i]
        to = to - (to @ d) / ln ** 2 * d
        to = to / np.linalg.norm(to)
        q0, q1 = ((1 - x) * p[f[0]] + x * p[f[1]] for x in (s0, s1))
        for k, w in ((i, (2 * q0 + q1) / 6), (j, (q0 + 2 * q1) / 6)):
            P.force[k] = P.force.get(k, np.zeros(6)) + np.r_[w * ln * to, 0, 0, 0]


def _along(P, k, a, b) -> float:
    return float(np.linalg.norm(P.xyz[k] - P.xyz[a]) / (np.linalg.norm(P.xyz[k] - P.xyz[a]) + np.linalg.norm(P.xyz[k] - P.xyz[b])))


def by_size(P):
    """(facet numbers, nodes) of the quadrilaterals and of the triangles."""
    for n in (4, 3):
        k = [j for j, f in enumerate(P.facets) if len(f[2]) == n]
        if k:
            yield np.array(k), np.array([P.facets[j][2] for j in k])


def area_vectors(x):
    """The normals of facets (e, n, 3), as long as their areas."""
    if x.shape[1] == 3:
        return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) / 2
    return np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]) / 2


def _shares(x) -> np.ndarray:
    """The part of a uniform load on each node of a facet."""
    n = x.shape[1]
    if n == 3:
        return np.full((len(x), 3), 1 / 3)
    out = np.zeros((len(x), 4))
    for xi, w in fe.points(404):
        N, dN = fe.shape(404, xi)
        t = np.einsum("nk,eni->eki", dN, x)
        out += np.linalg.norm(np.cross(t[:, 0], t[:, 1]), axis=1)[:, None] * N * w
    return out / out.sum(axis=1)[:, None]


def forces(P) -> np.ndarray:
    """All loads as nodal forces."""
    f = np.zeros((len(P.xyz), 6))
    for k, v in P.force.items():
        f[k] += v
    for k, nodes in by_size(P):
        a = area_vectors(P.xyz[nodes])
        size = np.linalg.norm(a, axis=1)
        sheet = np.array([P.sheets[P.facets[j][1]] for j in k])
        q = a * P.facet_pressure[k][:, None] - (size * sheet[:, 2] * sheet[:, 3])[:, None] * P.acel
        share = _shares(P.xyz[nodes])
        for c in range(nodes.shape[1]):
            np.add.at(f[:, :3], nodes[:, c], q * share[:, c:c + 1])
    return f


def _plane_stress(E, nu, e) -> np.ndarray:
    c = E / (1 - nu ** 2)
    return np.stack([c * (e[:, 0] + nu * e[:, 1]), c * (e[:, 1] + nu * e[:, 0]), c * (1 - nu) / 2 * e[:, 2]], axis=1)


def recover(P, u, loads):
    """Stresses at the bottom, middle and top, reactions, how well everything is in balance, and results per element."""
    n = len(P.xyz)
    applied = forces(P)
    react = np.zeros((n, 6))
    for i, d in P.fixed.items():
        for ax in d:
            react[i, ax] = loads[i, ax] - (P.force[i][ax] if i in P.force else 0.0)
    total = (react + applied)[:, :3]
    centre = P.xyz.mean(axis=0)
    moment = np.cross(P.xyz - centre, total) + (react + applied)[:, 3:]
    size = max(np.abs(applied[:, :3]).sum(), np.abs(react[:, :3]).sum(), 1e-300)
    arm = np.ptp(P.xyz, axis=0).max()
    turn = max(size * arm, np.abs(react[:, 3:]).sum(), np.abs(applied[:, 3:]).sum())
    imb = float(max(np.abs(total.sum(axis=0)).max() / size, np.abs(moment.sum(axis=0)).max() / turn))

    # strains of every facet at its centre, in global axes: membrane part and curvature
    layers = np.zeros((len(P.facets), 3, 6))
    own = np.zeros((len(P.facets), 6))                                       # N and M in the axes of the element
    for k, nodes in by_size(P):
        x = P.xyz[nodes]
        m = nodes.shape[1]
        a = area_vectors(x)
        z = a / np.linalg.norm(a, axis=1)[:, None]
        e1 = (x[:, 1] - x[:, 0]) + (x[:, 2] - x[:, 3] if m == 4 else 0.0)
        if P.axisymmetric and m == 3:                                        # at the axis: along the meridian all the same
            tip = x[:, :, 0] ** 2 + x[:, :, 2] ** 2
            j = tip.argmin(axis=1)
            e1 = (x.sum(axis=1) - 3 * x[np.arange(len(x)), j]) * np.where(j == 0, 1.0, -1.0)[:, None]
        e1 = e1 - (e1 * z).sum(axis=1)[:, None] * z
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        R = np.stack([e1, np.cross(z, e1), z], axis=1)                       # rows: the facet's axes
        X = np.einsum("eij,enj->eni", R, x - x.mean(axis=1)[:, None])[:, :, :2]
        dn = fe.shape(400 + m if m == 4 else 303, (0, 0) if m == 4 else (1 / 3, 1 / 3))[1]
        g = np.einsum("nk,eik->eni", dn, np.linalg.inv(np.einsum("nk,eni->eki", dn, X)))
        d = np.einsum("eij,enj->eni", R, u[nodes][:, :, :3])
        t = np.einsum("eij,enj->eni", R, u[nodes][:, :, 3:])
        h1, h2 = np.einsum("eni,enk->eik", g, d), np.einsum("eni,enk->eik", g, t)
        eps = np.stack([h1[:, 0, 0], h1[:, 1, 1], h1[:, 0, 1] + h1[:, 1, 0]], axis=1)
        kap = np.stack([h2[:, 0, 1], -h2[:, 1, 0], h2[:, 1, 1] - h2[:, 0, 0]], axis=1)
        E, nu, h = np.array([P.sheets[P.facets[j][1]][:3] for j in k]).T
        own[k, :3], own[k, 3:] = _plane_stress(E, nu, eps) * h[:, None], _plane_stress(E, nu, kap) * h[:, None] ** 3 / 12
        for j, side in enumerate((-0.5, 0.0, 0.5)):
            s = _plane_stress(E, nu, eps + kap * (side * h)[:, None])
            m3 = np.zeros((len(k), 3, 3))
            m3[:, 0, 0], m3[:, 1, 1], m3[:, 0, 1], m3[:, 1, 0] = s[:, 0], s[:, 1], s[:, 2], s[:, 2]
            w = np.einsum("eji,ejk,ekl->eil", R, m3, R)
            if P.axisymmetric:                                               # back to the plane of the model
                co, si = np.cos(P.facet_angle[k]), np.sin(P.facet_angle[k])
                Q = np.zeros((len(k), 3, 3))
                Q[:, 0, 0], Q[:, 0, 2], Q[:, 1, 1], Q[:, 2, 0], Q[:, 2, 2] = co, si, 1.0, -si, co
                w = np.einsum("eij,ejk,elk->eil", Q, w, Q)
            layers[k, j] = np.stack([w[:, 0, 0], w[:, 1, 1], w[:, 2, 2], w[:, 0, 1], w[:, 1, 2], w[:, 0, 2]], axis=1)
    top, count, table = np.zeros((3, n, 6)), np.zeros(n), {}
    for i, k in P.of_shell.items():
        code, nodes, _points = P.shells[i]
        lin = fe.LINEAR[code]
        at = np.array([fe.shape(lin, P.facets[j][3])[0] for j in k])
        ref = np.array([fe.shape(lin, q)[0] for q in fe.REFERENCE[code]])
        fit = ref @ np.linalg.pinv(at) if len(k) >= at.shape[1] else np.full((len(ref), len(k)), 1 / len(k))
        v = np.einsum("nk,kjc->jnc", fit, layers[k])
        top[:, nodes] += v
        count[nodes] += 1
        table[i] = {"SMISC": {j + 1: float(x) for j, x in enumerate(own[k].mean(axis=0)[:5 if P.axisymmetric else 6])}, "S": dict(zip(("BOT", "MID", "TOP"), v))}
    top /= np.maximum(count, 1)[:, None]
    if P.axisymmetric:
        react, applied = _around(P, react), _around(P, applied)
    return dict(zip(("BOT", "MID", "TOP"), top)), P.fold(react), P.fold(applied), imb, table
