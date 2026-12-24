"""Stiffness and mass matrices of APDL's elements, for models that Elmer assembles from matrices (mixed.py).

Every function takes all elements of one kind at once: e elements with n nodes each.  Strains are (xx, yy, zz, xy, yz, xz).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fe


@dataclass
class Plates:
    """Shells of one shape: what their matrices, loads and stresses are made from."""
    K: np.ndarray                     # (e, 6n, 6n)
    M: np.ndarray                     # per unit density
    push: np.ndarray                  # (e, 6n, 3): nodal forces of a unit force per volume
    B: np.ndarray                     # (e, points, 8, 6n): membrane strain, curvature, shear stress at the points for results
    frame: np.ndarray                 # (e, points, 3, 3): rows, the axes these are in
    at: list                          # the points
    h: np.ndarray                     # (e, points)
    warm: np.ndarray                  # (e, 6n, n, 2): nodal forces of a free strain at the nodes, at the bottom and at the top
    give: np.ndarray                  # (e, points, 3 or 2, n, 2): the membrane strain the extra shapes add for it
    S: np.ndarray | None = None       # stress stiffness, when displacements were given


# ------------------------------------------------------------------------------------------------ solids
def _gradients(code, x, xi, d):
    n, dn = fe.shape(code, xi)
    j = np.einsum("nk,eni->eki", dn, x[:, :, :d])
    det = np.linalg.det(j)
    if det.min() <= 0:
        raise ValueError(int(np.argmin(det)))
    inv = np.linalg.inv(j)
    return n, np.einsum("nk,eik->eni", dn, inv), det, inv


def _strain(g, hoop=None):
    """(e, 6, n*d) from the gradients (e, n, d) of the shape functions."""
    e, n, d = g.shape
    b = np.zeros((e, 6, n, d))
    b[:, 0, :, 0], b[:, 1, :, 1] = g[:, :, 0], g[:, :, 1]
    b[:, 3, :, 0], b[:, 3, :, 1] = g[:, :, 1], g[:, :, 0]
    if d == 3:
        b[:, 2, :, 2] = g[:, :, 2]
        b[:, 4, :, 1], b[:, 4, :, 2] = g[:, :, 2], g[:, :, 1]
        b[:, 5, :, 0], b[:, 5, :, 2] = g[:, :, 2], g[:, :, 0]
    elif hoop is not None:
        b[:, 2, :, 0] = hoop
    return b.reshape(e, 6, n * d)


def solid(code, xyz, c, d, axisymmetric=False, thickness=1.0, extra=False, free=None):
    """K, M per unit density, with *extra* the strain matrices (e, points, 6, n*d) at the full rule, the nodal forces of the
    free strain *free* (e, n, 6), and with *extra* the strain it leaves at the points when nothing moves.

    c (6, 6), or one for every element.
    *extra*: the additional displacement shapes 1 - xi^2 of PLANE42 and SOLID45, eliminated inside the element.  Their strains
    are reduced by their mean, so that a uniform stress does no work on them and distorted elements still pass the patch test."""
    x = xyz[:, :, :d]
    e, n = x.shape[:2]
    m = n * d
    c = np.broadcast_to(c, (e, 6, 6))
    K, M = np.zeros((e, m, m)), np.zeros((e, n, n))
    own, dv, mine, at0 = [], [], [], []
    f = None if free is None else np.zeros((e, m))
    for xi, w in fe.points(code, True):
        N, g, det, inv = _gradients(code, x, xi, d)
        r = x[:, :, 0] @ N if axisymmetric else None
        vol = det * w * (2 * np.pi * r if axisymmetric else thickness)
        b = _strain(g, N / r[:, None] if axisymmetric else None)
        K += np.einsum("eki,ekl,elj,e->eij", b, c, b, vol, optimize=True)
        M += np.einsum("i,j,e->eij", N, N, vol)
        if free is not None:
            at0.append(np.einsum("n,enk->ek", N, free))
            f += np.einsum("eki,ekl,el,e->ei", b, c, at0[-1], vol, optimize=True)
        if extra:
            p = 1 - np.array(xi) ** 2
            ga = np.einsum("k,eik->eki", -2 * np.array(xi), inv)
            own.append(b)
            dv.append(vol)
            mine.append(_strain(ga, p / r[:, None] if axisymmetric else None))
    M = np.einsum("eij,kl->eikjl", M, np.eye(d)).reshape(e, m, m)
    if not extra:
        return K, M, None, f, None
    own, dv, mine = np.array(own), np.array(dv), np.array(mine)             # (points, e, ...)
    mine = mine - np.einsum("pe,peij->eij", dv, mine) / dv.sum(axis=0)[:, None, None]
    cb = np.einsum("ekl,pelj->pekj", c, mine)
    Kau = np.einsum("pe,peki,pekj->eij", dv, cb, own, optimize=True)
    Kaa = np.einsum("pe,peki,pekj->eij", dv, cb, mine, optimize=True)
    a = -np.linalg.solve(Kaa, Kau)
    K = K + np.einsum("eki,ekj->eij", Kau, a)
    left = None
    if free is not None:
        at0 = np.array(at0)
        fa = np.einsum("pe,peki,pek->ei", dv, cb, at0, optimize=True)
        f += np.einsum("eki,ek->ei", a, fa)
        left = (np.einsum("peik,ek->pei", mine, np.linalg.solve(Kaa, fa[:, :, None])[:, :, 0]) - at0).transpose(1, 0, 2)
    return (K + K.transpose(0, 2, 1)) / 2, M, (own + np.einsum("peik,ekj->peij", mine, a)).transpose(1, 0, 2, 3), f, left


def solid_stress(code, xyz, c, d, u, axisymmetric=False, B=None, left=None, free=None) -> np.ndarray:
    """Stresses (e, points, 6) at the full rule from the displacements (e, n*d)."""
    if B is not None:
        eps = np.einsum("epkj,ej->epk", B, u) + (0.0 if left is None else left)
        return np.einsum("epk,ekl->epl", eps, c)
    x, out = xyz[:, :, :d], []
    for xi, _w in fe.points(code, True):
        N, g, _det, _inv = _gradients(code, x, xi, d)
        eps = np.einsum("ekj,ej->ek", _strain(g, N / (x[:, :, 0] @ N)[:, None] if axisymmetric else None), u)
        out.append(eps if free is None else eps - np.einsum("n,enk->ek", N, free))
    return np.einsum("pek,ekl->epl", np.array(out), c)


def solid_geometric(code, xyz, sig, d, axisymmetric=False, thickness=1.0) -> np.ndarray:
    """What stresses (e, points, 6) at the full rule add to the stiffness."""
    x = xyz[:, :, :d]
    e, n = x.shape[:2]
    S, hoop = np.zeros((e, n, n)), np.zeros((e, n, n))
    for k, (xi, w) in enumerate(fe.points(code, True)):
        N, g, det, _inv = _gradients(code, x, xi, d)
        r = x[:, :, 0] @ N if axisymmetric else None
        vol = det * w * (2 * np.pi * r if axisymmetric else thickness)
        s = sig[:, k]
        t = np.stack([np.stack([s[:, 0], s[:, 3], s[:, 5]], 1), np.stack([s[:, 3], s[:, 1], s[:, 4]], 1), np.stack([s[:, 5], s[:, 4], s[:, 2]], 1)], 1)
        S += np.einsum("eia,eab,ejb,e->eij", g, t[:, :d, :d], g, vol, optimize=True)
        if axisymmetric:
            hoop += np.einsum("i,j,e->eij", N, N, vol * s[:, 2] / r ** 2)
    out = np.einsum("eij,kl->eikjl", S, np.eye(d))
    if axisymmetric:
        out[:, :, 0, :, 0] += hoop
    return out.reshape(e, n * d, n * d)


# ------------------------------------------------------------------------------------------------ shells
_TIES = (((0.0, 1.0), (0.0, -1.0)), ((1.0, 0.0), (-1.0, 0.0)))
_PARTS = {303: [(0, 1, 2)], 306: [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]}

def _cross(v):
    """(…, 3, 3): theta x v = G theta."""
    g = np.zeros(v.shape[:-1] + (3, 3))
    g[..., 0, 1], g[..., 0, 2] = v[..., 2], -v[..., 1]
    g[..., 1, 0], g[..., 1, 2] = -v[..., 2], v[..., 0]
    g[..., 2, 0], g[..., 2, 1] = v[..., 1], -v[..., 0]
    return g


def _kirchhoff(x, V, e1, at):
    """Curvatures (e, 3, 18) at a point of flat triangles whose normals stay normal along the sides: the DKT element.

    x (e, 3, 3), the normals V and the first axis e1 (e, 3).  The turning of the normal, psi = theta x V, is quadratic: at the
    middle of a side it follows the slope of the cubic deflection along the side, and across it the mean of the ends."""
    e = len(x)
    e1 = e1 - np.einsum("ei,ei->e", e1, V)[:, None] * V
    e1 = e1 / np.linalg.norm(e1, axis=1)[:, None]
    R = np.stack([e1, np.cross(V, e1)], axis=1)
    psi = np.zeros((e, 6, 2, 18))                                            # at the corners and the middles
    turn = np.einsum("eai,eij->eaj", R, _cross(V))
    for i in range(3):
        psi[:, i, :, 6 * i + 3:6 * i + 6] = turn
    for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        d = x[:, j] - x[:, i]
        ln = np.linalg.norm(d, axis=1)
        s = np.einsum("eai,ei->ea", R, d) / ln[:, None]
        mean = (psi[:, i] + psi[:, j]) / 2
        along = np.einsum("ea,eam->em", s, mean) * -1.5
        along[:, 6 * i:6 * i + 3] += 1.5 * V / ln[:, None]
        along[:, 6 * j:6 * j + 3] -= 1.5 * V / ln[:, None]
        psi[:, 3 + k] = mean + np.einsum("ea,em->eam", s, along)
    J = np.einsum("nk,eni->eki", fe.shape(303, at)[1], np.einsum("eai,eni->ena", R, x))
    g = np.einsum("nk,eak->ena", fe.shape(306, at)[1], np.linalg.inv(J))
    c = np.einsum("ena,enbm->eabm", g, psi)
    return np.stack([c[:, 0, 0], c[:, 1, 1], c[:, 0, 1] + c[:, 1, 0]], axis=1)


def shell(code, x, h, E, nu, offset, shear=5 / 6, drill=1e-3, given=None) -> Plates:
    """Shells with shear deformation: a surface through the nodes, with displacements that vary linearly through the thickness.

    x (e, n, 3), h (e, n), E, nu and offset (e,): the middle surface lies at *offset* along the normal from the nodes.
    Quadrilaterals with 4 nodes take the transverse shear from the middles of their sides (MITC4) and have extra shapes in
    their plane; with 8 nodes they are integrated at 2 x 2 points and take the shear from their sides, too.  Triangles bend
    without transverse shear (DKT); one with 6 nodes bends as four.

    *given*: the displacements (e, 6n) and thermal strains (e, n, 2) to work out the stress stiffness for."""
    e, n = x.shape[:2]
    m = 6 * n
    V = []
    for p in fe.REFERENCE[code]:
        t = np.einsum("nk,eni->eki", fe.shape(code, p)[1], x)
        V.append(np.cross(t[:, 0], t[:, 1]))
    V = np.stack(V, axis=1)
    V /= np.linalg.norm(V, axis=2)[:, :, None]
    G = _cross(V)
    D = np.zeros((e, 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = E / (1 - nu ** 2)
    D[:, 0, 1] = D[:, 1, 0] = nu * E / (1 - nu ** 2)
    D[:, 2, 2] = Gs = E / (2 * (1 + nu))
    def bases(xi, z):
        """Covariant base vectors (e, 3, 3) and the derivatives of the displacement along them (e, 3, 3, m)."""
        N, dn = fe.shape(code, xi)
        zi = offset[:, None] + z * h / 2
        at = x + zi[:, :, None] * V
        g = np.stack([np.einsum("n,eni->ei", dn[:, 0], at), np.einsum("n,eni->ei", dn[:, 1], at),
                      np.einsum("n,en,eni->ei", N, h / 2, V)], axis=1)
        du = np.zeros((e, 3, 3, n, 6))
        for k in range(2):
            du[:, k, range(3), :, range(3)] = dn[:, k]
            du[:, k, :, :, 3:] = np.einsum("n,en,enab->eanb", dn[:, k], zi, G)
        du[:, 2, :, :, 3:] = np.einsum("n,en,enab->eanb", N, h / 2, G)
        return N, zi, g, du.reshape(e, 3, 3, m)

    def between(g, du, i, j):
        return np.einsum("ea,eam->em", g[:, i], du[:, j]) + (np.einsum("ea,eam->em", g[:, j], du[:, i]) if i != j else 0.0)

    def strains(xi, z):
        N, zi, g, du = bases(xi, z)
        cov = np.zeros((e, 3, 3, m))
        cov[:, 0, 0], cov[:, 1, 1] = between(g, du, 0, 0), between(g, du, 1, 1)
        cov[:, 0, 1] = cov[:, 1, 0] = between(g, du, 0, 1) / 2
        s13, s23 = between(g, du, 0, 2), between(g, du, 1, 2)
        if code == 404:
            s = []
            for k, (p, q) in enumerate(_TIES):
                (_n, _z, g1, d1), (_n, _z, g2, d2) = bases(p, z), bases(q, z)
                t = xi[1 - k]
                s.append((1 + t) / 2 * between(g1, d1, k, 2) + (1 - t) / 2 * between(g2, d2, k, 2))
            s13, s23 = s
        elif code == 408:                                                    # 1, xi, eta, xi eta, eta^2 from five places
            a, s = 1 / 3 ** 0.5, []
            for k in (0, 1):
                p, q = xi[k], xi[1 - k]
                part = 0.0
                for i in (-1, 1):
                    for j in (-1, 0, 1):
                        w = (1 - q * q) / 2 if j == 0 else (1 + i * p / a) * (1 + j * q) / 4 - (1 - q * q) / 4
                        part = part + w * between(*bases((i * a, j) if k == 0 else (j, i * a), z)[2:], k, 2)
                s.append(part)
            s13, s23 = s
        cov[:, 0, 2] = cov[:, 2, 0] = s13 / 2
        cov[:, 1, 2] = cov[:, 2, 1] = s23 / 2
        e3 = np.cross(g[:, 0], g[:, 1])
        e3 /= np.linalg.norm(e3, axis=1)[:, None]
        # the first axis as APDL draws it: from side L-I to side J-K, or along I-J in a triangle
        e1 = x[:, 1] - x[:, 0] + (x[:, 2] - x[:, 3] if n in (4, 8) else 0.0)
        e1 = e1 - np.einsum("ei,ei->e", e1, e3)[:, None] * e3
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        R = np.stack([e1, np.cross(e3, e1), e3], axis=1)
        inv = np.linalg.inv(g)                                               # columns: the contravariant vectors
        T = np.einsum("eai,eik->eak", R, inv)
        loc = np.einsum("eai,ebj,eijm->eabm", T, T, cov, optimize=True)
        b = np.stack([loc[:, 0, 0], loc[:, 1, 1], 2 * loc[:, 0, 1], 2 * loc[:, 0, 2], 2 * loc[:, 1, 2]], axis=1)
        grad = np.einsum("eak,ekim->eaim", T, du)                            # d u_i / d x_a
        spin = (np.einsum("ei,eim->em", R[:, 1], grad[:, 0]) - np.einsum("ei,eim->em", R[:, 0], grad[:, 1])) / 2
        return N, zi, g, np.linalg.det(g), R, T, b, spin, grad

    def bend(part, at):
        """Curvatures of a triangle from the flat triangle *part* of it."""
        y = x[:, part]
        normal = np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0])
        k = np.zeros((e, 3, m))
        k[:, :, [6 * i + j for i in part for j in range(6)]] = _kirchhoff(y, normal / np.linalg.norm(normal, axis=1)[:, None], x[:, 1] - x[:, 0], at)
        return k

    full = fe.points(code, code == 404)
    if code in _PARTS:
        full = []
        ref = np.array(fe.REFERENCE[code])
        for part in _PARTS[code]:
            for p, w in fe.points(303):
                full.append((tuple(fe.shape(303, p)[0] @ ref[list(part)]), w / len(_PARTS[code]), bend(list(part), p)))
    K, M, push = np.zeros((e, m, m)), np.zeros((e, m, m)), np.zeros((e, m, 3))
    own, mine, dv, parts = [], [], [], []
    warm, both = np.zeros((e, m, n, 2)), D[:, :, 0] + D[:, :, 1]             # stress of a free strain that is the same all round
    for xi, w, *kappa in full:
        for z in (-1 / 3 ** 0.5, 1 / 3 ** 0.5):
            N, zi, g, det, R, T, b, spin, _gr = strains(xi, 0.0 if kappa else z)
            if kappa:                                                        # no shear: the normals stay normal
                b[:, :3] += (N @ h.T * z / 2)[:, None, None] * kappa[0]
                b[:, 3:] = 0.0
            if det.min() <= 0:
                raise ValueError(int(np.argmin(det)))
            vol = det * w
            K += np.einsum("eki,ekl,elj,e->eij", b[:, :3], D, b[:, :3], vol, optimize=True)
            K += np.einsum("eki,ekj,e->eij", b[:, 3:], b[:, 3:], vol * Gs * shear, optimize=True)
            share = np.outer(N, [(1 - z) / 2, (1 + z) / 2])
            warm += np.einsum("eki,ek,e,nz->einz", b[:, :3], both, vol, share, optimize=True)
            if n == 4:
                parts.append(share)
                q = np.zeros((e, 3, 2, 2))                                   # strains of the shapes (1 - xi^2, 1 - eta^2) x (e1, e2)
                for k in range(2):
                    d = -2 * xi[k] * T[:, :2, k]
                    q[:, 0, k, 0], q[:, 1, k, 1] = d[:, 0], d[:, 1]
                    q[:, 2, k, 0], q[:, 2, k, 1] = d[:, 1], d[:, 0]
                own.append(b[:, :3])
                mine.append(q.reshape(e, 3, 4))
                dv.append(vol)
    for xi, w in fe.points(code, True):                                      # the rotation about the normal follows the surface, loosely
        N, zi, g, det, R, T, b, spin, _gr = strains(xi, 0.0)
        pen = np.zeros((e, n, 6))
        pen[:, :, 3:] = np.einsum("n,ei->eni", N, R[:, 2])
        pen = pen.reshape(e, m) - spin
        K += np.einsum("ei,ej,e->eij", pen, pen, 2 * det * w * Gs * drill)
    for xi, w in fe.points(code, True):
        for z in (-1 / 3 ** 0.5, 1 / 3 ** 0.5):
            N, zi, g, _du = bases(xi, z)
            H = np.zeros((e, 3, n, 6))
            H[:, range(3), :, range(3)] = N
            H[:, :, :, 3:] = np.einsum("n,en,enab->eanb", N, zi, G)
            H = H.reshape(e, 3, m)
            vol = np.linalg.det(g) * w
            M += np.einsum("eki,ekj,e->eij", H, H, vol, optimize=True)
            push += np.einsum("eki,e->eik", H, vol)
    a = None
    at = [p for p, _w in fe.points(code)]
    give = np.zeros((e, len(at), 3, n, 2))
    if n == 4:
        own, mine, dv = np.array(own), np.array(mine), np.array(dv)
        mean = np.einsum("pe,peij->eij", dv, mine) / dv.sum(axis=0)[:, None, None]
        q = mine - mean
        dq = np.einsum("ekl,pelj->pekj", D, q)
        Kau = np.einsum("pe,peki,pekj->eij", dv, dq, own, optimize=True)
        Kaa = np.einsum("pe,peki,pekj->eij", dv, dq, q, optimize=True)
        a = -np.linalg.solve(Kaa, Kau)
        K += np.einsum("eki,ekj->eij", Kau, a)
        fa = np.einsum("pe,peki,ek,pnz->einz", dv, q, both, np.array(parts), optimize=True)
        warm += np.einsum("eki,eknz->einz", a, fa)
        a0 = np.linalg.solve(Kaa, fa.reshape(e, 4, -1)).reshape(e, 4, n, 2)
    B, frames, hs = np.zeros((e, len(at), 8, m)), np.zeros((e, len(at), 3, 3)), np.zeros((e, len(at)))
    for k, xi in enumerate(at):
        (N, _zi, _g, _det, R, T, b1, _s, _gr), b0 = strains(xi, 1.0), strains(xi, -1.0)[6]
        hp = np.einsum("n,en->e", N, h)
        if a is not None:
            q = np.zeros((e, 3, 2, 2))
            for j in range(2):
                d = -2 * xi[j] * T[:, :2, j]
                q[:, 0, j, 0], q[:, 1, j, 1] = d[:, 0], d[:, 1]
                q[:, 2, j, 0], q[:, 2, j, 1] = d[:, 1], d[:, 0]
            more = np.einsum("eij,ejk->eik", q.reshape(e, 3, 4) - mean, a)
            give[:, k] = np.einsum("eij,ejnz->einz", q.reshape(e, 3, 4) - mean, a0)
        else:
            more = 0.0
        B[:, k, :3] = (b1[:, :3] + b0[:, :3]) / 2 + more
        B[:, k, 3:6] = (b1[:, :3] - b0[:, :3]) / hp[:, None, None]
        B[:, k, 6:] = (b1[:, 3:] + b0[:, 3:]) / 2 * shear * Gs[:, None, None]
        if code in _PARTS:                                                   # the points lie in the parts at the corners
            part = list(_PARTS[code][k if code == 306 else 0])
            ref = np.array(fe.REFERENCE[code])[part]
            p = np.linalg.solve(np.stack([ref[1] - ref[0], ref[2] - ref[0]], axis=1), np.array(xi) - ref[0])
            B[:, k, 3:6], B[:, k, 6:] = bend(part, p), 0.0
        frames[:, k], hs[:, k] = R, hp
    S = None
    if given is not None:
        u, free = given
        S = np.zeros((e, m, m))
        for k, (xi, w) in enumerate(fe.points(code)):
            N = fe.shape(code, xi)[0]
            hot = np.einsum("n,enz->ez", N, free)
            g0 = np.einsum("eij,ej->ei", B[:, k], u)
            g0[:, :3] += np.einsum("einz,enz->ei", give[:, k], free)
            for z in (-1 / 3 ** 0.5, 1 / 3 ** 0.5):
                _N, _zi, _g, det, _R, _T, _b, _s, grad = strains(xi, z)
                eps = g0[:, :3] + z * hs[:, k, None] / 2 * g0[:, 3:6]
                eps[:, :2] -= ((1 - z) / 2 * hot[:, 0] + (1 + z) / 2 * hot[:, 1])[:, None]
                s = np.einsum("eij,ej->ei", D, eps)
                t = np.stack([np.stack([s[:, 0], s[:, 2]], 1), np.stack([s[:, 2], s[:, 1]], 1)], 1)
                S += np.einsum("eaim,eab,ebin,e->emn", grad[:, :2], t, grad[:, :2], det * w, optimize=True)
    return Plates((K + K.transpose(0, 2, 1)) / 2, (M + M.transpose(0, 2, 1)) / 2, push, B, frames, at, hs, warm, give, S)


def cone(code, x, h, E, nu, offset, shear=5 / 6, given=None) -> Plates:
    """Axisymmetric shells (SHELL51, SHELL208, SHELL209) with UX, UY and ROTZ, over the full circle; one integration point
    fewer than nodes along the meridian, which keeps thin shells from locking.

    B holds the strains along the meridian and the hoop, both curvatures, and the shear force per thickness."""
    e, n = x.shape[:2]
    m = 3 * n
    xy = x[:, :, :2]
    V = []
    for p in fe.REFERENCE[code]:
        t = np.einsum("n,eni->ei", fe.shape(code, p)[1][:, 0], xy)
        V.append(np.stack([-t[:, 1], t[:, 0]], axis=1))
    V = np.stack(V, axis=1)
    V /= np.linalg.norm(V, axis=2)[:, :, None]
    Gs = E / (2 * (1 + nu))
    D = np.zeros((e, 2, 2))
    D[:, 0, 0] = D[:, 1, 1] = E / (1 - nu ** 2)
    D[:, 0, 1] = D[:, 1, 0] = nu * E / (1 - nu ** 2)

    def at(xi, z):
        N, dn = fe.shape(code, (xi,))
        dn = dn[:, 0]
        zi = offset[:, None] + z * h / 2
        p = xy + zi[:, :, None] * V
        H = np.zeros((e, 2, n, 3))
        H[:, 0, :, 0] = H[:, 1, :, 1] = 1.0
        H[:, 0, :, 2], H[:, 1, :, 2] = -zi * V[:, :, 1], zi * V[:, :, 0]     # theta x (z V)
        g1, g3 = np.einsum("n,eni->ei", dn, p), np.einsum("n,en,eni->ei", N, h / 2, V)
        u = (H * N[:, None]).reshape(e, 2, m)
        d1 = (H * dn[:, None]).reshape(e, 2, m)
        d3 = np.zeros((e, 2, n, 3))
        d3[:, 0, :, 2], d3[:, 1, :, 2] = -N * h / 2 * V[:, :, 1], N * h / 2 * V[:, :, 0]
        d3 = d3.reshape(e, 2, m)
        ln, half = np.linalg.norm(g1, axis=1), np.linalg.norm(g3, axis=1)
        r = np.einsum("n,en->e", N, p[:, :, 0])
        along = np.einsum("ei,eim->em", g1, d1) / ln[:, None] ** 2
        hoop = u[:, 0] / r[:, None]
        slide = (np.einsum("ei,eim->em", g1, d3) + np.einsum("ei,eim->em", g3, d1)) / (ln * half)[:, None]
        det = np.abs(g1[:, 0] * g3[:, 1] - g1[:, 1] * g3[:, 0])
        t = np.stack([g1 / ln[:, None], np.stack([-g1[:, 1], g1[:, 0]], axis=1) / ln[:, None]], axis=1)
        return N, np.stack([along, hoop], axis=1), slide, u, det * 2 * np.pi * r, t, d1 / ln[:, None, None]

    G = 1 / 3 ** 0.5
    few = [(0.0, 2.0)] if n == 2 else [(-G, 1.0), (G, 1.0)]
    K, M, push = np.zeros((e, m, m)), np.zeros((e, m, m)), np.zeros((e, m, 3))
    warm = np.zeros((e, m, n, 2))
    for xi, w in few:
        for z in (-G, G):
            N, b, s, _u, vol, _t, _d = at(xi, z)
            warm += np.einsum("eki,ekl,e,nz->einz", b, D, vol * w, np.outer(N, [(1 - z) / 2, (1 + z) / 2]), optimize=True)
            K += np.einsum("eki,ekl,elj,e->eij", b, D, b, vol * w, optimize=True) + np.einsum("ei,ej,e->eij", s, s, vol * w * Gs * shear)
    for (xi,), w in fe.points(203, True):
        for z in (-G, G):
            _N, _b, _s, u, vol, _t, _d = at(xi, z)
            M += np.einsum("eki,ekj,e->eij", u, u, vol * w, optimize=True)
            push[:, :, :2] += np.einsum("eki,e->eik", u, vol * w)
    B, frames, hs = np.zeros((e, len(few), 5, m)), np.zeros((e, len(few), 3, 3)), np.zeros((e, len(few)))
    for k, (xi, _w) in enumerate(few):
        (N, b1, s, _u, _v, t, _d), b0 = at(xi, 1.0), at(xi, -1.0)[1]
        hs[:, k] = np.einsum("n,en->e", N, h)
        B[:, k, :2], B[:, k, 2:4] = (b1 + b0) / 2, (b1 - b0) / hs[:, k, None, None]
        B[:, k, 4] = at(xi, 0.0)[2] * (Gs * shear)[:, None]
        frames[:, k, 0, :2], frames[:, k, 1, 2], frames[:, k, 2, :2] = t[:, 0], 1.0, t[:, 1]    # meridian, hoop, normal
    S = None
    if given is not None:
        S = np.zeros((e, m, m))
        for xi, w in few:
            for z in (-G, G):
                N, b, _s, _u, vol, _t, du = at(xi, z)
                eps = np.einsum("eij,ej->ei", b, given[0]) - np.einsum("n,enz,z->e", N, given[1], [(1 - z) / 2, (1 + z) / 2])[:, None]
                s = np.einsum("eij,ej->ei", D, eps)
                S += np.einsum("eim,ein,e->emn", du, du, vol * w * s[:, 0]) + np.einsum("em,en,e->emn", b[:, 1], b[:, 1], vol * w * s[:, 1])
    return Plates(K, M, push, B, frames, [(xi,) for xi, _w in few], hs, warm, np.zeros((e, len(few), 2, n, 2)), S)


# ------------------------------------------------------------------------------------------------ beams
def member_geometric(m, N: float, My=(0.0, 0.0), Mz=(0.0, 0.0)) -> np.ndarray:
    """What the axial force N and the moments at both ends add to the stiffness of a member, in its principal axes (12, 12)."""
    L, out = m.L, np.zeros((12, 12))
    rx, wx = np.polynomial.legendre.leggauss(4)
    for x, w in zip((rx + 1) / 2, wx * L / 2):
        slope, turn, curl = np.zeros((3, 12)), np.zeros(12), np.zeros(12)
        lin, dlin = np.array([1 - x, x]), np.array([-1, 1]) / L
        slope[0, [0, 6]] = dlin
        if not m.link:
            turn[[3, 9]], curl[[3, 9]] = lin, dlin
        bend = np.zeros((2, 12))                                             # d2v/dx2 and d2w/dx2
        for j, (ax, rot, sign, k, i) in enumerate(((1, 5, 1, m.ky, m.Iz), (2, 4, -1, m.kz, m.Iy))):
            if m.link or m.linear or (m.flat and ax == 2):
                slope[1 + j, [ax, ax + 6]] = dlin
                if not m.link and not (m.flat and ax == 2):
                    bend[j, [rot, rot + 6]] = dlin * sign
                continue
            p = 12 * m.E * i / (k * m.G * m.A * L * L) if k else 0.0
            at = [ax, rot, ax + 6, rot + 6]
            slope[1 + j, at] = np.array([(6 * x * x - 6 * x - p) / L, (1 - 4 * x + 3 * x * x + p * (1 - 2 * x) / 2) * sign,
                                         (6 * x - 6 * x * x + p) / L, (3 * x * x - 2 * x - p * (1 - 2 * x) / 2) * sign]) / (1 + p)
            bend[j, at] = np.array([(12 * x - 6) / L ** 2, (6 * x - 4 - p) / L * sign, (6 - 12 * x) / L ** 2, (6 * x - 2 + p) / L * sign]) / (1 + p)
        out += w * N * (slope[1:].T @ slope[1:])
        if m.link:
            continue
        out += w * N * (m.Iy + m.Iz) / m.A * np.outer(curl, curl)
        mz, my = lin @ np.array(Mz), lin @ np.array(My)                      # a moment turns with the section
        for moment, k in ((mz, bend[1]), (my, bend[0])):
            q = np.outer(turn, k)
            out += w * moment * (q + q.T)
    return out


def member_mass(m) -> np.ndarray:
    """The consistent mass of a member in its principal axes (12, 12), with the inertia of the turning section."""
    L, out = m.L, np.zeros((12, 12))
    if not m.m:
        return out
    rx, wx = np.polynomial.legendre.leggauss(4)
    for x, w in zip((rx + 1) / 2, wx * L / 2):
        lin = np.array([1 - x, x])
        n = np.zeros((6, 12))
        n[0, [0, 6]] = lin
        if not m.link:
            n[3, [3, 9]] = lin
        for ax, rot, sign, k, i in ((1, 5, 1, m.ky, m.Iz), (2, 4, -1, m.kz, m.Iy)):
            at = [ax, rot, ax + 6, rot + 6]
            if m.link or m.linear or (m.flat and ax == 2):
                n[ax, [ax, ax + 6]] = lin
                if not m.link:
                    n[rot, [rot, rot + 6]] = lin
                continue
            p = 12 * m.E * i / (k * m.G * m.A * L * L) if k else 0.0
            v = np.array([1 - 3 * x ** 2 + 2 * x ** 3 + p * (1 - x), L * (x - 2 * x ** 2 + x ** 3 + p * (x - x * x) / 2),
                          3 * x ** 2 - 2 * x ** 3 + p * x, L * (x ** 3 - x ** 2 - p * (x - x * x) / 2)]) / (1 + p)
            t = np.array([6 * (x * x - x) / L, 1 - 4 * x + 3 * x * x + p * (1 - x), 6 * (x - x * x) / L, 3 * x * x - 2 * x + p * x]) / (1 + p)
            n[ax, at] = v * [1, sign, 1, sign]
            n[rot, at] = t * [sign, 1, sign, 1]
        rho = np.array([1.0, 1.0, 1.0, (m.Iy + m.Iz) / m.A, m.Iy / m.A, m.Iz / m.A]) * m.m
        if m.link:
            rho[3:] = 0.0
        out += n.T @ (n * (rho * w)[:, None])
    return out
