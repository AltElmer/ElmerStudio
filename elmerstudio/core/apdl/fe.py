"""Shape functions, integration points and stress recovery for the continuum elements, independent of any solver.

Used to turn a solver's displacements into APDL's results (stresses at nodes, reactions, equilibrium), the same way for every
backend, and as an independent check of what the backend solved."""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

_Q8 = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)]
_H8 = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
_W6 = [(0, 0, -1), (1, 0, -1), (0, 1, -1), (0, 0, 1), (1, 0, 1), (0, 1, 1)]
_T4 = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]


def _mid(p, edges):
    return p + [tuple((p[i][k] + p[j][k]) / 2 for k in range(len(p[0]))) for i, j in edges]


REFERENCE = {
    202: [(-1,), (1,)], 203: [(-1,), (1,), (0,)],
    303: [(0, 0), (1, 0), (0, 1)], 306: _mid([(0, 0), (1, 0), (0, 1)], [(0, 1), (1, 2), (2, 0)]),
    404: _Q8[:4], 408: _Q8,
    504: _T4, 510: _mid(_T4, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
    706: _W6, 715: _mid(_W6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]),
    808: _H8, 820: _mid(_H8, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)]),
}


def _exponents(code):
    if code in (202, 203):
        return [(i,) for i in range(code - 200)]
    if code in (303, 306, 504, 510):
        d, p = (2, 1 if code == 303 else 2) if code < 400 else (3, 1 if code == 504 else 2)
        return [e for e in product(range(p + 1), repeat=d) if sum(e) <= p]
    if code in (706, 715):
        lin = [(0, 0), (1, 0), (0, 1)]
        if code == 706:
            return [t + (k,) for t in lin for k in (0, 1)]
        return [t + (k,) for t in lin + [(2, 0), (1, 1), (0, 2)] for k in (0, 1)] + [t + (2,) for t in lin]
    d, p = (2 if code < 500 else 3), (1 if code in (404, 808) else 2)
    # serendipity elements: at most one factor is quadratic
    return [e for e in product(range(p + 1), repeat=d) if sum(v for v in e if v > 1) <= 2]


@lru_cache(None)
def _basis(code):
    e = np.array(_exponents(code))
    v = np.prod(np.array(REFERENCE[code], float)[:, None, :] ** e[None], axis=2)
    return e, np.linalg.inv(v)


def shape(code: int, xi) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions N (n,) and their derivatives dN (n, dim) at a reference point."""
    e, inv = _basis(code)
    xi = np.asarray(xi, float)
    m = np.prod(xi ** e, axis=1)
    dm = np.empty((len(e), len(xi)))
    for k in range(len(xi)):
        f = e.copy()
        f[:, k] = np.maximum(f[:, k] - 1, 0)
        dm[:, k] = e[:, k] * np.prod(xi ** f, axis=1)
    return m @ inv, (dm.T @ inv).T


_G2, _G3 = 1 / 3 ** 0.5, 0.6 ** 0.5
_LINE2, _LINE3 = [(-_G2, 1.0), (_G2, 1.0)], [(-_G3, 5 / 9), (0.0, 8 / 9), (_G3, 5 / 9)]
_TRI3 = [((1 / 6, 1 / 6), 1 / 6), ((2 / 3, 1 / 6), 1 / 6), ((1 / 6, 2 / 3), 1 / 6)]
_a, _b = 0.585410196624969, 0.138196601125011
_TET4 = [((_b, _b, _b), 1 / 24), ((_a, _b, _b), 1 / 24), ((_b, _a, _b), 1 / 24), ((_b, _b, _a), 1 / 24)]


def _collapsed(dim):
    """Gauss rule for a triangle or a tetrahedron made from a square or a cube: 9 or 27 points, as many as Elmer uses."""
    out = []
    for x, a in _LINE3:
        for y, b in _LINE3:
            r, s = (1 + x) / 2, (1 + y) / 2
            if dim == 2:
                out.append(((r * (1 - s), s), a * b / 4 * (1 - s)))
                continue
            for z, c in _LINE3:
                q = (1 + z) / 2
                out.append(((r * (1 - s) * (1 - q), s * (1 - q), q), a * b * c / 8 * (1 - s) * (1 - q) ** 2))
    return out


_TRI9, _TET27 = _collapsed(2), _collapsed(3)


@lru_cache(None)
def points(code: int, full=False) -> list[tuple[tuple, float]]:
    """Integration points.  Quadratic elements use the reduced rule, where their stresses are most accurate, unless *full*.
    The points of the full rule are those Elmer integrates with, so that the check of equilibrium compares like with like."""
    line = _LINE3 if full and code in (203, 408, 820, 715) else _LINE2
    if code in (202, 203):
        return [((x,), w) for x, w in line]
    if code in (303, 306):
        return _TRI9 if full and code == 306 else _TRI3
    if code in (404, 408):
        return [((x, y), a * b) for x, a in line for y, b in line]
    if code in (504, 510):
        return _TET27 if full and code == 510 else _TET4
    if code in (706, 715):
        return [((*p, z), w * b) for p, w in (_TRI9 if full and code == 715 else _TRI3) for z, b in line]
    return [((x, y, z), a * b * c) for x, a in line for y, b in line for z, c in line]


CORNERS = {202: 2, 203: 2, 303: 3, 306: 3, 404: 4, 408: 4, 504: 4, 510: 4, 706: 6, 715: 6, 808: 8, 820: 8}
LINEAR = {202: 202, 203: 202, 303: 303, 306: 303, 404: 404, 408: 404, 504: 504, 510: 504, 706: 706, 715: 706, 808: 808, 820: 808}


@lru_cache(None)
def extrapolation(code: int) -> np.ndarray:
    """Matrix from values at the integration points to values at all nodes (a linear fit)."""
    lin = LINEAR[code]
    n = np.array([shape(lin, p)[0] for p, _w in points(code)])
    at = np.array([shape(lin, p)[0] for p in REFERENCE[code]])
    return at @ np.linalg.pinv(n)


def orthotropic(mat: dict, state: str) -> np.ndarray:
    """The same from EX, EY, EZ, PRXY ... (or NUXY ...) and GXY ..., along the global axes."""
    e = [mat["EX"]] + [mat.get(k, mat["EX"]) for k in ("EY", "EZ")]
    s = np.zeros((6, 6))
    s[range(3), range(3)] = 1 / np.array(e)
    for (i, j), ax in (((0, 1), "XY"), ((1, 2), "YZ"), ((0, 2), "XZ")):
        minor = mat.get("NU" + ax, mat.get("NUXY"))
        major = mat.get("PR" + ax, mat.get("PRXY") if minor is None else None)
        s[i, j] = s[j, i] = -major / e[i] if major is not None else -(0.3 if minor is None else minor) / e[j]
        k = {"XY": 3, "YZ": 4, "XZ": 5}[ax]
        s[k, k] = 1 / (mat.get("G" + ax) or mat.get("GXY") or 1 / (1 / e[i] + 1 / e[j] - 2 * s[i, j]))
    on = np.ix_(*[[0, 1, 3] if state in ("stress", "thickness") else range(6)] * 2)      # nothing across a plane that is free of stress
    if np.linalg.eigvalsh(s[on]).min() <= 0:
        raise ValueError("the orthotropic constants do not belong to a real material")
    c = np.zeros((6, 6))
    c[on] = np.linalg.inv(s[on])
    return c


def elasticity(ex, nu, state: str) -> np.ndarray:
    """6x6 (xx, yy, zz, xy, yz, xz) stiffness.  Plane stress is made by eliminating the strain in z."""
    lam, mu = ex * nu / ((1 + nu) * (1 - 2 * nu)), ex / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[range(3), range(3)] += 2 * mu
    c[range(3, 6), range(3, 6)] = mu
    if state in ("stress", "thickness"):
        c = c - np.outer(c[:, 2], c[2]) / c[2, 2]
    return c


def element_results(code, xyz, u, c, axisymmetric=False, thickness=1.0, free=None):
    """For elements of one shape and material: stresses at the nodes (e, n, 6) and the forces they put on their nodes (e, n, dim).

    xyz (e, n, 3), u (e, n, dim); c (6, 6) or one for every element; *free*: the thermal strain at the nodes (e, n, 6)."""
    d = u.shape[2]
    c = np.broadcast_to(c, (len(u), 6, 6))
    x = xyz[:, :, :d]
    sig, force = [], np.zeros_like(u)
    for full in (False, True):
        for xi, w in points(code, full):
            n, dn = shape(code, xi)
            j = np.einsum("nk,eni->eki", dn, x)
            det = np.linalg.det(j)
            if det.min() <= 0:
                raise ValueError(int(np.argmin(det)))
            g = np.einsum("nk,eik->eni", dn, np.linalg.inv(j))
            h = np.einsum("eni,enk->eik", g, u)                          # h[i, k] = d u_k / d x_i
            eps = np.zeros((len(x), 6))
            eps[:, 0], eps[:, 1], eps[:, 3] = h[:, 0, 0], h[:, 1, 1], h[:, 0, 1] + h[:, 1, 0]
            if d == 3:
                eps[:, 2], eps[:, 4], eps[:, 5] = h[:, 2, 2], h[:, 1, 2] + h[:, 2, 1], h[:, 0, 2] + h[:, 2, 0]
            elif axisymmetric:
                r = x[:, :, 0] @ n
                eps[:, 2] = u[:, :, 0] @ n / r
                det = det * 2 * np.pi * r
            if free is not None:
                eps -= np.einsum("n,enk->ek", n, free)
            t = np.einsum("ek,ekl->el", eps, c)
            if not full:
                sig.append(t)
                continue
            s = np.empty((len(x), 3, 3))
            s[:, 0, 0], s[:, 1, 1], s[:, 2, 2] = t[:, 0], t[:, 1], t[:, 2]
            s[:, 0, 1] = s[:, 1, 0] = t[:, 3]
            s[:, 1, 2] = s[:, 2, 1] = t[:, 4]
            s[:, 0, 2] = s[:, 2, 0] = t[:, 5]
            f = np.einsum("eni,eik->enk", g, s[:, :d, :d])
            if axisymmetric:
                f[:, :, 0] += t[:, 2:3] * n / r[:, None]
            force += f * (det * w * thickness)[:, None, None]
    return np.einsum("ng,gek->enk", extrapolation(code), np.array(sig)), force


def principal(s6) -> np.ndarray:
    """S1 >= S2 >= S3 of (xx, yy, zz, xy, yz, xz) rows."""
    s6 = np.atleast_2d(s6)
    m = np.empty((len(s6), 3, 3))
    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = s6[:, 0], s6[:, 1], s6[:, 2]
    m[:, 0, 1] = m[:, 1, 0] = s6[:, 3]
    m[:, 1, 2] = m[:, 2, 1] = s6[:, 4]
    m[:, 0, 2] = m[:, 2, 0] = s6[:, 5]
    return np.linalg.eigvalsh(m)[:, ::-1]


def equivalent(s6) -> np.ndarray:
    p = principal(s6)
    return np.sqrt(((p[:, 0] - p[:, 1]) ** 2 + (p[:, 1] - p[:, 2]) ** 2 + (p[:, 2] - p[:, 0]) ** 2) / 2)
