"""Cross-sections of beams: area, moments of inertia, torsion constant, shear centre and shear correction from the shape.

The thin and the thick alike are solved on a mesh of the section (Saint-Venant torsion, and the shear stresses of a transverse force
without Poisson's effect), as APDL does; circles and tubes have their closed forms.  y is to the right and z up, as in SECDATA."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fe
from .values import ApdlError, Unsupported


@dataclass
class Section:
    A: float
    Iy: float                 # integral of z^2 about the centroid: bending about y
    Iz: float                 # integral of y^2
    J: float
    Iyz: float = 0.0
    ky: float = 0.0           # shear correction for a force along y; 0: no shear deformation
    kz: float = 0.0
    cy: float = 0.0           # centroid in the coordinates of SECDATA
    cz: float = 0.0
    sy: float = 0.0           # shear centre from the centroid
    sz: float = 0.0
    ymin: float = 0.0         # extent from the centroid
    ymax: float = 0.0
    zmin: float = 0.0
    zmax: float = 0.0

    @property
    def offset(self) -> bool:
        """The shear centre is not the centroid, so that forces through the centroid twist the beam."""
        return max(abs(self.sy), abs(self.sz)) > 1e-4 * max(self.ymax - self.ymin, self.zmax - self.zmin)

    def turned(self, t: float) -> "Section":
        """The same section seen from axes turned by *t* (the new y axis is at angle t from the old one)."""
        c, s = np.cos(t), np.sin(t)
        iy = self.Iy * c * c + self.Iz * s * s - 2 * s * c * self.Iyz
        iz = self.Iz * c * c + self.Iy * s * s + 2 * s * c * self.Iyz
        iyz = (self.Iy - self.Iz) * s * c + self.Iyz * (c * c - s * s)
        return Section(self.A, iy, iz, self.J, iyz, self.ky, self.kz, sy=c * self.sy + s * self.sz, sz=c * self.sz - s * self.sy)

    def principal_angle(self) -> float:
        """The turn that makes Iyz zero; none when the axes are principal already."""
        if abs(self.Iyz) <= 1e-9 * max(self.Iy, self.Iz):
            return 0.0
        return 0.5 * np.arctan2(2 * self.Iyz, self.Iz - self.Iy)


def _solve(K, F):
    """By Cholesky's factors: numpy's general solver can take seconds here on a busy computer, where its threads wait."""
    n = len(K)
    L = np.linalg.cholesky(K + np.trace(K) / n / n)           # the shift removes the constant, which has no stiffness
    x = F.copy()
    for i in range(n):
        x[i] = (x[i] - L[i, :i] @ x[:i]) / L[i, i]
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - L[i + 1:, i] @ x[i + 1:]) / L[i, i]
    return x


def meshed(xy: np.ndarray, cells: np.ndarray) -> Section:
    """From a mesh of 8-node quadrilaterals."""
    n = len(xy)
    pts = [(fe.shape(408, p), w) for p, w in fe.points(408, True)]

    def integrate(f):
        out = 0.0
        for (N, dN), w in pts:
            x = np.einsum("n,eni->ei", N, xy[cells])
            j = np.einsum("nk,eni->eki", dN, xy[cells])
            out = out + f(x, N, np.einsum("nk,eik->eni", dN, np.linalg.inv(j)), np.linalg.det(j) * w)
        return out
    A = integrate(lambda x, N, g, w: w.sum())
    c = integrate(lambda x, N, g, w: w @ x) / A
    xy = xy - c
    Iz, Iy, Iyz = integrate(lambda x, N, g, w: np.array([w @ x[:, 0] ** 2, w @ x[:, 1] ** 2, w @ (x[:, 0] * x[:, 1])]))
    K = np.zeros((n, n))
    ke = integrate(lambda x, N, g, w: np.einsum("eni,emi,e->enm", g, g, w))
    np.add.at(K, (cells[:, :, None], cells[:, None, :]), ke)
    F = np.zeros((n, 3))                                      # torsion, a force along y, a force along z
    inv = np.linalg.inv([[Iz, Iyz], [Iyz, Iy]])

    def loads(x, N, g, w):
        t = (g[:, :, 0] * x[:, 1:2] - g[:, :, 1] * x[:, :1]) * w[:, None]
        p = (x @ inv) * w[:, None]                            # the axial stress a unit force adds per unit of length
        return np.concatenate([t[:, :, None], np.einsum("n,ek->enk", N, p)], axis=2)
    np.add.at(F, cells, integrate(loads))
    phi = _solve(K, F - F.mean(axis=0))
    J = Iy + Iz - phi[:, 0] @ F[:, 0]
    ky, kz = (1 / (A * (phi[:, k] @ F[:, k])) for k in (1, 2))

    def torque(k):                                            # of the shear stresses of a unit force, about the centroid
        def f(x, N, g, w):
            t = np.einsum("eni,en->ei", g, phi[cells, k])
            return w @ (x[:, 0] * t[:, 1] - x[:, 1] * t[:, 0])
        return integrate(f)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return Section(A, Iy, Iz, J, Iyz, ky, kz, c[0], c[1], torque(2), -torque(1), lo[0], hi[0], lo[1], hi[1])


def _grid(cells4: list[np.ndarray], div: int) -> Section:
    """Bilinear patches of 4 corners, each cut in div x div elements; patches that touch share whole sides."""
    at, xy, cells = {}, [], []
    size = max(np.ptp([p for c in cells4 for p in c], axis=0))

    def node(p):
        key = tuple(np.round(p / size * 1e7).astype(int))
        if key not in at:
            at[key] = len(xy)
            xy.append(p)
        return at[key]
    for q in cells4:
        def point(r, s, q=q):
            return ((1 - r) * (1 - s)) * q[0] + r * (1 - s) * q[1] + r * s * q[2] + (1 - r) * s * q[3]
        for i in range(div):
            for j in range(div):
                r, s, h = i / div, j / div, 1 / div
                cells.append([node(point(r + a * h, s + b * h)) for a, b in
                              ((0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (1, .5), (.5, 1), (0, .5))])
    return meshed(np.array(xy), np.array(cells))


def rectangles(parts: list[tuple[float, float, float, float]]) -> Section:
    """The union of rectangles (y0, y1, z0, z1)."""
    ys = sorted({v for p in parts for v in p[:2]})
    zs = sorted({v for p in parts for v in p[2:]})
    out = []
    for a, b in zip(ys, ys[1:]):
        for c, d in zip(zs, zs[1:]):
            y, z = (a + b) / 2, (c + d) / 2
            if any(p[0] < y < p[1] and p[2] < z < p[3] for p in parts):
                out.append(np.array([(a, c), (b, c), (b, d), (a, d)], float))
    if not out:
        raise ApdlError("the beam section has no area")
    return _grid(out, 8 if len(out) == 1 else 4 if len(out) < 10 else 3)


def circle(ro: float, ri: float = 0.0) -> Section:
    if not 0 <= ri < ro:
        raise ApdlError("the radii of the section must be 0 <= Ri < Ro")
    A, i, m = np.pi * (ro ** 2 - ri ** 2), np.pi / 4 * (ro ** 4 - ri ** 4), (ri / ro) ** 2
    k = 6 * (1 + m) ** 2 / (7 * (1 + m) ** 2 + 20 * m)
    return Section(A, i, i, 2 * i, 0.0, k, k, ymin=-ro, ymax=ro, zmin=-ro, zmax=ro)


def of(sec: dict) -> Section:
    """The properties of a SECTYPE, computed once."""
    if "props" not in sec:
        sec["props"] = _of(sec)
    return sec["props"]


def _of(sec: dict) -> Section:
    kind, sub = sec["type"], sec["sub"]
    if not sec["data"]:
        raise ApdlError("the section has no SECDATA")
    v = list(sec["data"][0]) + [0.0] * 12
    if kind == "PIPE":
        return circle(v[0] / 2, v[0] / 2 - (v[1] or v[0] / 2))
    if kind != "BEAM":
        raise Unsupported(f"a beam with a section of type {kind} is not translated yet")
    if sub == "RECT":
        return rectangles([(-v[0] / 2, v[0] / 2, -v[1] / 2, v[1] / 2)])
    if sub == "QUAD":
        q = np.array(v[:8]).reshape(4, 2)
        area = 0.5 * sum(q[i][0] * q[i - 3][1] - q[i - 3][0] * q[i][1] for i in range(4))
        return _grid([q if area > 0 else q[::-1]], 8)
    if sub == "CSOLID":
        return circle(v[0])
    if sub == "CTUBE":
        return circle(v[1], v[0])
    if sub == "ASEC":
        a, iy, iyz, iz, _iw, j, cy, cz, sy, sz, tz, ty = v[:12]
        return Section(a, iy, iz, j, iyz, 0.0, 0.0, cy, cz, sy - cy, sz - cz, -(ty or 1) / 2, (ty or 1) / 2, -(tz or 1) / 2, (tz or 1) / 2)
    if sub == "I":
        w1, w2, h, t1, t2, t3 = v[:6]
        return rectangles([(-w1 / 2, w1 / 2, 0, t1), (-w2 / 2, w2 / 2, h - t2, h), (-t3 / 2, t3 / 2, 0, h)])
    if sub == "CHAN":
        w1, w2, h, t1, t2, t3 = v[:6]
        return rectangles([(0, w1, 0, t1), (0, w2, h - t2, h), (0, t3, 0, h)])
    if sub == "Z":
        w1, w2, h, t1, t2, t3 = v[:6]
        return rectangles([(0, w1, 0, t1), (w1 - t3, w1 - t3 + w2, h - t2, h), (w1 - t3, w1, 0, h)])
    if sub == "L":
        w1, w2, t1, t2 = v[:4]
        z = (lambda a, b: (a, b)) if w2 > 0 else (lambda a, b: (-b, -a))
        return rectangles([(0, w1, *z(0, t1)), (0, t2, *z(0, abs(w2)))])
    if sub == "T":
        w1, w2, t1, t2 = v[:4]
        z = (lambda a, b: (a, b)) if w2 > 0 else (lambda a, b: (-b, -a))
        return rectangles([(-w1 / 2, w1 / 2, *z(0, t1)), (-t2 / 2, t2 / 2, *z(0, abs(w2)))])
    if sub == "HATS":
        w1, w2, w3, h, t1, t2, t3, t4, t5 = v[:9]
        return rectangles([(0, w1, 0, t1), (w1 - t4, w1, 0, h), (w1 - t4, w1 - t4 + w3, h - t3, h),
                           (w1 - t4 + w3 - t5, w1 - t4 + w3, 0, h), (w1 - t4 + w3 - t5, w1 - t4 + w3 - t5 + w2, 0, t2)])
    if sub == "HREC":
        w, h, t1, t2, t3, t4 = v[:6]
        return rectangles([(0, t1, 0, h), (w - t2, w, 0, h), (0, w, 0, t3), (0, w, h - t4, h)])
    raise Unsupported(f"the beam section {sub} is not translated yet")
