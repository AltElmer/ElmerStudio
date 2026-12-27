"""Material properties that depend on temperature (MP with coefficients, MPTEMP and MPDATA)."""
from __future__ import annotations

import numpy as np

from .values import ApdlError


class Prop:
    """A property over temperature: a polynomial, or a table that keeps its end values outside its range, as in APDL."""

    def __init__(self, v):
        self.c = self.t = None
        if isinstance(v, tuple) and v[0] == "table":
            self.t = np.array(sorted(v[1].items()), float)
        elif isinstance(v, tuple):
            self.c = np.trim_zeros(np.array(v[1], float), "b")
        else:
            self.c = np.array([float(v)])
        if self.c is not None and not len(self.c):
            self.c = np.zeros(1)

    @property
    def fixed(self) -> bool:
        return self.c is not None and len(self.c) == 1

    def __call__(self, T):
        T = np.asarray(T, float)
        return np.interp(T, *self.t.T) if self.c is None else np.polynomial.polynomial.polyval(T, self.c)

    def __mul__(self, other):
        other = other if isinstance(other, Prop) else Prop(other)
        out = Prop(0.0)
        if self.c is not None and other.c is not None:
            out.c = np.polynomial.polynomial.polymul(self.c, other.c)
        else:
            a, b = (self, other) if self.c is None else (other, self)
            T = a.t[:, 0]
            if not b.fixed:                                                  # the product bends between the points of the tables
                T = np.union1d(T, b.t[:, 0]) if b.c is None else T
                T = np.unique(np.concatenate([np.linspace(p, q, 101) for p, q in zip(T, T[1:])]))
            out.c, out.t = None, np.column_stack([T, a(T) * b(T)])
        return out

    def half_way(self, to: float) -> Prop:
        """The property at the mean of the temperature and *to*, over the temperature: a film between a surface and a fluid."""
        out = Prop(0.0)
        if self.c is None:
            out.c, out.t = None, np.column_stack([2 * self.t[:, 0] - to, self.t[:, 1]])
            return out
        poly = np.polynomial.polynomial
        out.c, power = np.zeros(1), np.ones(1)
        for c in self.c:
            out.c = poly.polyadd(out.c, c * power)
            power = poly.polymul(power, [to / 2, 0.5])
        return out

    def sif(self, name: str) -> list[str]:
        """The property as an ElmerSolver keyword over the variable Temperature."""
        if self.fixed:
            return [f"  {name} = Real {float(self.c[0])!r}"]
        if self.c is not None:
            terms = " + ".join(f"({float(c)!r})" + "*tx" * k for k, c in enumerate(self.c))
            return [f"  {name} = Variable Temperature", f'    Real MATC "{terms}"']
        far = 1e6 + 10 * np.abs(self.t[:, 0]).max()                          # Elmer would go on along the last slope
        rows = [(self.t[0, 0] - far, self.t[0, 1]), *self.t, (self.t[-1, 0] + far, self.t[-1, 1])]
        return [f"  {name} = Variable Temperature", "    Real", *(f"      {float(a)!r} {float(b)!r}" for a, b in rows), "    End"]


def prop(mat: dict, label: str, default=None) -> Prop | None:
    v = mat.get(label, default)
    return None if v is None else Prop(v)


def varies(mat: dict, *labels) -> bool:
    return any(not Prop(mat[x]).fixed for x in labels if x in mat)


def at_temperature(mat: dict, T: float) -> dict:
    """The material with every property as a number."""
    return {k: float(Prop(v)(T)) if isinstance(v, tuple) else v for k, v in mat.items()}


def free_strain(mat: dict, T, tref: float) -> np.ndarray:
    """Thermal strain along x, y and z (..., 3) at the temperatures *T*.

    ALPX is the mean coefficient from the reference temperature; CTEX is the coefficient at a temperature, which is integrated;
    THSX is the strain itself."""
    T = np.asarray(T, float)
    ref = float(Prop(mat["REFT"])(0.0)) if "REFT" in mat else tref
    out = np.zeros(T.shape + (3,))
    for k, ax in enumerate("XYZ"):
        for lab in ("ALP", "CTE", "THS"):
            v = mat.get(lab + ax, mat.get(lab + "X"))
            if v is None:
                continue
            p = Prop(v)
            if lab == "ALP":
                out[..., k] = p(T) * (T - ref)
            elif lab == "THS":
                out[..., k] = p(T)
            else:
                x, w = np.polynomial.legendre.leggauss(16)
                s = (1 + x) / 2
                out[..., k] = (p(ref + (T[..., None] - ref) * s) * w / 2).sum(axis=-1) * (T - ref)
            break
    return out


def expands(mat: dict) -> bool:
    return any(np.any(Prop(mat[lab + ax]).c if Prop(mat[lab + ax]).c is not None else Prop(mat[lab + ax]).t[:, 1])
               for lab in ("ALP", "CTE", "THS") for ax in "XYZ" if lab + ax in mat)


def need(mat: dict, number: int, label: str) -> Prop:
    p = prop(mat, label)
    if p is None:
        raise ApdlError(f"material {number} has no {label}")
    return p
