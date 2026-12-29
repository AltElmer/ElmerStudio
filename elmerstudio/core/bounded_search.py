"""Derivative-free minimisation on the unit box [0, 1]^d (no SciPy dependency).

One variable: golden-section search.  Several: Nelder-Mead simplex with coordinates clipped to the box.
Both are meant for smooth-ish, noisy objectives evaluated with common random numbers (each evaluation costs a
ray trace), so they stop on a parameter tolerance or an evaluation budget rather than on a function tolerance.
"""
from __future__ import annotations

import numpy as np

GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


class Cancelled(Exception):
    pass


class _Budget:
    def __init__(self, f, max_evals, cancel):
        self.f, self.max_evals, self.cancel = f, int(max_evals), cancel
        self.cache, self.best = {}, None

    def __call__(self, x):
        x = np.clip(np.asarray(x, float), 0.0, 1.0)
        key = tuple(np.round(x, 12))
        if key not in self.cache:
            if self.exhausted:
                raise StopIteration
            if self.cancel is not None and self.cancel():
                raise Cancelled
            value = float(self.f(x))
            self.cache[key] = value
            if self.best is None or value < self.best[1]:
                self.best = (x.copy(), value)
        return self.cache[key]

    @property
    def exhausted(self):
        return len(self.cache) >= self.max_evals


def golden_section(f, x0=0.5, xtol=0.01, max_evals=30, cancel=None):
    """Minimise f(x), x in [0, 1]; the start point is evaluated first (it is the user's current design)."""
    budget = _Budget(lambda x: f(x[0]), max_evals, cancel)
    try:
        budget([x0])
        a, b = 0.0, 1.0
        c, d = b - GOLDEN * (b - a), a + GOLDEN * (b - a)
        fc, fd = budget([c]), budget([d])
        while b - a > xtol:
            if fc <= fd:
                b, d, fd = d, c, fc
                c = b - GOLDEN * (b - a)
                fc = budget([c])
            else:
                a, c, fc = c, d, fd
                d = a + GOLDEN * (b - a)
                fd = budget([d])
        # the bracket ends are candidates too (an optimum on a bound)
        for end in ((0.0,) if a == 0.0 else ()) + ((1.0,) if b == 1.0 else ()):
            budget([end])
        converged = True
    except StopIteration:
        converged = False
    return budget.best[0], budget.best[1], converged


def nelder_mead(f, x0, xtol=0.01, max_evals=60, cancel=None, step=0.25):
    """Minimise f(x), x in [0, 1]^d, by a clipped Nelder-Mead simplex started around x0."""
    budget = _Budget(f, max_evals, cancel)
    x0 = np.clip(np.asarray(x0, float), 0.0, 1.0)
    d = len(x0)
    simplex = [x0]
    for i in range(d):
        v = x0.copy()
        v[i] = v[i] + step if v[i] + step <= 1.0 else v[i] - step
        simplex.append(v)
    simplex = np.array(simplex)
    converged = False
    try:
        values = np.array([budget(v) for v in simplex])
        while True:
            order = np.argsort(values)
            simplex, values = simplex[order], values[order]
            if np.max(np.abs(simplex[1:] - simplex[0])) <= xtol:
                converged = True
                break
            centroid = simplex[:-1].mean(axis=0)
            xr = np.clip(centroid + (centroid - simplex[-1]), 0, 1)
            fr = budget(xr)
            if fr < values[0]:
                xe = np.clip(centroid + 2.0 * (centroid - simplex[-1]), 0, 1)
                fe = budget(xe)
                simplex[-1], values[-1] = (xe, fe) if fe < fr else (xr, fr)
            elif fr < values[-2]:
                simplex[-1], values[-1] = xr, fr
            else:
                xc = np.clip(centroid + 0.5 * ((xr if fr < values[-1] else simplex[-1]) - centroid), 0, 1)
                fc = budget(xc)
                if fc < min(fr, values[-1]):
                    simplex[-1], values[-1] = xc, fc
                else:                                # shrink towards the best vertex
                    simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                    values[1:] = [budget(v) for v in simplex[1:]]
    except StopIteration:
        pass
    return budget.best[0], budget.best[1], converged


def minimise(f, x0, xtol=0.01, max_evals=30, cancel=None):
    """Golden section for one variable, Nelder-Mead otherwise; f always receives an array.
    Returns (x, f(x), converged); raises Cancelled."""
    x0 = np.atleast_1d(np.asarray(x0, float))
    if len(x0) == 1:
        x, value, ok = golden_section(lambda t: f(np.array([t])), float(x0[0]), xtol, max_evals, cancel)
        return np.atleast_1d(x), value, ok
    return nelder_mead(f, x0, xtol, max_evals, cancel)
