"""Power-conserving discretization of physical source spectra."""
from __future__ import annotations

import numpy as np


def samples(table):
    a = np.asarray(table, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all()
            or np.any(a[:, 0] <= 0) or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[:, 1] < 0) or not np.any(a[:, 1] > 0)):
        raise ValueError("Use positive increasing wavelengths and finite nonnegative spectrum values with positive total.")
    return a.T


def band_weights(table, interpretation, wavelengths, edges=None):
    """Map exact lines or a piecewise-linear density to user-selected bands.

    For density, split at every supplied sample within each bin and integrate
    the linear interpolant exactly. The tabulated interval defines the source
    support. Lines on internal edges go into the upper band.
    """
    x, y = samples(table)
    w = np.asarray(wavelengths, float)
    if interpretation not in ("lines", "density"):
        raise ValueError("Select discrete weights or sampled spectral density.")
    if edges is None:
        if interpretation == "density":
            raise ValueError("Sampled spectral density requires explicit study band edges.")
        positive = y > 0
        x, y = x[positive], y[positive]
        if not len(w) or not np.isfinite(w).all() or np.any(np.diff(w) <= 0):
            raise ValueError("Study wavelengths must be finite and strictly increasing.")
        upper = np.minimum(np.searchsorted(w, x), len(w)-1)
        lower = np.maximum(0, upper-1)
        bins = np.where(abs(w[lower]-x) < abs(w[upper]-x), lower, upper)
        if np.any(abs(w[bins]-x) > 8*np.spacing(x)):
            raise ValueError("Some source lines are missing from the study. Enter all line wavelengths or explicit band edges.")
        return np.bincount(bins, weights=y, minlength=len(w))

    edges = np.asarray(edges, float)
    if (edges.shape != (len(w) + 1,) or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or edges[0] <= 0):
        raise ValueError("Use a positive strictly increasing edge list with one more entry than the number of bands.")
    if interpretation == "lines":
        positive = y > 0
        x, y = x[positive], y[positive]
        if x[0] < edges[0] or x[-1] > edges[-1]:
            raise ValueError("Band edges must cover every nonzero source line.")
        bins = np.minimum(np.searchsorted(edges, x, side="right") - 1, len(w) - 1)
        return np.bincount(bins, weights=y, minlength=len(w))

    if len(x) < 2 or edges[0] > x[0] or edges[-1] < x[-1]:
        raise ValueError("Band edges must cover the complete sampled density interval.")
    weights = np.zeros(len(w))
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        lo, hi = max(lo, x[0]), min(hi, x[-1])
        if lo < hi:
            knots = np.r_[lo, x[(x > lo) & (x < hi)], hi]
            ordinates = np.interp(knots, x, y)
            weights[i] = np.dot(np.diff(knots), (ordinates[:-1] + ordinates[1:]) / 2)
    return weights
