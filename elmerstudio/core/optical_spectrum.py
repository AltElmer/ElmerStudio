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


def band_weights(table, interpretation, wavelengths, edges=None, *, clip=False):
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
        if not clip and (x[0] < edges[0] or x[-1] > edges[-1]):
            raise ValueError("Band edges must cover every nonzero source line.")
        inside = (x >= edges[0]) & (x <= edges[-1])
        x, y = x[inside], y[inside]
        bins = np.minimum(np.searchsorted(edges, x, side="right") - 1, len(w) - 1)
        return np.bincount(bins, weights=y, minlength=len(w))

    if len(x) < 2:
        raise ValueError("A sampled density requires at least two wavelengths.")
    if not clip and (edges[0] > x[0] or edges[-1] < x[-1]):
        raise ValueError("Band edges must cover the complete sampled density interval.")
    weights = np.zeros(len(w))
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        lo, hi = max(lo, x[0]), min(hi, x[-1])
        if lo < hi:
            left = np.searchsorted(x, lo, side="right")
            right = np.searchsorted(x, hi, side="left")
            knots = np.r_[lo, x[left:right], hi]
            ordinates = np.r_[np.interp(lo, x, y), y[left:right], np.interp(hi, x, y)]
            weights[i] = np.dot(np.diff(knots), ordinates[:-1] / 2 + ordinates[1:] / 2)
    return weights


def automatic_edges(lo, hi, width):
    """Use full-width bins starting at lo, and retain the exact final endpoint."""
    if not np.isfinite([lo, hi, width]).all() or not (0 < lo < hi and width > 0):
        raise ValueError("Automatic bands require 0 < minimum < maximum and a positive maximum width (nm).")
    count = (hi - lo) / width
    if count > 100_000:
        raise ValueError("More than 100,000 bands requested. Increase the maximum band width.")
    # A nearly integral ratio can produce an extra edge within rounding noise of hi.
    interior = lo + width * np.arange(int(np.ceil(count)), dtype=float)
    interior = interior[(interior > lo) & (interior < hi - min(width * 1e-8, 8 * np.spacing(hi)))]
    edges = np.r_[lo, interior, hi]
    if np.any(np.diff(edges) > width + 8 * np.spacing(hi)):
        raise ValueError("The band width is too small to represent at these wavelengths.")
    return edges


def window_weights(table, interpretation, wavelengths, edges):
    """Return in-band weights, complete integral, and full table support in nm."""
    x, y = samples(table)
    weights = band_weights(table, interpretation, wavelengths, edges, clip=True)
    if interpretation == "density":
        full = np.dot(np.diff(x), y[:-1] / 2 + y[1:] / 2)
    else:
        full = y.sum()
    if not np.isfinite(full) or full <= 0 or not np.isfinite(weights).all():
        raise ValueError("The full spectral integral must be finite and positive.")
    return weights, float(full), [float(x[0]), float(x[-1])]
