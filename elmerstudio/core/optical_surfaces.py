"""Angle-dependent surface optics tabulated for the native kernel: thin-film stacks and ABg scatter.

Thin films use the characteristic (transfer) matrix of each homogeneous layer (Macleod, *Thin-Film Optical
Filters*, ch. 2) with complex indices N = n - i k.  The kernel is unpolarised, so it receives the average of the
s and p power reflectance and absorptance at each incidence angle; polarisation is not carried between events.

ABg is the Harvey-Shack-type isotropic BSDF used by TracePro and others,
``BSDF(beta, beta0) = A / (B + |beta - beta0|**g)`` (1/sr), where beta is the projection of a direction onto the
surface plane.  Its total integrated scatter TIS(|beta0|) is integrated numerically over the unit disk of
direction cosines; scattered rays are sampled from exactly that density.
"""
from __future__ import annotations

import numpy as np

COATING_SAMPLES = 257          # incidence cosines on [0, 1]
ABG_ANGLES, ABG_RADII = 65, 257


def _cos_in(N, kx):
    """cos(theta) in a layer of index N for invariant n0 sin(theta0); decaying / absorbing root (n - ik)."""
    c = np.sqrt(1 - (kx / N) ** 2 + 0j)
    nc = N * c
    flip = (nc.imag > 1e-15) | ((np.abs(nc.imag) <= 1e-15) & (nc.real < 0))
    c = np.where(flip, -c, c)
    # Exactly at a critical angle cos = 0 makes the p admittance singular; the limit is total reflection.
    return np.where(np.abs(c) < 1e-12, 1e-12 + 0j, c)


def stack_response(n_front, layers, n_back, wavelength_nm, cos_front):
    """Unpolarised power reflectance, transmittance and absorptance of a layer stack.

    *layers*: ``[(n, k, thickness_nm), ...]`` from the incidence (front) side; the ambient media are lossless.
    Returns ``(R, T, A)`` arrays over *cos_front*. With no layers this is the Fresnel interface.
    """
    c0 = np.clip(np.asarray(cos_front, float), 1e-9, 1.0)
    n0 = complex(n_front)
    kx = n0 * np.sqrt(1 - c0 ** 2)
    lam = float(wavelength_nm) * 1e-9
    result = []
    for pol in ("s", "p"):
        def eta(N, c):
            return N * c if pol == "s" else N / c
        eta0 = eta(n0, _cos_in(n0, kx))
        m = np.broadcast_to(np.eye(2, dtype=complex), (len(c0), 2, 2)).copy()
        for n, k, thickness in layers:
            N = complex(n, -k)
            c = _cos_in(N, kx)
            e = eta(N, c)
            delta = 2 * np.pi * N * c * float(thickness) * 1e-9 / lam
            layer = np.empty_like(m)
            layer[:, 0, 0] = layer[:, 1, 1] = np.cos(delta)
            layer[:, 0, 1] = 1j * np.sin(delta) / e
            layer[:, 1, 0] = 1j * e * np.sin(delta)
            m = m @ layer
        es = eta(complex(n_back), _cos_in(complex(n_back), kx))
        b = m[:, 0, 0] + m[:, 0, 1] * es
        c = m[:, 1, 0] + m[:, 1, 1] * es
        den = eta0 * b + c
        r = np.abs((eta0 * b - c) / den) ** 2
        t = 4 * eta0.real * es.real / np.abs(den) ** 2
        a = 4 * eta0.real * (b * np.conj(c) - es).real / np.abs(den) ** 2
        result.append((r, t, a))
    (rs, ts, as_), (rp, tp, ap) = result
    return (rs + rp) / 2, np.clip((ts + tp) / 2, 0, 1), np.clip((as_ + ap) / 2, 0, 1)


def coating_table(n_front, layers, n_back, wavelength_nm):
    """Kernel table ``[m, R(m), A(m)]`` on m uniform incidence cosines from the front medium."""
    cos = np.linspace(0, 1, COATING_SAMPLES)
    r, t, a = stack_response(n_front, layers, n_back, wavelength_nm, cos)
    r[0], a[0] = 1.0, 0.0                       # grazing incidence: total reflection
    if not np.isfinite([r, t, a]).all():
        raise ValueError("Nonfinite thin-film response. Check the layer optical thickness.")
    if np.any(r < -1e-9) or np.any(np.abs(r + t + a - 1) > 1e-6):
        raise ValueError("Thin-film stack does not conserve energy; check the layer indices.")
    return np.r_[COATING_SAMPLES, np.clip(r, 0, 1), a]


class ABg:
    """Isotropic ABg BSDF ``A / (B + |beta - beta0|**g)`` per steradian."""

    def __init__(self, A, B, g):
        self.A, self.B, self.g = float(A), float(B), float(g)
        if not all(np.isfinite([self.A, self.B, self.g])) or self.A < 0 or self.B < 0:
            raise ValueError("ABg needs finite A >= 0 and B >= 0.")
        if self.B == 0 and self.g >= 2:
            raise ValueError("ABg with B = 0 needs g < 2 (otherwise the scatter is not integrable).")
        s = np.r_[0.0, np.geomspace(1e-12, 2.0, 20001)]
        f = s * self.A / (self.B + s ** self.g) if self.B > 0 else self.A * s ** (1 - self.g)
        f[0] = 0.0
        first = (self.A * 1e-24 / (2 * self.B) if self.B > 0 else self.A * 1e-12 ** (2 - self.g) / (2 - self.g))
        self._s = s
        self._G = np.r_[0.0, first + np.r_[0.0, np.cumsum((f[2:] + f[1:-1]) / 2 * np.diff(s[1:]))]]

    def radial(self, r):
        """G(r) = integral_0^r s BSDF(s) ds."""
        return np.interp(r, self._s, self._G)

    def tis(self, beta0):
        """Total integrated scatter for a specular direction with |beta0| (<= 1)."""
        b = np.atleast_1d(np.asarray(beta0, float))[:, None]
        phi = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
        rmax = -b * np.cos(phi) + np.sqrt(np.maximum(0, 1 - (b * np.sin(phi)) ** 2))
        return self.radial(rmax).sum(axis=1) * 2 * np.pi / 4096

    def table(self):
        """Kernel table ``[M, K, TIS (M on [0,1]), radii (K), radial CDF (K)]``."""
        radii = np.r_[0.0, np.geomspace(1e-7, 2.0, ABG_RADII - 1)]
        g = self.radial(radii)
        if g[-1] <= 0:
            raise ValueError("ABg scatter is zero; set A > 0 or remove the scatter model.")
        return np.r_[ABG_ANGLES, ABG_RADII, self.tis(np.linspace(0, 1, ABG_ANGLES)), radii, g / g[-1]]

    def bsdf(self, beta, beta0):
        d = np.linalg.norm(np.asarray(beta, float) - np.asarray(beta0, float), axis=-1)
        return self.A / (self.B + d ** self.g)
