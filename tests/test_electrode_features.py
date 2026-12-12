"""Tests for COMSOL Electrode Surface parity features (M3):
- Concentration-dependent Butler-Volmer kinetics (bv_conc)
- Film resistance R_film on primary, linearized BV, and nonlinear BV electrodes
- Competing Electrode Reaction subnodes (cd.er) with physical current efficiency & selective dissolution
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_electrochemistry import F, _solve, exact_current, f, strip


def test_concentration_dependent_bv_matches_closed_form(elmer):
    """Concentration-dependent Butler-Volmer i = i0*(C_O*exp(aa*f*eta) - C_R*exp(-ac*f*eta))."""
    V, L, W, sigma, i0 = 0.12, 2e-4, 1e-4, 20.0, 50.0
    co, cr = 2.5, 0.4
    m, geo, an = strip("bv_conc", V=V, L=L, W=W, sigma=sigma, i0=i0, CO=str(co), CR=str(cr))
    sol = _solve(m, geo, "es_bvconc_")[-1]
    fi = sol.frame_index("last")
    I = float(sol.evaluate(f"cd.{an.tag}.Itot", fi)[0])
    law = lambda eta: i0 * (co * math.exp(0.5 * f * eta) - cr * math.exp(-0.5 * f * eta))
    iex = exact_current(law, V, L, sigma)
    assert I == pytest.approx(iex * W, rel=1e-8)
    bot = np.abs(sol.topo.nodes[:, 1]) < 1e-12
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.iloc", fi)[bot], iex, rtol=1e-7)


@pytest.mark.parametrize("kin", ["primary", "linear", "bv"])
def test_film_resistance_adds_exact_series_ohmic_drop(kin, elmer):
    """Film resistance R_film adds R_film * i to the cell resistance: eta_eff = V - i*(L/sigma + R_film)."""
    V, L, W, sigma, i0, Rfilm = 0.25, 2e-4, 1e-4, 20.0, 50.0, 2e-5
    m, geo, an = strip(kin, V=V, L=L, W=W, sigma=sigma, i0=i0, film_on=True, Rfilm=f"{Rfilm}[ohm*m^2]")
    sol = _solve(m, geo, f"es_rfilm_{kin}_")[-1]
    fi = sol.frame_index("last")
    I = float(sol.evaluate(f"cd.{an.tag}.Itot", fi)[0])
    R_tot = L / sigma + Rfilm
    if kin == "primary":
        iex = V / R_tot
    elif kin == "linear":
        R_ct = 1.0 / (i0 * f)
        iex = V / (R_tot + R_ct)
    else:
        lo, hi = 0.0, V / R_tot
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            eta_eff = V - mid * R_tot
            g = i0 * (math.exp(0.5 * f * eta_eff) - math.exp(-0.5 * f * eta_eff))
            lo, hi = (mid, hi) if g > mid else (lo, mid)
        iex = 0.5 * (lo + hi)
    assert I == pytest.approx(iex * W, rel=1e-7), (kin, I, iex * W)
    bot = np.abs(sol.topo.nodes[:, 1]) < 1e-12
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.dphi_film", fi)[bot], Rfilm * iex, rtol=1e-6)
    if kin != "primary":
        eta_eff_ex = V - iex * R_tot
        assert np.allclose(sol.evaluate(f"cd.{an.tag}.eta_eff", fi)[bot], eta_eff_ex, rtol=1e-6)
        assert np.allclose(sol.evaluate(f"cd.{an.tag}.iloc", fi)[bot], iex, rtol=1e-6)


def test_competing_electrode_reaction_splits_current_and_dissolution(elmer):
    """Metal dissolution (BV, Eeq=0) + oxygen evolution side reaction (cd.er, anodic Tafel, dissolving=False):
    total current is i1 + i2, physical current efficiency is i1/(i1+i2), and dissolution velocity tracks i1 only."""
    V, L, W, sigma, i0 = 0.2, 2e-4, 1e-4, 20.0, 50.0
    Eeq2, i02, Aa2 = 0.04, 20.0, 0.10
    m, geo, an = strip("bv", V=V, L=L, W=W, sigma=sigma, i0=i0)
    er = m.create("cd.er", an, kin="tafel_a", Eeq=f"{Eeq2}[V]", i0=f"{i02}[A/m^2]", Aa=f"{Aa2}[V]", dissolving=False)
    sol = _solve(m, geo, "es_competing_")[-1]
    fi = sol.frame_index("last")

    def i1_fn(e):
        return i0 * (math.exp(0.5 * f * e) - math.exp(-0.5 * f * e))

    def i2_fn(e):
        return i02 * 10 ** ((e - Eeq2) / Aa2)

    itot_ex = exact_current(lambda e: i1_fn(e) + i2_fn(e), V, L, sigma)
    eta_ex = V - itot_ex * L / sigma
    i1_ex, i2_ex = i1_fn(eta_ex), i2_fn(eta_ex)
    ceff_ex = i1_ex / itot_ex
    assert 0.2 < ceff_ex < 0.9, ceff_ex

    I = float(sol.evaluate(f"cd.{an.tag}.Itot", fi)[0])
    assert I == pytest.approx(itot_ex * W, rel=1e-8)
    bot = np.abs(sol.topo.nodes[:, 1]) < 1e-12
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.{er.tag}.iloc", fi)[bot], i2_ex, rtol=1e-7)
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.iloc_main", fi)[bot], i1_ex, rtol=1e-7)
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.ceff", fi)[bot], ceff_ex, rtol=1e-7)
    M, nel, rho = 55.845e-3, 2.0, 7870.0
    vdis_ex = M * i1_ex / (nel * F * rho)
    assert np.allclose(sol.evaluate(f"cd.{an.tag}.vdis", fi)[bot], vdis_ex, rtol=1e-7)
