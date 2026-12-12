"""Qualification tests for the cd ModelPDE backend and Electrochemical Heating (mp.ech).

* ModelPDE (AdvDiffSolver, Robin form) checked against the exact 1D strip current for linear,
  Butler-Volmer, anodic Tafel and limiting-current kinetics, with zero keyword warnings.
* Electrochemical Heating (cd + ht + mp.ech):
  - 1D electrolyte slab with fixed T0 on both ends: uniform Q = i^2/sigma gives the exact
    parabolic profile T(y) = T0 + Q/(2k) * y*(L - y) and T_max = T0 + Q*L^2/(8k); disabling
    mp.ech is the control that leaves T == T0 everywhere.
  - Electrode overpotential boundary heating q_s = i_loc * eta with insulated anode and cooled
    counter electrode: exact T(0) = T0 + q_s*L/k + Q*L^2/(2k) with bnd_heat=True vs
    T0 + Q*L^2/(2k) with bnd_heat=False.
  - Two-way coupling with temperature-dependent conductivity sigma(T) = sigma0*(1 + alpha*(T - T0)).
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elmerstudio.core import builder as B
from elmerstudio.core.elmer import find_elmer
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import (
    StudyRunner,
    keyword_problems,
    solver_variables,
)
from tests.test_electrochemistry import KINETICS, exact_current, strip


def _solve(m, geo, prefix):
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix=prefix), find_elmer()).run()
    return [bind_results(m, Solution(fo), geo) for fo in folders]


@pytest.mark.parametrize("kin", ["linear", "bv", "tafel_a", "lim"])
def test_modelpde_backend_matches_closed_form(kin, elmer):
    """Explicit ModelPDE backend matches closed-form kinetics to 1e-8 with zero unlisted keywords."""
    V, L, W, sigma = 0.1, 2e-4, 1e-4, 20.0
    m, geo, an = strip(kin, V=V, L=L, W=W, sigma=sigma, ilim="100[A/m^2]")
    m.component.child("physics.cd").props["backend"] = "modelpde"
    sol = _solve(m, geo, f"es_mpde_{kin}_")[-1]
    i = sol.frame_index("last")
    I = float(sol.evaluate(f"cd.{an.tag}.Itot", i)[0])
    iex = exact_current(KINETICS[kin], V, L, sigma)
    assert abs(I / (iex * W) - 1) < 1e-8, (kin, I, iex * W)
    P = sol.topo.nodes
    bot = np.abs(P[:, 1]) < 1e-12
    assert np.allclose(sol.evaluate("cd.iloc", i)[bot], iex, rtol=1e-7)
    with open(os.path.join(sol.folder, "solver.log"), errors="replace") as fh:
        log = fh.read()
    with open(os.path.join(sol.folder, "case.sif"), errors="replace") as fh:
        sif = fh.read()
    assert "ModelPDE" in sif
    assert keyword_problems(log.splitlines(), solver_variables(sif)) == []


def _ech_slab(V=2.0, L=1e-2, W=5e-3, sigma="20", k=0.6, T0=293.15, i0=50.0,
              bnd_heat=False, cool_anode=True, enable_ech=True):
    m = B.new_model("2D", ["cd", "ht"], "stationary")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w=str(W), h=str(L))
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma=str(sigma))
    bot = geo.select("boundary", ymax=1e-9)
    top = geo.select("boundary", ymin=L - 1e-9)
    an = B.add_feature(m, cd, "cd.es", bot, phis=f"{V}[V]", kin="bv", i0=str(i0))
    B.add_feature(m, cd, "cd.pot", top, phil0="0")
    ht = m.component.child("physics.ht")
    ht.child("ht.solid").props.update(k_src="user", k=str(k), rho_src="user", rho="1000", Cp_src="user", Cp="4180")
    ht.child("ht.init").props["T0"] = f"{T0}[K]"
    B.add_feature(m, ht, "ht.temperature", bot + top if cool_anode else top, T0=f"{T0}[K]")
    ech = B.add_coupling(m, "mp.ech")
    ech.props["bnd_heat"] = bnd_heat
    ech.enabled = enable_ech
    return m, geo, an


def test_electrochemical_heating_matches_parabolic_temperature(elmer):
    """Uniform electrolyte Joule heating Q = i^2/sigma reproduces the exact parabola T(y); control off is flat."""
    V, L, W, sigma, k, T0 = 2.0, 1e-2, 5e-3, 20.0, 0.6, 293.15
    m, geo, _an = _ech_slab(V=V, L=L, W=W, sigma=str(sigma), k=k, T0=T0, bnd_heat=False, cool_anode=True)
    sol = _solve(m, geo, "es_ech_parab_")[-1]
    i = sol.frame_index("last")
    iex = exact_current(KINETICS["bv"], V, L, sigma)
    Qex = iex ** 2 / sigma
    y = sol.topo.nodes[:, 1]
    Tex = T0 + Qex / (2 * k) * y * (L - y)
    Tnum = sol.evaluate("T", i)
    dT_max = Qex * L ** 2 / (8 * k)
    assert dT_max > 1.0, dT_max
    assert np.max(np.abs(Tnum - Tex)) / dT_max < 1e-3, (np.max(np.abs(Tnum - Tex)), dT_max)
    Qnum = sol.evaluate("cd.Qjh", i)
    assert np.allclose(Qnum, Qex, rtol=1e-3)
    # Wrong-control: disabling mp.ech leaves T == T0 everywhere
    m_off, geo_off, _ = _ech_slab(V=V, L=L, W=W, sigma=str(sigma), k=k, T0=T0, enable_ech=False)
    sol_off = _solve(m_off, geo_off, "es_ech_off_")[-1]
    assert np.max(np.abs(sol_off.evaluate("T", sol_off.frame_index("last")) - T0)) < 1e-9


def test_electrochemical_heating_boundary_overpotential_heat(elmer):
    """Electrode overpotential boundary heating q_s = i_loc*eta adds q_s*L/k to the insulated-anode temperature."""
    V, L, W, sigma, k, T0 = 1.5, 1e-2, 5e-3, 20.0, 0.6, 293.15
    iex = exact_current(KINETICS["bv"], V, L, sigma)
    eta_ex = V - iex * L / sigma
    Qex = iex ** 2 / sigma
    qs_ex = iex * eta_ex

    m_on, geo_on, _ = _ech_slab(V=V, L=L, W=W, sigma=str(sigma), k=k, T0=T0, bnd_heat=True, cool_anode=False)
    sol_on = _solve(m_on, geo_on, "es_ech_bnd_on_")[-1]
    P = sol_on.topo.nodes
    bot = np.abs(P[:, 1]) < 1e-12
    T_on = float(np.mean(sol_on.evaluate("T", sol_on.frame_index("last"))[bot]))
    T_on_ex = T0 + qs_ex * L / k + Qex * L ** 2 / (2 * k)
    assert abs((T_on - T0) / (T_on_ex - T0) - 1) < 2e-3, (T_on, T_on_ex)

    m_off, geo_off, _ = _ech_slab(V=V, L=L, W=W, sigma=str(sigma), k=k, T0=T0, bnd_heat=False, cool_anode=False)
    sol_off = _solve(m_off, geo_off, "es_ech_bnd_off_")[-1]
    P2 = sol_off.topo.nodes
    bot2 = np.abs(P2[:, 1]) < 1e-12
    T_off = float(np.mean(sol_off.evaluate("T", sol_off.frame_index("last"))[bot2]))
    T_off_ex = T0 + Qex * L ** 2 / (2 * k)
    assert abs((T_off - T0) / (T_off_ex - T0) - 1) < 2e-3, (T_off, T_off_ex)
    assert T_on - T_off > 0.99 * (qs_ex * L / k)


def test_electrochemical_heating_two_way_temperature_dependent_conductivity(elmer):
    """Two-way coupling with sigma(T) = sigma0*(1 + 0.02*(T - T0)) raises total current above the isothermal run."""
    V, L, W, sigma0, k, T0 = 2.5, 1e-2, 5e-3, 20.0, 0.6, 293.15
    m_iso, geo_iso, an_iso = _ech_slab(V=V, L=L, W=W, sigma=str(sigma0), k=k, T0=T0, bnd_heat=True)
    sol_iso = _solve(m_iso, geo_iso, "es_ech_iso_")[-1]
    I_iso = float(sol_iso.evaluate(f"cd.{an_iso.tag}.Itot", sol_iso.frame_index("last"))[0])

    m_tw, geo_tw, an_tw = _ech_slab(V=V, L=L, W=W, sigma=f"{sigma0}*(1+0.02*(T-{T0}))", k=k, T0=T0, bnd_heat=True)
    sol_tw = _solve(m_tw, geo_tw, "es_ech_tw_")[-1]
    i = sol_tw.frame_index("last")
    I_tw = float(sol_tw.evaluate(f"cd.{an_tw.tag}.Itot", i)[0])
    T_max = float(np.max(sol_tw.evaluate("T", i)))
    assert T_max > T0 + 10.0, T_max
    assert I_tw > I_iso * 1.15, (I_tw, I_iso)
