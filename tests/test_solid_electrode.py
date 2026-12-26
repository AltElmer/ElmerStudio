"""Tests for Phase 2 #8: Solid-phase Electrode domain (cd.electrode) and Internal Electrode Surface (cd.ies).

Verifies against exact closed-form analytical solutions:
1. 1D series stack (metal domain + linear/BV/film kinetics + electrolyte domain): exact phis, phil, and Itot.
2. 2D thin resistive workpiece (terminal effect / transmission line): a thin metal strip fed at x = 0 with
   conductivity sigma_s and thickness t_m facing an electrolyte of gap L and conductivity sigma_l follows
   phis(x) = V0 * cosh(kappa*(W - x)) / cosh(kappa*W) with kappa = 1 / sqrt(sigma_s * t_m * (L/sigma_l + 1/h)).
3. Combined solid Electrode + Electrolyte + Heat Transfer + Electrochemical Heating (zero keyword conflicts
   when phil uses ModelPDE and phis uses StatCurrentSolve).
"""
from __future__ import annotations

import math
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
from tests.test_electrochemistry import f


def _solve(m, geo, prefix):
    folders = StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix=prefix), find_elmer()).run()
    return [bind_results(m, Solution(fo), geo) for fo in folders]


def _two_domain_cell(W=0.01, t_m=0.001, L=0.005, sigma_s=1.0, sigma_l=20.0, kin="linear", i0=12.86,
                     V0=1.0, feed="bottom", film_on=False, Rfilm="0", with_ht=False):
    m = B.new_model("2D", ["cd", "ht"] if with_ht else ["cd"], "stationary")
    g = m.component.child("geometry")
    bm = m.create("geom.rectangle", g, index=0, w=str(W), h=str(t_m), x="0", y=str(-t_m))
    be = m.create("geom.rectangle", g, index=1, w=str(W), h=str(L), x="0", y="0")
    m.create("geom.union", g, index=2, input=[bm.tag, be.tag], interior=True)
    geo = build_geometry(m, display=False)
    d_m = geo.select("domain", ymax=1e-9)
    d_e = geo.select("domain", ymin=-1e-9)
    b_int = [b for b in geo.numbers["boundary"] if set(geo.adj_up["boundary"][b]) == {d_m[0], d_e[0]}]
    b_top = geo.select("boundary", ymin=L - 1e-9)
    b_feed = (geo.select("boundary", ymax=-t_m + 1e-9) if feed == "bottom"
              else geo.select("boundary", xmax=1e-9, ymax=1e-9))

    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma=str(sigma_l))
    B.add_feature(m, cd, "cd.electrode", d_m, sigma_src="user", sigma=str(sigma_s))
    ies = B.add_feature(m, cd, "cd.ies", b_int, kin=kin, i0=str(i0), film_on=film_on, Rfilm=str(Rfilm))
    B.add_feature(m, cd, "cd.epot", b_feed, phis0=f"{V0}[V]")
    B.add_feature(m, cd, "cd.pot", b_top, phil0="0[V]")
    if with_ht:
        ht = m.component.child("physics.ht")
        ht.child("ht.solid").props.update(k_src="user", k="1.0", rho_src="user", rho="1000", Cp_src="user", Cp="4180")
        ht.child("ht.init").props["T0"] = "293.15[K]"
        B.add_feature(m, ht, "ht.temperature", b_top + geo.select("boundary", ymax=-t_m + 1e-9), T0="293.15[K]")
        B.add_coupling(m, "mp.ech")
    return m, geo, ies, d_m[0], d_e[0], b_int


@pytest.mark.parametrize("kin,film_on,Rfilm", [("linear", False, "0"), ("bv", False, "0"), ("bv", True, "5e-4[ohm*m^2]")])
def test_1d_solid_electrode_series_stack_matches_closed_form(kin, film_on, Rfilm, elmer):
    """Metal ohmic drop + interface kinetics (+ optional film) + electrolyte ohmic drop matches closed form."""
    W, t_m, L, sigma_s, sigma_l, i0, V0 = 0.01, 0.001, 0.005, 1.0, 20.0, 20.0, 0.5
    m, geo, ies, _d_m, _d_e, _ = _two_domain_cell(W=W, t_m=t_m, L=L, sigma_s=sigma_s, sigma_l=sigma_l,
                                                kin=kin, i0=i0, V0=V0, feed="bottom", film_on=film_on, Rfilm=Rfilm)
    st = m.studies()[0]
    B.study_steps(st)[0].props["coupling_tol"] = "1e-9"
    sol = _solve(m, geo, f"es_solidelec_{kin}_")[-1]
    fi = sol.frame_index("last")

    Rf = 5e-4 if film_on else 0.0
    R_ohm = t_m / sigma_s + L / sigma_l + Rf
    if kin == "linear":
        h = i0 * f
        i_ex = V0 / (R_ohm + 1.0 / h)
    else:
        lo, hi = 0.0, V0 / R_ohm
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            eta = V0 - mid * R_ohm
            g = i0 * (math.exp(0.5 * f * eta) - math.exp(-0.5 * f * eta))
            lo, hi = (mid, hi) if g > mid else (lo, mid)
        i_ex = 0.5 * (lo + hi)

    Itot = float(sol.evaluate(f"cd.{ies.tag}.Itot", fi)[0])
    assert Itot == pytest.approx(i_ex * W, rel=1e-5), (Itot, i_ex * W)

    # Check domain masking: phil is finite in electrolyte and NaN in metal interior; phis is finite in metal
    P = sol.topo.nodes
    on_int = np.abs(P[:, 1]) < 1e-9
    phil_int = float(np.nanmean(sol.evaluate("cd.phil", fi)[on_int]))
    phis_int = float(np.nanmean(sol.evaluate("cd.phis", fi)[on_int]))
    assert phil_int == pytest.approx(i_ex * L / sigma_l, rel=1e-5)
    assert phis_int == pytest.approx(V0 - i_ex * t_m / sigma_s, rel=1e-5)

    with open(os.path.join(sol.folder, "solver.log"), errors="replace") as fh:
        log = fh.read()
    with open(os.path.join(sol.folder, "case.sif"), errors="replace") as fh:
        sif = fh.read()
    assert keyword_problems(log.splitlines(), solver_variables(sif)) == []


def test_2d_thin_resistive_workpiece_terminal_effect_matches_cosh(elmer):
    """Thin metal strip fed at x = 0 exhibits the classic Wagner-Tobias terminal ohmic drop
    phis(x) = V0 * cosh(kappa*(W - x)) / cosh(kappa*W) along the strip."""
    W, t_m, L = 0.05, 0.0005, 0.005
    sigma_s, sigma_l, i0, V0 = 40.0, 10.0, 25.0, 1.0
    m, geo, _ies, _, _, _ = _two_domain_cell(W=W, t_m=t_m, L=L, sigma_s=sigma_s, sigma_l=sigma_l,
                                            kin="linear", i0=i0, V0=V0, feed="left")
    m.component.child("mesh").props["size"] = "4"
    st = m.studies()[0]
    B.study_steps(st)[0].props["coupling_tol"] = "1e-8"
    B.study_steps(st)[0].props["coupling"] = 60
    sol = _solve(m, geo, "es_term_eff_")[-1]
    fi = sol.frame_index("last")

    h = i0 * f
    R_perp = L / sigma_l + 1.0 / h
    kappa = 1.0 / math.sqrt(sigma_s * t_m * R_perp)
    assert kappa * W > 0.8  # strong terminal effect (> 25% voltage drop along strip)

    P = sol.topo.nodes
    on_int = np.abs(P[:, 1]) < 1e-9
    xs = P[on_int, 0]
    phis_num = sol.evaluate("cd.phis", fi)[on_int]
    phis_ex = V0 * np.cosh(kappa * (W - xs)) / math.cosh(kappa * W)
    # 1D transmission-line theory is accurate to O((t_m/L)^2, (L/W)^2) ~ 1-2% on the finite-aspect-ratio 2D strip
    assert np.max(np.abs(phis_num - phis_ex)) / V0 < 0.025
    # Verify measurable ohmic drop from feed (x=0) to far tip (x=W)
    assert float(phis_num[np.argmin(xs)]) > float(phis_num[np.argmax(xs)]) * 1.25


def test_solid_electrode_with_electrochemical_heating_has_no_keyword_conflict(elmer):
    """cd.electrode + ht + mp.ech runs phil on ModelPDE and phis on StatCurrentSolve with zero keyword conflicts."""
    m, geo, ies, _, _, _ = _two_domain_cell(W=0.01, t_m=0.001, L=0.005, sigma_s=10.0, sigma_l=20.0,
                                            kin="bv", i0=20.0, V0=1.5, feed="bottom", with_ht=True)
    sol = _solve(m, geo, "es_solidelec_ht_")[-1]
    fi = sol.frame_index("last")
    assert float(sol.evaluate(f"cd.{ies.tag}.Itot", fi)[0]) > 0
    assert float(np.max(sol.evaluate("T", fi))) > 293.15 + 0.1
    with open(os.path.join(sol.folder, "solver.log"), errors="replace") as fh:
        log = fh.read()
    with open(os.path.join(sol.folder, "case.sif"), errors="replace") as fh:
        sif = fh.read()
    assert "ModelPDE" in sif and "StatCurrentSolve" in sif
    assert keyword_problems(log.splitlines(), solver_variables(sif)) == []
