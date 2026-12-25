"""Electrode Surface with a total current (galvanostatic): the study finds the electrode potential.

On the 1D strip of test_electrochemistry (Butler-Volmer anode, counter electrode at phil = 0) a current density i
needs the electrode potential V = (2/f) asinh(i/(2 i0)) + i L/sigma exactly.
"""
import math

import pytest
from test_electrochemistry import _solve, f, strip

from elmerstudio.core import builder as B
from elmerstudio.core.sif import build_sif

L, W, SIGMA, I0 = 2e-4, 1e-4, 20.0, 50.0


def exact_potential(i):
    return 2 / f * math.asinh(i / (2 * I0)) + i * L / SIGMA


@pytest.mark.parametrize("i", [400.0, -250.0])
def test_total_current_finds_the_electrode_potential(i, elmer):
    m, geo, an = strip("bv", V=0.0, L=L, W=W, sigma=SIGMA, i0=I0)
    an.props.update(control="current", Iset=f"{i * W!r}[A]", phis="0[V]")
    sol = _solve(m, geo, "es_gal_")[-1]
    fi = sol.frame_index("last")
    assert float(sol.evaluate(f"cd.{an.tag}.Itot", fi)[0]) == pytest.approx(i * W, rel=1e-6)
    assert sol.params[f"phis_{an.tag}"] == pytest.approx(exact_potential(i), abs=1e-6)
    # the overpotential result uses the potential found, not the first guess
    eta = 2 / f * math.asinh(i / (2 * I0))
    P = sol.topo.nodes
    on = abs(P[:, 1]) < 1e-12
    assert sol.evaluate(f"cd.{an.tag}.eta", fi)[on] == pytest.approx(eta, abs=1e-6)


def test_potential_control_is_unchanged_and_misuse_is_refused(elmer):
    m, geo, an = strip("bv", V=0.1, L=L, W=W, sigma=SIGMA, i0=I0)
    st = m.studies()[0]
    assert "phis_" not in build_sif(m, st, B.study_steps(st)[0], geo, 100).text
    cathode = [c for c in m.component.child("physics.cd").children if c.kind == "cd.pot"][0]
    two = B.add_feature(m, m.component.child("physics.cd"), "cd.es", cathode.selection.entities,
                        control="current", Iset="0[A]")
    an.props["control"] = "current"
    with pytest.raises(RuntimeError, match="one electrode per component"):
        _solve(m, geo, "es_gal2_")
    two.enabled = False
    t = B.add_study(m, "time")
    m.root.children.remove(st)
    with pytest.raises(RuntimeError, match="Stationary study"):
        _solve(m, geo, "es_gal3_")
    assert t in m.studies()


def test_average_current_density_matches_exact_potential(elmer):
    """control='avg_current' gives the exact electrode potential for the set average current density."""
    i_set = 400.0
    m, geo, an = strip("bv", V=0.0, L=L, W=W, sigma=SIGMA, i0=I0)
    an.props.update(control="avg_current", iavg=f"{i_set}[A/m^2]", phis="0[V]")
    sol = _solve(m, geo, "es_iavg_")[-1]
    fi = sol.frame_index("last")
    assert float(sol.evaluate(f"cd.{an.tag}.Itot", fi)[0]) == pytest.approx(i_set * W, rel=1e-6)
    assert float(sol.evaluate(f"cd.{an.tag}.phis", fi)[0]) == pytest.approx(exact_potential(i_set), abs=1e-6)


def test_galvanostatic_deforming_anode_recedes_linearly_and_potential_rises(elmer):
    """Under constant average current density i_avg on a deforming anode, recession is strictly linear
    h(t) = c*i_avg*t while electrode potential phis(t) = eta_bv(i_avg) + i_avg*(L0 + h(t))/sigma rises linearly."""
    import tempfile

    import numpy as np

    from elmerstudio.core.geometry import build_geometry
    from elmerstudio.core.nodes import bind_results
    from elmerstudio.core.results import Solution
    from elmerstudio.core.study_runner import StudyRunner

    F_val = 96485.33212
    M_val, NEL, RHO = 55.845e-3, 2.0, 7870.0
    C = M_val / (NEL * F_val * RHO)
    L0, W0, sigma, i0, i_avg = 300e-6, 200e-6, 10.0, 50.0, 1000.0
    tend = 15e-6 / (C * i_avg)

    m = B.new_model("2D", ["cd"], "time")
    g = m.component.child("geometry")
    g.props["unit"] = "um"
    m.create("geom.rectangle", g, index=0, w="200", h="300")
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.child("cd.elyte").props.update(sigma_src="user", sigma=f"{sigma}[S/m]")
    bot = geo.select("boundary", ymax=1e-6)
    top = geo.select("boundary", ymin=300 - 1e-6)
    an = B.add_feature(m, cd, "cd.es", bot, control="avg_current", iavg=f"{i_avg}[A/m^2]", phis="0.1[V]",
                       kin="bv", i0=str(i0), moving=True, M=f"{M_val}[kg/mol]", nel=str(NEL), rhom=f"{RHO}[kg/m^3]")
    B.add_feature(m, cd, "cd.pot", top, phil0="0[V]")
    m.create("dg.ddom", m.component.child("definitions"), integrator="heun")
    st = m.studies()[0]
    B.study_steps(st)[0].props["times"] = f"range(0,{tend / 3!r},{tend!r})"
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_gal_def_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    eta_ex = 2.0 / f * math.asinh(i_avg / (2 * i0))
    assert len(sol.frames) == 4
    ents = sol.meta["selections"].get(an.tag) or list(an.selection.entities)
    for k, fr in enumerate(sol.frames):
        sol.frame_index(k)
        ids = np.unique(np.concatenate([np.asarray(c).ravel() for b in ents for _gt, c in sol.topo.bnd[b]]))
        h = -float(np.mean(sol.topo.nodes[ids, 1] * sol.scale))
        h_ex = C * i_avg * fr.value
        assert abs(h - h_ex) <= 2e-4 * max(h_ex, 1e-9) + 1e-12, (k, h, h_ex)
        phis = float(np.mean(sol.evaluate(f"cd.{an.tag}.phis", k)))
        phis_ex = eta_ex + i_avg * (L0 + h_ex) / sigma
        assert abs(phis - phis_ex) < 1e-4, (k, phis, phis_ex)
        itot = float(sol.evaluate(f"cd.{an.tag}.Itot", k)[0])
        assert itot == pytest.approx(i_avg * W0, rel=1e-5)


def test_pulsed_galvanostatic_deforming_anode_matches_exact_piecewise_recession(elmer):
    """Time-varying current density i_avg(t) (high pulse then low) gives the exact two-slope removed depth."""
    import tempfile

    import numpy as np

    from elmerstudio.core.geometry import build_geometry
    from elmerstudio.core.nodes import bind_results
    from elmerstudio.core.results import Solution
    from elmerstudio.core.study_runner import StudyRunner

    F_val = 96485.33212
    M_val, NEL, RHO = 55.845e-3, 2.0, 7870.0
    C = M_val / (NEL * F_val * RHO)
    i_hi, i_lo = 1000.0, 200.0
    t_mid = 100.0
    t_end = 200.0

    m = B.new_model("2D", ["cd"], "time")
    g = m.component.child("geometry")
    g.props["unit"] = "um"
    m.create("geom.rectangle", g, index=0, w="200", h="300")
    geo = build_geometry(m, display=False)
    cd = m.component.child("physics.cd")
    cd.props["dist"] = "primary"
    cd.child("cd.elyte").props.update(sigma_src="user", sigma="10[S/m]")
    bot = geo.select("boundary", ymax=1e-6)
    top = geo.select("boundary", ymin=300 - 1e-6)
    an = B.add_feature(m, cd, "cd.es", bot, control="avg_current",
                       iavg=f"{i_hi}*(t<{t_mid})+{i_lo}*(t>={t_mid})", phis="0.03[V]",
                       kin="primary", moving=True, M=f"{M_val}[kg/mol]", nel=str(NEL), rhom=f"{RHO}[kg/m^3]")
    B.add_feature(m, cd, "cd.pot", top, phil0="0[V]")
    m.create("dg.ddom", m.component.child("definitions"), integrator="euler")
    st = m.studies()[0]
    B.study_steps(st)[0].props["times"] = f"0 {t_mid} {t_end}"
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_pulse_def_"), elmer).run()
    sol = bind_results(m, Solution(folders[-1]), geo)
    ents = list(an.selection.entities)
    hs = []
    for k in range(len(sol.frames)):
        sol.frame_index(k)
        ids = np.unique(np.concatenate([np.asarray(c).ravel() for b in ents for _gt, c in sol.topo.bnd[b]]))
        hs.append(-float(np.mean(sol.topo.nodes[ids, 1] * sol.scale)))
    assert hs[1] == pytest.approx(C * i_hi * t_mid, rel=1e-3)
    assert hs[2] == pytest.approx(C * (i_hi * t_mid + i_lo * (t_end - t_mid)), rel=1e-3)
