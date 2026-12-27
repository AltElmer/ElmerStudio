"""APDL heat conduction, convection and thermal expansion against exact solutions."""
# ruff: noqa: F811
import math

import numpy as np
import pytest

from elmerstudio.core.apdl import mixed
from elmerstudio.core.apdl.material import Prop, free_strain
from test_apdl_mixed import needs_module
from test_apdl_structural import close, needs_elmer, run  # noqa: F401

pi = math.pi
SLAB = "N,1,0,0\nN,5,4,0\nFILL\nNGEN,2,10,1,5,1,0,1\nE,1,2,12,11\nEGEN,4,1,-1\n"      # 4 long, 1 high
HEAT = "MP,KXX,1,10\nMP,C,1,2\nMP,DENS,1,3\n"
STEEL = "MP,EX,1,2E11\nMP,PRXY,1,.3\nMP,ALPX,1,1E-5\n"
SOLVE = "\nALLSEL\n/SOLU\nSOLVE\nFINISH\n/POST1\n"


def result(s):
    r = s.solutions[-1]
    return r.view(r.sets() - 1)


def T(s, node):
    r = result(s)
    return r.temp[r.problem.ids.index(node)]


def u(s, x, axis):
    r = result(s)
    return float(r.u[int(np.argmin(np.linalg.norm(r.problem.xyz - np.array(x, float), axis=1))), axis])


# --------------------------------------------------------------------------- properties
def test_properties_over_temperature():
    table, poly = Prop(("table", {0.0: 1.0, 100.0: 3.0})), Prop(("poly", [1.0, 0.5, 0, 0, 0]))
    assert table(-50) == 1 and table(50) == 2 and table(500) == 3             # the ends go on, as in APDL
    x = np.linspace(-20, 120, 9)
    np.testing.assert_allclose((poly * poly)(x), poly(x) ** 2)
    np.testing.assert_allclose((table * poly)(x[2:7]), table(x[2:7]) * poly(x[2:7]), rtol=2e-3)
    for p in (table, poly):
        np.testing.assert_allclose(p.half_way(20.0)(x), p((x + 20) / 2))


def test_the_three_ways_to_give_expansion():
    assert free_strain({"ALPX": 2e-5}, 120.0, 20.0)[0] == pytest.approx(2e-3)
    assert free_strain({"ALPX": 2e-5, "ALPY": 1e-5, "REFT": 0.0}, 100.0, 20.0) == pytest.approx([2e-3, 1e-3, 2e-3])
    assert free_strain({"THSX": ("table", {0.0: 0.0, 100.0: 1e-3})}, 50.0, 0.0)[0] == pytest.approx(5e-4)
    grows = ("table", {0.0: 1e-5, 100.0: 3e-5})                              # the instantaneous coefficient is integrated
    assert free_strain({"CTEX": grows}, 100.0, 0.0)[0] == pytest.approx(2e-3)


# --------------------------------------------------------------------------- steady heat
@needs_elmer
def test_slab_with_convection(run):
    s = run("ET,1,PLANE55\n" + HEAT + SLAB + "NSEL,S,LOC,X,0\nD,ALL,TEMP,100\nNSEL,S,LOC,X,4\nSF,ALL,CONV,5,20\n" + SOLVE +
            "*GET,TS,NODE,5,TEMP\n*GET,Q,NODE,3,TF,X\nNSEL,S,LOC,X,0\nPRRSOL,HEAT\n*GET,R,NODE,1,RF,HEAT\n")
    q = 80 / (4 / 10 + 1 / 5)
    close(s.par.vars["TS"], 20 + q / 5)
    close(s.par.vars["Q"], q)
    close(s.par.vars["R"], q / 2)
    assert "133.333" in s.printed.split("PRRSOL")[-1] and result(s).imbalance < 1e-10


@needs_elmer
@pytest.mark.parametrize("k", ["MPTEMP,1,0,100\nMPDATA,KXX,1,1,1,2", "MP,KXX,1,1,0.01"])
def test_conductivity_over_temperature(run, k):
    s = run(f"ET,1,PLANE77\n{k}\nRECTNG,0,1,0,.1\nESIZE,.05\nAMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,TEMP,100\nNSEL,S,LOC,X,1\nD,ALL,TEMP,0"
            + SOLVE + "*GET,TM,NODE,NODE(.5,0,0),TEMP\n")
    close(s.par.vars["TM"], 100 * (math.sqrt(2.5) - 1), 1e-7)
    r = result(s).reaction
    close(r[r > 0].sum(), 15, 1e-7)


@needs_elmer
def test_film_coefficient_over_the_film_temperature(run):
    s = run("ET,1,PLANE55\nMP,KXX,1,10\nMPTEMP,1,0,100\nMPDATA,HF,7,1,2,12\n" + SLAB +
            "NSEL,S,LOC,X,0\nD,ALL,TEMP,100\nNSEL,S,LOC,X,4\nSF,ALL,CONV,-7,20" + SOLVE)
    t = T(s, 5)
    close(10 * (100 - t) / 4, (2 + 0.1 * (t + 20) / 2) * (t - 20), 1e-7)


@needs_elmer
def test_heat_generation_and_flux_in_a_cylinder(run):
    s = run("ET,1,PLANE77,,,1\nMP,KXX,1,2\nMP,KYY,1,9\nRECTNG,0,1,0,.2\nESIZE,.1\nAMESH,ALL\nBFE,ALL,HGEN,,8\nNSEL,S,LOC,X,1\n"
            "D,ALL,TEMP,10" + SOLVE)
    close(result(s).temp.max(), 11)
    close(result(s).reaction.sum(), -8 * pi * 0.2)
    s = run("ET,1,PLANE77,,,1\nMP,KXX,1,2\nRECTNG,1,2,0,1\nESIZE,.25\nAMESH,ALL\nSFGRAD,HFLUX,0,Y,0,10\nNSEL,S,LOC,X,2\nSF,ALL,HFLUX,5\n"
            "NSEL,S,LOC,X,1\nD,ALL,TEMP,3" + SOLVE)
    close(result(s).reaction.sum(), -2 * pi * 2 * 10)


@needs_elmer
def test_links_bricks_and_coupled_temperatures_in_series(run):
    s = run("ET,1,SOLID70\nET,2,LINK33\nR,1,1\nR,2,.5\n" + HEAT + "N,1,0,0,0\nN,2,1,0,0\nN,3,1,1,0\nN,4,0,1,0\nNGEN,3,10,1,4,1,0,0,1\n"
            "E,1,2,3,4,11,12,13,14\nE,11,12,13,14,21,22,23,24\nN,50,0,0,4\nN,51,.5,.5,2\nTYPE,2\nREAL,2\nCP,1,TEMP,21,22,23,24,51\n"
            "E,51,50\nD,50,TEMP,0\nNSEL,S,LOC,Z,0\nD,ALL,TEMP,100" + SOLVE)
    r = result(s)
    close(r.reaction[r.problem.ids.index(50), 0], -100 / (2 / 10 + math.sqrt(4.5) / 5), 1e-6)
    close(T(s, 21), T(s, 51), 1e-6)


@needs_elmer
def test_fin_of_thermal_shells(run):
    s = run("ET,1,SHELL57\nR,1,.1\n" + HEAT + "RECTNG,0,1,0,.1\nESIZE,.025\nAMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,TEMP,100\nALLSEL\n"
            "SFE,ALL,1,CONV,,2\nSFE,ALL,1,CONV,2,0" + SOLVE)
    close(result(s).temp.min(), 100 / math.cosh(math.sqrt(2)), 2e-4)


# --------------------------------------------------------------------------- transient heat
@needs_elmer
def test_a_lump_cools_through_a_convection_link(run):
    s = run("ET,1,MASS71,,,1\nET,2,LINK34\nR,1,50\nR,2,4\nMP,HF,2,5\nN,1\nN,2\nE,1\nTYPE,2\nREAL,2\nMAT,2\nE,1,2\nD,2,TEMP,20\n"
            "/SOLU\nANTYPE,TRANS\nTUNIF,100\nTIME,10\nNSUBST,20\nKBC,1\nOUTRES,ALL,ALL\nSOLVE\n/POST1\nSET,1,5\n*GET,A,NODE,1,TEMP\n"
            "*GET,TA,ACTIVE,0,SET,TIME\nSET,LAST\n*GET,B,NODE,1,TEMP\n*GET,Q,ELEM,2,SMISC,1\n")
    g, p = 1 + 20 * 0.5 / 50, s.par.vars                                     # backward Euler, step by step
    close(p["A"], 20 + 80 / g ** 5, 1e-6)
    close(p["B"], 20 + 80 / g ** 20, 1e-6)
    close(p["Q"], 20 * 80 / g ** 20, 1e-6)
    assert p["TA"] == 2.5


@needs_elmer
def test_sudden_surface_temperature(run):
    s = run("ET,1,PLANE77\nMP,KXX,1,1\nMP,C,1,1\nMP,DENS,1,1\nRECTNG,0,1,0,.1\nESIZE,.1\nAMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,TEMP,1\nALLSEL\n"
            "/SOLU\nANTYPE,TRANS\nTUNIF,0\nTIME,.2\nDELTIM,.002\nKBC,1\nSOLVE\n")
    exact = 1 - 4 / pi * sum((-1) ** n / (2 * n + 1) * math.exp(-((2 * n + 1) * pi / 2) ** 2 * 0.2) for n in range(20))
    r = result(s)
    close(r.temp[np.argmax(r.problem.xyz[:, 0])], exact, 3e-3)
    assert r.imbalance < 1e-10


@needs_elmer
def test_steady_state_then_transient_keeps_the_heat(run):
    s = run("ET,1,PLANE55\n" + HEAT + SLAB + "NSEL,S,LOC,X,0\nD,ALL,TEMP,100\nNSEL,S,LOC,X,4\nD,ALL,TEMP,20\nALLSEL\n/SOLU\nANTYPE,TRANS\n"
            "TIMINT,OFF\nTIME,1E-6\nSOLVE\nTIMINT,ON\nDDELE,ALL,TEMP\nTIME,50\nNSUBST,50\nSOLVE\n")
    np.testing.assert_allclose(result(s).temp, 60, rtol=1e-9)


@needs_elmer
def test_temperature_from_a_table_over_time(run):
    s = run("ET,1,PLANE55\n" + HEAT + SLAB + "*DIM,TB,TABLE,3,1,1,TIME\nTB(1,0)=0,5,10\nTB(1,1)=0,50,20\nNSEL,S,LOC,X,0\nD,ALL,TEMP,%TB%\n"
            "ALLSEL\n/SOLU\nANTYPE,TRANS\nTIME,8\nNSUBST,16\nOUTRES,ALL,ALL\nSOLVE\n/POST1\nSET,,,,,2.5\n*GET,A,NODE,1,TEMP\nSET,LAST\n"
            "*GET,B,NODE,1,TEMP\n")
    close(s.par.vars["A"], 25)
    close(s.par.vars["B"], 32)


# --------------------------------------------------------------------------- expansion
@needs_elmer
@pytest.mark.parametrize("how", ["module", "elmer"])
@pytest.mark.parametrize("kind,uy", [("PLANE42", 1e-3), ("PLANE183", 1e-3), ("PLANE42,,,2", 1.3e-3)])
def test_a_plate_expands_freely(run, monkeypatch, how, kind, uy):
    if how == "module" and not mixed.ready():
        pytest.skip("no module")
    monkeypatch.setattr(mixed, "ready", lambda: how == "module")
    s = run(f"ET,1,{kind}\n{STEEL}RECTNG,1,3,0,1\nESIZE,.5\nAMESH,ALL\nNSEL,S,LOC,X,1\nD,ALL,UX,0\nNSEL,S,LOC,Y,0\nD,ALL,UY,0\n"
            "TREF,20\nTUNIF,120" + SOLVE)
    close(u(s, [3, 1, 0], 1), uy, 1e-9)
    assert result(s).problem.mixed == (how == "module")
    np.testing.assert_allclose(result(s).stress[:, [0, 1, 3]], 0, atol=1)


@needs_elmer
def test_held_solids_are_compressed(run):
    s = run("ET,1,PLANE42,,,2\n" + STEEL + "RECTNG,0,1,0,1\nESIZE,.5\nAMESH,ALL\nD,ALL,ALL\nBF,ALL,TEMP,100" + SOLVE)
    np.testing.assert_allclose(result(s).stress[:, :3], -2e11 * 1e-3 / 0.4, rtol=1e-9)


@needs_module
def test_a_bar_bends_with_the_temperature_over_its_height(run):
    s = run("ET,1,PLANE42\n" + STEEL + "RECTNG,0,10,-.5,.5\nLESIZE,ALL,1\nAMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,UX,0\nNSEL,R,LOC,Y,-.5\nD,ALL,UY,0\n"
            "ALLSEL\n*GET,NM,NODE,,NUM,MAX\n*DO,I,1,NM\nBF,I,TEMP,100*NY(I)\n*ENDDO" + SOLVE)
    close(u(s, [10, -0.5, 0], 1), -0.05, 1e-6)
    np.testing.assert_allclose(result(s).stress, 0, atol=5)


@needs_module
@pytest.mark.parametrize("kind", ["SHELL63", "SHELL181", "SHELL281"])
def test_shells_warm_on_one_side(run, kind):
    h = "R,1,.1" if kind == "SHELL63" else "SECTYPE,1,SHELL\nSECDATA,.1"
    base = f"ET,1,{kind}\n{h}\n{STEEL}RECTNG,0,1,0,.2\nESIZE,.1\nAMESH,ALL\n"
    s = run(base + "NSEL,S,LOC,X,0\nD,ALL,UX,0\nD,ALL,ROTY,0\nNSEL,R,LOC,Y,.1\nD,ALL,UZ,0\nD,ALL,ROTX,0\nD,ALL,UY,0\nALLSEL\n"
            "BFE,ALL,TEMP,1,-10,30" + SOLVE)
    close(u(s, [1, 0.1, 0], 0), 1e-4)
    close(u(s, [1, 0.1, 0], 2), -1e-5 * 40 / 0.1 / 2)
    s = run(base + "D,ALL,ALL\nBFE,ALL,TEMP,1,0,100" + SOLVE)
    np.testing.assert_allclose(result(s).stress["TOP"][:, :2], -2e11 * 1e-3 / 0.7, rtol=1e-9)
    np.testing.assert_allclose(result(s).stress["BOT"][:, :2], 0, atol=1)


@needs_module
def test_stiffness_and_expansion_over_temperature(run):
    brick = ("ET,1,SOLID185\nN,1,0,0,0\nN,2,1,0,0\nN,3,1,1,0\nN,4,0,1,0\nNGEN,3,10,1,4,1,0,0,1\nE,1,2,3,4,11,12,13,14\nE,11,12,13,14,21,22,23,24\n"
             "D,1,ALL,0\nD,2,UY,0\nD,2,UZ,0\nD,3,UZ,0\nD,4,UZ,0\nMPTEMP,1,0,100\nMPDATA,EX,1,1,2E11,1E11\nMP,PRXY,1,0\n")
    s = run(brick + "TUNIF,50\nNSEL,S,LOC,Z,2\nF,ALL,FZ,1E6" + SOLVE)
    close(u(s, [1, 1, 2], 2), 4e6 * 2 / 1.5e11)
    s = run(brick + "MPDATA,ALPX,1,1,1E-5,2E-5\nBFE,ALL,TEMP,1,100" + SOLVE)
    close(u(s, [1, 1, 2], 2), 4e-3)


@needs_module
def test_orthotropic_plane_stress(run):
    s = run("ET,1,PLANE182\nMP,EX,1,2E11\nMP,EY,1,1E10\nMP,PRXY,1,.3\nMP,GXY,1,5E9\nRECTNG,0,1,0,1\nESIZE,.5\nAMESH,ALL\nNSEL,S,LOC,Y,0\n"
            "D,ALL,UY,0\nNSEL,S,LOC,X,0\nD,ALL,UX,0\nNSEL,S,LOC,X,1\nSF,ALL,PRES,-1E6" + SOLVE)
    close(u(s, [1, 1, 0], 0), 5e-6)
    close(u(s, [1, 1, 0], 1), -1.5e-6)


@needs_elmer
def test_heat_and_then_stress(run):
    s = run("ET,1,PLANE77\nMP,KXX,1,50\n" + STEEL + "RECTNG,0,1,0,.1\nESIZE,.05\nAMESH,ALL\nNSEL,S,LOC,X,1\nD,ALL,TEMP,100\nNSEL,S,LOC,X,0\n"
            "D,ALL,TEMP,0\nALLSEL\n/FILNAME,HOT\n/SOLU\nSOLVE\nFINISH\n/PREP7\nETCHG,TTS\nDDELE,ALL,ALL\nMP,PRXY,1,0\nNSEL,S,LOC,X,0\n"
            "NSEL,A,LOC,X,1\nD,ALL,UX,0\nNSEL,S,LOC,Y,0\nD,ALL,UY,0\nALLSEL\nLDREAD,TEMP,LAST,,,,HOT,RTH\n/SOLU\nANTYPE,STATIC\nSOLVE\n/POST1\n"
            "*GET,SX,NODE,NODE(.5,.05,0),S,X\n")
    close(s.par.vars["SX"], -2e11 * 1e-5 * 50, 1e-6)


def test_heat_and_stress_together_are_refused(run):
    s = run("ET,1,PLANE55\nET,2,PLANE182\n" + HEAT + STEEL + SLAB + "ESEL,S,,,1\nEMODIF,ALL,TYPE,2" + SOLVE, errors=True)
    assert any("cannot be solved together" in str(d.message) for d in s.errors)
