"""APDL analyses beyond static and modal: buckling, harmonic, transient, spectrum and substructure, against exact answers."""
# ruff: noqa: F811
import math

import numpy as np
import pytest

from elmerstudio.core.apdl import mixed, spectrum
from test_apdl_mixed import needs_module
from test_apdl_structural import E, G, MAT, close, run  # noqa: F401

pi = math.pi
K, M, C = 800.0, 2.0, 8.0
W0, Z = 20.0, 0.1
WD = W0 * math.sqrt(1 - Z * Z)
ONE = f"ET,1,COMBIN14\nET,2,MASS21\nKEYOPT,2,3,2\nR,1,{K},{{}}\nR,2,{M}\nN,1\nN,2,1\nE,1,2\nTYPE,2\nREAL,2\nE,2\nD,1,ALL,0\nD,2,UY,0,,,,UZ\n"
SPRING, UNDAMPED = ONE.format(C), ONE.format("")
BUCKLE = ("\n/SOLU\nANTYPE,STATIC\nPSTRES,ON\nSOLVE\nFINISH\n/SOLU\nANTYPE,BUCKLE\nBUCOPT,LANB,{}\nSOLVE\nFINISH\n/POST1\nSET,1,1\n"
          "*GET,F1,MODE,1,FREQ\n")


def beams(b, h, n=20, j=None):
    """BEAM4 along X from node 1 to n + 1, of length 1; h along Y."""
    tors = f"RMORE,,{j}\n" if j else ""
    return (f"ET,1,BEAM4\n{MAT}R,1,{b * h},{b * h**3 / 12},{h * b**3 / 12},{b},{h}\n{tors}N,1\nN,{n + 1},1\nFILL\n"
            + "\n".join(f"E,{i},{i + 1}" for i in range(1, n + 1)) + "\n")


def modal(n, how="LANB"):
    return f"/SOLU\nANTYPE,MODAL\nMODOPT,{how},{n}\nSOLVE\nFINISH\n"


def history(s, node, axis, sol=-1):
    r = s.solutions[sol]
    k = r.problem.ids.index(node)
    return np.array([(r.view(j, "whole") if r.kind == "harmonic" else r.view(j)).u[k, axis] for j in range(r.sets())])


def far(got, want):
    return np.abs(np.asarray(got) - np.asarray(want)).max() / np.abs(want).max()


# --------------------------------------------------------------------------- buckling
@needs_module
def test_column_buckles_both_ways(run):
    b, h = 0.02, 0.03
    s = run(beams(b, h) + "D,1,ALL,0\nF,21,FX,-1" + BUCKLE.format(2))
    want = [pi**2 * E * i / 4 for i in (h * b**3 / 12, b * h**3 / 12)]
    close(s.solutions[-1].freqs, want, 1e-4)
    close(s.par.get("F1"), want[0], 1e-4)
    assert abs(np.abs(s.solutions[-1].view(0).u[:, :3]).max() - 1) < 1e-12


@needs_module
def test_beam_buckles_sideways_under_moment_and_load(run):
    b, h = 0.004, 0.06
    j = b**3 * h / 3
    root = math.sqrt(E * h * b**3 / 12 * G * j)
    s = run(beams(b, h, 40, j) + "D,1,UX,0,,,,UY,UZ,ROTX\nD,41,UY,0,,,,UZ,ROTX\nF,1,MZ,1\nF,41,MZ,-1" + BUCKLE.format(2))
    close(np.array(s.solutions[-1].freqs), np.array([-pi, pi]) * root, 1e-3)
    s = run(beams(b, h, 20, j) + "D,1,ALL,0\nF,21,FY,1" + BUCKLE.format(2))
    close(np.array(s.solutions[-1].freqs), np.array([-4.0126, 4.0126]) * root, 2e-3)


@needs_module
@pytest.mark.parametrize("name,n", [("SHELL181", 12), ("SHELL281", 6)])
def test_square_plate_buckles(run, name, n):
    t = 0.005
    s = run(f"ET,1,{name}\n{MAT}SECTYPE,1,SHELL\nSECDATA,{t}\nBLC4,0,0,1,1\nESIZE,,{n}\nAMESH,ALL\nNSEL,S,EXT\nD,ALL,UZ,0\n"
            "NSEL,S,LOC,X,0\nD,ALL,UX,0\nNSEL,R,LOC,Y,0\nD,ALL,UY,0\nALLSEL\nLSEL,S,LOC,X,1\nSFL,ALL,PRES,1\nALLSEL" + BUCKLE.format(1))
    close(s.solutions[-1].freqs[0], 4 * pi**2 * E * t**3 / 12 / 0.91, 0.015)


@needs_module
def test_solid_column_and_cylinder_buckle(run):
    s = run(f"ET,1,SOLID185\nKEYOPT,1,2,3\n{MAT}BLOCK,0,1,0,.05,0,.06\nLSEL,S,LENGTH,,1\nLESIZE,ALL,,,20\nLSEL,INVE\nLESIZE,ALL,,,2\n"
            "ALLSEL\nVMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,ALL,0\nNSEL,S,LOC,X,1\nSF,ALL,PRES,1\nALLSEL" + BUCKLE.format(1))
    close(s.solutions[-1].freqs[0] * .05 * .06, pi**2 * E * .06 * .05**3 / 48, 0.01)
    s = run(f"ET,1,SHELL208\n{MAT}SECTYPE,1,SHELL\nSECDATA,0.001\nN,1,0.1\nN,81,0.1,0.2\nFILL\n" + "\n".join(f"E,{i},{i + 1}" for i in range(1, 81))
            + "\nD,1,UX,0,,,,UY\nD,81,UX,0\nF,81,FY,-1" + BUCKLE.format(1))
    close(s.solutions[-1].freqs[0], 2 * pi * E * 1e-6 / math.sqrt(3 * 0.91), 0.01)


@needs_module
def test_tension_raises_frequencies(run):
    b, force = 0.01, 5000.0
    i = b**4 / 12
    s = run(beams(b, b) + f"D,1,UX,0,,,,UY,UZ,ROTX\nD,21,UY,0,,,,UZ,ROTX\nF,21,FX,{force}\n/SOLU\nPSTRES,ON\nSOLVE\nFINISH\n/SOLU\nANTYPE,MODAL\n"
            "MODOPT,LANB,4\nPSTRES,ON\nSOLVE\n")
    want = [n * n * pi / 2 * math.sqrt(E * i / 7800 / b**2) * math.sqrt(1 + force / (n * n * pi**2 * E * i)) for n in (1, 1, 2, 2)]
    close(s.solutions[-1].freqs, want, 1e-3)


def test_buckling_needs_a_static_solution(run):
    s = run(beams(.02, .02) + "D,1,ALL,0\n/SOLU\nANTYPE,BUCKLE\nBUCOPT,LANB,1\nSOLVE\n", errors=True)
    assert "PSTRES" in str(s.errors[0].message)


# --------------------------------------------------------------------------- harmonic
@needs_module
def test_harmonic_answers_are_exact(run):
    head, tail = "/SOLU\nANTYPE,HARMIC\nHARFRQ,0,5\nNSUBST,10\nKBC,1\n", "SOLVE\nFINISH\n/POST1\n"
    w = pi * np.arange(1, 11)
    s = run(SPRING + head + "F,2,FX,8,4\n" + tail + "SET,1,5\n*GET,RE,NODE,2,U,X\nSET,1,5,,IMAG\n*GET,IM,NODE,2,U,X\nSET,1,5,,AMPL\n*GET,AM,NODE,2,U,X\n")
    want = (8 + 4j) / (K - M * w**2 + 1j * w * C)
    assert far(history(s, 2, 0), want) < 1e-12
    close([s.par.get("RE"), s.par.get("IM"), s.par.get("AM")], [want[4].real, want[4].imag, abs(want[4])], 1e-12)
    v = s.solutions[-1].view(4, "whole")
    assert abs(v.reaction[0, 0] + (K + 1j * w[4] * C) * want[4]) < 1e-9
    s = run(SPRING + head + "D,1,UX,0.01,0.02\n" + tail)
    assert far(history(s, 2, 0), (.01 + .02j) * (K + 1j * w * C) / (K - M * w**2 + 1j * w * C)) < 1e-12
    s = run(UNDAMPED + head + "F,2,FX,8\nDMPRAT,0.03\nDMPSTR,0.02\nALPHAD,0.5\nBETAD,0.001\n" + tail)
    assert far(history(s, 2, 0), 8 / (K * (1 + .08j + 1j * w * .001) - M * w**2 + 1j * w * .5 * M)) < 1e-12
    s = run(SPRING + "*DIM,FF,TABLE,2,1,1,FREQ\nFF(1,0)=0,5\nFF(1,1)=1,11\n" + head + "F,2,FX,%FF%\n" + tail)
    assert far(history(s, 2, 0), (1 + w / pi) / (K - M * w**2 + 1j * w * C)) < 1e-12


@needs_module
def test_material_damping(run):
    bar = f"ET,1,LINK1\n{MAT}MP,BETD,1,1E-5\nMP,ALPD,1,3\nMP,DMPR,1,0.02\nMP,DMPS,1,0.01\nR,1,1E-4\nN,1\nN,2,1\nE,1,2\nD,1,ALL,0\nD,2,UY,0\nF,2,FX,1\n"
    s = run(bar + "/SOLU\nANTYPE,HARMIC\nHARFRQ,300\nSOLVE\n")
    k, m, w = E * 1e-4, 7800 * 1e-4 / 3, 600 * pi
    close(history(s, 2, 0)[0], 1 / (k * (1 + 1j * (w * 1e-5 + 0.05)) + m * (3j * w - w * w)), 1e-10)


# --------------------------------------------------------------------------- transient
def step(t):
    return 0.01 * (1 - np.exp(-Z * W0 * t) * (np.cos(WD * t) + Z * W0 / WD * np.sin(WD * t)))


def ramp(t):
    return 0.02 * (t - 2 * Z / W0 + np.exp(-Z * W0 * t) * (2 * Z / W0 * np.cos(WD * t) + (2 * Z * Z - 1) / WD * np.sin(WD * t)))


def steps(n, t, kbc, more=""):
    return f"/SOLU\nANTYPE,TRANS\nOUTRES,ALL,ALL\nTIME,{t}\nNSUBST,{n}\nKBC,{kbc}\n{more}SOLVE\n"


@needs_module
def test_transient_load_steps(run):
    s = run(SPRING + "F,2,FX,8\n" + steps(400, 0.5, 0) + "F,2,FX,0\nKBC,1\nTIME,1\nSOLVE\nFINISH\n/POST1\nSET,1,LAST\n*GET,V1,NODE,2,V,X\n")
    t = np.array(s.solutions[-2].labels)
    assert far(history(s, 2, 0, -2), ramp(t)) < 1e-4
    close(s.par.get("V1"), 0.02 * (1 - math.exp(-1) * (math.cos(WD / 2) + Z * W0 / WD * math.sin(WD / 2))), 2e-3)
    t = np.array(s.solutions[-1].labels)
    assert far(history(s, 2, 0), ramp(t) - ramp(t - 0.5) - step(t - 0.5)) < 1.3e-2             # the jump takes one time step
    assert s.solutions[-1].view(399).imbalance < 1e-10


@needs_module
def test_transient_start_and_moving_support(run):
    s = run(SPRING + steps(1600, 1, 1, "IC,2,UX,0.01,0.05\n"))
    t = np.array(s.solutions[-1].labels)
    assert far(history(s, 2, 0), np.exp(-Z * W0 * t) * (0.01 * np.cos(WD * t) + (0.05 + Z * W0 * .01) / WD * np.sin(WD * t))) < 6e-3
    table = "*DIM,BASE,TABLE,201,1,1,TIME\n*DO,I,0,200\nBASE(I+1,0)=I/200\nBASE(I+1,1)=0.01*SIN(10*I/200)\n*ENDDO\n"
    s = run(SPRING + table + "D,1,UX,%BASE%\n" + steps(800, 1, 1))
    t = np.array(s.solutions[-1].labels)
    h = .01 * (K + 1j * 10 * C) / (K - M * 100 + 1j * 10 * C)
    x0, v0 = h.imag, (10j * h).imag
    want = (h * np.exp(10j * t)).imag + np.exp(-Z * W0 * t) * (-x0 * np.cos(WD * t) + (-v0 - Z * W0 * x0) / WD * np.sin(WD * t))
    assert far(history(s, 2, 0), want) < 1e-3


@needs_module
def test_transient_after_a_static_step_and_hht(run):
    s = run(SPRING + "F,2,FX,8\n/SOLU\nANTYPE,TRANS\nTIMINT,OFF\nTIME,1E-6\nNSUBST,2\nKBC,1\nSOLVE\nTIMINT,ON\nF,2,FX,0\nOUTRES,ALL,ALL\nTIME,1\n"
            "NSUBST,1600\nSOLVE\n")
    assert far(history(s, 2, 0), .01 - step(np.array(s.solutions[-1].labels))) < 6e-3
    s = run(SPRING + "F,2,FX,8\n" + steps(1600, 1, 1, "TRNOPT,FULL,,,,,HHT\nTINTP,0.1\n"))
    assert far(history(s, 2, 0), step(np.array(s.solutions[-1].labels))) < 4e-3


# --------------------------------------------------------------------------- modes
@needs_module
def test_damped_modes(run):
    s = run("ET,1,COMBIN14\nET,2,MASS21\nKEYOPT,2,3,2\nR,1,800,8\nR,2,2\nR,3,500,30\nN,1\nN,2,1\nN,3,2\nE,1,2\nREAL,3\nE,2,3\nTYPE,2\nREAL,2\nE,2\n"
            "E,3\nD,1,ALL,0\nD,ALL,UY,0,,,,UZ\n" + modal(2, "QRDAMP") + "/POST1\n*GET,ST,MODE,1,STAB\n")
    k, c, o = np.array([[1300, -500], [-500, 500.]]), np.array([[38, -30], [-30, 30.]]), np.zeros((2, 2))
    lam = np.linalg.eigvals(np.block([[o, np.eye(2)], [-k / 2, -c / 2]]))
    want = np.array(sorted(lam[lam.imag > 0], key=abs)) / 2 / pi
    r = s.solutions[-1]
    close(np.array(r.stability) + 1j * np.array(r.freqs), want, 1e-10)
    close(s.par.get("ST"), want[0].real, 1e-10)


@needs_module
def test_lumped_mass(run):
    s = run(f"ET,1,LINK1\n{MAT}R,1,1E-4\nN,1\nN,2,1\nE,1,2\nD,1,ALL,0\nD,2,UY,0\n/SOLU\nLUMPM,ON\n" + modal(1))
    close(s.solutions[-1].freqs[0], math.sqrt(2 * E / 7800) / 2 / pi, 1e-6)


@needs_module
def test_mode_superposition_agrees_with_the_full_method(run):
    model = beams(.02, .02) + "D,1,ALL,0\nD,ALL,UZ,0\nD,ALL,ROTX,0\nD,ALL,ROTY,0\n" + modal(12)
    har = "/SOLU\nANTYPE,HARMIC\nHROPT,{}\nHARFRQ,0,100\nNSUBST,5\nKBC,1\nF,21,FY,10,3\nALPHAD,2\nBETAD,1E-5\nSOLVE\nFINISH\n"
    s = run(model + har.format("MSUP") + har.format("FULL"))
    assert far(history(s, 21, 1, -2), history(s, 21, 1)) < 1e-4
    tr = "/SOLU\nANTYPE,TRANS\nTRNOPT,{}\nALPHAD,2\nBETAD,1E-5\nDELTIM,2E-4\nOUTRES,ALL,10\n"
    load = "F,21,FY,10\nTIME,0.02\nKBC,0\nSOLVE\nF,21,FY,0\nTIME,0.05\nKBC,1\nSOLVE\nFINISH\n"
    s = run(model + tr.format("MSUP") + "TIME,0\nSOLVE\n" + load + tr.format("FULL") + load)
    for a, b in ((-4, -2), (-3, -1)):
        assert far(history(s, 21, 1, a), history(s, 21, 1, b)) < 1e-3


@needs_module
def test_pressure_of_the_modal_analysis_through_lvscale(run):
    har = "/SOLU\nANTYPE,HARMIC\nHROPT,{}\nHARFRQ,0,60\nNSUBST,2\nKBC,1\n{}SOLVE\nFINISH\n"
    s = run(f"ET,1,PLANE183\nKEYOPT,1,3,0\n{MAT}RECT,0,1,0,.1\nESIZE,.05\nAMESH,ALL\nDL,4,1,ALL,0\nSFL,3,PRES,1E5\n" + modal(20)
            + har.format("MSUP", "LVSCALE,1\nSFLDEL,ALL,ALL\nSFEDELE,ALL,ALL,ALL\n") + har.format("FULL", "SFL,3,PRES,1E5\n"))
    n = next(i for i, v in s.db.nodes.items() if abs(v.xyz[0] - 1) + abs(v.xyz[1] - .1) < 1e-9)
    assert far(history(s, n, 1, -2), history(s, n, 1)) < 1e-4


# --------------------------------------------------------------------------- spectra
@needs_module
def test_response_spectrum_of_a_beam(run):
    b = 0.02
    a, i = b * b, b**4 / 12
    s = run(beams(b, b) + "D,1,UX,0,,,,UY\nD,21,UY,0\nD,ALL,UZ,0\nD,ALL,ROTX,0\nD,ALL,ROTY,0\n" + modal(3) + "/SOLU\nANTYPE,SPECTR\nSPOPT,SPRS\nSED,0,1,0\n"
            "SVTYP,2\nFREQ,.1,10000\nSV,,9.81,9.81\nSRSS\nSOLVE\nFINISH\n/POST1\n/INPUT,,MCOM\n*GET,UM,NODE,11,U,Y\n*GET,PF,MODE,1,PFACT\n"
            "*GET,EF,MODE,1,EFFM,,DIREC,Y\n")
    w = [(n * pi)**2 * math.sqrt(E * i / 7800 / a) for n in (1, 3)]
    um = [4 / pi / n * 9.81 / x**2 for n, x in zip((1, 3), w)]
    close(s.par.get("UM"), math.hypot(*um), 1e-4)
    close(abs(s.par.get("PF")), math.sqrt(8 * 7800 * a) / pi, 1e-3)
    close(s.par.get("EF"), 8 * 7800 * a / pi**2, 1e-3)
    moment = s.solutions[-1].view(3).table[10]["SMISC"][12]
    close(moment, math.hypot(*(E * i * (n * pi)**2 * x for n, x in zip((1, 3), um))), 5e-3)


TWO = ("ET,1,COMBIN14\nET,2,MASS21\nKEYOPT,2,3,2\nR,1,800\nR,2,2\nR,3,20\nN,1\nN,2,1\nN,3,2\nN,4,3\nE,1,2\nE,3,4\nREAL,3\nE,2,3\nTYPE,2\nREAL,2\nE,2\n"
       "E,3\nD,1,ALL,0\nD,4,ALL,0\nD,ALL,UY,0,,,,UZ\nF,2,FX,1\n")


@needs_module
def test_rules_that_combine_close_modes(run):
    z, w = 0.05, np.sqrt([400.0, 420.0])
    a, b = 0.25 * 7 / w**2
    q = w[1] / w[0]
    cqc = 8 * z * z * (1 + q) * q**1.5 / ((1 - q * q)**2 + 4 * z * z * q * (1 + q)**2)
    zz, wd = z + 0.2 / w, w * math.sqrt(1 - z * z)
    ds = 1 / (1 + ((wd[0] - wd[1]) / (zz @ w))**2)
    want = {"SRSS": 0.0, "CQC": -cqc, "GRP": 1.0, "DSUM,,,10": ds, "ROSE,,,10": -ds, "NRLSUM": 1.0}
    text = TWO + modal(2) + "".join(f"/SOLU\nANTYPE,SPECTR\nSPOPT,SPRS\nSVTYP,1\nFREQ\nFREQ,.1,100\nSV,,7,7\nDMPRAT,{z}\n{how}\nSOLVE\nFINISH\n" for how in want)
    s = run(text)
    for r, x in zip(s.solutions[1:], want.values()):
        close(r.view(2).u[2, 0], math.sqrt(a * a + b * b + 2 * x * a * b), 1e-6)


def test_spectrum_between_its_points():
    class S:
        class db:
            an = {"sv": {"freq": [1.0, 10.0], "curves": {0.08: [1.0, 10.0], 0.02: [2.0, 20.0]}}}
    close(spectrum.value(S, 3.0, 0.04), 6 / math.sqrt(2), 1e-12)
    close([spectrum.value(S, 0.1, 0.001), spectrum.value(S, 99.0, 0.5)], [2.0, 10.0], 1e-12)


@needs_module
def test_random_vibration_of_one_mass(run):
    z, psd, w3 = 0.03, 0.5, W0**3
    text = (UNDAMPED + modal(1) + "/SOLU\nANTYPE,SPECTR\nSPOPT,PSD\nPSDUNIT,1,{}\nPSDFRQ,1,,1E-3,1E4\nPSDVAL,1,.5,.5\nDMPRAT,.03\n{}PSDRES,ACEL,ABS\n"
            "PSDRES,VELO,REL\nPSDCOM\nSOLVE\nFINISH\n/POST1\nSET,3,1\n*GET,S3,NODE,2,U,X\nSET,5,1\n*GET,S5,NODE,2,U,X\n")
    s = run(text.format("ACEL", "D,1,UX,1\nPFACT,1,BASE\n"))
    sd = math.sqrt(psd / 8 / z / w3)
    close([s.par.get("S3"), s.par.get("S5")], [sd, math.sqrt(psd * W0 * (1 + 4 * z * z) / 8 / z)], 1e-4)
    close(s.solutions[-2].view(0).u[1, 0], sd * W0, 1e-4)
    close(s.solutions[-3].view(0).reaction[0, 0], K * sd, 1e-4)
    s = run(text.format("ACCG,9.81", "SED,1\nPFACT,1,BASE\n"))
    close(s.par.get("S3"), 9.81 * sd, 1e-4)
    s = run(text.format("FORC", "F,2,FX,3\nPFACT,1,NODE\n"))
    close(s.par.get("S3"), 3 / M * sd, 1e-4)


# --------------------------------------------------------------------------- substructures
def half(x0, x1, n):
    return (f"ET,1,PLANE183\nKEYOPT,1,3,0\n{MAT}RECT,{x0},{x1},0,.1\nLESIZE,1,,,{n}\nLESIZE,3,,,{n}\nLESIZE,2,,,2\nLESIZE,4,,,2\nAMESH,ALL\n")


CONDENSE = ("/FILNAME,HALF\n" + half(0, .5, 10) + "DL,4,1,ALL,0\nSFL,3,PRES,1E5\nFINISH\n/SOLU\nANTYPE,SUBSTR\nSEOPT,LEFT,2\nNSEL,S,LOC,X,.5\nM,ALL,ALL\n"
            "ALLSEL\nSOLVE\nFINISH\n")
USE = ("/CLEAR\n/FILNAME,USE\n/PREP7\nET,2,MATRIX50\nNUMSTR,NODE,1000\n" + half(.5, 1, 10) + "TYPE,2\nSE,LEFT\nNSEL,S,LOC,X,.5\nNUMMRG,NODE\nALLSEL\n"
       "FINISH\n")
TIP = "NSEL,S,LOC,X,1\nNSEL,R,LOC,Y,.05\nF,ALL,FY,-1000\nALLSEL\n"


def nearest(r, x, y):
    return int(np.argmin(np.abs(r.problem.xyz[:, 0] - x) + np.abs(r.problem.xyz[:, 1] - y)))


@needs_module
def test_superelement_is_exact_in_a_static_analysis(run):
    s = run(CONDENSE + USE + "/SOLU\n" + TIP + "ESEL,S,TYPE,,2\nSFE,ALL,1,SELV,,2\nALLSEL\nSOLVE\nFINISH\n/CLEAR\n/PREP7\n"
            + CONDENSE.replace("SOLVE\n", "EXPASS,ON\nSEEXP,LEFT,USE\nSOLVE\n") + "/CLEAR\n/PREP7\n" + half(0, 1, 20)
            + "DL,4,1,ALL,0\n/SOLU\n" + TIP + "NSEL,S,LOC,X,0,.5\nNSEL,R,LOC,Y,.1\nSF,ALL,PRES,2E5\nALLSEL\nSOLVE\n")
    used, inside, whole = s.solutions[-3:]
    close(used.u[nearest(used, 1, 0), 1], whole.u[nearest(whole, 1, 0), 1], 1e-9)
    e = inside.view(0)
    close(e.u[nearest(inside, .25, .05), 1], whole.u[nearest(whole, .25, .05), 1], 1e-9)
    close(e.stress[nearest(inside, .05, .1), 0], whole.stress[nearest(whole, .05, .1), 0], 1e-9)
    close(e.reaction[nearest(inside, 0, .05), 1], whole.reaction[nearest(whole, 0, .05), 1], 1e-8)


@needs_module
def test_superelement_with_mass(run):
    gen = CONDENSE.replace("M,ALL,ALL\n", "M,ALL,ALL\nNSEL,S,LOC,Y,.05\nM,ALL,UY\nNSEL,S,LOC,X,0\nMDELE,ALL,ALL\n")
    s = run(gen + USE + modal(2) + "/CLEAR\n/PREP7\n" + half(0, 1, 20) + "DL,4,1,ALL,0\n" + modal(2))
    a, b = np.array(s.solutions[-2].freqs), np.array(s.solutions[-1].freqs)
    assert np.all(a >= b * (1 - 1e-9)) and far(a, b) < 1e-3                                   # condensing a mass can only stiffen


@needs_module
def test_mirrored_and_shifted_superelement(run):
    def arch(n):
        return ("ET,1,BEAM3\nMP,EX,1,2E11\nMP,PRXY,1,0.3\nR,1,1E-4,1E-8,.01\nN,1\nN,6,.5,.1\nFILL\n" + ("N,11,1\nFILL,6,11\n" if n > 5 else "")
                + "\n".join(f"E,{i},{i + 1}" for i in range(1, n + 1)) + "\nD,1,UX,0,,,,UY\n" + ("D,11,UX,0,,,,UY\n" if n > 5 else ""))
    s = run(arch(5) + "/SOLU\nANTYPE,SUBSTR\nSEOPT,A,1\nM,6,ALL\nSFBEAM,ALL,1,PRES,100\nSOLVE\nFINISH\n/PREP7\nSESYMM,A,X,100,B\nSETRAN,B,,0,C,,,1\n"
            "/CLEAR\n/PREP7\nET,1,MATRIX50\nSE,A\nSE,C\nCPINTF,ALL\n/SOLU\nSFE,ALL,1,SELV,,1\nSOLVE\nFINISH\n/CLEAR\n/PREP7\n" + arch(10)
            + "/SOLU\nSFBEAM,ALL,1,PRES,100\nSOLVE\n")
    a, b = s.solutions[-2:]
    np.testing.assert_allclose(a.u[0, [0, 1, 5]], b.u[5, [0, 1, 5]], atol=1e-9 * abs(b.u[5, 1]))


@needs_module
def test_free_superelements_and_held_masters_are_refused(run):
    text = ("ET,1,BEAM3\nMP,EX,1,2E11\nR,1,1E-4,1E-8,.01\nN,1\nN,2,1\nE,1,2\nD,1,UX,0,,,,UY\nF,2,FY,1\n/SOLU\nANTYPE,SUBSTR\nSEOPT,P,1\nM,{},ALL\nSOLVE\n")
    s = run(text.format(1), errors=True)
    assert "master" in str(s.errors[0].message)
    s = run(text.format(2) + "FINISH\n/CLEAR\n/PREP7\nET,1,MATRIX50\nSE,P\n/SOLU\nSFE,ALL,1,SELV,,1\nSOLVE\n", errors=True)
    assert "move freely" in str(s.errors[0].message)


# --------------------------------------------------------------------------- bookkeeping
def test_lumping_keeps_the_mass():
    rng = np.random.default_rng(1)
    n = rng.random((4, 4))
    m = np.kron(n @ n.T, np.eye(3))[None]
    b = mixed.Block(np.arange(0, 24).reshape(4, 6)[:, :3].reshape(1, -1), m, m)
    d = mixed._lump(b)[0]
    assert np.count_nonzero(d - np.diag(np.diag(d))) == 0
    close([d[k::3, k::3].sum() for k in range(3)], [(n @ n.T).sum()] * 3, 1e-12)


@needs_module
def test_result_sets_belong_to_the_last_analysis(run):
    s = run(UNDAMPED + "F,2,FX,8\n/SOLU\nANTYPE,STATIC\nSOLVE\nF,2,FX,16\nSOLVE\nFINISH\n/POST1\n*GET,N1,ACTIVE,0,SET,NSET\nFINISH\n" + modal(1)
            + "/POST1\n*GET,N2,ACTIVE,0,SET,NSET\nSET,1,1\n*GET,F1,MODE,1,FREQ\n")
    assert (s.par.get("N1"), s.par.get("N2")) == (2.0, 1.0)
    close(s.par.get("F1"), W0 / 2 / pi, 1e-9)


@needs_module
def test_random_stresses_of_a_plate(run):
    t, w1 = 0.01, 1.8751**2 / 0.25 * math.sqrt(E * 1e-4 / 12 / 7800)
    s = run(f"ET,1,SHELL281\n{MAT.replace('0.3', '0')}SECTYPE,1,SHELL\nSECDATA,{t}\nNUMSTR,NODE,500\nBLC4,0,0,.5,.1\nESIZE,.05\nAMESH,ALL\nDL,4,1,ALL,0\n"
            + modal(4) + "/SOLU\nANTYPE,SPECTR\nSPOPT,PSD\nPSDUNIT,1,ACCG,9.81\nPSDFRQ,1,,1,2000\nPSDVAL,1,.01,.01\nSED,,,1\nPFACT,1,BASE\nDMPRAT,.02\n"
            "PSDCOM\nSOLVE\nFINISH\n/POST1\nSET,3,1\n*GET,PU,NODE,NODE(.5,0,0),U,Z\n*GET,PE,NODE,NODE(0,0,0),S,EQV\n*GET,PX,NODE,NODE(0,0,0),S,X\n"
            "ETABLE,SX,S,X\nETABLE,SQ,S,EQV\n", errors=True)
    assert min(s.db.nodes) == 500
    pu = 1.566 * 9.81 * math.sqrt(0.01 / 8 / 0.02 / w1**3)
    close(s.par.get("PU"), pu, 0.01)
    close([s.par.get("PE"), s.par.get("PX")], [E * t / 2 * pu * 1.8751**2 / 0.25] * 2, 0.05)
    assert [str(d.message) for d in s.errors] and all("random vibration" in str(d.message) for d in s.errors)
