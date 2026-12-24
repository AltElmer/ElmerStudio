"""APDL beams, links, springs, shells and the bending of PLANE42 and SOLID45, against exact solutions."""
import math

import numpy as np
import pytest

from elmerstudio.core.apdl import Session, section
from elmerstudio.core.elmer import find_elmer

pi = math.pi
needs_elmer = pytest.mark.skipif(find_elmer() is None, reason="Elmer not installed")
MAT = "MP,EX,1,2E11\nMP,PRXY,1,0.3\nMP,DENS,1,7800\n"
E, G = 2e11, 2e11 / 2.6
SOLVE = "\n/SOLU\nSOLVE\nFINISH\n/POST1\n"


@pytest.fixture
def run(tmp_path):
    made = []

    def go(text, errors=False):
        out = []
        s = Session(str(tmp_path / f"run{len(made)}"), str(tmp_path), out.append)
        made.append(s)
        s.run_text("/PREP7\n" + text, "t.inp")
        s.printed = "\n".join(out)
        if not errors:
            assert not s.errors, [str(d.message) for d in s.errors]
        return s
    yield go
    for s in made:
        s.db.close()


def u(s, node, axis):
    r = s.solutions[-1]
    return r.u[r.problem.ids.index(node), axis]


def react(s, node, axis):
    r = s.solutions[-1]
    return r.reaction[r.problem.ids.index(node), axis]


def at(s, *x):
    r = s.solutions[-1]
    p = r.problem.xyz[:len(r.problem.ids)]
    k = int(np.argmin(np.linalg.norm(p - np.array(x, float), axis=1)))
    assert np.linalg.norm(p[k] - x) < 1e-6
    return k


def close(a, b, tol=1e-6):
    assert a == pytest.approx(b, rel=tol)


# --------------------------------------------------------------------------- sections
def beam(sub, *v):
    return section.of({"type": "BEAM", "sub": sub, "data": [list(v)]})


def test_section_properties():
    r = beam("RECT", 1, 2)
    close(r.Iy, 8 / 12)
    close(r.Iz, 2 / 12)
    close(r.J, 0.457366, 5e-4)                                         # the series of Saint-Venant
    close(r.ky, 5 / 6, 1e-3)
    t = 0.01
    c = beam("CHAN", 0.1, 0.1, 0.2, t, t, t)
    b, h = 0.1 - t / 2, 0.2 - t
    close(c.cy + c.sy, t / 2 - 3 * b * b / (6 * b + h), 0.02)          # the shear centre of a thin channel, from its web
    assert c.offset and not beam("I", .1, .1, .2, .01, .01, .006).offset
    close(beam("QUAD", 0, 0, 1, 0, 0, 1, 0, 1).Iyz, -1 / 72)
    ell = beam("L", 0.1, 0.1, 0.01, 0.01)
    p = ell.turned(ell.principal_angle())
    assert abs(p.Iyz) < 1e-12 * p.Iz
    close(p.Iy + p.Iz, ell.Iy + ell.Iz)
    close(beam("CTUBE", 0.04, 0.05).J, pi / 2 * (0.05 ** 4 - 0.04 ** 4))


# --------------------------------------------------------------------------- PLANE42 and SOLID45
def strip(name, solid, collapsed, key=""):
    t = f"ET,1,{name}\n{key}\nMP,EX,1,2E11\nMP,PRXY,1,0\nN,1\nN,11,10\nFILL\nNGEN,2,100,ALL,,,,1\n"
    if solid:
        t += "NGEN,2,1000,ALL,,,,,1\n"
        t += ("E,1,2,102,102,1001,1002,1102,1102\nE,1,102,101,101,1001,1102,1101,1101\nEGEN,10,1,1,2\nEMID\n" if collapsed else
              "E,1,2,102,101,1001,1002,1102,1101\nEGEN,10,1,1\nEMID\n")
    else:
        t += "E,1,2,102,102\nE,1,102,101,101\nEGEN,10,1,1,2\n" if collapsed else "E,1,2,102,101\nEGEN,10,1,1\n"
    t += "NSEL,S,LOC,X,0\nD,ALL,UX,0\nNSEL,R,LOC,Y,0\nD,ALL,UY,0\nALLSEL\n" + ("D,ALL,UZ,0\n" if solid else "")
    return t + "NSEL,S,LOC,X,10\nSFGRAD,PRES,0,Y,0.5,2E6\nSF,ALL,PRES,0\nALLSEL" + SOLVE


@needs_elmer
@pytest.mark.parametrize("name,solid,collapsed", [("PLANE42", 0, 0), ("PLANE42", 0, 1), ("SOLID45", 1, 0), ("SOLID45", 1, 1),
                                                  ("SOLID186", 1, 1)])
def test_extra_shapes_bend_exactly(run, name, solid, collapsed):
    s = run(strip(name, solid, collapsed))
    r = s.solutions[-1]
    close(np.mean([u(s, 11, 1), u(s, 111, 1)]), 2e6 * 100 / 2 / E)     # curvature 2e6 / E
    close(r.stress[r.problem.ids.index(106), 0], -1e6)
    assert max(r.problem.ids) < 2000 or name == "SOLID186"             # the added nodes stay out of sight


@needs_elmer
def test_extra_shapes_can_be_switched_off(run):
    s = run(strip("PLANE42", 0, 0, "KEYOPT,1,2,1"))
    assert u(s, 11, 1) == pytest.approx(5e-4 / 1.5, rel=1e-6)          # the locked linear element: 1 + (a/b)^2/2 too stiff


# --------------------------------------------------------------------------- beams
B3 = "ET,1,BEAM3\nR,1,0.01,1E-6,0.1,1.2\n" + MAT


@needs_elmer
def test_beam3_in_one_element(run):
    s = run(B3 + "N,1\nN,2,2\nE,1,2\nD,1,ALL\nF,2,FY,-1000\nF,2,MZ,500\nF,2,FX,1E4" + SOLVE + "ETABLE,S,NMISC,1\n*GET,SM,ELEM,1,ETAB,S")
    close(u(s, 2, 1), -1000 * 8 / (3 * E * 1e-6) + 500 * 4 / (2 * E * 1e-6) - 2000 * 1.2 / (G * .01))
    close(react(s, 1, 5), 1500)
    close(s.db.etable["S"][1][1], 1e4 / .01 + 1500 * .05 / 1e-6)


@needs_elmer
def test_beam3_varying_load_between_supports(run):
    s = run(B3.replace(",1.2", "") + "N,1\nN,3,2\nFILL\nE,1,2\nE,2,3\nD,1,ALL\nD,3,ALL\nSFBEAM,1,1,PRES,0,1000\nSFBEAM,2,1,PRES,1000,2000" + SOLVE)
    for node, axis, want in ((1, 1, 600), (3, 1, 1400), (1, 5, 2000 * 4 / 30), (3, 5, -400)):
        close(react(s, node, axis), want)


@needs_elmer
def test_beam4_in_space(run):
    """Two different planes, an inclined axis, the angle THETA and torsion, in one element."""
    s = run("ET,1,BEAM4\nR,1,0.01,2E-6,5E-6,0.2,0.1,30\nRMORE,,3E-6,1.2,1.2\n" + MAT + "N,1\nN,2,1,2,2\nE,1,2\nD,1,ALL\n"
            "F,2,FX,1000\nF,2,FY,200\nF,2,FZ,-500\nF,2,MX,300\nF,2,MY,-100" + SOLVE)
    r = s.solutions[-1]
    R, L = r.problem.members[0].R, 3.0
    f, m, d, t = R @ [1000, 200, -500], R @ [300, -100, 0], R @ r.u[1, :3], R @ r.u[1, 3:]
    assert R[1] @ [0, 0, 1] == pytest.approx(math.sin(pi / 6) * np.hypot(R[0][0], R[0][1]))
    close(d[1], f[1] * L ** 3 / (3 * E * 2e-6) + m[2] * L * L / (2 * E * 2e-6) + f[1] * L * 1.2 / (G * .01))
    close(d[2], f[2] * L ** 3 / (3 * E * 5e-6) - m[1] * L * L / (2 * E * 5e-6) + f[2] * L * 1.2 / (G * .01))
    close(t[0], m[0] * L / (G * 3e-6))


@needs_elmer
@pytest.mark.parametrize("option,part", [(0, 4), (3, 3)])
def test_beam188_shape_functions(run, option, part):
    """One linear element gives P L^3 / 4EI as in APDL; the cubic one is exact."""
    s = run(f"ET,1,BEAM188\nKEYOPT,1,3,{option}\nSECTYPE,1,BEAM,RECT\nSECDATA,0.05,0.1\n" + MAT + "N,1\nN,2,1\nN,9,0,0,5\nE,1,2,9\n"
            "D,1,ALL\nF,2,FZ,-1000\nF,2,FX,1000" + SOLVE + "ETABLE,DIR,SMISC,31\nETABLE,M,SMISC,2\nPRETAB")
    i = .05 * .1 ** 3 / 12
    close(u(s, 2, 2), -1000 / (part * E * i) - 1000 / (5 / 6 * G * .005), 1e-4)
    close(s.db.etable["DIR"][1][1], 2e5)
    close(s.db.etable["M"][1][1], 500 if option == 0 else 1000)


@needs_elmer
def test_portal_meshed_from_lines(run):
    s = run("ET,1,BEAM188\nKEYOPT,1,3,3\nSECTYPE,1,BEAM,RECT\nSECDATA,.05,.1\n" + MAT + "K,1\nK,2,,,3\nK,3,4,,3\nK,4,4\nK,9,2,0,20\nK,8,2,0,1.5\n"
            "L,1,2\nL,2,3\nL,3,4\nLESIZE,ALL,,,4\nLSEL,S,LOC,Z,3\nLATT,1,,1,,9,,1\nLSEL,INVE\nLATT,1,,1,,8,,1\nALLSEL\nLMESH,ALL\n"
            "DK,1,ALL\nDK,4,ALL\nESEL,S,CENT,Z,3\nSFBEAM,ALL,1,PRES,5000\nALLSEL" + SOLVE + "ETABLE,V,VOLU\nSSUM\n*GET,VT,SSUM,,ITEM,V\n"
            "ETABLE,M,SMISC,2\nESEL,S,ETAB,M,1,1E9")
    r = s.solutions[-1]
    assert len(r.problem.ids) == 13
    close(r.reaction[:, 2].sum(), 20000)
    close(abs(r.reaction[at(s, 0, 0, 0), 0]), 5000 * 16 / (4 * 3 * 2.75), 0.02)       # the thrust of a portal with fixed feet
    close(s.db.ssum["V"], 10 * .005)
    assert 0 < len(s.db.sel["ELEM"]) < 12


@pytest.fixture
def no_module(monkeypatch):
    """An Elmer without the module for mixed models, and no compiler."""
    from elmerstudio.core import elmer_modules

    def missing(name, inst):
        raise elmer_modules.ModuleMissing(f"no {name} here")
    monkeypatch.setattr(elmer_modules, "find", missing)


@needs_elmer
def test_twist_of_an_offset_shear_centre_is_not_hidden(run, no_module):
    text = "ET,1,BEAM188\nKEYOPT,1,3,3\nSECTYPE,1,BEAM,CHAN\nSECDATA,.05,.05,.1,.005,.005,.005\n" + MAT + "N,1\nN,2,1\nE,1,2\nD,1,ALL\n"
    run(text + "F,2,FY,100" + SOLVE)                                   # in the plane of symmetry nothing twists
    s = run(text + "F,2,FZ,100" + SOLVE, errors=True)
    assert "shear centre" in s.errors[0].message


@needs_elmer
def test_truss_spring_and_mechanism(run):
    s = run("ET,1,LINK180\nR,1,1E-4\n" + MAT + "N,1,1\nN,2,-.5,.8\nN,3,-.5,-.8\nN,4,0,0,1\nE,1,4\nE,2,4\nE,3,4\n*DO,I,1,3\nD,I,ALL\n*ENDDO\n"
            "F,4,FZ,-1000\nF,4,FX,300" + SOLVE)
    k = np.zeros((3, 3))
    for p in ((1, 0, 0), (-.5, .8, 0), (-.5, -.8, 0)):
        v = np.array([0, 0, 1.]) - p
        k += E * 1e-4 / np.linalg.norm(v) ** 3 * np.outer(v, v)
    assert np.allclose(s.solutions[-1].u[3, :3], np.linalg.solve(k, [300, 0, -1000]), rtol=1e-6)
    # a heated bar against a spring
    s = run("ET,1,LINK1\nR,1,1E-4\n" + MAT + "MP,ALPX,1,1E-5\nET,2,COMBIN14\nR,2,1E7\nN,1\nN,2,1\nN,3,1.5\nE,1,2\nTYPE,2\nREAL,2\nE,2,3\n"
            "D,ALL,ALL\nDDELE,2,UX\nTUNIF,100" + SOLVE)
    close(u(s, 2, 0), 2e7 * 1e-3 / 3e7)
    s = run("ET,1,LINK1\nR,1,1E-4\n" + MAT + "N,1\nN,2,1\nN,3,2\nE,1,2\nE,2,3\nD,1,ALL\nD,3,ALL\nF,2,FY,-10" + SOLVE, errors=True)
    assert "mechanism" in s.errors[0].message


MODAL = "MODOPT,LANB,{}\nANTYPE,MODAL" + SOLVE


@needs_elmer
def test_beam_modes(run):
    """Both of two equal frequencies are found, with one coarse mesh, and a mass on a spring has its one."""
    s = run("ET,1,BEAM188\nKEYOPT,1,3,3\nSECTYPE,1,BEAM,CSOLID\nSECDATA,.02\n" + MAT + "N,1\nN,3,1\nFILL\nE,1,2\nE,2,3\nD,1,ALL\n" + MODAL.format(3))
    f = 3.51602 / 2 / pi * math.sqrt(E * .02 ** 2 / 4 / 7800)
    assert s.solutions[-1].freqs == pytest.approx([f, f, f * 6.26689], rel=5e-3)
    s = run("ET,1,MASS21\nKEYOPT,1,3,4\nR,1,2\nET,2,COMBIN14\nKEYOPT,2,2,1\nR,2,800\nN,1\nN,2\nTYPE,1\nREAL,1\nE,2\nTYPE,2\nREAL,2\nE,1,2\n"
            "D,1,ALL\nD,2,UY\n" + MODAL.format(1))
    assert s.solutions[-1].freqs == pytest.approx([20 / 2 / pi])


# --------------------------------------------------------------------------- shells
def plate(name, n, a, b=None, t=.01, m=None):
    b, m = b or a, m or n
    thick = f"R,1,{t}\n" if name == "SHELL63" else f"SECTYPE,1,SHELL\nSECDATA,{t}\n"
    return (f"ET,1,{name}\n{thick}{MAT}RECTNG,0,{a},0,{b}\nLESIZE,1,,,{n}\nLESIZE,3,,,{n}\nLESIZE,2,,,{m}\nLESIZE,4,,,{m}\nMSHKEY,1\n"
            "AMESH,ALL\n")


@needs_elmer
@pytest.mark.parametrize("name", ["SHELL63", "SHELL181", "SHELL281"])
def test_simply_supported_plate(run, name):
    s = run(plate(name, 4, .5) + "NSEL,S,LOC,X,0\nNSEL,A,LOC,Y,0\nD,ALL,UZ,0\nNSEL,S,LOC,X,.5\nDSYM,SYMM,X\nNSEL,S,LOC,Y,.5\nDSYM,SYMM,Y\n"
            "ALLSEL\nSFA,1,1,PRES,1000" + SOLVE + "SHELL,BOT\nPRNSOL,S,COMP\nPRRSOL,FZ")
    r, k = s.solutions[-1], at(s, .5, .5, 0)
    d = E * .01 ** 3 / 12 / .91
    close(r.u[k, 2], .00406235 * 1000 / d, .015)
    close(r.stress["TOP"][k, 0], .0479 * 1000 * 6 / .01 ** 2, .025)
    close(r.stress["BOT"][k, 0], -r.stress["TOP"][k, 0])
    close(r.reaction[:, 2].sum(), -250)


@needs_elmer
def test_plate_bending_in_its_plane(run):
    """One element over the depth, where a plain flat facet would be far too stiff."""
    s = run(plate("SHELL181", 8, 1, .1, m=1) + "NSEL,S,LOC,X,0\nD,ALL,ALL\nNSEL,S,LOC,X,1\nF,ALL,FY,500\nALLSEL" + SOLVE)
    close(s.solutions[-1].u[at(s, 1, 0, 0), 1], 1000 / (3 * E * .01 * .1 ** 3 / 12) + 1200 / (G * .001), .02)


@needs_elmer
def test_shell_edge_pressure_and_table(run):
    s = run("ET,1,SHELL63\nR,1,.01\n" + MAT + "RECTNG,0,1,0,.2\nESIZE,.1\nAMESH,ALL\nNSEL,S,LOC,X,0\nD,ALL,ALL\nNSEL,S,LOC,X,1\n"
            "SF,ALL,PRES,-2E4\nALLSEL" + SOLVE + "ETABLE,N,SMISC,1\nETABLE,SX,S,X\nSMULT,F,SX,,0.01\nESORT,ETAB,N")
    close(s.solutions[-1].reaction[:, 0].sum(), -4000)
    close(s.db.etable["N"][1][8], 2e4, 2e-3)
    close(s.db.etable["F"][1][8], 2e4, 2e-3)


@needs_elmer
def test_double_modes_of_a_square_plate(run):
    s = run(plate("SHELL181", 8, 1) + "NSEL,S,EXT\nD,ALL,UX,,,,,UY,UZ\nALLSEL\n" + MODAL.format(3))
    f = pi / 2 * math.sqrt(E * .01 ** 3 / 12 / .91 / 78)
    assert s.solutions[-1].freqs == pytest.approx([2 * f, 5 * f, 5 * f], rel=5e-3)


@needs_elmer
def test_axisymmetric_shells(run):
    s = run("ET,1,SHELL209\nSECTYPE,1,SHELL\nSECDATA,.05\n" + MAT + "K,1,1\nK,2,1,1\nL,1,2\nLESIZE,1,,,4\nLMESH,1\nNSEL,S,LOC,Y,0\n"
            "D,ALL,UY,0\nALLSEL\nSFE,ALL,1,PRES,0,1E6" + SOLVE)            # face 1 of an upward meridian is the inside
    r, k = s.solutions[-1], at(s, 1, .5, 0)
    close(r.u[k, 0], 1e6 / (E * .05), 1e-3)
    close(r.stress["MID"][k, 2], 2e7, 1e-3)
    s = run("ET,1,SHELL208\nSECTYPE,1,SHELL\nSECDATA,.05\n" + MAT + "N,1\nN,9,1\nFILL\nE,1,2\nEGEN,8,1,1\nD,9,ALL\nSFE,ALL,1,PRES,0,1E4" + SOLVE)
    d = E * .05 ** 3 / 12 / .91
    close(u(s, 1, 1), -1e4 / 64 / d - 1e4 / 4 / (5 / 6 * G * .05), .01)      # a clamped disc, with its shear deflection
    close(react(s, 9, 1), 1e4 * pi, 1e-3)


@needs_elmer
def test_mixed_kinds_are_refused_without_the_module(run, no_module):
    s = run("ET,1,SHELL63\nR,1,.01\nET,2,LINK1\n" + MAT + "RECTNG,0,1,0,1\nESIZE,1\nAMESH,1\nTYPE,2\nE,1,2\nD,1,ALL\n/SOLU\nSOLVE", errors=True)
    assert "it has link and shell elements" in s.errors[0].message and "no ElementAssembly here" in s.errors[0].message
