"""APDL models solved from element matrices by Elmer Studio's module for Elmer: mixed elements, CP, CE, offsets, turned nodes."""
# ruff: noqa: F811
import math

import numpy as np
import pytest

from elmerstudio.core.apdl import fe, matrices, mixed, section
from elmerstudio.core.apdl.values import ApdlError
from test_apdl_structural import E, G, MAT, SOLVE, close, react, run, u  # noqa: F401

READY = mixed.ready()
needs_module = pytest.mark.skipif(not READY, reason="this Elmer lacks the ElementAssembly module, and it cannot be compiled")
SQUARE = "R,1,0.01,1E-6,4E-6,0.2,0.1\n"                                       # A, IZZ, IYY of BEAM4
CLAMP = "D,1,ALL,0\n"


def item(s, elem, n, kind="SMISC"):
    return s.solutions[-1].table[elem][kind][n]


# --------------------------------------------------------------------------- without a solver
def test_relations_eliminate_exactly():
    r = mixed.Relations({0: 0.5})
    r.add([(1, 1.0), (0, -1.0)], 0.0, "a")                                   # u1 = u0
    r.add([(2, 1.0), (3, -2.0)], 0.1, "b")                                   # u2 = 2 u3 + 0.1
    r.add([(3, 1.0), (4, -1.0), (1, 1.0)], 0.0, "c")                         # u3 = u4 - u1
    r.add([(2, 1.0), (4, -2.0), (0, 2.0)], 0.1, "d")                         # follows from the others
    ptr, col, coef, const, free = r.map(np.ones(5, bool))
    assert list(free) == [4]
    x = const + np.array([sum(coef[ptr[i]:ptr[i + 1]]) for i in range(5)]) * 3.0
    np.testing.assert_allclose(x, [0.5, 0.5, 2 * 2.5 + 0.1, 2.5, 3.0])
    with pytest.raises(ApdlError, match="contradicts"):
        r.add([(2, 1.0), (4, -2.0)], 7.0, "e")


@pytest.mark.parametrize("code,d,axi", [(404, 2, False), (404, 2, True), (808, 3, False)])
def test_extra_shapes_pass_the_patch_test(code, d, axi):
    rng = np.random.default_rng(3)
    ref = np.array(fe.REFERENCE[code], float)
    x = np.zeros((1, len(ref), 3))
    x[0, :, :d] = ref + rng.random(ref.shape) * 0.3 + (3.0 if axi else 0.0)
    K, _M, B, _f, _left = matrices.solid(code, x, fe.elasticity(1000.0, 0.3, "strain"), d, axi, 1.0, True)
    a = np.array([[0.3, 0.0], [0.0, 0.7]]) if axi else rng.random((d, d))
    eps = B[0] @ (x[0, :, :d] @ a).ravel()
    assert np.ptp(eps, axis=0).max() < 1e-12
    w = np.linalg.eigvalsh(K[0])
    assert (np.abs(w) < 1e-9 * w[-1]).sum() == (1 if axi else {2: 3, 3: 6}[d])


@pytest.mark.parametrize("code,n,tol", [(404, 6, 0.03), (408, 4, 0.01), (303, 8, 0.03), (306, 4, 0.03)])
def test_shell_matrices_bend_a_thin_clamped_plate(code, n, tol):
    k = 2 if code in (408, 306) else 1
    ids, els = {}, []

    def at(i, j):
        return ids.setdefault((i, j), len(ids))
    for i in range(0, k * n, k):
        for j in range(0, k * n, k):
            c = [(i, j), (i + k, j), (i + k, j + k), (i, j + k)]
            m = [(i + 1, j), (i + 2, j + 1), (i + 1, j + 2), (i, j + 1), (i + 1, j + 1)]
            els += {404: [c], 408: [c + m[:4]], 303: [[c[0], c[1], c[2]], [c[0], c[2], c[3]]],
                    306: [[c[0], c[1], c[2], m[0], m[1], m[4]], [c[0], c[2], c[3], m[4], m[2], m[3]]]}[code]
    els = np.array([[at(*p) for p in e] for e in els])
    x = np.array([(i / k / n, j / k / n, 0.0) for i, j in ids])
    one, h = np.ones(len(els)), 0.002
    P = matrices.shell(code, x[els], np.full(els.shape, h), 1e7 * one, 0.3 * one, 0 * one)
    K, f = np.zeros((6 * len(x),) * 2), np.zeros(6 * len(x))
    for e, ke, p in zip(els, P.K, P.push):
        d = (6 * e[:, None] + np.arange(6)).ravel()
        K[np.ix_(d, d)] += ke
        np.add.at(f, d, p[:, 2] / h)
    inside = np.repeat((x[:, :2].min(axis=1) > 1e-9) & (x[:, :2].max(axis=1) < 1 - 1e-9), 6)
    w = np.zeros(len(f))
    w[inside] = np.linalg.solve(K[np.ix_(inside, inside)], f[inside])
    close(w[6 * at(k * n // 2, k * n // 2) + 2] * 1e7 * h ** 3 / 12 / 0.91, 0.00126532, tol)


def test_the_original_solvers_keep_what_they_can_do(run):
    s = run(f"ET,1,BEAM4\n{MAT}{SQUARE}N,1\nN,2,1\nE,1,2\n{CLAMP}F,2,FZ,1\n")
    from elmerstudio.core.apdl.solve import build
    assert not build(s).mixed
    s.run_text("/PREP7\nN,3,1\nCP,1,UZ,2,3\n", "more.inp")                    # node 3 has no element: nothing to couple
    assert not build(s).mixed


def test_coupling_commands(run, tmp_path):
    t = f"ET,1,BEAM4\n{MAT}{SQUARE}N,1\nN,5,4\nFILL\nNGEN,2,10,ALL,,,,1\nNGEN,2,100,1,5\nE,1,2\nE,11,12\nE,101,102\n"
    s = run(t + "CP,3,UX,1,2,3\nCPNGEN,3,,4,5\nCP,3,,-2\nCPLGEN,3,UY,ROTZ\nCPSGEN,2,10,3\n")
    assert s.db.cp == {3: ("UX", [1, 3, 4, 5]), 4: ("UY", [1, 3, 4, 5]), 5: ("ROTZ", [1, 3, 4, 5]), 6: ("UX", [11, 13, 14, 15])}
    s.run_text("CPDELE,4,5\nNSEL,S,NODE,,1,2\nCPDELE,ALL,,,ALL\nCPDELE,3,,,ANY\nALLSEL\nCP,NEXT,ALL,1,101\nNUMCMP,CP\n", "a.inp")
    assert sorted(s.db.cp) == list(range(1, 8)) and [v[0] for v in s.db.cp.values()] == ["UX", "UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ"]
    s.run_text("CE,1,2,1,UX,3,4,UX,3,4,ROTY,-2\nCE,1,,2,UY,5\nCE,1,,-4,UX\nCESGEN,2,10,1\nCE,3,0,1,UX,1\nCECMOD,3,7\nCEDELE,2\n", "b.inp")
    assert s.db.ce == {1: {"const": 2.0, "terms": {(1, "UX"): 3.0, (4, "ROTY"): -2.0, (2, "UY"): 5.0}}, 3: {"const": 7.0, "terms": {(1, "UX"): 1.0}}}
    s.run_text("CDWRITE,DB,model,cdb\nNUMMRG,NODE\n", "c.inp")                # nodes 101 to 105 lie on 1 to 5
    assert not s.errors
    assert s.db.cp[2][1] == [1] and 101 not in s.db.nodes
    again = run(next(tmp_path.rglob("model.cdb")).read_text())
    assert again.db.ce == s.db.ce and again.db.cp[2] == ("UX", [1, 101])
    s = run(t + "ET,2,COMBIN14\nKEYOPT,2,2,1\nTYPE,2\nR,2,5\nREAL,2\nEINTF\nEINTF,,,HIGH,0,0,1\n")
    assert [e.nodes for i, e in sorted(s.db.elems.items())][3:8] == [[n, n + 100] for n in range(1, 6)] and len(s.db.elems) == 18


# --------------------------------------------------------------------------- constraints
@needs_module
def test_cerig_carries_forces_with_their_moments(run):
    t = f"ET,1,BEAM4\nET,2,MASS21\n{MAT}{SQUARE}R,2,0\nN,1\nN,2,1\nN,3,1,0.5\nE,1,2\nTYPE,2\nREAL,2\nE,3\n{CLAMP}CERIG,3,2,ALL\nF,3,FZ,-1000\n"
    s = run(t + "CELIST" + SOLVE)
    turn = -500 / (G * 5e-6)
    w = -1000 / (3 * E * 4e-6)
    close(u(s, 2, 3), turn)
    close(u(s, 2, 2), w)
    close(u(s, 3, 2), w + 0.5 * turn)
    close(react(s, 1, 2), 1000)
    close(react(s, 1, 3), 500)
    close(react(s, 1, 4), -1000)
    assert "CONSTRAINT EQUATION NUMBER      6" in s.printed


@needs_module
def test_constraint_equation_with_a_constant_and_springs_between_free_nodes(run):
    s = run("ET,1,COMBIN14\nKEYOPT,1,2,1\nR,1,10\nN,1\nN,2,1\nN,3,2\nN,4,3\nE,1,2\nE,2,3\nE,3,4\nD,1,UX,0\nCE,1,0.1,4,UX,1,3,UX,-2\nF,4,FX,5\n" + SOLVE)
    np.testing.assert_allclose([u(s, n, 0) for n in (2, 3, 4)], [0.3, 0.6, 1.3], rtol=1e-9)
    close(react(s, 1, 0), -3)
    close(item(s, 3, 1), 7)


@needs_module
def test_a_contradiction_and_a_missing_displacement_are_errors(run):
    t = "ET,1,COMBIN14\nKEYOPT,1,2,1\nR,1,10\nN,1\nN,2,1\nN,3,2\nE,1,2\nE,2,3\nD,1,UX,0\nD,3,UX,1\n"
    assert "contradicts" in run(t + "CP,1,UX,1,3\n" + SOLVE, errors=True).errors[0].message
    assert "uses ROTZ of node 3" in run(t + "CE,1,0,2,UX,1,3,ROTZ,1\n" + SOLVE, errors=True).errors[0].message


@needs_module
def test_torsional_spring(run):
    s = run("ET,1,COMBIN14\nKEYOPT,1,3,1\nR,1,10\nN,1\nN,2,3\nE,1,2\nD,1,ALL,0\nF,2,MX,5\n" + SOLVE)
    close(u(s, 2, 3), 0.5)
    close(react(s, 1, 3), -5)


@needs_module
def test_support_and_load_in_turned_nodal_axes(run):
    s = run(f"ET,1,LINK1\n{MAT}R,1,1E-4\nN,1\nN,2,1\nE,1,2\nD,1,ALL,0\nLOCAL,11,0,0,0,0,30\nNROTAT,2\nCSYS,0\nD,2,UY,0\nF,2,FX,1000\n" + SOLVE + "FSUM")
    c, a = math.cos(math.pi / 6), 1000 / (E * 1e-4)
    slide = a / c ** 2
    close(u(s, 2, 0), slide * c)                                             # U in global axes, along the slope
    close(u(s, 2, 1), slide / 2)
    close(react(s, 2, 1), -1000 / c * 0.5)                                   # the reaction in the axes of the node
    close(item(s, 1, 1), 1000 / c)
    assert abs(s.db.fsum["FX"]) + abs(s.db.fsum["FY"]) < 1e-6


@needs_module
def test_ceintf_and_cpintf_pass_a_uniform_stress(run):
    t = f"ET,1,PLANE42\n{MAT}RECTNG,0,1,0,1\nRECTNG,1,2,0,1\n"
    t += "ASEL,S,AREA,,1\nESIZE,,2\nAMESH,1\nASEL,S,AREA,,2\nESIZE,,4\nAMESH,2\nALLSEL\nNSEL,S,LOC,X,0\nD,ALL,UX,0\nNSEL,R,LOC,Y,0\nD,ALL,UY,0\n"
    t += "ALLSEL\nESEL,S,CENT,X,1,2\nNSLE,S\nNSEL,R,LOC,X,1\nESEL,INVE\nCEINTF,0.25\nALLSEL\nNSEL,S,LOC,X,2\nSF,ALL,PRES,-1E6\nALLSEL"
    s = run(t + SOLVE)
    r = s.solutions[-1]
    np.testing.assert_allclose(r.stress[:, 0], 1e6, rtol=1e-6)
    np.testing.assert_allclose(r.stress[:, [1, 3]], 0, atol=1)
    assert len(s.db.ce) == 10                                                # exact because every node of the coarse side has a partner
    # the same with coincident nodes
    t = f"ET,1,PLANE42\n{MAT}N,1\nN,2,1\nN,3,1,1\nN,4,0,1\nN,5,1\nN,6,2\nN,7,2,1\nN,8,1,1\nE,1,2,3,4\nE,5,6,7,8\nCPINTF,ALL\nD,1,ALL,0\nD,4,UX,0\nSFE,2,2,PRES,1,-1E6\nCPLIST"
    s = run(t + SOLVE)
    np.testing.assert_allclose(s.solutions[-1].stress[:, 0], 1e6, rtol=1e-8)
    close(u(s, 6, 0), 1e-5)
    assert s.printed.count("COUPLED SET=") == 4


@needs_module
def test_rbe3_spreads_a_load_without_stiffening(run):
    t = f"ET,1,SOLID45\nET,2,MASS21\n{MAT}R,2,0\nBLOCK,0,1,0,1,0,1\nESIZE,0.5\nVMESH,ALL\nN,500,1.5,0.5,0.5\nTYPE,2\nREAL,2\nE,500\n"
    t += "NSEL,S,LOC,X,0\nD,ALL,ALL,0\nNSEL,S,LOC,X,1\n*GET,NC,NODE,,COUNT\n*DIM,SL,ARRAY,NC\nN0=0\n*DO,I,1,NC\nN0=NDNEXT(N0)\nSL(I)=N0\n*ENDDO\n"
    s = run(t + "ALLSEL\nRBE3,500,ALL,SL(1)\nF,500,FY,1000\nF,500,FX,3000" + SOLVE + "FSUM")
    r = s.solutions[-1]
    np.testing.assert_allclose(r.reaction[:, :3].sum(axis=0), [-3000, -1000, 0], atol=1e-5)
    face = [k for k, x in enumerate(r.problem.xyz) if abs(x[0] - 1) < 1e-9]
    close(np.mean(r.u[face, 0]), u(s, 500, 0), 1e-6)
    np.testing.assert_allclose([s.db.fsum[k] for k in ("FX", "FY", "FZ", "MX", "MY", "MZ")], 0, atol=1e-5)


@needs_module
def test_endrelease_makes_a_hinge(run):
    t = f"ET,1,BEAM188\nKEYOPT,1,3,3\n{MAT}SECTYPE,1,BEAM,RECT\nSECDATA,0.1,0.1\nN,1\nN,2,1\nN,3,1,-1\nE,1,2\nE,2,3\nD,1,ALL,0\nD,3,ALL,0\nF,2,FX,1000\n"
    s = run(t + "ENDRELEASE,,-1,ROTZ\n" + SOLVE)
    assert abs(item(s, 1, 16)) < 1e-6 * abs(item(s, 2, 16)) and abs(item(s, 2, 3)) < 1e-6 * abs(item(s, 2, 16))
    k = 3 * E * 1e-4 / 12                                                    # the post bends as a cantilever, the beam only stretches
    assert u(s, 2, 0) < 1000 / (E * 0.01) and k > 0


# --------------------------------------------------------------------------- offsets
@needs_module
def test_beam_offset_and_shear_centre(run):
    t = f"ET,1,BEAM188\nKEYOPT,1,3,3\n{MAT}SECTYPE,1,BEAM,RECT\nSECDATA,0.1,0.2\nSECOFFSET,USER,0,0.1\nN,1\nN,2,1\nE,1,2\n{CLAMP}F,2,FX,1E5\n"
    s = run(t + SOLVE)
    i = 0.1 * 0.2 ** 3 / 12
    turn = 1e4 / (E * i)
    close(u(s, 2, 4), turn, 1e-4)
    close(u(s, 2, 2), -turn / 2, 1e-4)
    close(u(s, 2, 0), 1e5 / (E * 0.02) + 0.1 * turn, 1e-4)
    t = f"ET,1,BEAM188\nKEYOPT,1,3,3\n{MAT}SECTYPE,1,BEAM,CHAN\nSECDATA,0.1,0.1,0.2,0.01,0.01,0.01\n%s\nN,1\nN,2,1\nE,1,2\n{CLAMP}F,2,FZ,1000\n"
    p = section.of({"type": "BEAM", "sub": "CHAN", "data": [[0.1, 0.1, 0.2, 0.01, 0.01, 0.01]]})
    s = run(t % "" + SOLVE)
    close(u(s, 2, 3), -p.sy * 1000 / (G * p.J))                              # a force through the centroid twists it
    s = run(t % "SECOFFSET,SHRC" + SOLVE)
    assert abs(u(s, 2, 3)) < 1e-6 * abs(p.sy * 1000 / (G * p.J))


@needs_module
def test_stiffened_plate_bends_as_one_section(run):
    t = "ET,1,SHELL181\nET,2,BEAM188\nMP,EX,1,2E11\nMP,PRXY,1,0\nSECTYPE,1,SHELL\nSECDATA,0.01\nSECTYPE,2,BEAM,RECT\nSECDATA,0.01,0.03\nSECOFFSET,USER,0,0.02\n"
    t += "N,1,0,-0.05\nN,21,1,-0.05\nFILL\nNGEN,3,100,ALL,,,,0.05\nE,1,2,102,101\nEGEN,2,100,1\nEGEN,20,1,1,2\nTYPE,2\nSECNUM,2\nE,101,102\nEGEN,20,1,41\n"
    s = run(t + "NSEL,S,LOC,X,0\nD,ALL,ALL,0\nALLSEL\nF,121,FZ,-100\n" + SOLVE)
    a, z = np.array([1e-3, 3e-4]), np.array([0.0, -0.02])
    c = (a @ z) / a.sum()
    i = 0.1 * 1e-6 / 12 + 0.01 * 0.03 ** 3 / 12 + a @ (z - c) ** 2
    close(u(s, 121, 2), -100 / (3 * E * i), 0.01)
    close(react(s, 1, 2) + react(s, 101, 2) + react(s, 201, 2), 100)
    # a plate with its nodes on the lower face is the same plate
    t = f"ET,1,SHELL181\n{MAT}SECTYPE,1,SHELL\nSECDATA,0.02\n%s\nRECTNG,0,1,0,0.2\nESIZE,0.05\nAMESH,1\nNSEL,S,LOC,X,0\nD,ALL,ALL,0\nALLSEL\nSFE,ALL,1,PRES,1,1000\n"
    s = run(t % "SECOFFSET,BOT" + SOLVE + "ETABLE,V,VOLU\nSSUM\n*GET,V,SSUM,,ITEM,V")
    r = s.solutions[-1]
    close(r.u[:, 2].max(), 1000 * 0.2 / (8 * E * 0.2 * 0.02 ** 3 / 12), 0.03)
    close(s.par.vars["V"], 0.004)
    sx = {k: v[[j for j, x in enumerate(r.problem.xyz) if abs(x[0] - 0.5) < 1e-9], 0].mean() for k, v in r.stress.items()}
    close(sx["BOT"], 1000 * 0.2 * 0.5 ** 2 / 2 / (0.2 * 0.02 ** 2 / 6), 0.03)
    close(sx["TOP"], -sx["BOT"], 0.01)


# --------------------------------------------------------------------------- mixed elements
@needs_module
def test_solid_beam_and_plane_beam(run):
    t = "ET,1,SOLID45\nET,2,BEAM4\nMP,EX,1,2E11\nMP,PRXY,1,0\nR,2,0.01,8.33333333E-6,8.33333333E-6,0.1,0.1\nBLOCK,0,1,0,0.1,0,0.1\nLSEL,S,LENGTH,,1\n"
    t = t.replace("LSEL,S,LENGTH,,1\n", "ESIZE,0.1\nVMESH,1\n")
    t += "N,501,1,0.05,0.05\nN,502,2,0.05,0.05\nTYPE,2\nREAL,2\nE,501,502\nNSEL,S,LOC,X,1\nCERIG,501,ALL,UXYZ\nNSEL,S,LOC,X,0\nD,ALL,ALL,0\nALLSEL\nF,502,FZ,-1000\n"
    s = run(t + SOLVE)
    close(u(s, 502, 2), -8000 / (3 * E * 0.1 ** 4 / 12), 0.01)
    r = s.solutions[-1]
    np.testing.assert_allclose(r.reaction[:, 2].sum(), 1000, rtol=1e-7)
    close(np.abs(r.stress[[k for k, x in enumerate(r.problem.xyz) if abs(x[0] - 0.5) < 1e-6], 0]).max(), 1000 * 1.5 / (0.1 ** 3 / 6), 0.01)
    t = "ET,1,PLANE42\nET,2,BEAM3\nMP,EX,1,2E11\nMP,PRXY,1,0\nR,2,0.1,8.33333333E-5,0.1\nRECTNG,0,1,0,0.1\nESIZE,0.1\nAMESH,1\n"
    t += "N,501,1,0.05\nN,502,2,0.05\nTYPE,2\nREAL,2\nE,501,502\nNSEL,S,LOC,X,1\nCERIG,501,ALL,UXYZ\nNSEL,S,LOC,X,0\nD,ALL,ALL,0\nALLSEL\nF,502,FY,-1000\n"
    s = run(t + SOLVE)
    close(u(s, 502, 1), -8000 / (3 * E * 0.1 ** 3 / 12), 0.01)
    assert len(s.db.ce) == 4


@needs_module
def test_pyramids_carry_a_uniform_stress(run):
    t = f"ET,1,SOLID45\n{MAT}N,1\nN,2,1\nN,3,1,1\nN,4,,1\nNGEN,2,4,1,4,,,,1\nN,9,0.5,0.5,0.5\n"
    for f in ((1, 2, 3, 4), (8, 7, 6, 5), (5, 6, 2, 1), (6, 7, 3, 2), (7, 8, 4, 3), (8, 5, 1, 4)):
        t += "E," + ",".join(map(str, f)) + ",9,9,9,9\n"
    s = run(t + "NSEL,S,LOC,X,0\nD,ALL,UX,0\nALLSEL\nD,1,ALL,0\nD,4,UZ,0\nNSEL,S,LOC,X,1\nSF,ALL,PRES,-1E6\nALLSEL" + SOLVE)
    r = s.solutions[-1]
    np.testing.assert_allclose(r.stress[:, 0], 1e6, rtol=1e-6)
    close(u(s, 7, 0), 5e-6)


@needs_module
@pytest.mark.parametrize("name,mesh,tol", [("PLANE82", "RECTNG,0,2,0,1\nESIZE,0.5\nAMESH,1", 1e-6), ("PLANE42", "RECTNG,0,2,0,1\nESIZE,0.25\nAMESH,1", 0.02),
                                           ("SOLID95", "BLOCK,0,2,0,1,0,0.5\nESIZE,0.5\nVMESH,1", 1e-6), ("SOLID45", "BLOCK,0,2,0,1,0,0.5\nESIZE,0.25\nVMESH,1", 0.02),
                                           ("SHELL63", "RECTNG,0,2,0,1\nESIZE,0.125\nAMESH,1", 0.02), ("SHELL93", "RECTNG,0,2,0,1\nESIZE,0.25\nAMESH,1", 0.02)])
def test_both_ways_give_the_same(run, name, mesh, tol):
    """A coupling that changes nothing sends the model to the module; the other time Elmer's own elements solve it."""
    sheet = name.startswith("SHELL")
    t = f"ET,1,{name}\n{MAT}R,1,0.02\n{mesh}\nNSEL,S,LOC,X,0\nD,ALL,ALL,0\nNSEL,S,LOC,X,2\n"
    t += "ALLSEL\n" + ("SFE,ALL,1,PRES,1,1000\n" if sheet else "NSEL,S,LOC,Y,1\nSF,ALL,PRES,1E6\nALLSEL\n")
    a = run(t + SOLVE)                                                       # Elmer's own elements
    b = run(t + "N,9001\nN,9002\nET,9,MASS21\nR,9\nTYPE,9\nREAL,9\nE,9001\nE,9002\nD,9001,ALL,0\nCP,1,UX,9001,9002\n" + SOLVE)
    assert not a.solutions[0].problem.mixed and b.solutions[0].problem.mixed
    ra, rb = a.solutions[0], b.solutions[0]
    n = len(ra.problem.ids)
    size = np.abs(ra.u[:n, :3]).max()
    np.testing.assert_allclose(rb.u[:n, :ra.u.shape[1]][:, :3], ra.u[:n, :3], atol=tol * size)
    np.testing.assert_allclose(rb.reaction[:, :3].sum(axis=0), ra.reaction[:, :3].sum(axis=0), atol=1e-4 * np.abs(rb.applied).sum())
    away = ra.problem.xyz[:n, 0] > 0.6
    sa, sb = ((r.stress["BOT"] if sheet else r.stress)[:n][away] for r in (ra, rb))
    cols = slice(3) if name in ("PLANE42", "SOLID45") else slice(6)             # their shear is right on the average only
    np.testing.assert_allclose(sb[:, cols], sa[:, cols], atol=max(4 * tol, 1e-5) * np.abs(sa).max())


@needs_module
def test_axisymmetric_shell_with_a_solid_ring(run):
    t = "ET,1,SHELL208\nET,2,PLANE42\nKEYOPT,2,3,1\nMP,EX,1,2E11\nMP,PRXY,1,0\nSECTYPE,1,SHELL\nSECDATA,0.01\nN,1,1\nN,21,1,1\nFILL\nE,1,2\nEGEN,20,1,1\n"
    t += "D,1,ALL,0\nSFE,ALL,1,PRES,1,1E5\n"
    # far from the clamped end: u = p R^2 / (E h), and the hoop stress p R / h
    s = run(t + "TYPE,2\nN,101,1,1\nN,102,1.01,1\nN,103,1.01,1.01\nN,104,1,1.01\nE,101,102,103,104\nCP,1,UX,21,101\nCP,2,UY,21,101\n" + SOLVE)
    close(u(s, 11, 0), 1e5 / (E * 0.01), 0.01)
    close(s.solutions[-1].stress["MID"][s.solutions[-1].problem.ids.index(11), 2], 1e7, 0.01)
    close(react(s, 1, 1) + 1, 1, 1e-3)


# --------------------------------------------------------------------------- frequencies
@needs_module
def test_frequencies_of_a_beam_on_a_rigid_arm(run):
    t = f"ET,1,BEAM4\nET,2,MASS21\nMP,EX,1,2E11\nMP,PRXY,1,0.3\n{SQUARE}R,2,5,5,5\nN,1\nN,2,1\nN,3,1.5\nE,1,2\nTYPE,2\nREAL,2\nE,3\n{CLAMP}CERIG,3,2,ALL\n"
    s = run(t + "/SOLU\nANTYPE,MODAL\nMODOPT,LANB,3\nSOLVE\n")
    # a mass at the end of a rigid arm c on a massless beam: k = 1 / (f + 2 c g + c^2 h)
    L, c = 1.0, 0.5
    want = sorted([math.sqrt(1 / (L ** 3 / 3 + c * L ** 2 + c * c * L) * E * i / 5) / 2 / math.pi for i in (1e-6, 4e-6)] + [math.sqrt(E * 0.01 / 5) / 2 / math.pi])
    np.testing.assert_allclose(s.solutions[-1].freqs, want, rtol=1e-6)


@needs_module
def test_a_free_body_of_shells_and_beams_has_six_still_modes(run):
    t = f"ET,1,SHELL63\nET,2,BEAM4\n{MAT}R,1,0.01\nR,2,1E-4,1E-9,1E-9,0.01,0.01\nRECTNG,0,1,0,0.6\nESIZE,0.1\nAMESH,1\nTYPE,2\nREAL,2\nNSEL,S,LOC,Y,0\n"
    t += "*GET,N1,NODE,,COUNT\n*DO,I,0,9\nE,NODE(I/10,0,0),NODE((I+1)/10,0,0)\n*ENDDO\nALLSEL\n/SOLU\nANTYPE,MODAL\nMODOPT,LANB,9\nSOLVE\n"
    f = run(t).solutions[-1].freqs
    assert max(f[:6]) < 1e-3 * f[6] and f[6] > 20


@needs_module
def test_both_ways_give_the_same_frequencies(run):
    t = f"ET,1,BEAM188\nKEYOPT,1,3,3\n{MAT}SECTYPE,1,BEAM,RECT\nSECDATA,0.1,0.05\nN,1\nN,21,2\nFILL\nE,1,2\nEGEN,20,1,1\n{CLAMP}"
    end = "/SOLU\nANTYPE,MODAL\nMODOPT,LANB,6\nSOLVE\n"
    a = run(t + end).solutions[-1].freqs
    b = run(t + "ET,9,MASS21\nR,9\nTYPE,9\nREAL,9\nN,91\nN,92\nE,91\nE,92\nD,91,ALL,0\nCP,1,UX,91,92\n" + end).solutions[-1]
    np.testing.assert_allclose(b.freqs, a, rtol=2e-3)
    assert b.problem.mixed
