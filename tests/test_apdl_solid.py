"""APDL solid modelling and meshing: sizes against exact values, meshes that close, and solutions with known answers."""
import math
import os

import numpy as np
import pytest

from elmerstudio.core.apdl import Session, archive, fe
from elmerstudio.core.apdl.topology import element_shape, exterior_faces
from elmerstudio.core.elmer import find_elmer

pi = math.pi
needs_elmer = pytest.mark.skipif(find_elmer() is None, reason="Elmer not installed")
MAT = "MP,EX,1,2E11\nMP,PRXY,1,0.3\nMP,DENS,1,7800\n"


@pytest.fixture
def run(tmp_path):
    made = []

    def go(text):
        s = Session(str(tmp_path / f"run{len(made)}"), str(tmp_path), lambda *_: None)
        made.append(s)
        s.run_text("/PREP7\n" + text, "t.inp")
        return s
    yield go
    for s in made:
        s.db.close()


def total(m, kind):
    return sum(m.measure(kind, i) for i in m.ids(kind))


CYL = "CSYS,1\nK,1,1,0\nK,2,2,0\nK,3,2,0,3\nK,4,1,0,3\nKGEN,4,1,4,1,,90,,4\n"
GEOMETRY = [
    # name, input, (keypoints, lines, areas, volumes), what is measured, exact value
    ("arc in csys 1", "CSYS,1\nK,1,1,135\nK,2,1,-135\nL,1,2", (2, 1, 0, 0), "LINE", pi / 2),
    ("line reuse", "K,1\nK,2,1\nK,3,1,1\nK,4,,1\nK,5,2\nK,6,2,1\nA,1,2,3,4\nA,2,5,6,3", (6, 7, 2, 0), "AREA", 2),
    ("fillet", "K,1,1\nK,2\nK,3,,1\nL,1,2\nL,2,3\nLFILLT,1,2,0.25", (4, 3, 0, 0), "LINE", 1.5 + pi / 8),
    ("cylinder patch", "CSYS,1\nK,1,1,0\nK,2,1,90\nK,3,1,90,2\nK,4,1,0,2\nA,1,2,3,4", (4, 4, 1, 0), "AREA", pi),
    ("sphere octant", "CSYS,2\nK,1,1,0\nK,2,1,90\nK,3,1,0,90\nA,1,2,3", (3, 3, 1, 0), "AREA", pi / 2),
    ("closed ring by V", CYL + "V,1,2,3,4,5,6,7,8\nV,5,6,7,8,9,10,11,12\nV,9,10,11,12,13,14,15,16\nV,13,14,15,16,1,2,3,4",
     (16, 32, 20, 4), "VOLU", 9 * pi),
    ("block", "BLOCK,0,1,0,2,0,3", (8, 12, 6, 1), "VOLU", 6),
    ("turned working plane", "WPOFFS,1\nWPROTA,0,90\nCYL4,0,0,1,,,,2", (8, 12, 6, 1), "VOLU", 2 * pi),
    ("hollow sphere sector", "SPHERE,1,2,0,90", None, "VOLU", 7 * pi / 3),
    ("cone", "CONE,2,1,0,3", None, "VOLU", 7 * pi),
    ("torus sector", "TORUS,1,0.5,5,0,90", None, "VOLU", 2 * pi ** 2 * 5 * 0.75 / 4),
    ("hole", "RECTNG,-1,1,-1,1\nPCIRC,0.5\nASBA,1,2", (8, 8, 1, 0), "AREA", 4 - pi / 4),
    ("glue", "BLOCK,0,1,0,1,0,1\nBLOCK,1,2,0,1,0,1\nVGLUE,ALL", (12, 20, 11, 2), "VOLU", 2),
    ("overlap", "BLOCK,0,2,0,1,0,1\nBLOCK,1,3,0,1,0,1\nVOVLAP,1,2", (16, 28, 16, 3), "VOLU", 3),
    ("cut by the working plane", "BLOCK,0,2,0,1,0,1\nWPOFFS,0.5\nWPROTA,,,90\nVSBW,ALL", (12, 20, 11, 2), "VOLU", 2),
    ("full turn", "RECTNG,1,2,0,1\nK,10\nK,11,0,1\nVROTAT,1,,,,,,10,11,360,4", (18, 32, 20, 4), "VOLU", 3 * pi),
    ("copies", "BLOCK,0,1,0,1,0,1\nVGEN,3,1,,,2", (24, 36, 18, 3), "VOLU", 3),
    ("extrusion leaves others alone", "BLOCK,0,3,0,3,0,1\nRECTNG,1,2,1,2\nRECTNG,2,3,1,2\nVEXT,7,8,,0,0,2", (20, 32, 17, 3), "VOLU", 13),
]


@pytest.mark.parametrize("text, count, kind, want", [g[1:] for g in GEOMETRY], ids=[g[0] for g in GEOMETRY])
def test_geometry(run, text, count, kind, want):
    s = run(text)
    m = s.db.solid
    m.sync()
    assert not s.errors
    assert total(m, kind) == pytest.approx(want, rel=1e-6)
    if count:
        assert tuple(len(m.tag[k]) for k in ("KP", "LINE", "AREA", "VOLU")) == count
    for k, d in (("KP", 0), ("LINE", 1), ("AREA", 2), ("VOLU", 3)):          # every shape has one number and the other way round
        real = {t for _d, t in m.g.getEntities(d) if not m.collapsed(d, t)}
        assert real == set(m.num[k]) == set(m.tag[k].values())


def test_a_subtraction_gives_the_next_free_number_and_keeps_attributes(run):
    s = run("BLOCK,0,2,0,2,0,1\nVATT,5,6,1\nWPOFFS,1,1\nCYL4,0,0,0.5,,,,1\nVSBV,1,2")
    assert set(s.db.solid.ids("VOLU")) == {3}
    assert s.db.solid.attribute("VOLU", 3, "MAT") == 5


def integral(code, x):
    out = []
    for xi, w in fe.points(code, True):
        j = fe.shape(code, xi)[1].T @ x
        out.append(w * (np.linalg.det(j) if len(j) == 3 else np.linalg.norm(np.cross(j[0], j[1])) if len(j) == 2 else np.linalg.norm(j[0])))
    return sum(out), min(out)


def check_mesh(s, size, skin, tol):
    """The elements fill the shape, none is turned over, no two nodes coincide, and no gap opens between neighbours."""
    at, used, got, worst, codes = s.db.nodes, set(), 0.0, 1.0, set()
    for i in s.db.elems:
        code, n = element_shape(s, i)
        v, low = integral(code, np.array([at[q].xyz for q in n]))
        got, worst = got + v, min(worst, low)
        used |= set(n)
        codes.add(code)
    solid = min(codes) >= 500
    side = {3: 303, 4: 404, 6: 306, 8: 408} if solid else {2: 202, 3: 203}
    outside = sum(integral(side[len(f)], np.array([at[q].xyz for q in f]))[0] for _i, _k, f in exterior_faces(s, s.db.elems))
    p = np.array([at[n].xyz for n in sorted(used)])
    assert not s.errors
    assert got == pytest.approx(size, rel=tol)
    if skin:
        assert outside == pytest.approx(skin, rel=tol)
    assert worst > 0
    assert len(np.unique(np.round(p, 7), axis=0)) == len(p)
    return codes


S5, S6, S7, P2, P3 = "ET,1,SOLID185\n", "ET,1,SOLID186\n", "ET,1,SOLID187\n", "ET,1,PLANE182\n", "ET,1,PLANE183\n"
HOLE = "RECTNG,0,10,0,5\nPCIRC,1,,0,90\nASBA,1,2\n"
TWO = "BLOCK,0,1,0,1,0,1\nBLOCK,1,2,0,1,0,1\nVGLUE,ALL\n"
MESHES = [
    ("rectangle", P2 + "RECTNG,0,2,0,1\nESIZE,0.25\nAMESH,ALL", 2, 6, 1e-9, {404}, 32),
    ("neighbours meshed apart", P3 + "RECTNG,0,1,0,1\nRECTNG,1,2,0,1\nAGLUE,ALL\nESIZE,0.25\nAMESH,1\nMSHAPE,1\nESIZE,0.1\nAMESH,2",
     2, 6, 1e-9, {408, 306}, None),
    ("free with a hole", P3 + HOLE + "ESIZE,0.5\nAMESH,ALL", 50 - pi / 4, 28 + pi / 2, 1e-5, None, None),
    ("mapped with joined lines", P2 + HOLE + "MSHKEY,1\nLSEL,S,LOC,X,10\nLSEL,A,LOC,Y,5\nLCCAT,ALL\nALLSEL\nESIZE,,8\nAMESH,ALL",
     50 - pi / 4, None, 1e-2, {404}, 128),
    ("mapped triangle", P2 + "K,1\nK,2,1\nK,3,0,1\nA,1,2,3\nMSHKEY,1\nESIZE,,4\nAMESH,1", 0.5, None, 1e-9, {404}, 12),
    ("bricks", S6 + TWO + "ESIZE,0.5\nVMESH,ALL", 2, 10, 1e-9, {820}, 16),
    ("volumes meshed apart", S5 + TWO + "ESIZE,0.5\nVMESH,1\nESIZE,0.3\nVMESH,2", 2, 10, 1e-9, {808}, None),
    ("tetrahedra", S7 + "BLOCK,0,1,0,1,0,2\nESIZE,0.5\nVMESH,1", 2, 10, 1e-9, {510}, None),
    ("tetrahedra in a brick type", S6 + "BLOCK,0,1,0,1,0,1\nESIZE,0.5\nMSHAPE,1,3D\nVMESH,1", 1, 6, 1e-9, {510}, None),
    ("sphere", S7 + "SPHERE,1\nESIZE,0.6\nVMESH,1", 4 * pi / 3, None, 1e-2, {510}, None),
    ("swept cylinder", S6 + "CYL4,0,0,1,,,,2\nESIZE,0.5\nVSWEEP,ALL", 2 * pi, 6 * pi, 1e-3, None, None),
    ("area extruded with its mesh", "ET,1,PLANE182\nET,2,SOLID185\nRECTNG,0,1,0,1\nESIZE,0.25\nAMESH,1\nTYPE,2\nEXTOPT,ESIZE,5\n"
     "EXTOPT,ACLEAR,1\nVEXT,1,,,0,0,2", 2, 10, 1e-9, {808}, 80),
    ("area turned about its edge", "ET,1,PLANE183\nET,2,SOLID186\nRECTNG,0,1,0,2\nK,10\nK,11,0,1\nESIZE,0.5\nAMESH,1\nTYPE,2\n"
     "EXTOPT,ESIZE,4\nEXTOPT,ACLEAR,1\nVROTAT,1,,,,,,10,11,90", pi / 2, None, 1e-4, {820, 715}, 32),
    ("mirrored copy", S6 + "CYLIND,1,2,0,1,0,90\nESIZE,0.5\nVMESH,1\nVSYMM,X,1\nNUMMRG,NODE\nNUMCMP,NODE", 1.5 * pi, None, 1e-4, {820}, None),
    ("cleared and meshed again", S5 + "BLOCK,0,1,0,1,0,1\nESIZE,0.5\nVMESH,1\nVCLEAR,1\nESIZE,0.25\nVMESH,1", 1, 6, 1e-9, {808}, 64),
]


@pytest.mark.parametrize("text, size, skin, tol, codes, count", [m[1:] for m in MESHES], ids=[m[0] for m in MESHES])
def test_mesh(run, text, size, skin, tol, codes, count):
    s = run(text)
    got = check_mesh(s, size, skin, tol)
    assert codes is None or got == codes
    assert count is None or len(s.db.elems) == count


@pytest.mark.parametrize("text, message", [
    (P2 + HOLE + "MSHKEY,1\nAMESH,ALL", "cannot get a mapped mesh"),
    (P2 + "RECTNG,0,1,0,1\nLESIZE,1,,,4\nLESIZE,3,,,5\nMSHKEY,1\nAMESH,1", "equal divisions"),
    (P2 + "RECTNG,0,1,0,1\nAMESH,1\nRECTNG,0,1,0,1\nASBA,1,2", "is meshed"),
    ("BLOCK,0,2,0,1,0,1\nBLOCK,1,3,0,1,0,1\nNUMMRG,KP", "overlap"),
    ("K,1\nK,2,1\nL,1,3", "does not exist")])
def test_what_cannot_be_done_is_an_error(run, text, message):
    assert any(message in d.message for d in run(text).errors)


def test_a_failed_mesh_does_not_block_the_next_one(run):
    """gmsh locks itself for good when an exception leaves its mesher."""
    s = run(P2 + "RECTNG,0,1,0,1\nESIZE,0.5\nMSHKEY,1\nK,9,5,5\nK,10,6,5\nL,9,10\nAMESH,7\nMSHKEY,0\nMSHAPE,1\nAMESH,1")
    assert len(s.errors) == 1 and len(s.db.elems) >= 4


def test_meshing_leaves_gmsh_options_as_they_were(run):
    import gmsh

    from elmerstudio.core.gmsh_session import session
    names = ("Mesh.MeshOnlyEmpty", "Mesh.MeshOnlyVisible", "Mesh.Renumber", "Mesh.Algorithm", "General.AbortOnError")
    with session("t"):
        before = [gmsh.option.getNumber(n) for n in names]
    run(P2 + "RECTNG,0,1,0,1\nMSHAPE,1\nAMESH,1")
    assert [gmsh.option.getNumber(n) for n in names] == before


def nodal(s, field, x):
    r = s.solutions[-1]
    d = np.linalg.norm(r.problem.xyz - np.array(x, float), axis=1)
    assert d.min() < 1e-6
    return getattr(r, field)[int(np.argmin(d))]


PULL = """ASEL,S,LOC,X,0
DA,ALL,UX
ASEL,S,LOC,Y,0
DA,ALL,UY
ASEL,S,LOC,Z,0
DA,ALL,UZ
ASEL,S,LOC,X,3
SFA,ALL,,PRES,-2E8
ALLSEL
SOLVE"""


@needs_elmer
@pytest.mark.parametrize("text", [
    "ET,1,SOLID187\nBLOCK,0,3,0,1,0,1\nESIZE,0.5\nVMESH,ALL\n",
    "ET,1,SOLID186\nBLOCK,0,1.5,0,1,0,1\nBLOCK,1.5,3,0,1,0,1\nVGLUE,ALL\nESIZE,0.5\nVSWEEP,ALL\n"], ids=["tetrahedra", "swept"])
def test_uniform_tension_is_exact(run, text):
    s = run(MAT + text + PULL)
    assert not s.errors
    assert nodal(s, "u", (3, 1, 1)) == pytest.approx([3e-3, -3e-4, -3e-4], rel=1e-8)
    assert np.allclose(s.solutions[-1].stress[:, 0], 2e8)


@needs_elmer
def test_thick_cylinder_with_loads_on_areas(run):
    s = run(MAT + """ET,1,SOLID186
CYLIND,1,2,0,0.5,0,90
ESIZE,0.25
VMESH,ALL
ASEL,S,LOC,X,0
ASEL,A,LOC,Y,0
DA,ALL,SYMM
ASEL,S,LOC,Z,0
ASEL,A,LOC,Z,0.5
DA,ALL,UZ,0
CSYS,1
ASEL,S,LOC,X,1
SFA,ALL,1,PRES,1E7
CSYS,0
ALLSEL
SOLVE""")
    assert not s.errors

    def u(r):                                                   # Lame, plane strain
        return 1.3 / 2e11 * 1e7 / 3 * (0.4 * r + 4 / r)
    assert nodal(s, "u", (1, 0, 0))[0] == pytest.approx(u(1), rel=1e-3)
    assert nodal(s, "u", (0, 2, 0))[1] == pytest.approx(u(2), rel=1e-3)


@needs_elmer
def test_plate_with_a_hole(run):
    s = run(MAT + P3 + """RECTNG,0,10,0,10
PCIRC,1,,0,90
ASBA,1,2
LSEL,S,RADIUS,,1
LESIZE,ALL,,,12
KSLL,S
KESIZE,ALL,0.1
ALLSEL
ESIZE,0.9
AMESH,ALL
LSEL,S,LOC,X,0
LSEL,A,LOC,Y,0
DL,ALL,,SYMM
LSEL,S,LOC,X,10
SFL,ALL,PRES,-1E6
ALLSEL
SOLVE""")
    assert not s.errors
    assert nodal(s, "stress", (0, 1, 0))[0] / 1e6 == pytest.approx(3.03, rel=0.03)      # Howland, hole a tenth of the width


@needs_elmer
def test_pressure_that_grows_with_depth(run):
    s = run(MAT + P2 + """KEYOPT,1,3,2
RECTNG,0,1,0,4
ESIZE,0.5
AMESH,ALL
LSEL,S,LOC,Y,0
DL,ALL,,ALL
LSEL,S,LOC,X,0
SFGRAD,PRES,0,Y,4,-9810
SFL,ALL,PRES,0
ALLSEL
SOLVE""")
    r = s.solutions[-1]
    assert not s.errors
    assert -r.reaction[:, 0].sum() == pytest.approx(9810 * 4 ** 2 / 2, rel=1e-9)
    assert abs((r.reaction[:, 1] * r.problem.xyz[:, 0]).sum()) == pytest.approx(9810 * 4 ** 3 / 6, rel=1e-6)


@needs_elmer
def test_archive_gives_the_same_solution(run, tmp_path):
    deck = MAT + S6 + """CYLIND,1,2,0,1,0,90
ESIZE,0.5
VSWEEP,ALL
ASEL,S,LOC,X,0
DA,ALL,UX
ASEL,S,LOC,Y,0
DA,ALL,UY
ASEL,S,LOC,Z,0
DA,ALL,UZ
CSYS,1
ASEL,S,LOC,X,1
NSLA,S,1
CM,BORE,NODE
SFGRAD,PRES,0,Z,0,1E6
SFA,ALL,,PRES,1E7
CSYS,0
ALLSEL
SOLVE"""
    s = run(deck)
    archive.save(s, str(tmp_path / "model.cdb"))
    archive.save(s, str(tmp_path / "model.msh"))
    archive.save(s, str(tmp_path / "model.step"))
    archive.save(s, str(tmp_path / "model.iges"))
    archive.save(s, str(tmp_path / "mesh"))
    assert (tmp_path / "mesh" / "mesh.header").read_text().split()[:2] == [str(len(s.db.nodes)), str(len(s.db.elems))]
    u, comps = s.solutions[-1].u, dict(s.db.comps)
    s.db.close()
    t = run("CDREAD,DB,model,cdb\nSOLVE")
    assert not s.errors and not t.errors
    assert np.allclose(t.solutions[-1].u, u, rtol=0, atol=1e-12 * np.abs(u).max())
    assert t.db.comps["BORE"] == comps["BORE"]
    from elmerstudio.core.gmsh_session import session
    with session("t") as gmsh:
        gmsh.open(os.path.join(str(tmp_path), "model.msh"))
        names = {gmsh.model.getPhysicalName(*g) for g in gmsh.model.getPhysicalGroups()}
        tags = [e for d, i in gmsh.model.getEntities(3) for q in gmsh.model.mesh.getElements(d, i)[1] for e in q]
        volume = sum(gmsh.model.mesh.getElementQualities(tags, "volume"))
    assert {"BORE", "MAT1"} <= names
    assert volume == pytest.approx(0.75 * pi, rel=1e-4)
    v = run("IGESIN,model,iges\nVSUM\n*GET,V,VOLU,0,VOLU")
    assert v.par.vars["V"] == pytest.approx(0.75 * pi, rel=1e-6)
