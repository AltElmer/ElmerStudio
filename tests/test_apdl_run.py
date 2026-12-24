"""APDL input files run from the first line to the last; the solved ones are compared with exact solutions."""
import math

import numpy as np
import pytest

from elmerstudio.core.apdl import Session
from elmerstudio.core.apdl.cli import coverage
from elmerstudio.core.elmer import find_elmer

needs_elmer = pytest.mark.skipif(find_elmer() is None, reason="Elmer not installed")
# The commands that still stop a run.  This number may only go down: every command is to be carried out.
NOT_SUPPORTED_AT_MOST = 1134


def run(tmp_path, text, **kw):
    out = []
    s = Session(str(tmp_path / "run"), str(tmp_path), out.append, **kw)
    s.run_text(text, "t.inp")
    s.printed = out
    return s


def block(et, nx, ny, x0, y0, length, height):
    return f"""/PREP7
{et}
MP,EX,1,2E11 $ MP,PRXY,1,0.3 $ MP,DENS,1,7800
*DO,J,0,{ny}
  *DO,I,0,{nx}
    N,1+I+J*100,{x0}+I*{length}/{nx},{y0}+J*{height}/{ny}
  *ENDDO
*ENDDO
E,1,2,102,101
EGEN,{nx},1,1
EGEN,{ny},100,1,{nx}
"""


def test_every_command_has_a_state_and_the_open_ones_only_shrink():
    c = coverage()
    assert sum(c.values()) >= 1450
    assert c["not supported"] <= NOT_SUPPORTED_AT_MOST


def test_language(tmp_path):
    s = run(tmp_path, """*DIM,A,ARRAY,5
*VFILL,A(1),RAMP,2,2
*VSCFUN,TOTAL,SUM,A(1)
*CREATE,TWICE,mac
RES=ARG1*2
*END
TWICE,21
N_=0
*DO,I,1,10
  *IF,MOD(I,2),EQ,0,CYCLE
  *IF,I,GT,7,EXIT
  N_=N_+I
*ENDDO
*DIM,T,TABLE,3
T(1,0)=0,10,20
T(1,1)=100,200,400
V=T(15)
*CFOPEN,out,txt
*VWRITE,A(1),SEQU
(F6.1,F4.0)
*CFCLOS
""")
    p = s.par.vars
    assert not s.errors
    assert (p["TOTAL"], p["RES"], p["N_"], p["V"]) == (30, 42, 16, 300)
    assert (tmp_path / "run" / "out.txt").read_text().splitlines()[1] == "   4.0  2."


def test_an_error_refuses_the_solve_and_nothing_is_dropped(tmp_path):
    s = run(tmp_path, block("ET,1,PLANE182", 2, 1, 0, 0, 1, 1) + "D,1,ALL\nTBFT,EADD,1\nNOSUCH,1\nSOLVE\n")
    text = " ".join(str(d) for d in s.errors)
    assert "TBFT is not supported" in text and "NOSUCH is not an APDL command" in text and "SOLVE did not run" in text
    assert not s.solutions


def test_a_deck_cannot_leave_its_folder_or_run_programs(tmp_path):
    s = run(tmp_path, "*CFOPEN,../../evil,txt\n/SYS,echo hello\n")
    assert len(s.errors) == 2 and not (tmp_path.parent / "evil.txt").exists()


@needs_elmer
def test_bar_with_thickness(tmp_path):
    s = run(tmp_path, block("ET,1,PLANE182,,,3\nR,1,0.01", 8, 2, 0, 0, 2.0, 0.5) + """NSEL,S,LOC,X,0
D,ALL,UX,0
NSEL,R,LOC,Y,0
D,ALL,UY,0
NSEL,S,LOC,X,2
SF,ALL,PRES,-1E6
ALLSEL
/SOLU
SOLVE
/POST1
SET,LAST
*GET,U,NODE,NODE(2,0,0),U,X
NSORT,S,EQV
*GET,SMAX,SORT,,MAX
*GET,R,NODE,1,RF,FX
NSEL,S,LOC,X,0
FSUM
*GET,FT,FSUM,,ITEM,FX
""")
    p = s.par.vars
    assert not s.errors, s.errors
    assert p["U"] == pytest.approx(1e-5, rel=1e-9)
    assert p["SMAX"] == pytest.approx(1e6, rel=1e-6)
    assert p["R"] == pytest.approx(-1250, rel=1e-6) and p["FT"] == pytest.approx(-5000, rel=1e-6)


@needs_elmer
def test_thick_cylinder(tmp_path):
    s = run(tmp_path, block("ET,1,PLANE182,,,1", 40, 2, 1, 0, 1.0, 0.05) + """D,ALL,UY,0
NSEL,S,LOC,X,1
SF,ALL,PRES,1E6
ALLSEL
SOLVE
*GET,U,NODE,1,U,X
*GET,HOOP,NODE,1,S,Z
""")
    a, b = 1e6 / 3, 4e6 / 3                              # Lame, radii 1 and 2
    assert s.par.vars["U"] == pytest.approx(1.3 / 2e11 * (0.4 * a + b), rel=1e-3)
    assert s.par.vars["HOOP"] == pytest.approx(a + b, rel=0.02)


@needs_elmer
def test_axisymmetric_force_is_the_total_over_the_circle(tmp_path):
    s = run(tmp_path, block("ET,1,PLANE182,,,1", 4, 4, 0, 0, 1.0, 2.0) + "NSEL,S,LOC,Y,0\nD,ALL,UY,0\nALLSEL\nF,403,FY,1000\nSOLVE\n")
    assert not s.errors, s.errors
    assert s.solutions[0].reaction[:, 1].sum() == pytest.approx(-1000, rel=1e-6)


@needs_elmer
def test_longitudinal_modes_of_a_bar(tmp_path):
    """Plane stress with UY held is a rod with the modulus E/(1-nu^2): f = c/(4L), 3c/(4L)."""
    s = run(tmp_path, block("ET,1,PLANE182", 40, 1, 0, 0, 2.0, 0.05) + """D,ALL,UY,0
NSEL,S,LOC,X,0
D,ALL,UX,0
ALLSEL
/SOLU
ANTYPE,MODAL
MODOPT,LANB,2
SOLVE
*GET,F1,MODE,1,FREQ
*GET,F2,MODE,2,FREQ
""")
    assert not s.errors, s.errors
    f = math.sqrt(2e11 / 0.91 / 7800) / 8
    assert s.par.vars["F1"] == pytest.approx(f, rel=1e-3) and s.par.vars["F2"] == pytest.approx(3 * f, rel=3e-3)
    r = s.solutions[0]
    x = r.problem.xyz[:, 0]
    for k, shape in enumerate(r.shapes):                  # sin((2k+1) pi x / 2L), of either sign
        exact, got = np.sin((2 * k + 1) * np.pi * x / 4), shape[:, 0]
        assert abs(exact @ got) / (np.linalg.norm(exact) * np.linalg.norm(got)) > 0.9999


BRICKS = """/PREP7
ET,1,{name}
MP,EX,1,2E11 $ MP,PRXY,1,0 $ MP,DENS,1,7800
*DO,K,0,4
  N,1+K*10,0,0,K*0.5 $ N,2+K*10,1,0,K*0.5 $ N,3+K*10,1,1,K*0.5 $ N,4+K*10,0,1,K*0.5
*ENDDO
E,{nodes}
EGEN,4,10,-1
NSEL,S,LOC,Z,0
D,ALL,ALL
"""


@needs_elmer
@pytest.mark.parametrize("name,nodes", [("SOLID185", "1,2,3,4,11,12,13,14"), ("SOLID45", "1,2,3,3,11,12,13,13")])
def test_3d_column_under_pressure_and_its_weight(tmp_path, name, nodes):
    """Without Poisson's ratio a column is a rod: bricks and collapsed bricks (wedges) give the exact end displacement."""
    if name == "SOLID45":                                # the second half of every brick
        extra = "ESEL,ALL\nE,1,3,4,4,11,13,14,14\nEGEN,4,10,-1\n"
    else:
        extra = ""
    s = run(tmp_path, BRICKS.format(name=name, nodes=nodes) + extra + """NSEL,S,LOC,Z,2
SF,ALL,PRES,1E6
ALLSEL
SOLVE
*GET,UP,NODE,41,U,Z
SFDELE,ALL,PRES
ACEL,0,0,9.81
SOLVE
*GET,UG,NODE,41,U,Z
*GET,R,NODE,1,RF,FZ
NSEL,S,LOC,Z,0
FSUM
*GET,W,FSUM,,ITEM,FZ
""")
    assert not s.errors, s.errors
    p = s.par.vars
    assert p["UP"] == pytest.approx(-1e6 * 2 / 2e11, rel=1e-6)
    assert p["UG"] == pytest.approx(-7800 * 9.81 * 2 ** 2 / 2 / 2e11, rel=1e-6)
    assert s.solutions[1].reaction[:, 2].sum() == pytest.approx(7800 * 9.81 * 2, rel=1e-6)
