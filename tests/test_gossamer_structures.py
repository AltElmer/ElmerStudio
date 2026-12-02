"""Gossamer structures, issue #8: prestress and geometric nonlinearity of Solid Mechanics, against closed forms.

Prestressed eigenfrequencies and linear buckling (Elmer StressSolve: a static pass with the loads, then the
eigenproblem with the geometric stiffness of that stress).  A pin-ended slender beam of length L, depth h, modelled as
a plane-stress solid (nu = 0) and cut at mid-span (a symmetry plane, so the odd modes n = 1, 3, 5 remain), carries an
axial stress s.  For the n-th mode

    w_n^2 = (n pi/L)^4 E I/(rho A) + (n pi/L)^2 s/rho          (tension s > 0 raises it, compression lowers it)

and the Euler column buckles at P_cr = pi^2 E I/L^2, i.e. at the load factor lambda_n = n^2 s_cr/s.

Geometric nonlinearity (Elmer ElasticSolve, Large Deflection: Green-Lagrange strain, Saint Venant-Kirchhoff).  A bar
with nu = 0 stretched by the nominal traction P has lambda stretch and nominal stress P = (E/2) lambda (lambda^2 - 1)
(a cubic: linear theory, u/L = P/E, is wrong by 87 % at lambda = 1.5); a follower pressure beta on a block fixes
(lambda^2 - 1)/2 = beta/E; a cantilever under a dead tip load follows the elastica (Bisshopp and Drucker).
"""
import math
import tempfile

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.nastran.deck import check_model
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner

# --------------------------------------------------------------------------- prestressed beam
L, H, E, RHO = 1.0, 0.02, 200e9, 7850.0
EI_RHOA = E * H ** 2 / 12 / RHO                      # EI/(rho A) per unit depth
SIG = 3e7                                            # axial stress, 0.46 of the Euler stress
SIG_CR = math.pi ** 2 * E * H ** 2 / 12 / L ** 2     # Euler buckling stress of the pin-ended column


KAPPA, G = 5 / 6, E / 2                              # shear coefficient of a rectangle, shear modulus (nu = 0)


def w2_euler(n, s):
    """Euler-Bernoulli beam with the axial stress s (tension > 0): bending term plus string term."""
    return (n * math.pi / L) ** 4 * EI_RHOA + (n * math.pi / L) ** 2 * s / RHO


def w2(n, s):
    """The same with the shear flexibility and rotary inertia of a Timoshenko beam to first order: a solid beam of
    depth L/50 is 0.1 % softer in mode 1 and 2.8 % in mode 5 than the Euler-Bernoulli beam."""
    return w2_euler(n, s) / (1 + (n * math.pi / L) ** 2 * (H ** 2 / 12) * (1 + E / (KAPPA * G)))


def sigma_euler(n):
    """Buckling stress of the n-th mode of the pin-ended column, with the shear flexibility (Engesser)."""
    se = n ** 2 * SIG_CR
    return se / (1 + se / (KAPPA * G))


def beam(analysis, stress, nx=100, ny=4, extra=""):
    """Half of the pin-ended beam: pinned (u_y = 0) at x = 0, symmetry plane at x = L/2, the axial stress *stress*
    (tension > 0) applied to the face x = 0."""
    m = B.new_model("2D", ["solid"], "eigen")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(L / 2), h=str(H))
    geo = build_geometry(m, display=False)
    sm = m.component.child("physics.solid")
    sm.props.update(plane="stress", disc="2", solver_extra=extra)
    sm.child("solid.lemm").props.update(E_src="user", E=f"{E!r}[Pa]", nu_src="user", nu="0",
                                        rho_src="user", rho=f"{RHO!r}[kg/m^3]")
    left, right = geo.select("boundary", xmax=0), geo.select("boundary", xmin=L / 2)
    B.add_feature(m, sm, "solid.disp", left, onx=False, ony=True, uy="0")
    B.add_feature(m, sm, "solid.roller", right)
    B.add_feature(m, sm, "solid.bload", left, Fx=f"{-stress!r}")         # Fx > 0 pushes into the beam
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    sides = geo.select("boundary", ymax=0) + geo.select("boundary", ymin=H)
    B.add_feature(m, mesh, "mesh.distribution", sides, n=nx)
    B.add_feature(m, mesh, "mesh.distribution", left + right, n=ny)
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    step.props.update(analysis=analysis, neig=4)
    return m, geo, st, step


def solve(m, geo, st, elmer):
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_gos_"), elmer).run()
    return [bind_results(m, Solution(f), geo) for f in folders]


def eigenvalues(analysis, stress, elmer, **kw):
    m, geo, st, _step = beam(analysis, stress, **kw)
    return list(solve(m, geo, st, elmer)[-1].meta["eigen"])


# ------------------------------------------------------------- SIF (no solver needed)
def sif_text(analysis, stress=SIG, **kw):
    m, geo, st, step = beam(analysis, stress, **kw)
    res = build_sif(m, st, step, geo, 100)
    return res.text, res


def test_sif_keywords_follow_the_analysis():
    t, res = sif_text("modal")
    assert "Geometric Stiffness" not in t and "Stability Analysis" not in t
    t, res = sif_text("prestress")
    assert "Geometric Stiffness = Logical True" in t and "Stability Analysis" not in t
    assert "Eigen Analysis = Logical True" in t and res.meta["analysis"] == "prestress"
    t, res = sif_text("buckling")
    assert "Stability Analysis = Logical True" in t and "Geometric Stiffness" not in t
    assert res.meta["analysis"] == "buckling"


def bc_block(text, number):
    start = text.index(f"Boundary Condition {number}")
    return text[start:text.index("End", start)]


def test_a_constraint_and_a_load_on_one_boundary_apply_together():
    """The pin and the pull both act on the face x = 0, in either order; a later load replaces the earlier load but not the
    constraint, and the other way round."""
    text, _res = sif_text("prestress", 3e7)
    bc = bc_block(text, 1)
    assert "Displacement 2 = Real 0.0" in bc and "Force 1 = Real -30000000.0" in bc
    m, geo, st, step = beam("prestress", 3e7)
    sm = m.component.child("physics.solid")
    pin, pull = [f for f in sm.children if f.kind in ("solid.disp", "solid.bload")]
    sm.children.remove(pin)
    sm.children.append(pin)                                            # the load first, then the constraint
    bc = bc_block(build_sif(m, st, step, geo, 100).text, 1)
    assert "Displacement 2 = Real 0.0" in bc and "Force 1 = Real -30000000.0" in bc
    B.add_feature(m, sm, "solid.bload", pull.selection.entities, Fx="7")      # a later load replaces the first
    bc = bc_block(build_sif(m, st, step, geo, 100).text, 1)
    assert "Force 1 = Real 7.0" in bc and "30000000" not in bc and "Displacement 2 = Real 0.0" in bc


def test_prestress_without_any_load_warns():
    m, geo, st, step = beam("prestress", SIG)
    sm = m.component.child("physics.solid")
    for f in list(sm.children):
        if f.kind == "solid.bload":
            f.enabled = False
    res = build_sif(m, st, step, geo, 100)
    assert any("geometric stiffness is zero" in w for w in res.meta["warnings"])


def test_nastran_backend_refuses_prestress():
    m, _geo, st, step = beam("prestress", SIG)
    assert "prestressed or buckling" in check_model(m, st)
    step.props["analysis"] = "modal"
    assert check_model(m, st) is None


def test_buckling_load_factors_are_read_from_the_stability_log():
    """Elmer lists the load factors of a stability analysis as StabEigenSolve lines (not EigenSolve): both formats
    are read, and the solution's frames carry the load factor in place of a frequency."""
    from elmerstudio.core.elmer import RunState
    run = RunState()
    for line in ("StabEigenSolve: Computed Eigen Values:",
                 "StabEigenSolve:            1               (65.723905744328420,0.0000000000000000)",
                 "StabEigenSolve:            2               (-586.28974225367210,0.0000000000000000)",
                 "StabEigenSolve: --------------------------------"):
        run.feed(line)
    assert run.eigen == [65.72390574432842, -586.2897422536721]
    modal = RunState()
    modal.feed("EigenSolve: Computed Eigen Values:")
    modal.feed("EigenSolve:    1:  (82632.99, 0.0)")
    assert modal.eigen == [82632.99]


# ------------------------------------------------------------- prestressed eigenfrequencies
def test_tension_raises_and_compression_lowers_the_frequencies(elmer):
    """w_n^2 of the pin-ended beam under the stress s = +-30 MPa (0.46 of the Euler stress) for modes 1, 3, 5.
    The shift the stress causes is the string term (n pi/L)^2 s/rho to 1e-3 (measured: 1e-5 on the 100 x 4
    quadratic mesh), and each frequency matches the Timoshenko beam to 2e-3 (measured 0.09 % at most: the beam
    formula is first order in the shear flexibility).  Controls: the plain eigenfrequency study ignores the same
    load, and a prestressed study without load equals the plain one."""
    plain = eigenvalues("modal", 0.0, elmer)
    assert plain == pytest.approx(eigenvalues("modal", SIG, elmer), rel=1e-9)
    assert plain == pytest.approx(eigenvalues("prestress", 0.0, elmer), rel=1e-9)
    ten, com = eigenvalues("prestress", SIG, elmer), eigenvalues("prestress", -SIG, elmer)
    for i, n in enumerate((1, 3, 5)):
        shift_th = (n * math.pi / L) ** 2 * SIG / RHO
        assert ten[i] - plain[i] == pytest.approx(shift_th, rel=1e-3), n
        assert plain[i] - com[i] == pytest.approx(shift_th, rel=1e-3), n
        assert ten[i] > plain[i] > com[i]
        assert plain[i] == pytest.approx(w2(n, 0.0), rel=2e-3), n
        assert ten[i] == pytest.approx(w2(n, SIG), rel=2e-3), n
        assert com[i] == pytest.approx(w2(n, -SIG), rel=2e-3), n
    # the string-term shift is far larger than the beam-theory error, so the comparison can fail: it is 46 %
    # of omega^2 for mode 1, where the Euler-Bernoulli and Timoshenko values differ by 0.1 %
    assert (ten[0] - plain[0]) / plain[0] > 0.4


def test_prestress_results_do_not_depend_on_the_mesh(elmer):
    """Mode 1 under tension on three meshes (25 x 2, 50 x 2, 100 x 4 quadratic elements): within 2e-3 of the
    Timoshenko beam on each, and the coarsest and the finest agree to 1e-3 of omega^2 (measured 3e-5)."""
    got = [eigenvalues("prestress", SIG, elmer, nx=nx, ny=ny)[0] for nx, ny in ((25, 2), (50, 2), (100, 4))]
    for g in got:
        assert g == pytest.approx(w2(1, SIG), rel=2e-3)
    assert abs(got[0] - got[-1]) < 1e-3 * got[-1]
    lam = [eigenvalues("buckling", -1e6, elmer, nx=nx, ny=ny)[0] for nx, ny in ((25, 2), (50, 2), (100, 4))]
    assert abs(lam[0] - lam[-1]) < 1e-3 * lam[-1]


def test_buckling_load_factors_are_the_euler_loads(elmer):
    """The load factor times the applied stress is the Euler stress of the pin-ended column with its shear
    flexibility (Engesser): mode 1 to 1e-3 (measured 3e-4), modes 3 and 5 to 5e-3 and 1e-2 (measured 2.9e-3 and
    7.8e-3: the beam formula is first order in h/wavelength, and the 100 x 4 and 200 x 4 meshes agree to 1e-5).
    Reversing the load gives the same factors with the opposite sign: tension cannot buckle a column."""
    s = 1e6
    m, geo, st, _step = beam("buckling", -s)       # compression: the stress is negative
    sol = solve(m, geo, st, elmer)[-1]
    lam = sol.meta["eigen"]
    assert [fr.value for fr in sol.frames] == pytest.approx(lam) and sol.frames[0].label.startswith("load factor=")
    for i, (n, tol) in enumerate(((1, 1e-3), (3, 5e-3), (5, 1e-2))):
        assert lam[i] * s == pytest.approx(sigma_euler(n), rel=tol), n
    # the plain Euler-Bernoulli stress is off by 0.11 % in mode 1 and 2.8 % in mode 5: Engesser is the better model
    assert abs(lam[0] * s - SIG_CR) > abs(lam[0] * s - sigma_euler(1))
    rev = eigenvalues("buckling", s, elmer)
    assert rev[:3] == pytest.approx([-x for x in lam[:3]], rel=1e-9)
