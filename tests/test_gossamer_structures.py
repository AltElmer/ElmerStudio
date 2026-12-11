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

import numpy as np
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


@pytest.mark.parametrize("analysis", ["prestress", "buckling"])
def test_axisymmetric_prestress_and_buckling_are_refused_with_a_message(analysis):
    """Elmer's StressSolve stops with "Only cartesian coordinate system is allowed" for Geometric Stiffness and for
    Stability Analysis in an axisymmetric model; the SIF is refused up front, the plain analysis is still written."""
    from elmerstudio.core.sif import SifError
    m, geo, st, step = beam(analysis, SIG)
    m.component.props["sdim"] = "2Daxi"
    with pytest.raises(SifError, match="axisymmetric"):
        build_sif(m, st, step, geo, 100)
    step.props["analysis"] = "modal"
    assert "Geometric Stiffness" not in build_sif(m, st, step, geo, 100).text


def test_eigenfrequency_shift_is_not_used_for_buckling_load_factors():
    """The shift is a frequency, written as (2 pi f)^2 for Eigen System Shift; a load factor has no such shift."""
    from elmerstudio.core.model import node_type
    shift = next(p for p in node_type("study.eigen").props if p.key == "shift")
    assert shift.visible({"analysis": "modal"}) and shift.visible({"analysis": "prestress"})
    assert not shift.visible({"analysis": "buckling"})
    for analysis, expected in (("modal", True), ("prestress", True), ("buckling", False)):
        m, geo, st, step = beam(analysis, SIG)
        step.props["shift"] = "100"
        text = build_sif(m, st, step, geo, 100).text
        assert ("Eigen System Shift" in text) is expected, analysis
        if expected:
            assert f"Eigen System Shift = Real {(2 * math.pi * 100) ** 2:.6f}" in text

def test_nastran_backend_refuses_prestress_and_nonlinear_geometry():
    m, _geo, st, step = beam("prestress", SIG)
    assert "prestressed or buckling" in check_model(m, st)
    step.props["analysis"] = "modal"
    assert check_model(m, st) is None
    m.component.child("physics.solid").props["nlgeom"] = True
    assert "geometric nonlinearity" in check_model(m, st)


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


# --------------------------------------------------------------------------- geometric nonlinearity
EN, LN = 1e6, 1.0                                         # modulus (Pa) and length of the stretched bar


def stretch_for(P):
    """Stretch lambda of the Saint Venant-Kirchhoff bar (nu = 0) under the nominal stress P: solve
    P = (E/2) lambda (lambda^2 - 1) by bisection (monotone for lambda > 1)."""
    lo, hi = 1.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0.5 * EN * mid * (mid * mid - 1) < P else (lo, mid)
    return (lo + hi) / 2


def nl_model(kind, nlgeom=True, extra=""):
    """kind 'bar': a bar (2D, plane strain, nu = 0) fixed in x at x = 0 and pulled by the nominal traction
    Fx = P_load*lam at x = LN; 'block': a quarter block with symmetry planes x = 0, y = 0 and the pressure
    p = -P_load*lam on x = LN and y = LN (p < 0 pulls).  lam is a parameter, ramped by a Parametric Sweep."""
    m = B.new_model("2D", ["solid"], "stationary")
    m.global_defs.child("params").props["table"] = [{"name": "lam", "expr": "1", "descr": "load factor"}]
    w, h = (LN, 0.1) if kind == "bar" else (LN, LN)
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(w), h=str(h))
    geo = build_geometry(m, display=False)
    sm = m.component.child("physics.solid")
    sm.props.update(nlgeom=nlgeom, solver_extra=extra)
    sm.child("solid.lemm").props.update(E_src="user", E=f"{EN!r}[Pa]", nu_src="user", nu="0",
                                        rho_src="user", rho="1000")
    left, right = geo.select("boundary", xmax=0), geo.select("boundary", xmin=w)
    bottom, top = geo.select("boundary", ymax=0), geo.select("boundary", ymin=h)
    B.add_feature(m, sm, "solid.disp", left, onx=True, ux="0")
    B.add_feature(m, sm, "solid.disp", bottom, onx=False, ony=True, uy="0")
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.mapped", mesh)
    B.add_feature(m, mesh, "mesh.distribution", bottom + top, n=4)
    B.add_feature(m, mesh, "mesh.distribution", left + right, n=2)
    return m, sm, geo, right, top


def ramp(m, st, values):
    m.create("study.sweep", st, index=0, pname="lam", pvalues=" ".join(f"{v!r}" for v in values), punit="")


def tip_u(sol, x=None, axis=0):
    xs = sol.topo.nodes[:, 0] * sol.scale
    on = np.isclose(xs, xs.max() if x is None else x, atol=1e-9)
    assert on.sum() >= 3
    return float(np.mean(sol.evaluate("u" if axis == 0 else "v", 0)[on]))


def test_uniaxial_stretch_follows_the_saint_venant_kirchhoff_law(elmer):
    """Nominal traction ramped to P = (E/2) 1.5 (1.5^2 - 1) = 0.9375 E (stretch 1.5) in five steps: u(L)/L = lambda - 1
    from the cubic.  A uniform deformation is represented exactly on any mesh, so the tolerance is the Newton one
    (1e-9) with margin: 1e-6.  Control: the small-strain model gives u/L = P/E, 87 % high at the last step."""
    factors = [0.2, 0.4, 0.6, 0.8, 1.0]
    pmax = 0.5 * EN * 1.5 * (1.5 ** 2 - 1)
    m, sm, geo, right, _top = nl_model("bar")
    B.add_feature(m, sm, "solid.bload", right, Fx=f"{pmax!r}*lam")
    ramp(m, m.studies()[0], factors)
    sols = solve(m, geo, m.studies()[0], elmer)
    assert len(sols) == len(factors)
    for f, sol in zip(factors, sols):
        assert tip_u(sol) / LN == pytest.approx(stretch_for(f * pmax) - 1, rel=1e-6, abs=1e-9), f
    assert stretch_for(pmax) == pytest.approx(1.5, rel=1e-12)
    lin = nl_model("bar", nlgeom=False)
    B.add_feature(lin[0], lin[1], "solid.bload", lin[3], Fx=f"{pmax!r}")
    u_lin = tip_u(solve(lin[0], lin[2], lin[0].studies()[0], elmer)[-1]) / LN
    assert u_lin == pytest.approx(pmax / EN, rel=1e-6)
    assert u_lin > 1.8 * 0.5                                                  # 0.9375 against the exact 0.5


def test_follower_pressure_on_a_block(elmer):
    """A quarter block under the pressure p on its two free faces, uniformly stretched by lambda in x and y: the
    Cauchy stress equals the follower pressure, so S = -p and (lambda^2 - 1)/2 = -p/E.  Inflation (p = -E/2, the
    pressure pulling outward) gives lambda = sqrt(2), where a pressure that kept its reference direction would give
    1.3247 (the root of lambda^3 - lambda = 1) and the small-strain model 1.5; a light push (p = 0.05 E) gives
    sqrt(0.9).  Every load step agrees to 1e-6: a uniform field is exact on any mesh.  Elmer's iteration does not
    converge for a push beyond about 0.07 E (documented limitation), and the study then stops with an error."""
    steps = [0.25, 0.5, 0.75, 1.0]
    for p_over_e in (-0.5, -0.25, 0.05):
        m, sm, geo, right, top = nl_model("block")
        B.add_feature(m, sm, "solid.bload", right + top, type="pressure", p=f"{p_over_e * EN!r}*lam")
        ramp(m, m.studies()[0], steps)
        sols = solve(m, geo, m.studies()[0], elmer)
        for f, sol in zip(steps, sols):
            lam = math.sqrt(1 - 2 * f * p_over_e)
            assert tip_u(sol) / LN == pytest.approx(lam - 1, rel=1e-6), (p_over_e, f)
    assert math.sqrt(2) - 1 != pytest.approx(1.3247 - 1, rel=0.05)         # follower and fixed-direction differ
    assert math.sqrt(2) - 1 != pytest.approx(0.5, rel=0.05)                # follower and small strain differ


def elastica_tip(alpha, n=4000):
    """Tip of a cantilever of unit length under a vertical dead tip load, alpha = P L^2/EI (Bisshopp and Drucker):
    theta'' = -alpha cos(theta), theta(0) = 0, theta'(1) = 0, by RK4 shooting on theta'(0) (bisection).
    Returns (downward deflection, horizontal shortening)."""
    def shoot(c):
        y = np.array([0.0, c, 0.0, 0.0])           # theta, theta', x, y (downward)
        f = lambda v: np.array([v[1], -alpha * math.cos(v[0]), math.cos(v[0]), math.sin(v[0])])
        hs = 1.0 / n
        for _ in range(n):
            k1 = f(y); k2 = f(y + hs / 2 * k1); k3 = f(y + hs / 2 * k2); k4 = f(y + hs * k3)
            y = y + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y
    lo, hi = 0.0, 10.0 * alpha
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if shoot(mid)[1] > 0 else (mid, hi)    # theta'(1) > 0: the guess was too big
    y = shoot((lo + hi) / 2)
    return y[3], 1.0 - y[2]


def test_cantilever_large_rotation_follows_the_elastica(elmer):
    """A slender cantilever (L/h = 40, plane strain, nu = 0) under the dead tip load alpha = P L^2/EI = 2, ramped in
    five steps, turns the tip by about 40 degrees: tip deflection 0.4935 L, shortening 0.1606 L (elastica), where
    linear beam theory gives alpha/3 = 0.667 L and no shortening.  The solid model adds shear flexibility and
    discretization error: the 40 x 2, 80 x 4 and 160 x 6 quadratic meshes give 0.493718, 0.493735 and 0.493736 (1e-5
    apart, so the mesh error is gone) against the elastica's 0.493457, i.e. 0.06 % on the deflection and 0.1 % on
    the shortening are the model's own (shear flexibility): the tolerances are 2e-3 and 5e-3.  Control: with the
    small-strain model the same load gives alpha/3 (35 % high)."""
    alpha, h = 2.0, LN / 40
    P = alpha * EN * h ** 3 / 12 / LN ** 2                   # tip load per unit depth
    want_v, want_u = elastica_tip(alpha)
    assert want_v == pytest.approx(0.4935, abs=5e-4) and want_u == pytest.approx(0.1606, abs=2e-4)

    def cantilever(nlgeom):
        m = B.new_model("2D", ["solid"], "stationary")
        m.global_defs.child("params").props["table"] = [{"name": "lam", "expr": "1", "descr": "load factor"}]
        m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(LN), h=str(h))
        geo = build_geometry(m, display=False)
        sm = m.component.child("physics.solid")
        sm.props.update(nlgeom=nlgeom, disc="2")
        sm.child("solid.lemm").props.update(E_src="user", E=f"{EN!r}[Pa]", nu_src="user", nu="0",
                                            rho_src="user", rho="1000")
        left, right = geo.select("boundary", xmax=0), geo.select("boundary", xmin=LN)
        B.add_feature(m, sm, "solid.fixed", left)
        B.add_feature(m, sm, "solid.bload", right, Fy=f"-{P / h!r}*lam")
        mesh = m.component.child("mesh")
        mesh.props["sequence"] = "user"
        m.create("mesh.mapped", mesh)
        B.add_feature(m, mesh, "mesh.distribution", geo.select("boundary", ymax=0) + geo.select("boundary", ymin=h), n=80)
        B.add_feature(m, mesh, "mesh.distribution", left + right, n=4)
        return m, geo

    m, geo = cantilever(True)
    ramp(m, m.studies()[0], [0.2, 0.4, 0.6, 0.8, 1.0])
    sol = solve(m, geo, m.studies()[0], elmer)[-1]
    v, u = -tip_u(sol, axis=1), -tip_u(sol, axis=0)
    assert v / LN == pytest.approx(want_v, rel=2e-3)
    assert u / LN == pytest.approx(want_u, rel=5e-3)
    m, geo = cantilever(False)
    lin = solve(m, geo, m.studies()[0], elmer)[-1]
    assert -tip_u(lin, axis=1) / LN == pytest.approx(alpha / 3, rel=2e-3)
    assert abs(tip_u(lin, axis=0)) < 1e-6 * LN                    # no shortening in the small-strain model
