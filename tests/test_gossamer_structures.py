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

from elmerstudio.core import builder as B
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
