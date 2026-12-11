"""Elmer Tutorial 12: capacitance matrix of two balls with Electric Infinity BC.

Verifies that ``es.terminal`` (Capacitance Body) and ``es.infinity`` (Electric Infinity BC)
boundary features are wired into the generated ``.sif`` (``Calculate Capacitance Matrix =
True`` on ``StatElecSolver``, ``Electric Infinity BC = True`` on the infinity boundary),
that the model solves, and that the computed capacitance matrix matches the exact solution for two
spheres in free space (the bispherical-coordinate series, computed in this file and independent of the
code under test; normalised by ε₀). Elmer writes the matrix as capacitance of each body to ground on the
diagonal and the (positive) mutual capacitance off the diagonal; for a = 0.5 m, d = 2 m:

- C̃₁₁ = C̃₂₂ = 5.0428  (each sphere with both at the same potential)
- C̃₁₂ = 1.6917        (mutual capacitance)

Includes a negative control: a model without terminals must not request a capacitance matrix.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.examples import capacitance_matrix
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.results import Solution
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import StudyRunner

import gmsh


# Fixture to create the wide STEP file once per test session
@pytest.fixture(scope="session")
def wide_step_path(tmp_path_factory):
    """Create a STEP file with balls at x = +/- 2 m (distance 4 m apart)."""
    tmpdir = tmp_path_factory.mktemp("cad")
    step_path = tmpdir / "capacitance_two_balls_wide.step"
    from elmerstudio.core.gmsh_session import session
    with session("wide_step"):
        gmsh.option.setString('Geometry.OCCTargetUnit', 'M')
        outer = gmsh.model.occ.addSphere(0, 0, 0, 5)
        ball1 = gmsh.model.occ.addSphere(-2, 0, 0, 0.5)
        ball2 = gmsh.model.occ.addSphere(2, 0, 0, 0.5)
        gmsh.model.occ.cut([(3, outer)], [(3, ball1), (3, ball2)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(step_path))
    return str(step_path)


def two_spheres_in_free_space(radius: float, distance: float, terms: int = 200) -> tuple[float, float]:
    """Exact capacitances of two equal conducting spheres in free space, normalised by ε₀ (= 1), in the form
    Elmer writes them: (capacitance of one sphere to ground with both at the same potential, mutual capacitance).

    Bispherical coordinates, cosh α = distance / (2 radius) (Smythe, Static and Dynamic Electricity, sect. 5.08):
    both at +V:  C = 4π a sinh α Σ (-1)^(n-1) / sinh(nα)        (n = 1, 2, ...)
    mutual:      C12 = 4π a sinh α Σ 1 / sinh(nα), n even
    A far-apart sphere gives 4π a, the isolated sphere."""
    alpha = np.arccosh(distance / (2 * radius))
    n = np.arange(1, terms + 1)
    inv = 1 / np.sinh(n * alpha)
    prefactor = 4 * np.pi * radius * np.sinh(alpha)
    return float(prefactor * np.sum(inv * (-1.0) ** (n - 1))), float(prefactor * np.sum(inv[1::2]))


# Exact values for the model (a = 0.5 m, centres 2 m apart): 5.0428 and 1.6917.
REF_C11, REF_C12 = two_spheres_in_free_space(0.5, 2.0)
# Tolerances from a mesh-convergence study (hmax 1.0 -> 0.125 m, geometry in m): C11 5.0509 -> 5.0423,
# C12 1.6787 -> 1.6714, below hmax = 0.25 m the matrix moves by < 0.1 %. The model stands the free space
# in by an outer sphere of R = 5 m with an Electric Infinity BC; against the exact solution that leaves
# self +0.02 % and mutual -1.1 % (observed at hmax = 0.25 m). The self term is tight (0.5 %);
# the mutual term gets 1.5 % (as before).
TOL_C11 = 0.005
TOL_C12 = 0.015


def _run_capacitance_model(elmer):
    """Build, mesh, solve the capacitance-two-balls model; return (sif_text, solution, solution_dir)."""
    m = capacitance_matrix()
    st = m.studies()[0]
    geo = build_geometry(m, display=False)
    mesh = build_mesh(m)
    sif = build_sif(m, st, st.children[0], geo, len(mesh.nodes))
    run_dir = Path(tempfile.mkdtemp(prefix="es_cap_"))
    folders = StudyRunner(m, st, run_dir, elmer).run()
    sol_dir = Path(folders[-1])
    sol = Solution(sol_dir)
    return sif.text, sol, sol_dir


def _read_capacitance_matrix(run_dir: Path) -> np.ndarray:
    """Read the cmatrix.dat file written by StatElecSolver (cross-check of the
    Solution.capacitance_matrix read-back)."""
    cmatrix_path = run_dir / "cmatrix.dat"
    if not cmatrix_path.exists():
        # Fallback: check in the first subdirectory (Elmer sometimes writes there)
        for sub in run_dir.iterdir():
            if sub.is_dir():
                cand = sub / "cmatrix.dat"
                if cand.exists():
                    cmatrix_path = cand
                    break
    if not cmatrix_path.exists():
        raise FileNotFoundError(f"Capacitance matrix file not found in {run_dir}")
    data = np.loadtxt(cmatrix_path)
    return data


def test_capacitance_matrix_keywords_present():
    """With es.terminal present, StatElecSolver requests Calculate Capacitance Matrix and the
    infinity boundary carries Electric Infinity BC."""
    m = capacitance_matrix()
    st = m.studies()[0]
    geo = build_geometry(m, display=False)
    mesh = build_mesh(m)
    sif = build_sif(m, st, st.children[0], geo, len(mesh.nodes))
    text = sif.text
    assert "Calculate Capacitance Matrix" in text, f"Missing 'Calculate Capacitance Matrix' in SIF:\n{text}"
    assert "Electric Infinity BC" in text, f"Missing 'Electric Infinity BC' in SIF:\n{text}"
    assert "Capacitance Matrix Filename" in text, f"Missing 'Capacitance Matrix Filename' in SIF:\n{text}"


def test_capacitance_matrix_matches_reference(elmer):
    """The two-ball model solves and the capacitance matrix matches the published series values."""
    sif_text, sol, run_dir = _run_capacitance_model(elmer)
    assert sol.meta.get("status") == "converged", sol.meta.get("diagnostics")

    # Capacitance matrix read back through the Solution API (the public contract),
    # cross-checked against cmatrix.dat written by StatElecSolver.
    C_sol = sol.capacitance_matrix
    assert C_sol is not None, "Solution has no capacitance matrix: StatElecSolver did not write cmatrix.dat"
    C_file = _read_capacitance_matrix(run_dir)
    assert C_file.shape == (2, 2), f"Expected 2x2 matrix, got {C_file.shape}"
    assert np.allclose(C_sol, C_file), \
        f"Solution.read-back does not match cmatrix.dat:\n{C_sol}\n{C_file}"
    C = C_sol

    # The matrix should be symmetric: C12 == C21
    assert C[0, 1] == pytest.approx(C[1, 0], rel=1e-6), f"Matrix not symmetric: {C}"

    # Self capacitances should be equal (by symmetry)
    assert C[0, 0] == pytest.approx(C[1, 1], rel=1e-3), f"Self capacitances differ: {C[0,0]} vs {C[1,1]}"

    # Compare with reference values (normalised by ε₀ = 1 in the model)
    # Elmer's capacitance matrix has positive off-diagonals for the mutual capacitance
    c11 = C[0, 0]
    c12 = C[0, 1]  # Elmer writes mutual capacitance as positive off-diagonal

    assert c11 == pytest.approx(REF_C11, rel=TOL_C11), \
        f"Self capacitance C11 = {c11:.4f} differs from the exact {REF_C11:.4f} by more than {TOL_C11*100}%"
    assert c12 == pytest.approx(REF_C12, rel=TOL_C12), \
        f"Mutual capacitance C12 = {c12:.4f} differs from the exact {REF_C12:.4f} by more than {TOL_C12*100}%"


def test_physical_constant_typed_as_a_number_is_written_as_a_real():
    """The Physical Constants table takes a plain number: '1' (not just Elmer's 'Real 1') must be written as a Real
    (it was written as String "1", which Elmer does not read as a constant)."""
    m = capacitance_matrix()
    for text in ("1", "Real 1", "2.5e-3"):
        m.root.child("global").child("constants").props["values"] = [
            {"name": "Permittivity of Vacuum", "expr": text, "descr": ""}]
        st = m.studies()[0]
        sif = build_sif(m, st, st.children[0], build_geometry(m, display=False), 0).text
        line = next(l for l in sif.splitlines() if l.strip().startswith("Permittivity of Vacuum"))
        assert "= Real " in line and "String" not in line, line


def _sphere_model(x_centre):
    """A sphere of radius 2 m centred at (x_centre, 0, 0) with an Electric Infinity BC on its surface."""
    m = B.new_model("3D", ["es"], "stationary")
    g = m.component.child("geometry")
    g.props["unit"] = "m"
    m.create("geom.sphere", g, index=0, tag="sph", r="2", x=str(x_centre), y="0", z="0")
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    es = m.component.child("physics.es")
    B.add_feature(m, es, "es.infinity", list(geo.numbers["boundary"]))
    st = m.studies()[0]
    return build_sif(m, st, st.children[0], geo, 0)


def test_infinity_condition_warns_when_the_boundary_is_not_centred_on_the_origin():
    """Elmer's Electric Infinity BC measures r from the origin: a sphere centred there gives no warning, the same
    sphere moved 1 m away does (negative control: the warning is not always on)."""
    assert not any("Electric Infinity" in w for w in _sphere_model(0).meta["warnings"])
    warned = [w for w in _sphere_model(1.0).meta["warnings"] if "Electric Infinity" in w]
    assert len(warned) == 1 and "not centred on the origin" in warned[0], warned


def test_the_capacitance_example_does_not_trigger_the_infinity_warning():
    m = capacitance_matrix()
    st = m.studies()[0]
    sif = build_sif(m, st, st.children[0], build_geometry(m, display=False), 0)
    assert not any("Electric Infinity" in w for w in sif.meta["warnings"]), sif.meta["warnings"]


def test_no_terminal_no_capacitance_matrix():
    """Negative control: an electrostatics model with no es.terminal must not request a
    capacitance matrix (must FAIL if it does)."""
    m = B.new_model("3D", ["es"], "stationary")
    m.root.label = "cap_no_terminal"
    g = m.component.child("geometry")
    g.props["unit"] = "m"
    m.create("geom.block", g, index=0, w="2", d="2", h="2")
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    es = m.component.child("physics.es")
    B.add_feature(m, es, "es.pot", geo.select("boundary", xmax=0), V0="1[V]")
    st = m.studies()[0]
    mesh = build_mesh(m)
    sif = build_sif(m, st, st.children[0], geo, len(mesh.nodes))
    assert "Calculate Capacitance Matrix" not in sif.text, \
        f"Negative control failed: capacitance matrix requested without terminals:\n{sif.text}"


def test_capacitance_changes_with_geometry(elmer, wide_step_path):
    """Negative control: changing the ball separation must change the mutual capacitance.
    This verifies the test is sensitive to the model geometry (not a tautology)."""
    # Build a model with larger ball separation (centres at x = +/- 2 m, distance 4 m)
    m = B.new_model("3D", ["es"], "stationary")
    m.root.label = "capacitance_two_balls_wide"
    g = m.component.child("geometry")
    g.props["unit"] = "m"
    imp = m.create("geom.import", g, index=0, tag="imp", file=wide_step_path, heal=True)
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    es = m.component.child("physics.es")
    bdy = geo.numbers["boundary"]
    areas = {b: geo.measure["boundary"][b] for b in bdy}
    outer_b = max(areas, key=areas.get)
    ball_bs = [b for b in bdy if b != outer_b]
    def cx_of_boundary(b):
        bb = np.asarray(geo.bbox_of["boundary"][b]).reshape(2, 3)
        return float((bb[0, 0] + bb[1, 0]) / 2)
    left_b = [b for b in ball_bs if cx_of_boundary(b) < 0][0]
    right_b = [b for b in ball_bs if cx_of_boundary(b) > 0][0]
    B.add_feature(m, es, "es.terminal", [left_b], **{"Capacitance Body": 1})
    B.add_feature(m, es, "es.terminal", [right_b], **{"Capacitance Body": 2})
    B.add_feature(m, es, "es.infinity", [outer_b])
    gnode = m.root.child("global")
    cnode = m.create("constants", gnode, tag="const")
    cnode.props["values"] = [{"name": "Permittivity of Vacuum", "expr": "Real 1", "descr": "Normalised capacitance C~ = C/ε₀"}]
    
    st = m.studies()[0]
    mesh = build_mesh(m)
    sif = build_sif(m, st, st.children[0], geo, len(mesh.nodes))
    run_dir = Path(tempfile.mkdtemp(prefix="es_cap_wide_"))
    folders = StudyRunner(m, st, run_dir, elmer).run()
    sol_dir = Path(folders[-1])
    sol = Solution(sol_dir)
    assert sol.meta.get("status") == "converged", sol.meta.get("diagnostics")

    C_wide = sol.capacitance_matrix
    assert C_wide is not None, "Wide model: StatElecSolver did not write cmatrix.dat"
    c12_wide = C_wide[0, 1]
    
    # balls at x = +/-2 (distance 4): the exact mutual capacitance is 0.7983. The balls are nearer the outer
    # sphere here, so the infinity condition costs more: -6 % observed, 10 % allowed.
    _c11_exact, c12_exact = two_spheres_in_free_space(0.5, 4.0)
    assert c12_wide < REF_C12, f"Mutual capacitance should decrease with larger separation, got {c12_wide:.4f} >= {REF_C12}"
    assert c12_wide == pytest.approx(c12_exact, rel=0.10), f"C12 {c12_wide:.4f} vs exact {c12_exact:.4f}"