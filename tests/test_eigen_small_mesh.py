"""The Krylov space asked of ARPACK must fit the system: on a very small mesh with a fixed face, Elmer stops with
"Error with DNAUPD, info = -9999" when the space is larger than the number of free degrees of freedom."""
import os
import subprocess
import tempfile

import pytest

from elmerstudio.core.elmer import find_elmer
from elmerstudio.core.sif import lanczos_vectors

# Three tetrahedra filling a triangular prism: 6 nodes, 18 dofs; the face z = 0 (nodes 1-3) is fixed, 9 dofs are free.
_NODES = "1 -1 0 0 0\n2 -1 1 0 0\n3 -1 0 1 0\n4 -1 0 0 1\n5 -1 1 0 1\n6 -1 0 1 1\n"
_ELEMENTS = "1 1 504 1 2 3 6\n2 1 504 1 2 5 6\n3 1 504 1 4 5 6\n"
_SIF = """Header
  Mesh DB "." "mesh"
End
Simulation
  Coordinate System = Cartesian
  Simulation Type = Steady State
  Steady State Max Iterations = 1
  Output Intervals = 0
End
Body 1
  Equation = 1
  Material = 1
End
Equation 1
  Active Solvers(1) = 1
End
Material 1
  Youngs Modulus = 1e9
  Poisson Ratio = 0.3
  Density = 1000
End
Boundary Condition 1
  Target Boundaries(1) = 1
  Displacement 1 = 0
  Displacement 2 = 0
  Displacement 3 = 0
End
Solver 1
  Equation = Linear elasticity
  Procedure = "StressSolve" "StressSolver"
  Variable = -dofs 3 Displacement
  Eigen Analysis = True
  Eigen System Values = {neig}
  Eigen System Select = Smallest Magnitude
{ncv}  Eigen System Convergence Tolerance = 1e-9
  Linear System Solver = Direct
  Linear System Direct Method = UMFPack
End
"""


def test_the_space_never_exceeds_half_of_all_dofs_unless_the_modes_need_it():
    for neig in range(1, 12):
        for ndof in (6, 12, 18, 30, 90, 300, 3000):
            ncv = lanczos_vectors(neig, ndof)
            assert ncv is None or neig + 1 < ncv <= max(ndof // 2, neig + 2), (neig, ndof, ncv)
    assert lanczos_vectors(2, 18) == 9                  # 18 dofs: the old formula asked for 14
    assert lanczos_vectors(2, 3000) == 14               # a normal mesh keeps the wide space the rod test needs


@pytest.mark.parametrize("neig", [1, 2, 4])
def test_elmer_solves_the_small_prism_with_the_space_we_ask_for(neig):
    inst = find_elmer()
    if inst is None:
        pytest.skip("Elmer is not installed")
    d = tempfile.mkdtemp(prefix="es_eigen_small_")
    os.makedirs(os.path.join(d, "mesh"))
    for name, text in (("mesh.header", "6 3 1\n2\n504 3\n303 1\n"), ("mesh.nodes", _NODES),
                       ("mesh.elements", _ELEMENTS), ("mesh.boundary", "1 1 1 0 303 1 2 3\n")):
        with open(os.path.join(d, "mesh", name), "w") as f:
            f.write(text)
    ncv = lanczos_vectors(neig, 18)
    line = f"  Eigen System Lanczos Vectors = Integer {ncv}\n" if ncv else ""
    with open(os.path.join(d, "case.sif"), "w") as f:
        f.write(_SIF.format(neig=neig, ncv=line))
    r = subprocess.run([inst.solver, "case.sif"], cwd=d, env=inst.env(), capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert f"Computed {neig} Eigen Values" in out and "DNAUPD" not in out, out[-1500:]
