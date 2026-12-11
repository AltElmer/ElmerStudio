"""The capacitance matrix as a table (Solution.capacitance_table): solver-free, from a saved solution folder
holding a cmatrix.dat as StatElecSolver writes it."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from elmerstudio.core.results import Solution, topology_to_npz


def make_solution(folder, cmatrix_text=None):
    os.makedirs(folder)
    nodes = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    mesh = SimpleNamespace(nodes=nodes, bulk={1: [(4, np.array([[0, 1, 2, 3]]))]}, bnd={}, quality={}, sdim=3,
                           scale=1.0, unit="m", order=1)
    topology_to_npz(mesh, os.path.join(folder, "mesh.npz"))
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"kind": "study.stationary", "catalog": []}, f)
    if cmatrix_text is not None:
        with open(os.path.join(folder, "cmatrix.dat"), "w") as f:
            f.write(cmatrix_text)
    return Solution(folder)


def test_capacitance_table_lists_every_entry_of_the_matrix(tmp_path):
    # the layout Elmer writes: whitespace separated rows, self capacitance on the diagonal
    sol = make_solution(str(tmp_path / "s"), "  5.04e+00   1.69e+00  -1.0e-01\n  1.69e+00   5.04e+00  -2.0e-01\n"
                                             " -1.0e-01  -2.0e-01   3.0e+00\n")
    cols, rows = sol.capacitance_table()
    assert cols == ["Body", "Body 1", "Body 2", "Body 3"]
    assert [r[0] for r in rows] == ["Body 1", "Body 2", "Body 3"]
    assert np.array([r[1:] for r in rows]).tolist() == [[5.04, 1.69, -0.1], [1.69, 5.04, -0.2], [-0.1, -0.2, 3.0]]


def test_a_single_conductor_gives_a_one_by_one_table(tmp_path):
    sol = make_solution(str(tmp_path / "s"), "4.5e-12\n")
    cols, rows = sol.capacitance_table()
    assert cols == ["Body", "Body 1"] and rows == [["Body 1", 4.5e-12]]


def test_a_single_conductor_matrix_is_two_dimensional(tmp_path):
    """np.loadtxt of one number is 0-d: the matrix is 1 x 1 all the same, so C[0, 0] and C.shape work."""
    C = make_solution(str(tmp_path / "s"), "4.5e-12\n").capacitance_matrix
    assert C.shape == (1, 1) and C[0, 0] == 4.5e-12


@pytest.mark.parametrize("text", [None, "not a matrix\n"])
def test_no_table_without_a_readable_matrix(tmp_path, text):
    """Negative control: a run without terminals (no file), or a damaged file, gives no table."""
    assert make_solution(str(tmp_path / "s"), text).capacitance_table() is None
