"""Line Integration on a 2D model (issue #33): the packaged program gave nan for every expression and said nothing.

VTK imports the module that lets its implicit arrays convert to numpy by name, and hides the ImportError when the module
is not there.  PyInstaller cannot see such an import, so the package lacked it, while every run of the sources had it.
The frozen program itself is checked by its self-test (packaging/build.py, stage "integral")."""
import ast
import os
import subprocess
import sys

import numpy as np
import pytest
from test_electric_field import _model, _saved

from elmerstudio.core.results import Solution, unit_edge_integral

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _evaluate(m, s, boundaries):
    from elmerstudio.ui.plots import evaluate_derived
    node = m.create("eval.surfint", m.results.child("results.derived"))
    node.props["exprs"] = [{"expr": "1", "unit": "", "descr": ""}, {"expr": "x*V", "unit": "", "descr": ""}]
    problems = []
    _cols, rows = evaluate_derived(node, m, s, [0], boundaries, problems=problems)
    return rows, problems


def test_line_integration_gives_the_length_and_says_why_it_cannot(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    m = _model("2D")
    s, *_ = _saved(tmp_path, m, lambda x, y, z: y)
    right = next(b for b, blocks in s.topo.bnd.items()
                 if np.allclose(np.asarray(s.topo.nodes)[np.asarray(blocks[0][1]).ravel(), 0], 2))
    rows, problems = _evaluate(m, s, [right])
    assert rows == [[pytest.approx(1), pytest.approx(1)]] and problems == []        # the length, and 2 y over 0..1

    def broken(*a, **k):
        raise NameError("name 'vtkConstants' is not defined")
    monkeypatch.setattr(Solution, "integrate", broken)
    rows, problems = _evaluate(m, s, [right])
    assert np.isnan(rows[0]).all()
    assert problems == [f"{e}: NameError: name 'vtkConstants' is not defined" for e in ("1", "x*V")]


def _hidden_imports():
    with open(os.path.join(ROOT, "packaging", "elmerstudio.spec"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return next(ast.literal_eval(k.value) for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords
                if k.arg == "hiddenimports")


def test_the_package_has_the_modules_that_vtk_imports_by_name():
    import vtkmodules
    by_name = {m for names in getattr(vtkmodules, "MODULE_MAPPER", {}).values() for m in names}
    # pyvista imports these two itself, so PyInstaller sees them
    seen = {"vtkmodules.util.data_model", "vtkmodules.util.execution_model"}
    assert by_name - seen <= set(_hidden_imports())


def test_the_self_test_notices_a_package_without_them():
    assert unit_edge_integral() == pytest.approx(1)
    code = ("import sys; sys.modules['vtkmodules.numpy_interface.array_overrides'] = None\n"
            "from elmerstudio.core.results import unit_edge_integral\n"
            "try: print('value', unit_edge_integral())\n"
            "except Exception as exc: print('stopped', exc)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    import vtkmodules
    if "vtkCommonCore" in getattr(vtkmodules, "MODULE_MAPPER", {}):
        assert "stopped" in r.stdout, r.stdout + r.stderr
