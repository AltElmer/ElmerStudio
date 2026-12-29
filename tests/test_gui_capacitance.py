"""The capacitance matrix in the desktop: Compute on a model with Capacitance Body terminals shows it in the Table
window.  Drives MainWindow on the GUI thread like tests/test_gui_nastran.py; run GUI tests one at a time."""
import os
import sys
import tempfile
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_capacitance_table import make_solution  # noqa: E402

from elmerstudio.core import builder as B  # noqa: E402
from elmerstudio.core import project  # noqa: E402
from elmerstudio.core.examples import capacitance_matrix  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui import theme
    theme.apply(app, 9.0)
    from elmerstudio.ui.main_window import MainWindow
    mp = pytest.MonkeyPatch()                   # undone below: the next test file opens real dialogs
    for name in ("warning", "critical", "information", "question", "about"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: 0))
    mp.setattr(QDialog, "exec", lambda self, *a, **k: 0)
    mp.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(os.path.join(tempfile.mkdtemp(prefix="es_qs_"), "s.ini"), QSettings.IniFormat)
    w.resize(1400, 900)
    w.show()
    _settle()
    yield w
    w.dirty = False
    w.stop_job()
    w.close()
    app.processEvents()
    mp.undo()


def _settle(n=15):
    for _ in range(n):
        QApplication.processEvents()
        time.sleep(0.005)


def _wait(w, cond, timeout=600):
    t0 = time.time()
    while not cond():
        QApplication.processEvents()
        if time.time() - t0 > timeout:
            raise TimeoutError
        time.sleep(0.01)
    _settle()


def _cells(w):
    t = w.table.table
    head = [t.horizontalHeaderItem(j).text() for j in range(t.columnCount())]
    body = [[t.item(i, j).text() for j in range(t.columnCount())] for i in range(t.rowCount())]
    return head, body


def test_table_window_shows_the_matrix_of_a_solution(win, tmp_path):
    w = win
    w.table.clear()
    sol = make_solution(str(tmp_path / "s"), "5.0 1.7\n1.7 5.0\n")
    assert w.show_capacitance_matrix(sol, "Study 1") is True
    assert w.table.title.text() == "Study 1: Capacitance Matrix"
    head, body = _cells(w)
    assert head == ["Body", "Body 1", "Body 2"]
    assert body == [["Body 1", "5", "1.7"], ["Body 2", "1.7", "5"]]
    assert w.dock_table.isVisible()


def test_no_matrix_leaves_the_table_alone(win, tmp_path):
    """Negative control: a solution without a cmatrix.dat must not touch the table."""
    w = win
    w.table.show_table("Other", ["a"], [[1]])
    assert w.show_capacitance_matrix(make_solution(str(tmp_path / "s"), None), "Study 1") is False
    assert w.table.title.text() == "Other"
    assert w.show_capacitance_matrix(None) is False


def test_compute_shows_the_capacitance_matrix(win, elmer):
    """The tutorial model, solved through the window: the Table window then holds the 2x2 matrix, the same numbers
    as Solution.capacitance_matrix."""
    w = win
    _wait(w, lambda: not w.busy())
    w.table.clear()
    m = capacitance_matrix()
    w._set_model(m, None, project.new_workdir())
    w.build_geometry()
    _wait(w, lambda: not w.busy() and w.geo is not None)
    st = w.model.studies()[0]
    w.compute(st)
    _wait(w, lambda: not w.busy())
    assert w.table.title.text().endswith("Capacitance Matrix"), w.messages.view.toPlainText()[-1500:]
    head, body = _cells(w)
    assert head == ["Body", "Body 1", "Body 2"]
    sol = w.solution_of(B.solution_dataset(w.model, st))
    c = sol.capacitance_matrix
    assert c.shape == (2, 2)
    for i in range(2):
        for j in range(2):
            assert float(body[i][1 + j]) == pytest.approx(c[i, j], rel=1e-5)
