"""The exports of a kept, not converged solution carry its status.  These tests call the window's own export_node (the
earlier tests of the marker re-implemented its code inside the test, so a defect in export_node could not fail them)."""
import os
import tempfile
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from elmerstudio.core.study_runner import StudyNotConverged, StudyRunner  # noqa: E402
from test_unconverged_display import _converged_model, _nonlinear_model  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui.main_window import MainWindow
    for name in ("warning", "critical", "information", "question", "about"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: 0))
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(os.path.join(tempfile.mkdtemp(prefix="es_qs_"), "s.ini"), QSettings.IniFormat)
    yield w
    w.dirty = False
    w.stop_job()
    w.close()
    app.processEvents()


def _window_with_solution(w, model, geo, elmer):
    st = model.studies()[0]
    work = tempfile.mkdtemp(prefix="es_unconv_export_")
    try:
        StudyRunner(model, st, work, elmer).run()
    except StudyNotConverged:
        pass
    w._set_model(model, None, work)
    dsets = model.results.child("results.datasets")
    ds = model.create("dset.solution", dsets, index=0)
    ds.props["study"] = st.tag
    QApplication.processEvents()
    time.sleep(0.05)
    QApplication.processEvents()
    return ds


def _export(w, model, kind, path, **props):
    exps = model.results.child("results.export")
    node = model.create(kind, exps, file=path, **props)
    w.messages.clear()
    w.export_node(node)
    return w.messages.view.toPlainText()


def test_exports_of_a_not_converged_solution_carry_its_status(win, elmer):
    model, geo = _nonlinear_model()
    _window_with_solution(win, model, geo, elmer)
    out = tempfile.mkdtemp(prefix="es_unconv_out_")

    csv = os.path.join(out, "u.csv")
    log = _export(win, model, "export.data", csv, expr="u")
    assert "Export failed" not in log, log
    with open(csv) as f:
        assert "not converged" in f.readline().lower()

    vtu = os.path.join(out, "u.vtu")
    log = _export(win, model, "export.vtu", vtu)
    assert "Export failed" not in log, log
    import pyvista as pv
    status = pv.read(vtu).field_data["SolutionStatus"]
    assert "not converged" in str(status[0]).lower()


def test_exports_of_a_converged_solution_carry_no_status(win, elmer):
    model, geo = _converged_model()
    _window_with_solution(win, model, geo, elmer)
    out = tempfile.mkdtemp(prefix="es_conv_out_")

    csv = os.path.join(out, "u.csv")
    log = _export(win, model, "export.data", csv, expr="u")
    assert "Export failed" not in log, log
    with open(csv) as f:
        assert "not converged" not in f.readline().lower()

    vtu = os.path.join(out, "u.vtu")
    log = _export(win, model, "export.vtu", vtu)
    assert "Export failed" not in log, log
    import pyvista as pv
    assert "SolutionStatus" not in pv.read(vtu).field_data
