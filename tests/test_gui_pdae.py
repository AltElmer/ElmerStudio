"""The pdae-asymp backend through the desktop: choose it, the mesh is marked as not needed, show the .pmo model, Compute,
the error estimate in the plot, and the .pmo editor with its verdicts and Stop.

Drives MainWindow on the GUI thread like tests/test_gui_nastran.py; run GUI tests one at a time."""
import os
import tempfile
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

from elmerstudio.core import builder as B  # noqa: E402
from elmerstudio.core import project  # noqa: E402
from elmerstudio.core.geometry import build_geometry  # noqa: E402

OPENED = []


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui import theme
    theme.apply(app, 9.0)
    from elmerstudio.ui.main_window import MainWindow
    mp = pytest.MonkeyPatch()
    for name in ("warning", "critical", "information", "question", "about"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: OPENED.append(("messagebox", a[2] if len(a) > 2
                                                                                  else "")) or 0))
    mp.setattr(QDialog, "exec", lambda self, *a, **k: OPENED.append(type(self).__name__) or 0)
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


def _wait(cond, timeout=180):
    t0 = time.time()
    while not cond():
        QApplication.processEvents()
        if time.time() - t0 > timeout:
            raise TimeoutError
        time.sleep(0.01)
    _settle()


def _bar(w):
    """A bar with 400 K on the left and 300 K on the right."""
    _wait(lambda: not w.busy())
    m = B.new_model("2D", ["ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.2")
    B.add_material(m, "Structural steel", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.ht")
    B.add_feature(m, ph, "ht.temperature", geo.select("boundary", xmax=0), T0="400[K]")
    B.add_feature(m, ph, "ht.temperature", geo.select("boundary", xmin=0.99), T0="300[K]")
    w._set_model(m, None, project.new_workdir())
    w.build_geometry()
    _wait(lambda: not w.busy() and w.geo is not None)
    return m


@pytest.fixture
def absent(monkeypatch, win):
    """A computer without pdae-asymp."""
    from elmerstudio.core.backends.pdae import install
    monkeypatch.setattr(install, "find_pdae", lambda *_a: None)
    win._forget_pdae()
    if hasattr(win, "_pdae_not_installable"):
        del win._pdae_not_installable
    yield install
    win._forget_pdae()
    if hasattr(win, "_pdae_not_installable"):
        del win._pdae_not_installable


def test_mesh_is_marked_as_not_needed(win):
    w = win
    m = _bar(w)
    st, mesh = m.studies()[0], m.component.child("mesh")
    assert w.node_note(mesh) == ""
    w.set_prop(st, "backend", "pdae")
    _settle()
    assert "without a mesh" in w.node_note(mesh)
    assert ("note", w.node_note(mesh)) in w.node_issues(mesh)
    w.tree.select(mesh)
    _settle()
    from PySide6.QtWidgets import QLabel
    assert any("without a mesh" in x.text() for x in w.settings.findChildren(QLabel, "NodeNote"))
    w.tree.select(st)
    w.update_actions()
    assert w.act["show_sif"].text() == "Show Taylor\nModel (.pmo)"
    w.set_prop(st, "backend", "elmer")
    _settle()
    w.update_actions()
    assert w.node_note(mesh) == "" and w.act["show_sif"].text() == "Show Elmer\nInput File"


def test_settings_of_the_study_follow_the_backend():
    from elmerstudio.core.model import node_type
    props = {p.key: p for p in node_type("study").props}
    for name in ("pdae_tol", "pdae_time", "pdae_degree"):
        assert props[name].visible({"backend": "pdae"}) and not props[name].visible({"backend": "elmer"})
    assert props["np"].visible({"backend": "elmer"}) and not props["np"].visible({"backend": "pdae"})


def test_unsupported_model_is_refused_before_the_run(win):
    w = win
    _wait(lambda: not w.busy())
    m = B.new_model("2D", ["spf"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="1")
    w._set_model(m, None, project.new_workdir())
    st = m.studies()[0]
    w.set_prop(st, "backend", "pdae")
    w.tree.select(st)
    _settle()
    w.update_actions()
    assert not w.act["compute"].isEnabled() and "Use Elmer" in w.act["compute"].toolTip()
    assert any(level == "error" and "Use Elmer" in text for level, text in w.node_issues(st))
    OPENED.clear()
    w.compute(st)
    assert not w.busy() and OPENED and "Use Elmer" in OPENED[-1][1]


def test_without_the_solver_everything_else_works(win, absent, monkeypatch):
    """Compute says why it cannot install, or offers the installation; the .pmo model can be read either way."""
    w = win
    m = _bar(w)
    st = m.studies()[0]
    w.set_prop(st, "backend", "pdae")
    w.tree.select(st)
    monkeypatch.setattr(absent, "installable", lambda: "downloads are off")
    _settle()
    w.update_actions()
    assert not w.act["compute"].isEnabled() and "downloads are off" in w.act["compute"].toolTip()
    w.show_sif(st)
    assert "field Real T1(D1);" in w._last_sif and "transclude" in w._last_sif
    monkeypatch.setattr(absent, "installable", lambda: None)
    del w._pdae_not_installable
    w.update_actions()
    assert w.act["compute"].isEnabled()
    OPENED.clear()
    w.compute(st)                                    # the question is answered with No here
    assert not w.busy() and "Install it now?" in OPENED[-1][1]
    w.set_prop(st, "backend", "elmer")               # and Elmer does not notice
    _settle()


def test_preferences_open_with_the_solver_row(win):
    from PySide6.QtWidgets import QLabel
    seen = []
    old = QDialog.exec
    QDialog.exec = lambda self, *a, **k: seen.extend(x.text() for x in self.findChildren(QLabel)) or 0
    try:
        win.preferences()
    finally:
        QDialog.exec = old
    assert any("pdae-asymp environment" in t for t in seen)


def test_choose_compute_plot(win, pdae):
    w = win
    m = _bar(w)
    st = m.studies()[0]
    w.set_prop(st, "backend", "pdae")
    w.tree.select(st)
    _settle()
    w.update_actions()
    assert w.act["compute"].isEnabled(), w.act["compute"].toolTip()
    w.compute(st)
    _wait(lambda: not w.busy())
    said = w.messages.view.toPlainText()
    assert "estimated relative error" in said and "no mesh" in said, said[-1500:]
    st = w.model.studies()[0]
    assert w._solution_state(st)[1] == "ok"
    groups = w.plot_groups()
    assert groups and w.current_plot is not None
    assert "pdae-asymp" in w.logpane.view.toPlainText()
    # Derived Values > Line Integration of the outward heat flux over the cold end: k dT/L times the height
    w.add_results_child("results.derived", "eval.surfint")
    node = w.tree.current()
    node.props["exprs"] = [{"expr": "ht.ndflux", "unit": "", "descr": ""}]
    node.selection.all = False
    node.selection.entities = w.geo.select("boundary", xmin=0.99)
    w.evaluate_node(node)
    row = [w.table.table.item(0, j).text() for j in range(w.table.table.columnCount())]
    k = float(m.component.child("materials").children[0].get("values")["k"].split("[")[0])
    assert float(row[-1]) == pytest.approx(k * 100 * 0.2, rel=1e-5), row
    # the estimate is part of the plot itself, and no title setting hides that a solution did not converge
    from elmerstudio.ui.plots import build_scene
    s, pg = w.solution_of(w.datasets()[0]), groups[0]
    title = lambda: build_scene(pg, s, 0, 2, model=w.model).title        # noqa: E731
    assert title().splitlines()[-1].startswith("estimated relative error"), title()
    s.meta["status"] = "not converged"
    assert title().splitlines()[-1].startswith("NOT CONVERGED"), title()
    pg.props["title_type"] = "none"
    assert title().startswith("NOT CONVERGED"), title()
    s.meta["status"] = "converged"
    assert title() == ""


@pytest.mark.parametrize("changes,verdict,code", [((), "Solved", 0), ((("at(x=0): T := 0;", ""),), "Ill-posed", 2),
                                                  ((("pder(T, x, 2)", "pder(T, x, 2"),), "Invalid input", 1),
                                                  # files from before 2026-12-30 give their conditions with =
                                                  ((("boundary algorithm", "boundary equation"), (":=", "=")), "Solved", 0)])
def test_pmo_editor_verdicts(win, pdae, changes, verdict, code):
    from elmerstudio.ui.pdae import NEW_MODEL
    d, text = tempfile.mkdtemp(prefix="es_pmo_"), NEW_MODEL
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    path = os.path.join(d, "plate.pmo")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    win.open_file(path)                              # as File > Open does; the model of the window stays
    dlg = win._pmo_windows[-1]
    assert dlg.path == os.path.abspath(path)
    dlg.points.setText("x=2, y=0.5")
    dlg.picture.setChecked(code == 0)
    dlg.run()
    assert dlg.busy() and not dlg.b_run.isEnabled()
    _wait(lambda: not dlg.busy())
    assert dlg.code == code and verdict in dlg.banner.text(), (dlg.banner.text(), dlg.log.toPlainText()[-1500:])
    if code == 0:
        assert not dlg.image.pixmap().isNull()
        assert "2" in dlg.log.toPlainText()          # T(2) = q L^2/2
    dlg.close()


def test_pmo_editor_edits_saves_and_stops(win, pdae):
    from elmerstudio.ui.pdae import NEW_MODEL
    path = os.path.join(tempfile.mkdtemp(prefix="es_pmo_"), "m.pmo")
    dlg = win.open_pmo(text=NEW_MODEL)
    assert dlg.windowTitle().startswith("*Untitled")
    dlg.path = path
    dlg.tol.setText("1e-12")
    changed = NEW_MODEL.replace("  at(y=1): pder(T, y) := 0;\nend", "boundary equation\n  at(y=1): pder(T, y) = -T^2;\nend")
    assert changed != NEW_MODEL
    dlg.edit.setPlainText(changed)
    dlg.run()
    assert os.path.isfile(path) and "T^2" in open(path, encoding="utf-8").read()
    _wait(lambda: dlg.thread_ is None or dlg.thread_.proc.proc is not None, 30)
    proc = dlg.thread_.proc.proc
    dlg.stop()
    _wait(lambda: not dlg.busy(), 30)
    assert "Stopped" in dlg.banner.text() and proc.poll() is not None
    dlg.close()


def test_command_line_options():
    from elmerstudio.ui.pdae import options
    assert options("1e-6", "60", "k = 5; R=0.2", "x=1", "on(D1.b2): pder(T1, n)", "", "") == \
        ["--tol", "1e-6", "--max-time", "60", "-p", "k = 5", "-p", "R=0.2", "--eval=x=1", "--integral=on(D1.b2): pder(T1, n)"]
    assert options() == []
    assert options("1e-6", method="polynomial") == ["--method", "polynomial", "--tol", "1e-6"]


def test_a_crash_of_the_solver_is_not_called_invalid_input(win):
    """Python's own exit code for an unhandled error is 1, the solver's code for invalid input."""
    from elmerstudio.ui.pdae import crashed
    crash = "Traceback (most recent call last):\n  File \"x.py\", line 2\nTypeError: no callable sqrt method"
    assert crashed(1, crash) and not crashed(1, "error: line 3: expected ;") and not crashed(3, crash)
    dlg = win.open_pmo(text="model M\nend M;\n")

    class Done:
        def wait(self):
            pass
    for log, words in ((crash, "error inside pdae-asymp"), ("error: line 3", "Invalid input")):
        dlg.log.setPlainText(log)
        dlg.thread_, dlg.stopped, dlg.png = Done(), False, ""
        dlg._ended(1, "")
        assert words in dlg.banner.text(), dlg.banner.text()
    assert "Taylor polynomials" not in dlg.banner.text()
    dlg.close()
