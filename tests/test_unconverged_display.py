"""A solution that Elmer did not converge on (kept by the study's "keep" setting) or whose stored assets no longer
match the model file must be marked wherever it is shown: plot title, model tree, evaluation table, and the CSV and
VTU exports.  Every test here solves with Elmer (stationary and transient nonlinear PDE), so the whole module skips
where Elmer is not installed, and the converged control of each case must carry no marker."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core import project
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.model import Node
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyNotConverged, StudyRunner
from elmerstudio.ui.plots import build_scene, evaluate_derived

pytestmark = pytest.mark.usefixtures("elmer")


def _model(transient: bool, maxit: int, tol: str = "1e-10"):
    """Nonlinear PDE  -div((1+u^2) grad u) = 40,  u = 0 on the boundary; maxit=1 cannot meet the tolerance."""
    m = B.new_model("2D", ["pde"], "time" if transient else "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1.3", h="0.8")
    geo = build_geometry(m, display=False)
    pde = m.component.child("physics.pde")
    pde.child("pde.cfeq").props.update(c="1+u^2", f="40", da="0")
    B.add_feature(m, pde, "pde.dir", geo.numbers["boundary"], r="0")
    st = m.studies()[0]
    st.props["nonconv"] = "keep"
    B.ensure_solver_configs(m, st).children[0].props.update(nl_maxit=maxit, nl_tol=tol)
    if transient:
        B.study_steps(st)[0].props["times"] = "range(0,0.001,0.001)"
    return m


def _solve(elmer, transient: bool, maxit: int):
    m = _model(transient, maxit)
    work = tempfile.mkdtemp(prefix="es_unconv_")
    try:
        folders = StudyRunner(m, m.studies()[0], work, elmer).run()
    except StudyNotConverged:
        folders = None
    return m, work, folders


@pytest.fixture(scope="module", params=["stationary", "transient"])
def case(request, elmer):
    """(model, workdir, solution folder) of the not-converged run and of its converged control."""
    transient = request.param == "transient"
    bad_m, bad_work, _ = _solve(elmer, transient, 1)
    good_m, good_work, good_folders = _solve(elmer, transient, 20 if transient else 80)
    bad = _kept_folder(bad_work)
    assert bad is not None, "the maxit=1 run produced no kept not-converged solution (the control is broken)"
    assert good_folders, "the converged control did not converge"
    return {"bad": (bad_m, bad_work, bad), "good": (good_m, good_work, good_folders[0])}


def _kept_folder(work):
    import json
    for root, _dirs, files in os.walk(work):
        if "meta.json" in files:
            with open(os.path.join(root, "meta.json")) as f:
                if json.load(f).get("status") == "not converged":
                    return root
    return None


@pytest.fixture(scope="module")
def win():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    from elmerstudio.ui.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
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


def _settle():
    from PySide6.QtWidgets import QApplication
    for _ in range(5):
        QApplication.processEvents()
        time.sleep(0.02)


def _scene_title(m, sol):
    pg = m.create("pg2d", m.results, index=0)
    m.create("plot.surface", pg, index=0).props["expr"] = "u"
    return build_scene(pg, sol, 0, sol.sdim).title


def _dataset(m):
    ds = m.create("dset.solution", m.results.child("results.datasets"), index=0)
    ds.props["study"] = m.studies()[0].tag
    return ds


# ---------------------------------------------------------------------------------------------- the label
def test_validity_label(case):
    m, _w, folder = case["bad"]
    label = Solution(folder).validity_label
    meta = Solution(folder).meta
    assert label.startswith("not converged") and meta["diagnostics"] and meta["diagnostics"][0] in label
    assert Solution(case["good"][2]).validity_label == "converged"


def test_plot_title_is_marked(case):
    bad_m, _w, bad = case["bad"]
    good_m, _w2, good = case["good"]
    assert "not converged" in _scene_title(bad_m, Solution(bad)).lower()
    assert "not converged" not in _scene_title(good_m, Solution(good)).lower()


def test_evaluation_table_carries_the_status(case):
    for key, expect in (("bad", True), ("good", False)):
        m, _w, folder = case[key]
        node = Node("eval.global", m.results, props={"exprs": [{"expr": "u", "unit": "", "descr": ""}]})
        cols, rows = evaluate_derived(node, m, Solution(folder), [], None)
        marked = cols[-1] == "Solution Status" and "not converged" in str(rows[0][-1])
        assert marked is expect, (cols, rows)


# ---------------------------------------------------------------------------------------------- the window
def _show(win, m, work):
    win._set_model(m, None, work)
    ds = _dataset(m)
    win.tree.refresh()
    _settle()
    return ds


def test_tree_node_and_exports_in_the_window(case, win):
    import pyvista as pv
    for key, expect in (("bad", True), ("good", False)):
        m, work, folder = case[key]
        ds = _show(win, m, work)
        item = win.tree._items[id(ds)]
        assert ("not converged" in item.toolTip(0).lower()) is expect, item.toolTip(0)
        out = tempfile.mkdtemp(prefix="es_unconv_out_")
        exps = m.results.child("results.export")
        csv = m.create("export.data", exps, expr="u", file=os.path.join(out, "u.csv"))
        vtu = m.create("export.vtu", exps, file=os.path.join(out, "u.vtu"))
        for node in (csv, vtu):
            node.props["data"] = ds.tag
            win.export_node(node)
        assert os.path.exists(csv.props["file"]) and os.path.exists(vtu.props["file"]), win.messages.view.toPlainText()
        with open(csv.props["file"]) as f:
            first = f.readline()
        assert ("not converged" in first.lower()) is expect, first
        if expect:                  # one comment prefix, not two ("% % Solution Status")
            assert first.startswith("% Solution Status: not converged") and not first.startswith("% %"), first
        grid = pv.read(vtu.props["file"])
        status = str(grid.field_data["SolutionStatus"]) if "SolutionStatus" in grid.field_data else ""
        assert ("not converged" in status.lower()) is expect, list(grid.field_data.keys())
        if key == "good":
            np.loadtxt(csv.props["file"], delimiter=",", comments="%")      # and it is still a plain numeric table


def test_the_graphics_title_is_marked(case, win):
    m, work, _folder = case["bad"]
    ds = _show(win, m, work)
    pg = m.create("pg2d", m.results, index=0)
    pg.props["data"] = ds.tag
    m.create("plot.surface", pg, index=0).props["expr"] = "u"
    win.plot(pg)
    _settle()
    if not win.graphics._ok:
        pytest.skip("no OpenGL context for the graphics window")
    title = win.graphics.plotter.renderer.actors.get("title")
    assert title is not None and "not converged" in title.GetInput().lower()


# ---------------------------------------------------------------------------------------------- stale (end to end)
def test_a_stale_solution_is_marked_wherever_it_is_shown(case, win):
    """Save a model with a stored asset and its solutions, change the asset on disk, open it: the stored solutions
    are flagged stale in the tree, status bar, plot title and exports instead of being shown as current."""
    m, work, _folder = case["good"]
    src = os.path.join(tempfile.mkdtemp(prefix="es_stale_src_"), "part.step")
    with open(src, "w") as f:
        f.write("ISO-10303-21; HEADER; ENDSEC; DATA; ENDSEC; END-ISO-10303-21;\n")
    imp = m.create("geom.import", m.component.child("geometry"), index=0)
    imp.props["file"] = src
    path = os.path.join(tempfile.mkdtemp(prefix="es_stale_"), "m.esm")
    project.save(m, path, work)
    with open(src, "a") as f:
        f.write("changed\n")
    m2, work2 = project.load(path)
    assert m2.solutions_current is False and "part.step" in m2.solutions_stale_reason
    ds = _show(win, m2, work2)
    assert "STALE" in win.tree._items[id(ds)].toolTip(0)
    sol = win.solution_of(ds)
    assert "STALE" in sol.validity_label
    assert "STALE" in _scene_title(m2, sol)
    assert "STALE" in win._solution_state(m2.studies()[0])[0]
    csv = m2.create("export.data", m2.results.child("results.export"), expr="u",
                    file=os.path.join(tempfile.mkdtemp(prefix="es_stale_out_"), "u.csv"))
    csv.props["data"] = ds.tag
    win.export_node(csv)
    with open(csv.props["file"]) as f:
        assert "STALE" in f.readline()

def test_a_changed_original_is_not_reported_as_a_damaged_file(case, win):
    """Opening a model whose imported file changed on disk says so; it is not 'stored file(s) missing or damaged'."""
    m, work, _folder = case["good"]
    src = os.path.join(tempfile.mkdtemp(prefix="es_changed_src_"), "part.step")
    with open(src, "w") as f:
        f.write("ISO-10303-21; HEADER; ENDSEC; DATA; ENDSEC; END-ISO-10303-21;\n")
    m.create("geom.import", m.component.child("geometry"), index=0).props["file"] = src
    path = os.path.join(tempfile.mkdtemp(prefix="es_changed_"), "m.esm")
    project.save(m, path, work)
    with open(src, "a") as f:
        f.write("changed\n")
    win.no_modal = True
    win.open_file(path)
    text = win.messages.view.toPlainText()
    assert "changed on disk" in text and "part.step" in text, text
    assert "missing or damaged" not in text, text
