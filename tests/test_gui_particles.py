"""Real Qt worker, scene, cancellation, animation and .esm reopening for Particle Tracing."""
import time

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from elmerstudio.core import builder as B, project
from test_particle_integration import saved_solution


@pytest.fixture
def win(tmp_path):
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui.main_window import MainWindow
    w = MainWindow(show_new=False)
    w.no_modal = True
    w.qs = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    yield w
    if w.busy():
        w.stop_job()
        settle(w)
    w.dirty = False
    w.close()
    app.processEvents()


def rendered(w):
    """Whether the Graphics window draws: without a display or an OpenGL driver there is no image to check."""
    return w.graphics._ok and w.graphics.plotter.interactor.isVisible() and w.graphics.plotter.ren_win.GetSize()[0] > 50


def settle(w, limit=30):
    start = time.monotonic()
    while w.busy() and time.monotonic() - start < limit:
        QApplication.processEvents()
        time.sleep(0.005)
    for _ in range(5):
        QApplication.processEvents()
    assert not w.busy(), "Particle worker did not finish."


def prepare(w, tmp_path, transient=False):
    work = tmp_path / "work"
    saved_solution(work / "std1" / "sol_0_0", transient=transient)
    model = B.new_model("2D", ["spf"], "stationary")
    ds = B.solution_dataset(model, model.studies()[0])
    node = model.create("results.particles", model.results, data=ds.tag, count=12, max_time="2", max_step="0.2",
                        animation_frames=4, fps=30, scalars=[{"name": "age", "expr": "1"}],
                        start="0.2" if transient else "0")
    node.selection.entities = [1]
    outlet = model.create("particle.outlet", node)
    outlet.selection.entities = [2]
    wall = model.create("particle.wall", node)
    wall.selection.entities = [3]
    w._set_model(model, None, str(work))
    settle(w)
    return model, node, ds


@pytest.mark.parametrize("transient", [False, True])
def test_gui_compute_plot_statistics_export_and_reopen(win, tmp_path, transient):
    w = win
    model, node, ds = prepare(w, tmp_path, transient)
    assert w._dataset_for(node.children[0]) is ds
    assert {a[0] for a in w.header_actions(node)} >= {"Compute", "Stop", "Statistics", "Export", "Animate"}
    w.on_node_selected(node)            # the scalar table must not stop the form before the Statistics section
    assert w.settings.editor("scalars") is not None and w.settings.editor("bins") is not None
    w.on_settings_action("Compute", node)
    assert w.busy() and w.job.keep_cancelled_result
    # A GUI timer must remain responsive while the worker computes.
    from PySide6.QtCore import QTimer
    ticks = []
    timer = QTimer(w)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(1)
    settle(w)
    timer.stop()
    assert ticks
    result = w.particles.result(node)
    assert len(result.trajectories) == 12
    assert all(p.status == ("end_of_data" if transient else "outlet") for p in result.trajectories)
    assert w.graphics.mode == "results"
    assert "physical pathlines" in w.graphics._scene.title
    assert w.graphics._scene.items[1][0].n_lines == 12
    w.particles.statistics(node)
    assert len(w.plot1d.fig.axes) == 3
    assert w.gstack.currentIndex() == 1
    w.particles.export(node, str(tmp_path / "paths.csv"))
    settle(w)
    assert (tmp_path / "paths_particles.csv").is_file()
    w.particles.export(node, str(tmp_path / "paths.vtp"))
    settle(w)
    w.particles.animate(node)
    deadline = time.monotonic() + 15
    while w.particles.timer.isActive() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert not w.particles.timer.isActive(), "Particle animation did not finish."
    assert "physical time" in w.graphics.info.text()
    if rendered(w):
        w.graphics.snapshot(str(tmp_path / "paths.png"), 400, 300)
        assert (tmp_path / "paths.png").stat().st_size > 1000
        w.particles.movie(node, str(tmp_path / "paths.gif"))
        start = time.monotonic()
        while (w.particles.movie_timer.isActive() or w.busy()) and time.monotonic() - start < 30:
            QApplication.processEvents()
            time.sleep(0.005)
        settle(w)
        from PIL import Image
        with Image.open(tmp_path / "paths.gif") as im:
            assert im.n_frames == 4
    filename = str(tmp_path / "particles.esm")
    project.save(model, filename, w.workdir)
    reopened, restored = project.load(filename)
    w._set_model(reopened, filename, restored)
    got = reopened.by_tag(node.tag)
    loaded = w.particles.result(got)
    assert loaded.statistics() == result.statistics()
    w.particles.show(got)
    got.props["max_step"] = "0.01"
    with pytest.raises(ValueError, match="inputs changed"):
        w.particles.result(got)


def test_gui_cancellation_preserves_particle_weights(win, tmp_path):
    w = win
    _model, node, _ds = prepare(w, tmp_path)
    node.props.update(count=100, max_time="1000", max_step="0.001")
    w.on_settings_action("Compute", node)
    w.stop_job()
    settle(w)
    result = w.particles.result(node)
    assert len(result.trajectories) == 100
    assert all(p.status == "cancelled" for p in result.trajectories)
    assert sum(p.statistical_weight for p in result.trajectories) == 100
    assert result.statistics()["outlet_recovery_fraction"] == 0
    assert np.all([p.time[0] == 0 for p in result.trajectories])


def test_gui_dataset_change_shortcuts_and_export_guard(win, tmp_path, monkeypatch):
    w = win
    model, node, dataset = prepare(w, tmp_path)
    other = model.create("dset.solution", dataset.parent, **dataset.props)
    w.set_prop(node, "data", other.tag)
    for selected in (node, *node.children):
        assert not selected.selection.entities
        assert not selected.selection.all
        assert not selected.selection.named
        assert not selected.selection.sig
    calls = []
    monkeypatch.setattr(w.tree, "current", lambda: node.children[0])
    monkeypatch.setattr(w.particles, "action", lambda name, cur: calls.append((name, cur)))
    w.build_selected()
    w.build_all_context()
    assert calls == [("Compute", node.children[0])] * 2
    with monkeypatch.context() as m:
        m.setattr(w, "busy", lambda: True)
        with pytest.raises(ValueError, match="running computation"):
            w.particles.export(node, str(tmp_path / "not-written.csv"))
        from types import SimpleNamespace
        from unittest.mock import Mock
        m.setattr(w, "job", SimpleNamespace(particle_job=True))
        assert not w._confirm_discard()
        load = Mock()
        m.setattr(project, "load", load)
        w.open_file("not-opened.esm")
        load.assert_not_called()
    assert not (tmp_path / "not-written.csv").exists()


def test_gui_changed_inputs_preserve_but_do_not_display_stale_results(win, tmp_path):
    w = win
    _model, node, _ds = prepare(w, tmp_path)
    w.on_settings_action("Compute", node)
    node.props["rtol"] = "1e-4"
    settle(w)
    assert (w.particles.folder(node) / "trace.npz").is_file()
    assert w.dirty
    assert w.graphics.mode != "results"
    with pytest.raises(ValueError, match="inputs changed"):
        w.particles.result(node)
