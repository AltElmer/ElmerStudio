"""Desktop retrospective dose workflow with a saved synthetic trajectory."""

import os
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from elmerstudio.core import dose_nodes as DN, ray_optics as RO
from elmerstudio.core.particles import TraceResult
from elmerstudio.core.study_runner import StudyRunner
from test_gui_particles import win, settle  # noqa: F401
from test_optical_dose import particle
from test_optics import optical_backend  # noqa: F401
from test_ray_optics import slab


def capture(window, name):
    output = os.environ.get("ELMERSTUDIO_M6_SCREENSHOTS")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        QApplication.processEvents()
        assert window.grab().save(str(folder / f"{name}.png"))


def test_optical_dose_gui_result_and_map(win, tmp_path, optical_backend, monkeypatch):  # noqa: F811
    model, _, study, faces = slab()
    RO.raytrace_step(study).props.update(grid="fit", grid_counts="6 3 3", packets=256, histories=0)
    work = tmp_path / "work"
    StudyRunner(model, study, str(work), None).run()
    dataset, _ = RO.ensure_results(model, study)
    tracking = model.create("results.particles", model.results)
    tr = particle(1, [0, 1], [0, 2])
    tr.position = np.array([[.012, .009, .009], [.088, .009, .009]])
    path = work / "particle_tracing" / tracking.tag / "trace.npz"
    path.parent.mkdir(parents=True)
    TraceResult([tr], {}).save(path)
    node = model.create("results.dose", model.results, optical_result=dataset.tag, trajectories=tracking.tag)
    win._set_model(model, None, str(work))
    settle(win)
    win.tree.select(node)
    win.on_node_selected(node)
    assert win.settings.editor("optical_result").currentData() == dataset.tag
    assert win.settings.editor("trajectories").currentData() == tracking.tag
    win.on_settings_action("Compute Dose", node)
    settle(win)
    first = DN.load_analysis(work, node)
    assert first.statistics()["mean"] > 0
    assert win.dock_table.isVisible()
    capture(win, "01-dose-distribution")
    win.dose.paths(node)
    capture(win, "02-dose-path")
    node.props.update(optical_result="")
    win.on_settings_action("Compute Dose", node)
    settle(win)
    assert DN.load_analysis(work, node).metadata["result_id"] == first.metadata["result_id"]

    def cancel_analysis(*args, cancel, **kwargs):
        cancel.set()
        return first

    with monkeypatch.context() as patch:
        patch.setattr(DN, "compute_analysis", cancel_analysis)
        win.on_settings_action("Compute Dose", node)
        settle(win)
    assert DN.load_analysis(work, node).metadata["result_id"] == first.metadata["result_id"]
    assert not list(DN.folder(work, node).glob("*.part"))
    node.props.update(mode="volume", optical_result=dataset.tag, representation="voxels", view="orthogonal")
    win.on_settings_action("Compute Dose", node)
    settle(win)
    voxel = DN.load_analysis(work, node)
    assert voxel.metadata["request"]["representation"] == "voxels"
    win.on_node_selected(node)
    scene = win.dose.field(node)
    assert len([style for _, style in scene.items if "scalars" in style]) == 3
    capture(win, "03-voxel-slices")
    from elmerstudio.ui.optical_line_profile import OpticalLineProfile
    with monkeypatch.context() as patch:
        def inspect(dialog):
            assert np.isfinite(dialog.records[0][2]).any()
            assert "Radiant exposure" in dialog.axes.get_ylabel()
        patch.setattr(OpticalLineProfile, "exec", inspect)
        win.dose.profile(node)
    node.props.update(mode="surface", entities=str(faces["x+"]))
    win.on_settings_action("Compute Dose", node)
    settle(win)
    assert DN.load_analysis(work, node).metadata["request"]["mode"] == "surface"
    win.on_node_selected(node)
    assert win.dose.field(node).items
    capture(win, "04-surface-exposure")
