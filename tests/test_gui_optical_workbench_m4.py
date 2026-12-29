"""Exercise the actual desktop study and plot entry points."""
import os
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from elmerstudio.core import ray_optics as ro
from elmerstudio.ui import icons
from test_gui_particles import rendered, win, settle  # noqa: F401
from test_optics import optical_backend  # noqa: F401
from test_ray_optics import slab


def capture(window, name):
    output = os.environ.get("ELMERSTUDIO_M4_SCREENSHOTS")
    if output:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        QApplication.processEvents()
        assert window.grab().save(str(path / (name + ".png")))


def test_range_setup_and_volume_rendering(win, optical_backend, tmp_path):  # noqa: F811
    model, physics, study, _ = slab(absorption="10")
    source = physics.child("optics.surfsrc")
    source.props.update(spectrum_mode="density", spectrum="[[200,0.1],[254,1],[330,0.2]]", power_reference="full")
    step = ro.raytrace_step(study)
    step.props.update(spectral_mode="range", band_max_nm="30", grid_counts="24 5 6", packets=512)
    win._set_model(model, None, str(tmp_path / "work"))
    settle(win)
    win.on_node_selected(step)
    assert win.settings.editor("spectral_mode").currentData() == "range"
    assert not win.settings.editor("wavelengths").isEnabled()
    assert not win.settings.editor("bandwidths").isEnabled()
    assert win.settings.editor("band_max_nm").isEnabled()

    step.props["band_max_nm"] = "-1"
    win.on_settings_action("Inspect Setup", step)
    settle(win, limit=120)
    assert "maximum width" in win.messages.view.toPlainText()
    assert win.dock_msg.isVisible()
    step.props["band_max_nm"] = "30"
    win.on_settings_action("Inspect Setup", step)
    settle(win, limit=120)
    assert "Setup OK" in win.messages.view.toPlainText()
    assert "Emission directions" in win.graphics._scene.title
    capture(win, "01-setup")

    win.on_settings_action("Estimate Resources", step)
    settle(win, limit=120)
    assert "Resource estimate complete" in win.messages.view.toPlainText()
    assert win.dock_table.isVisible()
    capture(win, "02-resources")

    win.on_settings_action("Compute", step)
    settle(win, limit=120)
    dataset = next(n for n in win.datasets() if n.kind == "dset.optical")
    plot = next(n for n in model.results.children if n.kind == "raytrace.plot")
    initial = win.rayoptics.result(dataset).identity()
    plot.props.update(view="volume", optical_mesh_context=True, color_limits="fixed", color_min="1",
                      color_max="2500", log=True, cutaway_axis="y")
    win.on_node_selected(plot)
    scene = win.rayoptics.plot(plot)
    from vtk import vtkVolume
    actor = next(actor for actor in win.graphics.plotter.renderer.actors.values() if isinstance(actor, vtkVolume))
    opacity = actor.GetProperty().GetScalarOpacity()
    assert opacity.GetValue(0) == 0
    assert opacity.GetValue(255) > 0.6
    assert scene.legends[0]["clim"] == (1.0, 2500.0)
    plotter = win.graphics.plotter
    if rendered(win):
        volume = plotter.screenshot(return_img=True)
        actor.SetVisibility(False)
        plotter.render()
        outline = plotter.screenshot(return_img=True)
        actor.SetVisibility(True)
        plotter.render()
        assert np.count_nonzero(np.any(volume[:, :, :3] != outline[:, :, :3], axis=-1)) > 100
    capture(win, "03-volume")

    plot.props.update(view="isosurfaces", iso_values="1000 1500")
    win.on_node_selected(plot)
    scene = win.rayoptics.plot(plot)
    assert "interpolation" in scene.title and scene.items[-1][0].n_cells > 0
    capture(win, "04-isosurfaces")
    plot.props.update(view="orthogonal", slice_axes="xyz", band="2")
    win.on_node_selected(plot)
    scene = win.rayoptics.plot(plot)
    assert scene.legends[0]["clim"] == (1., 2500.)
    assert len([kw for _, kw in scene.items if "scalars" in kw]) == 3
    assert "245 nm" in scene.title
    capture(win, "05-orthogonal-slices")
    assert win.rayoptics.result(dataset).identity() == initial
    for name in ("optical_library", "optical_physics", "optical_trace", "optical_iso", "optical_volume"):
        assert name in icons.names() and not icons.pixmap(name, 16).isNull()
    assert "Select source profile" in [x[0] for x in win.header_actions(source)]
