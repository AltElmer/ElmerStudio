import json

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton

from elmerstudio.core import builder as B, project
from elmerstudio.core.optical_nodes import configuration, input_signature
from elmerstudio.core.optics import OpticalResult
from test_gui_particles import rendered, win, settle
from test_optics import optical_backend


def model3d():
    model = B.new_model("3D", [], None)
    model.create("geom.block", model.component.child("geometry"), index=0, w="1", d="1", h="1")
    node = model.create("results.optical", model.results, packets=4000, batches=8, threads=2,
                        mesh_size=8, histories=4)
    material = model.create("optical.material", node, absorption="0.4", scattering="2")
    material.selection.all = True
    model.create("optical.source", node)
    return model, node


def test_cad_adapter_and_signature(tmp_path):
    model, node = model3d()
    before = model.to_dict()
    case = configuration(model, node)
    assert case.mesh.n_cells > 10 and case.mesh.volumes.sum() == pytest.approx(1)
    assert model.to_dict() == before
    signature = input_signature(model, node)
    node.props["quantity"] = "standard_error"
    assert input_signature(model, node) == signature
    node.children[0].props["absorption"] = "0.5"
    assert input_signature(model, node) != signature
    model.component.props["sdim"] = "2D"
    with pytest.raises(ValueError, match="3D"):
        configuration(model, node)


def test_real_optical_settings_worker_plot_statistics_persistence(win, tmp_path):
    w = win
    model, node = model3d()
    w._set_model(model, None, str(tmp_path / "work"))
    settle(w)
    w.on_node_selected(node)
    QApplication.processEvents()
    assert w.settings.editor("batches") is not None
    for child in node.children:
        w.on_node_selected(child)
        QApplication.processEvents()
    settle(w)
    w.on_node_selected(node)
    QApplication.processEvents()
    ticks, timer = [], QTimer(w)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(1)
    buttons = {b.text(): b for b in w.settings.header.findChildren(QPushButton)}
    buttons["Compute"].click()
    assert w.busy() and w.job.postprocessing_job
    settle(w, limit=90)
    timer.stop()
    assert ticks
    result = w.optical.result(node)
    assert result.diagnostics()["transport_resolved"]
    assert w.graphics.mode == "results"
    assert "cell averages" in w.graphics._scene.title
    w.on_settings_action("Rays", node)
    assert "selected photon histories" in w.graphics._scene.title
    w.on_settings_action("Statistics", node)
    assert w.dock_table.isVisible()
    node.props["quantity"] = "standard_error"
    w.on_settings_action("Plot", node)
    if rendered(w):
        w.graphics.snapshot(str(tmp_path / "optical.png"), 400, 300)
        assert (tmp_path / "optical.png").stat().st_size > 1000
    result.export(tmp_path / "fluence.csv")
    assert json.loads((tmp_path / "fluence.json").read_text())["case_sha256"] == result.metadata["case_sha256"]
    filename = str(tmp_path / "optics.esm")
    project.save(model, filename, w.workdir)
    loaded, restored = project.load(filename)
    w._set_model(loaded, filename, restored)
    settle(w)
    got = loaded.by_tag(node.tag)
    assert np.array_equal(w.optical.result(got).values(), result.values())
    got.children[0].props["scattering"] = "10"
    with pytest.raises(ValueError, match="inputs changed"):
        w.optical.result(got)
