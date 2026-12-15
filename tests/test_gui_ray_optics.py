"""Ray Optics in the GUI: physics features, spectral editor, Compute of a Ray Tracing study, results and menus."""
import json

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QPushButton

from elmerstudio.core import ray_optics as RO
from test_gui_particles import win, settle  # noqa: F401  (fixture)
from test_optics import optical_backend  # noqa: F401  (fixture)
from test_ray_optics import slab


def test_ray_tracing_study_in_gui(win, optical_backend, tmp_path):  # noqa: F811
    w = win
    m, ph, st, faces = slab()
    w._set_model(m, None, str(tmp_path / "work"))
    settle(w)
    # every Ray Optics node shows its settings; spectral properties get the table editor button
    for node in (ph, *ph.children, st, RO.raytrace_step(st)):
        w.on_node_selected(node)
        QApplication.processEvents()
    w.on_node_selected(ph.children[0])
    QApplication.processEvents()
    assert w.settings.editor("absorption") is not None
    assert any(b.text() == "Table…" for b in w.settings.findChildren(QPushButton))
    # study header: Compute, Preview, Estimate Resources
    w.on_node_selected(st)
    QApplication.processEvents()
    assert [a[0] for a in w.header_actions(st)] == ["Compute", "Preview", "Estimate Resources"]
    rows = dict((k, v) for k, v in w.rayoptics.estimate(st))
    assert rows["launched_packets"] == 16000
    # Compute through the normal study path
    w.compute(st)
    assert w.busy() and w.job.keep_cancelled_result
    settle(w, limit=120)
    ds = next(d for d in w.datasets() if d.kind == "dset.optical")
    plots = [n for n in m.results.children if n.kind == "raytrace.plot" and n.get("data") == ds.tag]
    assert len(plots) == 3 and w.graphics.mode == "results"
    assert "fluence_rate" in w.graphics._scene.title
    report = next(n for n in m.results.children if n.kind == "raytrace.report")
    table = dict((k, v) for k, v in w.rayoptics.report(report))
    assert table["Detector Detector 1: power"] == pytest.approx(0.6 * np.exp(-1) + 0.4, rel=1e-9)
    for plot in plots:
        w.on_settings_action("Plot", plot)
        assert plot.label.split(" (")[0] in w.graphics._scene.title
    plots[0].props.update(view="grid", slice_axis="y")
    w.on_settings_action("Plot", plots[0])
    assert "voxel" in w.graphics._scene.title
    plots[0].props.update(view="slice", band="2", log=True)
    w.on_settings_action("Plot", plots[0])
    assert "650 nm" in w.graphics._scene.title
    w.graphics.snapshot(str(tmp_path / "ray.png"), 400, 300)
    assert (tmp_path / "ray.png").stat().st_size > 1000
    result = w.rayoptics.result(plots[1])
    for view, ext in (("surface", ".vtp"), ("rays", ".vtp"), ("grid", ".vti"), ("slice", ".vtu")):
        path = str(tmp_path / f"out_{view}{ext}")
        w.rayoptics.export_to(result, view, path)
        assert (tmp_path / f"out_{view}{ext}").stat().st_size > 200
    # a second Compute reuses the result nodes; Preview marks the result as a preview
    w.compute(st, preview=True)
    settle(w, limit=120)
    assert len([n for n in m.results.children if n.kind == "raytrace.plot"]) == 3
    assert ("Status", "PREVIEW — not converged") in [tuple(r) for r in w.rayoptics.report(report)]
    assert RO.raytrace_step(st).get("mode") == "production"


def test_spectral_editor_roundtrip(win, tmp_path):  # noqa: F811
    from elmerstudio.ui.spectral_editor import SpectralEditor, read_table_file, spectral_summary
    dlg = SpectralEditor("n", "[[400, 1.5], [700, 1.48]]", "", win)
    assert dlg.mode.currentText() == "Table" and json.loads(dlg.value()) == [[400, 1.5], [700, 1.48]]
    dlg._add_row()
    dlg.table.setCurrentCell(2, 0)
    dlg.table.paste("800\t1.47\n900\t1.46")
    assert json.loads(dlg.value())[-1] == [900, 1.46]
    dlg.table.item(3, 0).setText("750")                     # not increasing -> rejected, OK disabled
    dlg._changed()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    csv = tmp_path / "t.csv"
    csv.write_text("wavelength_nm,value\n500,0.1\n600,0.2\n")
    assert read_table_file(csv) == [[500, 0.1], [600, 0.2]]
    dlg.load_file(csv)
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.mode.setCurrentText("Formula")
    dlg.formula.setText("1.5 + 0.004/lambda_um**2")
    dlg.lo.setText("400")
    dlg.hi.setText("700")
    assert json.loads(dlg.value()) == {"formula": "1.5 + 0.004/lambda_um**2", "range_nm": [400.0, 700.0]}
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert spectral_summary(dlg.value()) == "formula, 400.0–700.0 nm"
    dlg.mode.setCurrentText("Constant")
    dlg.const.setText("n_glass")
    assert dlg.value() == "n_glass" and dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
