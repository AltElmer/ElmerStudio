"""Ray Optics in the GUI: physics features, spectral editor, Compute of a Ray Tracing study, results and menus."""
import json

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QPushButton

from elmerstudio.core import ray_optics as RO
from test_gui_particles import rendered, win, settle  # noqa: F401  (fixture)
from test_optics import optical_backend  # noqa: F401  (fixture)
from test_ray_optics import slab


def test_ray_tracing_study_in_gui(win, optical_backend, tmp_path, monkeypatch):  # noqa: F811
    w = win
    # Offline, no bundled archive, no system FEM solver. Use the ribbon, not a direct callback.
    w.inst = None
    monkeypatch.setenv("ELMERSTUDIO_OFFLINE", "1")
    monkeypatch.setenv("ELMERSTUDIO_DATA", str(tmp_path / "empty"))
    monkeypatch.delenv("ELMERSTUDIO_BUNDLE", raising=False)
    monkeypatch.setattr("elmerstudio.core.solvers.install", lambda *a, **k: pytest.fail("Unexpected FEM install"))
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
    assert [a[0] for a in w.header_actions(st)] == ["Compute", "Preview", "Estimate Resources", "Inspect Setup"]
    rows = dict((k, v) for k, v in w.rayoptics.estimate(st))
    assert rows["launched_packets"] == 16000
    # Compute through the normal study path
    w.update_actions()
    assert w.act["compute"].isEnabled() and w.act["compute2"].isEnabled()
    assert not any(w.act[k].isEnabled() for k in ("show_sif", "show_sif2", "export_case", "export_case2", "show_solver"))
    w.act["compute"].trigger()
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
    if rendered(w):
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
    assert "PREVIEW" in w.graphics._scene.title
    assert w.rayoptics.result(ds).identity() == result.identity()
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


def test_tracepro_features_in_gui(win, optical_backend, tmp_path):  # noqa: F811
    """Thin film / ABg finish settings, Ray File Source, Optical Optimization ribbon command, path sort and sweep
    tables of the Optical Report."""
    from test_ray_optics import with_parameter
    from elmerstudio.core.model import REGISTRY
    w = win
    m, ph, st, faces = slab(absorption="k")
    with_parameter(m, "k", "0")
    ph.props["exterior"] = "ambient"
    w._set_model(m, None, str(tmp_path / "work"))
    settle(w)
    fin = w.create_node("optics.finish", ph)
    fin.props.update(finish="coating", specular="0", diffuse="0", absorption="0", film=True, scatter="brdf")
    w.on_node_selected(fin)
    QApplication.processEvents()
    for key in ("layers", "front_domain", "brdf_A", "brdf_g"):
        assert w.settings.editor(key) is not None, key
    assert w.settings.editor("btdf_A") is None                      # hidden unless transmitted scatter is on
    raysrc = w.create_node("optics.raysrc", ph)
    w.on_node_selected(raysrc)
    QApplication.processEvents()
    assert w.settings.editor("file") is not None
    w.delete_node(raysrc)
    w.delete_node(fin)
    # Optical Optimization from the Study ribbon (only for Ray Tracing studies)
    w.tree.select(st)
    QApplication.processEvents()
    w.add_optical_optimization()
    opt = st.child("study.opticopt")
    assert opt is not None and opt.get("detector") == "Detector 1" and opt.get("params")[0]["name"] == "k"
    assert "study.opticopt" in REGISTRY["study"].child_kinds(st)
    w.delete_node(opt)
    m.create("study.sweep", st, index=0, pname="k", pvalues="0 10")
    RO.raytrace_step(st).props.update(path_depth=8)
    w.compute(st)
    settle(w, limit=180)
    report = next(n for n in m.results.children if n.kind == "raytrace.report")
    report.props["content"] = "sweep"
    rows = w.rayoptics.report(report)
    assert len(rows) == 2 and rows[1][-2] == pytest.approx(np.exp(-1), rel=1e-6)   # ambient launch nudge
    report.props["content"] = "paths"
    rows = w.rayoptics.report(report)
    assert rows[0][7] == "escaped @ boundary %d (Detector 1)" % faces["x+"]
    assert rows[0][1] == pytest.approx(np.exp(-1), rel=1e-6)
    ds = next(d for d in w.datasets() if d.kind == "dset.optical")
    ds.props["sweep_case"] = 1
    report.props["content"] = "summary"
    table = dict((k, v) for k, v in w.rayoptics.report(report))
    assert table["Detector Detector 1: power"] == pytest.approx(1.0, rel=1e-6)


def test_blank_wizard_offers_ray_tracing(win):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTreeWidgetItemIterator
    from elmerstudio.ui.wizard import ModelWizard

    wizard = ModelWizard(win)
    wizard._dim("3D")
    items = QTreeWidgetItemIterator(wizard.tree)
    while items.value() and items.value().data(0, Qt.UserRole) != "optics":
        items += 1
    assert items.value() is not None
    wizard.tree.setCurrentItem(items.value())
    wizard._add()
    wizard._to_study()
    assert wizard.stree.currentItem().data(0, Qt.UserRole) == "raytrace"
    wizard._done()
    assert wizard.study == "raytrace"
