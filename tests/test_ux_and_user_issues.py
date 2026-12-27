"""Tests for Milestone A: Bossak/Newmark timestepping (#43), model-only save (#44),
persistent user material library (#34), cancellable meshing (#45), and dark theme / live font scaling."""
from __future__ import annotations

import json
import os
import threading
import time
import zipfile

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core import materials, project
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import MeshCancelled, MeshRunner, build_mesh
from elmerstudio.core.sif import SifError, build_sif


# --------------------------------------------------------------------------- #43: Bossak Alpha & Newmark Beta
def _transient_solid_model():
    m = B.new_model("2D")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="0.1", h="0.02")
    mats = m.component.child("materials")
    materials.make_material(m, mats, "Structural steel", all_domains=True)
    ph = B.add_physics(m, "solid")
    B.add_feature(m, ph, "solid.fixed", [4])
    st = B.add_study(m, "time")
    step = st.child("study.time")
    step.props["times"] = "range(0,0.01,0.05)"
    return m, st, step


def test_study_time_bossak_and_newmark_sif():
    m, st, step = _transient_solid_model()
    geo = build_geometry(m)

    # Default BDF keeps backwards-compatible Simulation BDF + Solid Bossak default
    sif_default = build_sif(m, st, step, geo).text
    assert 'Timestepping Method = String "BDF"' in sif_default
    assert "BDF Order = Integer 2" in sif_default
    assert 'Timestepping Method = String "Bossak"' in sif_default
    assert "Bossak Alpha" not in sif_default

    # Explicit Bossak with alpha = 0.0 (zero numerical damping)
    step.props["method"] = "bossak"
    step.props["bossak_alpha"] = "0.0"
    sif_bossak0 = build_sif(m, st, step, geo).text
    assert 'Timestepping Method = String "Bossak"' in sif_bossak0
    assert "Bossak Alpha = Real 0.0" in sif_bossak0
    assert "BDF Order" not in sif_bossak0

    # Bossak with global parameter expression
    m.global_defs.child("params").props["table"] = [{"name": "alpha0", "expr": "-0.15", "descr": "Bossak damping"}]
    step.props["bossak_alpha"] = "alpha0"
    sif_param = build_sif(m, st, step, geo).text
    assert "Bossak Alpha = Real -0.15" in sif_param

    # Explicit Newmark with beta = 0.25
    step.props["method"] = "newmark"
    step.props["newmark_beta"] = "0.25"
    sif_newmark = build_sif(m, st, step, geo).text
    assert 'Timestepping Method = String "Newmark"' in sif_newmark
    assert "Newmark Beta = Real 0.25" in sif_newmark
    assert "Bossak Alpha" not in sif_newmark

    # Invalid parameter raises SifError
    step.props["newmark_beta"] = "not_a_number??"
    with pytest.raises(SifError):
        build_sif(m, st, step, geo)


# --------------------------------------------------------------------------- #34: Persistent User Material Library
def test_user_material_library_crud_and_import_export(tmp_path, monkeypatch):
    monkeypatch.setenv("ELMERSTUDIO_DATA", str(tmp_path / "data"))
    assert materials.load_user_materials() == {}

    # Save a new user material
    path = materials.save_user_material(
        "My Custom Alloy",
        {"rho": "7900", "k": "24.5", "Cp": "480", "E": "195e9", "nu": "0.31"},
        category="Custom Metals",
        color=(120, 140, 160),
        note="Lab measurement at 25 degC",
    )
    assert os.path.isfile(path)
    loaded = materials.load_user_materials()
    assert "My Custom Alloy" in loaded
    cat, vals, rgb, note = loaded["My Custom Alloy"]
    assert cat == "Custom Metals"
    assert vals["k"] == "24.5"
    assert rgb == (120, 140, 160)
    assert "Lab measurement" in note

    # Combined library + categories + make_material
    all_mats = materials.all_materials()
    assert "My Custom Alloy" in all_mats
    assert "Copper" in all_mats
    cats = materials.library_categories()
    assert "My Custom Alloy" in cats["Custom Metals"]

    m = B.new_model("2D")
    node = materials.make_material(m, m.component.child("materials"), "My Custom Alloy", all_domains=True)
    assert node.label == "My Custom Alloy"
    assert node.props["values"]["E"] == "195e9"

    # Export and re-import into a fresh data folder
    export_file = str(tmp_path / "exported.json")
    n_exp = materials.export_user_materials(export_file)
    assert n_exp == 1

    monkeypatch.setenv("ELMERSTUDIO_DATA", str(tmp_path / "data2"))
    assert materials.load_user_materials() == {}
    imported = materials.import_user_materials(export_file)
    assert imported == ["My Custom Alloy"]
    assert "My Custom Alloy" in materials.load_user_materials()

    # Delete removes user material without affecting built-ins
    assert materials.delete_user_material("My Custom Alloy") is True
    assert materials.delete_user_material("My Custom Alloy") is False
    assert "My Custom Alloy" not in materials.all_materials()
    assert "Copper" in materials.all_materials()


# --------------------------------------------------------------------------- #45: Cancellable Meshing
def test_mesh_runner_runs_in_subprocess():
    m = B.new_model("2D")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="0.1", h="0.05")
    direct = build_mesh(m)
    runner = MeshRunner(m)
    sub = runner.run()
    assert sub.stats["elements"] == direct.stats["elements"]
    assert sub.stats["nodes"] == direct.stats["nodes"]
    assert sub.sdim == 2


def test_mesh_runner_cancel_before_and_during_run():
    # Immediate cancellation before start
    m = B.new_model("2D")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.1", h="0.05")
    r0 = MeshRunner(m)
    r0.stop()
    with pytest.raises(MeshCancelled):
        r0.run()

    # Mid-flight cancellation of a heavy 3D mesh (extremely fine sphere)
    m3 = B.new_model("3D")
    m3.create("geom.sphere", m3.component.child("geometry"), index=0, r="1.0")
    mn = m3.component.child("mesh")
    mn.props["size"] = "1"  # Extremely fine
    mn.props["order"] = "2"
    r = MeshRunner(m3)
    stopper = threading.Timer(0.25, r.stop)
    t0 = time.monotonic()
    stopper.start()
    try:
        with pytest.raises(MeshCancelled):
            r.run()
    finally:
        stopper.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"Mesh cancellation took too long ({elapsed:.2f}s)"
    assert r._proc is None


# --------------------------------------------------------------------------- GUI tests (#44, #34, #45, Dark Theme)
@pytest.fixture(scope="module")
def gui_win(tmp_path_factory):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from elmerstudio.ui import theme
    from elmerstudio.ui.main_window import MainWindow

    base = tmp_path_factory.mktemp("ux_gui")
    old_data = os.environ.get("ELMERSTUDIO_DATA")
    os.environ["ELMERSTUDIO_DATA"] = str(base / "appdata")
    app = QApplication.instance() or QApplication([])
    theme.apply(app, 9.0, mode="light")
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(str(base / "settings.ini"), QSettings.IniFormat)
    try:
        yield w
    finally:
        w.stop_job()
        if w.job is not None:
            w.job.wait(5000)
        w.dirty = False
        w.close()
        theme.apply(app, 9.0, mode="light")
        if old_data is None:
            os.environ.pop("ELMERSTUDIO_DATA", None)
        else:
            os.environ["ELMERSTUDIO_DATA"] = old_data


def test_save_model_only_and_clear_solutions_gui(gui_win, tmp_path):
    m = B.new_model("2D")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.1", h="0.05")
    st = B.add_study(m, "stationary")
    gui_win._set_model(m, None, project.new_workdir())

    # Plant a bulky dummy solution folder (with meta.json + results/) inside workdir
    sol_dir = os.path.join(gui_win.workdir, st.tag)
    os.makedirs(os.path.join(sol_dir, "results"), exist_ok=True)
    with open(os.path.join(sol_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"kind": "study.stationary"}, f)
    with open(os.path.join(sol_dir, "results", "case_t0001.vtu"), "wb") as f:
        f.write(os.urandom(65536))

    full_path = str(tmp_path / "full.esm")
    lean_path = str(tmp_path / "model_only.esm")
    assert gui_win.file_save_as(full_path)
    assert gui_win.file_save_model_only(lean_path)

    assert os.path.getsize(lean_path) < os.path.getsize(full_path)
    with zipfile.ZipFile(lean_path) as zf:
        names = zf.namelist()
        assert not any(n.startswith("work/") for n in names)
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["solutions"] == "excluded"

    # Reload model-only archive without integrity warnings
    reloaded, _work2 = project.load(lean_path)
    assert reloaded.component is not None
    assert not getattr(reloaded, "load_problems", [])

    # Clear Solutions removes workdir study folders and marks model dirty
    assert os.path.isdir(sol_dir)
    gui_win.clear_solutions()
    assert not os.path.isdir(sol_dir)
    assert gui_win.dirty is True


def test_save_material_to_user_library_gui(gui_win):
    m = B.new_model("2D")
    mat = m.create("material", m.component.child("materials"), label="Titanium Ti-6242")
    mat.props["values"] = {"rho": "4540", "E": "114e9", "nu": "0.32"}
    gui_win._set_model(m, None, project.new_workdir())

    gui_win.save_material_to_library(mat)
    assert "Titanium Ti-6242" in materials.load_user_materials()
    # Material browser reloaded and contains the new material
    found = False
    for i in range(gui_win.matbrowser.tree.topLevelItemCount()):
        ci = gui_win.matbrowser.tree.topLevelItem(i)
        for j in range(ci.childCount()):
            if ci.child(j).data(0, 0x0100) == "Titanium Ti-6242":
                found = True
    assert found


def test_gui_stop_cancels_meshing_and_keeps_model_intact(gui_win):
    from PySide6.QtWidgets import QApplication

    m = B.new_model("3D")
    m.create("geom.sphere", m.component.child("geometry"), index=0, r="1.0")
    mn = m.component.child("mesh")
    mn.props["size"] = "1"
    mn.props["order"] = "2"
    gui_win._set_model(m, None, project.new_workdir())
    tree_tags_before = [n.tag for n in gui_win.model.root.walk()]

    gui_win.build_mesh()
    assert gui_win.busy()
    assert gui_win.act["stop"].isEnabled()

    # Cancel promptly while worker is running
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.2:
        QApplication.processEvents()
        time.sleep(0.02)
    gui_win.stop_job()

    deadline = time.monotonic() + 10.0
    while gui_win.busy() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)

    assert not gui_win.busy()
    assert gui_win.mesh is None
    assert [n.tag for n in gui_win.model.root.walk()] == tree_tags_before


def test_dark_theme_and_live_font_scaling(gui_win):
    from PySide6.QtWidgets import QApplication
    from elmerstudio.ui import theme

    app = QApplication.instance()
    h_light_9 = gui_win.ribbon.stack.height()

    gui_win.apply_appearance(mode="dark", font_pt=13.0)
    assert theme.current_mode() == "dark"
    assert theme.current_pt() == pytest.approx(13.0)
    assert gui_win.qs.value("ui_theme") == "dark"
    assert float(gui_win.qs.value("font_pt")) == pytest.approx(13.0)
    assert theme.PALETTES["dark"]["WINDOW"] in app.styleSheet()
    assert app.font().pointSizeF() == pytest.approx(13.0)
    assert gui_win.ribbon.stack.height() > h_light_9

    gui_win.apply_appearance(mode="light", font_pt=9.0)
    assert theme.current_mode() == "light"
    assert theme.current_pt() == pytest.approx(9.0)
    assert theme.PALETTES["light"]["WINDOW"] in app.styleSheet()
    assert gui_win.ribbon.stack.height() == h_light_9
