"""Real Qt interaction for the stabilized property and result workflows."""
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QPushButton, QTabWidget

from elmerstudio.core import builder, project
from elmerstudio.ui.optical_library_manager import OpticalLibraryManager
from elmerstudio.ui.source_profile_editor import SourceProfileEditor
from test_gui_particles import settle, win  # noqa: F401
from test_gui_spectral_response import capture


def test_results_grouping_preserves_identity_and_missing_cases_do_not_follow_latest(win, tmp_path):
    model = builder.new_model("3D", ["optics", "spf"], "raytrace")
    study = model.studies()[0]
    flow = builder.add_study(model, "stationary")
    optical = model.create("dset.optical", model.results.child("results.datasets"), study=study.tag,
                           run_id="a" * 32, sweep_case=2)
    plot = model.create("raytrace.plot", model.results, data=optical.tag, view="surface")
    flow_solution = builder.solution_dataset(model, flow)
    flow_solution.props["sweepidx"] = "4"
    particle = model.create("results.particles", model.results, data=flow_solution.tag)
    dose = model.create("results.dose", model.results, mode="lagrangian", trajectories=particle.tag)
    model.create("raytrace.report", model.results, data=optical.tag)
    work = tmp_path / "work"
    marker = work / flow.tag / "sol_0_0" / "meta.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")
    # An invalid first case marker deliberately prevents the test from accidentally reading it as case 4.
    win._set_model(model, None, str(work))
    assert win.solution_of(flow_solution) is None
    assert win.rayoptics.unavailable(plot) is not None
    particle.props["data"] = "missing-explicit-dataset"
    assert win._dataset_for(particle) is None
    win.tree.select(plot)
    win.tree.tree.expandAll()
    win.resizeDocks([win.dock_tree, win.dock_settings], [355, 260], Qt.Vertical)
    item = win.tree.tree.currentItem()
    assert item.parent().text(0) == "Surface Irradiance"
    assert item.parent().parent().text(0) == "Optical Transport"
    assert "pinned " + "a" * 32 in item.toolTip(0)
    assert "Parameter case: 2" in item.toolTip(0)
    assert plot.parent is model.results
    capture(win, "s1-final-results-tree")
    win.set_prop(plot, "surface_quantity", "absorbed")
    assert win.tree.tree.currentItem().parent().text(0) == "Absorbed Power"
    win.tree.select(dose)
    assert win.dose.unavailable("Compute Dose", dose)
    win.dock_settings.show()
    win.dock_settings.raise_()
    win.tree.select(particle)
    win.on_node_selected(particle)
    settle(win)
    compute = next(button for name, button, _ in win.settings._action_buttons if name == "Compute")
    assert not compute.isEnabled()
    capture(win, "s1-final-prerequisites")
    archive = tmp_path / "regrouped.esm"
    project.save(model, str(archive), str(work), include_solutions=False)
    reopened, folder = project.load(str(archive))
    assert reopened.by_tag(plot.tag).parent is reopened.results
    assert reopened.by_tag(optical.tag).get("sweep_case") == 2
    assert reopened.by_tag(optical.tag).get("run_id") == "a" * 32
    project.discard_workdir(folder)


def test_spectral_table_undo_redo_and_library_preferences(win, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    editor = SourceProfileEditor(dict(spectrum="[[400,0.4],[500,0.6]]", spectrum_mode="density",
                                      angular="Lambertian"), win)
    editor.show()
    original = editor.value()
    editor.table.setCurrentCell(0, 0)
    editor.table.paste("410\t0.45\n520\t0.55")
    updated = editor.value()
    assert updated != original
    undo = next(b for b in editor.findChildren(QPushButton) if b.text() == "Undo")
    redo = next(b for b in editor.findChildren(QPushButton) if b.text() == "Redo")
    QTest.mouseClick(undo, Qt.LeftButton)
    assert editor.value() == original
    QTest.mouseClick(redo, Qt.LeftButton)
    assert editor.value() == updated
    capture(editor, "s1-final-table-redo")
    editor.reject()

    manager = OpticalLibraryManager(win)
    manager.show()
    tabs = manager.findChild(QTabWidget)
    tabs.setCurrentIndex(2)
    key = "Built-in / Ideal 275 nm · Lambertian"
    tree = tabs.currentWidget().list
    tree.select_key(key)
    tree._toggle_favorite(key)
    tree.set_view("favorites")
    assert all(item.isHidden() for entry, item in tree.items.items() if entry != key)
    manager.accept()
    again = OpticalLibraryManager(win)
    tabs = again.findChild(QTabWidget)
    assert tabs.currentIndex() == 2
    restored = tabs.currentWidget().list
    assert restored.currentItem().data(0, Qt.UserRole) == key
    assert key in restored.favorites and restored.recent[0] == key
    again.close()


def test_display_units_read_from_a_reopened_settings_store(win, tmp_path):
    model = builder.new_model("3D", ["spf"], "stationary")
    inlet = model.create("spf.inlet", model.component.child("physics.spf"), type="volume_rate", volume_rate=".002")
    win._set_model(model, None, str(tmp_path / "work"))
    settle(win)
    win.tree.select(inlet)
    combo = next(w for w in win.settings.findChildren(QComboBox)
                 if w.isVisible() and w.property("quantity_unit_for") == "volume_rate")
    combo.setCurrentIndex(combo.findData("L/min"))
    win.qs.sync()
    win.qs = QSettings(win.qs.fileName(), QSettings.IniFormat)
    win.settings.show_node(inlet)
    assert win.settings.editor("volume_rate").text() == "120"
    assert inlet.get("volume_rate") == ".002"


def test_scientific_import_reviews_before_revisions_are_written(win, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialogButtonBox, QPlainTextEdit

    from elmerstudio.core.spectral_response import ResponseLibrary
    from elmerstudio.ui.spectral_response import ResponseLibraryPanel

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    library = ResponseLibrary()
    panel = ResponseLibraryPanel(win, library, quantities=("quantum_yield", "molar_decadic"))
    panel.show()
    previews = []

    def respond(button):
        dialog = QApplication.activeModalWidget()
        if dialog is None:                      # the review is not open yet
            QTimer.singleShot(50, lambda: respond(button))
            return
        previews.append(dialog.findChild(QPlainTextEdit).toPlainText())
        QTest.mouseClick(dialog.findChild(QDialogButtonBox).button(button), Qt.LeftButton)

    QTimer.singleShot(100, lambda: respond(QDialogButtonBox.Cancel))
    panel.import_peroxide()
    assert library.records() == []
    QTimer.singleShot(100, lambda: respond(QDialogButtonBox.Save))
    panel.import_peroxide()
    assert len(library.records()) == 2
    assert "Decadic molar absorption coefficient" in previews[0]
    assert "mol/mol absorbed photons" in previews[1]
    assert panel.selected()[0].quantity == "molar_decadic"
    capture(panel, "s1-final-reviewed-photochemical-import")
    panel.close()
