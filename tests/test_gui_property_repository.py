"""Library assignment, profile data editing and settings-unit round trips."""
import json

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QDialogButtonBox, QLineEdit, QPushButton, QTabWidget, QVBoxLayout

from elmerstudio.core import builder, optical_catalog, tracepro_import
from elmerstudio.core.property_repository import ConversionPolicy, imported_names, rebuild_conversions
from elmerstudio.ui.distribution_plot import show_distributions
from elmerstudio.ui.optical_library_manager import OpticalLibraryManager
from elmerstudio.ui.panes import MplCanvas
from elmerstudio.ui.source_profile_editor import SourceProfileEditor
from test_gui_particles import settle, win  # noqa: F401
from test_gui_spectral_response import capture
from test_optical_catalog import source  # noqa: F401


def test_unified_manager_renders_copies_and_assigns_generated_material(win, source, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    with tracepro_import.open_database(source) as database:
        optical_catalog.import_catalog(database, dry_run=False)
    rebuild_conversions(ConversionPolicy(zero_scattering=True))
    source.rename(tmp_path / "source-unavailable.db")
    model = builder.new_model("3D", ["optics"], "raytrace")
    medium = model.component.child("physics.optics").child("optics.medium")
    win._set_model(model, None, str(tmp_path / "work"))
    settle(win)
    manager = OpticalLibraryManager(win, medium)
    manager.resize(835, 540)
    manager.show()
    tabs = manager.findChild(QTabWidget)
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "Bulk Materials", "Surface Properties", "Optical Sources", "Spectral Responses", "Survival Models", "Photochemical"]
    label = imported_names("bulk")[0][0]
    bulk = tabs.widget(0)
    bulk.search.setText(label.rstrip().split(" / ")[-1].split(" · ")[0])
    assert not bulk.tree.items[label].isHidden()
    bulk.tree.select_key(label)
    capture(manager, "01-unified-native-library")
    bulk.search.setText("no such material")
    assert bulk._selected_name() is None
    bulk._apply_optical()
    assert "optical_origin" not in medium.meta
    bulk.search.clear()
    bulk.tree.select_key(label)
    bulk._apply_optical()
    assert json.loads(medium.get("n")) == [[250., 1.4], [260., 1.41]]
    assert medium.meta["optical_origin"]["raw_sha256"]


def test_source_table_and_narrow_distribution(win):
    editor = SourceProfileEditor(dict(spectrum="[[400,0.4],[500,0.6]]", spectrum_mode="density",
                                      angular="Lambertian", cone_deg="25"), win)
    editor.resize(720, 490)
    editor.show()
    editor.table.setCurrentCell(1, 0)
    editor.table.paste("510	0.8")
    assert json.loads(editor.properties()["spectrum"]) == [[400., .4], [510., .8]]
    editor.representation.setCurrentIndex(editor.representation.findData("lines"))
    assert len(editor.ax.containers) == 1
    capture(editor, "02-polychromatic-editor")
    editor.close()
    dialog = QDialog(win)
    layout = QVBoxLayout(dialog)
    plot = MplCanvas(dialog)
    layout.addWidget(plot)
    dialog.resize(400, 500)
    dialog.show()
    QApplication.processEvents()
    show_distributions(plot, [("", {"quantity": "Radiant exposure", "unit": "J/m^2",
                                    "population_weight": 1, "populations": {}, "bin_edges": [0, 1, 2],
                                    "bin_weight": [.5, .5], "pdf": [.5, .5],
                                    "ecdf_dose": [.5, 1.5], "ecdf": [.5, 1]})])
    assert plot.fig.axes[0].get_subplotspec().get_gridspec().ncols == 1
    assert plot.canvas.width() >= 300
    capture(dialog, "03-narrow-distribution")
    dialog.close()


def test_settings_select_engineering_units_without_reinterpreting_expressions(win, tmp_path):
    model = builder.new_model("3D", ["spf"], "stationary")
    inlet = model.create("spf.inlet", model.component.child("physics.spf"),
                         type="volume_rate", volume_rate="0.001")
    win._set_model(model, None, str(tmp_path / "work"))
    settle(win)
    win.tree.select(inlet)
    win.on_node_selected(inlet)
    e = win.settings.editor("volume_rate")
    unit = next(c for c in win.settings.findChildren(QComboBox) if c.property("quantity_unit_for") == "volume_rate")
    unit.setCurrentIndex(unit.findData("L/min"))
    assert float(e.text()) == pytest.approx(60.)
    assert inlet.get("volume_rate") == "0.001"
    e.setText("12")
    e.editingFinished.emit()
    assert float(inlet.get("volume_rate")) == pytest.approx(.0002)
    e.setText("12[L/min]")
    e.editingFinished.emit()
    unit.setCurrentIndex(unit.findData("m^3/h"))
    assert inlet.get("volume_rate") == e.text() == "12[L/min]"
    QApplication.processEvents()
    capture(win, "04-inlet-engineering-units")
    win.set_prop(inlet, "type", "mass_rate", rebuild=True)
    QApplication.processEvents()
    kg = next(c for c in win.settings.findChildren(QComboBox) if c.isVisible() and
              c.property("quantity_unit_for") == "mass_rate")
    kg.setCurrentIndex(kg.findData("kg/h"))
    mass = win.settings.editor("mass_rate")
    mass.setText("36")
    mass.editingFinished.emit()
    assert float(inlet.get("mass_rate")) == pytest.approx(.01)
    capture(win, "05-mass-inlet-engineering-units")


def test_protected_source_editor_opens_and_saves_without_nested_event_loop(win, tmp_path, monkeypatch):
    from elmerstudio.core import optical_profiles

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    model = builder.new_model("3D", ["optics"], "raytrace")
    feature = builder.add_feature(model, model.component.child("physics.optics"), "optics.surfsrc", [1])
    win._set_model(model, None, str(tmp_path / "work"))
    manager = OpticalLibraryManager(win, feature)
    manager.show()
    panel = manager.findChild(QTabWidget).currentWidget()
    original = "Built-in / Ideal 275 nm · Lambertian"
    assert not panel.list.topLevelItem(0).isExpanded()
    panel.search.setText("275 mono")
    assert not panel.list.items[original].isHidden()
    panel.list.select_key(original)
    action = next(b for b in panel.findChildren(QPushButton) if b.text() == "Edit…")
    timed_out = []
    watchdog = QTimer(panel)
    watchdog.setSingleShot(True)

    def close_stalled_editor():
        timed_out.append(True)
        modal = QApplication.activeModalWidget()
        if modal is not None and modal is not manager:
            modal.reject()

    watchdog.timeout.connect(close_stalled_editor)
    watchdog.start(2000)
    action.click()
    watchdog.stop()
    assert not timed_out, "Edit entered a blocking modal loop"
    editor = panel._editor
    assert editor.isVisible() and editor.properties()["line_nm"] == "275"
    capture(editor, "s1c-ideal-275-copy-draft")
    editor.buttons.button(QDialogButtonBox.Cancel).click()
    assert not optical_profiles.profile_path().exists()
    action.click()
    editor = panel._editor
    editor.findChild(QLineEdit, "profileName").setText("Test emitter")
    editor.line.setText("277")
    editor.buttons.button(QDialogButtonBox.Ok).click()
    assert panel.selected() == ["User / Test emitter"]
    stored = optical_profiles.user_profiles()["source"]["Test emitter"]
    assert stored["properties"]["line_nm"] == "277"
    action.click()
    assert panel._editor.properties()["line_nm"] == "277"
    panel._editor.reject()
    panel.apply()
    assert feature.get("line_nm") == "277"
    assert feature.meta["optical_profile"]["property_id"] == stored["property_id"]


def test_optical_medium_from_internal_transmission_editor(win, tmp_path, monkeypatch):
    from elmerstudio.core.optical_library import lookup
    from elmerstudio.ui.optical_medium_editor import OpticalMediumEditor

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    editor = OpticalMediumEditor(win)
    editor.show()
    editor.name.setText("Synthetic liquid")
    editor.index.setText("1.34")
    editor.path.setText("10")
    editor.table.setCurrentCell(0, 0)
    editor.table.paste("250\t90\n260\t80")
    save = editor.buttons.button(QDialogButtonBox.Ok)
    assert not save.isEnabled()
    editor.assumption.setChecked(True)
    assert save.isEnabled()
    capture(editor, "s1c-liquid-transmission-editor")
    save.click()
    values = lookup("Synthetic liquid")
    assert values["optical_origin"]["path_m"] == .01
    assert [row[1] for row in json.loads(values["absorption"])] == pytest.approx([10.5360515658, 22.3143551314])
