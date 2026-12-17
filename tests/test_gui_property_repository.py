"""Library assignment, profile data editing and settings-unit round trips."""
import json

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QTabWidget, QVBoxLayout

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
    category = next(bulk.tree.topLevelItem(i) for i in range(bulk.tree.topLevelItemCount())
                    if bulk.tree.topLevelItem(i).text(0).startswith("TracePro"))
    bulk.tree.setCurrentItem(category.child(0))
    capture(manager, "01-unified-native-library")
    bulk.applyOpticalRequested.emit(label)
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
