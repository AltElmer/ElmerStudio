"""Normal Qt entry points for single-phase flow and optical memory settings."""
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QTreeWidgetItemIterator

from elmerstudio.core import builder as B, ray_optics as ro
from elmerstudio.core.physics import TURBULENT_FLOW_PRESET
from elmerstudio.ui.model_builder import display_text
from elmerstudio.ui.wizard import ModelWizard
from test_gui_particles import win, settle  # noqa: F401


def test_flow_presets_in_wizard_ribbon_and_settings(win, tmp_path):  # noqa: F811
    wizard = ModelWizard(win)
    wizard.sdim = "2Daxi"
    wizard._fill_tree()
    it = QTreeWidgetItemIterator(wizard.tree)
    while it.value() and "Turbulent Flow" not in it.value().text(0):
        it += 1
    assert it.value() is not None
    wizard.tree.setCurrentItem(it.value())
    wizard._add()
    assert wizard.added == [TURBULENT_FLOW_PRESET]
    wizard._to_study()
    general = wizard.stree.topLevelItem(0)
    assert not general.child(0).isDisabled()
    assert general.child(1).isDisabled()
    wizard.close()

    m = B.new_model("2D", [], "stationary")
    win._set_model(m, None, str(tmp_path / "work"))
    settle(win)
    menu = QMenu()
    win._fill_add_physics(menu)
    flow = next(a.menu() for a in menu.actions() if a.text() == "Fluid Flow")
    pick = next(a for a in flow.actions() if "Turbulent Flow" in a.text())
    assert isinstance(pick, QAction)
    pick.trigger()
    ph = m.component.child("physics.spf")
    win.on_node_selected(ph)
    assert display_text(ph) == "Turbulent Flow (spf)"
    assert win.settings.editor("turb_relax") is not None
    assert win.settings.editor("turb_intensity") is None
    m.studies()[0].props["backend"] = "openfoam"
    win.on_node_selected(ph)
    assert win.settings.editor("turb_intensity") is not None
    assert win.settings.editor("turb_relax") is None
    selector = win.settings.editor("turbulence_model")
    selector.setCurrentIndex(selector.findData("laminar"))
    assert display_text(ph) == "Laminar Flow (spf)"
    assert win.settings.h_title.text() == "Laminar Flow"


def test_optical_memory_controls_switch_and_preserve_values(win, tmp_path):  # noqa: F811
    m = B.new_model("3D", ["optics"], "raytrace")
    step = ro.raytrace_step(m.studies()[0])
    win._set_model(m, None, str(tmp_path / "work"))
    settle(win)
    win.on_node_selected(step)
    selector = win.settings.editor("memory_mode")
    assert selector.currentData() == "automatic"
    assert win.settings.editor("memory_limit_mb") is None
    assert win.settings.editor("memory_reserve_mb").value() == 512
    selector.setCurrentIndex(selector.findData("manual"))
    assert win.settings.editor("memory_reserve_mb") is None
    assert win.settings.editor("memory_limit_mb").value() == 2048
