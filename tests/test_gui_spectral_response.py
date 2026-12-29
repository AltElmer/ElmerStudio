"""Qt profile library and saved dose response integration from normal entry points."""
import os
from pathlib import Path

from PySide6.QtWidgets import QDialog, QTabWidget

from elmerstudio.core import builder, dose_nodes as DN, project
from elmerstudio.core.spectral_response import ResponseLibrary, ResponseResult
from elmerstudio.ui.optical_library_manager import OpticalLibraryManager
from elmerstudio.ui.spectral_response import ResponseDialog
from test_gui_particles import settle, win  # noqa: F401
from test_spectral_response import dose, response


def capture(widget, name):
    target = os.environ.get("ELMERSTUDIO_M7_SCREENSHOTS")
    if target:
        path = Path(target)
        path.mkdir(parents=True, exist_ok=True)
        assert widget.grab().save(str(path / f"{name}.png"))


def test_response_library_and_saved_dose_action(win, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    profile = response(description="Synthetic demonstration of a relative curve.",
                       category="Detector sensitivity")
    ResponseLibrary().save(profile)
    manager = OpticalLibraryManager(win)
    tabs = manager.findChild(QTabWidget)
    index = next(i for i in range(tabs.count()) if tabs.tabText(i) == "Spectral Responses")
    tabs.setCurrentIndex(index)
    panel = tabs.currentWidget()
    panel.list.select_key(f"{profile.profile_id}:{profile.revision}")
    assert panel.selected()[0].digest() == profile.digest()
    assert len(panel.axes.lines) == 1
    capture(manager, "01-response-library")
    manager.close()

    model = builder.new_model("3D", [], None)
    node = model.create("results.dose", model.results)
    workdir = tmp_path / "work"
    folder = DN.folder(workdir, node)
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text('{"kind":"optical_dose"}', encoding="utf-8")
    dose().save(folder / "dose.npz")
    physical_bytes = (folder / "dose.npz").read_bytes()
    win._set_model(model, None, str(workdir))
    settle(win)
    win.tree.select(node)

    def choose(dialog):
        assert dialog.approximate.isHidden()
        dialog.profile.setCurrentIndex(1)
        dialog.physical.setChecked(True)
        capture(dialog, "02-apply-response")
        return QDialog.Accepted

    monkeypatch.setattr(ResponseDialog, "exec", choose)
    win.on_settings_action("Spectral Response…", node)
    settle(win)
    derived = ResponseResult.load(folder / "response.npz")
    assert derived.metadata["profile_sha256"] == profile.digest()
    assert (folder / "dose.npz").read_bytes() == physical_bytes
    assert win.dock_table.isVisible()
    capture(win, "03-derived-response-report")

    path = str(tmp_path / "response.esm")
    project.save(model, path, str(workdir))
    reopened, working = project.load(path)
    try:
        again = ResponseResult.load(DN.folder(working, reopened.by_tag(node.tag)) / "response.npz")
        assert again.metadata == derived.metadata
    finally:
        project.discard_workdir(working)
