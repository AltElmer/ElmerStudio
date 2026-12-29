"""Exercise fixed-field responses through the Dose Analysis settings action."""
import numpy as np
from PySide6.QtWidgets import QDialog, QInputDialog

from elmerstudio.core import builder, dose_nodes, project
from elmerstudio.core.biological_response import BiologicalResult, SurvivalLibrary
from elmerstudio.core.photochemistry import PhotochemicalResult
from elmerstudio.core.spectral_response import ResponseLibrary, ResponseProfile
from elmerstudio.ui.process_response import ProcessDialog
from test_biological_response import calibration
from test_gui_particles import settle, win  # noqa: F401
from test_gui_spectral_response import capture
from test_spectral_response import dose


def test_process_response_action_and_project_archive(win, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    SurvivalLibrary().save(calibration(valid_dose=(0., 100.)))
    library = ResponseLibrary()
    library.save(ResponseProfile("Synthetic yield", "quantum_yield", "events/absorbed photon",
                                 ((400, .5), (600, .5)), applicability="A", conditions="Synthetic"))
    library.save(ResponseProfile("Synthetic share", "absorption_share", "1", ((400, .2), (600, .2)),
                                 applicability="A", conditions="Synthetic", source="Synthetic attribution"))
    model = builder.new_model("3D", [], None)
    work = tmp_path / "work"
    specifications = (
        ("Biological", "fluence", "biological", BiologicalResult),
        ("Photochemical", "absorbed_volume", "photochemical", PhotochemicalResult),
    )
    nodes = []
    for title, quantity, filename, result_type in specifications:
        node = model.create("results.dose", model.results, label=title, mode="volume",
                            representation="voxels", volume_quantity=quantity)
        nodes.append(node)
        folder = dose_nodes.folder(work, node)
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text('{"kind":"optical_dose"}', encoding="utf-8")
        physical = dose(quantity=quantity)
        physical.metadata["result_id"] = filename + "-source"
        physical.metadata["request"].update(representation="voxels", duration_s=1.)
        physical.metadata["evaluation_grid"] = dict(shape=[2, 1, 1], origin=[0., 0., 0.], spacing=[1., 1., 1.])
        physical.observations["voxel_index"] = np.arange(2)
        physical.save(folder / "dose.npz")
    win._set_model(model, None, str(work))
    settle(win)
    for node, (title, quantity, filename, result_type) in zip(nodes, specifications):
        monkeypatch.setattr(QInputDialog, "getItem", lambda *args: (title, True))

        def choose(dialog):
            dialog.first.setCurrentIndex(1)
            dialog.second.setCurrentIndex(1)
            dialog.physical.setChecked(True)
            if title == "Photochemical":
                dialog.chem_confirmed.setChecked(True)
                dialog.species.setText("A")
                dialog.reaction.setText("Synthetic event")
            capture(dialog, filename + "-settings")
            return QDialog.Accepted

        monkeypatch.setattr(ProcessDialog, "exec", choose)
        win.tree.select(node)
        folder = dose_nodes.folder(work, node)
        source_bytes = (folder / "dose.npz").read_bytes()
        win.on_settings_action("Process Response…", node)
        settle(win)
        result = result_type.load(folder / (filename + ".npz"))
        assert result.metadata["source_metadata"]["result_id"] == filename + "-source"
        assert (folder / "dose.npz").read_bytes() == source_bytes
        assert win.dock_table.isVisible()
        capture(win, filename + "-result")
    path = str(tmp_path / "process.esm")
    project.save(model, path, str(work))
    reopened, restored = project.load(path)
    try:
        for node, (_, _, filename, result_type) in zip(nodes, specifications):
            folder = dose_nodes.folder(restored, reopened.by_tag(node.tag))
            assert result_type.load(folder / (filename + ".npz")).metadata == result_type.load(
                dose_nodes.folder(work, node) / (filename + ".npz")).metadata
    finally:
        project.discard_workdir(restored)
