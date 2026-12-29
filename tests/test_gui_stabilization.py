"""Desktop preparation, dose readiness, empty report and shutdown guards."""
from pathlib import Path
from threading import Event
import time

import numpy as np
from PySide6.QtWidgets import QApplication, QPushButton

from elmerstudio.core import builder as B, dose_nodes, project, ray_optics as RO
from elmerstudio.core.particles import TraceResult
from test_gui_particles import settle, win  # noqa: F401
from test_gui_spectral_response import capture
from test_optical_dose import particle
from test_ray_optics import slab


def test_study_backend_preparation_and_dose_readiness(win, tmp_path, monkeypatch):  # noqa: F811
    model, _, study, _ = slab()
    RO.raytrace_step(study).props.update(packets=256, histories=0)
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    compiler = tmp_path / "missing"
    with monkeypatch.context() as patch:
        patch.setenv("CXX", str(compiler))
        win._set_model(model, None, str(tmp_path / "work"))
        win.tree.select(study)
        win.act["compute"].trigger()
        settle(win, limit=60)
        assert win.dock_msg.isVisible()
        assert not list((tmp_path / "work").glob("*/optical/current.json"))
        capture(win, "01-backend-unavailable")
    # The normal Compute action builds in the background and continues the same study.
    win.act["compute"].trigger()
    settle(win, limit=90)
    assert list(cache.rglob("transport.*"))
    ds = next(d for d in win.datasets() if d.kind == "dset.optical")
    archived = RO.load_result(model, win.workdir, study)
    assert archived.diagnostics()["transport_resolved"]
    node = win.create_node("results.dose", model.results)
    assert node.get("mode") == "volume"
    assert node.get("optical_result") == ds.tag
    win.on_settings_action("Compute Dose", node)
    settle(win)
    assert dose_nodes.load_analysis(win.workdir, node).metadata["optical_identity"] == archived.identity()
    node.props.update(mode="lagrangian")
    win.settings.show_node(node)
    QApplication.processEvents()
    button = next(b for b in win.settings.header.findChildren(QPushButton) if b.text() == "Compute Dose"
                  and b.isVisible())
    assert not button.isEnabled()
    assert "trajectories" in button.toolTip()
    capture(win, "02-missing-trajectories")
    win.on_settings_action("Particle Setup", node)
    tr = model.by_tag(node.get("trajectories"))
    assert tr.kind == "results.particles"
    path = Path(win.workdir) / "particle_tracing" / tr.tag / "trace.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    observation = particle(1, [0, 1], [0, 2], status="max_time")
    observation.position = np.array([[.012, .009, .009], [.088, .009, .009]])
    TraceResult([observation], {}).save(path)
    win.tree.select(node)
    win.on_node_selected(node)
    win.on_settings_action("Compute Dose", node)
    settle(win)
    assert dose_nodes.load_analysis(win.workdir, node).statistics()["population_weight"] == 0
    assert len([t for t in win.plot1d.fig.texts if "No particles reached an outlet" in
                t.get_text().replace("\n", " ")]) == 1
    capture(win, "03-no-recovered-particles")


def test_shutdown_keeps_scratch_until_active_worker_finishes(win):  # noqa: F811
    work = Path(project.new_workdir())
    win._set_model(B.new_model("3D"), None, str(work))
    win.dirty = False
    entered, release, done = Event(), Event(), Event()

    def worker(_):
        entered.set()
        assert release.wait(10)
        assert work.is_dir()
        done.set()

    win._start_job(worker, "Synthetic background work", lambda _: None)
    try:
        deadline = time.monotonic() + 4
        while not entered.is_set() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(.01)
        assert entered.is_set()
        assert not win.close()
        assert work.is_dir()
    finally:
        release.set()
    settle(win)
    assert done.is_set()
    deadline = time.monotonic() + 5
    while win.isVisible() and time.monotonic() < deadline:       # it closes by itself when the job has stopped
        QApplication.processEvents()
        time.sleep(.01)
    assert not win.isVisible()
    assert not work.exists()


def test_optical_material_single_wavelength_and_source_preview(win):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTabWidget

    from elmerstudio.ui.optical_library_manager import OpticalLibraryManager

    manager = OpticalLibraryManager(win)
    manager.show()
    tabs = manager.findChild(QTabWidget)
    bulk = tabs.widget(0)
    waters = bulk.tree.findItems("Water UVT90", Qt.MatchStartsWith | Qt.MatchRecursive, 0)
    assert waters
    bulk.tree.setCurrentItem(waters[0])
    displayed = [bulk.props.item(i, j).text() for i in range(bulk.props.rowCount()) for j in (0, 1)]
    assert "Refractive index n at 254 nm" in displayed
    assert "outside valid range" not in displayed
    capture(manager, "04-water-library")
    source_index = next(i for i in range(tabs.count()) if tabs.tabText(i) == "Optical Sources")
    tabs.setCurrentIndex(source_index)
    source = tabs.currentWidget()
    source.list.select_key("Built-in / Ideal 275 nm · Lambertian")
    assert source.axes.has_data()
    assert source.angular.has_data()
    capture(manager, "05-source-profile")
    manager.close()


def test_desktop_flow_optics_particle_and_dose_reuse(win, openfoam, tmp_path, monkeypatch):  # noqa: F811
    import pytest

    model, optics, rays, faces = slab(absorption="0")
    RO.raytrace_step(rays).props.update(packets=512, histories=0)
    flow = B.add_physics(model, "spf")
    B.add_material(model, "Water, liquid", all_domains=True)
    mesh = model.component.child("mesh")
    mesh.props["sequence"] = "user"
    model.create("mesh.size", mesh, mode="custom", hmax=".005", hmin=".001")
    B.add_feature(model, flow, "spf.inlet", [faces["x-"]], type="volume_rate", volume_rate=".48[L/min]")
    B.add_feature(model, flow, "spf.outlet", [faces["x+"]])
    cfd = B.add_study(model, "stationary")
    cfd.props["backend"] = "openfoam"
    work = str(tmp_path / "coupled-work")
    win._set_model(model, None, work)
    settle(win)
    win.compute(cfd)
    settle(win, limit=120)
    ds = B.solution_dataset(model, cfd)
    sol = win.solution_of(ds)
    assert sol is not None and sol.validity_label == "converged"
    capture(win, "06-cfd-rate-solution")
    win.compute(rays)
    settle(win, limit=90)
    optical, _ = RO.ensure_results(model, rays)
    first_optical = RO.load_result(model, work, rays)
    tracks = win.create_node("results.particles", model.results, data=ds.tag, release="point", count=1,
                             x0=".005", y0=".01", z0=".01", max_time="20")
    outlet = model.create("particle.outlet", tracks)
    outlet.selection.entities = [faces["x+"]]
    win.on_settings_action("Compute", tracks)
    settle(win, limit=90)
    trace_path = Path(work) / "particle_tracing" / tracks.tag / "trace.npz"
    trace_bytes = trace_path.read_bytes()
    assert TraceResult.load(trace_path).trajectories[0].status == "outlet"
    dose = win.create_node("results.dose", model.results, optical_result=optical.tag, trajectories=tracks.tag)
    win.on_settings_action("Compute Dose", dose)
    settle(win)
    first = dose_nodes.load_analysis(work, dose)
    assert first.metadata["optical_identity"] == first_optical.identity()
    assert first.statistics()["mean"] > 0
    capture(win, "07-coupled-dose-distribution")
    prior = win.create_node("dset.optical", optical.parent, study=rays.tag,
                            run_id=first.metadata["optical_run"])
    optics.child("optics.surfsrc").props["power"] = "2"
    win.compute(rays)
    settle(win, limit=90)
    second_dose = win.create_node("results.dose", model.results, optical_result=optical.tag, trajectories=tracks.tag)
    win.on_settings_action("Compute Dose", second_dose)
    settle(win)
    second = dose_nodes.load_analysis(work, second_dose)
    assert second.metadata["optical_identity"] != first.metadata["optical_identity"]
    assert second.statistics()["mean"] == pytest.approx(2*first.statistics()["mean"], rel=1.e-12)
    assert trace_path.read_bytes() == trace_bytes
    assert dose_nodes.load_analysis(work, dose).identity() == first.identity()
    assert win.rayoptics.result(prior).identity() == first_optical.identity()
    from PySide6.QtWidgets import QDialog

    from elmerstudio.core.spectral_response import ResponseLibrary, ResponseProfile, ResponseResult
    from elmerstudio.ui.spectral_response import ResponseDialog

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "response-config"))
    profile = ResponseLibrary().save(ResponseProfile("Synthetic unity check", "relative_energy", "1",
                                                     ((440., 1.), (660., 1.))))

    def choose(dialog):
        dialog.profile.setCurrentIndex(1)
        dialog.physical.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(ResponseDialog, "exec", choose)
    win.on_settings_action("Spectral Response…", second_dose)
    settle(win)
    response_path = dose_nodes.folder(work, second_dose) / "response.npz"
    response = ResponseResult.load(response_path)
    assert response.metadata["profile_sha256"] == profile.digest()
    capture(win, "s1c-coupled-spectral-response")
    path = str(tmp_path / "coupled.esm")
    project.save(model, path, work)
    reopened, restored = project.load(path)
    try:
        reopened_dose = reopened.by_tag(second_dose.tag)
        assert dose_nodes.load_analysis(restored, reopened_dose).identity() == second.identity()
        assert ResponseResult.load(dose_nodes.folder(restored, reopened_dose) / "response.npz").metadata == response.metadata
    finally:
        project.discard_workdir(restored)
