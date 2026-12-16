"""Independent analytical checks for stationary optical dose and weighted populations."""
import json
from threading import Event

import numpy as np
import pytest

from elmerstudio.core.dose import DoseRequest, DoseResult, analyse, weighted_distribution
from elmerstudio.core.optics import OpticalMesh
from elmerstudio.core.particles import TraceResult, Trajectory
from test_optics import optical_backend  # noqa: F401


class KnownField:
    """Constant per-cell coefficients independent of the optical transport kernel."""
    def __init__(self):
        self.mesh = OpticalMesh.box(divisions=(10, 1, 1))
        self.wavelengths_nm = np.array([260., 310.])
        self.metadata = {"case": {"metadata": {"spectral_edges_nm": [235, 285, 335]},
                                 "evaluation_grid": {"origin": [0, 0, 0], "spacing": [.5, 1, 1], "shape": [2, 1, 1]}},
                         "run_id": "a"*32, "case_index": 2}
        factor = np.arange(1., 5.)[:, None, None]
        narrow = (self.mesh.centers[:, 0] >= .4) & (self.mesh.centers[:, 0] < .5)
        self.scores = np.zeros((4, 2, self.mesh.n_cells, 5))
        self.scores[..., 0] = factor*np.array([2., 3.])[None, :, None]*self.mesh.volumes
        self.scores[:, 1, narrow, 0] += np.arange(1., 5.)[:, None]*20*self.mesh.volumes[narrow]
        self.scores[..., 1] = factor*self.mesh.volumes
        self.grid_scores = np.ones((4, 2, 2, 5))*factor[..., None]*.5
        self.surfaces = np.ones((4, 2, len(self.mesh.faces), 2))*factor[..., None]*self.mesh.face_areas[:, None]

    def require_resolved(self):
        pass

    def identity(self):
        return self.metadata["run_id"] + "/2"


def particle(pid, x, time, weight=1, status="outlet", outlet=1):
    xyz = np.column_stack((x, np.full(len(x), .353), np.full(len(x), .429)))
    length = np.r_[0., np.cumsum(np.abs(np.diff(x)))]
    return Trajectory(pid, 0., weight, np.asarray(time, float), xyz, np.zeros_like(xyz), length, {}, status, outlet, "")


def test_lagrangian_multiband_stationary_narrow_and_partial(tmp_path):
    optical = KnownField()
    particles = TraceResult([particle(1, [.1, .1, .9], [0, 1, 5], 2),
                             particle(2, [.8, 1.2], [0, 2], 3),
                             particle(3, [1.1, 1.2], [0, 1], 7, "cancelled")], {})
    result = analyse(optical, DoseRequest(), trajectories=particles)
    # Five seconds in each base band, plus 0.5 seconds in the narrow segment.
    np.testing.assert_allclose(result.batches[..., 0], np.arange(1, 5)[:, None]*[10, 25])
    np.testing.assert_allclose(result.batches[..., 1], np.arange(1, 5)[:, None]*[2, 3])
    assert result.observations["coverage"].tolist() == ["complete", "lower_bound", "undefined"]
    assert np.isnan(result.batches[..., 2]).all()
    assert result.values()[0][0] == pytest.approx(sum(result.values(i)[0][0] for i in (0, 1)))
    conditional = result.statistics(population="recovered", threshold=80)
    assert conditional["ecdf"][-1] == pytest.approx(2/5)
    assert conditional["fraction_at_or_above"] == pytest.approx(2/5)
    assert result.statistics()["ecdf"][-1] == pytest.approx(2/12)
    path = tmp_path / "αλφα.npz"
    result.save(path)
    reopened = DoseResult.load(path)
    np.testing.assert_array_equal(reopened.batches, result.batches)
    assert reopened.metadata["optical_identity"] == "a"*32 + "/2"
    result.export(tmp_path / "rows.csv", unit="mJ/cm^2")
    report = json.loads((tmp_path / "rows.json").read_text())
    assert report["statistics"]["mean"] == pytest.approx(8.75)
    assert "lower_bound" in (tmp_path / "rows.csv").read_text()


def test_weighted_distribution_and_explicit_excluded_bins():
    values, weights = [1., 3., 7.], [2., 1., 3.]
    s = weighted_distribution(values, weights, 10, bins=5, limits=(2, 5), threshold=3)
    assert s["ecdf"] == pytest.approx([.2, .3, .6])
    assert s["mean"] == pytest.approx(26/6)
    assert s["median"] == 3
    assert s["fraction_below"] == pytest.approx(.2)
    assert s["fraction_at_or_above"] == pytest.approx(.4)
    assert s["underflow_weight"] == 2 and s["overflow_weight"] == 3
    assert np.dot(s["pdf"], np.diff(s["bin_edges"])) == pytest.approx(.1)
    for v in ([0., 0.], [1., np.nextafter(1., 2.)]):
        small = weighted_distribution(v, [1, 2], 3)
        assert np.all(np.diff(small["bin_edges"]) > 0)
        assert np.dot(small["pdf"], np.diff(small["bin_edges"])) == pytest.approx(1.)


def test_outlet_reports_use_the_saved_weights_and_own_denominators():
    particles = TraceResult([particle(1, [.1, .3], [0, 1], 2, outlet=1),
                             particle(2, [.1, .3], [0, 2], 1, outlet=2),
                             particle(3, [.1, .3], [0, 5], 3, "wall", 4)], {})
    result = analyse(KnownField(), DoseRequest(), trajectories=particles)
    report = result.statistics()
    assert report["ecdf"][-1] == pytest.approx(.5)
    assert report["percentiles"]["D50"] == pytest.approx(12.5)
    assert report["populations"]["outlet_recovery_fraction"] == pytest.approx(.5)
    per_outlet = result.outlet_statistics(threshold=20.)
    assert per_outlet["1"]["mean"] == pytest.approx(12.5)
    assert per_outlet["2"]["mean"] == pytest.approx(25.)
    assert per_outlet["1"]["denominator_weight"] == 2
    assert per_outlet["2"]["fraction_at_or_above"] == 1


def test_static_surface_and_correlated_mean_batch_uncertainty():
    optical = KnownField()
    result = analyse(optical, DoseRequest("volume", "absorbed_volume", 3))
    assert result.statistics()["mean"] == pytest.approx(15)
    assert result.statistics()["mean_optical_se"] == pytest.approx(np.std([6, 12, 18, 24], ddof=1)/2)
    assert result.statistics()["denominator_weight"] == pytest.approx(1)
    result = analyse(optical, DoseRequest("volume", "fluence", 2, "voxels"))
    assert result.statistics()["mean"] == pytest.approx(10)
    np.testing.assert_allclose(result.observations["x_m"], [.25, .75])
    sampled, _ = result.sample_volume([[.25, .5, .5], [1., .5, .5], [1.1, .5, .5]], band=1)
    np.testing.assert_allclose(sampled, [5., 5., np.nan])
    label = int(optical.mesh.face_labels.max())
    result = analyse(optical, DoseRequest("surface", "absorbed_surface", 2, entities=(label,)))
    assert result.statistics(unit="J/cm^2")["mean"] == pytest.approx(.001)
    assert result.statistics()["denominator_weight"] == pytest.approx(
        optical.mesh.face_areas[optical.mesh.face_labels == label].sum())
    with pytest.raises(ValueError, match="no material occupancy"):
        analyse(optical, DoseRequest("volume", "fluence", 1, "voxels", (1,)))
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        analyse(optical, DoseRequest("volume"), cancel=cancel)


def test_real_optical_sweep_retroactive_gui_independent_archive(optical_backend, tmp_path):  # noqa: F811
    from elmerstudio.core import dose_nodes as DN, project, ray_optics as RO
    from elmerstudio.core.study_runner import StudyRunner
    from test_ray_optics import slab

    model, _physics, study, _ = slab(absorption="mu_test")
    model.global_defs.child("params").props["table"] = [{"name": "mu_test", "expr": "0"}]
    model.create("study.sweep", study, index=0, pname="mu_test", pvalues="0 30")
    step = RO.raytrace_step(study)
    step.props.update(packets=256, histories=0, path_depth=0)
    work = tmp_path / "work"
    StudyRunner(model, study, str(work), None).run()
    dataset, _ = RO.ensure_results(model, study)
    pts = np.array([[.012, .009, .009], [.088, .009, .009]])
    tr = particle(1, [0, 1], [0, 1])
    tr.position = pts
    tracking = model.create("results.particles", model.results)
    track_folder = work / "particle_tracing" / tracking.tag
    track_folder.mkdir(parents=True)
    (track_folder / "meta.json").write_text("{}")
    saved = track_folder / "trace.npz"
    TraceResult([tr], {"source_component": "comp1"}).save(saved)
    before = saved.read_bytes()
    node = model.create("results.dose", model.results, optical_result=dataset.tag, trajectories=tracking.tag)
    dataset.props["sweep_case"] = 1
    first = DN.compute_analysis(model, work, node)
    dataset.props["sweep_case"] = 2
    second = DN.compute_analysis(model, work, node)
    assert first.metadata["optical_case"] == 1 and second.metadata["optical_case"] == 2
    assert first.metadata["source"]["trajectory_sha256"] == second.metadata["source"]["trajectory_sha256"]
    assert first.statistics()["mean"] > second.statistics()["mean"] > 0
    assert saved.read_bytes() == before
    folder = DN.folder(work, node)
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}")
    first.save(folder / "dose.npz")
    path = str(tmp_path / "saved.esm")
    project.save(model, path, str(work))
    reopened, workdir = project.load(path)
    try:
        saved_dose = DN.load_analysis(workdir, reopened.by_tag(node.tag))
        assert saved_dose.metadata["optical_identity"] == first.metadata["optical_identity"]
    finally:
        project.discard_workdir(workdir)
