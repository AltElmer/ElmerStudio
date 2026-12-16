"""Synthetic spectra, ambient transport and original-volume export checks."""
import json

import numpy as np
import pytest

from elmerstudio.core import project, ray_optics as ro
from elmerstudio.core.optical_spectrum import automatic_edges, window_weights
from elmerstudio.core.study_runner import StudyRunner
from test_ray_optics import slab
from test_optics import optical_backend  # noqa: F401


def test_automatic_bands_keep_endpoints_and_last_shorter_band():
    np.testing.assert_array_equal(automatic_edges(200., 310., 5.), np.arange(200., 311., 5.))
    np.testing.assert_array_equal(automatic_edges(200., 312., 5.), np.r_[np.arange(200., 311., 5.), 312.])
    with pytest.raises(ValueError, match="maximum width"):
        automatic_edges(200, 310, -1)


def test_density_endpoint_interpolation_and_line_edge_convention():
    # f(lambda) = lambda - 190 over 200...320. Test endpoints that are not source knots.
    edges = [210, 244, 307]
    w, full, support = window_weights([[200, 10], [320, 130]], "density", [227, 275.5], edges)
    exact = lambda x: (x - 190)**2 / 2  # noqa: E731
    assert full == exact(320) - exact(200) and support == [200, 320]
    np.testing.assert_allclose(w, np.diff([exact(e) for e in edges]))
    w, full, _ = window_weights([[200, 8], [210, 1], [244, 2], [307, 3], [320, 4]],
                                "lines", [227, 275.5], edges)
    assert full == 18
    np.testing.assert_array_equal(w, [1, 5])


def test_two_source_power_conventions_and_dark_bands(optical_backend, tmp_path):
    model, physics, study, faces = slab(absorption="10")
    source = physics.child("optics.surfsrc")
    source.props.update(spectrum_mode="density", spectrum="[[230,1],[280,1]]", power="5", power_reference="full")
    other = model.create("optics.surfsrc", physics)
    other.selection.entities = source.selection.entities.copy()
    # Same emitting area, one line and one out-of-window line. In-band power is 1 W.
    other.props.update(angular="normal", spectrum="[[220,9],[249,1]]", spectrum_mode="lines",
                       power_kind="exitance", exitance="2500", power_reference="interval")
    step = ro.raytrace_step(study)
    step.props.update(spectral_mode="range", range_min_nm="240", range_max_nm="310", band_max_nm="20",
                      wavelengths="ignored", bandwidths="ignored", packets=512)
    before = source.props.copy()
    signature = ro.input_signature(model, study)
    step.props["wavelengths"] = "changed inactive value"
    assert ro.input_signature(model, study) == signature
    case = ro.configuration(model, study)
    assert before == source.props
    assert case.metadata["spectral_edges_nm"] == [240, 260, 280, 300, 310]
    np.testing.assert_allclose(case.band_powers(), [[2, 2, 0, 0], [1, 0, 0, 0]])
    note, other_note = case.metadata["sources"]
    assert note["retained_fraction"] == pytest.approx(.8)
    assert note["excluded_power_W"] == pytest.approx(1.)
    assert other_note["retained_fraction"] == pytest.approx(.1)
    assert other_note["excluded_power_W"] == pytest.approx(9.)
    assert case.estimate_resources()["launched_packets"] == 1024
    work = tmp_path / "work"
    StudyRunner(model, study, str(work), None).run()
    result = ro.load_result(model, work, study)
    # Surface origins are nudged into the launch cell, shortening the 0.1 m path by nanometres.
    assert result.detector([faces["x+"]])["power"] == pytest.approx(5*np.exp(-1), rel=5e-9)
    assert np.all(result.scores[:, 2:] == 0)
    assert abs(result.energy_balance()["closure_W"]) < 1e-12
    path = str(tmp_path / "spectral.esm")
    project.save(model, path, str(work))
    loaded, folder = project.load(path)
    try:
        loaded_study = loaded.studies()[0]
        assert ro.raytrace_step(loaded_study).get("spectral_mode") == "range"
        assert ro.load_result(loaded, folder, loaded_study).identity() == result.identity()
    finally:
        project.discard_workdir(folder)


def test_invalid_material_range_reports_named_medium_and_wavelength():
    model, _, study, _ = slab(absorption="[[250,10],[300,5]]")
    ro.raytrace_step(study).props.update(spectral_mode="range", range_min_nm="200", range_max_nm="310",
                                        band_max_nm="5")
    src = ro.optics_physics(model)[0].child("optics.surfsrc")
    src.props.update(spectrum_mode="density", spectrum="[[200,1],[310,1]]")
    with pytest.raises(ValueError, match=r"Domain 1.*202.5.*250.*300.*extrapolation"):
        ro.configuration(model, study)


def test_exact_lines_keep_physical_wavelength():
    m, ph, study, _ = slab()
    ph.child("optics.surfsrc").props.update(spectrum_mode="lines")
    ro.raytrace_step(study).props.update(spectral_mode="centres", wavelengths="450 650", spectral_edges="unused")
    case = ro.configuration(m, study)
    assert case.wavelengths_nm == [450, 650]
    assert case.metadata["spectral_edges_nm"] is None
    np.testing.assert_allclose(case.band_powers(), [[.6, .4]])


def test_numpy_volume_elements_match_original_scores_and_vti(tmp_path):
    import pyvista as pv
    from elmerstudio.core.optics import OpticalMesh, OpticalResult

    shape = (3, 4, 5)
    xyz = np.indices(shape)
    fingerprint = (100 * xyz[0] + 10 * xyz[1] + xyz[2]).ravel()
    raw = np.empty((4, 2, np.prod(shape), 5))
    for batch in range(4):
        for band in range(2):
            raw[batch, band, :, 0] = fingerprint + batch + 1000 * band
            raw[batch, band, :, 1] = 3 * raw[batch, band, :, 0]
    metadata = {"case": {"wavelengths_nm": [250, 270], "metadata": {"spectral_edges_nm": [240, 260, 280]},
                         "evaluation_grid": {"shape": shape, "origin": [1, 2, 3], "spacing": [.5, .25, .125]}},
                "run_id": "synthetic", "case_index": 2}
    result = OpticalResult(OpticalMesh.box(), None, None, None, None, metadata, None, raw)
    complete = tmp_path / "all.npz"
    result.export_volume(complete, all_bands=True)
    volume = .5 * .25 * .125
    with np.load(complete, allow_pickle=False) as z:
        info = json.loads(z["metadata_json"].item())
        assert info["axis_order"] == ["band", "x", "y", "z"]
        assert info["array_shape"] == [2, *shape] and info["result_identity"] == "synthetic/2"
        assert info["band_edges_nm"] == [240, 260, 280]
        assert info["units"]["absorbed_power_density_se"] == "W/m^3"
        np.testing.assert_allclose(z["fluence_rate"], raw[..., 0].mean(axis=0).reshape(2, *shape) / volume)
        np.testing.assert_allclose(z["absorbed_power_density_se"],
                                   raw[..., 1].std(axis=0, ddof=1).reshape(2, *shape) / (2 * volume))
        result.export_grid(tmp_path / "one.vti", band=1)
        vtk = pv.read(tmp_path / "one.vti")
        np.testing.assert_array_equal(vtk.cell_data["fluence_rate"], z["fluence_rate"][1].ravel(order="F"))
        np.testing.assert_allclose(vtk.cell_centers().points[0], np.array(info["origin_m"]) + .5*np.array(info["pitch_m"]))
    result.export_volume(tmp_path / "integrated.npy", quantity="fluence_rate_se")
    expected = raw[..., 0].sum(axis=1).std(axis=0, ddof=1).reshape(shape) / (2*volume)
    np.testing.assert_allclose(np.load(tmp_path / "integrated.npy", allow_pickle=False), expected)


def test_optical_display_limits_ignore_undefined_and_nonpositive_log_values():
    from elmerstudio.ui.optical_volume import colour_limits

    values = np.array([0, -1, np.nan, np.inf, 2, 10])
    assert colour_limits({}, values, "field") == (-1, 10)
    assert colour_limits({"log": True}, values, "field") == (2, 10)
    fixed = {"log": True, "color_limits": "fixed", "color_min": 1, "color_max": 50}
    assert colour_limits(fixed, values, "field") == (1, 50)
    with pytest.raises(ValueError, match="must be positive"):
        colour_limits(fixed | {"color_min": 0}, values, "field")
    with pytest.raises(ValueError, match="No defined positive values"):
        colour_limits({"log": True}, values[:4], "field")


def test_spectral_surface_source_can_emit_through_unmeshed_ambient_gap(optical_backend):
    from elmerstudio.core.optics import solve
    from test_optical_tracepro import slabs

    model, physics, study, _ = slab(absorption="0")
    physics.props.update(exterior="ambient", outside_index="1")
    medium = model.create("optics.medium", physics, src="user", absorption="10", n="1")
    medium.selection.entities = [2]
    emitter = physics.child("optics.surfsrc")
    emitter.selection.entities = [11]  # top of first slab
    emitter.props.update(medium="0", angular="normal", spectrum_mode="density",
                         spectrum="[[200,1],[310,1]]", power_reference="full")
    detector = physics.child("optics.detector")
    detector.selection.entities = [20]
    detector.props["measurement"] = "entered"
    ro.raytrace_step(study).props.update(spectral_mode="range", range_min_nm="240", range_max_nm="280",
                                        band_max_nm="20", packets=256, grid="fit", grid_counts="2 2 9")
    case = ro.case_from_physics(model, study, slabs([0, .16]))
    result = solve(case)
    retained = 40/110
    assert result.detector([20], measurement="entered")["power"] == pytest.approx(retained)
    assert result.energy_balance()["volume_absorbed_W"] == pytest.approx(retained * -np.expm1(-1), rel=1e-9)
    assert np.any(result.grid_values()[0] > 0)
