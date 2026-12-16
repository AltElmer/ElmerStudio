"""Synthetic response records, unit handling, and exact batch provenance."""
from dataclasses import replace
import json

import numpy as np
import pytest

from elmerstudio.core.dose import DoseResult
from elmerstudio.core.spectral_response import ResponseLibrary, ResponseProfile, ResponseResult, evaluate_response


def dose(wavelengths=(400., 600.), edges=None, batches=None, quantity="fluence", mode="volume"):
    w = list(wavelengths)
    raw = np.array([[[1., 2.], [2., 4.]], [[2., 4.], [4., 8.]],
                    [[3., 6.], [6., 12.]], [[4., 8.], [8., 16.]]]) if batches is None else batches
    return DoseResult(dict(schema=1, algorithm="stationary-optical-dose/1", result_id="synthetic-dose",
                           optical_identity="optical-run/2", wavelengths_nm=w,
                           band_edges_nm=edges, bandwidths_nm=None, weighting="cell volume",
                           request=dict(mode=mode, quantity=quantity)),
                      raw, {"weight": np.array([1., 2.][:raw.shape[-1]])})


def response(quantity="relative_energy", **opts):
    return ResponseProfile("Synthetic response", quantity, "1", ((400, 0.5), (500, 1.), (600, 2.)),
                           source="Synthetic tabulation", license="CC0-1.0", **opts)


def test_profile_metadata_normalization_and_no_extrapolation(tmp_path):
    profile = response(normalization="unity_at_reference", reference_nm=450, valid_nm=(425, 575),
                       category="Illustrative detector", uncertainty="Synthetic test only",
                       conditions="Normal incidence", provenance="Hand constructed")
    np.testing.assert_allclose(profile.evaluate([425, 450, 575]), [5/6, 1, 7/3])
    with pytest.raises(ValueError, match="validity interval"):
        replace(profile, valid_nm=(390, 580))
    with pytest.raises(ValueError, match="inside 425"):
        profile.evaluate([424])
    with pytest.raises(ValueError, match="positive response"):
        replace(profile, reference_nm=425, samples=((400, 0), (425, 0), (600, 1)))
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(profile, samples=((400, 1), (400, 2), (600, 1)))
    with pytest.raises(ValueError, match="Use"):
        replace(profile, quantity="quantum_yield")
    lib = ResponseLibrary(tmp_path / "réponse.sqlite3")
    lib.save(profile)
    second = replace(profile, description="Revision update", revision=2)
    lib.save(second, previous_revision=1)
    with pytest.raises(ValueError, match="changed"):
        lib.save(second, previous_revision=1)
    with pytest.raises(ValueError, match="different content"):
        lib.save(replace(second, category="other"))
    snapshot = tmp_path / "record.json"
    snapshot.write_text(json.dumps(profile.snapshot()), encoding="utf-8")
    imported = lib.import_profile(snapshot)
    assert imported.digest() == profile.digest()
    assert [r.revision for r in lib.records()] == [2, 1]
    assert lib.records()[1].conditions == "Normal incidence"


def test_linear_exposure_preserves_joint_batches_and_immutable_source(tmp_path):
    base = dose()
    profile = response()
    result = evaluate_response(base, profile, physical_spectrum_confirmed=True, memory_limit_mib=64)
    expected = base.batches[:, 0]*0.5 + base.batches[:, 1]*2.
    np.testing.assert_allclose(result.values()[0], expected.mean(axis=0))
    np.testing.assert_allclose(result.values()[1], expected.std(axis=0, ddof=1)/2)
    expected_mean_batches = expected @ np.array([1/3, 2/3])
    stat = result.statistics()
    assert stat["mean_optical_se"] == pytest.approx(expected_mean_batches.std(ddof=1)/2)
    assert result.metadata["unit"] == "J/m^2"
    assert result.metadata["optical_identity"] == "optical-run/2"
    assert result.metadata["source_dose"] == "synthetic-dose"
    assert result.metadata["profile_sha256"] == profile.digest()
    default = tmp_path / "derived.npz"
    result.save(default)
    assert ResponseResult.load(default).metadata["profile"] == json.loads(json.dumps(profile.snapshot()))
    with pytest.raises(ValueError, match="Unsupported"):
        DoseResult.load(default)
    result.export(tmp_path / "derived.csv")
    assert json.loads((tmp_path / "derived.json").read_text())["statistics"]["unit"] == "J/m^2"
    base.metadata["optical_identity"] = "different-run"
    assert result.metadata["source_metadata"]["optical_identity"] == "optical-run/2"
    assert np.all(base.batches[:, 1] == 2*base.batches[:, 0])


@pytest.mark.parametrize(("mode", "quantity"), [
    ("lagrangian", "fluence"), ("volume", "fluence"), ("surface", "incident"),
])
def test_unity_energy_response_recovers_physical_exposure_in_all_modes(mode, quantity):
    base = dose(mode=mode, quantity=quantity)
    if mode == "lagrangian":
        base.observations.update(termination=np.array(["outlet", "outlet"]),
                                 coverage=np.array(["complete", "complete"]), outlet=np.array([1, 2]))
    profile = ResponseProfile("Unit response", "relative_energy", "1", ((400, 1), (600, 1)))
    result = evaluate_response(base, profile, physical_spectrum_confirmed=True)
    np.testing.assert_array_equal(result.batches, base.batches)
    assert result.statistics()["mean"] == pytest.approx(base.statistics()["mean"])


def test_photon_conversion_and_rejection_of_incompatible_input():
    # Reference band values are constructed with energy of a single photon in each band.
    one_photon_j = np.array([4.966114642872321e-19, 3.3107430952482145e-19])
    base = dose(batches=np.broadcast_to(one_photon_j[None, :, None], (4, 2, 1)).copy())
    photo = evaluate_response(base, physical_spectrum_confirmed=True, memory_limit_mib=64)
    np.testing.assert_allclose(photo.batches, 1., rtol=1e-12)
    assert photo.metadata["unit"] == "photons/m^2"
    weighted = evaluate_response(base, response("relative_photon"), physical_spectrum_confirmed=True, memory_limit_mib=64)
    np.testing.assert_allclose(weighted.values()[0], [2.5])
    with pytest.raises(ValueError, match="weighted again"):
        evaluate_response(weighted, response(), physical_spectrum_confirmed=True)
    with pytest.raises(ValueError, match="Confirm the input"):
        evaluate_response(base, response())
    base.metadata["spectral_weighting"] = "external-weighted"
    with pytest.raises(ValueError, match="explicitly marked"):
        evaluate_response(base, response(), physical_spectrum_confirmed=True)
    cross_section = ResponseProfile("Synthetic", "cross_section", "m^2", ((400, 1e-20), (600, 2e-20)))
    with pytest.raises(ValueError, match="physical response model"):
        evaluate_response(dose(), cross_section, physical_spectrum_confirmed=True)
    with pytest.raises(ValueError, match="absorbed energy"):
        evaluate_response(dose(quantity="absorbed_volume"), response(), physical_spectrum_confirmed=True)
    volume = evaluate_response(dose(quantity="absorbed_volume"), physical_spectrum_confirmed=True, memory_limit_mib=64)
    assert volume.metadata["unit"] == "photons/m^3"


def test_binned_product_convergence_and_edge_validity():
    profile = ResponseProfile("Synthetic ramp", "relative_energy", "1", ((400, 0), (600, 1)))
    errors = []
    # Let x = (lambda-400)/200. The exact product integral of x (response) and 2x (density in x) is 2/3.
    for count in (2, 4, 8):
        x = np.linspace(0., 1., count+1)
        edges = 400+200*x
        centres = (edges[:-1]+edges[1:])/2
        base = dose(centres, edges.tolist(), np.broadcast_to(np.diff(x**2)[None, :, None], (4, count, 1)).copy())
        with pytest.raises(ValueError, match="Explicitly accept"):
            evaluate_response(base, profile, physical_spectrum_confirmed=True)
        with pytest.raises(ValueError, match="finite band edges"):
            evaluate_response(base, replace(profile, valid_nm=(410, 590)), physical_spectrum_confirmed=True,
                              use_band_centres=True)
        out = evaluate_response(base, profile, physical_spectrum_confirmed=True,
                                use_band_centres=True, memory_limit_mib=64)
        errors.append(abs(out.values()[0][0]-2/3))
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], [4, 4])


def test_log_linear_interpolation_and_reference_normalization():
    p = ResponseProfile("Synthetic exponential", "relative_energy", "1", ((400, 1), (600, 100)),
                        normalization="unity_at_reference", reference_nm=500, interpolation="log_linear")
    np.testing.assert_allclose(p.evaluate([400, 500, 600]), [.1, 1., 10.])
    with pytest.raises(ValueError, match="requires positive"):
        replace(p, samples=((400, 0), (600, 1)))


def test_tracepro_spectral_basis_keeps_prior_response_weighting_reference_only():
    from elmerstudio.core.tracepro_import import source_profile, source_spectral_basis

    record = dict(kind="source", header={"Description": "Tabulated with germ-responce", "SpectralType": 3},
                  tables={"data": [{"Temperature": 293, "Wavelength": .55, "Emissivity": 1,
                                    "PolarAngle": 0, "AzimuthAngle": 0}]})
    assert source_spectral_basis(record) == "reference_weighted"
    with pytest.raises(ValueError, match="weighted spectrum"):
        source_profile(record, 293, interpretation="lines", angular="normal", confirm_physical=True)
    record["header"]["Description"] = "Tabulated without germ-responce"
    assert source_spectral_basis(record) == "described_unweighted"
    assert source_profile(record, 293, interpretation="lines", angular="normal",
                          confirm_physical=True)["spectral_basis"] == "physical"
