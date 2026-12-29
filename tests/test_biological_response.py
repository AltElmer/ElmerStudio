"""Synthetic calibrations and species attribution, with no organism datasets."""
from dataclasses import replace
import math

import numpy as np
import pytest

from elmerstudio.core.biological_response import BiologicalResult, SurvivalLibrary, SurvivalModel, evaluate_biological
from elmerstudio.core.spectral_response import evaluate_response
from test_spectral_response import dose, response


def calibration(**changes):
    return SurvivalModel(**dict(dict(name="Synthetic calibration", endpoint="synthetic viable fraction",
                                    conditions="idealized constant conditions", d10=1.,
                                    valid_dose=(0., 10.)), **changes))


def population(h, weights, *, statuses=None, coverage=None):
    values = np.asarray(h, float)
    if values.ndim == 1:
        values = np.tile(values, (4, 1))
    d = dose((500.,), batches=values[:, None, :], mode="lagrangian" if statuses else "volume")
    d.observations["weight"] = np.asarray(weights, float)
    if statuses:
        d.observations.update(termination=np.array(statuses),
                              coverage=np.array(coverage), outlet=np.array([1, 2, 2, -1][:len(weights)]))
    return d


def test_weighted_survival_heterogeneous_means_and_red(tmp_path):
    model = calibration()
    reference = calibration(name="Explicit reference", dose_unit="mJ/cm^2", d10=.2, valid_dose=(0., 3.))
    heterogeneous = population([0, 2], [1, 3])
    uniform = population([1.5, 1.5], [1, 3])
    a = evaluate_biological(heterogeneous, model, reference_model=reference, physical_spectrum_confirmed=True)
    b = evaluate_biological(uniform, model, reference_model=reference, physical_spectrum_confirmed=True)
    s = a.statistics()
    assert s["mean_calibration_dose"] == b.statistics()["mean_calibration_dose"] == 1.5
    expected = (1 + 3*.01)/4
    assert s["aggregate_survival"] == pytest.approx(expected)
    assert s["aggregate_survival"] > b.statistics()["aggregate_survival"]
    assert s["red"] == pytest.approx(-.2*math.log10(expected))
    assert s["red_unit"] == "mJ/cm^2"
    assert s["log_reduction_optical_se"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="same endpoint"):
        evaluate_biological(heterogeneous, model, reference_model=replace(reference, endpoint="other"),
                            physical_spectrum_confirmed=True)
    path = tmp_path / "biology.npz"
    a.save(path)
    actual = BiologicalResult.load(path)
    assert actual.metadata["model_sha256"] == model.digest()
    np.testing.assert_allclose(actual.field(), [1., .01])
    actual.export(tmp_path / "biology.csv")
    assert "survival" in (tmp_path / "biology.csv").read_text()


def test_calibration_table_recovery_incomplete_and_batch_uncertainty(tmp_path):
    model = calibration(d10=None, kind="table", table_quantity="survival",
                        samples=((0., 1.), (1., .1), (2., .1), (4., .001)), valid_dose=(0., 4.))
    assert model.inverse(1.) == 1.  # first calibrated exposure on the plateau
    assert model.inverse(4.) is None
    lib = SurvivalLibrary(tmp_path / "calibrations.sqlite3")
    lib.save(model)
    assert lib.records()[0].digest() == model.digest()
    d = population([[0., 1., 8., .5], [1., 1., 8., .5], [0., 1., 8., .5], [1., 1., 8., .5]],
                   [2, 3, 1, 4], statuses=["outlet", "outlet", "outlet", "max_time"],
                   coverage=["complete", "lower_bound", "complete", "complete"])
    result = evaluate_biological(d, model, reference_model=model, physical_spectrum_confirmed=True)
    report = result.statistics()
    assert report["denominator_weight"] == 10
    assert report["valid_model_weight"] == 2
    assert report["outside_calibration_weight"] == 1
    assert report["populations"]["recovered_weight"] == 6
    assert report["aggregate_survival"] == pytest.approx(10**-.5)
    assert report["log_reduction_optical_se"] > 0
    assert result.outlet_statistics()["2"]["aggregate_survival"] is None
    assert np.isnan(result.field()[1:3]).all()


def test_effective_model_requires_the_exact_profile_snapshot():
    d = dose()
    p = response()
    effective = evaluate_response(d, p, physical_spectrum_confirmed=True)
    model = calibration(basis="effective", profile_sha256=p.digest(), valid_dose=(0, 100))
    assert evaluate_biological(effective, model).statistics()["log_reduction"] > 0
    with pytest.raises(ValueError, match="does not match"):
        evaluate_biological(effective, replace(model, profile_sha256="0"*64))
    with pytest.raises(ValueError, match="does not match"):
        evaluate_biological(d, model, physical_spectrum_confirmed=True)
