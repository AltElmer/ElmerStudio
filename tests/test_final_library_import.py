"""Import planning, immutable scientific data and calibration applicability."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from elmerstudio.core import optical_library, response_import
from elmerstudio.core.biological_response import SurvivalModel, evaluate_biological
from elmerstudio.core.native_property_import import plan_native_import
from elmerstudio.core.spectral_response import ResponseLibrary
from elmerstudio.core.survival_import import yeast_wy499_reference
from test_spectral_response import dose


def test_native_import_is_atomic_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    f = tmp_path / "materials.json"
    material = dict(n="1.5", absorption="0", scattering="0", g="0")
    records = {"Synthetic": material, "Broken": dict(material, n="-1")}
    f.write_text(json.dumps(dict(schema=1, kind="bulk", properties=records)), encoding="utf-8")
    with pytest.raises(ValueError, match="Broken"):
        plan_native_import(f, "bulk")
    assert not optical_library.user_library_path().exists()

    del records["Broken"]
    f.write_text(json.dumps(dict(schema=1, kind="bulk", properties=records)), encoding="utf-8")
    plan = plan_native_import(f, "bulk")
    assert not optical_library.user_library_path().exists()
    optical_library.save_user_material("Other", material)
    with pytest.raises(ValueError, match="library changed"):
        plan.commit()
    assert list(optical_library.user_library()) == ["Other"]

    plan_native_import(f, "bulk").commit()
    repeated = plan_native_import(f, "bulk")
    assert repeated.added == [] and repeated.unchanged == 1
    assert repeated.preview == ["Already present · Synthetic"]


def test_reference_batches_roll_back_on_content_conflict(tmp_path):
    library = ResponseLibrary(tmp_path / "responses.sqlite3")
    absorption, yield_profile = response_import.aqueous_peroxide_profiles()
    library.save(absorption)
    with pytest.raises(ValueError, match="different content"):
        library.import_revisions((yield_profile, replace(absorption, description="Conflicting content")))
    assert [p.digest() for p in library.records()] == [absorption.digest()]
    assert library.import_revisions((yield_profile, absorption)) == (1, 1)
    assert yield_profile.evaluate(np.array([205., 250., 280.])).tolist() == [1.11] * 3
    assert absorption.evaluate(np.array([255.])) == pytest.approx([19.])


def test_setlow_import_keeps_energy_ordinates_and_documented_validity(tmp_path, monkeypatch):
    source = b"# Source validation fixture\n256 2\n300 1\n364 .1\n364.01 1e-50\n"
    path = tmp_path / "spectrum.txt"
    path.write_bytes(source)
    with pytest.raises(ValueError, match="documented"):
        response_import.setlow_tuv(path)
    monkeypatch.setattr(response_import, "SETLOW_SHA256", hashlib.sha256(source).hexdigest())
    profile = response_import.setlow_tuv(path)
    assert profile.quantity == "relative_energy"
    assert profile.samples == ((256., 2.), (300., 1.), (364., .1))
    assert profile.evaluate(np.array([256.])) == pytest.approx([2.])
    with pytest.raises(ValueError, match="256–364"):
        profile.evaluate(np.array([254.]))


def test_yeast_reference_stores_trials_and_rejects_incompatible_illumination():
    model = yeast_wy499_reference()
    assert len(model.observations) == 12
    assert SurvivalModel.from_snapshot(model.snapshot()).digest() == model.digest()
    assert 10**(-model.evaluate(75.)) == pytest.approx((5.8423 + 4.181 + 4.7059) / 300)
    assert np.isnan(model.evaluate(110.))
    with pytest.raises(ValueError, match="monochromatic exposure at 254"):
        evaluate_biological(dose(), model, physical_spectrum_confirmed=True)


def test_old_survival_snapshots_retain_their_feature_contract():
    model = SurvivalModel("Old", "Endpoint", "Assay", d10=1.)
    assert "observations" not in model.snapshot()
    assert "excitation_nm" not in model.snapshot()
