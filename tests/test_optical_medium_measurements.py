"""Independent unit and bounded interpolation references for measured optical media."""
import math

import numpy as np
import pytest

from elmerstudio.core.optical_library import (
    interpolate_medium_family, medium_from_measurements, parse_spectral, save_user_material,
)
from elmerstudio.core.optics import spectral


def test_three_measurement_representations_give_the_same_absorption():
    wavelength = 500.
    path = .02
    mu = 100.
    for quantity, value in [
        ("internal_percent", 100 * math.exp(-mu * path)),
        ("optical_density", mu * path / math.log(10)),
        ("extinction_index", mu * 500e-9 / (4 * math.pi)),
    ]:
        profile = medium_from_measurements([(wavelength, value)], 1.4, quantity, path_m=path)
        absorption = parse_spectral(profile["absorption"])
        assert spectral(absorption, [wavelength], "absorption") == pytest.approx([mu])
        with pytest.raises(ValueError, match="validity"):
            spectral(absorption, [wavelength + 1], "absorption")


def test_family_interpolation_preserves_shared_knots_and_parameter_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    save_user_material("A", medium_from_measurements([(400, 3), (440, 7), (500, 13)], 1.3, "absorption"))
    save_user_material("B", medium_from_measurements([(425, 10), (450, 20), (475, 30)], 1.5, "absorption"))
    result = interpolate_medium_family("A", "B", "Concentration", "mol/m³", 1, 5, 2)
    absorption = np.asarray(parse_spectral(result["absorption"]))
    assert absorption[:, 0].tolist() == [425, 440, 450, 475]
    assert absorption[:, 1].tolist() == pytest.approx([6.625, 9.25, 11, 15.375])
    assert spectral(parse_spectral(result["n"]), [440], "index") == pytest.approx([1.35])
    assert result["optical_origin"]["parents"][0]["snapshot"]["n"]
    with pytest.raises(ValueError, match="within"):
        interpolate_medium_family("A", "B", "Concentration", "mol/m³", 1, 5, 10)
