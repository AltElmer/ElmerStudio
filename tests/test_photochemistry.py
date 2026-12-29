"""Synthetic photochemical conversion with independently supplied absorption attribution."""
from dataclasses import replace

import numpy as np
import pytest

from elmerstudio.core.photochemistry import PhotochemicalResult, evaluate_photochemistry
from elmerstudio.core.spectral_response import ResponseProfile
from test_spectral_response import dose


def test_species_attributed_yield_counts_only_absorbed_photons(tmp_path):
    # One mole of absorbed photons per wavelength, using independent photon energies.
    energies = np.array([4.966114642872321e-19, 3.3107430952482145e-19])
    bands = np.tile((energies*6.02214076e23)[None, :, None], (4, 1, 1))
    yield_curve = ResponseProfile("Synthetic quantum yield", "quantum_yield", "events/absorbed photon",
                                  ((400, .2), (600, .5)), applicability="synthetic absorber",
                                  conditions="calibrated event: one product unit")
    share = ResponseProfile("Independent synthetic share", "absorption_share", "1",
                            ((400, .25), (600, .6)), applicability="synthetic absorber",
                            conditions="uniform in selected observations", source="Synthetic optical attribution")
    kwargs = dict(species="synthetic absorber", reaction="synthetic product", physical_spectrum_confirmed=True)
    for quantity, unit in (("absorbed_volume", "mol/m^3"), ("absorbed_surface", "mol/m^2")):
        d = dose(batches=bands, quantity=quantity)
        product = evaluate_photochemistry(d, yield_curve, share, **kwargs)
        assert product.metadata["unit"] == unit
        np.testing.assert_allclose(product.batches[0, :, 0], [.05, .3])
        assert product.statistics()["mean"] == pytest.approx(.35)
        path = tmp_path / "photochemical.npz"
        product.save(path)
        assert PhotochemicalResult.load(path).metadata["share_profile_sha256"] == share.digest()
    with pytest.raises(ValueError, match="absorbed-energy"):
        evaluate_photochemistry(dose(batches=bands, quantity="incident"), yield_curve, share, **kwargs)
    with pytest.raises(ValueError, match="source evidence"):
        evaluate_photochemistry(d, yield_curve, replace(share, source=""), **kwargs)
    with pytest.raises(ValueError, match="same absorbing species"):
        evaluate_photochemistry(d, yield_curve, replace(share, applicability="other"), **kwargs)
