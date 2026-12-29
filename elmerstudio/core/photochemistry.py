"""Fixed-field photochemical amount from explicitly attributed absorbed photons."""
from __future__ import annotations

from uuid import uuid4

import numpy as np

from .dose import DoseResult
from .spectral_response import ResponseProfile, ResponseResult, evaluate_response, evaluation_grid

AVOGADRO = 6.02214076e23  # exact mol^-1
ALGORITHM = "fixed-field-photochemical-amount/1"


class PhotochemicalResult(ResponseResult):
    @classmethod
    def load(cls, filename):
        data = DoseResult.load(filename, algorithm=ALGORITHM)
        for key in ("yield_profile", "share_profile"):
            if ResponseProfile.from_snapshot(data.metadata[key]).digest() != data.metadata[key + "_sha256"]:
                raise ValueError("A photochemical profile does not match its recorded fingerprint.")
        return cls(data.metadata, data.batches, data.observations)


def evaluate_photochemistry(dose, yield_profile, share_profile, *, reaction, species,
                            physical_spectrum_confirmed=False, use_band_centres=False,
                            memory_limit_mib=None):
    """Return predicted amount per area or volume at fixed optical properties.

    The share is the independently supplied fraction of total absorbed
    power belonging to the declared species at each wavelength. It must be
    applicable across the selected spatial observations.
    """
    if not isinstance(dose, DoseResult) or dose.metadata["request"]["quantity"] not in (
            "absorbed_surface", "absorbed_volume"):
        raise ValueError("Photochemistry requires a physical absorbed-energy field, not incident exposure.")
    if yield_profile.quantity != "quantum_yield" or share_profile.quantity != "absorption_share":
        raise ValueError("Select a quantum yield and a separate species absorption-share profile.")
    if not species.strip() or not reaction.strip():
        raise ValueError("Identify the absorbing species and the event counted by the quantum yield.")
    if any(profile.applicability.strip().casefold() != species.strip().casefold()
           for profile in (yield_profile, share_profile)):
        raise ValueError("Both profiles must identify the same absorbing species selected for this analysis.")
    if not share_profile.source.strip() or not share_profile.conditions.strip():
        raise ValueError("The absorption-share profile requires source evidence and spatial applicability conditions.")
    if not yield_profile.conditions.strip():
        raise ValueError("Record the conditions and event definition for the quantum yield.")
    wavelengths, extents = evaluation_grid(dose, use_band_centres=use_band_centres)
    yield_values = yield_profile.evaluate(wavelengths, band_extents_nm=extents)
    shares = share_profile.evaluate(wavelengths, band_extents_nm=extents)
    photon = evaluate_response(dose, physical_spectrum_confirmed=physical_spectrum_confirmed,
                               use_band_centres=use_band_centres, memory_limit_mib=memory_limit_mib)
    # Divide before applying quantum yield, avoiding large intermediate photon numbers.
    moles_per_photon = (yield_values / AVOGADRO) * shares
    with np.errstate(over="ignore", invalid="ignore"):
        photon.batches *= moles_per_photon[None, :, None]
        factors = np.asarray(photon.metadata["factors"]) * moles_per_photon
        integrated = photon.batches.sum(axis=1)
    if not np.isfinite(factors).all() or np.isinf(photon.batches).any() or np.isinf(integrated).any():
        raise ValueError("The photochemical accumulation exceeds the numerical range.")
    volume = dose.metadata["request"]["quantity"] == "absorbed_volume"
    metadata = dict(photon.metadata, algorithm=ALGORITHM, response_id=uuid4().hex, species=species.strip(),
                    reaction=reaction.strip(), yield_profile=yield_profile.snapshot(),
                    yield_profile_sha256=yield_profile.digest(), share_profile=share_profile.snapshot(),
                    share_profile_sha256=share_profile.digest(), yield_values=yield_values.tolist(),
                    species_absorption_shares=shares.tolist(), factors=factors.tolist(),
                    unit="mol/m^3" if volume else "mol/m^2", quantity="Predicted photochemical amount",
                    assumptions="Fixed fields and spatially applicable species attribution. "
                                "No depletion, feedback, diffusion, or competing reaction kinetics.",
                    uncertainty="Shared optical batch SE only. Species attribution, yield calibration, "
                                "quadrature, and fixed-field model errors are separate.")
    return PhotochemicalResult(metadata, photon.batches, photon.observations)
