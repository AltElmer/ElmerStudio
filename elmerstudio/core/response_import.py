"""Import an authoritatively identified response table without distributing the dataset."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from .spectral_response import ResponseProfile

CIE_PAGE = "https://www.cie.co.at/datatable/cie-spectral-luminous-efficiency-photopic-vision"
SCOTOPIC_PAGE = "https://cie.co.at/datatable/cie-spectral-luminous-efficiency-scotopic-vision"
SCOTOPIC_SHA256 = "6a75d3fdbcbf5e9e9a07478511933eefeda953f3e2cc14b74459e5a099ec3759"
CIE_SHA256 = "ee5d5d17922ae645d4af52cacf6a50bdb9385749f9d2181ca312eb2b08febac2"


def standard_air_to_vacuum(air_nm):
    """Invert Edlén's standard dry air relation for visible wavelength tables."""
    vacuum = float(air_nm)
    for _ in range(3):
        inv_um2 = (1000 / vacuum)**2
        index = 1 + 1e-8*(8342.13 + 2406030/(130 - inv_um2) + 15997/(38.9 - inv_um2))
        vacuum = air_nm * index
    return vacuum


def cie_photopic(path):
    """Return CIE 018:2019 Table 1 as a relative energy response revision."""
    return _cie_table(path, "photopic", "V(λ)", CIE_SHA256, CIE_PAGE,
                      "Table 1 · DOI 10.25039/CIE.DS.dktna2s3", "f02d0a5cd68253998682d5614e9b8bd4")


def cie_scotopic(path):
    """Return CIE 018:2019 Table 2 as a relative energy response revision."""
    return _cie_table(path, "scotopic", "V′(λ)", SCOTOPIC_SHA256, SCOTOPIC_PAGE,
                      "Table 2 · DOI 10.25039/CIE.DS.gr6w4b5g", "215540d2a52d5908aeb87b5d85ce92dd")


def _cie_table(path, adaptation, symbol, sha256, url, reference, profile_id):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Select the official CIE_sle_{adaptation}.csv file matching the CIE dataset checksum.")
    samples = tuple((standard_air_to_vacuum(float(air)), float(v)) for air, v in
                    csv.reader(data.decode("ascii").splitlines()))
    return ResponseProfile(f"CIE {adaptation} luminous efficiency {symbol}", "relative_energy", "1", samples,
                           category="Photometry", applicability=f"Standard {adaptation} observer",
                           description=f"Relative radiant-energy weighting for human {adaptation} vision.",
                           conditions="Edlén standard dry air, 15 °C and 101325 Pa. No extrapolation.",
                           provenance=f"Verified CSV SHA-256 {sha256}. Converted the standard-air wavelengths "
                                      "to vacuum using the Edlén (1966) relation. Ordinates unchanged.",
                           source=url, reference=f"CIE 018:2019 {reference}",
                           license="CC BY-SA 4.0 (CIE, Vienna, 2019) · https://creativecommons.org/licenses/by-sa/4.0/",
                           profile_id=profile_id)


SETLOW_DATA = ("https://raw.githubusercontent.com/aphalo/photobiologyWavebands/"
               "5be5cd9195df5ff8af694b69394a63183d7788f7/data-raw/doserates_SetlowTUV.txt")
SETLOW_SHA256 = "6fa940d401f55d46f8dbc2634960c794b2c7c3581598ea7980016830b76bc849"


def setlow_tuv(path):
    """Read the identified TUV energy-based spectrum over its stated integration interval."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SETLOW_SHA256:
        raise ValueError("Use the documented photobiologyWavebands doserates_SetlowTUV.txt revision.")
    samples = []
    for line in data.decode("ascii").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        wavelength, response = map(float, line.split())
        if 256 <= wavelength <= 364:
            samples.append((wavelength, response))
    return ResponseProfile(
        "Setlow TUV · naked DNA damage", "relative_energy", "1", tuple(samples),
        category="Cell-free DNA damage",
        description="TUV parameterization of Setlow's action spectrum for naked DNA.",
        applicability="Relative DNA damage weighting for this reference model.",
        source=SETLOW_DATA, reference="Setlow (1974), DOI 10.1073/pnas.71.9.3363.",
        conditions="Source integration interval 256–364 nm. No extrapolation or organism survival calibration.",
        provenance=f"photobiologyWavebands source revision 5be5cd9, SHA-256 {SETLOW_SHA256}. "
                   "Read energy-based ordinates directly and omitted the out-of-interval TUV cutoff sample. "
                   "Source nm coordinate retained.",
        license="Source package GPL ≥2. Local import of the identified source file.",
        normalization="unity_at_reference", reference_nm=300, valid_nm=(256., 364.),
        profile_id="f9168f67670e5b69ae2eca279e4701db",
    )


def aqueous_peroxide_profiles():
    """Two separate literature references for aqueous hydrogen peroxide."""
    return (
        ResponseProfile(
            "Aqueous H₂O₂ · molar absorptivity", "molar_decadic", "L/(mol cm)",
            ((250., 23.), (260., 15.), (280., 4.65)),
            category="Aqueous absorption", applicability="Aqueous H₂O₂",
            description="Three experimentally reported decadic molar absorptivity values.",
            source="https://doi.org/10.1088/1361-6463/ad31e1",
            reference="Petković et al. (2024), Assessment of reactive species concentrations in plasma-treated water: "
                      "a pH and conductivity-based method validated by absorption spectroscopy. "
                      "J. Phys. D: Appl. Phys. 57 235202, Table 2.",
            conditions="Aqueous H₂O₂ calibration dilutions, 1–100 mM (Table 3).",
            uncertainty="Uncertainty for these three coefficients is not tabulated.",
            provenance="Transcribed from the version of record. Original coordinates and units retained. "
                       "Linear interpolation between the three reported wavelengths.",
            license="CC BY 4.0, © 2024 The Authors, https://creativecommons.org/licenses/by/4.0/",
            profile_id="062303270164596d8a7cb236ccf86945",
        ),
        ResponseProfile(
            "Aqueous H₂O₂ · hydroxyl radical yield", "quantum_yield", "mol/mol absorbed photons",
            ((205., 1.11), (280., 1.11)),
            category="Aqueous photolysis", applicability="Aqueous H₂O₂",
            description="Hydroxyl radicals formed per photon absorbed by aqueous hydrogen peroxide.",
            source="https://doi.org/10.1021/es071379t",
            reference="Goldstein, Aschengrau, Diamant and Rabani (2007), Environ. Sci. Technol. 41, 7486–7490.",
            conditions="Aqueous peroxide with methanol trapping, near room temperature. "
                       "Fixed-field postprocessing requires independent absorption attribution.",
            uncertainty="Reported uncertainty ±0.07 mol/mol absorbed photons.",
            provenance="Reported scalar and excitation interval encoded as an interval-constant reference.",
            license="Published numerical finding. No publisher text, table or figure reproduced.",
            profile_id="501dfcee729659cf9fbadea22ed8f14f",
        ),
    )
