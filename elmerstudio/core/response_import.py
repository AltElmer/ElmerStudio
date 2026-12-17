"""Import an authoritatively identified response table without distributing the dataset."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from .spectral_response import ResponseProfile

CIE_PAGE = "https://www.cie.co.at/datatable/cie-spectral-luminous-efficiency-photopic-vision"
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
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != CIE_SHA256:
        raise ValueError("Select the official CIE_sle_photopic.csv file matching the CIE dataset checksum.")
    samples = tuple((standard_air_to_vacuum(float(air)), float(v)) for air, v in
                    csv.reader(data.decode("ascii").splitlines()))
    return ResponseProfile("CIE photopic luminous efficiency V(λ)", "relative_energy", "1", samples,
                           category="Photometry", applicability="Standard photopic observer",
                           description="Relative radiant-energy weighting for human photopic vision.",
                           conditions="Edlén standard dry air, 15 °C and 101325 Pa. No extrapolation.",
                           provenance=f"Verified CSV SHA-256 {CIE_SHA256}. Converted the standard-air wavelengths "
                                      "to vacuum using the Edlén (1966) relation. Ordinates unchanged.",
                           source=CIE_PAGE, reference="CIE 018:2019 Table 1 · DOI 10.25039/CIE.DS.dktna2s3",
                           license="CC BY-SA 4.0 (CIE, Vienna, 2019) · https://creativecommons.org/licenses/by-sa/4.0/",
                           profile_id="f02d0a5cd68253998682d5614e9b8bd4")
