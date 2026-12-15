"""Optical material library: dispersion formulas with provenance and validity range.

Refractive indices are published dispersion fits, stored as `optics.spectral` formula specifications
(``{"formula": ..., "range_nm": [lo, hi]}``) that refuse evaluation outside their fitted range.  Bulk absorption
and scattering depend on grade, purity and preparation; the library deliberately leaves them at zero with a note,
so a user enters measured data instead of trusting a generic value.

Users may keep their own entries in ``~/.config/elmerstudio/optical_materials.json``:
``{"name": {"n": "...", "absorption": "...", "scattering": "0", "g": "0", "provenance": "..."}}``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ABSORPTION_NOTE = "Absorption not supplied by the library: enter measured data for your grade and thickness."


def _sellmeier(b, c, lo, hi):
    """n = sqrt(1 + sum B_i lambda^2/(lambda^2 - C_i)), lambda in um, C_i in um^2."""
    terms = " + ".join(f"{bi!r}*lambda_um**2/(lambda_um**2 - {ci!r})" for bi, ci in zip(b, c))
    return json.dumps({"formula": f"sqrt(1 + {terms})", "range_nm": [lo, hi]})


# name: dict(n, absorption, scattering, g, provenance, range_nm)
OPTICAL_LIBRARY = {
    "Vacuum": dict(n="1", provenance="Exact.", range_nm=None),
    "Air": dict(
        n=json.dumps({"formula": "1 + 0.05792105/(238.0185 - lambda_um**-2) + 0.00167917/(57.362 - lambda_um**-2)",
                      "range_nm": [230, 1690]}),
        provenance="Standard dry air, 15 degC, 101325 Pa, 450 ppm CO2: P. E. Ciddor, Appl. Opt. 35, 1566 (1996).",
        range_nm=[230, 1690]),
    "Water, liquid": dict(
        n=_sellmeier((5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1),
                     (5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1), 182, 1129),
        provenance="Water 20 degC: M. Daimon, A. Masumura, Appl. Opt. 46, 3811 (2007).", range_nm=[182, 1129]),
    "Fused silica": dict(
        n=_sellmeier((0.6961663, 0.4079426, 0.8974794), (0.0684043**2, 0.1162414**2, 9.896161**2), 210, 3710),
        provenance="I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), 20 degC.", range_nm=[210, 3710]),
    "N-BK7": dict(
        n=_sellmeier((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653), 300, 2500),
        provenance="SCHOTT N-BK7 data sheet Sellmeier coefficients.", range_nm=[300, 2500]),
    "Sapphire (ordinary ray)": dict(
        n=_sellmeier((1.4313493, 0.65054713, 5.3414021), (0.0726631**2, 0.1193242**2, 18.028251**2), 200, 5000),
        provenance="Ordinary ray, I. H. Malitson, J. Opt. Soc. Am. 52, 1377 (1962). Birefringence is not modelled.",
        range_nm=[200, 5000]),
    "PMMA": dict(
        n=_sellmeier((1.1819,), (0.011313,), 437, 1052),
        provenance="N. Sultanova et al., Acta Phys. Pol. A 116, 585 (2009).", range_nm=[437, 1052]),
    "Polycarbonate": dict(
        n=_sellmeier((1.4182,), (0.021304,), 437, 1052),
        provenance="N. Sultanova et al., Acta Phys. Pol. A 116, 585 (2009).", range_nm=[437, 1052]),
}
for _entry in OPTICAL_LIBRARY.values():
    _entry.setdefault("absorption", "0")
    _entry.setdefault("scattering", "0")
    _entry.setdefault("g", "0")
    if _entry["n"] != "1" and "Air" not in _entry["provenance"]:
        _entry["provenance"] += " " + ABSORPTION_NOTE

OPTICAL_KEYS = ("n", "absorption", "scattering", "g")


def user_library_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "elmerstudio" / "optical_materials.json"


def user_library() -> dict:
    path = user_library_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict) and "n" in v}


def save_user_material(name: str, values: dict) -> Path:
    """Store *values* (n, absorption, scattering, g, provenance) in the user optical library."""
    if not str(name).strip():
        raise ValueError("Give the optical material a name.")
    for key in OPTICAL_KEYS:
        validate_spectral(values.get(key, "0"), key)
    path = user_library_path()
    data = user_library()
    data[str(name)] = {k: str(values.get(k, "0")) for k in (*OPTICAL_KEYS, "provenance")}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)
    return path


def lookup(name: str) -> dict | None:
    return user_library().get(name) or OPTICAL_LIBRARY.get(name)


def parse_spectral(text):
    """A stored spectral string: constant expression text, JSON table [[nm, v], ...] or formula object."""
    text = str(text).strip()
    return json.loads(text) if text.startswith(("[", "{")) else text


def validate_spectral(text, name):
    """Check a stored spectral string at a wavelength inside its own range; returns the parsed value."""
    from .optics import spectral
    raw = parse_spectral(str(text).strip() or "0")
    if isinstance(raw, dict):
        probe = [sum(raw.get("range_nm", [550, 550]))/2]
    elif isinstance(raw, list):
        probe = [raw[0][0] if raw and isinstance(raw[0], list) else 550.0]
    else:
        raw = float(raw)
        probe = [550.0]
    spectral(raw, probe, name)
    return raw


def index_at(name_or_values, wavelengths_nm=(486.1, 589.3, 656.3)):
    """Refractive index at wavelengths (None outside the valid range), for the material browser."""
    from .optics import spectral
    values = lookup(name_or_values) if isinstance(name_or_values, str) else name_or_values
    out = []
    for wl in wavelengths_nm:
        try:
            raw = parse_spectral(values["n"])
            out.append(float(spectral(float(raw) if isinstance(raw, str) else raw, [wl], "n")[0]))
        except (ValueError, KeyError):
            out.append(None)
    return out
