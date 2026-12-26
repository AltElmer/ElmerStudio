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
import uuid
from tempfile import NamedTemporaryFile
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

def water_uvt(percent, wavelength_nm=254.0, path_mm=10.0):
    """Single-wavelength water with assumed zero scattering and a literature index."""
    import math

    from .optics import absorption_from_transmittance, spectral

    wavelength_nm = float(wavelength_nm)
    if not math.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("Enter a positive finite wavelength in nm.")
    absorption = absorption_from_transmittance(float(percent) / 100, float(path_mm) / 1000,
                                               nonscattering=True)
    index = spectral(json.loads(OPTICAL_LIBRARY["Water, liquid"]["n"]), [wavelength_nm], "water index")[0]
    validity = [wavelength_nm, wavelength_nm]
    return dict(n=json.dumps({"formula": str(index), "range_nm": validity}),
                absorption=json.dumps({"formula": str(absorption), "range_nm": validity}),
                scattering="0", g="0", catalog="Water UVT presets",
                optical_origin={"schema": 1, "type": "synthetic", "uvt_percent": float(percent),
                                "path_mm": float(path_mm), "wavelength_nm": wavelength_nm},
                provenance=f"Synthetic water: {percent:g}% internal UVT at {wavelength_nm:g} nm over "
                           f"{path_mm:g} mm. Daimon–Masumura index at 20 °C. Scattering assumed zero.")


WATER_PRESETS = (60, 70, 80, 82, 86, 90, 92, 95, 98)


OPTICAL_KEYS = ("n", "absorption", "scattering", "g")


def builtin_names():
    return [*OPTICAL_LIBRARY, *(f"Water UVT{p} · 254 nm / 10 mm" for p in WATER_PRESETS)]


def user_library_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "elmerstudio" / "optical_materials.json"


def user_library(*, strict=False) -> dict:
    path = user_library_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        if strict:
            raise ValueError(f"Cannot read the existing optical material library at {path}.")
        return {}
    if not isinstance(data, dict):
        if strict:
            raise ValueError(f"Invalid optical material library at {path}.")
        return {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict) and "n" in v}


def _write_user_library(data):
    path = user_library_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
    os.replace(file.name, path)
    return path


def save_user_material(name: str, values: dict) -> Path:
    """Store a named, versioned bulk property while accepting older name-keyed libraries."""
    name = str(name).strip()
    if name.casefold() in {item.casefold() for item in builtin_names()}:
        raise ValueError("Choose a new name for the editable copy of this built-in property.")
    if not name:
        raise ValueError("Give the optical material a name.")
    data = user_library(strict=True)
    record = material_record(values)
    if name in data and data[name].get("property_id"):
        record["property_id"] = data[name]["property_id"]
    data[name] = record
    return _write_user_library(data)


def material_record(values):
    """Validate and normalize a portable bulk optical record."""
    for key in OPTICAL_KEYS:
        validate_spectral(values[key] if key == "n" else values.get(key, "0"), key)
    record = {key: str(values.get(key, "0")) for key in (*OPTICAL_KEYS, "provenance")}
    record.update(schema=1, property_id=values.get("property_id") or uuid.uuid4().hex)
    for key in ("catalog", "optical_origin"):
        if key in values:
            record[key] = values[key]
    return record


def delete_user_material(name):
    data = user_library(strict=True)
    del data[name]
    _write_user_library(data)


def rename_user_material(old, new):
    new = new.strip()
    data = user_library(strict=True)
    if not new or new.casefold() in {key.casefold() for key in (*data, *builtin_names())}:
        raise ValueError("Choose an unused optical material name.")
    data[new] = data.pop(old)
    _write_user_library(data)


def lookup(name: str) -> dict | None:
    for p in WATER_PRESETS:
        if name == f"Water UVT{p} · 254 nm / 10 mm":
            return water_uvt(p)
    from .property_repository import material_snapshot
    return OPTICAL_LIBRARY.get(name) or user_library().get(name) or material_snapshot(name)


def parse_spectral(text):
    """A stored spectral string: constant expression text, JSON table [[nm, v], ...] or formula object."""
    text = str(text).strip()
    return json.loads(text) if text.startswith(("[", "{")) else text


def validate_spectral(text, name):
    """Check a stored spectral string at a wavelength inside its own range; returns the parsed value."""
    import numpy as np

    from .optics import spectral
    raw = parse_spectral(str(text).strip() or "0")
    if isinstance(raw, dict):
        lo, hi = raw.get("range_nm", [550, 550])
        probe = np.linspace(lo, hi, 201)
    elif isinstance(raw, list):
        probe = [row[0] for row in raw if isinstance(row, list) and len(row) == 2] or [550.0]
    else:
        raw = float(raw)
        probe = [550.0]
    values = spectral(raw, probe, name)
    if name == "n" and np.any(values <= 0):
        raise ValueError("Refractive index must be positive.")
    if name in ("absorption", "scattering") and np.any(values < 0):
        raise ValueError(f"{name.capitalize()} must be nonnegative.")
    if name == "g" and np.any(np.abs(values) >= 1):
        raise ValueError("Scattering anisotropy must be strictly between −1 and 1.")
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


def water_uv_origin(origin):
    """Water-UV snapshots from the legacy manual converter or the protected catalog."""
    return not origin.get("edited") and ("Water-UV" == (
        origin.get("catalog") or origin.get("original", {}).get("catalog")))


def interpolate_water(first_name, second_name, target_uvt, *, wavelength_nm=254., path_mm=10.):
    """Interpolate two same-temperature Water-UV snapshots in absorption space."""
    import numpy as np

    from .optics import absorption_from_transmittance, spectral

    first, second = lookup(first_name), lookup(second_name)
    if not first or not second or first_name == second_name:
        raise ValueError("Choose two distinct imported water models.")
    origins = [record.get("optical_origin", {}) for record in (first, second)]
    if not all(water_uv_origin(origin) for origin in origins):
        raise ValueError("Choose two unedited original Water-UV imports.")
    temperatures = [origin.get("temperature_K") for origin in origins]
    if temperatures[0] is None or temperatures[0] != temperatures[1]:
        raise ValueError("Use source spectra at the same recorded temperature.")
    if any(float(record.get("scattering", 0)) != 0 for record in (first, second)):
        raise ValueError("This interpolation requires zero scattering in both source models.")
    fields = {key: [parse_spectral(record[key]) for record in (first, second)] for key in ("n", "absorption")}
    if not all(isinstance(table, list) for values in fields.values() for table in values):
        raise ValueError("Choose two tabulated Water-UV spectra.")
    grids = [np.asarray(table)[:, 0] for values in fields.values() for table in values]
    lo, hi = max(g.min() for g in grids), min(g.max() for g in grids)
    if not lo <= wavelength_nm <= hi or lo >= hi:
        raise ValueError("The reference wavelength needs shared tabulated coverage.")
    knots = np.unique(np.concatenate(([lo, hi, wavelength_nm], *[g[(g > lo) & (g < hi)] for g in grids])))
    mu_target = absorption_from_transmittance(target_uvt/100, path_mm/1000, nonscattering=True)
    mu_first, mu_second = [spectral(table, [wavelength_nm], "absorption")[0] for table in fields["absorption"]]
    if not min(mu_first, mu_second) <= mu_target <= max(mu_first, mu_second) or mu_first == mu_second:
        raise ValueError("The requested UVT must lie between the reference spectra.")
    fraction = (mu_target-mu_first)/(mu_second-mu_first)
    values = {}
    for key, tables in fields.items():
        a, b = [spectral(table, knots, key) for table in tables]
        values[key] = json.dumps(np.column_stack((knots, (1-fraction)*a + fraction*b)).tolist())
    values.update(scattering="0", g="0", catalog="Derived water models",
                  provenance=f"Linear engineering interpolation in absorption and index at {temperatures[0]:g} K. "
                             f"{target_uvt:g}% internal UVT at {wavelength_nm:g} nm over {path_mm:g} mm.",
                  optical_origin={"schema": 1, "type": "interpolated-water", "parents": [
                      {"name": name, "property_id": record.get("property_id"),
                       "source": origin.get("name") or origin.get("original", {}).get("header", {}).get("Name"),
                       "snapshot": {key: record[key] for key in ("n", "absorption")}}
                      for name, record, origin in zip((first_name, second_name), (first, second), origins)],
                                  "temperature_K": temperatures[0], "fraction_second": fraction,
                                  "reference_wavelength_nm": wavelength_nm, "path_mm": path_mm,
                                  "reference_UVT_percent": target_uvt, "shared_range_nm": [lo, hi]})
    return values


def medium_from_measurements(rows, index, quantity, *, path_m=None):
    """Build an isotropic medium from vacuum-wavelength samples without extrapolation."""
    import numpy as np

    from .optics import absorption_from_transmittance

    samples = np.asarray(rows, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 2 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Enter at least one finite wavelength and value pair.")
    wavelength, entered = samples.T
    if np.any(wavelength <= 0) or np.any(np.diff(wavelength) <= 0):
        raise ValueError("Use positive, strictly increasing vacuum wavelengths.")
    if np.any(entered < 0):
        raise ValueError("Use nonnegative optical values.")
    index = float(index)
    if not np.isfinite(index) or index <= 0:
        raise ValueError("Enter a positive finite real refractive index.")
    if quantity in {"internal_percent", "optical_density"}:
        if path_m is None or not np.isfinite(path_m) or path_m <= 0:
            raise ValueError("Enter a positive optical path length.")
        if quantity == "optical_density":
            absorption = np.log(10.) * entered / path_m
        else:
            absorption = [absorption_from_transmittance(x / 100, path_m, nonscattering=True) for x in entered]
    elif quantity == "extinction_index":
        absorption = 4 * np.pi * entered / (wavelength * 1e-9)
    elif quantity == "absorption":
        absorption = entered
    else:
        raise ValueError("Select a supported optical quantity.")
    if not np.isfinite(absorption).all():
        raise ValueError("The derived absorption coefficient must be finite.")
    validity = [float(wavelength[0]), float(wavelength[-1])]
    mu = json.dumps(
        np.column_stack((wavelength, absorption)).tolist() if len(wavelength) > 1
        else {"formula": str(absorption[0]), "range_nm": validity}, allow_nan=False)
    return {
        "n": json.dumps({"formula": str(index), "range_nm": validity}),
        "absorption": mu, "scattering": "0", "g": "0",
        "provenance": "User-entered optical data. Constant index and zero scattering assumed within the entered range. "
                      "Derived absorption is linear between wavelength samples.",
        "optical_origin": {"schema": 1, "type": "user_measurements", "quantity": quantity,
                           "samples_nm": samples.tolist(), "path_m": path_m, "range_nm": validity},
    }


def interpolate_medium_family(first_name, second_name, parameter, unit, first_value, second_value, target):
    """Interpolate compatible non-scattering models on their shared spectral knots."""
    import numpy as np

    from .optics import spectral

    first, second = lookup(first_name), lookup(second_name)
    if not first or not second or first_name == second_name:
        raise ValueError("Select two distinct optical properties.")
    if not parameter.strip() or not np.isfinite([first_value, second_value, target]).all():
        raise ValueError("Specify a controlling parameter and finite endpoint values.")
    if first_value == second_value or not min(first_value, second_value) <= target <= max(first_value, second_value):
        raise ValueError("Use a target within the two distinct parameter endpoints.")
    fraction = (target - first_value) / (second_value - first_value)
    origins = [record.get("optical_origin", {}) for record in (first, second)]
    temperatures = [origin.get("temperature_K") for origin in origins]
    if all(t is not None for t in temperatures) and temperatures[0] != temperatures[1]:
        raise ValueError("The recorded temperatures differ. Use comparable measurement conditions.")
    if any(float(record.get("scattering", 0)) != 0 for record in (first, second)):
        raise ValueError("This method requires two non-scattering materials.")

    fields = {key: [validate_spectral(record[key], key) for record in (first, second)]
              for key in ("n", "absorption")}
    grids = []
    for values in fields.values():
        for i, raw in enumerate(values):
            if isinstance(raw, list):
                grids.append(np.asarray(raw)[:, 0])
            elif isinstance(raw, dict):
                try:
                    values[i] = float(raw["formula"])
                except (KeyError, ValueError, TypeError):
                    raise ValueError("Use tabulated properties or bounded constants for this interpolation.") from None
                grids.append(np.asarray(raw["range_nm"], dtype=float))
            else:
                values[i] = float(raw)
    if not grids:
        raise ValueError("Provide bounded spectral inputs.")
    lo, hi = max(grid[0] for grid in grids), min(grid[-1] for grid in grids)
    if lo > hi:
        raise ValueError("The input optical properties do not share a wavelength interval.")
    knots = np.unique(np.concatenate(([lo, hi], *[g[(g > lo) & (g < hi)] for g in grids])))
    result = {}
    for key, values in fields.items():
        a, b = (spectral(raw, knots, key) for raw in values)
        ordinate = (1 - fraction) * a + fraction * b
        result[key] = json.dumps(np.column_stack((knots, ordinate)).tolist() if len(knots) > 1 else
                                 {"formula": str(ordinate[0]), "range_nm": [lo, hi]})
    result.update(
        scattering="0", g="0",
        catalog="Derived media",
        provenance=f"Linear engineering interpolation of absorption and real index versus {parameter}. "
                   "Compatibility and linear dependence confirmed by the user.",
        optical_origin={"schema": 1, "type": "interpolated-medium", "parameter": parameter, "unit": unit,
                        "target": target, "shared_range_nm": [lo, hi], "fraction_second": fraction,
                        "parents": [{"name": name, "parameter_value": v, "property_id": record.get("property_id"),
                                     "snapshot": {k: record[k] for k in OPTICAL_KEYS if k in record}}
                                    for name, v, record in ((first_name, first_value, first),
                                                            (second_name, second_value, second))]},
    )
    return result
