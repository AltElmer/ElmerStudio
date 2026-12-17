"""Reusable surface and emitter settings. Geometry and absolute source power belong to the model."""
from __future__ import annotations

import json
import math
import os
import uuid
from tempfile import NamedTemporaryFile

from .optical_library import user_library_path

PROFILE_KEYS = {
    "surface": ("finish", "R", "specular", "diffuse", "absorption", "transmission", "film", "layers", "front_domain",
                "scatter", "brdf_A", "brdf_B", "brdf_g", "btdf_A", "btdf_B", "btdf_g"),
    "source": ("angular", "spectrum", "spectrum_mode", "line_nm", "spectral_basis", "cone_deg"),
}
REFLECTANCES = (10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 99, 100)
WAVELENGTHS = (185, 222, 254, 265, 275, 280, 310, 365)


def opaque_reflector(reflectance, specular_fraction):
    if not 0 <= reflectance <= 1 or not 0 <= specular_fraction <= 1:
        raise ValueError("Reflectance and the specular fraction must be in [0, 1].")
    specular = reflectance * specular_fraction
    diffuse = reflectance - specular
    return dict(finish="coating", specular=str(specular), diffuse=str(diffuse),
                absorption=str(1 - reflectance), film=False, scatter="none")


def builtin_profiles(kind):
    if kind == "surface":
        return {
            "Perfect absorber": {"finish": "absorber"},
            "Perfect specular reflector": opaque_reflector(1, 1),
            "Perfect Lambertian reflector": opaque_reflector(1, 0),
            "Bare dielectric (Fresnel/Snell)": dict(finish="coating", specular="0", diffuse="0", absorption="0"),
        }
    return {f"Ideal {wl} nm · Lambertian": dict(angular="Lambertian", line_nm=str(wl), spectrum="1")
            for wl in WAVELENGTHS}


def profile_path():
    return user_library_path().with_name("optical_profiles.json")


def user_profiles():
    path = profile_path()
    if not path.exists():
        return {kind: {} for kind in PROFILE_KEYS}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1:
        raise ValueError("Unsupported optical profile schema.")
    return data["properties"]


def save_profile(kind, name, properties, *, provenance="User-defined in ElmerStudio", origin=None, catalog="", property_id=None):
    if not name.strip() or name in builtin_profiles(kind):
        raise ValueError("Choose a distinct name for the user property.")
    data = user_profiles()
    prior = data[kind].get(name, {})
    data[kind][name] = profile_record(kind, {
        "properties": properties, "provenance": provenance, "origin": origin,
        "property_id": prior.get("property_id") or property_id, "catalog": catalog or prior.get("catalog", ""),
    })
    _write_profiles(data)


def profile_record(kind, record):
    """Normalize reusable fields and discard references to external project topology."""
    props = {key: val for key, val in record["properties"].items() if key in PROFILE_KEYS[kind]}
    props.pop("front_domain", None)
    if kind == "source" and str(props.get("line_nm") or "").strip():
        line = float(props["line_nm"])
        if not math.isfinite(line) or line <= 0:
            raise ValueError("Line wavelength must be positive and finite.")
    if not props:
        raise ValueError("The record contains no reusable optical properties.")
    return {"properties": props, "provenance": record.get("provenance", "Imported profile"),
            "origin": record.get("origin"), "catalog": record.get("catalog") or "",
            "property_id": record.get("property_id") or uuid.uuid4().hex}


def delete_profiles(kind, names):
    data = user_profiles()
    for name in names:
        data[kind].pop(name, None)
    _write_profiles(data)


def organize_profile(kind, old, new, catalog):
    data = user_profiles()
    if not new.strip() or (new != old and (new in data[kind] or new in builtin_profiles(kind))):
        raise ValueError("Choose an unused profile name.")
    record = data[kind].pop(old)
    record["catalog"] = catalog.strip()
    data[kind][new] = record
    _write_profiles(data)


def _write_profiles(data):
    path = profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump({"schema": 1, "properties": data}, tmp, indent=2, allow_nan=False)
    os.replace(tmp.name, path)
