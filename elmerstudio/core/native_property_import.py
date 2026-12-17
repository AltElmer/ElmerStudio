"""Plan, then publish complete native JSON property imports."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import uuid

from . import optical_library as materials
from . import optical_profiles as profiles
from .property_repository import imported_names


def _user_data(kind):
    return materials.user_library(strict=True) if kind == "bulk" else profiles.user_profiles()


@dataclass
class NativeImport:
    kind: str
    baseline: dict
    result: dict
    preview: list[str]
    added: list[str]
    unchanged: int

    def commit(self):
        if not self.added:
            return
        if _user_data(self.kind) != self.baseline:
            raise ValueError("The local library changed while reviewing the import. Reopen the file to review it again.")
        if self.kind == "bulk":
            materials._write_user_library(self.result)
        else:
            profiles._write_profiles(self.result)


def plan_native_import(path, kind):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(document, dict) or document.get("schema") != 1 or document.get("kind") != kind
            or not isinstance(document.get("properties"), dict)):
        raise ValueError(f"Select an ElmerStudio {kind} catalog (JSON schema 1).")
    baseline = _user_data(kind)
    result = deepcopy(baseline)
    records = result if kind == "bulk" else result[kind]
    protected = materials.builtin_names() if kind == "bulk" else profiles.builtin_profiles(kind)
    reserved = {name.casefold() for name in (*protected, *(n for n, _ in imported_names(kind)))}
    occupied = {name.casefold(): name for name in records}
    existing_ids = {rec.get("property_id") for rec in records.values()}
    added, preview = [], []
    unchanged = 0

    def content(record):
        return {key: value for key, value in record.items() if key not in ("property_id", "schema")}

    for original, payload in document["properties"].items():
        original = original.strip()
        if not original or not isinstance(payload, dict):
            raise ValueError("Every catalog entry needs a nonempty name and a record.")
        try:
            if kind == "bulk":
                if any(key not in payload for key in materials.OPTICAL_KEYS):
                    raise ValueError("Specify index, absorption, scattering and anisotropy.")
                record = materials.material_record(payload)
            else:
                record = profiles.profile_record(kind, payload)
        except (TypeError, ValueError, AttributeError, KeyError) as exc:
            raise ValueError(f"{original}: {exc}") from exc
        name, version = original, 2
        while name.casefold() in occupied or name.casefold() in reserved:
            prior_name = occupied.get(name.casefold())
            if prior_name and content(records[prior_name]) == content(record):
                unchanged += 1
                preview.append(f"Already present · {prior_name}")
                break
            name = f"{original} ({version})"
            version += 1
        else:
            if record["property_id"] in existing_ids:
                record["property_id"] = uuid.uuid4().hex
            records[name] = record
            occupied[name.casefold()] = name
            existing_ids.add(record["property_id"])
            added.append(name)
            preview.append(f"New · {name}" if name == original else f"Name conflict · {original} → {name}")
    # Validate the serialized document before offering to publish it.
    json.dumps(result, allow_nan=False)
    return NativeImport(kind, baseline, result, preview, added, unchanged)
