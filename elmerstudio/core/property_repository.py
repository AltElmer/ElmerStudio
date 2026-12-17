"""Typed local optical library backed by the native catalog and existing user stores."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from . import optical_catalog as catalog
from . import tracepro_import as tracepro

CONVERTER = "tracepro-s1b/1"
_CREATE = """CREATE TABLE IF NOT EXISTS converted_properties (
    id TEXT PRIMARY KEY, source_id TEXT NOT NULL, kind TEXT NOT NULL,
    name TEXT NOT NULL, display_catalog TEXT NOT NULL, provenance TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS converted_family ON converted_properties(kind, name);
"""


@dataclass(frozen=True)
class ConversionPolicy:
    """Choices apply to a whole import, while each converted row retains its assumptions."""

    zero_scattering: bool = False
    zero_missing_absorption: bool = False
    symmetric_surfaces: bool = False
    unweighted_broadband: str | None = None

    def __post_init__(self):
        if self.unweighted_broadband not in (None, "lines", "density"):
            raise ValueError("Select lines, density, or leave broadband spectra in diagnostics.")


def _convert(raw, temperature, policy):
    family = raw["kind"]
    if family == "bulk":
        values = tracepro.material_values(raw, temperature, assume_no_scattering=policy.zero_scattering,
                                          assume_no_absorption=policy.zero_missing_absorption)
        original = values.pop("optical_origin")
        return values, original["conversion_notes"], values.pop("provenance")
    if family == "surface":
        values = tracepro.surface_profile(raw, temperature, confirm_scalar=policy.symmetric_surfaces)
        if raw["header"].get("ScatterModel") == 1:
            rule = "Opaque constant ABg integrated to a Lambertian reflected fraction πA/(B+1)."
        else:
            rule = "Absolute scalar power fractions. Transmission is limited to index-matched interfaces."
        return values, ["Apply the scalar law on either side across its represented angles."], rule
    if family == "source":
        values = tracepro.radiometric_source_profile(raw, temperature, broadband=policy.unweighted_broadband)
        notes = ["Absolute radiant power is specified on the emitting feature."]
        if len(json.loads(values["spectrum"])) > 1:
            notes.append(f"User-selected broadband interpretation: {policy.unweighted_broadband}.")
        return values, notes, "Radiometric surface emitter with the documented cone half-angle."
    raise ValueError("Reference only: no quantitative transport representation for this property family.")


def rebuild_conversions(policy, *, path=None, progress=None, dry_run=False):
    """Rebuild protected converted snapshots transactionally from existing raw records.

    Returning false from progress cancels the conversion. User JSON stores and
    applied project snapshots are independent of the generated index.
    """
    path = Path(path) if path is not None else catalog.catalog_path()
    if not path.is_file():
        raise ValueError("Import raw records from a TracePro database first.")
    if not dry_run:
        catalog.backup(path)
    with closing(catalog._connect(path, readonly=dry_run)) as db, db:
        if not dry_run:
            db.executescript(_CREATE)
            db.execute("BEGIN IMMEDIATE")
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='converted_properties'").fetchone()
        previous = dict(db.execute("SELECT id,record FROM converted_properties")) if exists else {}
        total = db.execute("SELECT count(*) FROM properties").fetchone()[0]
        report = Counter()
        names = set()
        retained = set()
        for step, row in enumerate(db.execute(
                "SELECT id,kind,catalog,source_table,name,digest,raw FROM properties "
                "ORDER BY kind,catalog,name,id"), 1):
            if progress and progress(step, total) is False:
                raise InterruptedError("Optical property conversion cancelled.")
            raw = json.loads(row["raw"])
            records = 0
            for temperature in tracepro.temperatures(raw) or [None]:
                try:
                    values, notes, description = _convert(raw, temperature, policy)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    report[f"{row['kind']} diagnostic: {exc}"] += 1
                    continue
                records += 1
                property_id = hashlib.sha256(catalog._encode([row["id"], temperature]).encode()).hexdigest()
                name = f"{row['catalog']} / {row['name']}"
                if temperature is not None:
                    name += f" · {temperature:g} K"
                if (row["kind"], name.casefold()) in names:
                    name += f" [{property_id[:8]}]"
                names.add((row["kind"], name.casefold()))
                origin = dict(format="TracePro SQLite", converter=CONVERTER, raw_id=row["id"], raw_sha256=row["digest"],
                              catalog=row["catalog"], source_table=row["source_table"], name=row["name"],
                              temperature_K=temperature, assumptions=notes, license="Private local import")
                provenance = f"TracePro / {name}. {description} " + " ".join(notes + raw.get("notes", []))
                record = dict(properties=values, property_id=property_id, origin=origin,
                              provenance=provenance, catalog=f"TracePro / {row['catalog']}")
                blob = catalog._encode(record)
                retained.add(property_id)
                report[row["kind"]] += 1
                if any("assumed" in note.lower() or "user-selected" in note.lower() for note in notes):
                    report["with assumptions"] += 1
                if any(note.startswith("Removed") for note in notes):
                    report["repaired"] += 1
                if previous.get(property_id) == blob:
                    report["unchanged"] += 1
                else:
                    report["updated" if property_id in previous else "added"] += 1
                    if not dry_run:
                        db.execute("INSERT OR REPLACE INTO converted_properties VALUES (?,?,?,?,?,?,?)",
                                   (property_id, row["id"], row["kind"], name, record["catalog"], provenance, blob))
            if not records:
                report["raw groups without conversion"] += 1
        removed = previous.keys() - retained
        report["removed generated snapshots"] = len(removed)
        if not dry_run:
            db.executemany("DELETE FROM converted_properties WHERE id=?", ((key,) for key in removed))
        return report


def _browse(kind, name=None, *, path=None):
    path = Path(path) if path is not None else catalog.catalog_path()
    if not path.is_file():
        return []
    with closing(catalog._connect(path, readonly=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='converted_properties'").fetchone():
            return []
        args = (kind,) if name is None else (kind, name)
        where = "kind=?" if name is None else "kind=? AND name=?"
        columns = "name,display_catalog" if name is None else "record"
        return list(db.execute(f"SELECT {columns} FROM converted_properties WHERE {where} ORDER BY name", args))


def imported_names(kind, *, path=None):
    """Read the searchable property index without loading spectral arrays."""
    return [(r["name"], r["display_catalog"]) for r in _browse(kind, path=path)]


def imported_property(kind, name, *, path=None):
    for row in _browse(kind, name, path=path):
        return json.loads(row["record"])
    return None


def material_snapshot(name, *, path=None):
    record = imported_property("bulk", name, path=path)
    if record:
        return dict(record["properties"], optical_origin=record["origin"], property_id=record["property_id"],
                    provenance=record["provenance"], catalog=record["catalog"])
    return None
