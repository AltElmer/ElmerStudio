"""Private native index of imported raw records. Activation remains explicit."""
from __future__ import annotations

from contextlib import closing
from collections import Counter
from datetime import datetime, timezone
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

from .optical_library import user_library_path
from .tracepro_import import Catalog, material_values, source_profile, surface_profile, temperatures

SCHEMA = 1
CREATE = """CREATE TABLE IF NOT EXISTS properties (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, catalog TEXT NOT NULL, source_table TEXT NOT NULL,
    name TEXT NOT NULL, search TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    lo REAL, hi REAL, digest TEXT NOT NULL, raw TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS properties_catalog ON properties(kind,catalog,source_table,name);
CREATE INDEX IF NOT EXISTS properties_status ON properties(status);
"""


def catalog_path():
    return user_library_path().with_name("optical_catalog.sqlite3")


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, bytes):
        return {"encoding": "base64", "bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    return value


def _encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def assess(record):
    """Classify capability before any user's mapping choices are applied."""
    kind = record["kind"]
    if record.get("ambiguous_headers"):
        return "Invalid", "Multiple headers share the same name. Associated rows cannot be resolved unambiguously."
    if kind not in {"bulk", "surface", "source"}:
        return "Reference only", "The corresponding physical model is outside the current transport subset."
    try:
        temps = temperatures(record)
    except (KeyError, TypeError, ValueError):
        return "Invalid", "Unusable temperature metadata."
    if not temps:
        return "Reference only", "No temperature-indexed table is available for the supported converter."
    diagnostics = []
    compatible = 0
    for temp in temps:
        try:
            if kind == "bulk":
                material_values(record, temp, assume_no_scattering=True)
            elif kind == "surface":
                surface_profile(record, temp, confirm_scalar=True)
            else:
                source_profile(record, temp, interpretation="lines", angular="normal", confirm_physical=True)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            note = str(exc)
            unsupported = note.startswith(("Reference only", "Potentially biologically weighted"))
            diagnostics.append((unsupported, note))
        else:
            compatible += 1
    if compatible:
        assumption = {
            "bulk": "Choose a reference temperature and confirm zero bulk scattering.",
            "surface": "Confirm the symmetric scalar law and angle applicability. Transmission requires matching indices.",
            "source": "Confirm physically emitted radiation and choose a spectral convention and angular model.",
        }[kind]
        return "Conditional", f"{compatible}/{len(temps)} candidate temperatures. {assumption}"
    reasons = "; ".join(dict.fromkeys(reason for _, reason in diagnostics))
    return ("Reference only" if all(ok for ok, _ in diagnostics) else "Invalid"), reasons


def _entry(catalog, name, record, namespace):
    data = record["tables"].get("data", [])
    wl = [1000 * r["Wavelength"] for r in data
          if isinstance(r.get("Wavelength"), (float, int)) and math.isfinite(1000 * r["Wavelength"])
          and r["Wavelength"] > 0]
    status, reason = assess(record)
    raw = _encode(_json_safe(record))
    record_id = hashlib.sha256(_encode([namespace, catalog.kind, catalog.table.casefold(), name]).encode()).hexdigest()
    text = " ".join([catalog.kind, str(catalog.name), name, str(record["header"].get("Description") or ""),
                     str(record["header"].get("Manufacturer") or "")]).casefold()
    return (record_id, catalog.kind, catalog.name, catalog.table, name, text, status, reason,
            min(wl, default=None), max(wl, default=None), hashlib.sha256(raw.encode()).hexdigest(), raw)


def _connect(path, *, readonly=False):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA trusted_schema=OFF")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in ({SCHEMA} if readonly else {0, SCHEMA}):
        conn.close()
        raise ValueError(f"Unsupported optical catalog schema {version}")
    return conn


def backup(path):
    """Back up the existing native database without copying journal files."""
    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = path.with_name(f"{path.name}.{stamp}.bak")
    os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with closing(_connect(path, readonly=True)) as source, closing(sqlite3.connect(target)) as dest:
        source.backup(dest)
    return target


def import_catalog(database, *, selection=None, path=None, namespace="TracePro", dry_run=True,
                   replace=False, progress=None):
    """Import all catalogs, or {Catalog: iterable of names}, in one transaction.

    A changed record keeps the previous native snapshot unless replacement is requested.
    Progress callbacks receive the processed and total count and may raise to roll back.
    """
    path = catalog_path() if path is None else Path(path)
    selection = ({c: database.properties(c) for c in database.catalogs()}
                 if selection is None else {c: sorted(set(names)) for c, names in selection.items()})
    total = sum(map(len, selection.values()))
    counters = Counter()
    if not total:
        return counters
    if dry_run:
        connection = _connect(path, readonly=True) if path.exists() else None
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backup(path)
        else:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        connection = _connect(path)
    try:
        if not dry_run:
            connection.executescript(CREATE)
            connection.execute(f"PRAGMA user_version={SCHEMA}")
            connection.execute("BEGIN IMMEDIATE")
        done = 0
        for catalog, names in selection.items():
            for name, record in database.records(catalog, names):
                row = _entry(catalog, name, record, namespace)
                counters[row[6]] += 1
                prior = (connection.execute("SELECT digest,status,reason FROM properties WHERE id=?", (row[0],)).fetchone()
                         if connection is not None else None)
                if prior and prior[0] == row[-2]:
                    counters["unchanged"] += 1
                    if (prior["status"], prior["reason"]) != row[6:8]:
                        counters["reclassified"] += 1
                        if not dry_run:
                            connection.execute("UPDATE properties SET status=?,reason=? WHERE id=?",
                                               (*row[6:8], row[0]))
                elif prior and not replace:
                    counters["conflict"] += 1
                else:
                    counters["updated" if prior else "added"] += 1
                    if not dry_run:
                        connection.execute("INSERT OR REPLACE INTO properties VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
                done += 1
                if progress:
                    progress(done, total)
        if not dry_run:
            connection.commit()
        return counters
    finally:
        if connection is not None:
            connection.close()


class NativeCatalog:
    """Read-only browsing of native snapshots with no TracePro database handle."""

    def __init__(self, path=None):
        self.path = catalog_path() if path is None else path

    def catalogs(self):
        with closing(_connect(self.path, readonly=True)) as db:
            return [Catalog(*r) for r in db.execute(
                "SELECT DISTINCT kind,catalog,source_table FROM properties ORDER BY kind,catalog")]

    def entries(self, catalog=None, *, search="", status="", wavelength=None, kind=None):
        where = ["1=1"]
        args = []
        if catalog is not None:
            args.extend([catalog.kind, catalog.name, catalog.table])
            where.append("kind=? AND catalog=? AND source_table=?")
        if kind is not None:
            where.append("kind=?")
            args.append(kind)
        if search.strip():
            where.append("instr(search,?)>0")
            args.append(search.casefold().strip())
        if status:
            statuses = (status,) if isinstance(status, str) else tuple(status)
            where.append("status IN (" + ",".join("?" for _ in statuses) + ")")
            args.extend(statuses)
        if wavelength is not None:
            where.append("lo<=? AND hi>=?")
            args.extend([wavelength, wavelength])
        with closing(_connect(self.path, readonly=True)) as db:
            return [dict(r) for r in db.execute(
                "SELECT id,kind,catalog,source_table,name,status,reason,lo,hi FROM properties WHERE " +
                " AND ".join(where) + " ORDER BY name COLLATE NOCASE,id", args)]

    def properties(self, catalog):
        return [r["name"] for r in self.entries(catalog)]

    def read(self, catalog, name, *, record_id=None):
        where = "id=?" if record_id else "kind=? AND catalog=? AND source_table=? AND name=?"
        args = (record_id,) if record_id else (catalog.kind, catalog.name, catalog.table, name)
        with closing(_connect(self.path, readonly=True)) as db:
            rows = db.execute("SELECT id,status,reason,raw FROM properties WHERE " + where, args).fetchmany(2)
        if len(rows) != 1:
            raise ValueError("The selection does not identify a unique native record.")
        row = rows[0]
        return dict(json.loads(row["raw"]), native_id=row["id"], qualification=row["status"],
                    qualification_reason=row["reason"])

    def duplicate_surface_warning(self, _catalog, record):
        return " ".join(record.get("notes", []))
