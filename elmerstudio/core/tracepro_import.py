"""On-demand, read-only TracePro catalog inspection and tabulated material conversion."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import numpy as np


CATALOGS = {
    "bulk": ("MaterialCatalogs", "MATL-"),
    "surface": ("SurfaceCatalogs", "SURF-"),
    "source": ("SurfaceSourceCatalogs", "SURFSRC-"),
    "bulk scatter": ("BulkScatCatalogs", "BULKSCAT-"),
    "BSDF": ("BSDFCatalogs", "BSDF-"),
    "stack": ("StackCatalogs", "STACK-"),
}


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


@contextmanager
def open_database(path):
    uri = Path(path).resolve(strict=True).as_uri()
    # The immutable connection also prevents SQLite from creating shared-memory sidecars.
    # Accept checkpointed snapshots only, since immutable mode cannot incorporate a live WAL.
    if Path(str(Path(path).resolve()) + "-wal").exists():
        raise ValueError("Close the catalog writer and use a checkpointed SQLite database copy.")
    connection = sqlite3.connect(uri + "?mode=ro&immutable=1", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        yield TraceProCatalog(connection)
    finally:
        connection.close()


@dataclass(frozen=True)
class Catalog:
    kind: str
    name: str
    table: str


class TraceProCatalog:
    def __init__(self, connection):
        self.connection = connection
        self.tables = {r[0].casefold(): r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE 'CREATE TABLE%'")}

    def catalogs(self):
        for kind, (registry, prefix) in CATALOGS.items():
            if registry.casefold() not in self.tables:
                continue
            for name, suffix in self.connection.execute(f'SELECT Name, "Table" FROM {_identifier(registry)}'):
                if not isinstance(suffix, str):
                    continue
                table = self.tables.get(suffix.casefold()) or self.tables.get((prefix + suffix).casefold())
                if table:
                    yield Catalog(kind, name, table)

    def properties(self, catalog):
        return [str(r[0]) for r in self.connection.execute(
            f"SELECT DISTINCT Name FROM {_identifier(catalog.table)} ORDER BY Name COLLATE NOCASE")]

    def _rows(self, table, name):
        return [dict(row) for row in self.connection.execute(
            f"SELECT * FROM {_identifier(table)} WHERE Name COLLATE BINARY = ?", (name,))]

    def read(self, catalog, name):
        headers = self._rows(catalog.table, name)
        if len(headers) != 1:
            raise ValueError("The selected name does not identify a unique property in this catalog.")
        tables = {}
        prefix = catalog.table.casefold() + "-"
        bases = {r.table.casefold() for r in self.catalogs()}
        for key, table in self.tables.items():
            if key.startswith(prefix) and not any(
                    base != catalog.table.casefold() and base.startswith(prefix)
                    and (key == base or key.startswith(base + "-")) for base in bases):
                columns = self.connection.execute(f"PRAGMA table_info({_identifier(table)})")
                if any(r[1].casefold() == "name" for r in columns):
                    rows = self._rows(table, name)
                    if rows:
                        tables[key[len(prefix):]] = rows
        return {"catalog": catalog.name, "kind": catalog.kind, "table": catalog.table,
                "header": headers[0], "tables": tables}


def temperatures(record):
    return sorted({row["Temperature"] for row in record["tables"].get("data", [])
                   if row.get("Temperature") is not None})


def material_values(record, temperature, *, assume_no_scattering=False):
    """Compile a reference-temperature snapshot of a qualified isotropic material."""
    from .optics import spectral

    header = record["header"]
    model = header.get("Type")
    if (record["kind"] != "bulk" or model not in (0, 2) or header.get("NTerm", 0) != 0
            or record["tables"].keys() - {"data"}):
        raise ValueError("Reference only: this property uses an unqualified model or additional data tables.")
    if not assume_no_scattering:
        raise ValueError("Explicitly confirm zero bulk scattering for this material.")
    if temperature is None or not np.isfinite(temperature):
        raise ValueError("Select a finite reference temperature.")
    rows = [r for r in record["tables"].get("data", []) if r.get("Temperature") == temperature]
    try:
        values = np.array([[float(r[c]) for c in ("Wavelength", "Index-real", "Index-imag")] for r in rows])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing or nonnumeric wavelength, refractive index or absorption.") from exc
    if (len(values) < 2 or not np.isfinite(values).all() or np.any(values[:, 0] <= 0)
            or np.any(values[:, 2] < 0) or (model == 0 and np.any(values[:, 1] <= 0))):
        raise ValueError("Invalid or incomplete tabulated material data.")
    values = values[values[:, 0].argsort()]
    values[:, [0, 2]] *= 1000
    wl = values[:, 0]
    if np.any(np.diff(wl) <= 0):
        raise ValueError("Repeated wavelengths at the selected temperature.")
    # Limit activation to the intersection of header validity and measured table coverage.
    lo = max(wl[0], 1000 * float(header.get("WavelengthStart") or 0))
    stop = header.get("WavelengthEnd")
    hi = min(wl[-1], 1000 * float(stop)) if stop is not None and stop > 0 else wl[-1]
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("The material validity interval does not overlap its table.")
    result = {}
    fields = ((1, "n"), (2, "absorption")) if model == 0 else ((2, "absorption"),)
    if model == 2:
        if np.any(values[:, 1] != 0):
            raise ValueError("Reference only: Sellmeier tables contain additional index values.")
        try:
            coefficients = [float(header[f"Term{i}"]) for i in range(6)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing Sellmeier coefficients.") from exc
        b, c = coefficients[:3], coefficients[3:]
        if not np.isfinite(coefficients).all() or any((lo/1000)**2 <= term <= (hi/1000)**2 for term in c):
            raise ValueError("Invalid Sellmeier coefficients or singularity inside the spectral range.")
        from .optical_library import _sellmeier

        result["n"] = _sellmeier(b, c, lo, hi)
        checked = spectral(json.loads(result["n"]), np.linspace(lo, hi, 1024), "Sellmeier refractive index")
        if np.any(checked <= 0):
            raise ValueError("Sellmeier refractive index must be positive.")
    for col, key in fields:
        table = values[:, [0, col]].tolist()
        if lo != wl[0] or hi != wl[-1]:
            limits = spectral(table, [lo, hi], key)
            table = [[lo, limits[0]], *[[x, y] for x, y in table if lo < x < hi], [hi, limits[1]]]
        result[key] = json.dumps(table)
    model_description = "Linear table snapshot" if model == 0 else "Sellmeier 1 index with linear absorption table"
    result.update(scattering="0", g="0", catalog=f"TracePro / {record['catalog']}",
                  optical_origin={"schema": 1, "type": "user-imported", "format": "TracePro SQLite",
                                  "temperature_K": temperature, "original": record},
                  provenance=f"TracePro / {record['catalog']} / {header['Name']}, {temperature:g} K. "
                             f"{model_description}. Bulk scattering assumed zero.")
    return result
