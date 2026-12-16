"""On-demand, read-only TracePro catalog inspection and tabulated material conversion."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import re
from pathlib import Path
import sqlite3

import numpy as np


CATALOGS = {
    "bulk": ("MaterialCatalogs", "MATL-"),
    "surface": ("SurfaceCatalogs", "SURF-"),
    "source": ("SurfaceSourceCatalogs", "SURFSRC-"),
    "bulk scatter": ("BulkScatCatalogs", "BULKS-"),
    "BSDF": ("BSDFCatalogs", "BSDF-"),
    "stack": ("StackCatalogs", "STACK-"),
    "fluorescence": ("FluoresCatalogs", "FLUORES-"),
    "GRIN": ("GrinCatalogs", "GRIN-"),
    "microstructure": ("ReptileCatalogs", "REPTL-"),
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
        if not hasattr(self, "_catalogs"):
            self._catalogs = tuple(self._discover_catalogs())
        return iter(self._catalogs)

    def _discover_catalogs(self):
        for kind, (registry, prefix) in CATALOGS.items():
            if registry.casefold() not in self.tables:
                continue
            for name, suffix in self.connection.execute(f'SELECT Name, "Table" FROM {_identifier(registry)}'):
                if not isinstance(suffix, str):
                    continue
                table = self.tables.get(suffix.casefold()) or self.tables.get((prefix + suffix).casefold())
                if table:
                    yield Catalog(kind, name, table)
        for kind, title, table in (
                ("reference surface", "Legacy surfaces", "SurfaceProperties"),
                ("bulk scatter", "Legacy bulk scattering", "BulkScattering"),
                ("stack", "Legacy stacks", "StackProperty"),
                ("GRIN", "Legacy GRIN", "GrinProperties"),
                ("microstructure", "Legacy PDS", "PDSProperty"),
                ("external model", "External property metadata", "DllPropertyTable")):
            if table.casefold() in self.tables:
                yield Catalog(kind, title, self.tables[table.casefold()])

    def properties(self, catalog):
        return [str(r[0]) for r in self.connection.execute(
            f"SELECT DISTINCT Name FROM {_identifier(catalog.table)} ORDER BY Name COLLATE NOCASE")]

    def _rows(self, table, name):
        return [dict(row) for row in self.connection.execute(
            f"SELECT * FROM {_identifier(table)} WHERE Name COLLATE BINARY = ?", (name,))]

    def _data_tables(self, catalog):
        if not hasattr(self, "_children"):
            self._children = {}
        if catalog not in self._children:
            prefix = catalog.table.casefold() + "-"
            bases = {r.table.casefold() for r in self.catalogs()}
            children = {}
            for key, table in self.tables.items():
                if key.startswith(prefix) and not any(
                        base != catalog.table.casefold() and base.startswith(prefix)
                        and (key == base or key.startswith(base + "-")) for base in bases):
                    columns = self.connection.execute(f"PRAGMA table_info({_identifier(table)})")
                    if any(r[1].casefold() == "name" for r in columns):
                        children[key[len(prefix):]] = table
            legacy = {
                "surfaceproperties": {"data": "SurfacePropData", "tablebsdf": "SurfaceTableBSDFData",
                                      "grating": "SurfaceGratingData"},
                "bulkscattering": {"data": "BulkScatteringData"},
                "stackproperty": {"data": "StackPropData"},
                "grinproperties": {"data": "GrinPropData", "gradium": "GradiumPropData",
                                   "gradium-sellmeier": "GradiumSellmeierPropData"},
                "pdsproperty": {"data": "PDSPropData"},
            }
            children.update({key: self.tables[value.casefold()]
                             for key, value in legacy.get(catalog.table.casefold(), {}).items()
                             if value.casefold() in self.tables})
            self._children[catalog] = children
        return self._children[catalog]

    def read(self, catalog, name, *, preserve_ambiguous=False):
        headers = self._rows(catalog.table, name)
        if not headers or (len(headers) != 1 and not preserve_ambiguous):
            raise ValueError("The selected name does not identify a unique property in this catalog.")
        tables = {}
        for key, table in self._data_tables(catalog).items():
            rows = self._rows(table, name)
            if rows:
                tables[key] = rows
        record = {"catalog": catalog.name, "kind": catalog.kind, "table": catalog.table,
                  "header": headers[0], "tables": tables}
        if len(headers) > 1:
            record["ambiguous_headers"] = headers
        return record

    def records(self, catalog, names):
        """Scan each table once for bulk import, retaining ambiguous headers."""
        from collections import Counter, defaultdict

        names = set(names)
        headers = defaultdict(list)
        for row in self.connection.execute(f"SELECT * FROM {_identifier(catalog.table)}"):
            if row["Name"] in names:
                headers[row["Name"]].append(dict(row))
        entries = defaultdict(dict)
        duplicate_rows = Counter()
        signature_by_name = {}
        for key, table in self._data_tables(catalog).items():
            rows = defaultdict(list)
            for row in self.connection.execute(f"SELECT * FROM {_identifier(table)}"):
                if row["Name"] in names or (catalog.kind == "surface" and key == "data"):
                    rows[row["Name"]].append(dict(row))
            for name, samples in rows.items():
                if name in names:
                    entries[name][key] = samples
                if catalog.kind == "surface" and key == "data" and len(samples) == 1:
                    signature = tuple(v for k, v in samples[0].items() if k.casefold() not in ("name", "id"))
                    signature_by_name[name] = signature
                    duplicate_rows[signature] += 1
        for name in sorted(names):
            hs = headers[name]
            if not hs:
                raise ValueError("A selected TracePro record has no matching header.")
            record = {"catalog": catalog.name, "kind": catalog.kind, "table": catalog.table,
                      "header": hs[0], "tables": entries[name]}
            if len(hs) > 1:
                record["ambiguous_headers"] = hs
            if name in signature_by_name and duplicate_rows[signature_by_name[name]] > 1:
                record["notes"] = ["Another property has an identical numerical row. Verify the source data."]
            yield name, record

    def duplicate_surface_warning(self, catalog, record):
        """Recognize identical single-row definitions without catalog-specific identifiers."""
        rows = record["tables"].get("data", [])
        table = self.tables.get((catalog.table + "-Data").casefold())
        if catalog.kind != "surface" or not table or len(rows) != 1:
            return ""
        name = record["header"]["Name"]
        values = {k: v for k, v in rows[0].items() if k.casefold() not in ("id", "name")}
        if not values:
            return ""
        predicates = " AND ".join(f"candidate.{_identifier(key)} IS ?" for key in values)
        sql = (f"SELECT 1 FROM {_identifier(table)} AS candidate "
               f"JOIN {_identifier(catalog.table)} AS header "
               "ON header.Name COLLATE BINARY = candidate.Name "
               f"WHERE candidate.Name COLLATE BINARY <> ? AND {predicates} "
               f"AND (SELECT COUNT(*) FROM {_identifier(table)} AS sample "
               "WHERE sample.Name COLLATE BINARY = candidate.Name) = 1 LIMIT 1")
        if self.connection.execute(sql, (name, *values.values())).fetchone():
            return ("Another property in this catalog has an identical numerical row. "
                    "Verify the source data before using the names as specifications.")
        return ""


def temperatures(record):
    return sorted({row["Temperature"] for row in record["tables"].get("data", [])
                   if row.get("Temperature") is not None})


def material_values(record, temperature, *, assume_no_scattering=False):
    """Compile a reference-temperature snapshot of a qualified isotropic material."""
    if record.get("ambiguous_headers"):
        raise ValueError("Invalid: multiple headers share this catalog name.")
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


def surface_profile(record, temperature, *, confirm_scalar=False):
    """Absolute passive R/A/T tables with matching s/p and no BSDF contribution."""
    if record.get("ambiguous_headers"):
        raise ValueError("Invalid: multiple headers share this catalog name.")
    h = record["header"]
    if (record["kind"] != "surface" or h.get("InteractionType") != 0 or h.get("AngleType") != 1
            or h.get("ScatterModel") != 0 or h.get("Polarization") != 0
            or str(h.get("SolveName") or "").upper() not in ("", "NONE")
            or any(h.get(k) for k in ("StackName", "StackCatalog", "GratingSpacing",
                                     "MatlProperty_Side1", "MatlProperty_Side2"))
            or record["tables"].keys() - {"data"}):
        raise ValueError("Reference only: unqualified surface law, polarization, or scatter model.")
    if not confirm_scalar:
        raise ValueError("Confirm use of the scalar table on both sides at all incidence angles.")
    rows = [r for r in record["tables"].get("data", []) if r.get("Temperature") == temperature]
    if (not rows or any(r.get("Side") != 0 or r.get("IncidentAngle") != 0 or r.get("AzimuthAngle", 0) != 0
                        or any(value not in (None, 0) for key, value in r.items()
                               if key.startswith(("ACoef", "Phase-")))
                        for r in rows)):
        raise ValueError("Reference only: multiple sides, angular data, phase, scatter or no rows at this temperature.")
    keys = ["Wavelength"] + [f"{p}-Spec{k}" for p in ("S", "P") for k in ("Refl", "Abso", "Tran")]
    a = np.array([[float(row[k]) for k in keys] for row in rows])
    a = a[a[:, 0].argsort()]
    if (not np.isfinite(a).all() or np.any(a < 0) or np.any(a[:, 1:] > 1)
            or np.any(np.diff(a[:, 0]) <= 0)
            or not np.allclose(a[:, 1:4].sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError("Surface data must have unique wavelengths and a complete, polarization-independent power partition.")
    if not np.allclose(a[:, 1:4], a[:, 4:], atol=1e-10, rtol=0):
        raise ValueError("Reference only: s and p power partitions differ.")
    wl = a[:, 0] * 1000

    def field(i):
        if len(wl) == 1:
            if wl[0] == 0:
                return str(a[0, i])
            return json.dumps({"formula": str(a[0, i]), "range_nm": [wl[0], wl[0]]})
        if wl[0] <= 0:
            raise ValueError("A wavelength table cannot mix a constant sentinel and spectral rows.")
        return json.dumps(np.column_stack((wl, a[:, i])).tolist())

    return dict(finish="absolute", specular=field(1), absorption=field(2), transmission=field(3),
                diffuse="0", scatter="none", film=False)


def source_spectral_basis(record):
    """Conservative metadata flag. Descriptive text does not establish radiometric calibration."""
    header = record.get("header") or {}
    name = str(header.get("Name") or "").casefold()
    description = str(header.get("Description") or "").casefold().replace("responce", "response")
    marker = r"germ[- ]+response|germicid\w*|biolog\w*[- ]+weight\w*|action[ -](?:spectrum|weighted)"
    negative = r"(?:without\s+(?:any\s+)?|not\s+|non[- ]?)" + r"(?:" + marker + r")"
    if re.search(marker, re.sub(negative, "", name + "\n" + description)):
        return "reference_weighted"
    if re.search(negative, description) or re.search(r"\bunweighted\b", description):
        return "described_unweighted"
    return "unknown"


def source_profile(record, temperature, *, interpretation, angular, confirm_physical=False):
    """Explicit user mapping of a separable table. Absolute power stays in the project."""
    if record.get("ambiguous_headers"):
        raise ValueError("Invalid: multiple headers share this catalog name.")
    from .optical_spectrum import samples

    if (record["kind"] != "source" or record["tables"].keys() - {"data"}
            or record["header"].get("SpectralType") != 3):
        raise ValueError("Reference only: source is not a qualified wavelength table.")
    if record["header"].get("AngularType") == 4:
        raise ValueError("Reference only: joint spectral-angular distributions cannot be reduced to a separable source.")
    if source_spectral_basis(record) == "reference_weighted":
        raise ValueError("Potentially biologically weighted spectrum. Keep it as reference data.")
    if not confirm_physical or interpretation not in ("lines", "density"):
        raise ValueError("Confirm physical emitted radiation and explicitly choose weights or spectral density.")
    if angular not in ("Lambertian", "normal", "isotropic"):
        raise ValueError("Choose a supported model for emission into the selected hemisphere.")
    rows = [r for r in record["tables"].get("data", []) if r.get("Temperature") == temperature]
    if not rows or any(r.get("PolarAngle") != 0 or r.get("AzimuthAngle") != 0 for r in rows):
        raise ValueError("Reference only: source has angular samples or no data at this temperature.")
    table = sorted([1000 * float(r["Wavelength"]), float(r["Emissivity"])] for r in rows)
    x, _ = samples(table)
    if interpretation == "density" and len(x) < 2:
        raise ValueError("A sampled density requires at least two wavelengths.")
    return dict(angular=angular, spectrum=json.dumps(table), spectrum_mode=interpretation, line_nm="",
                spectral_basis="physical")
