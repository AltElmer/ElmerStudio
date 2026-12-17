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


# SQLite type numbers are zero based for these families. The manual's text
# interchange uses separate, one-based codes (TracePro 2026, Eqs. 7.10–7.14).
_DISPERSION = {1: ("Schott", 6), 2: ("Sellmeier 1", 6), 3: ("Extended Schott", 10),
               4: ("Herzberger", 6), 5: ("Conrady", 3)}


def _dispersion(header, model, lo, hi):
    from .optics import spectral

    name, count = _DISPERSION[model]
    try:
        a = [float(header[f"Term{i}"]) for i in range(count)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing {name} coefficients.") from exc
    if not np.isfinite(a).all() or any(header.get(f"Term{i}") not in (None, 0) for i in range(count, 10)):
        raise ValueError(f"Invalid or additional {name} coefficients.")
    u = "lambda_um"
    l = f"(1/({u}**2-0.028))"
    poles = a[3:] if model == 2 else (0.028,) if model == 4 else ()
    if any((lo/1000)**2 <= pole <= (hi/1000)**2 for pole in poles):
        raise ValueError(f"{name} has a singularity in the supplied interval.")
    if model == 2:
        from .optical_library import _sellmeier
        field = json.loads(_sellmeier(a[:3], poles, lo, hi))
    else:
        if model in (1, 3):
            powers = (0, 2, -2, -4, -6, -8) if model == 1 else (8, 6, 4, 2, 0, -2, -4, -6, -8, -10)
            formula = "sqrt(" + "+".join(f"({c!r})*{u}**({p})" for c, p in zip(a, powers)) + ")"
        elif model == 4:
            formula = "+".join(f"({c!r})*{t}" for c, t in zip(a, ("1", l, l+"**2", u+"**2", u+"**4", u+"**6")))
        else:
            formula = f"({a[0]!r})+({a[1]!r})/{u}+({a[2]!r})/{u}**3.5"
        field = {"formula": formula, "range_nm": [lo, hi]}
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if np.any(spectral(field, np.linspace(lo, hi, 256), name) <= 0):
            raise ValueError(f"{name} refractive index must be positive.")
    return json.dumps(field)


def material_values(record, temperature, *, assume_no_scattering=False, assume_no_absorption=False):
    """Compile a bounded fixed-temperature snapshot of an isotropic material."""
    if record.get("ambiguous_headers"):
        raise ValueError("Invalid: multiple headers share this catalog name.")
    from .optics import spectral

    header = record["header"]
    model = header.get("Type")
    if (record["kind"] != "bulk" or model not in (0, *_DISPERSION) or header.get("NTerm", 0) != 0
            or record["tables"].keys() - {"data"}):
        raise ValueError("Reference only: this property uses an unqualified model or additional data tables.")
    if not assume_no_scattering:
        raise ValueError("Explicitly confirm zero bulk scattering for this material.")
    data = record["tables"].get("data", [])
    notes = []
    try:
        lo = 1000 * float(header.get("WavelengthStart") or 0)
        stop = 1000 * float(header.get("WavelengthEnd") or 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid wavelength interval in the material header.") from exc
    if not np.isfinite([lo, stop]).all():
        raise ValueError("Invalid wavelength interval in the material header.")
    hi = stop if stop > 0 else float("inf")
    result = {}
    if not data:
        if model == 0 or not assume_no_absorption:
            raise ValueError("Reference only: missing measured absorption data.")
        if not 0 < lo < hi or not np.isfinite(hi):
            raise ValueError("A dispersion-only property requires finite positive header wavelength bounds.")
        result["absorption"] = "0"
        notes.append("Absorption unreported and assumed zero.")
    else:
        if temperature is None or not np.isfinite(temperature):
            raise ValueError("Select a finite reference temperature.")
        rows = [r for r in data if r.get("Temperature") == temperature]
        try:
            values = np.array([[float(r[c]) for c in ("Wavelength", "Index-real", "Index-imag")] for r in rows])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing or nonnumeric wavelength, refractive index or absorption.") from exc
        if (not len(values) or not np.isfinite(values).all() or np.any(values[:, 0] <= 0)
                or np.any(values[:, 2] < 0) or (model == 0 and np.any(values[:, 1] <= 0))):
            raise ValueError("Invalid or incomplete tabulated material data.")
        unique = np.unique(values, axis=0)
        if len(unique) < len(values):
            notes.append(f"Removed {len(values) - len(unique)} exactly identical numerical rows.")
        values = unique
        values[:, [0, 2]] *= 1000
        wl = values[:, 0]
        if np.any(np.diff(wl) <= 0):
            raise ValueError("Conflicting rows share a wavelength at the selected temperature.")
        lo, hi = max(lo, wl[0]), min(hi, wl[-1])
        if lo > hi:
            raise ValueError("The material validity interval does not overlap its table.")
        if model != 0 and np.any(values[:, 1] != 0):
            raise ValueError("Reference only: dispersion coefficient record contains additional index values.")
        for col, key in (((1, "n"), (2, "absorption")) if model == 0 else ((2, "absorption"),)):
            table = values[:, [0, col]].tolist()
            if lo == hi:
                value = float(values[0, col]) if len(wl) == 1 else float(np.interp(lo, wl, values[:, col]))
                result[key] = json.dumps({"formula": str(value), "range_nm": [lo, hi]})
                continue
            if lo != wl[0] or hi != wl[-1]:
                limits = spectral(table, [lo, hi], key)
                table = [[lo, limits[0]], *[[x, y] for x, y in table if lo < x < hi], [hi, limits[1]]]
            result[key] = json.dumps(table)
    if model:
        result["n"] = _dispersion(header, model, lo, hi)
    model_description = _DISPERSION[model][0] if model else "Linear table snapshot"
    temp = f", {temperature:g} K" if temperature is not None else ""
    notes.insert(0, "Bulk scattering assumed zero.")
    result.update(scattering="0", g="0", catalog=f"TracePro / {record['catalog']}",
                  optical_origin={"schema": 1, "type": "user-imported", "format": "TracePro SQLite",
                                  "temperature_K": temperature, "original": record, "conversion_notes": notes},
                  provenance=f"TracePro / {record['catalog']} / {header['Name']}{temp}. "
                             f"{model_description}. " + " ".join(notes))
    return result


def surface_profile(record, temperature, *, confirm_scalar=False):
    """Absolute passive scalar tables, including opaque constant-BRDF ABg."""
    if record.get("ambiguous_headers"):
        raise ValueError("Invalid: multiple headers share this catalog name.")
    h = record["header"]
    model = h.get("ScatterModel")
    solve = str(h.get("SolveName") or "").upper()
    # The 2026 Surface Property Editor's Solve For fills a spreadsheet value.
    # Reuse those rows only in the constant, opaque ABg subset after checking
    # that their stored coefficients already form a complete passive law.
    known_opaque_solve = model == 1 and solve in ("BRDF", "ABSORP", "SPECREFL")
    if (record["kind"] != "surface" or h.get("InteractionType") != 0 or h.get("AngleType") != 1
            or model not in (0, 1) or h.get("Polarization") != 0
            or (solve not in ("", "NONE") and not known_opaque_solve)
            or any(h.get(k) for k in ("StackName", "StackCatalog", "GratingSpacing",
                                     "MatlProperty_Side1", "MatlProperty_Side2"))
            or record["tables"].keys() - {"data"}):
        raise ValueError("Reference only: unqualified surface law, polarization, or scatter model.")
    if not confirm_scalar:
        raise ValueError("Confirm use of the scalar table on both sides at all incidence angles.")
    rows = [r for r in record["tables"].get("data", []) if r.get("Temperature") == temperature]
    if (not rows or any(r.get("Side") != 0 or r.get("IncidentAngle") != 0 or r.get("AzimuthAngle", 0) != 0
                        or any(value not in (None, 0) for key, value in r.items()
                               if key.startswith("Phase-") or (key.startswith("ACoef") and
                                  not (model == 1 and key == "ACoefBRDF")))
                        for r in rows)):
        raise ValueError("Reference only: multiple sides, angular data, phase, scatter or no rows at this temperature.")
    keys = ["Wavelength"] + [f"{p}-Spec{k}" for p in ("S", "P") for k in ("Refl", "Abso", "Tran")]
    diffuse = np.zeros(len(rows))
    if model == 1:
        if any(row.get("gCoefBRDF") != 0 or row.get("S-SpecTran") != 0 or row.get("P-SpecTran") != 0
               or any(v not in (None, 0) for k, v in row.items() if k.startswith("ACoef") and k != "ACoefBRDF")
               for row in rows):
            raise ValueError("Reference only: nonconstant ABg or transmitted scattering requires a separate surface law.")
        coeff = np.asarray([[row["ACoefBRDF"], row["BCoefBRDF"]] for row in rows], float)
        if not np.isfinite(coeff).all() or np.any(coeff[:, 0] < 0) or np.any(coeff[:, 1] <= -1):
            raise ValueError("ABg coefficients do not define a nonnegative Lambertian BRDF.")
        # TracePro 2026 Eq. 7.28: integrate BRDF cos(theta) over the reflected hemisphere.
        diffuse = np.pi * coeff[:, 0] / (1 + coeff[:, 1])
    a = np.array([[float(row[k]) for k in keys] + [d] for row, d in zip(rows, diffuse)])
    a = a[a[:, 0].argsort()]
    if (not np.isfinite(a).all() or np.any(a < 0) or np.any(a[:, 1:] > 1)
            or np.any(np.diff(a[:, 0]) <= 0)
            or not np.allclose(a[:, 1:4].sum(axis=1) + a[:, 7], 1, atol=1e-10, rtol=0)):
        raise ValueError("Surface data must have unique wavelengths and a complete, polarization-independent power partition.")
    if not np.allclose(a[:, 1:4], a[:, 4:7], atol=1e-10, rtol=0):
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
                diffuse=field(7) if model == 1 else "0", scatter="none", film=False)


def radiometric_source_profile(record, temperature, *, broadband=None):
    """Map documented axisymmetric cones and single physical lines without guessing a spectrum."""
    h = record["header"]
    angular = {0: "Lambertian", 1: "isotropic"}.get(h.get("AngularType"))
    if angular is None or h.get("Units") != 0 or h.get("Quantity") not in (0, 1):
        raise ValueError("Reference only: needs a supported radiometric Lambertian or uniform cone.")
    cone = float(h.get("Angle1"))
    if not np.isfinite(cone) or not 0 < cone <= 90:
        raise ValueError("Reference only: source cone must have a positive half-angle at most 90 degrees.")
    rows = [row for row in record["tables"].get("data", []) if row.get("Temperature") == temperature]
    if len(rows) == 1:
        representation = "lines"
    elif broadband in ("lines", "density") and source_spectral_basis(record) == "described_unweighted":
        representation = broadband
    else:
        raise ValueError("Reference only: broadband conversion needs documented physical emission and an explicit spectral interpretation.")
    return dict(source_profile(record, temperature, interpretation=representation, angular=angular,
                               confirm_physical=True), cone_deg=str(cone))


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
