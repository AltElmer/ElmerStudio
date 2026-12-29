"""Versioned spectral response definitions and linear postprocessing of M6 dose."""
from __future__ import annotations

import csv
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

import numpy as np

from .dose import PERCENTILES, DoseResult, select_population, summarize_batches
from .optical_library import user_library_path
from .resources import MIB, memory_budget

# Exact SI defining constants. Calculation wavelengths are in vacuum.
HC = 6.62607015e-34 * 299792458
ALGORITHM = "linear-spectral-response/1"
QUANTITIES = {
    "relative_energy": ("Relative energy-based sensitivity", ("1",)),
    "relative_photon": ("Relative photon-based sensitivity", ("1",)),
    "absolute_coefficient": ("Absolute response coefficient", ()),
    "cross_section": ("Absorption cross-section", ("m^2", "cm^2")),
    "molar_napierian": ("Napierian molar absorption coefficient", ("m^2/mol",)),
    "molar_decadic": ("Decadic molar absorption coefficient", ("L/(mol cm)", "m^2/mol")),
    "absorption_share": ("Species share of total absorbed power", ("1",)),
    "quantum_yield": ("Quantum yield", ("events/absorbed photon", "mol/mol absorbed photons")),
}
RELATIVE = frozenset(("relative_energy", "relative_photon"))


def _json(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class ResponseProfile:
    """A measured or explicitly synthetic point table. Ordinate units belong to the quantity."""

    name: str
    quantity: str
    units: str
    samples: tuple[tuple[float, float], ...]
    category: str = ""
    description: str = ""
    applicability: str = ""
    source: str = ""
    reference: str = ""
    conditions: str = ""
    provenance: str = ""
    license: str = ""
    uncertainty: str = ""
    reference_nm: float | None = None
    valid_nm: tuple[float, float] | None = None
    normalization: str = "tabulated"
    interpolation: str = "linear"
    profile_id: str = ""
    revision: int = 1

    def __post_init__(self):
        for key in ("name", "quantity", "units", "category", "description", "applicability", "source",
                    "reference", "conditions", "provenance", "license", "uncertainty", "normalization",
                    "interpolation", "profile_id"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"Profile {key} must be text.")
        if not self.name.strip() or self.quantity not in QUANTITIES or not self.units.strip():
            raise ValueError("Set a name, a recognized physical quantity and its units.")
        allowed = QUANTITIES[self.quantity][1]
        if allowed and self.units not in allowed:
            raise ValueError(f"Use {', '.join(allowed)} for {QUANTITIES[self.quantity][0]}.")
        if self.interpolation not in ("linear", "log_linear"):
            raise ValueError("Choose linear or log-linear ordinate interpolation.")
        try:
            table = np.asarray(self.samples, dtype=float)
            limits = np.asarray(self.valid_nm if self.valid_nm is not None else table[[0, -1], 0], dtype=float)
            reference = float(self.reference_nm) if self.reference_nm is not None else None
        except (TypeError, ValueError, IndexError, OverflowError) as exc:
            raise ValueError("Provide numeric spectral pairs, validity limits and optional reference wavelength.") from exc
        if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all()
                or np.any(table[:, 0] <= 0) or np.any(np.diff(table[:, 0]) <= 0) or np.any(table[:, 1] < 0)):
            raise ValueError("Use two or more finite, nonnegative ordinates at positive, strictly increasing wavelengths.")
        if self.interpolation == "log_linear" and np.any(table[:, 1] <= 0):
            raise ValueError("Log-linear interpolation requires positive ordinates.")
        if self.quantity == "absorption_share" and np.any(table[:, 1] > 1):
            raise ValueError("A species absorption share must remain within [0, 1].")
        if (limits.shape != (2,) or not np.isfinite(limits).all()
                or not table[0, 0] <= limits[0] < limits[1] <= table[-1, 0]):
            raise ValueError("The validity interval must be increasing and lie within the measured wavelengths.")
        if reference is not None and not limits[0] <= reference <= limits[1]:
            raise ValueError("The reference wavelength must lie within the validity interval.")
        if self.normalization == "unity_at_reference":
            if self.quantity not in RELATIVE or reference is None or np.interp(reference, *table.T) <= 0:
                raise ValueError("Unity normalization requires a relative response and positive response at its reference wavelength.")
        elif self.normalization != "tabulated":
            raise ValueError("Unknown normalization convention.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("Revision must be a positive integer.")
        if self.profile_id and re.fullmatch(r"[0-9a-f]{32}", self.profile_id) is None:
            raise ValueError("Profile ID must be a 32-character lowercase hexadecimal identifier.")
        object.__setattr__(self, "profile_id", self.profile_id or uuid4().hex)
        object.__setattr__(self, "samples", tuple(map(tuple, table.tolist())))
        object.__setattr__(self, "valid_nm", tuple(limits.tolist()))
        object.__setattr__(self, "reference_nm", reference)

    def snapshot(self):
        return {"schema": 1, **asdict(self)}

    def digest(self):
        return hashlib.sha256(_json(self.snapshot()).encode("utf-8")).hexdigest()

    @classmethod
    def from_snapshot(cls, data):
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise ValueError("Unsupported spectral response profile schema.")
        try:
            profile = cls(**{k: v for k, v in data.items() if k != "schema"})
        except TypeError as exc:
            raise ValueError("Invalid spectral response record fields.") from exc
        if not data.get("profile_id"):
            raise ValueError("A saved profile needs a stable ID.")
        return profile

    def evaluate(self, wavelengths_nm, *, band_extents_nm=None):
        """Evaluate on the documented support. Optional band extents must also be covered."""
        wavelengths = np.asarray(wavelengths_nm, dtype=float)
        lo, hi = self.valid_nm
        if not np.isfinite(wavelengths).all() or np.any((wavelengths < lo) | (wavelengths > hi)):
            raise ValueError(f"{self.name}: calculation wavelengths must be inside {lo:g}–{hi:g} nm.")
        if band_extents_nm is not None:
            ends = np.asarray(band_extents_nm, dtype=float)
            if not np.isfinite(ends).all() or np.any((ends < lo) | (ends > hi)):
                raise ValueError(f"{self.name}: finite band edges must be inside {lo:g}–{hi:g} nm.")
        x, y = np.asarray(self.samples).T
        if self.interpolation == "log_linear":
            values = np.exp(np.interp(wavelengths, x, np.log(y)))
            if self.normalization == "unity_at_reference":
                values = np.exp(np.interp(wavelengths, x, np.log(y))
                                - np.interp(self.reference_nm, x, np.log(y)))
        else:
            values = np.interp(wavelengths, x, y)
        if self.normalization == "unity_at_reference" and self.interpolation == "linear":
            with np.errstate(over="ignore"):
                values = values / np.interp(self.reference_nm, x, y)
        if not np.isfinite(values).all():
            raise ValueError(f"{self.name}: normalized response exceeds the numerical range.")
        return values


class ResponseLibrary:
    """Local SQLite profile revisions, with portable JSON snapshots."""

    record_type = ResponseProfile
    filename = "spectral_response.sqlite3"

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else user_library_path().with_name(self.filename)

    def records(self):
        if not self.path.exists():
            return []
        from contextlib import closing
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            records = db.execute("SELECT record FROM response_profiles ORDER BY id, revision DESC").fetchall()
        return [self.record_type.from_snapshot(json.loads(row[0])) for row in records]

    def save(self, profile, *, previous_revision=None):
        """Insert an immutable revision. Imported historical revisions can arrive out of order."""
        self._save_revisions((profile,), previous_revision)
        return profile

    def import_revisions(self, profiles):
        """Add the complete batch, or leave all prior revisions intact on conflict."""
        return self._save_revisions(tuple(profiles))

    def _save_revisions(self, profiles, previous_revision=None):
        from contextlib import closing

        if not profiles:
            return 0, 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        inserted = unchanged = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS response_profiles "
                       "(id TEXT, revision INTEGER, record TEXT NOT NULL, PRIMARY KEY(id, revision))")
            db.execute("BEGIN IMMEDIATE")
            for profile in profiles:
                if not isinstance(profile, self.record_type):
                    raise TypeError("Wrong property family for this library.")
                if previous_revision is not None:
                    latest = db.execute("SELECT MAX(revision) FROM response_profiles WHERE id=?",
                                        (profile.profile_id,)).fetchone()[0]
                    if latest != previous_revision or profile.revision != previous_revision + 1:
                        raise ValueError("The profile changed in the library. Edit its latest revision.")
                data = _json(profile.snapshot())
                identity = (profile.profile_id, profile.revision)
                existing = db.execute("SELECT record FROM response_profiles WHERE id=? AND revision=?", identity).fetchone()
                if existing is None:
                    db.execute("INSERT INTO response_profiles VALUES (?, ?, ?)", (*identity, data))
                    inserted += 1
                elif existing[0] == data:
                    unchanged += 1
                else:
                    raise ValueError(f"{profile.name}: this revision already exists with different content.")
        return inserted, unchanged

    def import_profile(self, filename):
        return self.save(self.record_type.from_snapshot(json.loads(Path(filename).read_text(encoding="utf-8"))))


@dataclass
class ResponseResult:
    """A derivative carrying its original dose identity and a frozen profile snapshot."""

    metadata: dict
    batches: np.ndarray
    observations: dict

    def values(self):
        total = self.batches.sum(axis=1)
        se = total.std(axis=0, ddof=1) / np.sqrt(len(total)) if len(total) > 1 else np.full(total.shape[1], np.nan)
        return total.mean(axis=0), se

    def statistics(self, *, population=None, outlets=None, bins=20, limits=None,
                   percentiles=PERCENTILES, threshold=None):
        source = self.metadata["source_metadata"]
        population = population or self.metadata.get("statistics_population", "all")
        outlets = self.metadata.get("statistics_outlets", ()) if outlets is None else outlets
        out, populations = summarize_batches(self.batches.sum(axis=1), self.observations,
                                              source["request"]["mode"], population=population, outlets=outlets,
                                              bins=bins, limits=limits, percentiles=percentiles, threshold=threshold)
        unit = self.metadata["unit"]
        return dict(out, populations=populations, population=population, threshold=threshold,
                    weights=source["weighting"], unit=unit, density_unit=f"1/({unit})",
                    quantity=self.metadata["quantity"])

    def export(self, filename, **statistics):
        path = Path(filename)
        if path.suffix.lower() == ".npz":
            self.save(path)
            return
        if path.suffix.lower() not in (".json", ".csv"):
            raise ValueError("Use a .npz, .csv or .json filename.")
        report = dict(response=self.metadata, statistics=self.statistics(**statistics))
        report_path = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        if path.suffix.lower() == ".csv":
            total, se = self.values()
            bands = self.batches.mean(axis=0)
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([*self.observations, "total", "optical_batch_se",
                                 *(f"band_{i+1}_{wl:g}_nm" for i, wl in enumerate(self.metadata["wavelengths_nm"]))])
                for i, value in enumerate(total):
                    row = (value, se[i], *bands[:, i])
                    writer.writerow([*(v[i] for v in self.observations.values()),
                                     *(x if np.isfinite(x) else "" for x in row)])

    def save(self, filename):
        DoseResult(self.metadata, self.batches, self.observations).save(filename)

    @classmethod
    def load(cls, filename):
        data = DoseResult.load(filename, algorithm=ALGORITHM)
        profile = data.metadata["profile"]
        if profile is not None and ResponseProfile.from_snapshot(profile).digest() != data.metadata["profile_sha256"]:
            raise ValueError("The response profile snapshot does not match its fingerprint.")
        return cls(data.metadata, data.batches, data.observations)


def evaluation_grid(dose, *, use_band_centres=False):
    """Validate the calculation wavelengths and the finite extent of integrated bands."""
    wavelengths = dose.wavelengths_nm.astype(float)
    if wavelengths.ndim != 1 or not len(wavelengths) or not np.isfinite(wavelengths).all() or np.any(
            wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0):
        raise ValueError("The source dose has invalid calculation wavelengths.")
    edges = dose.metadata.get("band_edges_nm")
    widths = dose.metadata.get("bandwidths_nm")
    extents = None
    if edges is not None:
        edges = np.asarray(edges, float)
        if (edges.shape != (len(wavelengths)+1,) or np.any(np.diff(edges) <= 0)
                or np.any(~((edges[:-1] <= wavelengths) & (wavelengths <= edges[1:])))):
            raise ValueError("The source dose has invalid spectral band edges.")
        extents = edges
    elif widths is not None:
        widths = np.asarray(widths, float)
        if widths.shape != wavelengths.shape or not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("The source dose has invalid spectral band widths.")
        extents = np.r_[wavelengths - widths/2, wavelengths + widths/2]
    if extents is not None:
        if not np.isfinite(extents).all() or np.any(extents <= 0):
            raise ValueError("The source dose has invalid spectral coverage.")
        if use_band_centres is not True:
            raise ValueError("This result has integrated bands. Explicitly accept approximation at each calculation wavelength.")
    return wavelengths, extents


def evaluate_response(dose, profile=None, *, physical_spectrum_confirmed=False, use_band_centres=False,
                      memory_limit_mib=None, population="all", outlets=()):
    """Linear response or photon-number conversion, preserving joint optical batches.

    With no profile this converts physical joules to photon counts. Relative
    profiles retain the exposure basis of their definition, energy or photons.
    Absolute coefficients, absorption data and quantum yields require their
    own physical response model.
    """
    if not isinstance(dose, DoseResult) or dose.metadata.get("algorithm") != "stationary-optical-dose/1":
        raise ValueError("Select an original M6 physical dose result. A derived response cannot be weighted again.")
    if physical_spectrum_confirmed is not True:
        raise ValueError("Confirm the input spectrum represents physical radiation without prior response weighting.")
    if dose.metadata.get("spectral_weighting") not in (None, "unknown", "unweighted", "physical"):
        raise ValueError("The input is explicitly marked as spectrally weighted.")
    select_population(dose.observations, dose.metadata["request"]["mode"], population=population, outlets=outlets)
    quantity = dose.metadata["request"]["quantity"]
    if quantity not in ("fluence", "incident", "absorbed_surface", "absorbed_volume"):
        raise ValueError("Unsupported physical exposure quantity.")
    if profile is not None:
        if profile.quantity not in RELATIVE:
            raise ValueError("This quantity needs a physical response model. Only relative profiles apply directly to exposure.")
        if quantity not in ("fluence", "incident"):
            raise ValueError("Relative incident-exposure sensitivity cannot be applied to absorbed energy.")
    wavelengths, extents = evaluation_grid(dose, use_band_centres=use_band_centres)
    factors = profile.evaluate(wavelengths, band_extents_nm=extents) if profile else np.ones_like(wavelengths)
    if profile is None or profile.quantity == "relative_photon":
        factors = factors * (wavelengths * 1e-9 / HC)
        unit = "photons/m^3" if quantity == "absorbed_volume" else "photons/m^2"
        name = "Weighted photon exposure" if profile else {
            "fluence": "Photon fluence", "incident": "Incident photon exposure",
            "absorbed_surface": "Absorbed photon number per area", "absorbed_volume": "Absorbed photon number density",
        }[quantity]
    else:
        unit, name = "J/m^2", "Energy-weighted radiant exposure"
    if not np.isfinite(factors).all():
        raise ValueError("The spectral conversion factor exceeds the numerical range.")
    budget = memory_budget(manual_mib=memory_limit_mib)
    working = dose.batches.size * (2*dose.batches.dtype.itemsize + 1)
    if working > MIB*budget.limit_mib:
        raise ValueError(f"Response allocation needs about {working/MIB:.1f} MiB of {budget.limit_mib} MiB available.")
    if dose.batches.ndim != 3 or dose.batches.shape[1] != len(wavelengths):
        raise ValueError("The physical dose array does not match its spectrum.")
    if np.isinf(dose.batches).any() or np.any(dose.batches < 0):
        raise ValueError("The physical dose contains invalid energy values.")
    undefined = np.isnan(dose.batches).any(axis=(0, 1))
    coverage = dose.observations.get("coverage")
    if undefined.any() and (coverage is None or np.any(coverage[undefined] != "undefined")):
        raise ValueError("Missing dose values must be declared as undefined exposure.")
    with np.errstate(over="ignore", invalid="ignore"):
        data = dose.batches * factors[None, :, None]
        integrated = data.sum(axis=1)
    if np.isinf(data).any() or np.isinf(integrated).any():
        raise ValueError("Spectral response exceeded the numerical range.")
    metadata = dict(schema=1, algorithm=ALGORITHM, response_id=uuid4().hex,
                    source_dose=dose.metadata["result_id"], optical_identity=dose.metadata["optical_identity"],
                    source_quantity=quantity, source_metadata=deepcopy(dose.metadata),
                    wavelengths_nm=wavelengths.tolist(), band_edges_nm=dose.metadata.get("band_edges_nm"),
                    bandwidths_nm=dose.metadata.get("bandwidths_nm"), factors=factors.tolist(), unit=unit,
                    quantity=name, physical_spectrum_confirmed=True,
                    statistics_population=population, statistics_outlets=list(outlets),
                    evaluation="calculation wavelengths for integrated bands" if extents is not None
                    else "discrete calculation wavelengths",
                    profile=profile.snapshot() if profile else None, profile_sha256=profile.digest() if profile else None,
                    uncertainty="Shared optical batch standard error; excludes profile, spectral quadrature, "
                                "trajectory and model uncertainty.")
    return ResponseResult(metadata, data, {k: np.array(v, copy=True) for k, v in dose.observations.items()})
