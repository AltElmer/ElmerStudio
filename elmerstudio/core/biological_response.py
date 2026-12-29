"""Conditional survival analysis for calibrated, fixed-field treatment models."""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np

from .dose import DoseResult, UNITS, select_population
from .spectral_response import ResponseLibrary, ResponseResult, _json

ALGORITHM = "calibrated-survival/1"


@dataclass(frozen=True)
class SurvivalModel:
    """User calibration; fitted quantity is log10 reduction of the declared endpoint."""

    name: str
    endpoint: str
    conditions: str
    dose_unit: str = "J/m^2"
    basis: str = "physical"
    kind: str = "log_linear"
    valid_dose: tuple = (0., 1.)
    d10: float | None = None
    samples: tuple = ()
    table_quantity: str = "log_reduction"
    reference: str = ""
    profile_sha256: str = ""
    profile_id: str = ""
    revision: int = 1
    excitation_nm: float | None = None
    observations: tuple = ()

    def __post_init__(self):
        for key in ("name", "endpoint", "conditions", "dose_unit", "basis", "kind", "table_quantity",
                    "reference", "profile_sha256", "profile_id"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"Calibration field {key} must be text.")
        if not all(v.strip() for v in (self.name, self.endpoint, self.conditions)):
            raise ValueError("Specify the model name, endpoint and calibration conditions.")
        if self.dose_unit not in ("J/m^2", "J/cm^2", "mJ/cm^2"):
            raise ValueError("Calibrate with areal radiant exposure units.")
        if self.excitation_nm is not None and (not np.isfinite(self.excitation_nm) or self.excitation_nm <= 0):
            raise ValueError("Calibration excitation wavelength must be positive and finite.")
        if len(self.observations):
            trials = np.asarray(self.observations, float)
            if (trials.ndim != 2 or trials.shape[1] != 2 or not np.isfinite(trials).all()
                    or np.any(trials[:, 0] < 0) or np.any((trials[:, 1] <= 0) | (trials[:, 1] > 1))):
                raise ValueError("Calibration observations require dose and surviving fraction in (0, 1].")
            object.__setattr__(self, "observations", tuple(map(tuple, trials.tolist())))
        else:
            object.__setattr__(self, "observations", ())
        if self.basis not in ("physical", "effective"):
            raise ValueError("Specify physical or energy-weighted exposure.")
        if self.basis == "effective":
            if re.fullmatch(r"[0-9a-f]{64}", self.profile_sha256) is None:
                raise ValueError("An effective calibration requires the exact response profile fingerprint.")
        elif self.profile_sha256:
            raise ValueError("A physical-dose calibration has no spectral weighting fingerprint.")
        bounds = np.asarray(self.valid_dose, float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] < bounds[1]:
            raise ValueError("Specify a finite, increasing calibration dose interval.")
        object.__setattr__(self, "valid_dose", tuple(bounds.tolist()))
        if self.kind == "log_linear":
            if self.d10 is None or not np.isfinite(self.d10) or self.d10 <= 0 or not np.isfinite(bounds[1]/self.d10):
                raise ValueError("Log-linear calibration needs a positive D10 and a finite reduction range.")
            if len(self.samples):
                raise ValueError("Log-linear calibration uses D10. Remove tabulated observations.")
        elif self.kind == "table":
            if self.d10 is not None:
                raise ValueError("Tabulated calibration uses observations. Remove D10.")
            a = np.asarray(self.samples, float)
            if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all()
                    or a[0, 0] < 0 or np.any(np.diff(a[:, 0]) <= 0) or a[0, 0] > bounds[0] or a[-1, 0] < bounds[1]):
                raise ValueError("Enter strictly increasing nonnegative dose samples covering the calibration interval.")
            y = a[:, 1]
            if self.table_quantity == "survival":
                if np.any((y <= 0) | (y > 1)) or np.any(np.diff(y) > 0):
                    raise ValueError("Survival must be nonincreasing and in (0, 1]. Record detection limits separately.")
            elif self.table_quantity == "log_reduction":
                if np.any(y < 0) or np.any(np.diff(y) < 0):
                    raise ValueError("Log reduction must be nonnegative and nondecreasing.")
            else:
                raise ValueError("Choose tabulated survival or tabulated log reduction.")
            object.__setattr__(self, "samples", tuple(map(tuple, a.tolist())))
        else:
            raise ValueError("Unknown survival model.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("Revision must be a positive integer.")
        if self.profile_id and re.fullmatch(r"[0-9a-f]{32}", self.profile_id) is None:
            raise ValueError("Invalid model identifier.")
        object.__setattr__(self, "profile_id", self.profile_id or uuid4().hex)

    def snapshot(self):
        data = asdict(self)
        # Older revisions retain their byte-level fingerprint.
        if self.excitation_nm is None:
            data.pop("excitation_nm")
        if not self.observations:
            data.pop("observations")
        return {"schema": 1, "kind_of_record": "survival_model", **data}

    def digest(self):
        return hashlib.sha256(_json(self.snapshot()).encode("utf-8")).hexdigest()

    @classmethod
    def from_snapshot(cls, data):
        if not isinstance(data, dict) or data.get("schema") != 1 or data.get("kind_of_record") != "survival_model" or not data.get("profile_id"):
            raise ValueError("Invalid saved survival model schema or identifier.")
        return cls(**{k: v for k, v in data.items() if k not in ("schema", "kind_of_record")})

    def evaluate(self, dose):
        """Return log reduction, with NaN outside the calibrated domain."""
        dose = np.asarray(dose, float)
        valid = (dose >= self.valid_dose[0]) & (dose <= self.valid_dose[1])
        result = np.full(dose.shape, np.nan)
        if self.kind == "log_linear":
            result[valid] = dose[valid]/self.d10
        else:
            x, y = np.asarray(self.samples).T
            y = -np.log10(y) if self.table_quantity == "survival" else y
            result[valid] = np.interp(dose[valid], x, y)
        return result

    def inverse(self, log_reduction):
        """Least calibrated dose reaching the specified reduction, or None."""
        low, high = self.valid_dose
        if log_reduction is None or not self.evaluate(low) <= log_reduction <= self.evaluate(high):
            return None
        if self.kind == "log_linear":
            return float(log_reduction*self.d10)
        doses = np.r_[low, [x for x, _ in self.samples if low < x < high], high]
        values = self.evaluate(doses)
        i = int(np.searchsorted(values, log_reduction, side="left"))
        if values[i] == log_reduction:
            return float(doses[i])
        return float(np.interp(log_reduction, values[i-1:i+1], doses[i-1:i+1]))


class SurvivalLibrary(ResponseLibrary):
    record_type = SurvivalModel
    filename = "survival_models.sqlite3"


def _weighted_log_reduction(reduction, weights):
    """Stable negative log10 of weighted mean survival, including underflow cases."""
    lo = float(reduction.min())
    log_weights = np.log10(weights)
    terms = log_weights + (lo - reduction)
    top = terms.max()
    log_numerator = top + np.log10(np.sum(10**(terms - top)))
    return max(lo, lo + float(np.log10(weights.sum()) - log_numerator))


def _as_survival(reduction):
    if reduction is None:
        return None
    value = 10.**(-reduction)
    return value if value > 0 else None


def _jackknife_error(values):
    values = np.asarray(values)
    return float(np.sqrt((len(values)-1)/len(values)*np.sum((values-values.mean(axis=0))**2, axis=0)))


@dataclass
class BiologicalResult:
    metadata: dict
    batches: np.ndarray
    observations: dict

    @property
    def model(self):
        return SurvivalModel.from_snapshot(self.metadata["model"])

    @property
    def reference_model(self):
        record = self.metadata["reference_model"]
        return SurvivalModel.from_snapshot(record) if record else None

    def _dose_batches(self):
        return self.batches.sum(axis=1)*UNITS[self.model.dose_unit]

    def field(self, quantity="survival"):
        dose = self._dose_batches()
        lr = self.model.evaluate(dose.mean(axis=0))
        if "coverage" in self.observations:
            lr[self.observations["coverage"] != "complete"] = np.nan
        if quantity == "log_reduction":
            return lr
        if quantity != "survival":
            raise ValueError("Choose survival or log reduction.")
        return 10**(-lr)

    def statistics(self, *, population=None, outlets=None):
        model, ref = self.model, self.reference_model
        o = self.observations
        population = population or self.metadata.get("statistics_population", "all")
        outlets = self.metadata.get("statistics_outlets", ()) if outlets is None else outlets
        selected, denominator, populations = select_population(
            o, self.metadata["source_metadata"]["request"]["mode"], population=population, outlets=outlets)
        dose = self._dose_batches()
        h = dose.mean(axis=0)
        lr = model.evaluate(h)
        w = o["weight"]
        eligible = selected & (w > 0)
        included = eligible & np.isfinite(lr)
        out = dict(aggregate_survival=None, log_reduction=None, red=None, red_status="reference not selected",
                   log_reduction_optical_se=None, survival_optical_se=None, red_optical_se=None,
                   optical_uncertainty_status="unavailable", mean_calibration_dose=None,
                   valid_model_weight=float(w[included].sum()),
                   outside_calibration_weight=float(w[eligible & ~included].sum()),
                   denominator_weight=denominator, populations=populations, population=population,
                   excluded_from_denominator_fraction=1-float(w[included].sum())/denominator if denominator else None,
                   weighting=self.metadata["source_metadata"]["weighting"], dose_unit=model.dose_unit,
                   red_unit=ref.dose_unit if ref else None)
        if not included.any():
            if ref:
                out["red_status"] = "no eligible calibrated observations"
            return out
        wi = w[included]
        reduction = _weighted_log_reduction(lr[included], wi)
        red = ref.inverse(reduction) if ref else None
        out.update(aggregate_survival=_as_survival(reduction), log_reduction=reduction, red=red,
                   mean_calibration_dose=float(np.average(h[included], weights=wi)))
        if ref:
            out["red_status"] = "available" if red is not None else "outside reference calibration"
        n = len(dose)
        if n < 2:
            return out
        # Joint leave-one-batch-out uncertainty of the nonlinear estimator.
        # Keep the observed population fixed across replicates.
        estimates, inversions = [], []
        for row in dose[:, included]:
            held_out = model.evaluate((n*h[included]-row)/(n-1))
            if not np.isfinite(held_out).all():
                out["optical_uncertainty_status"] = "a leave-one-batch estimate is outside model calibration"
                return out
            r = _weighted_log_reduction(held_out, wi)
            estimates.append(r)
            if ref:
                inversions.append(ref.inverse(r))
        out["optical_uncertainty_status"] = "joint optical delete-one-batch jackknife"
        out["log_reduction_optical_se"] = _jackknife_error(estimates)
        out["survival_optical_se"] = _jackknife_error(10**(-np.asarray(estimates)))
        if red is not None and all(v is not None for v in inversions):
            out["red_optical_se"] = _jackknife_error(inversions)
        return out

    def outlet_statistics(self):
        if "outlet" not in self.observations:
            return {}
        outlet_ids = self.observations["outlet"][self.observations["termination"] == "outlet"]
        return {str(i): self.statistics(population="outlet", outlets=(int(i),)) for i in np.unique(outlet_ids)}

    def save(self, filename):
        DoseResult(self.metadata, self.batches, self.observations).save(filename)

    @classmethod
    def load(cls, filename):
        data = DoseResult.load(filename, algorithm=ALGORITHM)
        result = cls(data.metadata, data.batches, data.observations)
        ref = result.reference_model
        if result.model.digest() != result.metadata["model_sha256"] or (
                ref is not None and ref.digest() != result.metadata["reference_sha256"]):
            raise ValueError("The stored survival calibration does not match its fingerprint.")
        return result

    def export(self, filename, **population):
        path = Path(filename)
        if path.suffix.lower() == ".npz":
            self.save(path)
            return
        if path.suffix.lower() not in (".csv", ".json"):
            raise ValueError("Use .npz, .csv or .json.")
        report = {"analysis": self.metadata, "statistics": self.statistics(**population),
                  "outlets": self.outlet_statistics()}
        target = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
        target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        if path.suffix.lower() == ".csv":
            lr = self.field("log_reduction")
            dose = self._dose_batches().mean(axis=0)
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([*self.observations, f"calibration_dose_{self.model.dose_unit}",
                                 "log_reduction", "survival"])
                for i, r in enumerate(lr):
                    writer.writerow([*(v[i] for v in self.observations.values()),
                                     dose[i] if np.isfinite(dose[i]) else "",
                                     r if np.isfinite(r) else "", 10**(-r) if np.isfinite(r) else ""])


def evaluate_biological(dose, model, *, reference_model=None, physical_spectrum_confirmed=False,
                        memory_limit_mib=None, population="all", outlets=()):
    """Evaluate a user calibration on physical or exactly matched effective exposure."""
    if isinstance(dose, DoseResult):
        source = dose.metadata
        if source.get("algorithm") != "stationary-optical-dose/1" or source["request"]["quantity"] not in (
                "fluence", "incident"):
            raise ValueError("Select physical radiant exposure, not absorbed energy.")
        if not physical_spectrum_confirmed or source.get("spectral_weighting", "unknown") not in (
                "physical", "unweighted", "unknown", None):
            raise ValueError("Confirm physical radiation without previous response weighting.")
        basis, profile, response_id = "physical", None, None
    elif isinstance(dose, ResponseResult) and dose.metadata["unit"] == "J/m^2":
        source = dose.metadata["source_metadata"]
        basis, profile, response_id = "effective", dose.metadata["profile_sha256"], dose.metadata["response_id"]
    else:
        raise ValueError("Choose physical or energy-weighted radiant exposure in J/m².")
    if model.excitation_nm is not None:
        wavelengths = source.get("wavelengths_nm", ())
        has_bands = source.get("band_edges_nm") is not None or source.get("bandwidths_nm") is not None
        if (has_bands or len(wavelengths) != 1 or
                not np.isclose(wavelengths[0], model.excitation_nm, atol=1e-8, rtol=0)):
            raise ValueError(f"This calibration requires monochromatic exposure at {model.excitation_nm:g} nm.")
    if model.basis != basis or (profile or "") != model.profile_sha256:
        raise ValueError("The exposure basis or response profile does not match the model calibration.")
    if reference_model and reference_model.excitation_nm != model.excitation_nm:
        raise ValueError("The calibration and RED reference must have the same excitation wavelength.")
    if reference_model and (reference_model.endpoint, reference_model.conditions, reference_model.basis,
                            reference_model.profile_sha256) != (
                            model.endpoint, model.conditions, model.basis, model.profile_sha256):
        raise ValueError("The RED reference must use the same endpoint, conditions and spectral exposure basis.")
    select_population(dose.observations, source["request"]["mode"], population=population, outlets=outlets)
    from .resources import MIB, memory_budget
    budget = memory_budget(manual_mib=memory_limit_mib)
    estimate = dose.batches.nbytes + dose.batches.shape[0]*dose.batches.shape[2]*8*4
    if estimate > budget.limit_mib*MIB:
        raise ValueError("Insufficient memory for the survival analysis and joint batch statistics.")
    raw = dose.batches
    if np.isinf(raw).any() or np.any(raw < 0):
        raise ValueError("The underlying radiant exposure contains invalid values.")
    missing = np.isnan(raw).any(axis=(0, 1))
    coverage = dose.observations.get("coverage")
    if missing.any() and (coverage is None or np.any(coverage[missing] != "undefined")):
        raise ValueError("Missing radiant exposure must be marked as undefined.")
    metadata = dict(schema=1, algorithm=ALGORITHM, biological_id=uuid4().hex, model=model.snapshot(),
                    model_sha256=model.digest(), reference_model=reference_model.snapshot() if reference_model else None,
                    reference_sha256=reference_model.digest() if reference_model else None,
                    source_metadata=deepcopy(source), response_metadata=deepcopy(dose.metadata) if response_id else None,
                    response_id=response_id, wavelengths_nm=source["wavelengths_nm"],
                    statistics_population=population, statistics_outlets=list(outlets),
                    assumptions="Calibration applies to each observation. Area and volume weighting presume "                    "uniform initial target density on the represented measure.",
                    uncertainty="Optical batch uncertainty only. Model and calibration uncertainty are separate.")
    return BiologicalResult(metadata, raw.copy(), {key: value.copy() for key, value in dose.observations.items()})
