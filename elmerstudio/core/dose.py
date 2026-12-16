"""Quantitative optical dose on saved trajectories and direct-scored optical fields."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from threading import Event
import uuid

import numpy as np

from .optical_fields import chord_weights

UNITS = {"J/m^2": 1., "J/cm^2": 1e-4, "mJ/cm^2": .1, "J/m^3": 1.}
QUANTITIES = {
    "fluence": ("Radiant exposure", "J/m^2"),
    "absorbed_volume": ("Absorbed volumetric energy density", "J/m^3"),
    "incident": ("Incident surface radiant exposure (both sides)", "J/m^2"),
    "absorbed_surface": ("Absorbed surface energy per area (both sides)", "J/m^2"),
}
PERCENTILES = (1, 5, 10, 50, 90, 95, 99)


def weighted_distribution(values, weights, denominator, *, bins=20, limits=None,
                          percentiles=PERCENTILES, threshold=None):
    """Histogram and exact lower-tail ECDF of a selected population.

    The denominator can include out-of-population weight. Display limits only
    clip the histogram and never change the moments, ECDF or threshold fractions.
    """
    v, w = np.asarray(values, float), np.asarray(weights, float)
    if (v.ndim != 1 or w.shape != v.shape or not np.isfinite(v).all() or np.any(v < 0)
            or not np.isfinite(w).all() or np.any(w < 0)):
        raise ValueError("Dose and sample weights must be finite, nonnegative vectors.")
    if not isinstance(bins, int) or not 1 <= bins <= 10000:
        raise ValueError("Use 1–10,000 dose histogram bins.")
    q = np.asarray(percentiles, float)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any((q < 0) | (q > 100)):
        raise ValueError("Dose percentiles must be between 0 and 100.")
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise ValueError("A dose threshold must be finite and nonnegative.")
    mask = w > 0
    v, w = v[mask], w[mask]
    total = float(w.sum())
    if not math.isfinite(denominator) or denominator < 0 or total > denominator * (1 + 1e-12):
        raise ValueError("Invalid distribution normalization weight.")
    report = dict(population_weight=total, denominator_weight=denominator, bin_edges=[], bin_weight=[],
                  frequency=[], pdf=[], histogram_cdf=[], ecdf_dose=[], ecdf=[], underflow_weight=0.,
                  overflow_weight=0., minimum=None, maximum=None, mean=None, median=None, std=None, cv=None,
                  percentiles={}, fraction_below=None, fraction_at_or_above=None)
    if not total:
        return report
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    unique, starts = np.unique(v, return_index=True)
    cumulative = np.cumsum(np.add.reduceat(w, starts))
    cumulative[-1] = total

    def quantile(p):
        return float(unique[min(np.searchsorted(cumulative, p * total / 100), len(unique)-1)])

    if limits is None:
        lo, hi = float(v[0]), float(v[-1])
        # Resolve a nearly degenerate interval without machine-width density bins.
        span = max(hi * 1e-9, 1e-15)
        if hi-lo < span:
            lo, hi = max(0., lo-span/2), hi+span/2
    else:
        lo, hi = map(float, limits)
        if not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= lo < hi:
            raise ValueError("Histogram limits must be finite, nonnegative and increasing.")
    edges = np.unique(np.linspace(lo, hi, bins+1))
    in_range = (v >= lo) & (v <= hi)
    indices = np.minimum(np.searchsorted(edges, v[in_range], side="right") - 1, len(edges)-2)
    hist = np.bincount(indices, weights=w[in_range], minlength=len(edges)-1)
    under, over = float(w[v < lo].sum()), float(w[v > hi].sum())
    freq = hist / denominator
    with np.errstate(over="ignore", divide="ignore"):
        pdf = freq / np.diff(edges)
    if not np.isfinite(pdf).all():
        raise ValueError("Histogram bins are too narrow for a finite density. Increase their width.")
    mean = float(np.dot(v, w/total))
    scale = float(v[-1])
    std = float(np.sqrt(np.dot(((v-mean)/scale)**2, w/total))*scale) if scale else 0.
    report.update(minimum=float(v[0]), maximum=scale, mean=mean, median=quantile(50), std=std,
                  cv=std/mean if mean else None, percentiles={f"D{p:g}": quantile(p) for p in q},
                  bin_edges=edges.tolist(), bin_weight=hist.tolist(), frequency=freq.tolist(), pdf=pdf.tolist(),
                  underflow_weight=under, overflow_weight=over,
                  histogram_cdf=((under+np.cumsum(hist))/denominator).tolist(),
                  ecdf_dose=unique.tolist(), ecdf=(cumulative/denominator).tolist())
    if threshold is not None:
        report.update(fraction_below=float(w[v < threshold].sum()/denominator),
                      fraction_at_or_above=float(w[v >= threshold].sum()/denominator))
    return report


def select_population(o, mode, *, population="all", outlets=()):
    """Return selected observations, distribution denominator, and recovery evidence."""
    if population not in ("all", "recovered", "outlet"):
        raise ValueError("Choose all released, recovered, or selected outlets.")
    w = o["weight"]
    selected = np.ones(len(w), bool)
    denom = float(w.sum())
    populations = {"represented_weight": denom}
    if mode == "lagrangian":
        all_recovered = o["termination"] == "outlet"
        recovered = all_recovered
        covered = o["coverage"] == "complete"
        selected = recovered & covered
        if population == "outlet":
            if not outlets:
                raise ValueError("Select at least one outlet ID for conditional statistics.")
            recovered = recovered & np.isin(o["outlet"], outlets)
            selected &= recovered
        recovered_weight = float(w[all_recovered].sum())
        populations.update(released_count=len(w), recovered_count=int(all_recovered.sum()),
                           complete_exposure_count=int(covered.sum()), incomplete_exposure_count=int((~covered).sum()),
                           selected_recovered_count=int(recovered.sum()), excluded_count=int((~selected).sum()),
                           released_weight=denom, recovered_weight=recovered_weight,
                           outlet_recovery_fraction=recovered_weight/denom if denom else None,
                           complete_exposure_weight=float(w[covered].sum()),
                           selected_recovered_weight=float(w[recovered].sum()),
                           by_termination={k: float(w[o["termination"] == k].sum()) for k in np.unique(o["termination"])},
                           by_coverage={k: float(w[o["coverage"] == k].sum()) for k in np.unique(o["coverage"])})
        if population != "all":
            denom = float(w[recovered].sum())
    return selected, denom, populations


def distribution_notice(stats):
    """Explain a deliberately empty population or density range."""
    p = stats["populations"]
    if not stats["population_weight"]:
        if "released_count" not in p:
            return "No observations with positive weight."
        if not p["recovered_count"]:
            return "No particles reached an outlet. Inspect particle termination and outlet assignments."
        if not p["selected_recovered_count"]:
            return "No particles reached the selected outlets. Check the selected outlet IDs."
        if p["excluded_count"] == p["released_count"]:
            return "No recovered particles in this selection have complete optical coverage. Inspect the paths and optical domain."
        return "No complete, recovered observations with positive weight. Inspect the release weights."
    if stats["bin_weight"] and not any(stats["bin_weight"]):
        return "All eligible observations are outside the histogram limits. Clear or expand the limits."
    return ""


def summarize_batches(samples, o, mode, *, population="all", outlets=(), bins=20, limits=None,
                      percentiles=PERCENTILES, threshold=None, factor=1.):
    """Common dose statistics and shared-batch mean uncertainty."""
    selected, denom, populations = select_population(o, mode, population=population, outlets=outlets)
    w = o["weight"]
    sample = samples[:, selected] * factor
    average = sample.mean(axis=0)
    out = weighted_distribution(average, w[selected], denom, bins=bins, limits=limits,
                                percentiles=percentiles, threshold=threshold)
    weight = out["population_weight"]
    aggregate = sample @ (w[selected]/weight) if weight > 0 else None
    out["mean_optical_se"] = (float(aggregate.std(ddof=1)/math.sqrt(len(aggregate)))
                               if aggregate is not None and len(aggregate) > 1 else None)
    return out, populations


@dataclass(frozen=True)
class DoseRequest:
    mode: str = "lagrangian"
    quantity: str = "fluence"
    duration_s: float = 1.
    representation: str = "cells"
    entities: tuple[int, ...] = ()


@dataclass
class DoseResult:
    metadata: dict
    batches: np.ndarray  # [independent optical batch, spectral band, observation]
    observations: dict[str, np.ndarray]

    @property
    def wavelengths_nm(self):
        return np.asarray(self.metadata["wavelengths_nm"])

    def identity(self):
        return self.metadata["result_id"]

    def samples(self, band=None):
        if band is None:
            return self.batches.sum(axis=1)
        if not 0 <= band < self.batches.shape[1]:
            raise ValueError("Choose a band index present in this optical case.")
        return self.batches[:, band]

    @property
    def quantity(self):
        return QUANTITIES[self.metadata["request"]["quantity"]]

    def values(self, band=None):
        samples = self.samples(band)
        return samples.mean(axis=0), (samples.std(axis=0, ddof=1)/math.sqrt(len(samples))
                                      if len(samples) > 1 else np.full(samples.shape[1], np.nan))

    def sample_volume(self, points, band=None, *, mesh=None):
        """Sample direct volume averages in metres. Outside/unselected points are undefined."""
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Volume samples require finite N × 3 coordinates in metres.")
        if self.metadata["request"]["mode"] != "volume":
            raise ValueError("Select a static volume dose result.")
        description = self.metadata.get("evaluation_grid")
        if description is not None:
            origin, pitch, shape = (np.asarray(description[k]) for k in ("origin", "spacing", "shape"))
            xyz = (points-origin) / pitch
            present = np.all((xyz >= 0) & (xyz <= shape), axis=1)
            ijk = np.minimum(xyz[present].astype(int), shape - 1)
            ids = np.full(len(points), -1)
            ids[present] = np.ravel_multi_index(ijk.T, tuple(shape))
        else:
            if mesh is None:
                raise ValueError("The exact source optical mesh is required for tetrahedral volume sampling.")
            ids = mesh.locate(points)
        available = self.observations["index"]
        indices = np.searchsorted(available, ids)
        found = indices < len(available)
        found[found] = available[indices[found]] == ids[found]
        mean, se = self.values(band)
        values = np.full(len(points), np.nan)
        errors = values.copy()
        values[found], errors[found] = mean[indices[found]], se[indices[found]]
        return values, errors

    def statistics(self, band=None, *, population="all", outlets=(), bins=20, limits=None,
                   percentiles=PERCENTILES, threshold=None, unit=None):
        name, si = self.quantity
        unit = unit or si
        if unit not in (("J/m^3",) if si == "J/m^3" else ("J/m^2", "J/cm^2", "mJ/cm^2")):
            raise ValueError(f"{name} must use units compatible with {si}.")
        factor = UNITS[unit]
        out, populations = summarize_batches(self.samples(band), self.observations, self.metadata["request"]["mode"],
                                              population=population, outlets=outlets, bins=bins, limits=limits,
                                              percentiles=percentiles, threshold=threshold, factor=factor)
        out.update(quantity=name, unit=unit, density_unit=f"1/({unit})", threshold=threshold,
                   band=band, population=population, weights=self.metadata["weighting"], populations=populations)
        return out

    def outlet_statistics(self, **options):
        """Small conditional summaries retaining unevaluable outlet weight."""
        o = self.observations
        if "outlet" not in o:
            return {}
        summaries = {}
        for outlet in np.unique(o["outlet"][o["termination"] == "outlet"]):
            row = self.statistics(**dict(options, population="outlet", outlets=(int(outlet),)))
            summaries[str(outlet)] = {k: row[k] for k in ("population_weight", "denominator_weight", "mean",
                                                         "mean_optical_se", "percentiles", "fraction_below",
                                                         "fraction_at_or_above")}
        return summaries

    def save(self, filename):
        path = Path(filename)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
        try:
            with temporary.open("wb") as output:
                np.savez_compressed(output, metadata=np.array(json.dumps(self.metadata, allow_nan=False)),
                                    batches=self.batches, **self.observations)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, filename, *, algorithm="stationary-optical-dose/1"):
        with np.load(filename, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if metadata.get("schema") != 1 or metadata.get("algorithm") != algorithm:
                raise ValueError("Unsupported dose or response data format.")
            batches = archive["batches"]
            observations = {key: archive[key] for key in archive.files if key not in ("batches", "metadata")}
        if (batches.ndim != 3 or not all(batches.shape)
                or batches.shape[1] != len(metadata["wavelengths_nm"]) or "weight" not in observations
                or any(a.shape != (batches.shape[2],) for a in observations.values())):
            raise ValueError("Stored dose batches and observation metadata are inconsistent.")
        return cls(metadata, batches, observations)

    def export(self, filename, **statistics):
        """NPZ keeps all batches/bands in SI. JSON and CSV use the selected display unit."""
        path = Path(filename)
        if path.suffix.lower() == ".npz":
            self.save(path)
            return
        if path.suffix.lower() not in (".json", ".csv"):
            raise ValueError("Use a .npz, .csv or .json filename.")
        report = self.statistics(**statistics)
        report_file = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
        report_file.write_text(json.dumps({"analysis": self.metadata, "statistics": report,
                                           "outlet_statistics": self.outlet_statistics(**statistics)},
                                          indent=2, allow_nan=False), encoding="utf-8")
        if path.suffix.lower() == ".csv":
            means, errors = self.values(report["band"])
            spectra = self.batches.mean(axis=0)
            factor = UNITS[report["unit"]]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([*self.observations, "value", "optical_batch_se",
                                 *(f"band_{i+1}_{w:g}_nm" for i, w in enumerate(self.metadata["wavelengths_nm"]))])
                for i in range(len(means)):
                    writer.writerow([*(v[i] for v in self.observations.values()),
                                     means[i]*factor if np.isfinite(means[i]) else "",
                                     errors[i]*factor if np.isfinite(errors[i]) else "",
                                     *(v*factor if np.isfinite(v) else "" for v in spectra[:, i])])


def analyse(optical, request: DoseRequest, *, trajectories=None, sources=None, cancel=None, progress=None,
            memory_limit_mib=None):
    """Derive direct SI optical dose; an Event can cancel without publishing a result."""
    from dataclasses import asdict
    from .resources import memory_budget

    optical.require_resolved()
    cancel = cancel if cancel is not None else Event()
    if cancel.is_set():
        raise InterruptedError("Dose analysis cancelled.")
    mesh = optical.mesh
    if request.mode == "lagrangian":
        if request.quantity != "fluence" or trajectories is None:
            raise ValueError("Lagrangian dose requires saved trajectories and optical fluence.")
        particles = trajectories.trajectories
        if not particles:
            raise ValueError("The particle result contains no trajectories.")
        raw = optical.scores[..., 0]
        count = len(particles)
        weighting = trajectories.metadata.get("release", {}).get("weight_interpretation", "stored statistical weights")
    elif request.mode in ("volume", "surface"):
        if not math.isfinite(request.duration_s) or request.duration_s < 0:
            raise ValueError("Irradiation duration must be finite and nonnegative.")
        if request.mode == "surface":
            columns = {"incident": 0, "absorbed_surface": 1}
            if request.quantity not in columns or not request.entities:
                raise ValueError("Select surface boundary IDs and an incident or absorbed surface quantity.")
            labels, measure = mesh.face_labels, mesh.face_areas
            raw = optical.surfaces[..., columns[request.quantity]]
            weighting = "face area (m^2)"
        else:
            columns = {"fluence": 0, "absorbed_volume": 1}
            if request.quantity not in columns or request.representation not in ("cells", "voxels"):
                raise ValueError("Choose a volume quantity and cell or voxel scoring.")
            column = columns[request.quantity]
            labels, measure = mesh.domains, mesh.volumes
            raw = optical.scores[..., column]
            weighting = "tetrahedral cell volume (m^3)"
            if request.representation == "voxels":
                if request.entities:
                    raise ValueError("Use tetrahedral cells for domain selection. Voxels have no material occupancy data.")
                grid = optical.metadata["case"].get("evaluation_grid")
                if not grid or optical.grid_scores is None:
                    raise ValueError("The optical result has no independent measurement grid.")
                raw = optical.grid_scores[..., column]
                labels = np.zeros(raw.shape[-1], dtype=int)
                measure = np.full(len(labels), math.prod(grid["spacing"]))
                weighting = "full measurement voxel volume (m^3)"
        if request.entities and not set(request.entities).issubset(set(map(int, labels)) - {-1}):
            raise ValueError("A selected domain or boundary is absent from the optical mesh.")
        ids = np.flatnonzero(np.isin(labels, request.entities)) if request.entities else np.arange(len(labels))
        count = len(ids)
    else:
        raise ValueError("Unknown optical dose mode.")
    if not count:
        raise ValueError("The selected population is empty.")
    budget = memory_budget(manual_mib=memory_limit_mib)
    # Include one working copy for the integrated report or archive operation.
    size = 2 * math.prod(raw.shape[:2]) * count * 8
    if size > budget.limit_mib * 2**20:
        raise ValueError(f"Dose batches require about {size/2**20:.1f} MiB with {budget.limit_mib} MiB available.")
    if request.mode == "lagrangian":
        batches, observations = _particle_dose(mesh, raw, particles, cancel, progress)
    else:
        batches = raw[..., ids] * (request.duration_s / measure[ids])
        observations = dict(index=ids, entity=labels[ids], weight=measure[ids])
        if request.mode == "surface":
            centres = mesh.points[mesh.faces[ids]].mean(axis=1)
        elif request.representation == "cells":
            centres = mesh.centers[ids]
        else:
            ijk = np.array(np.unravel_index(ids, grid["shape"])).T
            centres = np.asarray(grid["origin"]) + (ijk+.5)*np.asarray(grid["spacing"])
        observations.update(zip(("x_m", "y_m", "z_m"), centres.T))
    if cancel.is_set():
        raise InterruptedError("Dose analysis cancelled.")
    if np.any(np.isinf(batches)) or np.any(batches < 0) or (
            request.mode != "lagrangian" and not np.isfinite(batches).all()):
        raise ValueError("Dose accumulation exceeded its numerical range or produced negative values.")
    case = optical.metadata["case"]
    metadata = dict(schema=1, algorithm="stationary-optical-dose/1", result_id=uuid.uuid4().hex,
                    request=asdict(request), source=sources or {}, optical_identity=optical.identity(),
                    optical_run=optical.metadata.get("run_id"), optical_case=optical.metadata.get("case_index"),
                    case_sha256=optical.metadata.get("case_sha256"), kernel_sha256=optical.metadata.get("kernel_sha256"),
                    spectral_weighting=case.get("metadata", {}).get("spectral_weighting", "unknown"),
                    wavelengths_nm=optical.wavelengths_nm.tolist(), band_edges_nm=case.get("metadata", {}).get("spectral_edges_nm"),
                    bandwidths_nm=case.get("bandwidths_nm"), weighting=weighting,
                    axes=["optical_batch", "integrated_band", "observation"], unit=QUANTITIES[request.quantity][1],
                    evaluation_grid=case.get("evaluation_grid") if request.representation == "voxels" else None,
                    uncertainty="Optical batch standard error with joint spatial and spectral contributions. "
                                "Excludes particle sampling, trajectory, CFD, and optical discretization errors.")
    return DoseResult(metadata, batches, observations)


def _particle_dose(mesh, raw, particles, cancel, progress):
    weights = np.array([p.statistical_weight for p in particles], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or not 0 < weights.sum() < np.inf:
        raise ValueError("Saved particle weights must be finite, nonnegative and have a positive total.")
    if len({p.particle_id for p in particles}) != len(particles):
        raise ValueError("Saved trajectories must have unique particle identifiers.")
    batches = np.full((*raw.shape[:2], len(particles)), np.nan)
    coverage, seconds = [], []
    for i, p in enumerate(particles):
        if cancel.is_set():
            raise InterruptedError("Dose analysis cancelled.")
        times, points = p.time, p.position
        with np.errstate(over="ignore"):
            dt = np.diff(times)
        if (points.shape != (len(times), 3) or not len(times) or times.ndim != 1 or not np.isfinite(times).all()
                or not np.isfinite(points).all() or not np.isfinite(dt).all() or np.any(dt < 0)):
            raise ValueError(f"Particle {p.particle_id} has an invalid trajectory.")
        cell_seconds = {}
        complete = True
        for j, duration in enumerate(dt):
            if j % 256 == 0 and cancel.is_set():
                raise InterruptedError("Dose analysis cancelled.")
            if not duration:
                continue
            try:
                cells = chord_weights(mesh, points[j], points[j+1], duration, partial=True)
            except ValueError as exc:
                raise ValueError(f"Particle {p.particle_id}, segment {j+1}: {exc}") from exc
            complete &= math.isclose(sum(cells.values()), duration, rel_tol=1e-12)
            for cell, value in cells.items():
                cell_seconds[cell] = cell_seconds.get(cell, 0.) + value
        known = sum(cell_seconds.values())
        seconds.append(known)
        if complete or known > 0:
            batches[..., i] = 0
            # Keep the same batch on every sampled cell and band.
            for cell, time in cell_seconds.items():
                batches[..., i] += raw[..., cell] * (time / mesh.volumes[cell])
        coverage.append("complete" if complete else "lower_bound" if known > 0 else "undefined")
        if progress is not None:
            progress(i+1, len(particles))
    observations = dict(particle_id=[p.particle_id for p in particles], weight=weights,
                        termination=[p.status for p in particles], outlet=[p.boundary if p.boundary is not None else -1
                                                                          for p in particles],
                        residence_s=[p.residence_time for p in particles], path_length_m=[p.path_length[-1] for p in particles],
                        coverage=coverage, covered_s=seconds)
    return batches, {k: np.asarray(v) for k, v in observations.items()}


def load_saved_trajectories(filename):
    """Load and fingerprint the same bytes, without modifying the saved trajectory archive."""
    from .particles import TraceResult

    with Path(filename).open("rb") as source:
        sha = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            sha.update(chunk)
        digest = sha.hexdigest()
        source.seek(0)
        result = TraceResult.load(source)
    return result, digest
