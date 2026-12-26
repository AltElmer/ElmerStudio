"""Qt entry point for dose analysis on saved production results."""
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import QFileDialog

from ..core import dose_nodes as DN
from ..core.dose import UNITS, distribution_notice
from ..core.study_runner import StudyCancelled


class DoseWorkbench:
    def __init__(self, window):
        self.w = window

    def actions(self, node):
        actions = [("Compute Dose", "compute", "Evaluate exposure from existing results"),
                ("Optical Setup", "optical_physics", "Open the Ray Tracing study for the selected dataset"),
                ("Stop", "stop", "Keep the previous successful dose analysis"),
                ("Plot Dose", "dose_ddf", "Show the selected plot and inspect its saved data"),
                ("Spectral Response…", "spectral_response", "Convert saved band exposure with a versioned response profile"),
                ("Process Response…", "photochemical_response", "Evaluate saved optical dose with a calibrated survival or photochemical model"),
                ("Export Dose", "export", "Export dose observations, statistics or all raw optical batches")]
        if node.get("mode") == "lagrangian":
            actions.insert(1, ("Particle Setup", "streamline", "Open or create a Particle Tracing result"))
        return actions

    def unavailable(self, name, node):
        w = self.w
        if name == "Stop":
            return None if getattr(w.job, "dose_tag", None) == node.tag else "No dose analysis is running."
        if name == "Optical Setup":
            dataset = w.model.by_tag(node.get("optical_result"))
            if dataset is None or dataset.kind != "dset.optical" or w.model.by_tag(dataset.get("study")) is None:
                return "Select a Ray Tracing dataset to locate its optical study."
            return None
        if name == "Particle Setup":
            return "Wait for the current job." if w.busy() else None
        if not w.workdir:
            return "Open or create a project first."
        if name == "Compute Dose":
            if w.busy():
                return "Wait for the current job."
            try:
                DN.analysis_sources(w.model, w.workdir, node)
            except (ValueError, OSError, KeyError) as exc:
                return str(exc)
        elif not (DN.folder(w.workdir, node) / "dose.npz").is_file():
            return "Compute Dose first. Static volume and surface dose require only optical results."
        elif name in ("Spectral Response…", "Process Response…") and w.busy():
            return "Wait for the current job."
        return None

    def open_saved(self, node, view):
        if view == "dose-distribution":
            self.report(node, "Dose Statistics")
            return
        folder = DN.folder(self.w.workdir, node)
        if view == "response":
            from .spectral_response import ResponseResult, show_spectral_comparison

            response = ResponseResult.load(folder / "response.npz")
            dose = self.result(node)
            if response.metadata["source_dose"] != dose.identity():
                raise ValueError("The saved spectral response belongs to a different physical dose. "
                                 "Use its archived analysis or recompute weighting for the current dose.")
            show_spectral_comparison(self.w, node, dose, response)
        else:
            from .process_response import BiologicalResult, PhotochemicalResult, present_result

            loader = {"biological": BiologicalResult, "photochemical": PhotochemicalResult}[view]
            present_result(self.w, node, loader.load(folder / f"{view}.npz"))

    def defaults(self, node):
        """Pick only unambiguous saved inputs for newly created nodes."""
        w = self.w
        trajectories = [n for n in w.model.results.children if n.kind == "results.particles" and
                        (Path(w.workdir) / "particle_tracing" / n.tag / "trace.npz").is_file()]
        node.props["mode"] = "lagrangian" if trajectories else "volume"
        if len(trajectories) == 1:
            node.props["trajectories"] = trajectories[0].tag
        datasets = []
        for dataset in w.datasets():
            if dataset.kind != "dset.optical":
                continue
            node.props["optical_result"] = dataset.tag
            try:
                DN.optical_source(w.model, w.workdir, node)
            except (ValueError, OSError, KeyError):
                continue
            datasets.append(dataset.tag)
        node.props["optical_result"] = datasets[0] if len(datasets) == 1 else ""

    def action(self, name, node):
        try:
            if name == "Compute Dose":
                self.compute(node)
            elif name == "Optical Setup":
                dataset = self.w.model.by_tag(node.get("optical_result"))
                study = self.w.model.by_tag(dataset.get("study")) if dataset is not None else None
                if study is not None:
                    self.w.tree.select(study)
            elif name == "Particle Setup":
                particle = self.w.model.by_tag(node.get("trajectories"))
                if particle is None or particle.kind != "results.particles":
                    candidates = [n for n in self.w.model.results.children if n.kind == "results.particles"]
                    if len(candidates) > 1:
                        raise ValueError("Select a Particle Tracing node in Model Builder and compute it, then choose it here.")
                    particle = candidates[0] if candidates else self.w.create_node("results.particles", self.w.model.results)
                    self.w._push_undo()
                    node.props["trajectories"] = particle.tag
                self.w.tree.select(particle)
            elif name == "Stop":
                if getattr(self.w.job, "dose_tag", None) == node.tag:
                    self.w.stop_job()
            elif name == "Spectral Response…":
                from .spectral_response import open_response
                open_response(self, node)
            elif name == "Process Response…":
                from .process_response import open_process
                open_process(self, node)
            elif name == "Export Dose":
                filename, _ = QFileDialog.getSaveFileName(
                    self.w, "Export Dose", node.tag + ".npz", "NumPy archive (*.npz);;CSV and report (*.csv);;JSON report (*.json)")
                if filename:
                    result = DN.load_analysis(self.w.workdir, node)
                    result.export(filename, **self.options(node, result))
            elif name == "Plot Dose":
                choice = node.get("path_view") if node.get("mode") == "lagrangian" else node.get("field_view")
                if choice == "Dose Field":
                    if node.get("mode") == "volume" and node.get("profile"):
                        self.profile(node)
                    else:
                        self.field(node)
                elif choice == "Dose Paths":
                    self.paths(node)
                else:
                    self.report(node, choice)
        except (ValueError, OSError, KeyError, FloatingPointError) as exc:
            self.w.messages.add(f"{node.label}: {exc}", "error", node=node)
            self.w.dock_msg.show()
            self.w.dock_msg.raise_()

    def compute(self, node):
        w = self.w
        reason = self.unavailable("Compute Dose", node)
        if reason:
            raise ValueError(reason)
        original, workdir = w.model, w.workdir
        model = w._snapshot()
        snapshot = model.by_tag(node.tag)
        folder = DN.folder(workdir, node)
        staged = folder / (uuid4().hex + ".part")

        class Cancellation(Event):
            def stop(self):
                self.set()

        token = Cancellation()

        def job(emit):
            try:
                result = DN.compute_analysis(model, workdir, snapshot, cancel=token,
                                             progress=lambda n, total: emit("progress", (n/total, f"{n}/{total} paths")))
                folder.mkdir(parents=True, exist_ok=True)
                result.save(staged)
                if token.is_set():
                    raise InterruptedError
                return result
            except InterruptedError as exc:
                staged.unlink(missing_ok=True)
                raise StudyCancelled() from exc

        def done(result):
            try:
                if token.is_set():
                    w.messages.add(f"{node.label}: stopped before publication.", "warning", node=node)
                    return
                if w.model is not original or w.model.by_tag(node.tag) is not node:
                    return
                # Project persistence recognizes solution directories by the marker.
                (folder / "meta.json").write_text('{"kind":"optical_dose","schema":1}', encoding="utf-8")
                staged.replace(folder / "dose.npz")
            finally:
                staged.unlink(missing_ok=True)
            w.dirty = True
            w._update_title()
            w.tree.refresh(select=node)
            w.messages.add(f"{node.label}: computed {result.batches.shape[-1]} observations using "
                           f"optical result {result.metadata['optical_identity']}.", node=node)
            if "coverage" in result.observations:
                incomplete = np.count_nonzero(result.observations["coverage"] != "complete")
                if incomplete:
                    w.messages.add(f"{incomplete} trajectories have incomplete optical coverage. "
                                   "Dose statistics exclude those observations.", "warning", node=node)
                    w.dock_msg.show()
            try:
                self.report(node, "Dose Statistics", result)
            except ValueError as exc:
                self.w.messages.add(f"Saved dose result. Report settings need attention: {exc}", "warning", node=node)
                self.w.dock_msg.show()

        def progress(_kind, payload):
            fraction, text = payload
            w.pbar.setRange(0, 100)
            w.pbar.setValue(round(100*fraction))
            w.statusBar().showMessage(text)

        w.messages.add(f"{node.label}: integrating stored results.", node=node)
        w._start_job(job, "Optical Dose Analysis", done, progress, node=node)
        w.job.runner = token
        # The completion callback also clears staged output if Stop arrives
        # after the worker has finished but before Qt dispatches the result.
        w.job.keep_cancelled_result = True
        w.job.postprocessing_job = True
        w.job.dose_tag = node.tag

    def options(self, node, result):
        band = str(node.get("band")).strip().lower()
        limits = str(node.get("limits") or "").split()
        if limits and len(limits) != 2:
            raise ValueError("Enter both histogram limits or leave the field empty.")
        lagrangian = result.metadata["request"]["mode"] == "lagrangian"
        return dict(band=None if band in ("", "all") else int(band)-1,
                    population=node.get("population") if lagrangian else "all",
                    outlets=tuple(map(int, str(node.get("outlets") or "").split())),
                    bins=node.get("bins"), limits=tuple(map(float, limits)) if limits else None,
                    percentiles=tuple(map(float, str(node.get("percentiles")).split())),
                    threshold=float(node.get("threshold")) if str(node.get("threshold") or "").strip() else None,
                    unit=node.get("unit") if result.quantity[1] != "J/m^3" else "J/m^3")

    def report(self, node, action, result=None):
        result = result or DN.load_analysis(self.w.workdir, node)
        options = self.options(node, result)
        stats = result.statistics(**options)
        notice = distribution_notice(stats)
        unit = stats["unit"]
        rows = [["Quantity", stats["quantity"]], ["Units", unit], ["Dose result", result.metadata["result_id"]],
                ["Optical run/case", result.metadata["optical_identity"]],
                ["Calculation wavelengths (nm)", ", ".join(map(str, result.metadata["wavelengths_nm"]))],
                ["Statistics band", stats["band"] + 1 if stats["band"] is not None else "All"],
                ["Stored analysis mode", result.metadata["request"]["mode"]],
                ["Spatial representation", result.metadata["request"]["representation"]],
                ["Selected optical IDs", result.metadata["request"]["entities"] or "Default population"],
                ["Normalization", stats["population"]], ["Weighting", stats["weights"]],
                ["Population weight", stats["population_weight"]], ["Denominator weight", stats["denominator_weight"]],
                ["Irradiation time (s)", result.metadata["request"]["duration_s"]
                 if result.metadata["request"]["mode"] != "lagrangian" else "Physical trajectory time"],
                ["Uncertainty", result.metadata["uncertainty"]]]
        rows += [[key.replace("_", " ").capitalize(), stats[key]] for key in (
            "minimum", "maximum", "mean", "median", "std", "cv", "mean_optical_se", "threshold",
            "fraction_below", "fraction_at_or_above", "underflow_weight", "overflow_weight")]
        rows += list(stats["percentiles"].items()) + list(stats["populations"].items())
        if notice:
            rows.insert(0, ["Population status", notice])
        for outlet, summary in result.outlet_statistics(**options).items():
            rows.append([f"Outlet {outlet} · conditional mean ({unit})", summary["mean"]])
            rows.append([f"Outlet {outlet} · evaluable / recovered weight",
                         f"{summary['population_weight']:g} / {summary['denominator_weight']:g}"])
        rows += [[k.replace("_", " ").capitalize(), v] for k, v in result.metadata["source"].items() if v is not None]
        self.w.table.show_table(node.label + " · Dose Analysis", ["Quantity", "Value"],
                                [[k, "Unavailable" if v is None else v] for k, v in rows], compact=True)
        self.w.dock_table.show()
        self.w.dock_table.raise_()
        fig = self.w.plot1d.fig
        fig.clear()
        label = f"{stats['quantity']} ({unit})"
        if action == "Dose Spectrum":
            ax = fig.subplots()
            means = [result.statistics(**dict(options, band=i))["mean"] for i in range(result.batches.shape[1])]
            centres = result.metadata["wavelengths_nm"]
            ax.scatter(centres, [np.nan if x is None else x for x in means])
            ax.set(xlabel="Calculation wavelength (nm)", ylabel=f"Weighted mean per band ({unit})")
        elif action == "Dose vs. Residence":
            ax = fig.subplots()
            values, _ = result.values(options["band"])
            o = result.observations
            complete = o["coverage"] == "complete"
            ax.scatter(o["residence_s"][complete], values[complete]*UNITS[unit], label="Complete exposure")
            lower = o["coverage"] == "lower_bound"
            ax.scatter(o["residence_s"][lower], values[lower]*UNITS[unit], marker="^", label="Lower bound")
            ax.set(xlabel="Tracked time (s)", ylabel=label)
            ax.legend()
        else:
            from .distribution_plot import show_distributions
            show_distributions(self.w.plot1d, [("", stats)], title=f"{node.label} · {stats['population']} normalization")
        if action in ("Dose Spectrum", "Dose vs. Residence"):
            fig.subplots_adjust(left=.16, right=.96, bottom=.17, top=.84)
        self.w.plot1d.draw()
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(1)

    def field(self, node):
        from .dose_field import show_field

        result = self.result(node)
        return show_field(self.w, node, result, self.options(node, result))

    def result(self, node):
        return DN.load_analysis(self.w.workdir, node)

    def profile(self, node):
        from .optical_line_profile import OpticalLineProfile

        baseline = self.result(node)
        unit = self.options(node, baseline)["unit"]
        grid = baseline.metadata.get("evaluation_grid")
        if grid:
            lo = np.asarray(grid["origin"])
            hi = lo + np.asarray(grid["shape"])*grid["spacing"]
        else:
            points = DN.load_source_optical(self.w.model, self.w.workdir, baseline).mesh.points
            lo, hi = points.min(axis=0), points.max(axis=0)

        def sample(result, points, band):
            fields = ("wavelengths_nm", "band_edges_nm", "bandwidths_nm")
            if result.quantity != baseline.quantity or any(result.metadata[k] != baseline.metadata[k] for k in fields):
                raise ValueError("Compare the same dose quantity and spectral representation.")
            mesh = None
            if result.metadata.get("evaluation_grid") is None:
                mesh = DN.load_source_optical(self.w.model, self.w.workdir, result).mesh
            values, se = result.sample_volume(points, band, mesh=mesh)
            return values*UNITS[unit], se*UNITS[unit]

        candidates = [n for n in self.w.model.results.children if n.kind == "results.dose" and
                      n.get("mode") == "volume" and (DN.folder(self.w.workdir, n) / "dose.npz").is_file()]
        dialog = OpticalLineProfile(self, node, sample=sample, bounds=(lo, hi), comparisons=candidates,
                                    quantity=f"{baseline.quantity[0]} ({unit})",
                                    value_columns=(f"dose ({unit})", f"optical batch SE ({unit})"),
                                    identity_column="dose_id")
        dialog.exec()

    def paths(self, node):
        import pyvista as pv

        from ..core.dose import load_saved_trajectories
        from .graphics import Scene

        result = DN.load_analysis(self.w.workdir, node)
        source = result.metadata["source"]
        tag = source.get("trajectory_node")
        if not tag:
            raise ValueError("This dose result has no saved trajectories.")
        path = Path(self.w.workdir) / "particle_tracing" / DN._tag(tag) / "trace.npz"
        trace, digest = load_saved_trajectories(path)
        if digest != source["trajectory_sha256"]:
            raise ValueError("The exact saved trajectories were replaced. Dose observations remain exportable.")
        options = self.options(node, result)
        values, _ = result.values(options["band"])
        values *= UNITS[options["unit"]]
        complete = result.observations["coverage"] == "complete"
        band = str(node.get("path_population") or "all")
        threshold = options["threshold"]
        if band != "all" and threshold is None:
            raise ValueError("Enter a threshold to show low- or high-dose trajectories.")
        if band == "low":
            complete &= values < threshold
        if band == "high":
            complete &= values >= threshold
        index = np.flatnonzero(complete)
        index = [i for i in index if len(trace.trajectories[i].position) >= 2]
        if not index:
            raise ValueError("No complete line trajectories in this dose selection.")
        points, lines, dose = [], [], []
        offset = 0
        for i in index:
            p = trace.trajectories[i].position
            points.append(p)
            lines.extend((len(p), *range(offset, offset+len(p))))
            dose.extend([values[i]]*len(p))
            offset += len(p)
        field = pv.PolyData(np.vstack(points), lines=np.asarray(lines))
        label = f"Final exposure ({options['unit']})"
        values = np.asarray(dose)
        field.point_data[label] = values
        scene = Scene()
        self.w.rayoptics._colour(scene, node, field, label, values, line_width=3)
        scene.title = f"{node.label} · {len(points)} trajectories with complete exposure"
        self.w.rayoptics._show(scene)
