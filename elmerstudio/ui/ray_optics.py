"""Ray Tracing study results: optical plots (field / voxel / surface / rays), the Optical Report and exports."""
from __future__ import annotations

import json

import numpy as np
from PySide6.QtWidgets import QFileDialog, QLabel

from . import icons
from ..core import ray_optics as RO
from ..core.results import colormap
from .graphics import Scene
from .optical_volume import FIELDS, colour_limits, plot_voxels


class RayOpticsResults:
    def __init__(self, window):
        self.w = window

    # ------------------------------------------------------------------ helpers
    def study_of(self, node):
        ds = self.w.model.by_tag(node.get("data")) if node.kind.startswith("raytrace.") else node
        study = RO.dataset_study(self.w.model, ds) if ds is not None and ds.kind == "dset.optical" else None
        if study is None:
            raise ValueError(f"{node.label}: choose a Ray Tracing dataset.")
        return study

    def result(self, node):
        ds = self.w.model.by_tag(node.get("data")) if node.kind.startswith("raytrace.") else node
        self.study_of(node)
        return RO.resolve_dataset(self.w.model, self.w.workdir, ds)[0]

    @staticmethod
    def _band(node, result):
        text = str(node.get("band") or "all").strip().lower()
        if text in ("", "all"):
            return None
        i = int(text) - 1
        if not 0 <= i < len(result.wavelengths_nm):
            raise ValueError(f"Band must be 'all' or 1..{len(result.wavelengths_nm)}.")
        return i

    def _status(self, result):
        if result.metadata.get("cancelled"):
            return "PARTIAL — stopped by the user"
        if result.metadata.get("case", {}).get("metadata", {}).get("preview"):
            return "PREVIEW — not converged"
        balance = result.energy_balance()
        if balance["numerically_lost_W"] + balance["event_limited_W"] > 1e-8 * balance["emitted_W"]:
            return "UNRESOLVED POWER — inspect the report"
        settings = result.metadata['case']['settings']
        bands = "illuminated band" if not all(result.metadata.get("active_bands", [True])) else "band"
        return f"{settings['packets']} rays per {bands} in {len(result.scores)} batches"

    def _show(self, scene):
        self.w.particles.stop_animation()
        self.w.current_plot = None
        self.w.active_sel = None
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(0)
        self.w.graphics.show_scene(scene)

    def _colour(self, scene, node, data, name, values, *, clim=None, legend=True, **style):
        clim = clim or colour_limits(node, values, name)
        log = bool(node.get("log"))
        if log and np.any(values <= 0):
            values = np.where(values > 0, values, np.nan)
            # Work on a display dataset only.
            if name in data.cell_data:
                data.cell_data[name] = values
            else:
                data.point_data[name] = values
        cmap = node.get("cmap") or "viridis"
        scene.items.append((data, dict(scalars=name, cmap=cmap, clim=clim, log_scale=log, nan_opacity=0.0, **style)))
        if legend:
            scene.legends.append(dict(cmap=colormap(cmap), clim=clim, title=name, log=log))

    def _slice_origin(self, node, lo, hi):
        axis = "xyz".index(node.get("slice_axis"))
        fraction = float(node.get("slice_fraction"))
        if not 0 < fraction < 1:
            raise ValueError("Slice position must lie strictly between 0 and 1.")
        origin = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
        origin[axis] = lo[axis] + fraction * (hi[axis] - lo[axis])
        return origin

    # ------------------------------------------------------------------ actions
    def actions(self, node):
        if node.kind == "raytrace.plot":
            return [("Plot", icons.node_icon(node, "optical_field"), "Plot the optical result"),
                    ("Export", "export", "Export optical data, including NPZ or NPY for voxel views")]
        if node.kind == "raytrace.report":
            return [("Evaluate", "derived_values", "Energy balance and detectors, path sort, or sweep table"),
                    ("Export", "export", "Write the report as CSV")]
        if node.kind == "dset.optical":
            return [("Optical Report", "derived_values", "Energy balance and detectors of this result"),
                    ("Line Profile", "plot", "Sample fluence along a line and compare another dataset")]
        return []

    def study_actions(self):
        return [("Compute", "compute", "Trace the rays of this study"),
                ("Preview", "streamline", "Quick low-ray-count trace (not converged)"),
                ("Estimate Resources", "mesh_stats", "Rays, memory and optical mesh size without tracing"),
                ("Inspect Setup", "geometry", "Draw source directions and the independent measurement box")]

    def unavailable(self, node):
        dataset = node if node.kind == "dset.optical" else self.w.model.by_tag(node.get("data"))
        if dataset is None or dataset.kind != "dset.optical":
            return "Select a Ray Tracing dataset from the Data section."
        try:
            RO.dataset_location(self.w.model, self.w.workdir, dataset)
        except (ValueError, OSError, KeyError) as exc:
            return str(exc)
        return None

    def action(self, name, node):
        try:
            if name == "Plot":
                self.plot(node)
            elif name in ("Evaluate", "Optical Report"):
                self.report(node)
            elif name == "Export":
                self.export(node)
            elif name == "Line Profile":
                from .optical_line_profile import OpticalLineProfile
                OpticalLineProfile(self, node).exec()
            elif name == "Preview":
                self.w.compute(node if node.kind == "study" else node.ancestor("study"), preview=True)
            elif name == "Inspect Setup":
                self.preflight(node if node.kind == "study" else node.ancestor("study"), draw=True)
            elif name == "Estimate Resources":
                self.preflight(node if node.kind == "study" else node.ancestor("study"))
        except Exception as exc:
            self.w.messages.add(f"{node.label}: {exc}", "error", node=node)
            self.w.dock_msg.show()
            self.w.dock_msg.raise_()

    # ------------------------------------------------------------------ plots
    def plot(self, node, result=None):
        result = result if result is not None else self.result(node)
        view = node.get("view") or "slice"
        band = self._band(node, result)
        bandtxt = "all bands" if band is None else f"{result.wavelengths_nm[band]:g} nm"
        scene = Scene()
        scene.sdim = 3
        outline = result.mesh.grid.outline()
        scene.items.append((outline, dict(color="gray")))
        if view == "slice":
            q = node.get("quantity")
            values = (result.standard_error("absorbed_power_density" if q == "absorption_error" else "fluence_rate", band)
                      if q in ("standard_error", "absorption_error") else
                      result.relative_error("fluence_rate", band) if q == "relative_error" else result.values(q, band))
            mesh = result.mesh.grid.copy()
            mesh.cell_data[q] = values
            lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
            cut = mesh.slice(normal=node.get("slice_axis"), origin=self._slice_origin(node, lo, hi))
            if cut.n_cells == 0:
                raise ValueError("The slice does not cut the optical domain.")
            self._colour(scene, node, cut, q, cut.cell_data[q])
            what = f"{q} (optical mesh cell averages, {bandtxt})"
        elif view in ("grid", "orthogonal", "volume", "isosurfaces"):
            what = plot_voxels(scene, node, result, band, lambda *a, **kw: self._colour(scene, node, *a, **kw))
            what += f" · {bandtxt}"
        elif view == "surface":
            surface = result.surface_mesh(band)
            name = node.get("surface_quantity") + "_W_m2"
            if name not in surface.cell_data:
                raise ValueError("This result has no directional surface tallies; compute it again.")
            self._colour(scene, node, surface, name, surface.cell_data[name])
            what = f"{name} (face averages, {bandtxt})"
        elif view == "rays":
            ray_band = result.metadata.get("display_ray_band", 0)
            if band not in (None, ray_band):
                raise ValueError(f"Saved display rays are available only for band {ray_band + 1}.")
            rays = result.ray_polydata()
            self._colour(scene, node, rays, "batch_packet_power_W", rays.point_data["batch_packet_power_W"])
            what = f"stored ray histories at {result.wavelengths_nm[ray_band]:g} nm (display only)"
        else:
            raise ValueError(f"Unknown optical plot: {view}")
        wrapped = what.replace(" · ", "\n", 1) if view in ("volume", "isosurfaces", "orthogonal") else what
        scene.title = f"{node.label}\n{wrapped}\n{self._status(result)}"
        self._show(scene)
        return scene

    @staticmethod
    def grid_image(result, band=None):
        import pyvista as pv
        from ..core.optics import EvaluationGrid
        description = result.metadata["case"].get("evaluation_grid")
        if description is None or result.grid_scores is None:
            raise ValueError("No voxel grid was requested: set Voxel grid in the Ray Tracing step and compute again.")
        grid = EvaluationGrid(**description)
        image = pv.ImageData(dimensions=np.array(grid.shape) + 1, origin=grid.origin, spacing=grid.spacing)
        for name in ("fluence_rate", "absorbed_power_density"):
            mean, se = result.grid_values(name, band)
            image.cell_data[name] = mean.reshape(grid.shape).ravel(order="F")
            image.cell_data[name + "_se"] = se.reshape(grid.shape).ravel(order="F")
        return image

    # ------------------------------------------------------------------ report / export
    _ENERGY_LABELS = {
        "emitted_W": "Emitted power",
        "escaped_W": "Escaped power",
        "volume_absorbed_W": "Absorbed in media",
        "surface_absorbed_W": "Absorbed on surfaces",
        "event_limited_W": "Power at event limit",
        "numerically_lost_W": "Numerically lost power",
        "closure_W": "Power balance residual",
    }

    def report_table(self, node, result=None):
        """(title, headers, rows) of an Optical Report (or a dataset's summary)."""
        study = self.study_of(node)
        content = node.get("content", "summary") if node.kind == "raytrace.report" else "summary"
        if content == "sweep":
            selected = result if result is not None else self.result(node)
            table = RO.sweep_table(self.w.workdir, study, selected.metadata.get("run_id", ""))
            if table is None:
                raise ValueError(f"{study.label} has no parametric sweep or optimization results.")
            title, headers, rows = table
            return f"{study.label}: {title}", headers, rows
        result = result if result is not None else self.result(node)
        if content == "paths":
            headers, rows = RO.path_rows(self.w.model, result, int(node.get("top") or 25))
            return f"{study.label}: Path sort (power delivered at path end)", headers, rows
        return f"{study.label}: Optical Report", ["Quantity", "Value"], RO.report_rows(self.w.model, result)

    def report(self, node, result=None):
        title, headers, rows = self.report_table(node, result)
        if headers == ["Quantity", "Value"]:
            shown = []
            by_key = dict(rows)
            emitted = by_key.get("emitted_W", 0)
            result = result if result is not None else self.result(node)
            stderr = result.energy_balance()["standard_error_W"]
            for key, value in rows:
                if key in self._ENERGY_LABELS:
                    fraction = value / emitted if emitted else float("nan")
                    shown.append([self._ENERGY_LABELS[key], value, fraction, stderr.get(key, ""), "W"])
                elif key == "unresolved_power_fraction":
                    shown.append(["Unresolved power fraction", value, "", "", "1"])
                else:
                    shown.append([key, value, "", "", ""])
            self.w.table.show_table(title, ["Quantity", "Value", "Fraction of emitted", "Batch standard error", "Unit"], shown)
        else:
            self.w.table.show_table(title, headers, rows)
        self.w.dock_table.show()
        self.w.dock_table.raise_()
        return rows

    def export(self, node):
        if node.kind == "raytrace.report":
            path, _ = QFileDialog.getSaveFileName(self.w, "Export optical report", node.tag + ".csv", "CSV (*.csv)")
            if path:
                import csv
                _title, headers, rows = self.report_table(node)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([headers, *rows])
                self.w.messages.add(f"Exported optical report: {path}")
            return
        result = self.result(node)
        view = node.get("view") or "slice"
        is_volume = view in ("grid", "orthogonal", "volume", "isosurfaces")
        default = ".npz" if is_volume else {"surface": ".vtp", "rays": ".vtp"}.get(view, ".vtu")
        selected_filter = "Optical volume (selected band or integrated) (*.npz)"
        spectral_filter = "Complete spectral volume (*.npz)"
        formats = ("Volume mesh cell averages (*.vtu);;Cell averages (*.csv);;Voxel grid (*.vti);;"
                   "Surface tallies or rays (*.vtp)")
        if is_volume:
            formats = ";;".join((selected_filter, spectral_filter, "Selected field array (*.npy)", formats))
        path, selected = QFileDialog.getSaveFileName(
            self.w, "Export optical data", node.tag + default,
            formats)
        if not path:
            return
        quantity = {"standard_error": "fluence_rate_se", "absorption_error": "absorbed_power_density_se"}.get(
            node.get("quantity"), node.get("quantity"))
        self.export_to(result, view, path, None if selected == spectral_filter else self._band(node, result),
                       all_bands=selected == spectral_filter, quantity=quantity)
        self.w.messages.add(f"Exported optical data: {path}")

    @staticmethod
    def export_to(result, view, path, band=None, *, all_bands=False, quantity="fluence_rate"):
        if path.lower().endswith((".npz", ".npy")):
            result.export_volume(path, band, all_bands=all_bands, quantity=quantity)
        elif path.endswith(".vti"):
            result.export_grid(path, band)
        elif path.endswith(".vtp"):
            data = result.ray_polydata() if view == "rays" else result.surface_mesh(band)
            exported_band = result.metadata.get("display_ray_band", 0) if view == "rays" else band
            metadata = {**result.metadata, "export_band_index": exported_band,
                        "export_wavelength_nm": float(result.wavelengths_nm[exported_band])
                        if exported_band is not None else None}
            data.field_data["metadata_json"] = [json.dumps(metadata, default=str)]
            data.save(path)
        else:
            result.export(path)

    def preflight(self, study, *, draw=False):
        if study is None:
            raise ValueError("Select a Ray Tracing study.")
        if self.w.busy():
            raise ValueError("Wait for the current task before checking the optical setup.")
        model = self.w._snapshot()
        snapshot = model.by_tag(study.tag)
        revision = self.w.rev
        title = "Inspect Setup" if draw else "Estimate Resources"
        self.w.table.show_table(f"{study.label}: Resource estimate pending", ["Status"],
                                [["Previous estimates replaced. Checking the current optical setup."]])
        self.w.messages.add(f"{study.label}: {title} running", node=study)
        self.w.dock_msg.show()
        self.w.dock_msg.raise_()

        def work(_emit):
            return RO.configuration(model, snapshot)

        def done(case):
            if revision != self.w.rev:
                self.w.messages.add("Setup changed during inspection. Run the check again.", "warning", node=study)
                return
            if draw:
                self.inspect_setup(study, case)
                est = case.estimate_resources()["working_memory_bytes"] / 2**20
                mode = case.metadata["memory_budget"]["mode"]
                message = (f"Setup OK — ready for preview. Estimated {est:.1f} MiB of "
                           f"{case.settings.memory_limit_mb} MiB ({mode}). Convergence has not been assessed.")
            else:
                self.estimate(study, case)
                message = "Resource estimate complete. See the Ray Tracing resources table."
            self.w.messages.add(f"{study.label}: {message}", node=study)
            self.w.statusBar().showMessage(message, 6000)
            if draw:
                self.w.dock_msg.raise_()

        self.w._start_job(work, f"{study.label} · {title}", done, node=study)

    def estimate(self, study, case=None):
        if study is None:
            raise ValueError("Select a study.")
        case = case or RO.configuration(self.w.model, study)
        est = case.estimate_resources()
        rows = [["Optical mesh tetrahedra", case.mesh.n_cells], ["Optical mesh faces", len(case.mesh.faces)],
                ["Wavelength bands", len(case.wavelengths_nm)],
                ["Actual calculation wavelengths (nm)", " ".join(f"{x:g}" for x in case.wavelengths_nm)],
                ["Independent batches", case.settings.batches], ["Memory limit (MiB)", case.settings.memory_limit_mb],
                ["Estimated working memory (MiB)", est["working_memory_bytes"] / 2**20],
                ["Launched rays", est["launched_packets"]], *[[k, v] for k, v in est.items()],
                ["Sources", ", ".join(s["label"] for s in case.metadata.get("sources", []))],
                ["Detectors", ", ".join(d["label"] for d in case.metadata.get("detectors", []))]]
        budget = case.metadata.get("memory_budget", {})
        rows += [["Memory budget mode", budget.get("mode", "manual").capitalize()],
                 ["Memory limit determined by", budget.get("limiting_source", "Case memory limit")]]
        if budget.get("mode") == "automatic":
            rows.append(["Effective safety reserve (MiB)", budget["reserve_mib"]])
            for name, key in (("Installed RAM", "physical_bytes"), ("Available system RAM", "available_bytes"),
                              ("ElmerStudio resident memory", "process_rss_bytes")):
                if budget[key] is not None:
                    rows.append([f"{name} (MiB)", budget[key] / 2**20])
            rows.extend([f"{name} headroom (MiB)", count / 2**20] for name, count in budget["constraints"]
                        if name != "Available system RAM")
        edges = case.metadata.get("spectral_edges_nm")
        if edges:
            rows.append(["Selected study interval (nm)", f"{edges[0]:g} – {edges[-1]:g}"])
            rows.append(["Band edges (nm)", " ".join(f"{x:g}" for x in edges)])
        grid = case.evaluation_grid
        if grid is not None:
            rows.extend([["Measurement voxels", " × ".join(map(str, grid.shape))],
                         ["Actual pitch (m)", " × ".join(f"{x:g}" for x in grid.spacing)]])
        for i, (source, powers) in enumerate(zip(case.sources, case.band_powers())):
            summary = case.metadata.get("sources", [{}] * len(case.sources))[i]
            rows.extend([[f"{source.name} · {k}", v] for k, v in RO.source_power_rows(summary)
                         if k != "power per band (W)"] if "power_W" in summary else [])
            rows.append([f"{source.name} · power per band (W)",
                         ", ".join(f"{wl:g} nm: {p:.6g}" for wl, p in zip(case.wavelengths_nm, powers))])
            if source.kind == "surface":
                _faces, owner, _normal, areas = case.emitters(i)
                area = areas.sum()
                domains = sorted({int(case.mesh.domains[c]) if c >= 0 else 0 for c in owner})
                rows.extend([[f"{source.name} · emitting area (m²)", area],
                             [f"{source.name} · exitance (W/m²)", powers.sum() / area],
                             [f"{source.name} · receiving domains", ", ".join(map(str, domains))]])
        self.w.table.show_table(f"{study.label}: Ray Tracing resources", ["Quantity", "Value"], rows)
        self.w.dock_table.show()
        self.w.dock_table.raise_()
        return rows

    def inspect_setup(self, study, case=None):
        import pyvista as pv

        case = case or RO.configuration(self.w.model, study)
        mesh = case.mesh
        scene = Scene()
        scene.items.append((mesh.grid.extract_surface(algorithm="dataset_surface"),
                            dict(color="#c0cbd3", opacity=0.2)))
        if case.evaluation_grid is not None:
            grid = case.evaluation_grid
            lo = np.asarray(grid.origin)
            hi = lo + np.asarray(grid.spacing) * grid.shape
            scene.items.append((pv.Box(bounds=np.column_stack((lo, hi)).ravel()),
                                dict(color="#497ad0", style="wireframe", line_width=2)))
        for index, source in enumerate(case.sources):
            if source.kind != "surface":
                continue
            faces, _owner, normals, _areas = case.emitters(index)
            sample = np.linspace(0, len(faces) - 1, min(24, len(faces)), dtype=int)
            triangles = mesh.faces[faces]
            selected = pv.PolyData(mesh.points, np.column_stack((np.full(len(triangles), 3), triangles)).ravel())
            scene.items.append((selected, dict(color="#179988", opacity=0.65)))
            points = mesh.points[triangles[sample]].mean(axis=1)
            directions = normals[sample]
            if source.angular == "collimated":
                axis = np.asarray(source.direction, float)
                directions = np.broadcast_to(axis / np.linalg.norm(axis), directions.shape)
            arrows = pv.PolyData(points)
            arrows["emission_direction"] = directions.copy()
            scene.items.append((arrows.glyph(orient="emission_direction", scale=False, factor=mesh.length * 0.08),
                                dict(color="#075d54")))
        scene.title = "Ray Tracing setup · Emission directions and measurement bounds"
        self._show(scene)
        self.estimate(study, case)

    # ------------------------------------------------------------------ after Compute
    def show_transient_result(self, study, path):
        from ..core.optics import OpticalResult
        from types import SimpleNamespace

        result = OpticalResult.load(path)
        props = dict(view="slice", band="all", quantity="fluence_rate", slice_axis="z",
                     slice_fraction=0.5, cmap="viridis")
        self.plot(SimpleNamespace(get=props.get, label=study.label), result)
        self.w.messages.add(f"{study.label}: {self._status(result)}")

    def finished(self, study):
        """Create (once) the study's dataset, plots and report; plot the first and show the report."""
        ds, made = RO.ensure_results(self.w.model, study)
        plots = [n for n in self.w.model.results.children if n.kind == "raytrace.plot" and n.get("data") == ds.tag]
        target = plots[0] if plots else ds
        self.w.tree.refresh(select=target)
        result = self.result(ds)
        if target.kind == "raytrace.plot":
            self.plot(target, result)
        report = next((n for n in self.w.model.results.children
                       if n.kind == "raytrace.report" and n.get("data") == ds.tag), None)
        if report is not None:
            self.report(report, result)
        return ds, made

    def extra(self, node):
        if node.kind == "study.raytrace":
            try:
                wavelengths, _, edges = RO.study_spectrum(RO._Values(self.w.model), node)
                shown = "  ".join(f"{x:g}" for x in wavelengths[:20])
                more = " … see Estimate Resources for all bands" if len(wavelengths) > 20 else ""
                text = f"{len(wavelengths)} calculation band(s)\nWavelengths (nm)  {shown}{more}"
                if edges is not None:
                    text += f"\nStudy interval  {edges[0]:g}–{edges[-1]:g} nm"
            except (ValueError, TypeError) as exc:
                text = str(exc)
            label = QLabel(text)
            label.setWordWrap(True)
            return [("Effective spectrum", label)]
        if node.kind != "physics.optics":
            return []
        label = QLabel("Ray Optics traces energy packets (Monte Carlo) through the meshed geometry: "
                       "Optical Medium sets refractive index and absorption/scattering spectra (from the material's "
                       "Optical Properties or user-defined); Surface Source, Region Source and Ray File Source emit "
                       "power; Surface Finish sets mirrors, diffusers, absorbers, thin-film coatings and ABg "
                       "scatter; Detector reports power on boundaries. Exterior: Ambient lets rays cross the "
                       "surrounding medium between separate objects. Compute the Ray Tracing study (optionally with "
                       "a Parametric Sweep or an Optical Optimization); results appear as Optical Plots and the "
                       "Optical Report (summary, path sort, sweep table). Geometric optics with unpolarised "
                       "(s/p-averaged) rays: thin-film interference enters through the coating's reflectance and "
                       "transmittance, but diffraction and the polarization state are not modelled.")
        label.setWordWrap(True)
        return [("About Ray Optics", label)]
