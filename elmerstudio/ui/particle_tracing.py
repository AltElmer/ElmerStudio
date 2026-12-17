"""Results-workflow controller. Numerical work runs through MainWindow's normal Job queue."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QFileDialog, QLabel

from ..core import builder as B
from ..core.nodes import bind_results, write_gif
from ..core.particle_nodes import configuration, input_signature, source_digest
from ..core.particles import TraceResult, make_release, trace
from ..core.results import Solution, colormap
from .graphics import Scene
from .plots import _clim


class _Cancellation:
    def __init__(self):
        self.event = Event()

    def stop(self):
        self.event.set()


class ParticleTracing(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.movie_timer = QTimer(self)
        self.movie_timer.setSingleShot(True)
        self.movie_timer.timeout.connect(self._movie_frame)
        self._movie_tmp = None
        self._cache = None

    def stop_animation(self):
        self.timer.stop()
        self.movie_timer.stop()
        if self._movie_tmp is not None:
            self._movie_tmp.cleanup()
            self._movie_tmp = None
            self.w.graphics.set_theme(self._movie_working_theme)
            self.w.messages.add("Particle movie rendering cancelled; no movie was written.", "warning")

    def reset(self):
        self.stop_animation()
        self._cache = None

    def folder(self, node):
        return Path(self.w.workdir) / "particle_tracing" / node.tag

    def root(self, node):
        return node if node.kind == "results.particles" else node.ancestor("results.particles")

    def actions(self, node):
        return [("Compute", "compute", "Compute physical-time pathlines"),
                ("Flow Study", "physics_spf", "Open the selected CFD dataset’s study"),
                ("Stop", "stop", "Cancel; keep partial trajectories and their statistical weights"),
                ("Trajectories", "plot", "Plot trajectories"),
                ("Statistics", "derived_values", "Weighted RTD and outlet-conditional statistics"),
                ("Animate", "animation", "Play / stop particles in physical time"),
                ("Export", "export", "Export CSV + summaries/metadata, VTP or compressed NPZ"),
                ("Movie", "animation", "Export physical-time animation as GIF")]

    def unavailable(self, name, node):
        if name == "Stop":
            return None if getattr(self.w.job, "particle_job", False) else "No particle computation is running."
        if not self.w.workdir:
            return "Open or create a project first."
        if name == "Flow Study":
            dataset = self.w._dataset_for(node)
            study = self.w.model.by_tag(dataset.get("study")) if dataset is not None else None
            return None if study is not None else "Select a CFD Solution dataset to locate its study."
        if name == "Compute":
            if self.w.busy():
                return "Wait for the current computation."
            dataset = self.w._dataset_for(node)
            if dataset is None or dataset.kind != "dset.solution":
                return "Select an original CFD Solution dataset in the Data section."
            solution = self.w.solution_of(dataset)
            if solution is None:
                return "The selected CFD solution or sweep case is unavailable. Compute its flow study or select a saved case."
            if solution.validity_label != "converged":
                return f"Particle Tracing requires a converged flow solution. Status: {solution.validity_label}."
        elif not (self.folder(node) / "trace.npz").is_file():
            return "Compute Particle Tracing to create the trajectories."
        return None

    def action(self, name, node):
        playing = self.timer.isActive()
        self.stop_animation()
        if name == "Animate" and playing:
            return
        try:
            if name == "Stop":
                self.w.stop_job()
                return
            node = self.root(node)
            if name == "Compute":
                self.compute(node)
            elif name == "Flow Study":
                dataset = self.w._dataset_for(node)
                study = self.w.model.by_tag(dataset.get("study")) if dataset is not None else None
                if study is not None:
                    self.w.tree.select(study)
            elif name == "Trajectories":
                self.show(node)
            elif name == "Statistics":
                self.statistics(node)
            elif name == "Animate":
                self.animate(node)
            elif name == "Export":
                filename, _ = QFileDialog.getSaveFileName(
                    self.w, "Export particle data", node.label + ".csv",
                    "Trajectory CSV (*.csv);;VTK pathlines (*.vtp);;Compressed data (*.npz);;"
                    "Parquet, needs pyarrow (*.parquet)")
                if filename:
                    self.export(node, filename)
            elif name == "Movie":
                filename, _ = QFileDialog.getSaveFileName(self.w, "Export particle animation", node.label + ".gif",
                                                         "Animated GIF (*.gif)")
                if filename:
                    self.movie(node, filename)
        except Exception as exc:
            self.w.messages.add(f"Particle tracing: {exc}", "error", node=node)

    def compute(self, node):
        if self.w.busy():
            raise ValueError("Wait for the running computation to finish before starting particle tracing.")
        dataset = self.w._dataset_for(node)
        if dataset is None or dataset.kind != "dset.solution":
            raise ValueError("Select an original Solution dataset (derived/mirrored datasets are not supported).")
        sol = self.w.solution_of(dataset)
        if sol is None:
            raise ValueError("The selected dataset has no computed solution.")
        if sol.validity_label != "converged":
            raise ValueError(f"Particle tracing requires a current, converged solution: {sol.validity_label}")
        original_model = self.w.model
        model = self.w._snapshot()
        comp = B.dataset_component(model, model.by_tag(dataset.tag))
        if comp is not None:
            model.set_active(comp)
        snapshot = model.by_tag(node.tag)
        sig = input_signature(model, snapshot, model.by_tag(dataset.tag))
        folder = self.folder(node)
        token = _Cancellation()
        source = sol.folder
        optical_result = None
        if node.get("optical_result"):
            optical_result, _path = self.optical_source(node)
            optical_result.require_resolved()

        def work(emit):
            independent = bind_results(model, Solution(source))
            field, release_kwargs, settings = configuration(model, snapshot, independent)
            mesh = field.grid.copy()
            expr = snapshot.get("background", "").strip()
            if expr:
                mesh.point_data["background"] = independent.evaluate(expr, len(independent.frames) - 1)
            digest = source_digest(independent)
            release = make_release(field, **release_kwargs)
            result = trace(field, release, settings, cancel=token.event.is_set,
                           progress=lambda n, total: emit("particles", (n, total)))
            if optical_result is not None:
                from ..core.optical_fields import OpticalExposure, add_exposure
                result = add_exposure(result, {"optical_fluence": OpticalExposure(optical_result)})
                result.metadata["optical_run_identity"] = optical_result.identity()
                result.metadata["optical_kernel_sha256"] = optical_result.metadata["kernel_sha256"]
            result.metadata.update(input_signature=sig, source_digest=digest,
                                   source_component=comp.tag if comp is not None else None)
            folder.mkdir(parents=True, exist_ok=True)
            result.save(folder / "trace.npz.part")
            mesh.save(folder / "mesh.vtu")
            os.replace(folder / "trace.npz.part", folder / "trace.npz")
            (folder / "meta.json").write_text(json.dumps({"kind": "particle_tracing", "input_signature": sig,
                                                         "source_digest": digest}), encoding="utf-8")
            return result

        def done(result):
            self._cache = None
            if self.w.model is not original_model:
                self.w.messages.add("Particle tracing finished for the previous model; current model unchanged.",
                                    "warning")
                return
            current = self.w.model.by_tag(node.tag)
            if current is None:
                return
            self.w.dirty = True
            self.w._update_title()
            path = folder / "trace.npz"
            self._cache = ((str(path), path.stat().st_mtime_ns), result)
            stats = result.statistics()
            self.w.messages.add(f"{current.label}: {len(result.trajectories)} particles in "
                                f"{result.metadata['duration_s']:.3f} s; {stats['counts']}; "
                                f"weighted outlet recovery {stats['outlet_recovery_fraction']:.1%}.")
            self.w.settings.refresh()
            if input_signature(self.w.model, current, self.w._dataset_for(current)) != sig:
                self.w.messages.add("Tracking inputs changed during computation. Stored trajectories use the "
                                    "previous inputs; recompute before plotting or exporting.", "warning", node=current)
                return
            # Rebuilding the form queues activation of its boundary selection, which shows the geometry picker;
            # draw the trajectories after it so they stay on screen.
            QTimer.singleShot(0, lambda: self._show_computed(current, result))

        def event(kind, value):
            if kind == "particles":
                n, total = value
                self.w.pbar.setRange(0, total)
                self.w.pbar.setValue(n)
                self.w.statusBar().showMessage(f"Particle tracing: {n}/{total} terminated")

        self.w._start_job(work, "Particle tracing", done, event, node=node)
        self.w.job.runner = token
        self.w.job.keep_cancelled_result = True
        self.w.job.particle_job = True

    def _show_computed(self, node, result):
        if self.w.model.by_tag(node.tag) is node:
            try:
                self.show(node, result=result)
            except Exception as exc:
                self.w.messages.add(f"Particle tracing: {exc}", "error", node=node)

    def result(self, node):
        path = self.folder(node) / "trace.npz"
        if not path.is_file():
            raise ValueError("No stored trajectories; compute Particle Tracing first.")
        key = (str(path), path.stat().st_mtime_ns)
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, TraceResult.load(path))
        result = self._cache[1]
        dataset = self.w._dataset_for(node)
        stored = result.metadata.get("input_signature")
        if (stored != input_signature(self.w.model, node, dataset)
                and stored != input_signature(self.w.model, node, dataset, legacy=True)):
            raise ValueError("Tracking inputs changed. Recompute Particle Tracing; stored trajectories are unchanged.")
        sol = self.w.solution_of(dataset)
        if sol is not None and source_digest(sol) != result.metadata.get("source_digest"):
            raise ValueError("The CFD solution changed. Recompute Particle Tracing.")
        if node.get("optical_result"):
            optical, _path = self.optical_source(node)
            optical.require_resolved()
            if result.metadata.get("optical_run_identity", optical.identity()) != optical.identity():
                raise ValueError("The optical run changed. Recompute Particle Tracing.")
            if optical.metadata["kernel_sha256"] != result.metadata.get("optical_kernel_sha256"):
                raise ValueError("The optical backend changed. Recompute Particle Tracing.")
        return result

    def optical_source(self, node):
        """(checked OpticalResult, result.npz path) of the node's optical exposure tag: a Ray Tracing dataset or a
        legacy Optical Transport node."""
        optical_node = self.w.model.by_tag(node.get("optical_result"))
        if optical_node is not None and optical_node.kind == "dset.optical":
            from ..core import ray_optics as RO
            return RO.resolve_dataset(self.w.model, self.w.workdir, optical_node)
        if optical_node is None or optical_node.kind != "results.optical":
            raise ValueError("Set Optical result tag to a Ray Tracing dataset or an Optical Transport node.")
        return self.w.optical.result(optical_node), self.w.optical.folder(optical_node) / "result.npz"

    def ids(self, node, result):
        text = node.get("show_ids", "").strip()
        ids = [p.particle_id for p in result.trajectories]
        if text:
            selected = set(int(s) for s in text.replace(",", " ").split())
            unknown = selected - set(ids)
            if unknown:
                raise ValueError(f"Unknown particle IDs: {sorted(unknown)}")
            ids = [i for i in ids if i in selected]
        count = int(node.get("show_count", 1000))
        if count > 0 and len(ids) > count:
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, count, dtype=int)]
        return ids

    def show(self, node, *, result=None):
        import pyvista as pv
        self.timer.stop()
        result = result if result is not None else self.result(node)
        ids = self.ids(node, result)
        poly = result.polydata(ids)
        color = node.get("color", "speed").strip()
        if color not in poly.point_data:
            raise ValueError(f"Unknown trajectory colour '{color}'; choose a trajectory column or integral_<name>.")
        scene = Scene()
        mesh = pv.read(self.folder(node) / "mesh.vtu")
        scene.sdim = mesh.GetCell(0).GetCellDimension()
        scene.items.append((mesh, dict(opacity=0.15, show_edges=True, color="gray",
                                       **({"scalars": "background", "cmap": "Greys"} if "background" in mesh.point_data else {}))))
        scene.items.append((poly, dict(scalars=color, cmap="viridis", line_width=2, render_lines_as_tubes=False)))
        vals = poly.point_data[color]
        finite = vals[np.isfinite(vals)]
        if len(finite):
            limits = _clim(node, finite)
            scene.items[-1][1]["clim"] = limits
            scene.legends.append(dict(cmap=colormap("viridis"), clim=limits, title=color))
        if node.get("markers", True):
            selected = set(ids)
            chosen = [p for p in result.trajectories if p.particle_id in selected]
            for index, col in ((0, "green"), (-1, "red")):
                markers = pv.PolyData(np.array([p.position[index] for p in chosen]))
                scene.items.append((markers, dict(color=col, point_size=6, render_points_as_spheres=True)))
        scene.title = (f"{node.label} - physical pathlines (not instantaneous streamlines); coordinates: m\n"
                       f"Background: {node.get('background') or 'mesh'}, last saved solution frame")
        self.w.current_plot = None
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(0)
        self.w.graphics.show_scene(scene)
        return result, ids

    def statistics(self, node):
        result = self.result(node)
        stats = result.statistics(int(node.get("bins", 20)))
        rows = [[k, stats[k] if stats[k] is not None else "No recovered outlets"]
                for k in ("released_weight", "outlet_weight", "outlet_recovery_fraction", "incomplete_fraction",
                          "mean", "median", "std", "min", "max")]
        rows.append(["hydraulic residence time V/Q (s)", stats["hydraulic_residence_time"]
                     if stats["hydraulic_residence_time"] is not None else "Only for stationary flow with outlets"])
        rows.extend([f"status: {k}", v] for k, v in stats["status_fractions"].items())
        rows.extend([f"outlet percentile {k}% (s)", v] for k, v in stats["percentiles"].items())
        self.w.table.show_table(node.label + " (moments: recovered outlets only)", ["Statistic", "Value"], rows)
        self.w.dock_table.show()
        self.w.dock_table.raise_()
        fig = self.w.plot1d.fig
        fig.clear()
        names = list(result.trajectories[0].integrals)
        if "optical_fluence" in names:
            names.remove("optical_fluence")
            names.insert(0, "optical_fluence")
            exposure = result.statistics(int(node.get("bins", 20)), integral="optical_fluence")
            rows.extend([f"optical fluence {k} (J/m^2)", exposure[k] if exposure[k] is not None
                         else "No recovered outlets"] for k in ("mean", "median", "std", "min", "max"))
            self.w.table.show_table(node.label + " (moments: recovered outlets only)", ["Statistic", "Value"], rows)
        axes = fig.subplots(1, 3 if names else 2)
        if stats["bin_edges"]:
            edges = np.array(stats["bin_edges"])
            axes[0].bar(edges[:-1], stats["pdf"], width=np.diff(edges), align="edge")
            axes[1].step(edges, np.r_[0, stats["cdf"]], where="post")
        axes[0].set(xlabel="Residence time (s)", ylabel="Recovered density / all released weight (1/s)")
        axes[1].set(xlabel="Residence time (s)", ylabel="Recovered cumulative fraction", ylim=(0, 1))
        if names:
            recovered = [p for p in result.trajectories if p.status == "outlet"]
            if recovered:
                axes[2].hist([p.integrals[names[0]][-1] for p in recovered], bins=int(node.get("bins", 20)),
                             weights=[p.statistical_weight / stats["released_weight"] for p in recovered])
            axes[2].set(xlabel="Integrated " + names[0] + " (field SI unit * s)", ylabel="Outlet weight / released weight")
        fig.suptitle(f"{node.label}: outlet recovery {stats['outlet_recovery_fraction']:.1%}; "
                     f"incomplete {stats['incomplete_fraction']:.1%}")
        fig.tight_layout()
        self.w.plot1d.draw()
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(1)

    def _animation(self, node):
        result, ids = self.show(node)
        if self.w.graphics.plotter is None:
            raise ValueError("Animation requires a working graphics renderer.")
        count = int(node.get("animation_frames", 60))
        fps = int(node.get("fps", 15))
        if count < 2 or fps < 1:
            raise ValueError("Animation requires at least two frames and a positive frame rate.")
        times = np.linspace(min(p.release_time for p in result.trajectories),
                            max(p.time[-1] for p in result.trajectories), count)
        return result, ids, times, fps

    def _frame(self, result, ids, time):
        import pyvista as pv
        plotter = self.w.graphics.plotter
        points, pids = result.positions_at(time, ids)
        plotter.remove_actor("tracer_points", render=False)
        if len(points):
            poly = pv.PolyData(points)
            poly.point_data["particle_id"] = pids
            plotter.add_mesh(poly, color="orange", point_size=10, render_points_as_spheres=True,
                             show_scalar_bar=False, name="tracer_points", reset_camera=False, render=False)
        self.w.graphics.info.setText(f"Particle physical time: {time:.6g} s")
        plotter.add_text(f"Physical time: {time:.6g} s", position="lower_left", font_size=12,
                         name="tracer_time", render=False)
        plotter.render()

    def animate(self, node):
        self._anim = self._animation(node)
        self._frame_index = 0
        self.timer.start(max(1, round(1000 / self._anim[3])))

    def _tick(self):
        try:
            result, ids, times, _fps = self._anim
            self._frame(result, ids, times[self._frame_index])
            self._frame_index += 1
            if self._frame_index >= len(times):
                self.timer.stop()
        except Exception as exc:
            self.timer.stop()
            self.w.messages.add(f"Particle animation failed: {exc}", "error")

    def export(self, node, filename):
        if self.w.busy():
            raise ValueError("Wait for the running computation before exporting particle data.")
        result = self.result(node)
        suffix = Path(filename).suffix.lower()
        if suffix not in (".csv", ".vtp", ".npz", ".parquet"):
            raise ValueError("Choose .csv, .vtp, .npz or .parquet.")

        def work(emit):
            if suffix == ".csv":
                result.export_csv(filename)
            elif suffix == ".vtp":
                result.polydata().save(filename)
            elif suffix == ".parquet":
                result.export_parquet(filename)
            else:
                result.save(filename)
            return filename

        self.w._start_job(work, "Particle data export", lambda f: self.w.messages.add(
            f"Exported all particle trajectories (including incomplete): {f}"))
        self.w.job.particle_job = True

    def movie(self, node, filename):
        import tempfile
        if self.w.busy():
            raise ValueError("Wait for the running job before exporting a particle movie.")
        result, ids, times, fps = self._animation(node)
        # Rendering stays on the GUI thread; each frame is a timer event, never a blocking frame loop.
        self._movie_tmp = tempfile.TemporaryDirectory(prefix="es_particles_")
        self._movie_files = []
        self._movie_state = (node.tag, result, ids, times, fps, filename)
        self._movie_index = 0
        # A theme-changing snapshot rebuilds the static scene and removes moving point actors.
        self._movie_working_theme = self.w.graphics.theme_name
        export = self.w.graphics.export_theme
        if export != "graphics" and export != self._movie_working_theme:
            self.w.graphics.set_theme(export)
        self.movie_timer.start(0)

    def _movie_frame(self):
        try:
            tag, result, ids, times, fps, filename = self._movie_state
            if self.w.model.by_tag(tag) is None:
                raise ValueError("Particle tracing node was removed during movie export.")
            if self._movie_index < len(times):
                self._frame(result, ids, times[self._movie_index])
                out = str(Path(self._movie_tmp.name) / f"{self._movie_index:05d}.png")
                self.w.graphics.snapshot(out, 800, 600)
                self._movie_files.append(out)
                self._movie_index += 1
                self.movie_timer.start(0)
            else:
                if self.w.busy():
                    raise ValueError("Another computation started; particle movie export cancelled.")
                files, tmp = self._movie_files, self._movie_tmp
                self._movie_tmp = None
                self.w.graphics.set_theme(self._movie_working_theme)

                def work(emit):
                    try:
                        write_gif(files, filename, fps)
                        return filename
                    finally:
                        tmp.cleanup()

                self.w._start_job(work, "Particle movie", lambda f: self.w.messages.add(f"Exported: {f}"))
                self.w.job.particle_job = True
        except Exception as exc:
            if self._movie_tmp is not None:
                self._movie_tmp.cleanup()
                self._movie_tmp = None
                self.w.graphics.set_theme(self._movie_working_theme)
            self.w.messages.add(f"Particle movie export failed: {exc}", "error")

    def extra(self, node):
        path = self.folder(node) / "trace.npz"
        text = ("Stored trajectories available. Trajectories / Statistics / Export use the last computation; "
                "changed numerical inputs require recomputation." if path.is_file() else "Not computed.")
        label = QLabel(text + "\nUnclassified boundaries are open. Add Outlet and Wall subnodes. "
                       "Uniform spatial injection is NOT a flow-weighted residence-time distribution. "
                       "RANS traces follow mean flow only; no turbulent dispersion.")
        label.setWordWrap(True)
        return [("Tracking diagnostics", label)]
