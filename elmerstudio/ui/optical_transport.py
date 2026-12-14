"""Optical Results controller using the application's normal cancellable worker queue."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtWidgets import QFileDialog, QLabel

from ..core.optical_nodes import configuration, input_signature
from ..core.optics import OpticalResult, solve
from ..core.results import colormap
from .graphics import Scene


class Cancellation:
    def __init__(self):
        self.event = Event()

    def stop(self):
        self.event.set()


class OpticalTransport:
    def __init__(self, window):
        self.w = window

    def folder(self, node):
        return Path(self.w.workdir) / "optical" / node.tag

    def actions(self, node):
        return [("Compute", "compute", "Run independent 3D optical transport"),
                ("Stop", "stop", "Cancel after the current native batch wave"),
                ("Plot", "plot", "Plot an optical field slice"),
                ("Rays", "streamline", "Display stored first-band photon histories"),
                ("Statistics", "derived_values", "Energy, uncertainty and detectors"),
                ("Export", "export", "Export volumetric CSV or VTU")]

    def action(self, name, node):
        try:
            if name == "Stop":
                self.w.stop_job()
            elif name == "Compute":
                self.compute(node)
            elif name == "Plot":
                self.show(node)
            elif name == "Statistics":
                self.statistics(node)
            elif name == "Rays":
                self.show_rays(node)
            elif name == "Export":
                path, _ = QFileDialog.getSaveFileName(self.w, "Export optical fields", node.tag+".vtu",
                                                      "Volume mesh (*.vtu);;Cell averages (*.csv);;Independent grid (*.vti);;"
                                                      "Surface tallies (*.vtp)")
                if path:
                    result = self.result(node)
                    def export(emit):
                        if path.endswith(".vti"):
                            result.export_grid(path)
                        elif path.endswith(".vtp"):
                            mesh = result.surface_mesh()
                            mesh.field_data["metadata_json"] = [json.dumps(result.metadata)]
                            mesh.save(path)
                        else:
                            result.export(path)
                    self.w._start_job(export, "Optical export",
                                      lambda _: self.w.messages.add(f"Exported optical fields: {path}"), node=node)
        except Exception as exc:
            self.w.messages.add(f"Optical transport: {exc}", "error", node=node)

    def compute(self, node):
        if self.w.busy():
            raise ValueError("Wait for the current job before starting optical transport.")
        snapshot, original = self.w._snapshot(), self.w.model
        snap_node = snapshot.by_tag(node.tag)
        signature = input_signature(snapshot, snap_node)
        folder = self.folder(node)
        token = Cancellation()

        def work(emit):
            case = configuration(snapshot, snap_node)
            result = solve(case, cancel=token.event.is_set,
                           progress=lambda n, total: emit("optical", (n, total)))
            folder.mkdir(parents=True, exist_ok=True)
            result.metadata["input_signature"] = signature
            result.save(folder / "result.npz.part")
            os.replace(folder / "result.npz.part", folder / "result.npz")
            (folder / "meta.json").write_text(json.dumps({"kind": "optical", "input_signature": signature}))
            return result

        def done(result):
            if self.w.model is not original or self.w.model.by_tag(node.tag) is not node:
                self.w.messages.add("Optical result belongs to a previous model.", "warning")
                return
            self.w.dirty = True
            self.w._update_title()
            self.w.messages.add(f"{node.label}: {result.metadata['seconds']:.3f} s; {result.diagnostics()}")
            if input_signature(self.w.model, node) != signature:
                self.w.messages.add("Optical inputs changed during computation; recompute before use.",
                                    "warning", node=node)
                return
            self.show(node, result)
            self.statistics(node, result)

        def event(kind, value):
            if kind == "optical":
                n, total = value
                self.w.pbar.setRange(0, total)
                self.w.pbar.setValue(n)
                self.w.statusBar().showMessage(f"Optical batches: {n}/{total}")

        self.w._start_job(work, "Optical transport", done, event, node=node)
        self.w.job.runner = token
        self.w.job.keep_cancelled_result = True
        self.w.job.postprocessing_job = True

    def result(self, node):
        path = self.folder(node) / "result.npz"
        if not path.is_file():
            raise ValueError("Compute Optical Transport first.")
        result = OpticalResult.load(path)
        if result.metadata.get("input_signature") != input_signature(self.w.model, node):
            raise ValueError("Optical inputs changed; recompute before plotting, export or particle coupling.")
        return result

    def show(self, node, result=None):
        result = result if result is not None else self.result(node)
        mesh = result.mesh.grid.copy()
        quantity = node.get("quantity")
        values = (result.standard_error() if quantity == "standard_error" else result.relative_error()
                  if quantity == "relative_error" else result.values(quantity))
        mesh.cell_data[quantity] = values
        axis = "xyz".index(node.get("slice_axis"))
        fraction = float(node.get("slice_fraction"))
        if not 0 < fraction < 1:
            raise ValueError("Slice fraction must lie strictly between 0 and 1.")
        lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
        origin = (lo+hi)/2
        origin[axis] = lo[axis]+fraction*(hi[axis]-lo[axis])
        cut = mesh.slice(normal=node.get("slice_axis"), origin=origin)
        scene = Scene()
        scene.sdim = 3
        finite = values[np.isfinite(values)]
        if not len(finite):
            raise ValueError("No finite values for this optical quantity; inspect sampling diagnostics.")
        limits = (float(finite.min()), float(finite.max()))
        scene.items.append((mesh.outline(), dict(color="gray")))
        scene.items.append((cut, dict(scalars=quantity, cmap="viridis", clim=limits)))
        scene.legends.append(dict(cmap=colormap("viridis"), clim=limits, title=quantity))
        scene.title = (f"{node.label}: {quantity}, optical cell averages\n"
                       f"{'PARTIAL / UNRESOLVED' if not result.diagnostics()['transport_resolved'] or result.metadata['cancelled'] else 'Check statistical and mesh convergence'}")
        self.w.particles.stop_animation()
        self.w.current_plot = None
        self.w.active_sel = None
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(0)
        self.w.graphics.show_scene(scene)

    def statistics(self, node, result=None):
        result = result if result is not None else self.result(node)
        rows = [[k, v] for k, v in result.energy_balance().items() if k != "standard_error_W"]
        rows += [[k, v] for k, v in result.diagnostics().items() if k not in ("energy", "events")]
        for child in node.children:
            if child.enabled and child.kind == "optical.detector":
                response = child.get("response").strip()
                detector = result.detector(child.selection.resolve(result.mesh.face_labels),
                                           [float(s) for s in response.split()] if response else None,
                                           child.get("escaped"))
                rows.extend([child.label + ": " + k, v] for k, v in detector.items())
        self.w.table.show_table(node.label + " - radiometric diagnostics", ["Quantity", "Value"], rows)
        self.w.dock_table.show()
        self.w.dock_table.raise_()

    def show_rays(self, node):
        result = self.result(node)
        scene = Scene()
        scene.sdim = 3
        scene.items.append((result.mesh.grid.outline(), dict(color="gray")))
        scene.items.append((result.ray_polydata(), dict(scalars="photon_id", cmap="viridis", line_width=2)))
        scene.title = f"{node.label}: selected photon histories at {result.wavelengths_nm[0]:g} nm"
        self.w.particles.stop_animation()
        self.w.current_plot = None
        self.w.active_sel = None
        self.w.central.setCurrentIndex(0)
        self.w.gstack.setCurrentIndex(0)
        self.w.graphics.show_scene(scene)

    def extra(self, node):
        label = QLabel("Build the CPU backend once: python -m elmerstudio.optical build\n"
                       "Assign optical material domains and add radiation sources. "
                       "Optical meshing is independent of the CFD mesh. "
                       "Scalar fluence rate is not surface irradiance. No GPU, coherence or polarization.")
        label.setWordWrap(True)
        return [("Optical capabilities", label)]
