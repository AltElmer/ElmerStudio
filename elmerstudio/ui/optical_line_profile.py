"""Compare cell-average fluence along a physical line in optical datasets."""
import csv

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout)


def sample_fluence(result, points, band=None):
    cells = result.mesh.locate(points)
    present = cells >= 0
    fluence = np.full(len(points), np.nan)
    error = fluence.copy()
    fluence[present] = result.values("fluence_rate", band)[cells[present]]
    error[present] = result.standard_error("fluence_rate", band)[cells[present]]
    return fluence, error


class OpticalLineProfile(QDialog):
    def __init__(self, results, node, *, sample=sample_fluence, bounds=None, comparisons=None,
                 quantity="Cell-average fluence rate (W/m²)", value_columns=("fluence_W_m2", "SE_W_m2"),
                 identity_column="run_case"):
        super().__init__(results.w)
        self.results = results
        self.node = node
        self.sample = sample
        self.quantity = quantity
        self.value_columns = value_columns
        self.identity_column = identity_column
        self.setWindowTitle(quantity + " profile")
        self.resize(900, 630)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        result = results.result(node)
        lo, hi = bounds if bounds is not None else (result.mesh.points.min(axis=0), result.mesh.points.max(axis=0))
        start, stop = (lo+hi)/2, (lo+hi)/2
        start[0], stop[0] = lo[0], hi[0]
        self.start = QLineEdit(" ".join(f"{v:.9g}" for v in start))
        self.stop = QLineEdit(" ".join(f"{v:.9g}" for v in stop))
        self.count = QSpinBox()
        self.count.setRange(2, 10000)
        self.count.setValue(150)
        self.band = QComboBox()
        self.band.addItem("All wavelengths", None)
        for wl in result.wavelengths_nm:
            self.band.addItem(f"{wl:g} nm", float(wl))
        self.compare = QComboBox()
        self.compare.addItem("None", None)
        if comparisons is None:
            comparisons = [d for d in results.w.datasets() if d.kind == "dset.optical"]
        for ds in comparisons:
            if ds is not node:
                self.compare.addItem(ds.label, ds)
        form.addRow("Line start x y z (m)", self.start)
        form.addRow("Line end x y z (m)", self.stop)
        form.addRow("Samples", self.count)
        form.addRow("Wavelength", self.band)
        form.addRow("Compare dataset", self.compare)
        fig = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(fig)
        self.axes = fig.add_subplot()
        layout.addWidget(self.canvas, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        layout.addLayout(row)
        update = QPushButton("Update profile")
        update.clicked.connect(self.update_profile)
        row.addWidget(update)
        self.export_button = QPushButton("Export CSV…")
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.export_button)
        self.update_profile()

    def update_profile(self):
        self.axes.clear()
        self.records = []
        self.export_button.setEnabled(False)
        try:
            endpoints = [np.asarray([float(w) for w in field.text().split()]) for field in (self.start, self.stop)]
            if any(point.shape != (3,) or not np.isfinite(point).all() for point in endpoints):
                raise ValueError("Use three finite coordinates per endpoint.")
            start, stop = endpoints
            delta = stop-start
            if not np.linalg.norm(delta):
                raise ValueError("Use distinct endpoints.")
            points = start + np.linspace(0, 1, self.count.value())[:, None] * delta
            self.distance = np.linalg.norm(points-start, axis=1)
            nodes = [self.node]
            if (other := self.compare.currentData()) is not None:
                nodes.append(other)
            for node in nodes:
                result = self.results.result(node)
                wavelength = self.band.currentData()
                band = None
                if wavelength is not None:
                    hits = np.flatnonzero(np.asarray(result.wavelengths_nm) == wavelength)
                    if len(hits) != 1:
                        raise ValueError(f"{node.label} has no band at {wavelength:g} nm.")
                    band = int(hits[0])
                fluence, error = self.sample(result, points, band)
                label = f"{node.label} · {result.identity()[:8]}"
                self.records.append((label, result.identity(), fluence, error))
                self.axes.plot(self.distance, fluence, label=label)
                self.axes.fill_between(self.distance, fluence-error, fluence+error, alpha=.2)
            self.axes.set(xlabel="Distance along line (m)", ylabel=self.quantity)
            self.axes.legend(fontsize=8)
            self.status.setText("Shading shows one batch standard error. Gaps indicate an unavailable spatial sample.")
            self.export_button.setEnabled(True)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
        self.canvas.draw_idle()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save profile", "", "CSV (*.csv)")
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(["distance_m", "dataset", self.identity_column, "wavelength_nm", *self.value_columns])
                    for label, identity, fluence, error in self.records:
                        writer.writerows([d, label, identity, self.band.currentData(), f, se]
                                         for d, f, se in zip(self.distance, fluence, error))
            except OSError as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))
