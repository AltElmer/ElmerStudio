"""Browse an external catalog without writing back to it."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core import optical_library, tracepro_import


class TraceProBrowser(QDialog):
    def __init__(self, database, parent=None):
        super().__init__(parent)
        self.database = database
        self.setWindowTitle("Import optical catalog")
        self.resize(1000, 640)
        layout = QVBoxLayout(self)
        self.catalog = QComboBox()
        for catalog in database.catalogs():
            self.catalog.addItem(f"{catalog.kind.title()} / {catalog.name}", catalog)
        layout.addWidget(self.catalog)
        self.search = QLineEdit(placeholderText="Search this catalog")
        layout.addWidget(self.search)
        body = QHBoxLayout()
        self.properties = QListWidget()
        self.properties.setSelectionMode(QListWidget.ExtendedSelection)
        body.addWidget(self.properties, 2)
        details = QVBoxLayout()
        self.description = QPlainTextEdit(readOnly=True)
        self.description.setMaximumHeight(140)
        details.addWidget(self.description)
        self.temperature = QComboBox()
        details.addWidget(self.temperature)
        figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.index, self.loss = figure.subplots(2, sharex=True)
        details.addWidget(self.canvas, 1)
        panel = QWidget()
        panel.setLayout(details)
        body.addWidget(panel, 4)
        layout.addLayout(body, 1)
        self.assumption = QCheckBox("Use the selected reference temperature for each material and assume zero bulk scattering")
        layout.addWidget(self.assumption)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.save = QPushButton("Import selected materials")
        self.save.clicked.connect(self.import_selected)
        actions = QHBoxLayout()
        self.reference = QPushButton("Save reference record…")
        self.reference.clicked.connect(self.save_reference)
        actions.addWidget(self.reference)
        actions.addStretch(1)
        actions.addWidget(self.save)
        layout.addLayout(actions)
        self.catalog.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)
        self.properties.currentTextChanged.connect(self.inspect)
        self.temperature.currentIndexChanged.connect(self.plot)
        self.assumption.toggled.connect(self.plot)
        self.record = None
        self.refresh()

    def refresh(self):
        self.properties.clear()
        catalog = self.catalog.currentData()
        if catalog is not None:
            query = self.search.text().casefold().strip()
            self.properties.addItems([name for name in self.database.properties(catalog) if query in name.casefold()])
        if self.properties.count():
            self.properties.setCurrentRow(0)

    def inspect(self, name):
        self.record = None
        self.temperature.blockSignals(True)
        self.temperature.clear()
        self.description.clear()
        if name:
            try:
                self.record = self.database.read(self.catalog.currentData(), name)
                header = self.record["header"]
                counts = ", ".join(f"{t}: {len(rows):,} rows" for t, rows in self.record["tables"].items())
                self.description.setPlainText(f"{name}\n{header.get('Description') or ''}\n{counts}")
                for temp in tracepro_import.temperatures(self.record):
                    self.temperature.addItem(f"Reference temperature {temp:g} K", temp)
            except (ValueError, TypeError) as exc:
                self.description.setPlainText(str(exc))
        self.temperature.blockSignals(False)
        self.plot()

    def plot(self):
        import json

        self.index.clear()
        self.loss.clear()
        self.index.set_ylabel("Refractive index")
        self.loss.set_ylabel("Absorption (m⁻¹)")
        self.loss.set_xlabel("Wavelength (nm)")
        self.save.setEnabled(False)
        self.reference.setEnabled(self.record is not None)
        if self.record is None:
            self.status.setText("Select a property to inspect.")
        else:
            try:
                values = tracepro_import.material_values(self.record, self.temperature.currentData(),
                                                         assume_no_scattering=True)
                for axis, key in ((self.index, "n"), (self.loss, "absorption")):
                    table = json.loads(values[key])
                    wavelength, value = zip(*table)
                    axis.plot(wavelength, value)
                    # Some source tables cover many decades. Keep their original samples visible.
                    if wavelength[-1] / wavelength[0] > 100:
                        axis.set_xscale("log")
                self.status.setText("Supported approximation at a fixed temperature with zero bulk scattering.")
                self.save.setEnabled(self.assumption.isChecked())
            except (KeyError, TypeError, ValueError) as exc:
                self.status.setText(str(exc))
                self.plot_raw_reference()

        self.canvas.draw_idle()

    def plot_raw_reference(self):
        """Plot raw rows as samples. Angular, side and polarization dimensions remain intact."""
        import numpy as np

        rows = self.record["tables"].get("data", [])
        if not rows:
            return
        modes = {"source": ("Emissivity", "PolarAngle"), "surface": ("S-SpecRefl", "IncidentAngle"),
                 "bulk": ("Index-real", "Index-imag")}
        kind = self.record["kind"]
        if kind not in modes:
            return
        for axis in (self.index, self.loss):
            axis.set_xscale("linear")
        for axis, key in zip((self.index, self.loss), modes[kind]):
            samples = [[r["Wavelength"], r[key]] for r in rows
                       if r.get("Wavelength") is not None and r.get(key) is not None
                       and (self.temperature.currentData() is None or r.get("Temperature") == self.temperature.currentData())]
            axis.set_ylabel(key + " (stored)")
            if samples:
                values = np.asarray(samples, float)
                axis.scatter(values[:, 0], values[:, 1], s=5, alpha=.45)
        self.loss.set_xlabel("Wavelength (stored µm)")

    def save_reference(self):
        import json
        from pathlib import Path

        if self.record is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save local reference record", "", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps({"schema": 1, "compatibility": "reference",
                                                  "record": self.record}, indent=2), encoding="utf-8")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot save reference", str(exc))

    def import_selected(self):
        catalog = self.catalog.currentData()
        temperature = self.temperature.currentData()
        names = {name.casefold() for name in (*optical_library.builtin_names(), *optical_library.user_library())}
        imported, skipped = [], []
        for item in self.properties.selectedItems():
            original = item.text()
            try:
                record = self.database.read(catalog, original)
                values = tracepro_import.material_values(record, temperature,
                                                         assume_no_scattering=self.assumption.isChecked())
                base = f"{catalog.name} / {original}"
                name = base
                suffix = 2
                while name.casefold() in names:
                    name = f"{base} ({suffix})"
                    suffix += 1
                optical_library.save_user_material(name, values)
                names.add(name.casefold())
                imported.append(name)
            except (OSError, ValueError, TypeError) as exc:
                skipped.append(f"{original}: {exc}")
        QMessageBox.information(self, "Import summary", f"Imported {len(imported)} material(s). "
                                f"Skipped {len(skipped)}.\n" + "\n".join(skipped[:12]))
