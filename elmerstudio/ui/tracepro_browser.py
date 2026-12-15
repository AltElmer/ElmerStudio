"""Browse an external catalog without writing back to it."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core import optical_library, optical_profiles, tracepro_import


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
        self.weighting = QComboBox()
        self.weighting.addItem("Discrete line weights", "lines")
        self.weighting.addItem("Piecewise-linear spectral density", "density")
        self.angular = QComboBox()
        for title, value in (("Lambertian hemisphere", "Lambertian"), ("Collimated surface normal", "normal"),
                             ("Uniform hemisphere", "isotropic")):
            self.angular.addItem(title, value)
        mapping = QHBoxLayout()
        mapping.addWidget(self.weighting)
        mapping.addWidget(self.angular)
        layout.addLayout(mapping)
        self.weighting.currentIndexChanged.connect(self.plot)
        self.angular.currentIndexChanged.connect(self.plot)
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
        self.assumption.blockSignals(True)
        self.assumption.setChecked(False)
        self.assumption.blockSignals(False)
        kind = self.catalog.currentData().kind if self.catalog.currentData() else ""
        self.assumption.setText({
            "bulk": "Use the selected reference temperature and assume zero bulk scattering",
            "surface": "Apply the scalar partition symmetrically at all incidence angles",
            "source": "Confirm physical emitted radiation and apply the selected spectral and angular interpretation",
        }.get(kind, "Reference only"))
        self.weighting.setVisible(kind == "source")
        self.angular.setVisible(kind == "source")
        self.save.setText("Import selected " + {"bulk": "materials", "surface": "surfaces", "source": "sources"}.get(kind, "properties"))
        self.temperature.blockSignals(True)
        self.temperature.clear()
        self.description.clear()
        if name:
            try:
                self.record = self.database.read(self.catalog.currentData(), name)
                header = self.record["header"]
                counts = ", ".join(f"{t}: {len(rows):,} rows" for t, rows in self.record["tables"].items())
                warning = self.database.duplicate_surface_warning(self.catalog.currentData(), self.record)
                self.description.setPlainText(f"{name}\n{header.get('Description') or ''}\n{counts}"
                                              + (f"\n{warning}" if warning else ""))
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
                values, note = self.convert(self.record, True)
                kind = self.record["kind"]
                axes = ((self.index, "n", "Refractive index"), (self.loss, "absorption", "Absorption (m⁻¹)"))
                if kind == "surface":
                    axes = tuple((self.index, key, "Incident power fraction") for key in
                                 ("specular", "transmission", "absorption"))
                elif kind == "source":
                    axes = ((self.index, "spectrum", self.weighting.currentText()),)
                for axis, key, label in axes:
                    raw = json.loads(values[key])
                    if isinstance(raw, list):
                        wavelength, value = zip(*raw)
                        axis.plot(wavelength, value, label=key)
                        if wavelength[-1] / wavelength[0] > 100:
                            axis.set_xscale("log")
                    elif isinstance(raw, dict):
                        axis.scatter(raw["range_nm"][0], float(raw["formula"]), label=key)
                    else:
                        axis.axhline(raw, label=key)
                    axis.set_ylabel(label)
                if kind in ("surface", "source"):
                    self.index.legend()
                self.status.setText(note)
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

    def convert(self, record, confirmed):
        temp = self.temperature.currentData()
        kind = record["kind"]
        if kind == "bulk":
            return (tracepro_import.material_values(record, temp, assume_no_scattering=confirmed),
                    "Supported approximation at a fixed temperature with zero bulk scattering.")
        if kind == "surface":
            return (tracepro_import.surface_profile(record, temp, confirm_scalar=confirmed),
                    "Absolute scalar table. Transmitting bands require index matching. Verify applicability to your angles.")
        if kind == "source":
            return (tracepro_import.source_profile(record, temp, interpretation=self.weighting.currentData(),
                                                   angular=self.angular.currentData(), confirm_physical=confirmed),
                    "User-defined source mapping. Enter physical power in the model and inspect the resulting study bands.")
        raise ValueError("Reference only: no active mapping for this catalog family.")

    def import_selected(self):
        catalog = self.catalog.currentData()
        if catalog.kind == "bulk":
            names = {name.casefold() for name in (*optical_library.builtin_names(), *optical_library.user_library())}
        else:
            names = {name.casefold() for name in (*optical_profiles.builtin_profiles(catalog.kind),
                                                  *optical_profiles.user_profiles()[catalog.kind])}
        imported, skipped = [], []
        for item in self.properties.selectedItems():
            original = item.text()
            try:
                record = self.database.read(catalog, original)
                values, note = self.convert(record, self.assumption.isChecked())
                base = f"{catalog.name} / {original}"
                name = base
                suffix = 2
                while name.casefold() in names:
                    name = f"{base} ({suffix})"
                    suffix += 1
                if catalog.kind == "bulk":
                    optical_library.save_user_material(name, values)
                else:
                    optical_profiles.save_profile(catalog.kind, name, values, provenance=note,
                                                  catalog=catalog.name,
                                                  origin={"format": "TracePro SQLite", "original": record,
                                                          "temperature_K": self.temperature.currentData()})
                names.add(name.casefold())
                imported.append(name)
            except (OSError, ValueError, TypeError) as exc:
                skipped.append(f"{original}: {exc}")
        QMessageBox.information(self, "Import summary", f"Imported {len(imported)} properties. "
                                f"Skipped {len(skipped)}.\n" + "\n".join(skipped[:12]))
