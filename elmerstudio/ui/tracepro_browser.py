"""Browse an external catalog without writing back to it."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QDoubleSpinBox, QProgressDialog,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core import optical_catalog, optical_library, optical_profiles, tracepro_import


class TraceProBrowser(QDialog):
    def __init__(self, database, parent=None, *, kind=None, diagnostics=False):
        super().__init__(parent)
        self.database = database
        self.native = isinstance(database, optical_catalog.NativeCatalog)
        self.catalog_kind = kind
        self.last_created = None
        self.setWindowTitle("Optical Import Management" if diagnostics else
                            "Local optical catalog" if self.native else "Import optical catalog")
        self.resize(1000, 640)
        layout = QVBoxLayout(self)
        self.catalog = QComboBox()
        if self.native:
            self.catalog.addItem("All local catalogs", None)
        for catalog in database.catalogs():
            if kind is not None and catalog.kind != kind:
                continue
            self.catalog.addItem(f"{catalog.kind.title()} / {catalog.name}", catalog)
        layout.addWidget(self.catalog)
        self.search = QLineEdit(placeholderText="Search this catalog")
        layout.addWidget(self.search)
        self.filter_status = QComboBox()
        self.filter_status.addItem("Available for conversion", ("Conditional", "Qualified"))
        for title in ("Qualified", "Conditional", "Reference only", "Invalid"):
            self.filter_status.addItem(title, title)
        self.filter_status.addItem("All records and diagnostics", "")
        self.wavelength = QDoubleSpinBox()
        self.wavelength.setRange(0, 1e9)
        self.wavelength.setSuffix(" nm")
        self.wavelength.setSpecialValueText("Any stored wavelength")
        if self.native:
            filters = QHBoxLayout()
            filters.addWidget(self.filter_status)
            filters.addWidget(self.wavelength)
            layout.addLayout(filters)
            self.filter_status.currentIndexChanged.connect(self.refresh)
            self.wavelength.valueChanged.connect(self.refresh)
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
        if not self.native:
            bulk = QPushButton("Save to local catalog…")
            bulk.clicked.connect(self.bulk_import)
            actions.addWidget(bulk)
        if diagnostics and self.native:
            convert = QPushButton("Build Native Properties…")
            convert.clicked.connect(self.build_native)
            actions.addWidget(convert)
        self.save.setVisible(not diagnostics)
        actions.addStretch(1)
        actions.addWidget(self.save)
        layout.addLayout(actions)
        self.catalog.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)
        self.properties.currentItemChanged.connect(lambda item, _: self.inspect(item))
        self.temperature.currentIndexChanged.connect(self.plot)
        self.assumption.toggled.connect(self.plot)
        self.record = None
        self.refresh()

    def refresh(self):
        self.properties.clear()
        catalog = self.catalog.currentData()
        if catalog is not None or self.native:
            query = self.search.text().casefold().strip()
            if self.native:
                status = self.filter_status.currentData()
                for row in self.database.entries(catalog, search=query, status=status,
                                                 wavelength=self.wavelength.value() or None, kind=self.catalog_kind):
                    label = f"{row['catalog']} / " if catalog is None else ""
                    item = QListWidgetItem(f"{label}{row['name']} · {row['status']}")
                    item.setData(Qt.UserRole, row)
                    item.setToolTip(row["reason"])
                    self.properties.addItem(item)
            else:
                self.properties.addItems([name for name in self.database.properties(catalog) if query in name.casefold()])
        if self.properties.count():
            self.properties.setCurrentRow(0)

    def inspect(self, item):
        self.record = None
        self.assumption.blockSignals(True)
        self.assumption.setChecked(False)
        self.assumption.blockSignals(False)
        catalog = self._item_catalog(item)
        kind = catalog.kind if catalog else ""
        self.assumption.setText({
            "bulk": "Use the selected reference temperature and assume zero bulk scattering",
            "surface": "Apply the scalar partition symmetrically at all incidence angles",
            "source": "Confirm physical emitted radiation and apply the selected spectral and angular interpretation",
        }.get(kind, "Reference only"))
        self.weighting.setVisible(kind == "source")
        self.angular.setVisible(kind == "source")
        self.save.setText(("Create reusable " if self.native else "Import selected ") + {"bulk": "materials", "surface": "surfaces", "source": "sources"}.get(kind, "properties"))
        self.temperature.blockSignals(True)
        self.temperature.clear()
        self.description.clear()
        if item is not None:
            try:
                row = item.data(Qt.UserRole)
                name = row["name"] if self.native else item.text()
                self.record = self._read(item)

                header = self.record["header"]
                counts = ", ".join(f"{t}: {len(rows):,} rows" for t, rows in self.record["tables"].items())
                warning = self.database.duplicate_surface_warning(self.catalog.currentData(), self.record)
                if kind == "source":
                    basis = tracepro_import.source_spectral_basis(self.record)
                    note = {"reference_weighted": "Response-weighted spectrum · reference only",
                            "described_unweighted": "Description identifies unweighted emission · confirm physical provenance",
                            "unknown": "Physical spectral basis undeclared · confirmation required"}[basis]
                    warning = "\n".join(filter(None, (warning, note)))
                self.description.setPlainText(f"{name}\n{header.get('Description') or ''}\n{counts}"
                                              + (f"\n{warning}" if warning else "")
                                              + (f"\n{row['status']} · {row['reason']}" if self.native else ""))
                for temp in tracepro_import.temperatures(self.record):
                    if isinstance(temp, (int, float)):
                        self.temperature.addItem(f"Reference temperature {temp:g} K", temp)
            except (ValueError, TypeError) as exc:
                self.description.setPlainText(str(exc))
        self.temperature.blockSignals(False)
        self.plot()

    def plot(self):
        import json
        import numpy as np
        from ..core.optics import spectral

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
                        if kind == "source" and self.weighting.currentData() == "lines":
                            axis.stem(wavelength, value, label=key)
                        else:
                            axis.plot(wavelength, value, label=key)
                        if wavelength[-1] / wavelength[0] > 100:
                            axis.set_xscale("log")
                    elif isinstance(raw, dict):
                        lo, hi = raw["range_nm"]
                        wavelengths = np.linspace(lo, hi, 200 if lo < hi else 1)
                        axis.plot(wavelengths, spectral(raw, wavelengths, key), "o" if lo == hi else "-", label=key)
                    else:
                        axis.axhline(raw, label=key)
                    axis.set_ylabel(label)
                if kind in ("surface", "source"):
                    self.index.legend()
                self.status.setText(note)
                self.save.setEnabled(self.assumption.isChecked())
            except (KeyError, TypeError, ValueError) as exc:
                self.status.setText(str(exc))
                try:
                    self.plot_raw_reference()
                except (ValueError, TypeError, KeyError):
                    self.status.setText(str(exc) + " The raw values cannot be plotted on these axes.")

        for axis in (self.index, self.loss):
            axis.set_visible(axis.has_data())
        if self.index.get_visible() and not self.loss.get_visible():
            self.index.set_xlabel(self.loss.get_xlabel())
            self.index.tick_params(labelbottom=True)
        else:
            self.index.set_xlabel("")
            self.index.tick_params(labelbottom=False)
        self.canvas.draw_idle()

    def plot_raw_reference(self):
        """Plot raw rows as samples. Angular, side and polarization dimensions remain intact."""
        import numpy as np

        rows = self.record["tables"].get("data", [])
        if not rows:
            return
        modes = {"source": ("Emissivity",), "surface": ("S-SpecRefl", "S-SpecTran"),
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
        if record.get("qualification") in {"Reference only", "Invalid"}:
            raise ValueError(record["qualification"] + " · " + record["qualification_reason"])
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
        items = self.properties.selectedItems()
        if self.native and len(items) != 1:
            self.status.setText("Select one record and review its configuration before creating a reusable property.")
            return
        catalog = self._item_catalog(items[0] if items else None)
        if catalog is None:
            return
        if catalog.kind == "bulk":
            names = {name.casefold() for name in (*optical_library.builtin_names(), *optical_library.user_library())}
        else:
            names = {name.casefold() for name in (*optical_profiles.builtin_profiles(catalog.kind),
                                                  *optical_profiles.user_profiles()[catalog.kind])}
        imported, skipped = [], []
        for item in items:
            original = item.data(Qt.UserRole)["name"] if self.native else item.text()
            try:
                record = self._read(item)
                values, note = self.convert(record, self.assumption.isChecked())
                identity = None
                origin = {"format": "TracePro SQLite", "original": record,
                          "temperature_K": self.temperature.currentData()}
                if self.native:
                    import hashlib
                    import json
                    identity = hashlib.sha256(json.dumps([record["native_id"], origin,
                                                          {k: v for k, v in values.items() if k != "spectral_basis"}],
                                                         sort_keys=True).encode()).hexdigest()
                    current = (optical_library.user_library() if catalog.kind == "bulk"
                               else optical_profiles.user_profiles()[catalog.kind])
                    if any(entry.get("property_id") == identity for entry in current.values()):
                        skipped.append(f"{original}: identical activation already exists.")
                        continue
                base = f"{catalog.name} / {original}"
                name = base
                suffix = 2
                while name.casefold() in names:
                    name = f"{base} ({suffix})"
                    suffix += 1
                if catalog.kind == "bulk":
                    optical_library.save_user_material(name, dict(values, property_id=identity))
                else:
                    optical_profiles.save_profile(catalog.kind, name, values, provenance=note,
                                                  catalog=catalog.name,
                                                  origin=origin, property_id=identity)
                names.add(name.casefold())
                imported.append(name)
                self.last_created = name
            except (OSError, ValueError, TypeError) as exc:
                skipped.append(f"{original}: {exc}")
        QMessageBox.information(self, "Import summary", f"Imported {len(imported)} properties. "
                                f"Skipped {len(skipped)}.\n" + "\n".join(skipped[:12]))


    def _item_catalog(self, item):
        if self.native and item is not None:
            row = item.data(Qt.UserRole)
            return tracepro_import.Catalog(row["kind"], row["catalog"], row["source_table"])
        return self.catalog.currentData()

    def _read(self, item):
        catalog = self._item_catalog(item)
        if self.native:
            row = item.data(Qt.UserRole)
            return self.database.read(catalog, row["name"], record_id=row["id"])
        return self.database.read(catalog, item.text())

    def bulk_import(self):
        import sqlite3
        from PySide6.QtWidgets import QInputDialog

        catalog = self.catalog.currentData()
        mode, ok = QInputDialog.getItem(self, "Scope", "Catalog records",
                                       ["Selected records", "Current catalog", "All catalogs"], 0, False)
        if not ok or catalog is None:
            return
        selection = (None if mode == "All catalogs" else
                     {catalog: self.database.properties(catalog) if mode == "Current catalog" else
                      [item.text() for item in self.properties.selectedItems()]})
        if selection is not None and not selection[catalog]:
            self.status.setText("Select one or more records.")
            return

        class Cancelled(Exception):
            pass

        def run(preview, replace=False):
            progress = QProgressDialog("Checking records…" if preview else "Saving records…", "Cancel", 0, 0, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()

            def update(done, total):
                if done == 1:
                    progress.setMaximum(total)
                progress.setValue(done)
                if progress.wasCanceled():
                    raise Cancelled()

            try:
                return optical_catalog.import_catalog(self.database, selection=selection, dry_run=preview,
                                                      replace=replace, progress=update)
            finally:
                progress.close()

        try:
            result = run(True)
            question = QMessageBox(self)
            question.setWindowTitle("Catalog import preview")
            question.setText("\n".join(f"{key} · {value:,}" for key, value in sorted(result.items())))
            keep = question.addButton("Save new records", QMessageBox.AcceptRole)
            update = (question.addButton("Save and replace conflicts", QMessageBox.ActionRole)
                      if result.get("conflict") else None)
            question.addButton(QMessageBox.Cancel)
            question.exec()
            clicked = question.clickedButton()
            if clicked is not keep and (update is None or clicked is not update):
                return
            result = run(False, replace=clicked is update)
            QMessageBox.information(self, "Native catalog saved",
                                    "\n".join(f"{key} · {value:,}" for key, value in sorted(result.items())))
            self.build_native()
        except Cancelled:
            self.status.setText("Import cancelled. Existing records were preserved.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Catalog import failed", str(exc))

    def build_native(self):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        import sqlite3
        from ..core.property_repository import ConversionPolicy, rebuild_conversions

        options = QDialog(self)
        options.setWindowTitle("Build Native Optical Properties")
        form = QFormLayout(options)
        warning = QLabel("Rebuilds the generated property list with these assumptions. Saved user copies and "
                         "applied project snapshots are preserved.")
        warning.setWordWrap(True)
        form.addRow(warning)
        scattering = QCheckBox("Use zero bulk scattering for compatible materials")
        absorption = QCheckBox("Include dispersion-only records with assumed zero absorption")
        surfaces = QCheckBox("Use supported scalar surface laws on either side")
        spectrum = QComboBox()
        spectrum.addItem("Keep broadband tables in diagnostics", None)
        spectrum.addItem("Treat documented unweighted tables as linear relative density", "density")
        spectrum.addItem("Treat documented unweighted tables as line weights", "lines")
        for box in (scattering, absorption, surfaces, spectrum):
            form.addRow(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(options.accept)
        buttons.rejected.connect(options.reject)
        form.addRow(buttons)
        if not options.exec():
            return
        policy = ConversionPolicy(scattering.isChecked(), absorption.isChecked(), surfaces.isChecked(),
                                  spectrum.currentData())
        progress = QProgressDialog("Converting optical properties…", "Cancel", 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()

        def update(done, total):
            progress.setMaximum(total)
            progress.setValue(done-1)
            return not progress.wasCanceled()

        try:
            result = rebuild_conversions(policy, progress=update)
            summary = "\n".join(f"{key}: {count:,}" for key, count in sorted(result.items())
                                if " diagnostic: " not in key)
            QMessageBox.information(self, "Native library updated", summary)
        except InterruptedError:
            self.status.setText("Conversion cancelled. Existing native properties were preserved.")
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Conversion failed", str(exc))
        finally:
            progress.close()
