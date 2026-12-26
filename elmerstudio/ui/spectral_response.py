"""Optical library tab and a Results-level action for linear spectral response."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from ..core import dose_nodes as DN
from ..core.dose import distribution_notice
from ..core.spectral_response import (QUANTITIES, RELATIVE, ResponseLibrary, ResponseProfile, ResponseResult,
                                      evaluate_response)
from .spectral_editor import SpectralEditor
from .import_review import review_import
from .scientific_plot import scientific_axes
from .property_tree import PropertyEntry, PropertyTree, property_import_button

_PHOTOCHEMICAL = {"quantum_yield", "absorption_share", "cross_section", "molar_napierian", "molar_decadic"}
_AXIS_LABELS = {"relative_energy": "Energy sensitivity", "relative_photon": "Photon sensitivity",
                "molar_decadic": "Decadic molar absorptivity", "molar_napierian": "Napierian molar absorptivity",
                "quantum_yield": "Quantum yield", "absorption_share": "Absorbed power share"}


_FIELDS = (
    ("name", "Name"), ("category", "Category"), ("description", "Description"),
    ("applicability", "Applicable substance, process or detector"),
    ("source", "Data source"), ("reference", "Scientific reference"), ("conditions", "Calibration conditions"),
    ("provenance", "Provenance"), ("license", "License or redistribution terms"), ("uncertainty", "Uncertainty"),
)
_ERRORS = (ValueError, TypeError, KeyError, OSError, sqlite3.Error)


class ResponseEditor(QDialog):
    def __init__(self, parent, profile=None):
        super().__init__(parent)
        self.setWindowTitle("Spectral Response Profile")
        self.resize(600, 650)
        self.profile = profile
        self.samples = profile.samples if profile else ()
        layout = QVBoxLayout(self)
        content = QWidget()
        form = QFormLayout(content)
        scroller = QScrollArea()
        scroller.setWidgetResizable(True)
        scroller.setWidget(content)
        layout.addWidget(scroller)
        self.fields = {}
        for key, label in _FIELDS:
            value = getattr(profile, key) if profile else ""
            self.fields[key] = QLineEdit(value)
            form.addRow(label, self.fields[key])
        self.kind = QComboBox()
        for key, (name, _) in QUANTITIES.items():
            self.kind.addItem(name, key)
        if profile:
            self.kind.setCurrentIndex(self.kind.findData(profile.quantity))
        self.units = QComboBox()
        self.kind.currentIndexChanged.connect(self._set_units)
        self._set_units(self.kind.currentIndex())
        if profile:
            self.units.setCurrentText(profile.units)
        form.addRow("Physical quantity", self.kind)
        form.addRow("Ordinate units", self.units)
        self.reference = QLineEdit(str(profile.reference_nm) if profile and profile.reference_nm is not None else "")
        form.addRow("Reference wavelength (nm)", self.reference)
        self.limits = QLineEdit(" ".join(map(str, profile.valid_nm)) if profile else "")
        self.limits.setPlaceholderText("Defaults to the table interval")
        form.addRow("Validity limits (nm)", self.limits)
        self.normalization = QComboBox()
        self.normalization.addItem("Use tabulated values", "tabulated")
        self.normalization.addItem("Scale to unity at the reference wavelength", "unity_at_reference")
        if profile:
            self.normalization.setCurrentIndex(self.normalization.findData(profile.normalization))
        form.addRow("Normalization", self.normalization)
        self.interpolation = QComboBox()
        self.interpolation.addItem("Linear", "linear")
        self.interpolation.addItem("Log-linear ordinate (positive values)", "log_linear")
        if profile:
            self.interpolation.setCurrentIndex(self.interpolation.findData(profile.interpolation))
        form.addRow("Interpolation", self.interpolation)
        self.table_button = QPushButton()
        self._show_table_count()
        self.table_button.clicked.connect(self.edit_table)
        form.addRow("Wavelength, value", self.table_button)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.validate_profile)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _set_units(self, _):
        _, allowed = QUANTITIES[self.kind.currentData()]
        self.units.clear()
        self.units.setEditable(not allowed)
        self.units.addItems(allowed)

    def _show_table_count(self):
        self.table_button.setText(f"Edit spectral table ({len(self.samples)} rows)…")

    def edit_table(self):
        editor = SpectralEditor("Response", json.dumps(self.samples), self.units.currentText(), self, table_only=True,
                                log_interpolation=self.interpolation.currentData() == "log_linear")
        if editor.exec():
            self.samples = json.loads(editor.value())
            self._show_table_count()

    def validate_profile(self):
        try:
            updates = {k: field.text().strip() for k, field in self.fields.items()}
            updates.update(quantity=self.kind.currentData(), units=self.units.currentText().strip(),
                           samples=self.samples, normalization=self.normalization.currentData(),
                           interpolation=self.interpolation.currentData(),
                           reference_nm=float(self.reference.text()) if self.reference.text().strip() else None,
                           valid_nm=tuple(map(float, self.limits.text().split())) if self.limits.text().strip() else None)
            if self.profile:
                self.profile = replace(self.profile, **updates, revision=self.profile.revision+1)
            else:
                self.profile = ResponseProfile(**updates)
        except _ERRORS as exc:
            self.notice.setText(str(exc))
            return
        self.accept()


class ResponseLibraryPanel(QWidget):
    def __init__(self, parent=None, library=None, *, quantities=None):
        super().__init__(parent)
        self.library = library if library is not None else ResponseLibrary()
        self.quantities = quantities
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="Search names, categories or applicability")
        layout.addWidget(self.search)
        content = QSplitter()
        self.list = PropertyTree()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        content.addWidget(self.list)
        self.figure = Figure(layout="constrained")
        self.axes = self.figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.figure)
        content.addWidget(self.canvas)
        content.setStretchFactor(1, 2)
        layout.addWidget(content, 1)
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        buttons = QHBoxLayout()
        for name, slot in (("New…", self.new), ("Load Example…", self.example), ("Edit revision…", self.edit), ("Duplicate…", self.duplicate),
                           ("Export revision…", self.export_record)):
            button = QPushButton(name)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        formats = [("Response revision (JSON)…", self.import_record)]
        if quantities is None:
            formats.extend((("CIE photopic response (CSV)…", self.import_cie),
                            ("CIE scotopic response (CSV)…", lambda: self.import_cie(scotopic=True)),
                            ("Setlow TUV naked DNA response (TXT)…", self.import_setlow)))
        else:
            formats.append(("Aqueous hydrogen peroxide references…", self.import_peroxide))
        buttons.addWidget(property_import_button(self, formats))
        layout.addLayout(buttons)
        self.search.textChanged.connect(self.list.filter)
        self.list.itemSelectionChanged.connect(self.preview)
        self.refresh()

    def selected(self):
        return [self.records[item.data(0, Qt.UserRole)] for item in self.list.selectedItems()]

    def refresh(self):
        try:
            self.records = {f"{p.profile_id}:{p.revision}": p for p in self.library.records()
                            if (p.quantity not in _PHOTOCHEMICAL if self.quantities is None
                                else p.quantity in self.quantities)}
            self.list.rebuild(
                [PropertyEntry(key, f"{p.name} · rev {p.revision}",
                               (p.category or QUANTITIES[p.quantity][0],),
                               f"{p.applicability} {p.description}")
                 for key, p in self.records.items()], self.search.text())
        except _ERRORS as exc:
            self.info.setText(str(exc))

    def preview(self):
        self.axes.clear()
        selected = self.selected()
        self.axes.set_visible(bool(selected))
        if selected:
            first = selected[0]
            try:
                for p in selected[:6]:
                    if (p.quantity, p.units, p.normalization) != (first.quantity, first.units, first.normalization):
                        raise ValueError("Compare compatible physical quantities, units and normalization conventions.")
                    if p.normalization == "unity_at_reference" and p.reference_nm != first.reference_nm:
                        raise ValueError("Compare unity-normalized profiles at the same reference wavelength.")
                    lo, hi = p.valid_nm
                    wl = np.unique(np.r_[lo, [x for x, _ in p.samples if lo < x < hi], hi])
                    wl = np.union1d(wl, np.linspace(lo, hi, 200)) if p.interpolation == "log_linear" else wl
                    self.axes.plot(wl, p.evaluate(wl), label=f"{p.name} · rev {p.revision}")
                ordinate = _AXIS_LABELS.get(first.quantity, QUANTITIES[first.quantity][0])
                self.axes.set(xlabel="Wavelength (nm)", ylabel=f"{ordinate}\n({first.units})")
                scientific_axes(self.axes)
                if len(selected) > 1:
                    self.axes.legend(fontsize=8)
                notes = [first.category, first.description, first.applicability, first.conditions, first.source,
                         first.reference, first.provenance, first.license, first.uncertainty]
                if first.quantity not in RELATIVE:
                    notes.insert(0, "Reference profile. Requires a physical response model for evaluation.")
                self.info.setText(" · ".join(n for n in notes if n))
            except ValueError as exc:
                self.info.setText(str(exc))
        else:
            self.info.setText("Select a response profile to inspect it." if self.records else
                              "Create a profile, import a revision, or load a synthetic example.")
        self.canvas.draw_idle()

    def _single(self):
        records = self.selected()
        if len(records) != 1:
            self.info.setText("Select one profile revision.")
            return None
        return records[0]

    def _edit(self, profile=None, *, duplicate=False):
        try:
            editor = ResponseEditor(self, profile)
            if profile is None and self.quantities:
                editor.kind.setCurrentIndex(editor.kind.findData(self.quantities[0]))
            if duplicate:
                editor.fields["name"].setText(profile.name + " (copy)")
            if editor.exec():
                if duplicate:
                    saved = self.library.save(replace(editor.profile, profile_id="", revision=1))
                else:
                    saved = self.library.save(editor.profile, previous_revision=profile.revision if profile else None)
                self.search.clear()
                self.refresh()
                key = f"{saved.profile_id}:{saved.revision}"
                if key in self.list.items:
                    self.list.select_key(key)
        except _ERRORS as exc:
            self.info.setText(str(exc))

    def new(self):
        self._edit()

    def example(self):
        if self.quantities:
            profile = ResponseProfile("Synthetic absorption attribution", "absorption_share", "1",
                                      ((200, .2), (800, .2)), applicability="Synthetic absorber",
                                      conditions="Illustrative spatially uniform attribution",
                                      source="ElmerStudio example")
        else:
            profile = ResponseProfile("Synthetic relative sensitivity", "relative_energy", "1",
                                      ((200, .5), (300, 1.), (500, .25), (800, 0.)),
                                      description="Illustrative curve for learning the spectral workflow.",
                                      applicability="Synthetic demonstration only", source="ElmerStudio example")
        self._edit(profile, duplicate=True)

    def _import_profiles(self, profiles):
        prior = {(p.profile_id, p.revision): p for p in self.library.records()}
        lines = []
        for profile in profiles:
            existing = prior.get((profile.profile_id, profile.revision))
            if existing is not None and existing.digest() != profile.digest():
                raise ValueError(f"{profile.name}: the existing revision has different content.")
            status = "Already present" if existing is not None else "New"
            low, high = profile.valid_nm
            lines.extend((f"{status} · {profile.name}", f"{QUANTITIES[profile.quantity][0]} ({profile.units}) · "
                          f"{low:g}–{high:g} nm · {len(profile.samples)} samples", profile.reference,
                          profile.license, ""))
        if review_import(self, lines):
            inserted, unchanged = self.library.import_revisions(profiles)
            profile = profiles[0]
            self.search.clear()
            self.list.set_view("all")
            self.refresh()
            if f"{profile.profile_id}:{profile.revision}" in self.list.items:
                self.list.select_key(f"{profile.profile_id}:{profile.revision}")
            self.info.setText(f"Imported {inserted} · {unchanged} already present. " + self.info.text())

    def import_cie(self, *, scotopic=False):
        from ..core.response_import import cie_photopic, cie_scotopic

        variant = "scotopic" if scotopic else "photopic"
        path, _ = QFileDialog.getOpenFileName(self, f"Import official CIE {variant} CSV", "", "CSV (*.csv)")
        if path:
            try:
                self._import_profiles(((cie_scotopic if scotopic else cie_photopic)(path),))
            except _ERRORS as exc:
                self.info.setText(str(exc))

    def import_setlow(self):
        from ..core.response_import import setlow_tuv

        path, _ = QFileDialog.getOpenFileName(self, "Import Setlow TUV Response", "", "Tables (*.txt);;All files (*)")
        if path:
            try:
                self._import_profiles((setlow_tuv(path),))
            except _ERRORS as exc:
                self.info.setText(str(exc))

    def import_peroxide(self):
        from ..core.response_import import aqueous_peroxide_profiles

        try:
            self._import_profiles(aqueous_peroxide_profiles())
        except _ERRORS as exc:
            self.info.setText(str(exc))

    def edit(self):
        if (profile := self._single()) is not None:
            self._edit(profile)

    def duplicate(self):
        if (profile := self._single()) is not None:
            self._edit(profile, duplicate=True)

    def import_record(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import Response Profile", "", "Profile JSON (*.json)")
        if path:
            try:
                profile = ResponseProfile.from_snapshot(json.loads(Path(path).read_text(encoding="utf-8")))
                if self.quantities is None and profile.quantity in _PHOTOCHEMICAL:
                    raise ValueError("Import this property from the Photochemical tab.")
                if self.quantities is not None and profile.quantity not in self.quantities:
                    raise ValueError("Import this property from the Spectral Responses tab.")
                self._import_profiles((profile,))
            except _ERRORS as exc:
                self.info.setText(str(exc))

    def export_record(self):
        if (profile := self._single()) is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Response Profile", "response-profile.json", "Profile JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(profile.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                self.info.setText(str(exc))


class ResponseDialog(QDialog):
    def __init__(self, parent, dose, previous=None, map_previous=None):
        super().__init__(parent)
        self.setWindowTitle("Apply Spectral Response")
        layout = QVBoxLayout(self)
        summary = QLabel(f"Physical dose {dose.identity()[:8]} · {len(dose.wavelengths_nm)} calculation wavelengths")
        layout.addWidget(summary)
        form = QFormLayout()
        self.profile = QComboBox()
        self.profile.addItem("Unweighted conversion to photon count", None)
        for p in sorted(ResponseLibrary().records(), key=lambda r: (r.name.casefold(), -r.revision)):
            if p.quantity in RELATIVE:
                self.profile.addItem(f"{p.name} · rev {p.revision}", p)
        form.addRow("Response profile", self.profile)
        layout.addLayout(form)
        if self.profile.count() == 1:
            layout.addWidget(QLabel("Create relative profiles in Optical Property Library → Spectral Responses."))
        self.physical = QCheckBox("Input spectrum represents physical radiation without prior response weighting")
        self.approximate = QCheckBox("Use calculation wavelengths to approximate finite bands")
        self.approximate.setVisible(dose.metadata.get("band_edges_nm") is not None
                                    or dose.metadata.get("bandwidths_nm") is not None)
        layout.addWidget(self.physical)
        layout.addWidget(self.approximate)
        if previous:
            saved = QLabel(f"Saved response · {previous.metadata['quantity']} ({previous.metadata['unit']})"
                           f" · source dose {previous.metadata['source_dose'][:8]}")
            saved.setWordWrap(True)
            layout.addWidget(saved)
            export = QPushButton("Export Saved Response…")
            export.clicked.connect(lambda: export_response(self, previous))
            layout.addWidget(export)
            if map_previous and previous.metadata["source_metadata"]["request"]["mode"] != "lagrangian":
                field = QPushButton("Map Saved Response")
                field.clicked.connect(self.reject)
                field.clicked.connect(map_previous)
                layout.addWidget(field)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = buttons.button(QDialogButtonBox.Ok)
        ok.setText("Evaluate")
        ok.setEnabled(False)

        def update():
            ok.setEnabled(self.physical.isChecked() and (self.approximate.isHidden() or self.approximate.isChecked()))

        self.physical.toggled.connect(update)
        self.approximate.toggled.connect(update)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def export_response(parent, result):
    name, _ = QFileDialog.getSaveFileName(parent, "Export Spectral Response", "response.npz",
                                         "Batch array (*.npz);;CSV and report (*.csv);;JSON report (*.json)")
    if name:
        try:
            result.export(name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(parent, "Export Spectral Response", str(exc))


def open_response(workbench, node):
    """Evaluate on a worker and publish a separate, project-portable response."""
    window = workbench.w
    if window.busy():
        raise ValueError("Wait for the current job before evaluating spectral response.")
    dose = workbench.result(node)
    folder = DN.folder(window.workdir, node)
    path = folder / "response.npz"
    previous = ResponseResult.load(path) if path.is_file() else None
    def map_previous():
        from .dose_field import draw_field

        try:
            values, _ = previous.values()
            info = previous.metadata
            draw_field(window, node, info["source_metadata"], previous.observations,
                       values, f"{info['quantity']} ({info['unit']})")
        except (ValueError, OSError, KeyError) as exc:
            window.messages.add(str(exc), "error", node=node)
            window.dock_msg.show()

    try:
        dialog = ResponseDialog(window, dose, previous, map_previous)
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read the spectral response library: {exc}") from exc
    if not dialog.exec():
        return
    profile, centres = dialog.profile.currentData(), dialog.approximate.isChecked()
    population = analysis_population(node, dose.metadata)

    def produce():
        return evaluate_response(dose, profile, physical_spectrum_confirmed=True, use_band_centres=centres,
                                 **population)

    def report(result):
        show_spectral_comparison(window, node, dose, result)

    publish_analysis(window, node, path, "Spectral Response", produce, report)


def publish_analysis(window, node, path, title, produce, present):
    """Publish a complete derivative without replacing the source or an earlier successful result."""
    original = window.model
    temporary = path.parent / (uuid4().hex + ".part")

    def work(_emit):
        result = produce()
        result.save(temporary)
        return result

    def done(result):
        try:
            if worker.cancelled or window.model is not original or window.model.by_tag(node.tag) is not node:
                return
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        window.dirty = True
        window._update_title()
        window.tree.refresh(select=node)
        window.messages.add(f"{node.label}: {title} saved for the selected source.", node=node)
        present(result)

    window._start_job(work, title, done, node=node)
    worker = window.job
    worker.dose_tag = node.tag
    worker.postprocessing_job = True
    worker.keep_cancelled_result = True


def analysis_population(node, source_metadata):
    if source_metadata["request"]["mode"] != "lagrangian":
        return dict(population="all", outlets=())
    population = node.get("population", "all")
    outlets = tuple(map(int, (node.get("outlets") or "").split())) if population == "outlet" else ()
    return dict(population=population, outlets=outlets)


def show_spectral_comparison(window, node, dose, result):
    info = result.metadata
    stats = result.statistics()
    physical = dose.statistics(population=stats["population"], outlets=info.get("statistics_outlets", ()))
    rows = [["Quantity", info["quantity"]], ["Unit", info["unit"]], ["Source dose", info["source_dose"]],
            ["Optical run/case", info["optical_identity"]], ["Evaluation", info["evaluation"]],
            ["Population weight", stats["population_weight"]], ["Population mean", stats["mean"]],
            ["Optical batch SE of mean", stats["mean_optical_se"]], ["Uncertainty scope", info["uncertainty"]]]
    if notice := distribution_notice(stats):
        rows.insert(0, ["Population status", notice])
    from ..core.dose import select_population

    selected, _, _ = select_population(result.observations, dose.metadata["request"]["mode"],
                                        population=stats["population"], outlets=info.get("statistics_outlets", ()))
    weights = result.observations["weight"][selected]
    if weights.sum() > 0:
        weights = weights / weights.sum()
        physical_bands = dose.batches[..., selected].mean(axis=0) @ weights
        response_bands = result.batches[..., selected].mean(axis=0) @ weights
        for wl, a, b in zip(info["wavelengths_nm"], physical_bands, response_bands):
            rows.append([f"{wl:g} nm · physical ({physical['unit']}) / response ({info['unit']})", f"{a:.6g} / {b:.6g}"])
    rows += [[f"{wl:g} nm · conversion factor", weight]
             for wl, weight in zip(info["wavelengths_nm"], info["factors"])]
    window.table.show_table("Spectral Response", ["Quantity", "Value"],
                            [[k, "Unavailable" if v is None else v] for k, v in rows], compact=True)
    window.dock_table.show()
    window.dock_table.raise_()
    from .distribution_plot import show_distributions
    show_distributions(window.plot1d, [("Physical exposure", physical), ("Spectral response", stats)])
    window.plot1d.draw()
    window.central.setCurrentIndex(0)
    window.gstack.setCurrentIndex(1)
