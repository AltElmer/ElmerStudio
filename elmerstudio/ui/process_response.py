"""Local calibration editing and fixed-field dose response workflows."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import numpy as np
from PySide6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout)

from ..core import dose_nodes as DN
from ..core.biological_response import BiologicalResult, SurvivalLibrary, SurvivalModel, evaluate_biological
from ..core.dose import UNITS
from ..core.photochemistry import PhotochemicalResult, evaluate_photochemistry
from ..core.spectral_response import ResponseLibrary, ResponseResult
from .dose_field import draw_field
from .import_review import review_import
from .scientific_plot import scientific_axes
from .property_tree import PropertyEntry, PropertyTree, property_import_button
from .spectral_response import analysis_population, export_response, publish_analysis

_FIELDS = (("name", "Calibration name"), ("endpoint", "Endpoint identifier"), ("conditions", "Calibration conditions"),
           ("reference", "Reference"), ("dose_unit", "Exposure units"), ("valid_dose", "Valid exposure interval"),
           ("profile_sha256", "Effective profile SHA-256"), ("d10", "D10 in exposure units"))


class CalibrationEditor(QDialog):
    def __init__(self, parent, model=None):
        super().__init__(parent)
        self.model = model
        self.setWindowTitle("Survival Calibration")
        self.resize(630, 630)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.fields = {}
        defaults = dict(dose_unit="J/m^2", valid_dose=(0, 1), d10="")
        for key, label in _FIELDS:
            value = getattr(model, key) if model else defaults.get(key, "")
            self.fields[key] = QLineEdit(" ".join(map(str, value)) if key == "valid_dose" else
                                         "" if value is None else str(value))
            form.addRow(label, self.fields[key])
        self.profile_picker = QComboBox()
        self.profile_picker.addItem("Select a stored energy-based response revision", None)
        _add_revisions(self.profile_picker, [p for p in ResponseLibrary().records() if p.quantity == "relative_energy"])
        self.profile_picker.currentIndexChanged.connect(self._select_profile)
        form.addRow("Effective spectral calibration", self.profile_picker)
        self.kind = QComboBox()
        self.kind.addItem("Log-linear (D10)", "log_linear")
        self.kind.addItem("Table of exposure and log reduction", "log_reduction")
        self.kind.addItem("Table of exposure and survival fraction", "survival")
        if model and model.kind == "table":
            self.kind.setCurrentIndex(self.kind.findData(model.table_quantity))
        form.addRow("Calibration model", self.kind)
        self.table = QPlainTextEdit()
        self.table.setPlaceholderText("One exposure and response pair per line. Use spaces, tabs or commas.")
        if model and model.samples:
            self.table.setPlainText("\n".join(f"{x:g} {y:g}" for x, y in model.samples))
        layout.addLayout(form)
        layout.addWidget(self.table, 1)
        self.notice = QLabel("Leave the profile fingerprint blank for physical radiant exposure.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.kind.currentIndexChanged.connect(self._toggle)
        self._toggle()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _select_profile(self):
        if (p := self.profile_picker.currentData()) is not None:
            self.fields["profile_sha256"].setText(p.digest())

    def _toggle(self):
        linear = self.kind.currentData() == "log_linear"
        self.table.setEnabled(not linear)
        self.fields["d10"].setEnabled(linear)

    def _save(self):
        try:
            values = {k: w.text().strip() for k, w in self.fields.items()}
            kind = self.kind.currentData()
            table = self.table.toPlainText().splitlines()
            values.update(basis="effective" if values["profile_sha256"] else "physical",
                          valid_dose=tuple(map(float, values["valid_dose"].split())),
                          kind="log_linear" if kind == "log_linear" else "table",
                          table_quantity=kind if kind != "log_linear" else "log_reduction",
                          d10=float(values["d10"]) if kind == "log_linear" else None,
                          samples=() if kind == "log_linear" else [
                              list(map(float, line.replace(",", " ").split())) for line in table if line.strip()])
            self.model = (replace(self.model, **values, revision=self.model.revision + 1)
                          if self.model else SurvivalModel(**values))
        except (ValueError, TypeError) as exc:
            self.notice.setText(str(exc))
            return
        self.accept()


class CalibrationLibraryDialog(QDialog):
    def __init__(self, parent, *, embedded=False):
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(Qt.Widget)
        self.setWindowTitle("Survival Calibration Library")
        self.resize(760, 560)
        self.library = SurvivalLibrary()
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="Search calibrated endpoints or conditions")
        layout.addWidget(self.search)
        body = QSplitter()
        layout.addWidget(body, 1)
        self.models = PropertyTree()
        body.addWidget(self.models)
        figure = Figure(layout="constrained")
        self.axes = figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(figure)
        body.addWidget(self.canvas)
        body.setStretchFactor(1, 2)
        self.view = QComboBox()
        self.view.addItems(["Survival fraction", "Log reduction"])
        layout.addWidget(self.view)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        row = QHBoxLayout()
        for text, callback in (("New…", self.new), ("Load Example…", self.example),
                               ("Edit revision…", self.edit), ("Export JSON…", self.export), ("Close", self.accept)):
            if embedded and text == "Close":
                continue
            button = QPushButton(text)
            button.clicked.connect(callback)
            row.addWidget(button)
        row.addWidget(property_import_button(self, (("Survival calibration (JSON)…", self.load),
                                                    ("Laboratory yeast reference…", self.load_reference))))
        layout.addLayout(row)
        self.models.itemSelectionChanged.connect(self.preview)
        self.view.currentIndexChanged.connect(self.preview)
        self.search.textChanged.connect(self.models.filter)
        self.refresh()

    def selected(self):
        items = self.models.selectedItems()
        return self.records[items[0].data(0, Qt.UserRole)] if items else None

    def refresh(self, select=None):
        self.records = {f"{model.profile_id}:{model.revision}": model for model in self.library.records()}
        self.models.rebuild(
            [PropertyEntry(key, f"{model.name} · rev {model.revision}", (model.endpoint,),
                           f"{model.conditions} {model.reference}")
             for key, model in self.records.items()], self.search.text(), select=select)

    def preview(self):
        model = self.selected()
        self.axes.clear()
        self.axes.set_visible(model is not None)
        self.view.setEnabled(model is not None)
        if model:
            exposure = np.linspace(*model.valid_dose, 200)
            reduction = model.evaluate(exposure)
            survival = self.view.currentIndex() == 0
            self.axes.plot(exposure, 10**(-reduction) if survival else reduction)
            if model.observations:
                x, y = np.asarray(model.observations).T
                self.axes.scatter(x, y if survival else -np.log10(y), s=16, alpha=.7)
            self.axes.set(xlabel=f"Exposure ({model.dose_unit})", ylabel=self.view.currentText())
            scientific_axes(self.axes)
            if survival:
                self.axes.set_ylim(0, 1.02)
            self.detail.setText(f"{model.endpoint} · {model.conditions} · {model.reference}")
        else:
            self.detail.setText("Select a calibration to inspect it." if self.records else
                                "Create or import a survival calibration, or inspect a synthetic example.")
        self.canvas.draw_idle()

    def _edit(self, model, *, example=False):
        try:
            dialog = CalibrationEditor(self, model)
            if dialog.exec():
                result = replace(dialog.model, revision=1) if example else dialog.model
                self.library.save(result, previous_revision=model.revision if model and not example else None)
                self.search.clear()
                self.refresh(f"{result.profile_id}:{result.revision}")
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.detail.setText(str(exc))

    def new(self):
        self._edit(None)

    def example(self):
        self._edit(SurvivalModel("Synthetic survival curve", "illustrative surviving fraction",
                                 "Synthetic demonstration only", d10=10., valid_dose=(0., 40.),
                                 reference="ElmerStudio example"), example=True)

    def edit(self):
        if (model := self.selected()) is not None:
            self._edit(model)

    def _review_calibration(self, model):
        low, high = model.valid_dose
        lines = (model.name, model.endpoint, f"Exposure {low:g}–{high:g} {model.dose_unit}",
                 f"Excitation: {model.excitation_nm:g} nm" if model.excitation_nm is not None else
                 "Excitation wavelength specified by the calibration conditions.",
                 model.conditions, model.reference)
        if review_import(self, lines):
            self.library.import_revisions((model,))
            self.search.clear()
            self.models.set_view("all")
            self.refresh(f"{model.profile_id}:{model.revision}")

    def load_reference(self):
        from ..core.survival_import import yeast_wy499_reference

        try:
            self._review_calibration(yeast_wy499_reference())
        except (ValueError, OSError, sqlite3.Error, TypeError) as exc:
            self.detail.setText(str(exc))

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import Survival Calibration", "", "Calibration JSON (*.json)")
        if path:
            try:
                self._review_calibration(SurvivalModel.from_snapshot(json.loads(Path(path).read_text(encoding="utf-8"))))
            except (ValueError, OSError, sqlite3.Error, TypeError) as exc:
                self.detail.setText(str(exc))

    def export(self):
        if (model := self.selected()) is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Survival Calibration", "calibration.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(model.snapshot(), indent=2, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                self.detail.setText(str(exc))


def _add_revisions(combo, records):
    for p in sorted(records, key=lambda p: (p.name.casefold(), -p.revision)):
        combo.addItem(f"{p.name} · rev {p.revision}", p)


class ProcessDialog(QDialog):
    def __init__(self, workbench, node, mode, dose, previous):
        super().__init__(workbench.w)
        self.setWindowTitle("Biological Response" if mode == "bio" else "Photochemical Response")
        window = workbench.w
        self.mode = mode
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.first = QComboBox()
        self.second = QComboBox()
        self.physical = QCheckBox("Physical spectrum without prior response weighting")
        self.centres = QCheckBox("Approximate finite bands at calculation wavelengths")
        self.effective = QCheckBox("Use saved energy-weighted response for this exact dose")
        self.chem_confirmed = QCheckBox("Species absorption share applies throughout the selected field")
        self.species, self.reaction = QLineEdit(), QLineEdit()
        compatible = (dose.metadata["request"]["quantity"] in ("fluence", "incident") if mode == "bio" else
                      dose.metadata["request"]["quantity"] in ("absorbed_volume", "absorbed_surface"))
        if mode == "bio":
            form.addRow("Survival calibration", self.first)
            form.addRow("RED reference calibration", self.second)
            manage = QPushButton("Survival Calibration Library…")
            manage.clicked.connect(self.manage)
            layout.addWidget(manage)
            layout.addWidget(self.effective)
            self.refresh_models()
        else:
            records = ResponseLibrary().records()
            self.first.addItem("Select quantum yield", None)
            self.second.addItem("Select species absorption share", None)
            _add_revisions(self.first, [r for r in records if r.quantity == "quantum_yield"])
            _add_revisions(self.second, [r for r in records if r.quantity == "absorption_share"])
            form.addRow("Quantum yield", self.first)
            form.addRow("Absorption attribution", self.second)
            form.addRow("Absorbing species", self.species)
            form.addRow("Event counted by yield", self.reaction)
            guidance = QLabel("Use calibrated events per absorbed photon and an independently determined "
                              "spectral share of absorption for the same species.")
            guidance.setWordWrap(True)
            layout.addWidget(guidance)
            library = QPushButton("Optical Property Library…")
            library.clicked.connect(lambda: self._open_profiles(window))
            layout.addWidget(library)
            layout.addWidget(self.chem_confirmed)
            if dose.metadata["band_edges_nm"] is not None or dose.metadata["bandwidths_nm"] is not None:
                layout.addWidget(self.centres)
        layout.addWidget(self.physical)
        if not compatible:
            reason = ("Compute a saved radiant exposure dose to apply a survival model." if mode == "bio" else
                      "Compute absorbed volumetric or absorbed surface energy before estimating chemical response.")
            notice = QLabel(reason, wordWrap=True)
            layout.addWidget(notice)
        if previous:
            tools = QHBoxLayout()
            export = QPushButton("Export Saved Analysis…")
            export.clicked.connect(lambda: export_response(self, previous))
            tools.addWidget(export)
            if previous.metadata["source_metadata"]["request"]["mode"] != "lagrangian":
                show_map = QPushButton("Map Saved Field")
                show_map.clicked.connect(lambda: self._show_map(window, node, previous))
                tools.addWidget(show_map)
                if isinstance(previous, BiologicalResult):
                    log_map = QPushButton("Map Saved Log Reduction")
                    log_map.clicked.connect(lambda: self._show_map(window, node, previous, log_reduction=True))
                    tools.addWidget(log_map)
            layout.addLayout(tools)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        evaluate_button = buttons.button(QDialogButtonBox.Ok)
        evaluate_button.setText("Evaluate")

        def refresh_evaluate():
            evaluate_button.setEnabled(compatible and self.first.currentData() is not None and
                                       (mode == "bio" or self.second.currentData() is not None))

        self.first.currentIndexChanged.connect(refresh_evaluate)
        self.second.currentIndexChanged.connect(refresh_evaluate)
        refresh_evaluate()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _open_profiles(self, window):
        from .optical_library_manager import OpticalLibraryManager

        OpticalLibraryManager(window, response_tab="Photochemical").exec()
        self.first.clear()
        self.second.clear()
        records = ResponseLibrary().records()
        self.first.addItem("Select quantum yield", None)
        self.second.addItem("Select species absorption share", None)
        _add_revisions(self.first, [r for r in records if r.quantity == "quantum_yield"])
        _add_revisions(self.second, [r for r in records if r.quantity == "absorption_share"])

    def manage(self):
        CalibrationLibraryDialog(self).exec()
        self.refresh_models()

    def refresh_models(self):
        models = SurvivalLibrary().records()
        self.first.clear()
        self.second.clear()
        self.first.addItem("Select model", None)
        self.second.addItem("No RED reference", None)
        _add_revisions(self.first, models)
        _add_revisions(self.second, models)

    def _show_map(self, window, node, result, *, log_reduction=False):
        try:
            map_result(window, node, result, log_reduction=log_reduction)
            self.reject()
        except (ValueError, OSError, KeyError) as exc:
            self.setWindowTitle(str(exc))


def map_result(window, node, result, *, log_reduction=False):
    if isinstance(result, BiologicalResult):
        values = result.field("log_reduction" if log_reduction else "survival")
        label = "Modeled log reduction" if log_reduction else "Modeled survival fraction"
    else:
        mean, error = result.values()
        values = error if node.get("show_error") else mean
        label = f"{result.metadata['quantity']} ({result.metadata['unit']})"
        if node.get("show_error"):
            label += " · optical batch SE"
    draw_field(window, node, result.metadata["source_metadata"], result.observations, values, label,
               fraction=isinstance(result, BiologicalResult) and not log_reduction)


def open_process(workbench, node):
    window = workbench.w
    if window.busy():
        raise ValueError("Wait for the current job before computing a response.")
    title, ok = QInputDialog.getItem(window, "Process Response", "Analysis", ["Biological", "Photochemical"], 0, False)
    if not ok:
        return
    biological = title == "Biological"
    dose = workbench.result(node)
    folder = DN.folder(window.workdir, node)
    path = folder / ("biological.npz" if biological else "photochemical.npz")
    loader = BiologicalResult if biological else PhotochemicalResult
    try:
        previous = loader.load(path) if path.exists() else None
        dialog = ProcessDialog(workbench, node, "bio" if biological else "chem", dose, previous)
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read the calibration library: {exc}") from exc
    if not dialog.exec():
        return
    first, second = dialog.first.currentData(), dialog.second.currentData()
    if first is None or (not biological and second is None):
        raise ValueError("Select all required calibration profiles.")
    physical = dialog.physical.isChecked()
    population = analysis_population(node, dose.metadata)
    if biological:
        source = dose
        if dialog.effective.isChecked():
            response_path = folder / "response.npz"
            if not response_path.is_file():
                raise ValueError("Evaluate an energy-weighted spectral response for this dose first.")
            source = ResponseResult.load(response_path)
            if source.metadata["source_dose"] != dose.identity():
                raise ValueError("The saved spectral response belongs to an older physical dose.")

        def produce():
            return evaluate_biological(source, first, reference_model=second, physical_spectrum_confirmed=physical,
                                       **population)
    else:
        if not dialog.chem_confirmed.isChecked():
            raise ValueError("Confirm that the independently established absorption share applies to the observation field.")
        centres = dialog.centres.isChecked()
        species, reaction = dialog.species.text(), dialog.reaction.text()

        def produce():
            return evaluate_photochemistry(dose, first, second, species=species, reaction=reaction,
                                           physical_spectrum_confirmed=physical, use_band_centres=centres)

    publish_analysis(window, node, path, title + " Response", produce,
                     lambda result: present_result(window, node, result))


def present_result(window, node, result):
    info = result.metadata
    report = result.statistics()
    rows = [["Physical dose", info["source_metadata"]["result_id"]],
            ["Optical run/case", info["source_metadata"]["optical_identity"]]]
    if isinstance(result, BiologicalResult):
        calibration = result.model
        rows += [["Calibration", f"{calibration.name} · rev {calibration.revision}"],
                 ["Calibration dose basis", calibration.basis], ["Calibration dose unit", calibration.dose_unit],
                 ["RED unit", report["red_unit"]], ["Assumptions", info["assumptions"]]]
        rows += [[f"Outlet {key} · modeled log reduction", value["log_reduction"]]
                 for key, value in result.outlet_statistics().items()]
        fig = window.plot1d.fig
        fig.clear()
        a, b = fig.subplots(1, 2)
        models = [calibration] + ([result.reference_model] if result.reference_model else [])
        for model in models:
            x = np.linspace(*model.valid_dose, 200)
            lr = model.evaluate(x)
            x = x / UNITS[model.dose_unit] * UNITS[calibration.dose_unit]
            a.plot(x, 10**(-lr), label=model.name)
            b.plot(x, lr)
        axis_label = f"Calibration exposure ({calibration.dose_unit})"
        a.set(xlabel=axis_label, ylabel="Modeled survival fraction", ylim=(0, 1.02))
        b.set(xlabel=axis_label, ylabel="Modeled log reduction")
        a.legend(fontsize=8)
        fig.tight_layout()
        window.plot1d.draw()
        window.central.setCurrentIndex(0)
        window.gstack.setCurrentIndex(1)
    else:
        rows += [["Quantity", info["quantity"]], ["Unit", info["unit"]],
                 ["Reaction", info["reaction"]], ["Species", info["species"]], ["Assumptions", info["assumptions"]]]
        map_result(window, node, result)
    rows += [[key.replace("_", " ").capitalize(), value] for key, value in report.items()
             if key not in ("bin_edges", "bin_weight", "ecdf", "ecdf_dose", "frequency", "histogram_cdf", "pdf")]
    window.table.show_table("Fixed-Field Response", ["Quantity", "Value"],
                            [[k, "Unavailable" if v is None else v] for k, v in rows], compact=True)
    window.dock_table.show()
    window.dock_table.raise_()
