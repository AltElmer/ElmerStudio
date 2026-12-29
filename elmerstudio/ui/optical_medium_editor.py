"""Define bounded, non-scattering optical media from user measurements."""
from __future__ import annotations

import numpy as np

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLineEdit

from ..core.optical_library import lookup, medium_from_measurements, parse_spectral, save_user_material
from ..core.optics import spectral
from .spectral_editor import SpectralEditor


class OpticalMediumEditor(SpectralEditor):
    def __init__(self, parent=None):
        super().__init__("Optical measurements", "[]", "Absorption (m⁻¹)", parent, table_only=True)
        self.setWindowTitle("Optical Medium from Measurements")
        form = QFormLayout()
        self.name = QLineEdit()
        self.index = QLineEdit()
        self.path = QLineEdit()
        self.path.setPlaceholderText("Required for transmittance and optical density")
        self.quantity = QComboBox()
        for label, key in (("Internal transmittance (%)", "internal_percent"),
                           ("Decadic internal optical density (1)", "optical_density"),
                           ("Absorption coefficient (m⁻¹)", "absorption"),
                           ("Imaginary part of refractive index, k (1)", "extinction_index")):
            self.quantity.addItem(label, key)
        self.assumption = QCheckBox("Scattering is negligible and interface and collection losses are excluded")
        for label, control in (("Property name", self.name), ("Real refractive index", self.index),
                               ("Measured quantity", self.quantity), ("Optical path length (mm)", self.path)):
            form.addRow(label, control)
        form.addRow(self.assumption)
        self.layout().insertLayout(0, form)
        for field in (self.index, self.path):
            field.textChanged.connect(self._changed)
        self.quantity.currentIndexChanged.connect(self._quantity_changed)
        self.assumption.toggled.connect(self._changed)
        self._quantity_changed()

    def _quantity_changed(self):
        measured_through_sample = self.quantity.currentData() in {"internal_percent", "optical_density"}
        self.path.setEnabled(measured_through_sample)
        self.assumption.setVisible(measured_through_sample)
        self.assumption.setChecked(False)
        self.table.setHorizontalHeaderLabels(["Wavelength (nm)", self.quantity.currentText()])
        self.table.resizeColumnToContents(0)
        self._changed()

    def measurement(self):
        if self.path.isEnabled() and not self.assumption.isChecked():
            raise ValueError("Confirm that internal sample transmission represents absorption.")
        return medium_from_measurements(self.rows(), self.index.text(), self.quantity.currentData(),
                                        path_m=float(self.path.text()) / 1000 if self.path.isEnabled() else None)

    def check(self):
        if not hasattr(self, "quantity"):
            return None, None
        properties = self.measurement()
        wavelengths = np.asarray([row[0] for row in properties["optical_origin"]["samples_nm"]])
        return wavelengths, spectral(parse_spectral(properties["absorption"]), wavelengths, "absorption")

    def accept(self):
        name = self.name.text().strip()
        try:
            if lookup(name) is not None:
                raise ValueError("Choose a new name for the optical medium.")
            save_user_material(name, self.measurement())
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        super().accept()


def interpolate_family(parent, names):
    """Select two source spectra and an explicit interpolation parameter."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel

    from ..core.optical_library import interpolate_medium_family

    dialog = QDialog(parent)
    dialog.setWindowTitle("Interpolate Material Family")
    layout = QFormLayout(dialog)
    first, second = QComboBox(), QComboBox()
    for box in (first, second):
        box.addItems(names)
        box.setEditable(True)
        box.setInsertPolicy(QComboBox.NoInsert)
    fields = [QLineEdit() for _ in range(6)]
    name, parameter, unit, lo, hi, target = fields
    for label, field in zip(
        ("First material", "Second material", "New property name", "Controlling parameter", "Parameter unit",
         "Parameter at first material", "Parameter at second material", "Target parameter"),
        (first, second, *fields),
    ):
        layout.addRow(label, field)
    agreement = QCheckBox("The samples share a property family and linear interpolation is appropriate")
    layout.addRow(agreement)
    status = QLabel()
    status.setTextFormat(Qt.PlainText)
    status.setWordWrap(True)
    layout.addRow(status)
    buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    layout.addRow(buttons)
    buttons.button(QDialogButtonBox.Save).setEnabled(False)
    agreement.toggled.connect(buttons.button(QDialogButtonBox.Save).setEnabled)
    buttons.rejected.connect(dialog.reject)

    def save():
        try:
            if lookup(name.text().strip()) is not None:
                raise ValueError("Choose a new name for the derived optical medium.")
            data = interpolate_medium_family(first.currentText(), second.currentText(), parameter.text(), unit.text(),
                                             float(lo.text()), float(hi.text()), float(target.text()))
            save_user_material(name.text(), data)
        except (OSError, ValueError, TypeError) as exc:
            status.setText(str(exc))
            return
        dialog.accept()

    buttons.accepted.connect(save)
    return name.text().strip() if dialog.exec() else None
