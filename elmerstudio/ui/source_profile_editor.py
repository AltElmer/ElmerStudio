"""Edit a source's spectral and angular snapshot together, independently of emitter power."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QLineEdit

from .spectral_editor import SpectralEditor


class SourceProfileEditor(SpectralEditor):
    def __init__(self, props, parent=None):
        self.props = dict(props)
        representation = props.get("spectrum_mode", "legacy")
        super().__init__("Optical source", props.get("spectrum", "1"), "Relative weights", parent,
                         discrete=representation == "lines" and not props.get("line_nm"))
        self.setWindowTitle("Source Profile")
        form = QFormLayout()
        self.representation = QComboBox()
        for title, value in (("Sample at study wavelengths", "legacy"), ("Discrete lines", "lines"),
                             ("Linear relative density", "density")):
            self.representation.addItem(title, value)
        self.representation.setCurrentIndex(self.representation.findData(representation))
        self.angular = QComboBox()
        for title, value in (("Lambertian", "Lambertian"), ("Uniform in solid angle", "isotropic"),
                             ("Direction set on feature", "collimated"), ("Normal ray", "normal")):
            self.angular.addItem(title, value)
        self.angular.setCurrentIndex(self.angular.findData(props.get("angular", "Lambertian")))
        self.cone = QLineEdit(str(props.get("cone_deg", "90")))
        self.line = QLineEdit(str(props.get("line_nm", "")))
        self.line.setPlaceholderText("Leave empty to use the spectral definition below")
        for title, field in (("Monochromatic override (nm)", self.line), ("Spectrum", self.representation),
                             ("Emission law", self.angular), ("Cone half-angle (degrees)", self.cone)):
            form.addRow(title, field)
        hint = QLabel("Assign absolute radiant power and select geometry on the source feature.")
        hint.setWordWrap(True)
        form.addRow(hint)
        self.layout().insertLayout(0, form)
        for field in (self.line, self.cone):
            field.textChanged.connect(self.update_preview)
        for field in (self.representation, self.angular):
            field.currentIndexChanged.connect(self.update_preview)
        self.update_preview()

    def update_preview(self):
        self.discrete = bool(self.line.text().strip()) or self.representation.currentData() == "lines"
        self.stack.setVisible(not self.line.text().strip())
        self.mode.setEnabled(not self.line.text().strip())
        self.representation.setEnabled(not self.line.text().strip())
        self.cone.setEnabled(self.angular.currentData() in ("Lambertian", "isotropic"))
        self._changed()

    def check(self):
        if not hasattr(self, "line"):
            return super().check()
        import numpy as np

        if self.cone.isEnabled():
            cone = float(self.cone.text())
            if not math.isfinite(cone) or not 0 < cone <= 90:
                raise ValueError("Use a cone half-angle greater than 0 and at most 90 degrees.")
        line = self.line.text().strip()
        if line:
            wavelength = float(line)
            if not math.isfinite(wavelength) or wavelength <= 0:
                raise ValueError("Monochromatic wavelength must be positive and finite.")
            return np.array([wavelength]), np.array([1.])
        if self.representation.currentData() in ("lines", "density") and self.mode.currentText() != "Table":
            raise ValueError("Choose a wavelength table for discrete lines or linear density.")
        wl, values = super().check()
        if values is not None and (np.any(values < 0) or not np.any(values > 0)):
            raise ValueError("Relative spectral power must be nonnegative with at least one positive value.")
        return wl, values

    def properties(self):
        self.check()
        line = self.line.text().strip()
        return dict(self.props, line_nm=line, spectrum=self.props.get("spectrum", "1") if line else self.value(),
                    spectrum_mode=self.representation.currentData(), angular=self.angular.currentData(),
                    cone_deg=self.cone.text().strip() if self.cone.isEnabled() else "90")
