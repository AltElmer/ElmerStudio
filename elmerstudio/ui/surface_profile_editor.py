"""A single tabular editor for the components of an optical surface profile."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel

from ..core.optical_library import parse_spectral
from ..core.optics import spectral
from .spectral_editor import SpectralEditor


class SurfaceProfileEditor(SpectralEditor):
    def __init__(self, props, parent=None):
        self.props = dict(props)
        self.absolute = props.get("finish") == "absolute"
        if self.absolute or props.get("finish") == "coating":
            keys = [("specular", "Specular reflectance"), ("diffuse", "Diffuse reflectance"),
                    ("absorption", "Absorptance")]
            if self.absolute:
                keys += [("transmission", "Specular transmittance")]
        else:
            keys = [("R", "Reflectance")]
        self.key = keys[0][0]
        super().__init__("Surface property", self.props.get(self.key, "0"), "Incident power fraction", parent)
        self.setWindowTitle("Surface Property")
        form = QFormLayout()
        self.quantity = QComboBox()
        for key, label in keys:
            self.quantity.addItem(label, key)
        form.addRow("Coefficient", self.quantity)
        description = QLabel("Explicit fractions partition incident power. Transmission requires index matching."
                             if self.absolute else "The uncovered fraction follows the configured interface law.")
        description.setWordWrap(True)
        form.addRow(description)
        self.layout().insertLayout(0, form)
        self.quantity.currentIndexChanged.connect(self.change_quantity)
        self.buttons.accepted.disconnect(self.accept)
        self.buttons.accepted.connect(self.confirm)

    def confirm(self):
        try:
            self.properties()
        except (ValueError, TypeError, KeyError) as exc:
            self.status.setText(str(exc))
            return
        self.accept()

    def change_quantity(self):
        try:
            self.check()
            self.props[self.key] = self.value()
        except (ValueError, TypeError) as exc:
            self.quantity.blockSignals(True)
            self.quantity.setCurrentIndex(self.quantity.findData(self.key))
            self.quantity.blockSignals(False)
            self.status.setText(str(exc))
            return
        self.key = self.quantity.currentData()
        self.set_value(self.props.get(self.key, "0"))

    def check(self):
        wavelengths, values = super().check()
        if values is not None and (not np.isfinite(values).all() or np.any((values < 0) | (values > 1))):
            raise ValueError("A passive power fraction must be finite and between zero and one.")
        return wavelengths, values

    def properties(self):
        self.check()
        result = dict(self.props, **{self.key: self.value()})
        if self.absolute:
            fields = [parse_spectral(result.get(key, "0")) for key in
                      ("specular", "diffuse", "absorption", "transmission")]
            ranges = [(x[0][0], x[-1][0]) if isinstance(x, list) else x["range_nm"]
                      for x in fields if isinstance(x, (list, dict))]
            low, high = (max(r[0] for r in ranges), min(r[1] for r in ranges)) if ranges else (254, 1000)
            if low > high:
                raise ValueError("The four absolute coefficients have no shared wavelength interval.")
            try:
                fields = [float(x) if isinstance(x, str) else x for x in fields]
            except ValueError:
                return result  # model parameters are evaluated in optical study preflight
            grid = np.unique(np.r_[np.linspace(low, high, 101),
                                   [w for f in fields if isinstance(f, list) for w, _ in f if low <= w <= high]])
            if not np.allclose(sum(spectral(f, grid, "surface fraction") for f in fields), 1., atol=1e-10, rtol=0):
                raise ValueError("The sampled four absolute coefficients must sum to one.")
        return result
