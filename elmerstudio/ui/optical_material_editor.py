"""Edit library bulk properties with Studio's existing spectral editor."""
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLineEdit, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np

from ..core import optical_library
from ..core.optics import spectral
from .spectral_editor import SpectralEditor


class OpticalMaterialEditor(QDialog):
    def __init__(self, name="", values=None, *, editing=False, parent=None):
        super().__init__(parent)
        self.values = dict(values or {})
        self.original_name = name if editing else None
        self.setWindowTitle("Optical material")
        self.resize(700, 410)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.name = QLineEdit(name if editing else f"{name} (copy)" if name else "")
        self.name.setReadOnly(editing)
        self.catalog = QLineEdit(self.values.get("catalog", ""))
        self.provenance = QLineEdit(self.values.get("provenance", "User-defined"))
        form.addRow("Name", self.name)
        form.addRow("Catalog", self.catalog)
        form.addRow("Data source", self.provenance)
        self.fields = {}
        self.quantity = QComboBox()
        for key, label, unit, default in (
                ("n", "Refractive index", "", "1"),
                ("absorption", "Absorption coefficient", "m⁻¹", "0"),
                ("scattering", "Scattering coefficient", "m⁻¹", "0"),
                ("g", "Scattering anisotropy", "", "0")):
            line = QLineEdit(str(self.values.get(key, default)))
            self.fields[key] = line
            self.quantity.addItem(label + (f" ({unit})" if unit else ""), key)
            line.textChanged.connect(self.refresh_plot)
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(line, 1)
            button = QPushButton("Table…")
            button.clicked.connect(lambda _=False, k=key, title=label, u=unit: self.edit_spectrum(k, title, u))
            row.addWidget(button)
            field = QWidget()
            field.setLayout(row)
            form.addRow(label + (f" ({unit})" if unit else ""), field)
        fig = Figure(figsize=(4.8, 2.4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(fig)
        self.axes = fig.add_subplot()
        form.addRow("Preview", self.quantity)
        layout.addWidget(self.canvas, 1)
        self.quantity.currentIndexChanged.connect(self.refresh_plot)
        self.refresh_plot()
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def refresh_plot(self):
        self.axes.clear()
        key = self.quantity.currentData()
        try:
            raw = optical_library.parse_spectral(self.fields[key].text())
            if isinstance(raw, list):
                wavelengths = np.asarray(raw)[:, 0]
            elif isinstance(raw, dict):
                lo, hi = raw["range_nm"]
                wavelengths = np.linspace(lo, hi, 160 if lo < hi else 1)
            else:
                raw = float(raw)
                wavelengths = np.array([200., 800.])
            values = spectral(raw, wavelengths, self.quantity.currentText())
            self.axes.plot(wavelengths, values, marker="o" if len(wavelengths) == 1 else None)
            self.axes.set(xlabel="Wavelength (nm)", ylabel=self.quantity.currentText())
        except (ValueError, KeyError, TypeError, IndexError):
            pass  # Table validation and Save report the underlying error.
        self.axes.set_visible(self.axes.has_data())
        self.canvas.draw_idle()

    def edit_spectrum(self, key, label, unit):
        line = self.fields[key]
        editor = SpectralEditor(label, line.text(), unit, self, allow_transmittance=key == "absorption")
        if editor.exec():
            line.setText(editor.value())

    def save(self):
        name = self.name.text().strip()
        if name != self.original_name and name.casefold() in {k.casefold() for k in optical_library.user_library()}:
            QMessageBox.warning(self, "Optical material", "Choose an unused name.")
            return
        values = dict(self.values)
        changes = {key: line.text() for key, line in self.fields.items()}
        if any(values.get(key) != value for key, value in changes.items()) and values.get("optical_origin"):
            values["optical_origin"] = dict(values["optical_origin"], edited=True)
        if self.original_name is None:
            if parent_id := values.pop("property_id", None):
                values["optical_origin"] = dict(values.get("optical_origin", {}), copied_from_property_id=parent_id)
        values.update(changes, catalog=self.catalog.text().strip(),
                      provenance=self.provenance.text().strip())
        try:
            optical_library.save_user_material(name, values)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot save material", str(exc))
            return
        self.accept()
