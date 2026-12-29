"""Compare native bulk properties with the same spectral evaluator used by transport."""
import numpy as np
from PySide6.QtWidgets import QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core.optical_library import builtin_names, lookup, parse_spectral, user_library
from ..core.optics import spectral
from ..core.property_repository import imported_names


class OpticalComparison(QDialog):
    def __init__(self, selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare optical materials")
        self.resize(800, 620)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.materials = [QComboBox(), QComboBox()]
        names = list(dict.fromkeys([*builtin_names(), *user_library(), *(n for n, _ in imported_names("bulk"))]))
        for label, box in zip(("Material", "Compare with"), self.materials):
            box.addItems(names)
            box.setCurrentText(selected)
            form.addRow(label, box)
            box.currentTextChanged.connect(self.plot)
        self.quantity = QComboBox()
        self.quantity.addItems(["Refractive index", "Absorption (m⁻¹)", "Internal transmittance (%)"])
        self.quantity.currentIndexChanged.connect(self.plot)
        form.addRow("Quantity", self.quantity)
        self.path = QDoubleSpinBox()
        self.path.setDecimals(4)
        self.path.setRange(0.0001, 1e6)
        self.path.setValue(10)
        self.path.setSuffix(" mm")
        self.path.valueChanged.connect(self.plot)
        form.addRow("Internal optical path", self.path)
        layout.addLayout(form)
        fig = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(fig)
        self.axes = fig.add_subplot()
        layout.addWidget(self.canvas)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.plot()

    def plot(self):
        self.axes.clear()
        quantity = self.quantity.currentIndex()
        entries = [lookup(box.currentText()) for box in self.materials]
        notes = []
        for box, entry in zip(self.materials, entries):
            name = box.currentText()
            try:
                raw = parse_spectral(entry["n" if quantity == 0 else "absorption"])
                if isinstance(raw, dict):
                    lo, hi = raw["range_nm"]
                    wl = np.linspace(lo, hi, 1 if lo == hi else 500)
                elif isinstance(raw, list):
                    wl = np.array(raw)[:, 0]
                else:
                    raw = float(raw)
                    wl = np.array([180, 800])
                    notes.append(f"{name}: constant property, shown over 180–800 nm.")
                value = spectral(raw, wl, self.quantity.currentText())
                if quantity == 2:
                    value = 100 * np.exp(-value * self.path.value() / 1000)
                self.axes.plot(wl, value, marker="o" if len(wl) == 1 else None, label=name)
            except (KeyError, ValueError, TypeError) as exc:
                notes.append(f"{name}: {exc}")
        self.axes.set(xlabel="Wavelength (nm)", ylabel=self.quantity.currentText())
        if self.axes.lines:
            self.axes.legend()
        self.axes.grid(alpha=.25)
        if quantity == 2:
            notes.append("Beer–Lambert internal transmission. Interface reflection and scattering are excluded.")
        self.status.setText("\n".join(notes))
        self.canvas.draw_idle()
