"""Spectral property editor: constant, wavelength table (spreadsheet paste, CSV import) or formula, with a plot."""
from __future__ import annotations

import csv
import json

import numpy as np
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QStackedWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.optical_library import parse_spectral

MODES = ("Constant", "Table", "Formula")


def spectral_mode(text) -> str:
    raw = parse_spectral(str(text).strip() or "0")
    return "Table" if isinstance(raw, list) else "Formula" if isinstance(raw, dict) else "Constant"


def spectral_summary(text) -> str:
    """Short read-only description of a stored spectral value (shown next to the field)."""
    try:
        raw = parse_spectral(str(text).strip() or "0")
    except ValueError:
        return "invalid"
    if isinstance(raw, list):
        return f"table, {len(raw)} rows, {raw[0][0]:g}–{raw[-1][0]:g} nm" if raw else "empty table"
    if isinstance(raw, dict):
        lo, hi = raw.get("range_nm", ["?", "?"])
        return f"formula, {lo}–{hi} nm"
    return "constant"


def read_table_file(path):
    """Two numeric columns (wavelength nm, value) from CSV/TSV/whitespace text; header lines are skipped."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    dialect = "excel-tab" if "\t" in text else "excel"
    for cells in csv.reader(text.splitlines(), dialect):
        if len(cells) == 1:
            cells = cells[0].replace(";", " ").split()
        try:
            rows.append([float(cells[0]), float(cells[1])])
        except (ValueError, IndexError):
            continue
    if len(rows) < 2:
        raise ValueError("The file needs at least two numeric rows: wavelength (nm), value.")
    return rows


class SpectralEditor(QDialog):
    """Edit one spectral property. ``value()`` is the stored text: a number/expression, JSON table or JSON formula."""

    def __init__(self, title, text, unit="", parent=None):
        super().__init__(parent)
        from .settings import PasteTable
        self.setWindowTitle(f"Spectral Data — {title}")
        self.unit = unit
        self.resize(720, 520)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Definition:"))
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        top.addWidget(self.mode)
        top.addStretch(1)
        lay.addLayout(top)
        body = QHBoxLayout()
        lay.addLayout(body, 1)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        # constant
        w = QWidget()
        f = QFormLayout(w)
        self.const = QLineEdit()
        f.addRow(f"Value{f' ({unit})' if unit else ''}:", self.const)
        f.addRow(QLabel("A number or an expression of parameters; the same at every wavelength."))
        self.stack.addWidget(w)
        # table
        w = QWidget()
        v = QVBoxLayout(w)
        self.table = PasteTable(0, 2, self._changed)
        self.table.setHorizontalHeaderLabels(["Wavelength (nm)", f"Value{f' ({unit})' if unit else ''}"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(lambda _i: self._changed())
        v.addWidget(self.table, 1)
        row = QHBoxLayout()
        for label, slot in (("Add Row", self._add_row), ("Delete Rows", self._delete_rows),
                            ("Import…", self._import), ("Sort", self._sort)):
            b = QPushButton(label)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addLayout(row)
        v.addWidget(QLabel("Paste two columns from a spreadsheet (Ctrl+V). Linear interpolation; "
                           "wavelengths outside the table are refused, never extrapolated."))
        self.stack.addWidget(w)
        # formula
        w = QWidget()
        f = QFormLayout(w)
        self.formula = QLineEdit()
        self.formula.setPlaceholderText("sqrt(1 + 1.03961212*lambda_um**2/(lambda_um**2 - 0.00600069867) + ...)")
        self.lo, self.hi = QLineEdit("400"), QLineEdit("700")
        f.addRow("Expression:", self.formula)
        f.addRow("Valid from (nm):", self.lo)
        f.addRow("Valid to (nm):", self.hi)
        f.addRow(QLabel("Variables lambda_um and lambda_nm; functions sqrt, exp, log, sin, cos, tan, abs, pi."))
        for e in (self.formula, self.lo, self.hi):
            e.textChanged.connect(self._changed)
        self.stack.addWidget(w)
        self.const.textChanged.connect(self._changed)
        # plot
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(3.4, 3.0), tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        body.addWidget(self.canvas, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.set_value(text)

    # ------------------------------------------------------------------ value <-> widgets
    def set_value(self, text):
        text = str(text).strip()
        try:
            raw = parse_spectral(text or "0")
        except ValueError:
            raw = text
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if isinstance(raw, list):
            for wl, val in raw:
                self._add_row(values=(wl, val))
            mode = "Table"
        elif isinstance(raw, dict):
            self.formula.setText(str(raw.get("formula", "")))
            lo, hi = raw.get("range_nm", [400, 700])
            self.lo.setText(f"{lo:g}")
            self.hi.setText(f"{hi:g}")
            mode = "Formula"
        else:
            self.const.setText(str(raw))
            mode = "Constant"
        self.table.blockSignals(False)
        self.mode.setCurrentText(mode)
        self._mode_changed()

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            cells = [self.table.item(r, c).text().strip() if self.table.item(r, c) else "" for c in (0, 1)]
            if not any(cells):
                continue
            try:
                out.append([float(cells[0]), float(cells[1])])
            except ValueError:
                raise ValueError(f"Row {r + 1}: both cells must be numbers.") from None
        return out

    def value(self) -> str:
        mode = self.mode.currentText()
        if mode == "Constant":
            return self.const.text().strip() or "0"
        if mode == "Table":
            return json.dumps(self.rows())
        return json.dumps({"formula": self.formula.text().strip(),
                           "range_nm": [float(self.lo.text()), float(self.hi.text())]})

    def check(self):
        """(wavelengths, values) for the plot; raises with a user-facing message if the definition is invalid."""
        from ..core.optics import spectral
        mode = self.mode.currentText()
        if mode == "Constant":
            text = self.const.text().strip() or "0"
            try:
                c = float(text)
            except ValueError:
                return None, None          # an expression of parameters: checked when the study is computed
            return np.array([380.0, 780.0]), np.array([c, c])
        raw = json.loads(self.value())
        if mode == "Table":
            spectral(raw, [raw[0][0]] if raw else [550.0], "table")
            a = np.array(raw)
            return a[:, 0], a[:, 1]
        lo, hi = raw["range_nm"]
        if not hi > lo:
            raise ValueError("The validity range must be increasing.")
        wl = np.linspace(lo, hi, 200)
        return wl, spectral(raw, wl, "formula")

    def _changed(self):
        try:
            wl, val = self.check()
            ok, msg = True, ("Expression: evaluated when the study is computed." if wl is None else
                             f"Valid: {len(wl)} points, {wl.min():g}–{wl.max():g} nm, value {np.min(val):.6g}–{np.max(val):.6g}.")
        except Exception as exc:   # noqa: BLE001  any parse/validation error is shown, not raised
            wl, val, ok, msg = None, None, False, str(exc)
        self.status.setText(msg)
        self.status.setStyleSheet("" if ok else "color: #b00020")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        self.ax.clear()
        if wl is not None:
            self.ax.plot(wl, val, "-o" if self.mode.currentText() == "Table" else "-", ms=3)
        self.ax.set_xlabel("Wavelength (nm)")
        self.ax.set_ylabel(self.unit or "value")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw_idle()

    def _mode_changed(self, *_):
        self.stack.setCurrentIndex(MODES.index(self.mode.currentText()))
        if self.mode.currentText() == "Table" and self.table.rowCount() == 0:
            self._add_row()
            self._add_row()
        self._changed()

    def _add_row(self, _=False, values=None):
        r = self.table.rowCount()
        self.table.insertRow(r)
        if values is not None:
            self.table.setItem(r, 0, QTableWidgetItem(f"{values[0]:g}"))
            self.table.setItem(r, 1, QTableWidgetItem(f"{values[1]:.10g}"))

    def _delete_rows(self):
        for r in sorted({ix.row() for ix in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._changed()

    def _sort(self):
        try:
            rows = sorted(self.rows())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row in rows:
            self._add_row(values=row)
        self.table.blockSignals(False)
        self._changed()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import spectral table", "",
                                              "Tables (*.csv *.txt *.tsv *.dat);;All files (*)")
        if path:
            self.load_file(path)

    def load_file(self, path):
        rows = read_table_file(path)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row in rows:
            self._add_row(values=row)
        self.table.blockSignals(False)
        self.mode.setCurrentText("Table")
        self._changed()
