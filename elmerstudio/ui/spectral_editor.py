"""Spectral property editor: constant, wavelength table (spreadsheet paste, CSV import) or formula, with a plot."""
from __future__ import annotations

import csv
import json

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSplitter, QStackedWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.optical_library import parse_spectral
from .scientific_plot import scientific_axes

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
    header_skipped = False
    for line, cells in enumerate(csv.reader(text.splitlines(), dialect), 1):
        if not cells or not any(cell.strip() for cell in cells) or cells[0].lstrip().startswith("#"):
            continue
        if len(cells) == 1:
            cells = cells[0].replace(";", " ").split()
        try:
            wavelength = float(cells[0])
        except ValueError:
            if not rows and not header_skipped:
                header_skipped = True
                continue
            raise ValueError(f"Row {line}: invalid wavelength.") from None
        try:
            value = float(cells[1])
        except (ValueError, IndexError):
            raise ValueError(f"Row {line}: invalid or missing spectral value.") from None
        if not np.isfinite([wavelength, value]).all() or wavelength <= 0:
            raise ValueError(f"Row {line}: use finite values and a positive wavelength.")
        rows.append([wavelength, value])
    if not rows:
        raise ValueError("The file has no numeric wavelength/value rows.")
    return rows


class SpectralEditor(QDialog):
    """Edit one spectral property. ``value()`` is the stored text: a number/expression, JSON table or JSON formula."""

    def __init__(self, title, text, unit="", parent=None, *, allow_transmittance=False, table_only=False,
                 log_interpolation=False, discrete=False):
        super().__init__(parent)
        from .settings import RevisionTable
        self.setWindowTitle(f"Spectral Data — {title}")
        self.unit = unit
        self.table_only = table_only
        self.log_interpolation = log_interpolation
        self.log_scale = False
        self.discrete = discrete
        self.resize(1000, 540)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Definition:"))
        self.mode = QComboBox()
        self.mode.addItems(("Table",) if table_only else MODES)
        top.addWidget(self.mode)
        top.addStretch(1)
        log_button = QPushButton("Log scale")
        log_button.setCheckable(True)
        log_button.toggled.connect(self._set_log_scale)
        top.addWidget(log_button)
        lay.addLayout(top)
        body = QSplitter()
        lay.addWidget(body, 1)
        self.stack = QStackedWidget()
        body.addWidget(self.stack)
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
        self.table_preview = QTimer(self)
        self.table_preview.setSingleShot(True)
        self.table_preview.setInterval(90)
        self.table_preview.timeout.connect(self._changed)
        self.table = RevisionTable(2, self.table_preview.start)
        self.table.setHorizontalHeaderLabels(["Wavelength (nm)", f"Value{f' ({unit})' if unit else ''}"])
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)
        for controls in ((("Add Row", self._append_row), ("Insert", self._insert_row), ("Delete Rows", self._delete_rows)),
                         (("Import…", self._import), ("Export…", self._export), ("Sort", self._sort))):
            row = QHBoxLayout()
            for label, slot in controls:
                b = QPushButton(label)
                b.clicked.connect(slot)
                row.addWidget(b)
            v.addLayout(row)
        history = QHBoxLayout()
        for name, offset in (("Undo", -1), ("Redo", 1)):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, offset=offset: self.table.step(offset))
            self.table.historyChanged.connect(
                lambda button=button, offset=offset: button.setEnabled(
                    0 <= self.table.index + offset < len(self.table.history)))
            history.addWidget(button)
        v.addLayout(history)
        if allow_transmittance:
            button = QPushButton("Absorption from internal transmittance…")
            button.clicked.connect(self._import_transmittance)
            v.addWidget(button)
        interpolation_text = "log-linearly in the ordinate" if log_interpolation else "linearly"
        instructions = QLabel(f"Paste two columns with Ctrl+V. Values interpolate {interpolation_text} within the table.")
        instructions.setWordWrap(True)
        v.addWidget(instructions)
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
        help_label = QLabel("Use lambda_um and lambda_nm with sqrt, exp, log, sin, cos, tan, abs and pi.")
        help_label.setWordWrap(True)
        f.addRow(help_label)
        for e in (self.formula, self.lo, self.hi):
            e.textChanged.connect(self._changed)
        self.stack.addWidget(w)
        self.const.textChanged.connect(self._changed)
        # plot
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(3.4, 3.0), layout="constrained")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        body.addWidget(self.canvas)
        self.canvas.setMinimumWidth(160)
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        toolbar = NavigationToolbar2QT(self.canvas, self)
        lay.addWidget(toolbar)
        body.setSizes([520, 460])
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
            mode = "Table" if self.table_only else "Constant"
        self.table.blockSignals(False)
        self.mode.setCurrentText(mode)
        self._mode_changed()
        self.table.reset_history()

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
            if self.discrete:
                from ..core.optical_spectrum import samples
                return samples(raw)
            if self.table_only and (len(raw) < 2 or any(value < 0 for _, value in raw)):
                raise ValueError("Use at least two wavelengths with nonnegative response values.")
            spectral(raw, [raw[0][0]] if raw else [550.0], "table")
            a = np.array(raw)
            if self.log_interpolation:
                if np.any(a[:, 1] <= 0):
                    raise ValueError("Log-linear interpolation requires positive ordinates.")
                centres = np.union1d(a[:, 0], np.linspace(a[0, 0], a[-1, 0], 200))
                return centres, np.exp(np.interp(centres, a[:, 0], np.log(a[:, 1])))
            return a[:, 0], a[:, 1]
        lo, hi = raw["range_nm"]
        if not 0 < lo <= hi:
            raise ValueError("Use positive, ordered wavelength bounds.")
        wl = np.linspace(lo, hi, 1 if lo == hi else 200)
        return wl, spectral(raw, wl, "formula")

    def _changed(self):
        self.table_preview.stop()
        try:
            wl, val = self.check()
            ok, msg = True, ("Expression: evaluated when the study is computed." if wl is None else
                             f"{wl[0]:g} nm · {val[0]:.6g}" if len(wl) == 1 else
                             f"{len(wl)} points · {wl.min():g}–{wl.max():g} nm · {np.min(val):.6g}–{np.max(val):.6g}")
        except Exception as exc:   # noqa: BLE001  any parse/validation error is shown, not raised
            wl, val, ok, msg = None, None, False, str(exc)
        self.status.setText(msg)
        self.status.setStyleSheet("" if ok else "color: #b00020")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        self.ax.clear()
        self.ax.set_visible(wl is not None)
        if wl is not None:
            if self.discrete:
                self.ax.stem(wl, val)
            else:
                self.ax.plot(wl, val, "-o" if len(wl) == 1 or self.mode.currentText() == "Table" else "-", ms=3)
            if self.log_scale and np.any(val > 0):
                self.ax.set_yscale("log", nonpositive="mask")
        self.ax.set(xlabel="Wavelength (nm)", ylabel=self.unit or "Value")
        scientific_axes(self.ax)
        self.canvas.draw_idle()

    def accept(self):
        self._changed()
        if self.buttons.button(QDialogButtonBox.Ok).isEnabled():
            super().accept()

    def _mode_changed(self, *_):
        self.stack.setCurrentIndex(MODES.index(self.mode.currentText()))
        if self.mode.currentText() == "Table" and self.table.rowCount() == 0:
            self._add_row()
            self._add_row()
            self.table.record()
        self._changed()

    def _add_row(self, _=False, values=None):
        r = self.table.rowCount()
        self.table.insertRow(r)
        if values is not None:
            self.table.setItem(r, 0, QTableWidgetItem(np.format_float_positional(float(values[0]), trim="-")))
            self.table.setItem(r, 1, QTableWidgetItem(repr(float(values[1]))))

    def _append_row(self):
        self._add_row()
        self.table.record()

    def _insert_row(self):
        row = max(0, self.table.currentRow())
        self.table.insertRow(row)
        self.table.setCurrentCell(row, 0)
        self.table.record()

    def _delete_rows(self):
        for r in sorted({ix.row() for ix in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self.table.record()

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
        self.table.record()

    def _set_log_scale(self, enabled):
        self.log_scale = enabled
        self._changed()

    def _export(self):
        import csv
        from PySide6.QtWidgets import QMessageBox

        path, _ = QFileDialog.getSaveFileName(self, "Export spectral table", "", "CSV (*.csv);;TSV (*.tsv)")
        if path:
            try:
                rows = self.rows()
                with open(path, "w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file, delimiter="\t" if path.lower().endswith(".tsv") else ",")
                    writer.writerow(["wavelength_nm", self.table.horizontalHeaderItem(1).text()])
                    writer.writerows(rows)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot export table", str(exc))

    def _import_transmittance(self):
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        from ..core.optics import absorption_from_transmittance

        if QMessageBox.question(self, "Internal transmittance",
                                "Use internal transmittance with negligible scattering. "
                                "Correct interface and collection losses separately. Continue?") != QMessageBox.Yes:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import internal transmittance", "", "Tables (*.csv *.tsv *.txt)")
        if not path:
            return
        representation, ok = QInputDialog.getItem(self, "Transmission data", "Values",
                                                   ["Fraction", "Percent", "Decadic absorbance"], 0, False)
        if not ok:
            return
        length, ok = QInputDialog.getDouble(self, "Optical path", "Path length (mm)", 10, 0.000001, 1e8, 6)
        if not ok:
            return
        try:
            rows = []
            for wavelength, value in read_table_file(path):
                if representation == "Percent":
                    value /= 100
                elif representation == "Decadic absorbance":
                    if not np.isfinite(value) or value < 0:
                        raise ValueError("Decadic absorbance must be finite and nonnegative.")
                    value = 10 ** (-value)
                if value == 0:
                    raise ValueError(f"{wavelength:g} nm: zero or below the detection limit. "
                                     "Enter a measured value or handle this bound separately.")
                rows.append((wavelength, absorption_from_transmittance(value, length / 1000, nonscattering=True)))
            from ..core.optics import spectral
            spectral(rows, [rows[0][0]], "converted absorption")
            self._load_rows(rows)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot convert transmission", str(exc))

    def _import(self):
        from PySide6.QtWidgets import QInputDialog, QMessageBox

        from .import_review import review_import

        path, _ = QFileDialog.getOpenFileName(self, "Import spectral table", "",
                                              "Tables (*.csv *.txt *.tsv *.dat);;All files (*)")
        if not path:
            return
        try:
            raw = read_table_file(path)
            wavelength_unit, accepted = QInputDialog.getItem(
                self, "Wavelength Units", "Units in the source file", ["nm", "µm", "Å"], 0, False)
            if not accepted:
                return
            scale = 1. if wavelength_unit == "nm" else 1000. if wavelength_unit == "µm" else .1
            rows = [(wave*scale, value) for wave, value in raw]
            if any(not np.isfinite(wl) for wl, _ in rows):
                raise ValueError("A wavelength exceeds the numerical range in nanometres.")
            ordinate = self.table.horizontalHeaderItem(1).text()
            lines = [f"Wavelength (nm)    {ordinate}", *(f"{wl:g}    {v:g}" for wl, v in rows[:12])]
            if len(rows) > 12:
                lines.append(f"… {len(rows) - 12} more rows")
            if review_import(self, lines, message=f"Load {len(rows)} rows into the draft. "
                             "Ordinate values are read in the displayed quantity and units."):
                self._load_rows(rows)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot import table", str(exc))

    def load_file(self, path):
        self._load_rows(read_table_file(path))

    def _load_rows(self, rows):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row in rows:
            self._add_row(values=row)
        self.table.blockSignals(False)
        self.mode.setCurrentText("Table")
        self.table.record()
        self._changed()
