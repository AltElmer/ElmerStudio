"""The window for .pmo models: open, edit and run a pdae-asymp model file as it is, without an Elmer Studio model."""
from __future__ import annotations

import html
import os
import re
import tempfile

from PySide6.QtCore import QRegularExpression, Qt, QThread, Signal
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QKeySequence, QPainter, QPixmap, QShortcut, QSyntaxHighlighter,
                           QTextCharFormat)
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from .. import APP_NAME

PMO_FILTER = "pdae-asymp model (*.pmo *.mo)"
NEW_MODEL = '''model Plate "A plate, cold on the left, heated inside"
  parameter Real q = 1 "heat source";
  domain Real x(start=0, end=2);
  domain Real y(start=0, end=1);
  field Real T(x, y);
equation
  pder(T, x, 2) + pder(T, y, 2) + q = 0;
boundary algorithm
  at(x=0): T := 0;
  at(x=2): pder(T, x) := 0;
  at(y=0): pder(T, y) := 0;
  at(y=1): pder(T, y) := 0;
end Plate;
'''
# exit code of the solver -> (what it means, colour)
OUTCOME = {0: ("Solved to the requested tolerance", "#1e7d34"),
           1: ("Invalid input: the model could not be read or is not supported", "#c0392b"),
           2: ("Ill-posed model: conditions contradict each other or are missing", "#c0392b"),
           3: ("NOT CONVERGED: the requested tolerance was not reached", "#b35c00")}


class PmoHighlighter(QSyntaxHighlighter):
    def __init__(self, doc):
        super().__init__(doc)

        def fmt(color, bold=False, italic=False):
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            f.setFontWeight(QFont.Bold if bold else QFont.Normal)
            f.setFontItalic(italic)
            return f
        self.rules = [(QRegularExpression(p), f) for p, f in (
            (r"\b(model|parameter|constant|domain|geometry|field|equation|boundary|initial|algorithm|eigenvalue|when|then|if|"
             r"else|elseif|for|loop|in|end)\b", fmt("#1f5fa8", bold=True)),
            (r"\b(pder|der|on|at|transclude|coords|params|start|order|center)\b(?=\s*[(=])", fmt("#7b3f98")),
            (r"\b(Real|Integer|Boolean)\b", fmt("#2d7f7a")),
            (r"(?<![\w.])\d+\.?\d*([eE][-+]?\d+)?", fmt("#a35200")),
            (r'"[^"]*"', fmt("#5a7d2a")),
            (r"//.*$", fmt("#7a7f87", italic=True)))]

    def highlightBlock(self, text):
        for rx, f in self.rules:
            it = rx.globalMatch(text)
            while it.hasNext():
                m = it.next()
                self.setFormat(m.capturedStart(), m.capturedLength(), f)


class _Run(QThread):
    line = Signal(str)
    ended = Signal(int, str)

    def __init__(self, proc, parent):
        super().__init__(parent)
        self.proc = proc

    def run(self):
        try:
            code = self.proc.run(self.line.emit)
            self.ended.emit(code, "stopped after its time limit" if self.proc.timed_out else "")
        except Exception as exc:  # noqa: BLE001  (shown in the window)
            self.ended.emit(-1, str(exc))


METHODS = [("", "Automatic (closed form where there is one)"), ("polynomial", "Taylor polynomials, as in studies")]


def crashed(code: int, log: str) -> bool:
    """An error inside the solver ends Python with exit code 1 too, which is the solver's code for invalid input."""
    return code == 1 and "Traceback (most recent call last)" in log


def options(tol="", seconds="", params="", evaluate="", integral="", extremes="", eigenvalues="", method="") -> list[str]:
    """The command-line options for the fields of the window; several entries of one field are separated by ';'."""
    out = ["--method", method] if method else []
    for text, flag in ((tol, "--tol"), (seconds, "--max-time"), (eigenvalues, "--eigenvalues")):
        if str(text).strip():
            out += [flag, str(text).strip()]
    for text, flag in ((params, "-p"), (evaluate, "--eval"), (integral, "--integral"), (extremes, "--range")):
        for item in str(text).split(";"):
            if item.strip():
                out += [f"{flag}={item.strip()}"] if flag.startswith("--") else [flag, item.strip()]
    return out


class _Picture(QWidget):
    """A picture that fills its place and keeps its proportions, whatever the size of the window."""

    def __init__(self):
        super().__init__()
        self._pix = QPixmap()
        self.setMinimumSize(200, 150)

    def pixmap(self) -> QPixmap:
        return self._pix

    def setPixmap(self, pix: QPixmap):
        self._pix = pix
        self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        if self._pix.isNull():
            p.drawText(self.rect(), Qt.AlignCenter, "No picture")
            return
        ratio = self.devicePixelRatioF()
        pix = self._pix.scaled(self.size() * ratio, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pix.setDevicePixelRatio(ratio)
        size = pix.deviceIndependentSize()
        p.drawPixmap(int((self.width() - size.width()) / 2), int((self.height() - size.height()) / 2), pix)


class PmoWindow(QDialog):
    """Editor and runner.  The file is saved before a run, as the solver reads it (and its STEP files) from disk."""

    def __init__(self, win, path: str | None = None, text: str | None = None):
        super().__init__(win)
        self.win, self.path = win, path
        self.thread_, self.runs, self.closing = None, 0, False
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.resize(1120, 740)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)

        self.edit = QPlainTextEdit()
        self.edit.setFont(mono)
        self.edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.edit.setTabStopDistance(2 * self.edit.fontMetrics().horizontalAdvance(" "))
        self.highlighter = PmoHighlighter(self.edit.document())

        def field(value="", hint="", tip=""):
            e = QLineEdit(value)
            e.setPlaceholderText(hint)
            e.setToolTip(tip)
            return e
        self.tol = field("1e-4", tip="Relative tolerance: the degree rises until the estimated error is below it")
        self.seconds = field("300", tip="Seconds after which the solver stops raising the degree. A degree it has begun is "
                                        "finished first, so a run can take longer")
        self.params = field("", "k = 5; R = 0.2", "Other values for parameters of the model, separated by ';'")
        self.points = field("", "x=0.5, y=0.5", "Points at which every unknown is printed, separated by ';'")
        self.integral = field("", "on(D1.b2): pder(T1, n)", "Integrals over a part or one of its boundaries, separated by ';'")
        self.range = field("", "T^2", "Smallest and largest value of expressions, with their places, separated by ';'")
        self.modes = field("", "6", "How many eigenvalues to compute, for a model with an eigenvalue")
        self.picture = QCheckBox("Draw the solution")
        self.picture.setChecked(True)
        self.method = QComboBox()
        for value, label in METHODS:
            self.method.addItem(label, value)
        self.method.setToolTip("Automatic looks for an exact formula first. Choose the polynomials when that fails")
        form = QFormLayout()
        form.addRow("Method:", self.method)
        form.addRow("Relative tolerance:", self.tol)
        form.addRow("Time limit (s):", self.seconds)
        form.addRow("Parameters:", self.params)
        form.addRow("Evaluate at:", self.points)
        form.addRow("Integral of:", self.integral)
        form.addRow("Extreme values of:", self.range)
        form.addRow("Eigenvalues:", self.modes)
        form.addRow("", self.picture)

        self.banner = QLabel("Not run yet")
        self.banner.setWordWrap(True)
        self.banner.setTextFormat(Qt.RichText)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono)
        self.image = _Picture()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.log, "Report")
        self.tabs.addTab(self.image, "Picture")

        self.b_run = QPushButton("Run")
        self.b_stop = QPushButton("Stop")
        self.b_stop.setEnabled(False)
        b_open, b_save, b_as = QPushButton("Open..."), QPushButton("Save"), QPushButton("Save As...")
        for b, fn in ((self.b_run, self.run), (self.b_stop, self.stop), (b_open, self.open_dialog), (b_save, self.save),
                      (b_as, lambda: self.save(ask=True))):
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, f=fn: f())
        QShortcut(QKeySequence.Save, self, self.save)
        QShortcut(QKeySequence("F5"), self, self.run)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        for b in (b_open, b_save, b_as):
            row.addWidget(b)
        row.addStretch(1)
        lv.addLayout(row)
        lv.addWidget(self.edit, 1)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addLayout(form)
        row = QHBoxLayout()
        row.addWidget(self.b_run)
        row.addWidget(self.b_stop)
        row.addStretch(1)
        rv.addLayout(row)
        rv.addWidget(self.banner)
        rv.addWidget(self.tabs, 1)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([590, 530])
        QVBoxLayout(self).addWidget(split)

        self.edit.document().modificationChanged.connect(lambda _on: self._title())
        if text is not None:
            self.edit.setPlainText(text)
        elif path:
            self.load(path)
        else:
            self.edit.setPlainText(NEW_MODEL)
        self.edit.document().setModified(text is not None)
        self._title()

    # -- the file
    def _title(self):
        name = os.path.basename(self.path) if self.path else "Untitled.pmo"
        self.setWindowTitle(f"{'*' if self.edit.document().isModified() else ''}{name} - pdae-asymp model - {APP_NAME}")

    def load(self, path: str) -> bool:
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not open {path}:\n{exc}")
            return False
        self.path = os.path.abspath(path)
        self.edit.setPlainText(text)
        self.edit.document().setModified(False)
        self._title()
        return True

    def open_dialog(self):
        if not self._may_discard():
            return
        fn, _ = QFileDialog.getOpenFileName(self, "Open", os.path.dirname(self.path or ""), PMO_FILTER)
        if fn:
            self.load(fn)

    def save(self, ask=False) -> bool:
        fn = self.path
        if ask or not fn:
            fn, _ = QFileDialog.getSaveFileName(self, "Save As", self.path or "model.pmo", PMO_FILTER)
            if not fn:
                return False
        try:
            with open(fn, "w", encoding="utf-8", newline="\n") as f:
                f.write(self.edit.toPlainText())
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not save {fn}:\n{exc}")
            return False
        self.path = os.path.abspath(fn)
        self.edit.document().setModified(False)
        self._title()
        return True

    def _may_discard(self) -> bool:
        if not self.edit.document().isModified() or self.win.no_modal:
            return True
        r = QMessageBox.question(self, APP_NAME, "The model was changed. Save it?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return self.save() if r == QMessageBox.Save else r == QMessageBox.Discard

    # -- running
    def busy(self) -> bool:
        return self.thread_ is not None

    def run(self):
        from ..core.backends.pdae.runner import file_process, hard_limit
        if self.busy():
            return
        inst = self.win.pdae
        if inst is None:
            self._show("pdae-asymp is not installed", "#c0392b")
            if not self.win.no_modal:
                self.win.install_pdae(then=self.run)
            return
        if (self.edit.document().isModified() or not os.path.isfile(self.path or "")) and not self.save():
            return
        args = options(self.tol.text(), self.seconds.text(), self.params.text(), self.points.text(), self.integral.text(),
                       self.range.text(), self.modes.text(), self.method.currentData())
        self.runs += 1
        self.png = os.path.join(tempfile.gettempdir(), f"elmerstudio_pmo_{os.getpid()}_{id(self)}_{self.runs}.png")
        if self.picture.isChecked():
            args += ["--plot", self.png]
        try:
            limit = hard_limit(float(self.seconds.text() or 300))
        except ValueError:
            self._show("The time limit is not a number", "#c0392b")
            return
        self.log.clear()
        self.image.setPixmap(QPixmap())
        self._show("Running...", "#1f5fa8")
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.stopped = False
        self.thread_ = _Run(file_process(self.path, inst, args, limit), self)
        self.thread_.line.connect(self.log.appendPlainText)
        self.thread_.ended.connect(self._ended)
        self.thread_.start()

    def stop(self):
        if self.busy():
            self.stopped = True
            self.thread_.proc.kill()

    def _show(self, text, color, more=""):
        self.banner.setText(f"<b style='color:{color}'>{html.escape(text)}</b>" + (f"<br>{html.escape(more)}" if more else ""))

    def _ended(self, code: int, problem: str):
        t, self.thread_ = self.thread_, None
        t.wait()
        self.code = code
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)
        text = self.log.toPlainText()
        if self.stopped:
            self._show("Stopped", "#7a7f87")
        elif crashed(code, text):
            last = next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), "")
            hint = "" if self.method.currentData() else "Try the method Taylor polynomials. "
            self._show("The solver failed: an error inside pdae-asymp, not in your model", "#c0392b", hint + last)
        elif problem or code not in OUTCOME:
            self._show(f"The solver failed: {problem or f'exit code {code}'}", "#c0392b")
        else:
            what, color = OUTCOME[code]
            facts = [re.sub(r"\s+", " ", ln.strip()) for ln in text.splitlines()
                     if re.match(r"\s*(Est\. rel\. err|Degree|Error|error)", ln)]
            self._show(what, color, "   ".join(facts[:3]))
        if os.path.isfile(self.png):
            pix = QPixmap(self.png)
            os.remove(self.png)
            if not pix.isNull():
                self.image.setPixmap(pix)
                if code == 0:
                    self.tabs.setCurrentWidget(self.image)
        if self.closing:
            self.close()

    def closeEvent(self, ev):
        if self.busy():                      # end the solver first; the window closes when it has ended
            self.closing = True
            self.stop()
            ev.ignore()
            return
        if not self.closing and not self._may_discard():
            ev.ignore()
            return
        super().closeEvent(ev)

    def reject(self):
        self.close()
