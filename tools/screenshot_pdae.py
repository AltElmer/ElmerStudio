"""Walk the pdae-asymp tutorial (hollow cylinder, two materials, plate with a hole, heating up, the .pmo editor) in the
real GUI and save screenshots.  pdae-asymp must be found (see elmerstudio/core/backends/pdae/install.py).

    python tools/screenshot_pdae.py [outdir] [step ...]          steps: cylinder wall hole time slab block pmo
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "pdae")]
warnings.filterwarnings("ignore")

from PySide6.QtCore import QPoint, QRectF, QSettings  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

STEPS = ("cylinder", "wall", "hole", "time", "slab", "block", "pmo")


class Walk:
    def __init__(self, out: str):
        from elmerstudio.ui import theme
        from elmerstudio.ui.main_window import MainWindow
        from screenshot_tour import redact_messages
        self.out, self.saved = out, []
        os.makedirs(out, exist_ok=True)
        self.app = QApplication.instance() or QApplication(sys.argv[:1])
        theme.apply(self.app)
        self.w = w = MainWindow(None, show_new=False)
        w.no_modal = True
        w.qs = QSettings(os.path.join(tempfile.mkdtemp(prefix="es_qs_"), "s.ini"), QSettings.IniFormat)
        redact_messages(w)
        say = w.messages.add
        w.messages.add = lambda text, kind="info", node="": say(re.sub(r"\(\S*[\\/]python[\d.]*(\.exe)?\)", "(<python>)", text), kind)
        w.resize(1600, 960)
        w.show()
        self.settle()

    def settle(self, seconds=0.3):
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.app.processEvents()
            time.sleep(0.005)

    def wait(self, cond, timeout=600):
        t0 = time.time()
        while not cond():
            self.app.processEvents()
            time.sleep(0.01)
            if time.time() - t0 > timeout:
                raise TimeoutError
        self.settle()

    def shot(self, name, widget=None):
        w, path = self.w, os.path.join(self.out, f"tutorial_pdae_{name}.png")
        if widget is not None:                  # a dialog: grab it alone
            self.settle()
            widget.grab().save(path)
            self.saved.append(path)
            return
        w.settings.refresh()
        self.settle()
        pm = w.grab()
        pl = w.graphics.plotter
        if pl is not None and w.central.currentIndex() == 0 and w.gstack.currentIndex() == 0:
            pl.render()
            img = pl.screenshot(return_img=True)
            qi = QImage(img.copy().data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format_RGB888).copy()
            pos = pl.interactor.mapTo(w, QPoint(0, 0))
            p = QPainter(pm)
            p.drawImage(QRectF(pos.x(), pos.y(), pl.interactor.width(), pl.interactor.height()), qi)
            p.end()
        pm.save(path)
        self.saved.append(path)

    def load(self, name):
        from elmerstudio.core import project
        from models import MODELS
        w = self.w
        w._set_model(MODELS[name]()[0], None, project.new_workdir())
        w.build_geometry()
        self.wait(lambda: not w.busy() and w.geo is not None)
        st = w.model.studies()[0]
        w.tree.select(st)
        w.set_prop(st, "backend", "pdae")
        w.update_actions()
        self.settle()
        return st

    def solve(self, st, group=0):
        w = self.w
        w.compute(st)
        self.wait(lambda: not w.busy())
        groups = w.plot_groups()
        if not groups:
            raise RuntimeError(w.messages.view.toPlainText()[-1500:])
        w.tree.select(groups[group])
        w.plot(groups[group])
        self.settle(1.0)
        return groups[group]

    # -- the steps
    def cylinder(self):
        st = self.load("hollow_cylinder")
        self.shot("1_solver_backend")
        w = self.w
        w.tree.select(w.model.component.child("mesh"))
        self.settle()
        self.shot("2_no_mesh")
        before = set(w.findChildren(QDialog))
        w.show_pdae_model(st)
        dlg = next(iter(set(w.findChildren(QDialog)) - before))
        dlg.show()
        self.shot("3_model", dlg)
        dlg.close()
        self.solve(st)
        self.shot("4_temperature")

    def wall(self):
        self.solve(self.load("two_materials"))
        self.shot("5_two_materials")

    def hole(self):
        self.solve(self.load("plate_with_hole"))
        self.shot("6_stress")

    def time(self):
        self.solve(self.load("heating_up"))
        self.shot("7_heating_up")

    def slab(self):
        self.solve(self.load("cooled_slab"))
        self.shot("8_not_converged")

    def block(self):
        self.solve(self.load("heated_block"))
        self.shot("9_block")

    def pmo(self):
        import shutil
        d = tempfile.mkdtemp(prefix="es_pmo_")
        path = shutil.copy(os.path.join(ROOT, "examples", "pdae", "cooling_fin.pmo"), d)
        dlg = self.w.open_pmo(path)
        dlg.integral.setText("at(x=0): -k*pder(T, x)")
        dlg.run()
        self.wait(lambda: not dlg.busy())
        self.settle(0.5)
        self.shot("10_pmo_editor", dlg)
        dlg.close()


def main() -> int:
    args = sys.argv[1:]
    steps = [a for a in args if a in STEPS] or STEPS
    out = next((a for a in args if a not in STEPS), os.path.join(ROOT, "docs", "modules", "ROOT", "images", "screenshots"))
    walk = Walk(out)
    try:
        for s in steps:
            getattr(walk, s)()
    finally:
        walk.w.dirty = False
        walk.w.stop_job()
        print("\n".join(walk.saved))
        text = walk.w.messages.view.toPlainText()
        print("MESSAGES:", text[-3000:])
        walk.w.close()
        walk.settle()
    return 0


if __name__ == "__main__":
    sys.exit(main())
