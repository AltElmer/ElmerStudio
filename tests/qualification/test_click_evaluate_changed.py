"""CHANGED variant tests for result click evaluation (ladder row 11): other physics, geometry and
sizes than tests/test_click_evaluate.py, each with a closed-form value that the clicked row must also match.

Reference tests: test_click_evaluate.py::test_click_on_2d_electrostatics_reports_point_evaluation_values
         test_click_evaluate.py::test_click_on_2d_magnetic_flux_density
         test_click_evaluate.py::test_click_on_3d_electrostatics
         test_click_evaluate.py::test_click_on_a_deformed_plot_reports_the_material_point
         test_click_evaluate.py::test_a_plot_with_its_own_dataset_reports_from_that_dataset
WRONG:  test_click_evaluate.py::test_click_unit_follows_the_plot_unit_and_off_geometry_adds_nothing
CHANGED: Different geometry/physics/units/order from all tutorials
"""
from __future__ import annotations

import math
import os
import tempfile
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from elmerstudio.core import builder as B  # noqa: E402
from elmerstudio.core import project  # noqa: E402
from elmerstudio.core.geometry import build_geometry  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from elmerstudio.ui.main_window import MainWindow
    for name in ("warning", "critical", "information", "question", "about"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: 0))
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(os.path.join(tempfile.mkdtemp(prefix="es_qs_"), "s.ini"), QSettings.IniFormat)
    w.resize(1400, 860)
    w.show()
    w.activateWindow()
    yield w
    w.dirty = False
    w.stop_job()
    w.close()
    app.processEvents()


def _settle(w, n=15, limit=300):
    for _ in range(n):
        QApplication.processEvents()
        time.sleep(0.005)
    t0 = time.time()
    while w.busy() and time.time() - t0 < limit:
        QApplication.processEvents()
        time.sleep(0.01)
    for _ in range(n):
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _solve(w, m, studies=None):
    w._set_model(m, None, project.new_workdir())
    w.build_geometry()
    _settle(w)
    for st in studies or m.studies():
        w.compute(st)
        _settle(w)


def _graphics_ok(w):
    return w.graphics._ok and w.graphics.plotter.interactor.isVisible() and \
        w.graphics.plotter.ren_win.GetSize()[0] > 50


def _show(w, pg):
    w.plot(pg)
    _settle(w)
    if not _graphics_ok(w):
        pytest.skip("no rendered Graphics window")
    assert w.graphics.mode == "results" and w.current_plot is pg


def _display(w, p):
    r = w.graphics.plotter.renderer
    r.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0, 1.0)
    r.WorldToDisplay()
    return r.GetDisplayPoint()[:2]


def _click(w, p):
    """A real left click at world point *p* (the plotted coordinates)."""
    _click_display(w, _display(w, p))


def _click_display(w, xy):
    inter = w.graphics.plotter.interactor
    dpr = inter.devicePixelRatioF()
    h = w.graphics.plotter.ren_win.GetSize()[1]
    pos = QPoint(int(round(xy[0] / dpr)), int(round((h - 1 - xy[1]) / dpr)))
    QTest.mouseMove(inter, pos)
    _settle(w, 5, 1)
    QTest.mouseClick(inter, Qt.LeftButton, Qt.NoModifier, pos)
    _settle(w, 5, 1)


def _table(w, nd):
    tables = w.model.results.child("results.tables")
    return next((t for t in tables.children if t.meta.get("source") == f"click:{nd}D"), None)


def _rows(w, nd):
    t = _table(w, nd)
    return [] if t is None else [dict(zip(t.props["columns"], r)) for r in t.props["rows"]]


def _point_evaluation(w, data_tag, x0, expr, unit=""):
    """The value of a Point Evaluation node at *x0* (geometry units), evaluated by the window."""
    m = w.model
    keys = ("x", "y", "z")[:len(x0)]
    node = m.create("eval.point", m.results.child("results.derived"), data=data_tag,
                    exprs=[{"expr": expr, "unit": unit, "descr": ""}], **{k: repr(float(v)) for k, v in zip(keys, x0)})
    w.evaluate_node(node)
    _settle(w)
    tbl = next(t for t in m.results.child("results.tables").children if t.meta.get("source") == node.tag)
    return float(tbl.props["rows"][-1][-1]), tbl.props["columns"][-1]


def _coords(row, n):
    return [v for k, v in row.items() if k.split(" ")[0] in ("x", "y", "z", "r")][:n]


def _value(row, start):
    return next(v for k, v in row.items() if k.startswith(start))


def _pg(w, label):
    return next(g for g in w.plot_groups() if g.label.startswith(label))


# ---------------------------------------------------------------- CHANGED models (SI geometry; each has a closed form)

def _ht2d():
    """Copper bar 0.1 x 0.05 m: T = 373.15 K at x = 0, inward flux q0 on x = 0.1, the rest insulated:
    T(x) = T0 + q0 x / k, k = 400 W/(m K), a straight line in x only."""
    m = B.new_model("2D", ["ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.1", h="0.05")
    B.add_material(m, "Copper", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.ht")
    B.add_feature(m, ph, "ht.temperature", geo.select("boundary", xmax=0), T0="373.15[K]")
    B.add_feature(m, ph, "ht.heatflux", geo.select("boundary", xmin=0.1), q0="5e4[W/m^2]")
    return m


def _es2d():
    """Air gap 2 x 3 mm: 50 V on y = 3 mm, ground on y = 0, sides insulated: V = 50 y / h, |D| = eps0 epsr 50 / h."""
    m = B.new_model("2D", ["es"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="2e-3", h="3e-3")
    B.add_material(m, "Air", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.es")
    B.add_feature(m, ph, "es.pot", geo.select("boundary", ymin=3e-3), V0="50[V]")
    B.add_feature(m, ph, "es.ground", geo.select("boundary", ymax=0))
    return m


def _spf2d(H=0.01, L=0.2, U=1e-3):
    """Water channel with a parabolic inlet (the developed Poiseuille profile): u = 6 U y (H - y) / H^2 all along."""
    m = B.new_model("2D", ["spf"], "stationary")
    m.global_defs.child("params").props["table"] = [
        {"name": "H", "expr": f"{H}[m]", "descr": ""}, {"name": "U", "expr": f"{U}[m/s]", "descr": ""},
        {"name": "h_el", "expr": "H/16", "descr": ""}]
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w=str(L), h="H")
    B.add_material(m, "Water, liquid", all_domains=True)
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="h_el", hmin="h_el/10")
    m.create("mesh.ftri", mn)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    B.add_feature(m, ph, "spf.inlet", geo.select("boundary", xmax=0), spec="field", ux="6*U*y*(H-y)/H^2", uy="0")
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", xmin=L))
    return m


def _ht3d():
    """Aluminium block 0.04 x 0.02 x 0.01 m: T = 473.15 K at x = 0, inward flux 1e5 W/m^2 at x = 0.04:
    T(x) = T0 + q0 x / k, k = 238 W/(m K)."""
    m = B.new_model("3D", ["ht"], "stationary")
    m.create("geom.block", m.component.child("geometry"), index=0, w="0.04", d="0.02", h="0.01")
    B.add_material(m, "Aluminum", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.ht")
    B.add_feature(m, ph, "ht.temperature", geo.select("boundary", xmax=0), T0="473.15[K]")
    B.add_feature(m, ph, "ht.heatflux", geo.select("boundary", xmin=0.04), q0="1e5[W/m^2]")
    return m


def _kelvin(row, start="Temperature"):
    """The row's temperature in K whatever unit the plot shows it in."""
    col, v = next((k, v) for k, v in row.items() if k.startswith(start))
    return v + 273.15 if "degC" in col else v


def _click_all(w, targets, nd):
    for i, p in enumerate(targets):
        _click(w, p)
        rows = _rows(w, nd)
        assert len(rows) == i + 1, f"click {i + 1} at {p} added no row: {rows}"
    assert _table(w, nd).label == f"Evaluation {nd}D"
    return _rows(w, nd)


# ---------------------------------------------------------------- CHANGED tests

def test_changed_click_ht_2d(win, elmer):
    """Clicks on a 2D heat-transfer plot report T(x) = T0 + q0 x / k, and the same value a Point Evaluation gives."""
    w = win
    _settle(w)
    m = _ht2d()
    _solve(w, m)
    pg = _pg(w, "Temperature")
    pg.children[0].props["expr"] = "T"
    _show(w, pg)
    targets = [(0.025, 0.012, 0.0), (0.075, 0.038, 0.0), (0.05, 0.025, 0.0)]
    rows = _click_all(w, targets, 2)
    for p, row in zip(targets, rows):
        x0 = _coords(row, 2)
        assert np.allclose(x0, p[:2], atol=1e-3), (x0, p)
        T, _col = _point_evaluation(w, pg.get("data"), x0, "T")
        assert _value(row, "Temperature") == pytest.approx(T, rel=1e-12)
        assert _kelvin(row) == pytest.approx(373.15 + 5e4 * x0[0] / 400.0, abs=1e-3), (x0, row)
    assert w.messages.view.toPlainText().count("Evaluation 2D: (x, y) = (") == 3


def test_changed_click_es_2d_uniform_gap(win, elmer):
    """Clicks on a 2D electrostatics plot report V = 50 y / h and |D| = eps0 epsr 50 / h."""
    w = win
    _settle(w)
    m = _es2d()
    _solve(w, m)
    pg = _pg(w, "Electric Potential")
    pg.children[0].props["expr"] = "V"
    nd = m.create("plot.surface", pg, expr="es.normD")      # (a contour of this uniform field draws nothing to click)
    _show(w, pg)
    from elmerstudio.core.materials import LIBRARY
    epsr = float(LIBRARY["Air"][1].get("epsr", 1.0))
    targets = [(0.5e-3, 0.5e-3, 0.0), (1.5e-3, 1.5e-3, 0.0), (1.0e-3, 2.5e-3, 0.0)]
    rows = _click_all(w, targets, 2)
    for p, row in zip(targets, rows):
        x0 = _coords(row, 2)
        assert np.allclose(x0, p[:2], atol=1.5e-4), (x0, p)       # a click lands on a pixel
        V, _c = _point_evaluation(w, pg.get("data"), x0, "V")
        assert _value(row, "Electric potential") == pytest.approx(V, rel=1e-12, abs=1e-15)
        assert V == pytest.approx(50.0 * x0[1] / 3e-3, abs=1e-6)
        assert _value(row, "Electric displacement field norm") == pytest.approx(8.8541878128e-12 * epsr * 50.0 / 3e-3,
                                                                                rel=1e-3)
    nd.enabled = False


def test_changed_click_spf_2d_poiseuille(win, elmer):
    """Clicks on a 2D flow plot report the parabolic Poiseuille speed 6 U y (H - y) / H^2 at the clicked height."""
    w = win
    _settle(w)
    H, U = 0.01, 1e-3
    m = _spf2d(H=H, U=U)
    _solve(w, m)
    data = _pg(w, "Velocity").get("data")
    pg = m.create("pg2d", m.results, label="Speed")
    pg.props["data"] = data
    m.create("plot.surface", pg, expr="spf.U")
    _show(w, pg)
    targets = [(0.1, 0.002, 0.0), (0.1, 0.005, 0.0), (0.12, 0.008, 0.0)]
    rows = _click_all(w, targets, 2)
    for p, row in zip(targets, rows):
        x0 = _coords(row, 2)
        assert np.allclose(x0, p[:2], atol=6e-4), (x0, p)          # a click lands on a pixel: ~2e-4 m here
        Un, _c = _point_evaluation(w, pg.get("data"), x0, "spf.U")
        assert _value(row, "Velocity magnitude") == pytest.approx(Un, rel=1e-12)
        assert Un == pytest.approx(6 * U * x0[1] * (H - x0[1]) / H ** 2, rel=3e-2)


def test_changed_click_ht_3d_block(win, elmer):
    """A click on a 3D surface plot reports T(x) = T0 + q0 x / k at the picked surface point."""
    w = win
    _settle(w)
    m = _ht3d()
    _solve(w, m)
    pg = _pg(w, "Temperature")
    _show(w, pg)
    pg2 = m.create("pg3d", m.results, label="Surface T")
    pg2.props["data"] = pg.get("data")
    m.create("plot.surface", pg2, expr="T")
    _show(w, pg2)
    g = w.graphics
    hit = None
    for face in ((None, 0.0, None), (None, 0.02, None), (None, None, 0.01)):       # outer faces: y = 0, y = d, z = h
        pts = [(x, face[1] if face[1] is not None else 0.01, face[2] if face[2] is not None else 0.005)
               for x in (0.01, 0.02, 0.03)]
        if all(g.pick_result(_display(w, p)) is not None for p in pts):
            hit = pts
            break
    assert hit is not None, "no outer face of the block is pickable at three x positions"
    rows = _click_all(w, hit, 3)
    for p, row in zip(hit, rows):
        x0 = _coords(row, 3)
        assert np.allclose(x0, p, atol=2e-3), (x0, p)
        assert _kelvin(row) == pytest.approx(473.15 + 1e5 * x0[0] / 238.0, abs=1e-2), (x0, row)
    assert w.messages.view.toPlainText().count("Evaluation 3D: (x, y, z) = (") == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])