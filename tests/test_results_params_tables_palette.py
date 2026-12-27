"""Tests for Milestone D: Results Parameters (results.params), Table I/O (CSV/TSV/TXT import,
Full Precision / Scientific Notation, pure-Python .xlsx Excel export, one-click Table Graph),
and Ctrl+K Command Palette."""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core import project, table_io
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Frame, Solution, Topology


def _synthetic_solution(mesh, fn):
    sol = Solution.__new__(Solution)
    sol.folder = ""
    sol.meta = {"kind": "study.stationary", "times": [], "freqs": [], "neig": 0, "warnings": [], "physics": ["ht"], "axi": False}
    topo = Topology.__new__(Topology)
    topo.nodes = mesh.nodes.copy()
    topo.sdim, topo.scale, topo.unit, topo.order = mesh.sdim, mesh.scale, mesh.unit, mesh.order
    topo.bulk, topo.bnd, topo.quality, topo.point_nodes = mesh.bulk, mesh.bnd, mesh.quality, mesh.point_nodes
    sol.topo, sol.sdim, sol.unit, sol.scale, sol.kind = topo, topo.sdim, topo.unit, topo.scale, "study.stationary"
    sol.frames = [Frame(file="", label="Stationary", value=0.0)]
    sol._bulk = sol._bnd = None
    sol._cache = {}
    sol.moving = False
    sol._geom_frame = 0
    sol._frame_nodes = None
    sol._cmatrix = None
    sol._scalars = (None, {})
    sol._side_cache = (None, {})
    sol.params, sol.variables, sol.operators, sol.user_funcs, sol.efc, sol.globals = {}, {}, {}, {}, {}, {}
    sol.flux_boundaries = set()
    P = topo.nodes * topo.scale
    arr = {"temperature": np.asarray(fn(P), float)}
    sol.arrays = lambda i, side=None: arr
    sol.sides = lambda i: {}
    return sol


# --------------------------------------------------------------------------- Results Parameters
def test_results_parameters_evaluate_without_invalidating_solution():
    from elmerstudio.ui.main_window import _inputs

    m = B.new_model("2D")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="1")
    m.global_defs.child("params").props["table"] = [
        {"name": "Tref", "expr": "300[K]", "descr": "Reference temperature"},
    ]
    mesh = build_mesh(m)
    sol = _synthetic_solution(mesh, lambda P: 300.0 + 50.0 * P[:, 0])

    inputs_before = _inputs(m)
    rp = m.create("results.params", m.results)
    rp.props["table"] = [
        {"name": "dT_scale", "expr": "2.5", "descr": "Postprocessing gain"},
        {"name": "T_thresh", "expr": "Tref + 10[K]*dT_scale", "descr": "Derived threshold"},
    ]
    # Editing Results > Parameters must NOT invalidate solver inputs
    assert _inputs(m) == inputs_before

    rparams = m.results_parameters()
    assert rparams["Tref"] == pytest.approx(300.0)
    assert rparams["dT_scale"] == pytest.approx(2.5)
    assert rparams["T_thresh"] == pytest.approx(325.0)

    bind_results(m, sol)
    val = sol.evaluate("(T - T_thresh) * dT_scale", 0)
    expected = (300.0 + 50.0 * mesh.nodes[:, 0] - 325.0) * 2.5
    assert np.allclose(val, expected)


# --------------------------------------------------------------------------- Pure-Python Table I/O & Excel .xlsx
def test_table_io_parse_and_export_csv_txt_xlsx(tmp_path):
    # CSV with header and comment
    csv_in = tmp_path / "exp.csv"
    csv_in.write_text("# Lab measurement\nTime (s),Voltage (V),Label\n0.0,1.234567890123,start\n0.5,2.5,mid\n", encoding="utf-8")
    cols, rows = table_io.parse_table_file(str(csv_in))
    assert cols == ["Time (s)", "Voltage (V)", "Label"]
    assert len(rows) == 2
    assert rows[0][0] == 0.0
    assert rows[0][1] == pytest.approx(1.234567890123)
    assert rows[0][2] == "start"

    # Whitespace-delimited without header
    txt_in = tmp_path / "plain.txt"
    txt_in.write_text("% comment\n1.0 10.5\n2.0 20.5\n", encoding="utf-8")
    c2, r2 = table_io.parse_table_file(str(txt_in))
    assert c2 == ["Col 1", "Col 2"]
    assert r2 == [[1.0, 10.5], [2.0, 20.5]]

    # Formatting modes
    assert table_io.format_cell(math.pi, full_precision=False, scientific=False) == "3.14159"
    assert table_io.format_cell(math.pi, full_precision=True, scientific=False).startswith("3.14159265358979")
    assert "e+00" in table_io.format_cell(math.pi, full_precision=False, scientific=True)

    # Excel .xlsx export (pure stdlib OpenXML)
    xlsx_out = tmp_path / "out.xlsx"
    table_io.write_xlsx(str(xlsx_out), ["x <m>", "V & I"], [[0.0, 1.23456789012345], [1.0, "ok"]], sheet_name="Test/Sheet")
    assert xlsx_out.is_file()
    with zipfile.ZipFile(xlsx_out) as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "xl/workbook.xml", "xl/worksheets/sheet1.xml"} <= names
        # Every XML part must parse cleanly
        for nm in names:
            ET.fromstring(zf.read(nm))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        vals = [el.text for el in sheet.findall(".//s:v", ns)]
        assert "1.23456789012345" in vals
        texts = [el.text for el in sheet.findall(".//s:t", ns)]
        assert "x <m>" in texts and "V & I" in texts and "ok" in texts

    # Column letter helper past Z
    assert table_io._col_letter(0) == "A"
    assert table_io._col_letter(25) == "Z"
    assert table_io._col_letter(26) == "AA"


# --------------------------------------------------------------------------- Command Palette fuzzy search & GUI
def test_command_palette_fuzzy_scoring():
    from elmerstudio.ui.command_palette import PaletteEntry, filter_entries

    entries = [
        PaletteEntry("Command", "Build Mesh", "Generate mesh", lambda: None, "F8"),
        PaletteEntry("Command", "Save Model Only", "Compact archive", lambda: None),
        PaletteEntry("Node", "Solid Mechanics", "Component 1", lambda: None),
        PaletteEntry("Example", "Copper Busbar", "busbar", lambda: None),
    ]
    res = filter_entries(entries, "bm")
    assert res and res[0].label == "Build Mesh"
    res2 = filter_entries(entries, "solid")
    assert res2 and res2[0].label == "Solid Mechanics"
    res3 = filter_entries(entries, "busbar")
    assert res3 and res3[0].label == "Copper Busbar"


def test_table_pane_precision_import_export_and_palette_gui(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from elmerstudio.ui import theme
    from elmerstudio.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app, 9.0)
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    try:
        m = B.new_model("2D")
        w._set_model(m, None, project.new_workdir())

        # Import CSV -> creates Table node under Results > Tables
        csv_file = tmp_path / "curve.csv"
        csv_file.write_text("x,y\n0.0,1.2345678901234\n1.0,2.718281828459\n", encoding="utf-8")
        assert w.import_table_dialog(str(csv_file)) is True
        tbls = m.results.child("results.tables").children
        assert any(t.label == "curve" for t in tbls)

        # Toggle Full Precision & Scientific Notation live
        assert w.table.table.item(0, 1).text() == "1.23457"
        w.table.set_full_precision(True)
        assert w.table.table.item(0, 1).text().startswith("1.234567890123")
        w.table.set_scientific(True)
        assert "e+00" in w.table.table.item(0, 1).text()

        # Export to .xlsx & .txt directly from TablePane
        xlsx_p = str(tmp_path / "exported.xlsx")
        txt_p = str(tmp_path / "exported.txt")
        assert w.table.export(xlsx_p) is True
        assert w.table.export(txt_p) is True
        assert os.path.isfile(xlsx_p) and os.path.isfile(txt_p)

        # One-click Table Graph creates pg1d + plot.tablegraph
        w.table._request_plot()
        pgs = [c for c in m.results.children if c.kind == "pg1d"]
        assert pgs and any(ch.kind == "plot.tablegraph" for ch in pgs[-1].children)

        # Command Palette entries include Commands, Nodes, Physics, Examples
        entries = w.palette_entries()
        cats = {e.category for e in entries}
        assert {"Command", "Node", "Add Physics", "Example"} <= cats
        mesh_entry = next(e for e in entries if e.category == "Node" and e.label == "Mesh 1")
        mesh_entry.callback()
        assert w.tree.current().kind == "mesh"
    finally:
        w.stop_job()
        w.dirty = False
        w.close()
