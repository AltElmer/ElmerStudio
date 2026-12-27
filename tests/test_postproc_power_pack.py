"""Tests for Milestone B: Result Filter (plot.filter), Join Dataset (dset.join),
Array Dataset (dset.array), side/up/down interface operators, and logical expression syntax."""
from __future__ import annotations

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core import datasets, units
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.results import Frame, Solution, Topology
from elmerstudio.ui.plots import build_scene


def _make_synthetic_solution(mesh, scalar_fn, vec_fn=None, sides_fn=None):
    """Build an in-memory Solution backed by a real Gmsh MeshResult (no ElmerSolver needed)."""
    sol = Solution.__new__(Solution)
    sol.folder = ""
    sol.meta = {"kind": "study.stationary", "times": [], "freqs": [], "neig": 0, "warnings": [], "physics": ["ht"], "axi": False}
    topo = Topology.__new__(Topology)
    topo.nodes = mesh.nodes.copy()
    topo.sdim = mesh.sdim
    topo.scale = mesh.scale
    topo.unit = mesh.unit
    topo.order = mesh.order
    topo.bulk = mesh.bulk
    topo.bnd = mesh.bnd
    topo.quality = mesh.quality
    topo.point_nodes = mesh.point_nodes
    sol.topo = topo
    sol.sdim = topo.sdim
    sol.unit = topo.unit
    sol.scale = topo.scale
    sol.kind = "study.stationary"
    sol.frames = [Frame(file="", label="Stationary", value=0.0)]
    sol._bulk = None
    sol._bnd = None
    sol._cache = {}
    sol.moving = False
    sol._geom_frame = 0
    sol._frame_nodes = None
    sol._cmatrix = None
    sol._scalars = (None, {})
    sol._side_cache = (None, {})
    sol.params = {}
    sol.variables = {}
    sol.operators = {}
    sol.user_funcs = {}
    sol.efc = {}
    sol.globals = {}
    sol.flux_boundaries = set()

    P = topo.nodes * topo.scale
    arr = {"temperature": np.asarray(scalar_fn(P), float)}
    if vec_fn is not None:
        arr["temperature flux"] = np.asarray(vec_fn(P), float)

    def _arrays(i, side=None):
        if side is not None and sides_fn is not None:
            return sides_fn(P, int(side))
        return arr

    sol.arrays = _arrays
    sol.sides = lambda i: ({int(d): sides_fn(P, int(d)) for d in sorted(topo.bulk)} if sides_fn is not None else {})
    return sol


# --------------------------------------------------------------------------- Logical & chained expressions
def test_units_logical_and_chained_comparisons():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y = np.array([0.1, 0.4, 0.6, 0.2, 0.9])
    assert np.allclose(units.evaluate("x > 0.2 && y < 0.5", {"x": x, "y": y}), [0, 1, 0, 1, 0])
    assert np.allclose(units.evaluate("x < 0.1 || y > 0.8", {"x": x, "y": y}), [1, 0, 0, 0, 1])
    assert np.allclose(units.evaluate("!(x > 0.5)", {"x": x}), [1, 1, 1, 0, 0])
    assert np.allclose(units.evaluate("0.2 < x < 0.8", {"x": x}), [0, 1, 1, 1, 0])
    # Scalar on left-hand side with array on right
    assert np.allclose(units.evaluate("0.4 < x", {"x": x}), [0, 0, 1, 1, 1])


# --------------------------------------------------------------------------- plot.filter
def test_plot_filter_attribute_all_any_and_invert():
    m = B.new_model("2D")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="1", h="1")
    mesh = build_mesh(m)
    sol = _make_synthetic_solution(
        mesh,
        scalar_fn=lambda P: 300.0 + 100.0 * P[:, 0],
        vec_fn=lambda P: np.column_stack([P[:, 0], P[:, 1], np.zeros(len(P))]),
    )

    pg = m.create("pg2d", m.results)
    surf = m.create("plot.surface", pg)
    surf.props["expr"] = "T"

    sc_full = build_scene(pg, sol, 0, 2)
    n_full = sc_full.items[0][0].n_cells
    assert n_full > 10

    # Filter: x > 0.5 with element_nodes="all"
    flt = m.create("plot.filter", surf)
    flt.props["expr"] = "x > 0.5"
    flt.props["element_nodes"] = "all"
    sc_all = build_scene(pg, sol, 0, 2)
    ds_all = sc_all.items[0][0]
    assert 0 < ds_all.n_cells < n_full
    assert np.all(np.asarray(ds_all.points)[:, 0] > 0.5 - 1e-12)

    # Filter: element_nodes="any" keeps boundary-straddling cells too (>= "all")
    flt.props["element_nodes"] = "any"
    sc_any = build_scene(pg, sol, 0, 2)
    ds_any = sc_any.items[0][0]
    assert ds_any.n_cells >= ds_all.n_cells
    assert ds_any.n_cells < n_full

    # Filter: invert=True complements selection
    flt.props["element_nodes"] = "all"
    flt.props["invert"] = True
    sc_inv = build_scene(pg, sol, 0, 2)
    ds_inv = sc_inv.items[0][0]
    assert 0 < ds_inv.n_cells < n_full
    assert np.all(np.asarray(ds_inv.points)[:, 0] <= 0.5 + 1e-12)

    # Compound COMSOL-style logical expression (&&)
    flt.props["invert"] = False
    flt.props["expr"] = "T > 340 && y < 0.6"
    sc_cmp = build_scene(pg, sol, 0, 2)
    ds_cmp = sc_cmp.items[0][0]
    assert 0 < ds_cmp.n_cells < ds_all.n_cells
    pts = np.asarray(ds_cmp.points)
    assert np.all(pts[:, 0] > 0.4 - 1e-12)
    assert np.all(pts[:, 1] < 0.6 + 1e-12)

    # Filter also works on plot.mesh
    mp = m.create("plot.mesh", pg)
    mflt = m.create("plot.filter", mp)
    mflt.props["expr"] = "x < 0.5"
    sc_mesh = build_scene(pg, sol, 0, 2)
    assert sc_mesh.items[1][0].n_cells < n_full


# --------------------------------------------------------------------------- dset.join (same mesh & cross-mesh)
def test_join_dataset_same_mesh_and_cross_mesh():
    # Fine mesh & coarser mesh of the same [0,1]x[0,1] square
    m1 = B.new_model("2D")
    m1.create("geom.rectangle", m1.component.child("geometry"), index=0, w="1", h="1")
    m1.component.child("mesh").props["size"] = "4"  # Fine
    mesh1 = build_mesh(m1)

    m2 = B.new_model("2D")
    m2.create("geom.rectangle", m2.component.child("geometry"), index=0, w="1", h="1")
    m2.component.child("mesh").props["size"] = "7"  # Coarser
    mesh2 = build_mesh(m2)
    assert len(mesh1.nodes) != len(mesh2.nodes)

    sol1 = _make_synthetic_solution(
        mesh1,
        scalar_fn=lambda P: 300.0 + 100.0 * P[:, 0],
        vec_fn=lambda P: np.column_stack([2.0 * P[:, 0], P[:, 1], np.zeros(len(P))]),
    )
    sol1_b = _make_synthetic_solution(
        mesh1,
        scalar_fn=lambda P: 300.0 + 40.0 * P[:, 0],
        vec_fn=lambda P: np.column_stack([0.5 * P[:, 0], 0.25 * P[:, 1], np.zeros(len(P))]),
    )
    sol2_coarse = _make_synthetic_solution(
        mesh2,
        scalar_fn=lambda P: 300.0 + 40.0 * P[:, 0],
    )

    P1 = mesh1.nodes * mesh1.scale

    # Same-mesh join: exact zero-interpolation algebra
    jv_diff = datasets.JoinView(sol1, sol1_b, method="difference")
    assert jv_diff._same_mesh is True
    assert np.allclose(jv_diff.evaluate("T", 0), 60.0 * P1[:, 0], atol=1e-12)

    jv_sum = datasets.JoinView(sol1, sol1_b, method="sum")
    assert np.allclose(jv_sum.evaluate("T", 0), 600.0 + 140.0 * P1[:, 0], atol=1e-12)

    jv_gen = datasets.JoinView(sol1, sol1_b, method="general", expr="abs(data1 - data2) / data2")
    expected_rel = np.abs(60.0 * P1[:, 0]) / (300.0 + 40.0 * P1[:, 0])
    assert np.allclose(jv_gen.evaluate("T", 0), expected_rel, rtol=1e-12)

    # Vector join
    vdiff = jv_diff.evaluate_vector("ht.tflux", 0)
    assert np.allclose(vdiff[:, 0], 1.5 * P1[:, 0], atol=1e-12)
    assert np.allclose(vdiff[:, 1], 0.75 * P1[:, 1], atol=1e-12)

    # Cross-mesh join: automatic VTK spatial interpolation onto Data 1's mesh
    jv_cross = datasets.JoinView(sol1, sol2_coarse, method="difference")
    assert jv_cross._same_mesh is False
    got_cross = jv_cross.evaluate("T", 0)
    ok = np.isfinite(got_cross)
    assert np.mean(ok) > 0.99
    assert np.allclose(got_cross[ok], 60.0 * P1[ok, 0], atol=1e-4)

    # Full dataset node resolution through datasets.resolve()
    dsets = m1.results.child("results.datasets")
    ds1 = m1.create("dset.solution", dsets)
    ds2 = m1.create("dset.solution", dsets)
    jn = m1.create("dset.join", dsets)
    jn.props["data1"] = ds1.tag
    jn.props["data2"] = ds2.tag
    jn.props["method"] = "difference"
    sol_map = {ds1.tag: sol1, ds2.tag: sol2_coarse}
    resolved, _post = datasets.resolve(m1, jn, lambda d: sol_map[d.tag])
    assert isinstance(resolved, datasets.JoinView)
    vals = resolved.evaluate("T", 0)
    assert np.allclose(vals[np.isfinite(vals)], 60.0 * P1[np.isfinite(vals), 0], atol=1e-4)


# --------------------------------------------------------------------------- dset.array
def test_array_dataset_tiling_and_integrals():
    m = B.new_model("2D")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.5")
    mesh = build_mesh(m)
    sol = _make_synthetic_solution(mesh, scalar_fn=lambda P: 10.0 + 2.0 * P[:, 0])

    dsets = m.results.child("results.datasets")
    ds1 = m.create("dset.solution", dsets)
    arr = m.create("dset.array", dsets)
    arr.props["data"] = ds1.tag
    arr.props["nx"] = 3
    arr.props["ny"] = 2

    view, _post = datasets.resolve(m, arr, lambda _d: sol)
    assert isinstance(view, datasets.ArrayView)
    assert len(view.topo.nodes) == 6 * len(sol.topo.nodes)
    assert view.bulk_grid().n_cells == 6 * sol.bulk_grid().n_cells
    lo = view.topo.nodes.min(axis=0)
    hi = view.topo.nodes.max(axis=0)
    assert hi[0] - lo[0] == pytest.approx(3.0, rel=1e-6)
    assert hi[1] - lo[1] == pytest.approx(1.0, rel=1e-6)

    # Integral scales by 6, average stays invariant
    base_int = sol.integrate("T", 0, level="domain")
    arr_int = view.integrate("T", 0, level="domain")
    assert arr_int == pytest.approx(6.0 * base_int, rel=1e-9)
    assert view.integrate("T", 0, level="domain", average=True) == pytest.approx(
        sol.integrate("T", 0, level="domain", average=True), rel=1e-9
    )

    # Scene builds cleanly on ArrayView
    pg = m.create("pg2d", m.results)
    surf = m.create("plot.surface", pg)
    surf.props["expr"] = "T"
    sc = build_scene(pg, view, 0, 2)
    assert sc.items[0][0].n_cells == 6 * sol.bulk_grid().n_cells


# --------------------------------------------------------------------------- side(), up(), down() operators
def test_side_up_and_down_interface_operators():
    m = B.new_model("2D")
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="0.5", h="1", x="0", y="0")
    m.create("geom.rectangle", g, index=1, w="0.5", h="1", x="0.5", y="0")
    mesh = build_mesh(m)
    assert set(mesh.bulk.keys()) == {1, 2}

    def sides_fn(P, dom):
        # Discontinuous field across x = 0.5 interface: 10.0 on domain 1, 50.0 on domain 2
        val = 10.0 if dom == 1 else 50.0
        return {"temperature": np.full(len(P), val, dtype=float)}

    sol = _make_synthetic_solution(
        mesh,
        scalar_fn=lambda P: np.where(P[:, 0] < 0.5, 10.0, 50.0),
        sides_fn=sides_fn,
    )
    m1 = sol._node_mask("domain", [1])
    m2 = sol._node_mask("domain", [2])
    iface = m1 & m2
    assert np.any(iface), "Expected shared interface nodes between domains 1 and 2"

    s1 = sol.evaluate("side(1, T)", 0)
    s2 = sol.evaluate("side(2, T)", 0)
    assert np.allclose(s1[m1], 10.0)
    assert np.allclose(s1[~m1], 0.0)
    assert np.allclose(s2[m2], 50.0)
    assert np.allclose(s2[~m2], 0.0)

    dn = sol.evaluate("down(T)", 0)
    up = sol.evaluate("up(T)", 0)
    jump = sol.evaluate("up(T) - down(T)", 0)
    assert np.allclose(dn[iface], 10.0)
    assert np.allclose(up[iface], 50.0)
    assert np.allclose(jump[iface], 40.0)
    assert np.allclose(jump[~iface], 0.0)
