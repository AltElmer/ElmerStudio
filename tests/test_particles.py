"""Analytical verification of physical pathlines, scalar exposure and censored RTD."""
import csv
import json
import time

import numpy as np
import pyvista as pv
import pytest

from elmerstudio.core.particles import (MeshField, Release, TraceResult, TrackingSettings,
                                       make_release, release_times, trace)


def field2d(velocity=lambda x, t: np.column_stack((np.ones(len(x)), np.zeros((len(x), 2)))),
            times=None, scalar=None, nx=11, ny=11, hole=False, xs=None, ys=None):
    xs = np.linspace(0, 1, nx) if xs is None else np.asarray(xs)
    ys = np.linspace(0, 1, ny) if ys is None else np.asarray(ys)
    nx, ny = len(xs), len(ys)
    x, y = np.meshgrid(xs, ys)
    pts = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if hole and nx // 3 <= i < 2 * nx // 3 and ny // 3 <= j < 2 * ny // 3:
                continue
            a = j * nx + i
            faces.extend((3, a, a + 1, a + nx + 1, 3, a, a + nx + 1, a + nx))
    grid = pv.PolyData(pts, np.array(faces)).cast_to_unstructured_grid()
    # Label the actual exterior (including hole) after constructing it once.
    prototype = MeshField(grid, lambda i: velocity(pts, 0))
    boundary = prototype.boundary.copy()
    centers = boundary.cell_centers().points
    bid = np.full(boundary.n_cells, 3)
    bid[np.isclose(centers[:, 0], 0)] = 1
    bid[np.isclose(centers[:, 0], 1)] = 2
    boundary.cell_data["bnd"] = bid

    def load(i):
        t = 0 if times is None else times[i]
        v = velocity(pts, t)
        return v if scalar is None else np.column_stack((v, scalar(pts, t)))
    return MeshField(grid, load, times=times, boundary=boundary, scalars=() if scalar is None else ("exposure",))


def test_uniform_exit_and_scalar(tmp_path):
    f = field2d(scalar=lambda x, t: np.full(len(x), 7.0))
    r = trace(f, Release([[0.1, 0.25], [0.2, 0.75]]),
              TrackingSettings(max_time=2, max_step=0.3, outlets=(2,), walls=(3,)))
    for p, expected in zip(r.trajectories, (0.9, 0.8)):
        assert p.status == "outlet", p.summary()
        assert p.boundary == 2
        assert abs(p.residence_time - expected) < 1e-8
        assert abs(p.path_length[-1] - expected) < 1e-8
        assert abs(p.integrals["exposure"][-1] - 7 * expected) < 1e-7
        assert np.all(np.diff(p.time) > 0)
    print("uniform maximum residence-time error (s):",
          max(abs(p.residence_time - expected) for p, expected in zip(r.trajectories, (0.9, 0.8))))
    print("constant exposure maximum error:",
          max(abs(p.integrals["exposure"][-1] - 7 * expected)
              for p, expected in zip(r.trajectories, (0.9, 0.8))))
    r.export_csv(tmp_path / "paths.csv")
    with open(tmp_path / "paths.csv") as inp:
        rows = list(csv.DictReader(inp))
    assert len(rows) == sum(len(p.time) for p in r.trajectories)
    assert float(rows[-1]["x"]) == pytest.approx(1.0, abs=1e-9)
    assert "statistical_weight" in rows[0] and "integral_exposure" in rows[0]
    with open(tmp_path / "paths_particles.csv") as inp:
        summaries = list(csv.DictReader(inp))
    assert summaries[0]["termination_status"] == "outlet"
    assert json.loads((tmp_path / "paths_rtd.json").read_text())["outlet_recovery_fraction"] == 1
    r.save(tmp_path / "paths.npz")
    loaded = TraceResult.load(tmp_path / "paths.npz")
    assert loaded.trajectories[1].summary() == r.trajectories[1].summary()
    assert np.array_equal(loaded.trajectories[0].position, r.trajectories[0].position)
    poly = r.polydata()
    poly.save(tmp_path / "paths.vtp")
    assert pv.read(tmp_path / "paths.vtp").n_points == len(rows)
    assert "termination_status" in poly.point_data and "velocity" in poly.point_data


def test_spatial_scalar():
    f = field2d(scalar=lambda x, t: x[:, 0])
    p = trace(f, Release([[0.1, 0.5]]), TrackingSettings(max_time=2, outlets=(2,))).trajectories[0]
    assert p.integrals["exposure"][-1] == pytest.approx((1 - 0.1 ** 2) / 2, abs=2e-8)


def test_rotation_accuracy_and_step_sensitivity():
    def rotation(x, t):
        return np.column_stack((-(x[:, 1] - 0.5), x[:, 0] - 0.5, np.zeros(len(x))))
    f = field2d(rotation)
    errors = []
    for tol in (1e-3, 1e-7):
        p = trace(f, Release([[0.7, 0.5]]), TrackingSettings(max_time=2 * np.pi, max_step=0.5,
                                                         rtol=tol, atol=tol * 0.01)).trajectories[0]
        assert p.status == "max_time", p.summary()
        errors.append(np.linalg.norm(p.position[-1] - [0.7, 0.5, 0]))
    assert errors[1] < 2e-6 and errors[1] < errors[0] / 100
    print("rotation final-position errors (m):", errors)


def test_transient_physical_time_and_zero_velocity():
    def velocity(x, t):
        return np.column_stack((np.full(len(x), t), np.zeros((len(x), 2))))
    f = field2d(velocity, times=[0, 0.3, 0.7, 1.0], scalar=lambda x, t: np.full(len(x), 2 * t))
    p = trace(f, Release([[0.1, 0.5]]), TrackingSettings(max_time=2, max_step=0.4)).trajectories[0]
    assert p.status == "end_of_data"
    assert p.position[-1, 0] == pytest.approx(0.6, abs=1e-8)
    assert p.integrals["exposure"][-1] == pytest.approx(1, abs=1e-8)
    with pytest.raises(ValueError, match="extrapolate"):
        f.sample([[0.2, 0.2, 0]], 1.01)
    with pytest.raises(ValueError, match="Release times"):
        trace(f, Release([[0.2, 0.2]], times=-0.01))


def test_internal_obstacle_cannot_be_skipped():
    f = field2d(nx=10, ny=10, hole=True)
    p = trace(f, Release([[0.1, 0.5]]),
              TrackingSettings(max_time=2, max_step=2, walls=(3,), outlets=(2,))).trajectories[0]
    assert p.status == "wall", p.summary()
    assert p.position[-1, 0] == pytest.approx(1 / 3, abs=1e-9)
    assert p.residence_time == pytest.approx(1 / 3 - 0.1, abs=1e-8)
    assert max(p.position[:, 0]) <= 1 / 3 + 1e-10
    narrow = field2d(hole=True, xs=[0, 0.4, 0.4001, 1], ys=[0, 0.3, 0.7, 1])
    p = trace(narrow, Release([[0.1, 0.5]]),
              TrackingSettings(max_time=2, max_step=0.8, walls=(3,))).trajectories[0]
    assert p.status == "wall"
    assert p.position[-1, 0] == pytest.approx(0.4, abs=1e-9)


def test_statuses_weights_cancellation_and_stagnation():
    f = field2d()
    r = trace(f, Release([[0.9, 0.2], [0.1, 0.2]], weights=[1, 3]),
              TrackingSettings(max_time=0.2, max_step=0.1, outlets=(2,)))
    s = r.statistics(4)
    assert s["counts"] == {"outlet": 1, "max_time": 1}
    assert s["outlet_recovery_fraction"] == 0.25
    assert s["incomplete_fraction"] == 0.75
    assert s["mean"] == pytest.approx(0.1, abs=1e-8)
    assert s["cdf"][-1] == 0.25
    assert np.dot(s["pdf"], np.diff(s["bin_edges"])) == pytest.approx(0.25)
    c = trace(f, Release([[0.2, 0.2], [0.3, 0.3]]), cancel=lambda: True)
    assert all(p.status == "cancelled" for p in c.trajectories)
    assert c.statistics()["status_fractions"]["cancelled"] == 1
    assert c.polydata().n_verts == 2
    zero = field2d(lambda x, t: np.zeros((len(x), 3)))
    assert trace(zero, Release([[0.5, 0.5]])).trajectories[0].status == "stagnated"
    bad = trace(f, Release([[1.1, 0.5]]))
    assert bad.trajectories[0].status == "numerical_failure"
    assert bad.trajectories[0].diagnostic
    short = trace(f, Release([[0.1, 0.5]]), TrackingSettings(max_steps=1, max_step=0.01))
    assert short.trajectories[0].status == "numerical_failure"
    assert trace(f, Release([[0.9, 0.5]]), TrackingSettings(max_time=2)).trajectories[0].status == "open_boundary"


def test_release_modes_schedule_and_reproducibility(tmp_path):
    f = field2d()
    kwargs = dict(mode="boundary", boundaries=(1,), count=50, seed=7)
    a, b = make_release(f, **kwargs), make_release(f, **kwargs)
    assert np.array_equal(a.positions, b.positions)
    assert a.positions[:, 0].min() > 0
    assert a.positions[:, 0].max() < 1e-6
    assert a.positions[:, 1].min() < 0.1 and a.positions[:, 1].max() > 0.9
    line = make_release(f, mode="line", count=10, point=(0.1, 0.1), end=(0.1, 0.9), duration=1, frequency=2)
    assert len(line.positions) == 30
    assert np.array_equal(np.unique(line.times), [0, 0.5, 1])
    region = make_release(f, mode="region", count=20, point=(0.1, 0.1), end=(0.3, 0.8))
    assert np.all(region.positions[:, 0] >= 0.1) and np.all(region.positions[:, 1] <= 0.8)
    (tmp_path / "initial.csv").write_text("x,y,z\n0.1,0.2,0\n0.1,0.8,0\n")
    imported = make_release(f, mode="file", filename=tmp_path / "initial.csv")
    assert imported.positions.shape == (2, 3)
    with pytest.raises(ValueError):
        release_times(duration=-1)
    with pytest.raises(ValueError):
        make_release(f, mode="point", point=(2, 2))
    with pytest.raises(ValueError):
        TrackingSettings(outlets=(1,), walls=(1,)).validate()
    with pytest.raises(ValueError, match="absent"):
        make_release(f, mode="boundary", boundaries=(1, 999))
    undefined = field2d(scalar=lambda x, t: np.where(x[:, 1] > 0.5, np.nan, 1))
    with pytest.raises(ValueError, match="undefined"):
        make_release(undefined, mode="boundary", boundaries=(1,))


def test_flux_weighted_inlet_statistics():
    # u(y) = y, so flux sampling has PDF 2y and E[y] = 2/3 (uniform area gives 1/2).
    f = field2d(lambda x, t: np.column_stack((x[:, 1], np.zeros((len(x), 2)))))
    a = make_release(f, mode="boundary", boundaries=(1,), distribution="flux", count=2000, seed=42)
    assert abs(np.mean(a.positions[:, 1]) - 2 / 3) < 0.02
    b = make_release(f, mode="boundary", boundaries=(1,), distribution="random", count=2000, seed=42)
    assert abs(np.mean(b.positions[:, 1]) - 0.5) < 0.02
    reverse = field2d(lambda x, t: np.column_stack((-np.ones(len(x)), np.zeros((len(x), 2)))))
    with pytest.raises(ValueError, match="valid injection"):
        make_release(reverse, mode="boundary", boundaries=(1,), distribution="flux", count=5)


def test_3d_uniform_and_motion_sampling():
    grid = pv.ImageData(dimensions=(6, 6, 6), spacing=(0.2, 0.2, 0.2)).cast_to_unstructured_grid()
    f = MeshField(grid, lambda i: np.tile([0.5, 0.25, 0.1], (grid.n_points, 1)))
    r = trace(f, Release([[0.1, 0.1, 0.1]]), TrackingSettings(max_time=1, max_step=0.4))
    p = r.trajectories[0]
    assert p.status == "max_time"
    assert np.allclose(p.position[-1], [0.6, 0.35, 0.2], atol=1e-9)
    positions, ids = r.positions_at(0.5)
    assert np.allclose(positions[0], [0.35, 0.225, 0.15], atol=1e-9)
    assert ids.tolist() == [0]
    assert len(r.positions_at(2)[0]) == 0


def test_3d_flux_release_and_quadratic_tetrahedron():
    grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(0.5, 0.5, 0.5)).cast_to_unstructured_grid()
    load = lambda i: np.tile([1, 0, 0], (grid.n_points, 1))
    prototype = MeshField(grid, load)
    bnd = prototype.boundary.copy()
    centers = bnd.cell_centers().points
    labels = np.full(bnd.n_cells, 3)
    labels[np.isclose(centers[:, 0], 0)] = 1
    labels[np.isclose(centers[:, 0], 1)] = 2
    bnd.cell_data["bnd"] = labels
    f = MeshField(grid, load, boundary=bnd)
    release = make_release(f, mode="boundary", boundaries=(1,), distribution="flux", count=30, seed=3)
    assert np.all(release.positions[:, 0] > 0) and np.all(release.positions[:, 0] < 1e-6)
    result = trace(f, release, TrackingSettings(max_time=2, max_step=0.4, outlets=(2,), walls=(3,)))
    assert all(p.status == "outlet" for p in result.trajectories)
    assert max(abs(p.residence_time - (1 - p.position[0, 0])) for p in result.trajectories) < 1e-8
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0],
                    [0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    tet = pv.UnstructuredGrid(np.array([10, *range(10)]), np.array([24], np.uint8), pts)
    values = np.column_stack((1 + pts[:, 1] ** 2, np.zeros((10, 2)), pts[:, 0] ** 2 + 2 * pts[:, 2] ** 2))
    f = MeshField(tet, lambda i: values, scalars=("quantity",))
    v = f.sample([[0.1, 0.2, 0.3]], 0)[0]
    assert np.allclose(v, [1.04, 0, 0, 0.19], atol=1e-12)


def test_partial_cancellation_and_time_resolution():
    f = field2d()
    stop = [False]
    events = []

    def progress(done, total):
        events.append((done, total))
        if done >= 1:
            stop[0] = True
    result = trace(f, Release([[0.99, 0.5], [0.1, 0.5]], weights=[2, 3]),
                   TrackingSettings(max_time=2, max_step=0.05, outlets=(2,)),
                   cancel=lambda: stop[0], progress=progress)
    assert [p.status for p in result.trajectories] == ["outlet", "cancelled"]
    assert result.statistics()["outlet_recovery_fraction"] == 0.4
    assert len(result.trajectories[1].time) > 1
    assert events[-1] == (2, 2)
    result = trace(f, Release([[0.1, 0.5]], times=1e10),
                   TrackingSettings(max_time=1, max_step=1e-8))
    assert result.trajectories[0].status == "numerical_failure"
    assert "floating-point" in result.trajectories[0].diagnostic


def test_short_tracking_intervals_and_large_absolute_time():
    f = field2d()
    p = trace(f, Release([[0.1, 0.5]]),
              TrackingSettings(max_time=1e-15, max_step=1e-15, min_step=1e-20)).trajectories[0]
    assert p.status == "max_time"
    assert p.residence_time == 1e-15
    p = trace(f, Release([[0.1, 0.5]], times=1e15),
              TrackingSettings(max_time=0.25, max_step=0.125)).trajectories[0]
    assert p.status == "max_time"
    assert p.residence_time == 0.25
    assert p.position[-1, 0] == pytest.approx(0.35, abs=1e-12)
    p = trace(f, Release([[0.1, 0.5]], times=1e15),
              TrackingSettings(max_time=0.001)).trajectories[0]
    assert p.status == "numerical_failure"
    assert "resolution" in p.diagnostic


def test_quadratic_poiseuille_interpolation_and_rtd():
    # One quadratic quad, VTK corner/edge/centre node ordering.
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0.5, 0, 0], [1, 0.5, 0], [0.5, 1, 0], [0, 0.5, 0], [0.5, 0.5, 0]], float)
    grid = pv.UnstructuredGrid(np.array([9, *range(9)]), np.array([28], np.uint8), pts)
    vel = np.column_stack((4 * pts[:, 1] * (1 - pts[:, 1]), np.zeros((9, 2))))
    f = MeshField(grid, lambda i: vel)
    q = np.array([[0.2, 0.25, 0], [0.2, 0.6, 0]])
    assert np.allclose(f.sample(q, 0)[:, 0], [0.75, 0.96], atol=1e-12)
    r = trace(f, Release(q), TrackingSettings(max_time=2, max_step=0.2))
    for p, u in zip(r.trajectories, (0.75, 0.96)):
        assert p.status == "open_boundary"
        assert p.residence_time == pytest.approx(0.8 / u, abs=2e-8)


@pytest.mark.parametrize("count", (1000, 10000))
def test_performance_uniform_batch(count):
    f = field2d(nx=6, ny=6)
    release = make_release(f, mode="line", point=(0.1, 0.01), end=(0.1, 0.99), count=count)
    start = time.perf_counter()
    r = trace(f, release, TrackingSettings(max_time=0.2, max_step=0.05))
    duration = time.perf_counter() - start
    error = max(np.linalg.norm(p.position[-1] - (p.position[0] + [0.2, 0, 0])) for p in r.trajectories)
    assert error < 1e-10
    assert len(r.trajectories) == count
    print(f"{count} particles, {sum(len(p.time) for p in r.trajectories)} samples: {duration:.3f} s, "
          f"max position error {error:.3g} m")


def test_fast_location_and_boundary_clearance_are_exact():
    """Hinted barycentric location matches VTK's locator; cell clearance never exceeds the true wall distance."""
    import vtk
    f = field2d(hole=True, nx=13, ny=9, velocity=lambda x, t: np.column_stack((x[:, 1], -x[:, 0], 0 * x[:, 0])))
    rng = np.random.default_rng(3)
    pts = np.column_stack((rng.uniform(-0.05, 1.05, (4000, 2)), np.zeros(4000)))
    reference, ref_cells = f.sample(pts, 0.0, return_cells=True)
    _, nearby = f.sample(pts + rng.normal(0, 0.03, pts.shape) * [1, 1, 0], 0.0, return_cells=True)
    hinted, cells = f.sample(pts, 0.0, return_cells=True, hint=nearby)
    assert np.array_equal(np.isnan(reference), np.isnan(hinted))
    assert np.allclose(hinted[~np.isnan(hinted)], reference[~np.isnan(reference)], rtol=0, atol=1e-14)
    assert np.array_equal(cells >= 0, ref_cells >= 0)
    inside = cells >= 0
    closest, cid, sub, d2 = [0.0] * 3, vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    generic = vtk.vtkGenericCell()
    distance = []
    for p in pts[inside]:
        f.boundary_locator.FindClosestPoint(p, closest, generic, cid, sub, d2)
        distance.append(float(d2) ** 0.5)
    assert np.all(f._clearance[cells[inside]] <= np.array(distance))
    assert np.count_nonzero(f._clearance > 0) > 0


def test_hydraulic_residence_time_matches_flux_weighted_rtd():
    """V/Q from the FE field equals the analytical value and the flux-weighted mean transit time."""
    uniform = field2d()
    assert uniform.hydraulic_residence_time((2,))["time"] == pytest.approx(1.0, rel=1e-12)
    assert uniform.hydraulic_residence_time(()) is None
    profile = field2d(ny=41, velocity=lambda x, t: np.column_stack(
        (0.5 + 4 * x[:, 1] * (1 - x[:, 1]), np.zeros((len(x), 2)))))
    hydraulic = profile.hydraulic_residence_time((2,))
    exact = 1 / (0.5 + 2 / 3)
    ys = np.linspace(0, 1, 41)
    discrete = 1 / np.trapezoid(0.5 + 4 * ys * (1 - ys), ys)  # exact for the nodal-linear FE profile
    assert hydraulic["time"] == pytest.approx(discrete, rel=1e-10)
    assert hydraulic["time"] == pytest.approx(exact, rel=1e-3)
    release = make_release(profile, mode="boundary", boundaries=(1,), distribution="flux", count=1500, seed=11)
    r = trace(profile, release, TrackingSettings(max_time=5, max_step=0.25, outlets=(2,), walls=(3,)))
    stats = r.statistics()
    assert stats["outlet_recovery_fraction"] == 1
    assert stats["hydraulic_residence_time"] == pytest.approx(hydraulic["time"], rel=1e-12)
    assert stats["mean"] == pytest.approx(hydraulic["time"], rel=2.5e-2)  # ~3 sigma sampling error at N=1500
    print(f"V/Q {hydraulic['time']:.6f} s (exact {exact:.6f}), flux-weighted mean RTD {stats['mean']:.6f} s")


def _small_result():
    f = field2d(scalar=lambda x, t: 2 + x[:, 0])
    return trace(f, Release([[0.1, 0.25], [0.2, 0.75], [0.5, 0.5]], weights=[1, 2, 3]),
                 TrackingSettings(max_time=0.5, max_step=0.1, outlets=(2,), walls=(3,)))


def test_rtd_with_transit_times_one_ulp_apart():
    from copy import deepcopy
    from elmerstudio.core.particles import TraceResult

    first = deepcopy(_small_result().trajectories[0])
    second = deepcopy(first)
    first.status = second.status = "outlet"
    first.release_time = second.release_time = 0.0
    first.time[-1] = 10.0
    second.time[-1] = np.nextafter(10.0, np.inf)
    stats = TraceResult([first, second], {}).statistics(bins=20)
    assert stats["bin_edges"] == [10.0, second.time[-1]]
    assert stats["cdf"] == [1.0]
    assert np.isfinite(stats["pdf"]).all()


def test_column_export_matches_csv(tmp_path):
    r = _small_result()
    columns = r.sample_columns()
    r.export_csv(tmp_path / "s.csv")
    with open(tmp_path / "s.csv") as inp:
        rows = list(csv.DictReader(inp))
    assert list(columns) == list(rows[0])
    for name, values in columns.items():
        assert np.allclose([float(row[name]) for row in rows], values, rtol=1e-15, atol=0), name


def test_parquet_export_round_trip(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    r = _small_result()
    r.export_parquet(tmp_path / "s.parquet")
    table = pq.read_table(tmp_path / "s.parquet")
    columns = r.sample_columns()
    assert table.column_names == list(columns)
    for name, values in columns.items():
        assert np.array_equal(table.column(name).to_numpy(), values), name
    summary = pq.read_table(tmp_path / "s_particles.parquet").to_pylist()
    assert [s["statistical_weight"] for s in summary] == [1, 2, 3]
    assert [s["termination_status"] for s in summary] == [p.status for p in r.trajectories]
    assert json.loads(table.schema.metadata[b"elmerstudio_particle_metadata"])["method"].startswith("adaptive")


def test_parquet_without_pyarrow_is_a_clear_error(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_pyarrow(name, *args, **kwargs):
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return real(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_pyarrow)
    with pytest.raises(ValueError, match="pyarrow"):
        _small_result().export_parquet(tmp_path / "s.parquet")
