"""ElmerStudio Solution adapter, persisted projects, and actual cylinder CFD integration."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from elmerstudio.core import builder as B, project
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.particle_nodes import configuration, input_signature, source_digest
from elmerstudio.core.particles import MeshField, Release, TraceResult, TrackingSettings, make_release, trace
from elmerstudio.core.results import Solution, topology_to_npz
from test_particles import field2d


def saved_solution(folder, transient=False, scale=0.001):
    """Real on-disk Solution, geometry in mm, field/output points in SI."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results").mkdir(exist_ok=True)
    f = field2d(nx=3, ny=3)
    bnd = {}
    for label in (1, 2, 3):
        ids = np.flatnonzero(f.boundary.cell_data["bnd"] == label)
        bnd[label] = [(1, f.boundary.cells.reshape(-1, 3)[ids, 1:])]
    mesh = SimpleNamespace(nodes=np.asarray(f.grid.points) / scale, sdim=2, scale=scale,
                           unit="mm" if scale == 0.001 else "m", order=1, quality={}, point_nodes={},
                           bulk={1: [(2, f.grid.cells.reshape(-1, 4)[:, 1:])]}, bnd=bnd)
    topology_to_npz(mesh, folder / "mesh.npz")
    meta = {"kind": "study.time" if transient else "study.stationary", "times": [0.2, 0.6, 1.0] if transient else [],
            "tunit": "min", "params": {}, "physics": ["spf"]}
    (folder / "meta.json").write_text(json.dumps(meta))
    for i, t in enumerate(meta["times"] if transient else [1]):
        grid = f.grid.copy()
        grid.point_data["velocity"] = np.tile([t if transient else 1, 0, 0], (grid.n_points, 1))
        grid.point_data["temperature"] = 3 + np.asarray(grid.points)[:, 0]
        grid.save(folder / "results" / f"case_t{i + 1:04d}.vtu")
    model = B.new_model("2D", ["spf"], "stationary")
    return bind_results(model, Solution(str(folder)))


def test_solution_adapter_si_expression_and_time(tmp_path):
    sol = saved_solution(tmp_path / "sol", transient=True)
    f = MeshField.from_solution(sol, scalars={"thermal": "T", "age": "1"})
    assert f.length == pytest.approx(np.sqrt(2))
    assert np.allclose(f.sample([[0.2, 0.2, 0]], 0.4), [[0.4, 0, 0, 3.2, 1]])
    p = trace(f, Release([[0.1, 0.5]], times=0.2), TrackingSettings(max_time=2)).trajectories[0]
    assert p.status == "end_of_data"
    assert p.residence_time == pytest.approx(0.8)
    assert p.position[-1, 0] == pytest.approx(0.58, abs=1e-8)
    assert p.integrals["age"][-1] == pytest.approx(0.8, abs=1e-10)
    assert f.metadata["scalar_units"]["thermal"] == "K"
    assert f.metadata["time_unit"] == "s"  # stored times are SI, despite the display tunit
    sol.meta["axi"] = True
    with pytest.raises(ValueError, match="Axisymmetric"):
        MeshField.from_solution(sol)
    sol.meta["axi"] = False
    sol.moving = True
    with pytest.raises(ValueError, match="moving"):
        MeshField.from_solution(sol)


def test_model_configuration_and_persistence(tmp_path):
    work = tmp_path / "work"
    sol = saved_solution(work / "std1" / "sol_0_0")
    model = B.new_model("2D", ["spf"], "stationary")
    ds = B.solution_dataset(model, model.studies()[0])
    node = model.create("results.particles", model.results, data=ds.tag, count=10,
                        max_time="2", max_step="0.2", scalars=[{"name": "age", "expr": "1"}])
    node.selection.entities = [1]
    outlet = model.create("particle.outlet", node)
    outlet.selection.entities = [2]
    wall = model.create("particle.wall", node)
    wall.selection.entities = [3]
    # Tracing is postprocessing: current manual selections override solver-era node snapshots.
    sol.meta["selections"] = {node.tag: [999], outlet.tag: [999]}
    field, release, settings = configuration(model, node, sol)
    r = trace(field, make_release(field, **release), settings)
    assert all(p.status == "outlet" for p in r.trajectories)
    sig = input_signature(model, node, ds)
    node.props["color"] = "time"
    assert sig == input_signature(model, node, ds)
    node.props["rtol"] = "1e-3"
    assert sig != input_signature(model, node, ds)
    node.props["rtol"] = "1e-5"
    digest = source_digest(sol)
    result_folder = work / "particle_tracing" / node.tag
    result_folder.mkdir(parents=True)
    r.save(result_folder / "trace.npz")
    (result_folder / "meta.json").write_text(json.dumps({"kind": "particle_tracing"}))
    fn = str(tmp_path / "traced.esm")
    project.save(model, fn, str(work))
    reopened, restored = project.load(fn)
    got = reopened.by_tag(node.tag)
    assert got.get("data") == ds.tag and got.selection.entities == [1]
    assert got.children[0].selection.entities == [2]
    loaded = TraceResult.load(f"{restored}/particle_tracing/{node.tag}/trace.npz")
    assert loaded.statistics()["outlet_recovery_fraction"] == 1
    assert source_digest(Solution(f"{restored}/std1/sol_0_0")) == digest
    assert input_signature(reopened, got, reopened.by_tag(ds.tag)) == sig
    project.discard_workdir(restored)


def test_velocity_domain_restriction_excludes_solids(tmp_path):
    sol = saved_solution(tmp_path / "conjugate")
    triangles = sol.topo.bulk[1][0][1]
    sol.topo.bulk = {1: [(2, triangles[:4])], 2: [(2, triangles[4:])]}
    sol.topo.bnd[4] = [(1, np.array([[3, 4], [4, 5]]))]
    sol.meta["var_domains"] = {"velocity": [1]}
    sol._bulk = sol._bnd = None
    sol._cache.clear()
    f = MeshField.from_solution(sol)
    assert f.grid.n_cells == 4
    assert 4 in f.boundary.cell_data["bnd"]
    assert not np.isfinite(f.sample([[0.2, 0.75, 0]], 0)).any()
    release = make_release(f, mode="boundary", boundaries=(1,), distribution="flux", count=30, seed=1)
    assert np.all(release.positions[:, 1] < 0.5)
    result = trace(f, release, TrackingSettings(max_time=2, outlets=(2,), walls=(3, 4)))
    assert all(p.status == "outlet" for p in result.trajectories)


@pytest.mark.parametrize("transient", [False, True])
def test_flow_past_cylinder(elmer, tmp_path, transient):
    from elmerstudio.core.examples import flow_cylinder
    from elmerstudio.core.study_runner import StudyRunner
    model = flow_cylinder()
    study = model.studies()[0]
    if transient:
        study.remove(B.study_steps(study)[0])
        model.create("study.time", study, times="range(0,0.2,1)")
    folders = StudyRunner(model, study, str(tmp_path), elmer).run()
    sol = bind_results(model, Solution(folders[-1]))
    f = MeshField.from_solution(sol, scalars={"age": "1", "x_exposure": "x"})
    ph = model.component.child("physics.spf")
    inlet = ph.child("spf.inlet").selection.entities
    outlet = ph.child("spf.outlet").selection.entities
    walls = tuple(b for b in sol.topo.bnd if b not in inlet + outlet)
    release = make_release(f, mode="boundary", boundaries=inlet, distribution="flux", count=32, seed=3,
                           start=float(f.times[0]) if transient else 0)
    r = trace(f, release, TrackingSettings(max_time=400, max_step=0.5, outlets=tuple(outlet), walls=walls))
    assert not any(p.status == "numerical_failure" for p in r.trajectories), [
        p.summary() for p in r.trajectories if p.status == "numerical_failure"]
    for p in r.trajectories:
        distance = np.linalg.norm(p.position[:, :2] - [0.05, 0.02], axis=1)
        assert np.min(distance) >= 0.005 - 2e-6
        assert abs(p.integrals["age"][-1] - p.residence_time) < 1e-6
    if transient:
        assert all(p.status == "end_of_data" for p in r.trajectories)
        assert not np.allclose(f.frame(0)[:, :3], f.frame(len(sol.frames) - 1)[:, :3], atol=1e-7)
    else:
        assert r.statistics()["outlet_recovery_fraction"] >= 0.9
    r.export_csv(tmp_path / "cylinder_paths.csv")
    print(f"cylinder transient={transient}, {f.grid.n_cells} cells, {r.metadata['duration_s']:.3f}s: "
          f"{r.statistics()['counts']}, recovery={r.statistics()['outlet_recovery_fraction']:.3f}")
