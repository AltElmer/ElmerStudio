"""Tests for Milestone E: Study Extensions > Auxiliary Sweep, zero-remesh physics sweep detection,
continuation warm-start reuse, and adaptive step-bisection backtracking."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.study_runner import (
    StudyNotConverged,
    StudyRunner,
    aux_sweep_values,
    solve_continuation_sequence,
    sweep_affects_mesh,
)


def test_aux_sweep_values_parsing_and_units():
    m = B.new_model("2D")
    st = B.add_study(m, "stationary")
    step = st.child("study.stationary")

    # Disabled by default
    assert aux_sweep_values(m, step) == (None, [])

    # Enabled with range + unit conversion
    step.props["aux_on"] = True
    step.props["aux_param"] = "V0"
    step.props["aux_values"] = "range(10, 10, 30)"
    step.props["aux_unit"] = "mV"
    pname, vals = aux_sweep_values(m, step)
    assert pname == "V0"
    assert vals == pytest.approx([0.01, 0.02, 0.03])

    # Blank parameter name stays disabled cleanly
    step.props["aux_param"] = ""
    assert aux_sweep_values(m, step) == (None, [])


def test_sweep_affects_mesh_direct_and_transitive():
    m = B.new_model("2D")
    m.global_defs.child("params").props["table"] = [
        {"name": "scale", "expr": "1"},
        {"name": "L", "expr": "0.1 * scale"},
        {"name": "V0", "expr": "10[V]"},
        {"name": "hloc", "expr": "0.02"},
    ]
    g = m.component.child("geometry")
    m.create("geom.rectangle", g, index=0, w="L", h="0.05")
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    sz = m.create("mesh.size", mn)
    sz.props["mode"] = "custom"
    sz.props["hmax"] = "hloc"

    # Pure physics parameter does NOT affect geometry or mesh
    assert sweep_affects_mesh(m, {"V0"}) is False
    # Direct geometry parameter affects mesh
    assert sweep_affects_mesh(m, {"L"}) is True
    # Transitive dependency (scale -> L -> geom.rectangle) affects mesh
    assert sweep_affects_mesh(m, {"scale"}) is True
    # Mesh size parameter affects mesh
    assert sweep_affects_mesh(m, {"hloc"}) is True


def test_solve_continuation_sequence_adaptive_backtracking():
    """A nonlinear step that diverges for jumps > 0.15 automatically bisects and reaches every target."""
    history: list[tuple[float, float | None, bool]] = []
    logs: list[str] = []

    def solve_one(val: float, prev_state, is_target: bool, _tidx: int):
        history.append((val, prev_state, is_target))
        if prev_state is not None and abs(val - prev_state) > 0.15 + 1e-12:
            raise StudyNotConverged(f"diverged at {val}")
        return val

    res = solve_continuation_sequence([0.1, 0.5, 1.0], solve_one, backtrack=True, max_depth=4, on_log=logs.append)
    assert res == pytest.approx([0.1, 0.5, 1.0])
    assert any("bisecting" in msg for msg in logs)
    # Intermediate anchor steps were solved with is_target=False
    assert any(not is_t for _v, _p, is_t in history)

    # Without backtracking, the same jump raises StudyNotConverged immediately
    with pytest.raises(StudyNotConverged):
        solve_continuation_sequence([0.1, 0.5, 1.0], solve_one, backtrack=False)

    # Exhausting max_depth raises StudyNotConverged with bisection diagnostic
    def always_fail_after_first(val, prev_state, is_target, _tidx):
        if prev_state is not None:
            raise StudyNotConverged("nonlinear divergence")
        return val

    with pytest.raises(StudyNotConverged, match="bisection exhausted"):
        solve_continuation_sequence([0.0, 1.0], always_fail_after_first, backtrack=True, max_depth=2)


def test_auxiliary_sweep_zero_remesh_and_continuation_wiring(tmp_path, monkeypatch):
    """Auxiliary sweep builds the mesh exactly once, passes previous.result on subsequent steps,
    and writes sweep_param/sweep_value into every target folder's meta.json."""
    m = B.new_model("2D")
    m.global_defs.child("params").props["table"] = [{"name": "Tbc", "expr": "300[K]"}]
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.1", h="0.05")
    B.add_material(m, "Copper", all_domains=True)
    ht = B.add_physics(m, "ht")
    B.add_feature(m, ht, "ht.temperature", [1], T0="Tbc")
    B.add_feature(m, ht, "ht.temperature", [3], T0="293.15[K]")
    st = B.add_study(m, "stationary")
    step = st.child("study.stationary")
    step.props["aux_on"] = True
    step.props["aux_param"] = "Tbc"
    step.props["aux_values"] = "310, 320, 330"
    step.props["aux_unit"] = "K"
    step.props["aux_cont"] = "on"

    mesh_calls = [0]
    real_mesh = build_mesh(m)

    def counting_build_mesh(*args, **kwargs):
        mesh_calls[0] += 1
        return real_mesh

    monkeypatch.setattr("elmerstudio.core.study_runner.build_mesh", counting_build_mesh)

    prev_exists: list[bool] = []

    def fake_run_elmer(self, folder, step_node, job, total, svars, csources):
        prev_exists.append(os.path.isfile(os.path.join(folder, "mesh", "previous.result")))
        os.makedirs(os.path.join(folder, "mesh"), exist_ok=True)
        os.makedirs(os.path.join(folder, "results"), exist_ok=True)
        with open(os.path.join(folder, "mesh", "restart.result"), "w", encoding="utf-8") as f:
            f.write("restart\n")
        with open(os.path.join(folder, "results", "case_t0001.vtu"), "w", encoding="utf-8") as f:
            f.write("<VTKFile/>\n")
        return SimpleNamespace(returncode=0, errors=[], conv=[], lines=["ok"], eigen=[])

    monkeypatch.setattr(StudyRunner, "_run_elmer", fake_run_elmer)
    monkeypatch.setattr("elmerstudio.core.study_runner.result_files", lambda folder: [os.path.join(folder, "results", "case_t0001.vtu")])

    fake_inst = SimpleNamespace(home=str(tmp_path), solver="ElmerSolver")
    runner = StudyRunner(m, st, str(tmp_path / "work"), inst=fake_inst)
    folders = runner.run()

    # Mesh built ONCE across all 3 auxiliary sweep values
    assert mesh_calls[0] == 1
    assert len(folders) == 3
    # First solve starts fresh; solves 2 and 3 receive previous.result for continuation
    assert prev_exists == [False, True, True]

    # Each target folder has sweep_param/sweep_value metadata for plots and tables
    vals = []
    for f in folders:
        meta = json.loads(open(os.path.join(f, "meta.json"), encoding="utf-8").read())
        assert meta["sweep_param"] == "Tbc"
        vals.append(meta["sweep_value"])
    assert vals == pytest.approx([310.0, 320.0, 330.0])
