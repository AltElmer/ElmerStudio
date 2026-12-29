"""Focused regression tests for runtime memory policy and the shared CFD interface."""
from types import SimpleNamespace

import pytest

from elmerstudio.core import builder as B, ray_optics as ro, resources
from elmerstudio.core.model import Model, Node
from test_ray_optics import slab

MIB = resources.MIB


def test_linux_cgroup_v2_counts_parent_headroom(tmp_path):
    mount = tmp_path / "memory hierarchy"
    parent = mount / "project"
    group = parent / "job"
    group.mkdir(parents=True)
    (tmp_path / "cgroup").write_text("0::/team/project/job\n")
    escaped = mount.as_posix().replace(" ", r"\040")
    (tmp_path / "mountinfo").write_text(f"20 1 0:29 /team {escaped} rw - cgroup2 cgroup2 rw\n")
    for target, maximum, current in ((group, "max", 400), (parent, 2048, 1600), (mount, 4096, 2800)):
        (target / "memory.max").write_text(str(maximum if maximum == "max" else maximum*MIB))
        (target / "memory.current").write_text(str(current*MIB))
    assert dict(resources._cgroup_headroom(tmp_path)) == {
        "Linux cgroup v2 (project)": 448*MIB, "Linux cgroup v2 (.)": 1296*MIB,
    }


def test_linux_cgroup_v1_skips_unlimited_and_other_controllers(tmp_path):
    mount = tmp_path / "memory"
    group = mount / "job"
    group.mkdir(parents=True)
    (tmp_path / "cgroup").write_text("8:memory:/job\n7:cpu,cpuacct:/job\n")
    (tmp_path / "mountinfo").write_text(f"21 1 0:30 / {mount.as_posix()} rw - cgroup cgroup rw,memory\n")
    for target, limit, usage in [(mount, 2**63-4096, 1024*MIB), (group, 1024*MIB, 768*MIB)]:
        (target / "memory.limit_in_bytes").write_text(str(limit))
        (target / "memory.usage_in_bytes").write_text(str(usage))
    assert resources._cgroup_headroom(tmp_path) == (("Linux cgroup v1 (job)", 256*MIB),)


def test_automatic_policy_rechecks_memory_and_keeps_manual_exact(monkeypatch):
    ram = SimpleNamespace(total=8192*MIB, available=6000*MIB)
    process = SimpleNamespace(rss=1200*MIB, vms=3200*MIB)
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: ram)
    monkeypatch.setattr(resources.psutil, "Process", lambda: SimpleNamespace(memory_info=lambda: process))
    monkeypatch.setattr(resources, "_address_space_headroom", lambda _process: 4096*MIB)
    monkeypatch.setattr(resources, "_cgroup_headroom", lambda: ())
    budget = resources.memory_budget(reserve_mib=256)
    assert (budget.limit_mib, budget.reserve_mib) == (3686, 410)
    assert budget.limiting_source == "Process address-space limit"
    ram.available = 1400*MIB
    assert resources.memory_budget().limit_mib == 888
    ram.available = 400*MIB
    assert resources.memory_budget().limit_mib == 0
    assert resources.memory_budget(manual_mib=4096).limit_mib == 4096


def test_optical_budget_migration_identity_and_allocation_refusal(monkeypatch):
    model, _, study, _ = slab()
    step = ro.raytrace_step(study)
    assert step.get("memory_mode") == "automatic"
    step.props.pop("memory_mode")
    step.props.pop("memory_reserve_mb")
    step.props["memory_limit_mb"] = 345
    old_hash = ro.input_signature(model, study)
    restored = Model()
    restored.root = Node.from_dict(model.root.to_dict())
    study = restored.studies()[0]
    step = ro.raytrace_step(study)
    assert step.get("memory_mode") == "manual"
    assert ro.input_signature(restored, study) == old_hash
    assert ro.configuration(restored, study).settings.memory_limit_mb == 345
    step.props.update(memory_mode="automatic", memory_reserve_mb=1024)
    signature = ro.input_signature(restored, study)
    assert signature != old_hash
    step.props["memory_reserve_mb"] = 256
    assert ro.input_signature(restored, study) == signature

    ram = SimpleNamespace(total=8192*MIB, available=2600*MIB)
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: ram)
    monkeypatch.setattr(resources, "_address_space_headroom", lambda _process: None)
    monkeypatch.setattr(resources, "_cgroup_headroom", lambda: ())
    case = ro.configuration(restored, study)
    assert case.settings.memory_limit_mb == 2340
    ram.available = 3600*MIB
    new_case = ro.configuration(restored, study)
    assert new_case.settings.memory_limit_mb == 3240
    assert new_case.digest() == case.digest()
    ram.available = 256*MIB
    with pytest.raises(ValueError, match="No automatic optical memory budget"):
        ro.configuration(restored, study)
    step.props.update(memory_mode="manual", memory_limit_mb=1, histories=200, max_events=10000)
    with pytest.raises(ValueError, match=r"estimated .* MiB, budget 1 MiB"):
        ro.configuration(restored, study)


def test_turbulent_flow_presets_share_solver_identity_and_children():
    from elmerstudio.core.physics import TURBULENT_FLOW_PRESET, physics_def

    laminar = B.new_model("3D", ["spf"], "time")
    turbulent = B.new_model("3D", [TURBULENT_FLOW_PRESET], "time")
    ph = turbulent.component.child("physics.spf")
    original = laminar.component.child("physics.spf")
    assert ph.tag == original.tag == "spf"
    assert ph.get("turbulence_model") == "k_epsilon"
    assert original.get("turbulence_model") == "laminar"
    assert [f.kind for f in ph.children] == [f.kind for f in original.children]
    assert physics_def(ph.kind).depvars == physics_def(original.kind).depvars
    assert turbulent.studies()[0].get("backend") == "openfoam"
    assert laminar.studies()[0].get("backend") == "elmer"
    assert B.new_model("2Daxi", [TURBULENT_FLOW_PRESET], "stationary").studies()[0].get("backend") == "elmer"
    with pytest.raises(ValueError, match="already in"):
        B.add_physics(turbulent, "spf")


def test_optical_worker_clamps_automatic_budget_without_relaxing_manual_cap(tmp_path, monkeypatch):
    from elmerstudio import optical_jobs
    from elmerstudio.core.optics import Case, Material, OpticalMesh, Settings, Source

    mesh = OpticalMesh.box()
    case = Case(mesh, {int(domain): Material() for domain in set(mesh.domains)},
                [Source(kind="region", position=[.5, .5, .5])],
                settings=Settings(packets=64, memory_limit_mb=4096),
                metadata={"memory_budget": {"mode": "automatic"}})
    case.save(tmp_path / "auto.npz")
    monkeypatch.setattr(resources, "memory_budget", lambda **kw: resources.MemoryBudget("automatic", 2048))
    portable = Case.load(tmp_path / "auto.npz")
    portable.refresh_memory_budget()
    assert portable.settings.memory_limit_mb == 2048
    assert portable.digest() == case.digest()
    jobs = optical_jobs.OpticalJobs(tmp_path, max_memory_mb=128)
    try:
        compiled = jobs.load_case("auto.npz")
        assert compiled.settings.memory_limit_mb == 128
        assert compiled.metadata["memory_budget"]["limiting_source"] == "Optical worker limit"
        assert compiled.digest() == case.digest()
        case.metadata.clear()
        case.save(tmp_path / "manual.npz")
        with pytest.raises(ValueError, match="agent memory limit"):
            jobs.load_case("manual.npz")
    finally:
        jobs.close()
