import time

import os
import numpy as np
import pytest

from elmerstudio.core.optics import Case, Material, OpticalMesh, Settings, Source
from elmerstudio.core.particles import TraceResult, Trajectory
from elmerstudio.optical_jobs import OpticalJobs
from test_optics import optical_backend


def test_bounded_jobs_progress_persistence_and_no_duplicate_execution(tmp_path):
    case = Case(OpticalMesh.box(divisions=(2, 2, 2)), {1: Material(absorption=0.2, scattering=3)},
                [Source()], settings=Settings(packets=800, batches=8))
    case.save(tmp_path/"case.npz")
    jobs = OpticalJobs(tmp_path)
    try:
        assert jobs.validate_case("case.npz")["valid"]
        first = jobs.run_study("case.npz")
        second = jobs.run_study("case.npz")
        assert first["job_id"] == second["job_id"]
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            status = jobs.get_job_status(first["job_id"])
            if status["state"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert status["state"] == "completed", status
        assert status["completed_batches"] == 8
        assert jobs.evaluate_field(first["job_id"], [[0.4, 0.3, 0.2]])["units"] == "W/m^2"
        path = np.array([[0.1, 0.3, 0.4], [0.9, 0.3, 0.4]])
        trajectory = TraceResult([Trajectory(7, 0, 2, np.array([0., 1.]), path,
                                            np.tile([0.8, 0, 0], (2, 1)), np.array([0., 0.8]),
                                            {}, "outlet", 2, "")], {})
        trajectory.save(tmp_path/"particles.npz")
        exposure = jobs.run_particle_exposure(first["job_id"], "particles.npz", "exposure.npz")
        coupled = TraceResult.load(tmp_path/exposure["artifact"])
        assert coupled.trajectories[0].particle_id == 7
        assert coupled.trajectories[0].statistical_weight == 2
        assert coupled.trajectories[0].integrals["optical_fluence"][-1] > 0
        assert exposure["unit"] == "J/m^2"
        with pytest.raises(ValueError, match="must not exist"):
            jobs.run_particle_exposure(first["job_id"], "particles.npz", "exposure.npz")
        artifact = jobs.export_results(first["job_id"], "cells.csv")
        assert (tmp_path/artifact["artifact"]).is_file()
        with pytest.raises(ValueError, match="overwrite"):
            jobs.export_results(first["job_id"], "cells.csv")
        for name in ("../escape.npz", "/tmp/escape.npz"):
            with pytest.raises(ValueError):
                jobs.validate_case(name)
        with pytest.raises(ValueError, match="Invalid"):
            jobs.get_job_status("../x")
    finally:
        jobs.close()
    reopened = OpticalJobs(tmp_path)
    try:
        assert reopened.get_job_status(first["job_id"])["state"] == "completed"
    finally:
        reopened.close()


def test_job_resource_limit_and_symlink_boundary(tmp_path):
    case = Case(OpticalMesh.box(divisions=(1, 1, 1)), {1: Material()}, [Source()],
                settings=Settings(packets=800, batches=8))
    case.save(tmp_path/"case.npz")
    jobs = OpticalJobs(tmp_path, max_packets=100)
    try:
        with pytest.raises(ValueError, match="limits"):
            jobs.run_study("case.npz")
        if os.name == "nt":                     # a symbolic link needs a privilege there, a junction does not
            import _winapi
            _winapi.CreateJunction(str(tmp_path.parent), str(tmp_path/"escape"))
        else:
            (tmp_path/"escape").symlink_to(tmp_path.parent, target_is_directory=True)
        with pytest.raises(ValueError, match="escapes"):
            jobs.path("escape/file.npz")
    finally:
        jobs.close()


def test_optional_mcp_real_stdio_roundtrip(tmp_path):
    import os
    import sys
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    case = Case(OpticalMesh.box(divisions=(1, 1, 1)), {1: Material(absorption=0.2)},
                [Source()], settings=Settings(packets=800, batches=8))
    case.save(tmp_path/"case.npz")

    async def client():
        # MCP intentionally forwards only a small environment. Use the same native test cache in the child.
        cache = {"XDG_CACHE_HOME": os.environ["XDG_CACHE_HOME"]} if "XDG_CACHE_HOME" in os.environ else {}
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "elmerstudio.optical_mcp", str(tmp_path)], env=cache)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {t.name for t in tools.tools} >= {"run_study", "evaluate_field", "cancel_job"}
                capabilities = await session.call_tool("list_capabilities")
                assert not capabilities.isError
                checked = await session.call_tool("validate_case", {"case_file": "case.npz"})
                assert not checked.isError
                launched = await session.call_tool("run_study", {"case_file": "case.npz"})
                assert not launched.isError, launched.content
                job = launched.structuredContent["job_id"]
                with anyio.fail_after(20):
                    while True:
                        status = await session.call_tool("get_job_status", {"job_id": job})
                        if status.structuredContent["state"] not in ("queued", "running"):
                            break
                        await anyio.sleep(0.05)
                assert status.structuredContent["state"] == "completed"
                evaluated = await session.call_tool("evaluate_field", {"job_id": job, "points": [[0.2, 0.3, 0.4]]})
                assert not evaluated.isError
                assert evaluated.structuredContent["units"] == "W/m^2"
                rejected = await session.call_tool("validate_case", {"case_file": "../outside.npz"})
                assert rejected.isError

    anyio.run(client)
