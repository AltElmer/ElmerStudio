"""A parallel Linux cancellation must stop the solver ranks spawned for this case."""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.study_runner import StudyCancelled, StudyRunner
from test_openfoam_complete import _channel_model


def _ranks(session, executable, case):
    ranks = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            pid = int(proc.name)
            if (os.getsid(pid) == session and (proc / "comm").read_text().strip() == executable
                    and (proc / "cwd").resolve(strict=True) == case):
                ranks.add(pid)
        except (OSError, RuntimeError):
            continue
    return ranks


def test_cancelling_a_parallel_run_leaves_no_orphaned_ranks(openfoam, tmp_path, monkeypatch):
    if openfoam.kind != "linux" or not Path("/proc/self/comm").exists():
        pytest.skip("rank ownership is checked via Linux procfs")
    import subprocess

    launched = {}
    real_popen = subprocess.Popen

    def popen(argv, *args, **kwargs):
        proc = real_popen(argv, *args, **kwargs)
        if argv[:2] == [openfoam.bash, "-lc"] and "exec mpirun " in argv[-1]:
            launched.update(proc=proc, case=Path(kwargs["cwd"]).resolve())
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    m, _g, st = _channel_model(nproc=2)
    sols = B.ensure_solver_configs(m, st)
    sols.children[0].props.update({"nl_maxit": 1000000, "nl_tol": "1e-30"})
    runner = StudyRunner(m, st, str(tmp_path), None)
    out = {}

    def go():
        try:
            runner.run()
        except BaseException as exc:
            out["exc"] = exc

    th = threading.Thread(target=go, daemon=True)
    th.start()
    executable = "foamRun" if openfoam.dialect.modular else "simpleFoam"
    try:
        deadline = time.monotonic() + 60
        ranks = set()
        while th.is_alive() and time.monotonic() < deadline:
            if launched:
                ranks = _ranks(launched["proc"].pid, executable, launched["case"])
                if len(ranks) == 2:
                    break
            time.sleep(0.05)
        assert len(ranks) == 2, (ranks, out)
        runner.stop()
        th.join(30)
        assert not th.is_alive() and isinstance(out.get("exc"), StudyCancelled), out
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _ranks(launched["proc"].pid, executable, launched["case"]):
            time.sleep(0.05)
        assert not _ranks(launched["proc"].pid, executable, launched["case"])
    finally:
        runner.stop()
        th.join(30)
        if launched and _ranks(launched["proc"].pid, executable, launched["case"]):
            openfoam.kill(launched["proc"], str(launched["case"]))
