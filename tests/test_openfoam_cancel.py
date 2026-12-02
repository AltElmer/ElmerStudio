"""Issue #6: Stop (cancel) must end every MPI rank of a parallel OpenFOAM run, not only mpirun (live OpenFOAM).

Audit result (OpenFOAM v2606 in WSL, Open MPI): `kill -9` of mpirun's pid, followed by taskkill /T of wsl.exe, leaves no
simpleFoam rank behind (pgrep after 3 s: none), and the ranks also exit by themselves when only mpirun is killed, so no
code change was needed; this test keeps it that way."""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.study_runner import StudyCancelled, StudyRunner
from tests.test_openfoam_complete import _channel_model


def _solver_pids(inst) -> set:
    argv = ["pgrep", "-x", "simpleFoam"]
    if inst.kind == "wsl":
        argv = [inst.bash, "-e"] + argv
    r = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    return {int(x) for x in r.stdout.split()}


def _pkill(inst):
    argv = ["pkill", "-9", "-x", "simpleFoam"]
    subprocess.run(([inst.bash, "-e"] + argv) if inst.kind == "wsl" else argv, capture_output=True, timeout=30)


def test_cancelling_a_parallel_run_leaves_no_orphaned_ranks(openfoam):
    if openfoam.kind == "msys":
        pytest.skip("pgrep is not available in the bundled msys64")
    before = _solver_pids(openfoam)
    m, _g, st = _channel_model(nproc=2)
    sols = B.ensure_solver_configs(m, st)
    sols.children[0].props.update({"nl_maxit": 1000000, "nl_tol": "1e-30"})     # a run that never finishes by itself
    st.props["nonconv"] = "keep"
    runner = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_foam6_cancel_"), None)
    out = {}

    def go():
        try:
            runner.run()
        except BaseException as exc:                                              # noqa: BLE001
            out["exc"] = exc
    th = threading.Thread(target=go, daemon=True)
    th.start()
    try:
        deadline = time.time() + 120
        ranks = set()
        while time.time() < deadline and len(ranks) < 2:
            time.sleep(1)
            ranks = _solver_pids(openfoam) - before
        assert len(ranks) == 2, f"expected two simpleFoam ranks, saw {ranks}"
        runner.stop()
        th.join(60)
        assert not th.is_alive() and isinstance(out.get("exc"), StudyCancelled), out
        time.sleep(3)                                                              # a rank may need a moment to die
        left = _solver_pids(openfoam) - before
        assert not left, f"simpleFoam ranks {sorted(left)} survived the cancel"
    finally:
        _pkill(openfoam)                                                           # never leave a runaway solver behind

