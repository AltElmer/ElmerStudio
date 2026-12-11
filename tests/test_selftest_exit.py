"""The entry point's --quit-after self-test: what it reports and the exit code it returns.

A bare launch has no model, which is not a failure; a model that was asked for and does not build is; a solution that
was kept unconverged (or is stale) is reported as such, not as converged.
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

pytest.importorskip("PySide6")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_DRIVER = """
import sys
{patch}
from elmerstudio.app import main
sys.exit(main(sys.argv[1:]))
"""

_UNCONVERGED = """
from elmerstudio.core import results
results.Solution.validity_label = property(lambda self: "not converged: kept after the iteration limit")
"""


def _run(args, patch="", timeout=300):
    d = tempfile.mkdtemp(prefix="es_selftest_exit_")
    out = os.path.join(d, "report.json")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", ELMERSTUDIO_RECOVERY_DIR=os.path.join(d, "rec"),
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", _DRIVER.format(patch=patch), *args, "--selftest-out", out],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    report = json.load(open(out)) if os.path.exists(out) else None
    return r, report


def test_a_bare_launch_without_a_model_is_not_a_failure():
    r, report = _run(["--no-new", "--quit-after", "1"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert report["stages"]["geometry"] == "not-run" and report["stages"]["compute"] == "not-run"


def test_a_requested_model_file_that_does_not_open_is_a_failure():
    r, report = _run([os.path.join(tempfile.gettempdir(), "es_no_such_model.esm"), "--no-new", "--quit-after", "1"])
    assert r.returncode == 1, r.stdout + r.stderr
    assert report["stages"]["geometry"] == "not-run"


def test_a_requested_example_that_builds_passes():
    r, report = _run(["--example", "heat_sink", "--quit-after", "1"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert report["stages"]["geometry"] == "built"


def _needs_elmer():
    from elmerstudio.core.elmer import find_elmer
    if find_elmer() is None:
        pytest.skip("Elmer is not installed")


def test_a_solved_example_reports_converged():
    _needs_elmer()
    r, report = _run(["--example", "heat_sink", "--quit-after", "1", "--selftest-compute"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert report["stages"]["compute"] == "converged" and report["counts"]["frames"] > 0


def test_a_kept_unconverged_solution_is_not_reported_as_converged():
    _needs_elmer()
    r, report = _run(["--example", "heat_sink", "--quit-after", "1", "--selftest-compute"], patch=_UNCONVERGED)
    assert report["counts"]["frames"] > 0, r.stdout + r.stderr          # it was solved and has frames
    assert report["stages"]["compute"] == "not-converged"
    assert r.returncode == 1
