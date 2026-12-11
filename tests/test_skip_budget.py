"""The skip budget in tests/conftest.py: skips must be counted wherever they happen, or the gate can be bypassed.

Each case runs a throw-away pytest session in a temp directory that carries a copy of tests/conftest.py.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CONFTEST = Path(__file__).with_name("conftest.py")


def _session(files: dict[str, str], budget) -> subprocess.CompletedProcess:
    d = tempfile.mkdtemp(prefix="es_skipbudget_")
    try:
        shutil.copy(CONFTEST, os.path.join(d, "conftest.py"))
        for name, text in files.items():
            Path(d, name).write_text(text, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH="")
        env.pop("ELMERSTUDIO_SKIP_BUDGET", None)
        env.pop("ELMERSTUDIO_TEST_REQUIRE", None)   # the throw-away session checks the budget, not the solvers CI installed
        if budget is not None:
            env["ELMERSTUDIO_SKIP_BUDGET"] = str(budget)
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--strict-markers", d],
                              cwd=d, env=env, capture_output=True, text=True, timeout=120)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_runtime_skip_over_budget_fails_the_session():
    r = _session({"test_a.py": "import pytest\n"
                               "def test_ok(): pass\n"
                               "def test_s(): pytest.skip('no solver')\n"}, budget=0)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "SKIP BUDGET EXCEEDED" in r.stdout


def test_a_module_skipped_at_import_counts_against_the_budget():
    """pytest.importorskip at module level skips during collection, not in a test report: it used to vanish."""
    r = _session({"test_a.py": "def test_ok(): pass\n",
                  "test_b.py": "import pytest\n"
                               "pytest.importorskip('no_such_package_for_the_budget_test')\n"
                               "def test_never_runs(): pass\n"}, budget=0)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "SKIP BUDGET EXCEEDED" in r.stdout


def test_exempt_marker_is_registered_and_not_counted():
    r = _session({"test_a.py": "import pytest\n"
                               "@pytest.mark.skip_budget_exempt\n"
                               "def test_s(): pytest.skip('platform specific')\n"}, budget=0)
    assert r.returncode == 0, r.stdout + r.stderr          # --strict-markers: the marker must be registered
    assert "SKIP BUDGET EXCEEDED" not in r.stdout


def test_the_budget_gate_is_quiet_when_within_budget():
    r = _session({"test_a.py": "import pytest\n"
                               "def test_s(): pytest.skip('x')\n"}, budget=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "DEBUG" not in r.stderr


def test_budget_off_disables_the_gate_for_runners_without_a_solver():
    files = {"test_a.py": "import pytest\ndef test_s(): pytest.skip('no solver here')\n"}
    d = _session(files, budget="off")
    assert d.returncode == 0, d.stdout + d.stderr
    assert _session(files, budget=0).returncode == 1


def test_an_expected_failure_is_not_a_skip():
    """pytest reports an xfail as 'skipped' (wasxfail): strict xfail tests must not eat the skip budget."""
    r = _session({"test_a.py": "import pytest\n"
                               "@pytest.mark.xfail(strict=True)\n"
                               "def test_known_broken(): assert False\n"}, budget=0)
    assert r.returncode == 0, r.stdout + r.stderr


def test_without_the_variable_no_budget_applies():
    """A local or Kaggle run on a machine without a solver sets nothing: skips must not fail it."""
    r = _session({"test_a.py": "import pytest\n"
                               "def test_s(): pytest.skip('no solver')\n"
                               "def test_t(): pytest.skip('no solver')\n"
                               "def test_u(): pytest.skip('no solver')\n"
                               "def test_v(): pytest.skip('no solver')\n"
                               "def test_w(): pytest.skip('no solver')\n"
                               "def test_x(): pytest.skip('no solver')\n"}, budget=None)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SKIP BUDGET EXCEEDED" not in r.stdout
