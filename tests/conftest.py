import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message=".*extract_surface.*")
# recovery checkpoints of the windows the tests open never reach the user's own recovery folder
if "ELMERSTUDIO_RECOVERY_DIR" not in os.environ:
    import tempfile as _tf
    os.environ["ELMERSTUDIO_RECOVERY_DIR"] = _tf.mkdtemp(prefix="es_recovery_")

# a script (drives the GUI event loop); run it directly:  python tests/test_gui_smoke.py
collect_ignore = ["test_gui_smoke.py"]


@pytest.fixture(scope="session", autouse=True)
def _solver_scratch(request):
    """Every case folder the tests create (tempfile.mkdtemp) goes into one directory, removed at the end when every
    test passed (a full run writes about 1 GB); kept after a failure so the case can be inspected (CI uploads it)."""
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="elmerstudio_tests_")
    old = tempfile.tempdir
    tempfile.tempdir = d
    yield d
    tempfile.tempdir = old
    if request.session.testsfailed == 0:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="session")
def openfoam():
    from elmerstudio.core.backends.openfoam.install import find_openfoam
    inst = find_openfoam()
    if inst is None:
        pytest.skip("OpenFOAM not installed (set OPENFOAM_ROOT)")
    return inst


@pytest.fixture(scope="session")
def elmer():
    from elmerstudio.core.elmer import find_elmer
    inst = find_elmer()
    if inst is None:
        pytest.skip("Elmer (ElmerSolver) not installed")
    return inst


# Skip budget tracking.  A skipped test is not a passed test: CI sets ELMERSTUDIO_SKIP_BUDGET per job and the session
# fails when more tests were skipped than that ("off" disables it; a missing solver would otherwise turn the whole suite into skips).
_skip_budget_count = 0


def pytest_configure(config):
    config.addinivalue_line("markers", "skip_budget_exempt: a skip that is expected on this platform; not counted "
                                       "against ELMERSTUDIO_SKIP_BUDGET")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    outcome.get_result().item = item


def pytest_runtest_logreport(report):
    """Count skips raised while a test is set up or run (pytest.skip, skipif, a skipping fixture)."""
    global _skip_budget_count
    if report.skipped and not hasattr(report, "wasxfail"):          # an xfail is reported as "skipped" too: not a skip
        item = getattr(report, "item", None)
        if item is None or not any(m.name == "skip_budget_exempt" for m in item.own_markers):
            _skip_budget_count += 1


def pytest_collectreport(report):
    """A module skipped at import (pytest.importorskip / pytest.skip(allow_module_level=True)) never reaches
    pytest_runtest_logreport: count it here, once per module, or a missing dependency drops tests silently."""
    global _skip_budget_count
    if report.skipped:
        _skip_budget_count += 1


def pytest_sessionfinish(session, exitstatus):
    """Enforce the skip budget: fail if more tests were skipped than ELMERSTUDIO_SKIP_BUDGET allows (only when the variable is set).

    Tests marked with @pytest.mark.skip_budget_exempt are not counted.
    """
    global _skip_budget_count
    count, _skip_budget_count = _skip_budget_count, 0          # reset for a following session in the same process
    if exitstatus != 0:
        return  # already failed, don't mask the real failure
    raw = os.environ.get("ELMERSTUDIO_SKIP_BUDGET", "").strip().lower()
    if raw in ("", "off"):                  # a runner that has no solver at all: skipping is the design, not a loss
        return
    budget = int(raw)
    if count > budget:
        print(f"SKIP BUDGET EXCEEDED: {count} skipped (budget: {budget})")
        session.exitstatus = 1


@pytest.fixture(scope="session")
def nastran():
    from elmerstudio.core.backends.nastran.install import find_nastran
    inst = find_nastran()
    if inst is None:
        pytest.skip("NASTRAN-95 not installed (set NASTRAN_HOME or place nastran on PATH)")
    return inst
