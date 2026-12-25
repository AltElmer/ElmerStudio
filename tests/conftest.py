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
# Elmer Studio's own solvers (core/solvers.py): the tests never download one and never install into the user's data
# folder, so which Elmer a test finds does not depend on what an earlier test did.  Point ELMERSTUDIO_DATA at an
# installed copy to run the tests with it.
os.environ.setdefault("ELMERSTUDIO_OFFLINE", "1")
if "ELMERSTUDIO_DATA" not in os.environ:
    import tempfile as _tf
    os.environ["ELMERSTUDIO_DATA"] = _tf.mkdtemp(prefix="es_data_")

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


def _find_elmer():
    from elmerstudio.core.elmer import find_elmer
    return find_elmer()


def _find_openfoam():
    from elmerstudio.core.backends.openfoam.install import find_openfoam
    return find_openfoam()


def _find_nastran():
    from elmerstudio.core.backends.nastran.install import find_nastran
    return find_nastran()


def _find_opencourant():
    from elmerstudio.core.backends.opencourant import find_opencourant
    return find_opencourant()


def _find_pdae():
    from elmerstudio.core.backends.pdae.install import find_pdae
    return find_pdae()


# solver -> (how to find its installation, what to say when it is not there)
SOLVERS = {
    "elmer": (_find_elmer, "Elmer (ElmerSolver) not installed"),
    "openfoam": (_find_openfoam, "OpenFOAM not installed (set OPENFOAM_ROOT)"),
    "nastran": (_find_nastran, "NASTRAN-95 not installed (set NASTRAN_HOME or place nastran on PATH)"),
    "opencourant": (_find_opencourant, "OpenCourant not installed (set OPENCOURANT_PATH to a release folder)"),
    "pdae": (_find_pdae, "pdae-asymp not installed (python -m elmerstudio.core.backends.pdae.install install)"),
}


def missing_required(required: str, solvers=None) -> list[str]:
    """What is wrong with ELMERSTUDIO_TEST_REQUIRE (a comma-separated list of solvers): one line for each solver
    that is not known or not found."""
    solvers = SOLVERS if solvers is None else solvers
    out = []
    for name in (s.strip().lower() for s in required.split(",")):
        if not name:
            continue
        if name not in solvers:
            out.append(f"{name}: not a solver of the tests ({', '.join(sorted(solvers))})")
        elif solvers[name][0]() is None:
            out.append(f"{name}: {solvers[name][1]}")
    return out


def pytest_sessionstart(session):
    """Tests of a solver skip where the solver is not installed.  Where it is installed on purpose (CI names it in
    ELMERSTUDIO_TEST_REQUIRE) a solver that is not found stops the run: those tests must not pass by not running."""
    wrong = missing_required(os.environ.get("ELMERSTUDIO_TEST_REQUIRE", ""))
    if wrong:
        pytest.exit("ELMERSTUDIO_TEST_REQUIRE is not met:\n  " + "\n  ".join(wrong), returncode=1)


def _solver(name):
    find, hint = SOLVERS[name]
    inst = find()
    if inst is None:
        pytest.skip(hint)
    return inst


@pytest.fixture(scope="session")
def openfoam():
    return _solver("openfoam")


@pytest.fixture(scope="session")
def elmer():
    return _solver("elmer")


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
    return _solver("nastran")


@pytest.fixture(scope="session")
def opencourant():
    return _solver("opencourant")


@pytest.fixture(scope="session")
def pdae():
    return _solver("pdae")
