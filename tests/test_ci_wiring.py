"""Static test: CI workflow YAML must parse and declare correct ELMERSTUDIO_TEST_REQUIRE per OS.

This test catches:
- YAML syntax errors (e.g., unquoted colon in step name)
- Missing or wrong solver requirements per OS (Linux=elmer+nastran, Windows=nastran)
- A pull request that would wait for a macOS runner
- Missing install steps (asset names, checksums, NASTRAN_HOME export)
"""
import os
import re

import yaml


def test_ci_yaml_parses():
    """The CI workflow must be valid YAML (no unquoted colons in step names, etc.)."""
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    assert data is not None
    assert "jobs" in data
    assert "test" in data["jobs"]


def test_ci_requires_solvers_per_os():
    """Each OS job step must set ELMERSTUDIO_TEST_REQUIRE correctly for its solvers.

    Linux: elmer,nastran (both installed in the workflow)
    Windows: nastran (NASTRAN-95 installed, no Elmer)
    Both: pdae (a Python package, installed from the pinned commit)
    """
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    job = data["jobs"]["test"]
    steps = job["steps"]

    # Find the test steps by their names
    linux_step = None
    windows_step = None
    for step in steps:
        name = step.get("name", "")
        if name.startswith("Engine and solver tests (Linux, with Elmer)"):
            linux_step = step
        elif name.startswith("Engine tests (Windows"):
            windows_step = step

    assert linux_step is not None, "Linux test step not found"
    assert windows_step is not None, "Windows test step not found"

    # Linux step: requires elmer AND nastran
    linux_env = linux_step.get("env", {})
    linux_require = linux_env.get("ELMERSTUDIO_TEST_REQUIRE", "")
    assert "elmer" in linux_require.lower(), f"Linux step missing 'elmer' in ELMERSTUDIO_TEST_REQUIRE: {linux_require}"
    assert "nastran" in linux_require.lower(), f"Linux step missing 'nastran' in ELMERSTUDIO_TEST_REQUIRE: {linux_require}"

    # Windows step: requires nastran, and not Elmer, which is not installed there
    windows_require = windows_step.get("env", {}).get("ELMERSTUDIO_TEST_REQUIRE", "")
    assert windows_step["if"] == "runner.os == 'Windows'"
    assert set(windows_require.split(",")) == {"nastran", "pdae"}, windows_require
    assert "pdae" in linux_require, linux_require


def test_no_pull_request_waits_for_a_macos_runner():
    """GitHub often has no macOS runner to give; a pull request check on one then ends 'cancelled' and blocks the merge."""
    folder = os.path.dirname(CI)
    for fn in sorted(os.listdir(folder)):
        with open(os.path.join(folder, fn), encoding="utf-8") as f:
            data = yaml.safe_load(f)
        on = data.get("on", data.get(True))          # YAML 1.1 reads the key "on" as true
        if "pull_request" not in (on if isinstance(on, (dict, list)) else [on]):
            continue
        for name, job in data["jobs"].items():
            runners = [job["runs-on"]] + [str(m) for m in job.get("strategy", {}).get("matrix", {}).get("include", [])]
            assert not any("macos-" in str(r) for r in runners), f"{fn}: job {name} runs on macOS"
    assert _ci_job("macos-on-linux")["runs-on"].startswith("ubuntu-")


def _ci_job(name):
    with open(CI, encoding="utf-8") as f:
        return yaml.safe_load(f)["jobs"][name]


def test_ci_installs_the_pinned_pdae_asymp():
    """The commit comes from the backend itself, so the tests run with the version that Install pdae-asymp installs."""
    from elmerstudio.core.backends.pdae import install
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        steps = yaml.safe_load(f)["jobs"]["test"]["steps"]
    step = _step(steps, "Install pdae-asymp")
    assert "elmerstudio.core.backends.pdae.install import REQUIREMENT" in _code(step)
    names = [s.get("name", "") for s in steps]
    assert names.index("Install Python dependencies") < names.index(step["name"])
    with open(os.path.join(os.path.dirname(__file__), "..", "pyproject.toml"), encoding="utf-8") as f:
        assert f'pdae = ["{install.REQUIREMENT}"]' in f.read()         # pip install elmerstudio[pdae]: the same commit


def _step(steps, name_start):
    found = [s for s in steps if s.get("name", "").startswith(name_start)]
    assert len(found) == 1, f"expected one step named '{name_start}...', found {len(found)}"
    return found[0]


def _code(step):
    """The commands of a step's run script, without its comment lines (a comment must not satisfy a check)."""
    return "\n".join(l for l in step["run"].splitlines() if not l.lstrip().startswith("#"))


def test_ci_installs_nastran_with_checksums():
    """The install steps must check the archive's SHA-256 in the script they run (not just mention it in a comment)."""
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        steps = yaml.safe_load(f)["jobs"]["test"]["steps"]

    linux = _step(steps, "Install NASTRAN-95 (Linux)")
    assert linux["if"] == "runner.os == 'Linux' && matrix.backend == 'elmer'"   # not on the OpenFOAM job
    run = _code(linux)
    assert "nastran95-v1.0.0-linux-x86_64.tar.gz" in run
    # the checksum is fed to sha256sum -c, which exits non-zero on a mismatch (set -e is on)
    assert "set -euo pipefail" in run
    assert 'echo "$EXPECTED  $DEST/$ASSET" | sha256sum -c -' in run
    assert 'EXPECTED="6a97cd11975041367c0ababa560dddbd556a50b0bff1b9f6eb2ecaedf1c0d73b"' in run
    assert 'echo "NASTRAN_HOME=$NAS_HOME" >> "$GITHUB_ENV"' in run
    # extraction comes after the check
    assert run.index("sha256sum -c") < run.index("tar -xzf")

    windows = _step(steps, "Install NASTRAN-95 (Windows)")
    assert windows["if"] == "runner.os == 'Windows'"
    run = _code(windows)
    assert "nastran95-v1.0.0-windows-x86_64.zip" in run
    assert '$expected = "35399cefb508db4745725f3c61bf3df134b302ff94b251bfa663b7f2ef60f726"' in run
    assert "Get-FileHash" in run and "-ne $expected" in run     # a mismatch is compared and turned into a failure
    assert "exit 1" in run
    assert "NASTRAN_HOME=$nasHome" in run
    assert run.index("Get-FileHash") < run.index("Expand-Archive")


def test_ci_checks_that_studio_finds_the_installed_nastran():
    """After the install, a step must fail unless Elmer Studio's own discovery finds NASTRAN-95 with its rf directory."""
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        steps = yaml.safe_load(f)["jobs"]["test"]["steps"]
    names = [s.get("name", "") for s in steps]
    check = _step(steps, "Check that Elmer Studio finds the installed NASTRAN-95")
    assert "find_nastran" in _code(check) and "sys.exit(0 if i and i.rf_dir else" in _code(check)
    assert check["if"] == "runner.os == 'Windows' || matrix.backend == 'elmer'"   # where NASTRAN-95 is installed
    # it runs after the install and the Python dependencies, before the tests
    assert names.index("Install NASTRAN-95 (Windows)") < names.index("Install Python dependencies") < names.index(check["name"])
    assert names.index(check["name"]) < names.index("Engine and solver tests (Linux, with Elmer)")

def test_every_required_solver_is_one_the_tests_know():
    """The names CI puts in ELMERSTUDIO_TEST_REQUIRE must be the solvers of tests/conftest.py (SOLVERS): a renamed
    or mistyped name would make the session stop at its start (or, if the check were weakened, require nothing)."""
    import re

    from conftest import SOLVERS

    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        steps = yaml.safe_load(f)["jobs"]["test"]["steps"]
    named = set()
    for step in steps:
        value = step.get("env", {}).get("ELMERSTUDIO_TEST_REQUIRE")
        if value is None:
            continue
        if "${{" in value:      # an expression: the names are the literals it answers with, not the ones it compares
            named |= {n.strip() for v in re.findall(r"(?:&&|\|\|)\s*'([^']*)'", value) for n in v.split(",")}
        else:
            named |= {n.strip() for n in value.split(",")}
    named.discard("")
    assert {"elmer", "nastran", "opencourant", "pdae"} <= named, named
    assert named <= set(SOLVERS), f"CI requires solvers that tests/conftest.py does not know: {sorted(named - set(SOLVERS))}"


CI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "workflows", "ci.yml")


def _ci() -> str:
    with open(CI, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def test_ci_installs_opencourant_pinned_by_tag_and_checksum():
    text = _ci()
    assert re.search(r"^  OPENCOURANT_RELEASE: latest-\d{8}$", text, re.M), "the release tag is pinned in the workflow env"
    assert 'ASSET="OpenCourant_linux64.zip"' in text
    assert re.search(r'EXPECTED="[0-9a-f]{64}"', text), "a sha256 of the asset"
    assert 'echo "$EXPECTED  $DEST/$ASSET" | sha256sum -c -' in text, "the download is checked before it is unpacked"
    assert text.index("sha256sum -c -") < text.index('unzip -q "$DEST/$ASSET"')
    assert "OPENCOURANT_PATH=" in text and '>> "$GITHUB_ENV"' in text


def test_workflow_step_names_hold_no_colon():
    """A step name with ': ' in it is a YAML error that GitHub reports as a failed run without a job."""
    for line in _ci().splitlines():
        m = re.match(r"\s+- name: (.*)$", line)
        if m and not m.group(1).startswith(('"', "'")):
            assert ": " not in m.group(1), line


def test_ci_windows_provisions_launcher_gcc_and_zlib_via_cc_only():
    """Windows CI installs gcc + static zlib for launcher tests and exposes gcc only via CC (not PATH or CXX)."""
    data = yaml.safe_load(_ci())
    win_matrix = [m for m in data["jobs"]["test"]["strategy"]["matrix"]["include"] if m["os"] == "windows-latest"][0]
    assert str(win_matrix["skip_budget"]) == "483"

    steps = data["jobs"]["test"]["steps"]
    msys = [s for s in steps if str(s.get("uses", "")).startswith("msys2/setup-msys2")]
    assert len(msys) == 1, msys
    assert msys[0]["if"] == "runner.os == 'Windows'"
    pkgs = msys[0].get("with", {}).get("install", "")
    assert "mingw-w64-x86_64-gcc" in pkgs and "mingw-w64-x86_64-zlib" in pkgs, pkgs

    cc_step = _step(steps, "Export Windows launcher compiler through CC")
    assert cc_step["if"] == "runner.os == 'Windows'"
    code = _code(cc_step)
    assert "CC=" in code and "GITHUB_ENV" in code
    assert "GITHUB_PATH" not in code and "CXX=" not in code


def test_release_windows_installs_static_zlib():
    """Release workflow installs mingw-w64-x86_64-zlib alongside gcc and libgomp on Windows."""
    rel_path = os.path.join(os.path.dirname(CI), "release.yml")
    with open(rel_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    steps = data["jobs"]["bundle"]["steps"]
    msys = [s for s in steps if str(s.get("uses", "")).startswith("msys2/setup-msys2")]
    assert len(msys) == 1
    pkgs = msys[0].get("with", {}).get("install", "")
    for pkg in ("mingw-w64-x86_64-gcc", "mingw-w64-x86_64-libgomp", "mingw-w64-x86_64-zlib"):
        assert pkg in pkgs, pkgs
