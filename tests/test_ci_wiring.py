"""Static test: CI workflow YAML must parse and declare correct ELMERSTUDIO_TEST_REQUIRE per OS.

This test catches:
- YAML syntax errors (e.g., unquoted colon in step name)
- Missing or wrong solver requirements per OS (Linux=elmer+nastran, Windows=nastran, macOS=none)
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
    macOS: (empty - no solvers installed)
    """
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    job = data["jobs"]["test"]
    steps = job["steps"]

    # Find the test steps by their names
    linux_step = None
    nonlinux_step = None
    for step in steps:
        name = step.get("name", "")
        if "Engine and solver tests (Linux" in name:
            linux_step = step
        elif "Engine tests (no Elmer on this runner" in name:
            nonlinux_step = step

    assert linux_step is not None, "Linux test step not found"
    assert nonlinux_step is not None, "Non-Linux test step not found"

    # Linux step: requires elmer AND nastran
    linux_env = linux_step.get("env", {})
    linux_require = linux_env.get("ELMERSTUDIO_TEST_REQUIRE", "")
    assert "elmer" in linux_require.lower(), f"Linux step missing 'elmer' in ELMERSTUDIO_TEST_REQUIRE: {linux_require}"
    assert "nastran" in linux_require.lower(), f"Linux step missing 'nastran' in ELMERSTUDIO_TEST_REQUIRE: {linux_require}"

    # Non-Linux step: requires nastran on Windows, empty on macOS
    nonlinux_env = nonlinux_step.get("env", {})
    nonlinux_require = nonlinux_env.get("ELMERSTUDIO_TEST_REQUIRE", "")
    # The YAML uses a conditional: ${{ runner.os == 'Windows' && 'nastran' || '' }}
    # We just verify the expression is present (yaml loads it as a string)
    assert "Windows" in nonlinux_require and "nastran" in nonlinux_require, \
        f"Non-Linux step missing conditional nastran for Windows: {nonlinux_require}"


def test_ci_installs_nastran_with_checksums():
    """The workflow must install NASTRAN-95 with verified checksums on Linux and Windows."""
    path = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "ci.yml")
    with open(path, "r") as f:
        content = f.read()

    # Linux install step
    assert "nastran95-v1.0.0-linux-x86_64.tar.gz" in content
    assert "6a97cd11975041367c0ababa560dddbd556a50b0bff1b9f6eb2ecaedf1c0d73b" in content
    assert "sha256sum -c" in content
    assert "NASTRAN_HOME=" in content

    # Windows install step
    assert "nastran95-v1.0.0-windows-x86_64.zip" in content
    assert "35399cefb508db4745725f3c61bf3df134b302ff94b251bfa663b7f2ef60f726" in content
    assert "Get-FileHash" in content
    assert "NASTRAN_HOME=" in content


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
            named |= set(re.findall(r"(?:&&|\|\|)\s*'([^']*)'", value))
        else:
            named |= {n.strip() for n in value.split(",")}
    named.discard("")
    assert {"elmer", "nastran", "opencourant"} <= named, named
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
