"""The CI workflow installs the solver the explicit-dynamics tests need, pinned, and requires it (no PyYAML needed)."""
from __future__ import annotations

import os
import re

from conftest import SOLVERS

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


def test_ci_requires_the_solvers_it_installs_and_only_known_ones():
    text = _ci()
    m = re.search(r"^\s+ELMERSTUDIO_TEST_REQUIRE: ([\w,]+)", text, re.M)
    assert m, "the Linux test step names the solvers that must be found"
    named = {n.strip() for n in m.group(1).split(",")}
    assert {"elmer", "opencourant"} <= named
    assert named <= set(SOLVERS), f"unknown solvers: {sorted(named - set(SOLVERS))}"
    # the step that runs the tests is the one that sets it
    step = text[text.index("- name: Engine and solver tests (Linux"):]
    assert step.index("ELMERSTUDIO_TEST_REQUIRE") < step.index("pytest tests")


def test_workflow_step_names_hold_no_colon():
    """A step name with ': ' in it is a YAML error that GitHub reports as a failed run without a job."""
    for line in _ci().splitlines():
        m = re.match(r"\s+- name: (.*)$", line)
        if m and not m.group(1).startswith(('"', "'")):
            assert ": " not in m.group(1), line
