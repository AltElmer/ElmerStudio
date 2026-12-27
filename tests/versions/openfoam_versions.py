"""The OpenFOAM backend's solver tests, on every OpenFOAM installed on this machine.

    python -m pytest tests/versions/openfoam_versions.py

Not part of the normal suite (the file name does not start with test_), because it needs several installations.  Each
version runs in a process of its own, with OPENFOAM_ROOT set to it, so nothing that a test keeps in memory can come from
another version.  Environment:

* ELMERSTUDIO_FOAM_EXPECT  the versions that must be there, e.g. "Foundation 9, OpenCFD v2606": a version that did not
                           install is a failure, not a shorter table
* ELMERSTUDIO_FOAM_TESTS   the tests to run (default: SUITE)
* ELMERSTUDIO_FOAM_REPORT  a folder for the logs and results.json, the record behind docs/openfoam-versions.json
* ELMERSTUDIO_FOAM_JOBS    versions at the same time (default 4)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from elmerstudio.core.backends.openfoam.install import installed

SUITE = ("tests/test_openfoam.py tests/test_openfoam_complete.py tests/test_openfoam_turbulence.py "
         "tests/test_nonisothermal_flow.py tests/test_openfoam_dialects.py tests/test_openfoam_cancel.py "
         "tests/test_openfoam_mesh.py tests/test_openfoam_forces.py")
REPO = Path(__file__).resolve().parents[2]
REPORT = Path(os.environ.get("ELMERSTUDIO_FOAM_REPORT") or Path(tempfile.gettempdir()) / "openfoam-versions")
EXPECT = [x.strip() for x in os.environ.get("ELMERSTUDIO_FOAM_EXPECT", "").split(",") if x.strip()]
INSTALLS = {f"{i.dialect.family} {i.version}": i for i in installed()}


def _run(name: str) -> dict:
    inst, tag = INSTALLS[name], re.sub(r"\W+", "-", name)
    REPORT.mkdir(parents=True, exist_ok=True)
    junit, tmp = REPORT / f"{tag}.xml", Path(tempfile.gettempdir()) / f"openfoam-{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    root = f"wsl:{inst.root}" if inst.kind == "wsl" else inst.root
    env = dict(os.environ, OPENFOAM_ROOT=root, ELMERSTUDIO_TEST_REQUIRE="openfoam", ELMERSTUDIO_SKIP_BUDGET="off",
               TMPDIR=str(tmp), PYTHONPATH=str(REPO))
    env.pop("WM_PROJECT_DIR", None)
    tests = os.environ.get("ELMERSTUDIO_FOAM_TESTS") or SUITE
    with open(REPORT / f"{tag}.log", "w") as log:
        code = subprocess.run([sys.executable, "-m", "pytest", *tests.split(), "-k", "not elmer and not Elmer", "-rs", "-s",
                               "-p", "no:cacheprovider", f"--junitxml={junit}"], cwd=REPO, env=env, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    out = {"name": name, "root": inst.root, "note": inst.dialect.note(), "exit": code, "passed": [], "failed": {}, "skipped": {}}
    for case in ET.parse(junit).getroot().iter("testcase") if junit.is_file() else ():
        test = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        skip = case.find("skipped")
        if bad is not None:
            out["failed"][test] = (bad.get("message") or "")[:1500]
        elif skip is not None:
            out["skipped"][test] = (skip.get("message") or "")[:200]
        else:
            out["passed"].append(test)
    return out


@pytest.fixture(scope="session")
def results():
    with ThreadPoolExecutor(int(os.environ.get("ELMERSTUDIO_FOAM_JOBS", 4))) as pool:
        got = {r["name"]: r for r in pool.map(_run, INSTALLS)}
    (REPORT / "results.json").write_text(json.dumps(got, indent=1))
    for r in got.values():
        print(f"\n{r['name']}: {len(r['passed'])} passed, {len(r['failed'])} failed, {len(r['skipped'])} skipped")
    return got


def test_the_expected_versions_are_installed():
    assert INSTALLS, "no OpenFOAM on this machine"
    assert [x for x in EXPECT if x not in INSTALLS] == [], f"found: {list(INSTALLS)}"


@pytest.mark.parametrize("name", INSTALLS)
def test_backend(results, name):
    r = results[name]
    assert r["passed"] and not r["failed"] and r["exit"] == 0, json.dumps(r["failed"], indent=1)[:6000]
