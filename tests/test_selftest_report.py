"""Tests for selftest report writer and packaging wrapper (JSON format, schema=1).

The packaging wrapper must reject:
- UI problems (ui=failed)
- Zero frames (frames=0)
- Child exit code != 0 after report
- Substring matches (frames=10 when looking for frames=1)
- Missing schema version
- Stale commit
- Invalid JSON
- Wrong schema version

It must accept only a healthy run with exact JSON report (schema=1, exact integer counts).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# Import the local packaging/build.py module
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("es_packaging_build", ROOT / "packaging" / "build.py")
build_pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_pkg)


def _run_smoke_with_report(report_content: str, child_exit: int) -> tuple[bool, str]:
    """Run smoke() with a mocked report; return (accepted, output)."""
    with tempfile.TemporaryDirectory() as tmp:
        DIST = Path(tmp)
        report_file = DIST / "selftest.txt"

        def fake_run(cmd, **kwargs):
            report_file.write_text(report_content)
            return subprocess.CompletedProcess(cmd, child_exit)

        with patch.object(build_pkg, "DIST", str(DIST)), \
             patch.object(build_pkg.subprocess, "run", fake_run), \
             patch.object(build_pkg.subprocess, "check_output", return_value="abc123"):
            try:
                build_pkg.smoke("ElmerStudio")
                return True, "accepted"
            except SystemExit as e:
                return False, str(e)


def _healthy_json_report(commit="abc123"):
    return json.dumps({
        "schema": 1,
        "commit": commit,
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "ok", "integral": "ok"
        },
        "counts": {
            "nodes": 20,
            "frames": 1,
            "plots": 1
        }
    }) + "\n"


def test_healthy_json_report_accepted():
    """Fixed code accepts healthy JSON report with schema=1, exact counts, exit 0."""
    report = _healthy_json_report()
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is True, f"Expected accept, got: {output}"


def test_failed_or_missing_line_integral_is_rejected():
    """A package without the modules that VTK loads by name gave nan for every line integral (issue #33)."""
    good = _healthy_json_report()
    for bad in (good.replace('"integral": "ok"', '"integral": "failed"'), good.replace(', "integral": "ok"', "")):
        assert bad != good
        accepted, output = _run_smoke_with_report(bad, 0)
        assert accepted is False and "integral" in output


def test_json_ui_problems_rejected():
    """Fixed code rejects JSON report with ui=failed."""
    report = json.dumps({
        "schema": 1,
        "commit": "abc123",
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "failed"
        },
        "counts": {
            "nodes": 20,
            "frames": 1,
            "plots": 1
        }
    }) + "\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "ui" in output.lower() or "stage" in output.lower()


def test_json_zero_frames_rejected():
    """Fixed code rejects JSON report with frames=0."""
    report = json.dumps({
        "schema": 1,
        "commit": "abc123",
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "ok", "integral": "ok"
        },
        "counts": {
            "nodes": 20,
            "frames": 0,
            "plots": 1
        }
    }) + "\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "frames" in output.lower() and "expected 1" in output.lower()


def test_json_child_failed_after_report_rejected():
    """Fixed code rejects healthy JSON report when child exit != 0."""
    report = _healthy_json_report()
    accepted, output = _run_smoke_with_report(report, 1)
    assert accepted is False, f"Expected reject, got accept"
    assert "exited with code 1" in output.lower() or "child" in output.lower()


def test_json_ten_frames_rejected_exact_match():
    """Fixed code rejects JSON report with frames=10 (exact integer match, no substring)."""
    report = json.dumps({
        "schema": 1,
        "commit": "abc123",
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "ok", "integral": "ok"
        },
        "counts": {
            "nodes": 20,
            "frames": 10,
            "plots": 1
        }
    }) + "\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "frames=10" in output or "expected 1" in output.lower()


def test_json_missing_schema_rejected():
    """Fixed code rejects JSON report without schema version."""
    report = json.dumps({
        "commit": "abc123",
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "ok", "integral": "ok"
        },
        "counts": {
            "nodes": 20,
            "frames": 1,
            "plots": 1
        }
    }) + "\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "schema" in output.lower() and "unsupported" in output.lower()


def test_json_stale_commit_rejected():
    """Fixed code rejects JSON report with different commit."""
    report = _healthy_json_report(commit="different_commit")
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "commit" in output.lower() and "match" in output.lower()


def test_json_invalid_rejected():
    """Fixed code rejects invalid JSON."""
    report = "not valid json\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "json" in output.lower() or "valid" in output.lower()


def test_json_wrong_schema_version_rejected():
    """Fixed code rejects JSON report with unsupported schema version."""
    report = json.dumps({
        "schema": 999,
        "commit": "abc123",
        "elmer": True,
        "stages": {
            "geometry": "built",
            "mesh": "built",
            "compute": "converged",
            "plot": "rendered",
            "ui": "ok", "integral": "ok"
        },
        "counts": {
            "nodes": 20,
            "frames": 1,
            "plots": 1
        }
    }) + "\n"
    accepted, output = _run_smoke_with_report(report, 0)
    assert accepted is False, f"Expected reject, got accept"
    assert "schema" in output.lower() and "unsupported" in output.lower()

def _no_elmer_report(**over):
    rep = {"schema": 1, "commit": "abc123", "elmer": False,
           "stages": {"geometry": "built", "mesh": "built", "compute": "not-run", "plot": "not-run", "ui": "ok", "integral": "ok"},
           "counts": {"nodes": 20, "frames": 0, "plots": 0}}
    rep.update(over)
    return json.dumps(rep) + "\n"


def test_report_without_elmer_is_accepted():
    """The release runners build the bundle without Elmer: compute/plot are not-run and must not fail the smoke test
    (they did, breaking every release build)."""
    accepted, output = _run_smoke_with_report(_no_elmer_report(), 0)
    assert accepted is True, output


def test_report_without_elmer_still_needs_geometry_and_ui():
    bad_ui = json.loads(_no_elmer_report())
    bad_ui["stages"]["ui"] = "failed"
    accepted, output = _run_smoke_with_report(json.dumps(bad_ui), 0)
    assert accepted is False and "ui" in output.lower()


def test_elmer_found_but_compute_not_run_is_rejected():
    rep = json.loads(_no_elmer_report(elmer=True))
    accepted, output = _run_smoke_with_report(json.dumps(rep), 0)
    assert accepted is False and "compute" in output.lower()


def test_report_without_elmer_field_is_rejected():
    rep = json.loads(_no_elmer_report())
    del rep["elmer"]
    accepted, output = _run_smoke_with_report(json.dumps(rep), 0)
    assert accepted is False and "elmer" in output.lower()


# ---------------------------------------------------------------------- the commit the app reports
def test_frozen_app_reads_the_commit_embedded_next_to_the_executable(tmp_path, monkeypatch):
    from elmerstudio import app
    (tmp_path / ".commit").write_text("deadbee\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ElmerStudio.exe"))
    assert app._get_commit() == "deadbee"


def test_frozen_app_without_embedded_commit_does_not_ask_git(tmp_path, monkeypatch):
    """A bundle in dist/ lives inside the checkout: `git rev-parse` there would report the checkout's HEAD and the
    packaging check 'commit matches' would pass whatever the bundle contains."""
    from elmerstudio import app
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ElmerStudio.exe"))
    monkeypatch.setattr(app.subprocess, "check_output", lambda *a, **k: pytest.fail("asked git"))
    assert app._get_commit() == "unknown"

def test_a_run_with_several_plot_groups_is_accepted():
    """The heat_sink example the smoke test opens has 2 plot groups (observed: counts.plots == 2 with Elmer): the
    check must not demand exactly one."""
    rep = json.loads(_healthy_json_report())
    rep["counts"]["plots"] = 2
    accepted, output = _run_smoke_with_report(json.dumps(rep), 0)
    assert accepted is True, output


def test_zero_plots_with_elmer_is_rejected():
    rep = json.loads(_healthy_json_report())
    rep["counts"]["plots"] = 0
    accepted, output = _run_smoke_with_report(json.dumps(rep), 0)
    assert accepted is False and "plots" in output.lower()


def test_app_asks_for_the_commit_before_the_window_changes_the_environment():
    """In the running app git was no longer found (FileNotFoundError: the window setup edits PATH), so the report
    said commit "unknown" in a development checkout."""
    src = (Path(__file__).resolve().parents[1] / "elmerstudio" / "app.py").read_text(encoding="utf-8")
    main = src[src.index("def main("):]
    assert main.index("_get_commit()") < main.index("MainWindow(")


def test_the_commit_is_written_before_pyinstaller_runs(tmp_path):
    """A onefile executable has no folder to write .commit into afterwards: build.py writes packaging/.commit first
    and the spec collects it, so every build carries its commit, smoke-tested or not."""
    order = []
    with patch.object(sys, "argv", ["build.py", "--no-smoke"]), \
         patch.object(build_pkg, "make_icons"), \
         patch.object(build_pkg, "fetch_solvers", side_effect=lambda: order.append("solvers")), \
         patch.object(build_pkg, "write_commit", side_effect=lambda: order.append("commit")), \
         patch.object(build_pkg, "run", side_effect=lambda cmd, **k: order.append("pyinstaller")), \
         patch.object(build_pkg, "release_file", return_value=str(tmp_path / "x")), \
         patch.object(build_pkg, "smoke", side_effect=lambda exe: order.append("smoke")), \
         patch.object(build_pkg.os.path, "getsize", return_value=0):
        build_pkg.main()
    assert order == ["commit", "solvers", "pyinstaller"]              # written first, and smoke() skipped with --no-smoke


def test_the_spec_collects_the_commit_and_builds_onefile_outside_linux():
    spec_src = (ROOT / "packaging" / "elmerstudio.spec").read_text(encoding="utf-8")
    assert '".commit"' in spec_src and "datas += [(commit, \".\")]" in spec_src
    assert 'ONEFILE = not sys.platform.startswith("linux")' in spec_src


def test_the_smoke_test_runs_the_release_file_itself():
    """What is released is what was tested: smoke() starts the file it is given, the one in dist/release/."""
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 1)
    with patch.object(build_pkg.subprocess, "run", fake_run):
        with pytest.raises(SystemExit):
            build_pkg.smoke("dist/release/ElmerStudio-9.9.9-windows-x64.exe")
    assert seen == ["dist/release/ElmerStudio-9.9.9-windows-x64.exe"]


def test_onefile_app_reads_the_commit_from_its_unpacked_data_folder(tmp_path, monkeypatch):
    from elmerstudio import app
    meipass = tmp_path / "_MEI1234"
    meipass.mkdir()
    (meipass / ".commit").write_text("cafe123\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Downloads" / "ElmerStudio-1.2.0-windows-x64.exe"))
    assert app._get_commit() == "cafe123"

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux AppImage launcher")
def test_apprun_does_not_require_system_tools(tmp_path, monkeypatch):
    """clean_env removes /usr/bin when the host has a distribution Elmer."""
    monkeypatch.setattr(build_pkg, "DIST", str(tmp_path))
    monkeypatch.setattr(build_pkg, "PKG", str(tmp_path))
    monkeypatch.setenv("APPIMAGETOOL", "unused")
    monkeypatch.setattr(build_pkg, "run", lambda *args, **kw: None)
    (tmp_path / "icons").mkdir()
    (tmp_path / "icons/elmerstudio.png").touch()
    app = tmp_path / "ElmerStudio"
    app.mkdir()
    exe = app / "ElmerStudio"
    exe.write_text('#!/bin/sh\nprintf "%s" "$1"\n')
    exe.chmod(0o755)
    build_pkg.appimage(str(tmp_path / "test.AppImage"))
    argv = [str(tmp_path / "ElmerStudio.AppDir/AppRun"), "file name.esm"]
    assert subprocess.check_output(argv, env={"PATH": ""}, text=True) == argv[1]
