"""The installed package carries what the application opens from its own folders."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = "elmerstudio/core/cad/capacitance_two_balls.step"


def test_wheel_contains_the_step_file_of_the_capacitance_example(tmp_path):
    """The capacitance example and its tutorial import elmerstudio/core/cad/capacitance_two_balls.step; a wheel that
    leaves it out (no package-data) installs an example that cannot be built."""
    pytest.importorskip("setuptools")
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(os.path.join(ROOT, name), src / name)
    shutil.copytree(os.path.join(ROOT, "elmerstudio"), src / "elmerstudio", ignore=shutil.ignore_patterns("__pycache__"))
    out = tmp_path / "wheel"
    run = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q",
                          "-w", str(out), str(src)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    (wheel,) = [f for f in os.listdir(out) if f.endswith(".whl")]
    with zipfile.ZipFile(out / wheel) as z:
        assert STEP in z.namelist(), [n for n in z.namelist() if "/cad/" in n]
        assert z.read(STEP) == open(os.path.join(ROOT, STEP), "rb").read()
        assert "elmerstudio/core/backends/pdae/worker.py" in z.namelist()


def test_pyinstaller_spec_ships_the_pdae_worker_as_a_file():
    """Another Python runs worker.py, so the packaged application needs the file, where runner.py looks for it."""
    from elmerstudio.core.backends.pdae import runner
    assert os.path.isfile(runner.WORKER)
    assert os.path.relpath(runner.WORKER, ROOT) == os.path.join("elmerstudio", "core", "backends", "pdae", "worker.py")
    with open(os.path.join(ROOT, "packaging", "elmerstudio.spec"), encoding="utf-8") as f:
        text = f.read()
    assert 'PDAE = os.path.join("elmerstudio", "core", "backends", "pdae")' in text
    assert 'datas += [(os.path.join(ROOT, PDAE, "worker.py"), PDAE)]' in text


def test_pyinstaller_spec_collects_the_cad_folder():
    """The portable build is made from the spec, which must list the folder (the spec itself runs only under
    PyInstaller; this reads it)."""
    with open(os.path.join(ROOT, "packaging", "elmerstudio.spec"), encoding="utf-8") as f:
        text = f.read()
    assert '"elmerstudio", "core", "cad"' in text and 'os.path.join("elmerstudio", "core", "cad")' in text


def test_frozen_optics_requires_its_packaged_binary(tmp_path, monkeypatch):
    """A frozen build must not use a development binary, even with a warm cache."""
    from elmerstudio.core import optical_native as native
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(native, "__file__", str(tmp_path / "optical_native.py"))
    assert native.library_path().parent == tmp_path
    with pytest.raises(RuntimeError, match="Missing optical library"):
        native._library()
    with pytest.raises(RuntimeError, match="uses its bundled"):
        native.build()
    native.library_path().write_bytes(b"not a shared library")
    with pytest.raises(RuntimeError, match="Missing optical runtime|Cannot load"):
        native._library()


def test_windows_spec_uses_onedir_and_ships_zlib_and_gcc_runtime_notices():
    """Windows uses a one-folder build for the launcher, and packaging/licenses carries zlib and GCC notices."""
    spec = open(os.path.join(ROOT, "packaging", "elmerstudio.spec"), encoding="utf-8").read()
    assert 'ONEFILE = sys.platform == "darwin"' in spec
    zlib_lic = os.path.join(ROOT, "packaging", "licenses", "ZLIB.txt")
    gcc_exc = os.path.join(ROOT, "packaging", "licenses", "GCC-RUNTIME-EXCEPTION.txt")
    third_party = open(os.path.join(ROOT, "packaging", "licenses", "THIRD-PARTY.txt"), encoding="utf-8").read()
    assert os.path.isfile(zlib_lic) and "Jean-loup Gailly" in open(zlib_lic, encoding="utf-8").read()
    assert os.path.isfile(gcc_exc) and "GCC RUNTIME LIBRARY EXCEPTION" in open(gcc_exc, encoding="utf-8").read()
    assert "zlib" in third_party.lower()


def test_solvers_bundle_dirs_includes_launcher_folder(tmp_path, monkeypatch):
    """When started through the Windows launcher, bundle_dirs() also checks solvers/ beside the launcher."""
    from elmerstudio.core import solvers
    launcher = tmp_path / "downloads" / "ElmerStudio-1.5.2-windows-x64.exe"
    monkeypatch.setenv("ELMERSTUDIO_LAUNCHER", str(launcher))
    assert os.path.join(str(tmp_path / "downloads"), "solvers") in solvers.bundle_dirs()


def test_every_place_with_the_version_of_a_release_has_the_same():
    """The installation page named the files of 1.3.0 until 1.5.2, because nobody changed the third place."""
    import elmerstudio

    def found(path, pattern):
        with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
            return re.findall(pattern, f.read(), re.M)
    assert found(["pyproject.toml"], r'^version = "(.+)"$') == [elmerstudio.__version__]
    assert found(["docs", "antora.yml"], r"^ +app-version: (\S+)$") == [elmerstudio.__version__]
