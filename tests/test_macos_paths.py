"""The code paths that only a Mac takes, checked on any system: sys.platform and platform.system() are replaced.

GitHub often has no macOS runner, so these checks do not need one.  They prove which folders, packages and environment
Elmer Studio chooses on a Mac; they cannot prove that a program runs there."""
import os
import platform
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elmerstudio.core import elmer as E  # noqa: E402
from elmerstudio.core import recovery, solvers as S  # noqa: E402
from elmerstudio.core.backends import opencourant  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """An Apple silicon Mac whose home folder is tmp_path."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))         # what expanduser reads on Windows
    for name in ("ELMERSTUDIO_DATA", "ELMERSTUDIO_RECOVERY_DIR", "ELMER_HOME", "MSMPI_BIN", "DYLD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    return tmp_path


def test_the_mac_gets_the_mac_elmer(mac, monkeypatch):
    p = S.pin("elmer")
    assert (p.plat, "macos-arm64" in p.file) == ("macos-arm64", True)
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")          # an Intel Mac: no build, and it says so
    with pytest.raises(S.SolverError, match="no build for macos-x86_64"):
        S.pin("elmer")


def test_data_and_recovery_live_in_application_support(mac):
    support = os.path.join(str(mac), "Library", "Application Support", "ElmerStudio")
    assert os.path.normpath(S.data_dir()) == support
    assert os.path.normpath(recovery.root()) == os.path.join(support, "recovery")


@pytest.mark.parametrize("build_tree", [False, True])
def test_elmer_gets_its_libraries_through_dyld(mac, build_tree):
    home = mac / "elmer"
    (home / "lib").mkdir(parents=True)
    env = E.ElmerInstall(home=str(home), bin=str(home / "bin"), solver="ElmerSolver", build_tree=build_tree).env()
    first = env["DYLD_LIBRARY_PATH"].split(os.pathsep)[0]
    assert first == (os.path.join(str(home), "fem", "src") if build_tree else str(home / "lib"))
    assert "LD_LIBRARY_PATH" not in env


def test_elmer_is_looked_for_where_a_mac_keeps_it(mac, monkeypatch):
    asked = []
    monkeypatch.setattr(E.shutil, "which", lambda name: None)
    monkeypatch.setattr(E.glob, "glob", lambda pattern: asked.append(pattern) or [])
    E._candidate_homes()
    assert "/Applications/Elmer*" in asked and "/opt/homebrew/opt/elmer" in asked
    assert not [p for p in asked if "Program Files" in p]


def test_homebrews_mpiexec_is_found_without_a_path(mac, monkeypatch):
    brew = "/opt/homebrew/bin/mpiexec" + EXE
    monkeypatch.setattr(E.shutil, "which", lambda name: None)
    monkeypatch.setattr(E.os.path, "isfile", lambda p: str(p).replace("\\", "/") == brew)
    assert E.find_mpiexec().replace("\\", "/") == brew


def test_opencourant_uses_the_mac_binaries(mac, tmp_path):
    for name in ("engine_linux64_gf", "engine_win64.exe", "engine_macosx64_gf"):
        (tmp_path / name).write_text("x")
    assert os.path.basename(opencourant._tool(str(tmp_path), "engine")) == "engine_macosx64_gf"
