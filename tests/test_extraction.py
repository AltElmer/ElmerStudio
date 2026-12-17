"""Leftover unpacked one-file copies: a start deletes those of ended Elmer Studio runs and nothing else."""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from elmerstudio.core import extraction as X


def _bundle(base, name, owner=None, ours=True, age_s=3600):
    d = base / name
    (d / "elmerstudio").mkdir(parents=True) if ours else d.mkdir(parents=True)
    (d / "python312.dll").write_bytes(b"x" * 1000)
    if owner is not None:
        (d / X.OWNER).write_text(json.dumps(owner))
    t = time.time() - age_s
    os.utime(d, (t, t))
    return d


def _dead_owner():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return {"pid": p.pid, "started": 1.0}


def test_an_ended_runs_folder_is_deleted_and_a_running_ones_kept(tmp_path):
    dead = _bundle(tmp_path, "_MEI1001", owner=_dead_owner())
    alive = _bundle(tmp_path, "_MEI1002", owner={"pid": os.getpid(), "started": X._start_time(os.getpid())})
    n, freed = X.purge(str(tmp_path))
    assert n == 1 and freed >= 1000
    assert not dead.exists()
    assert alive.exists()                       # the control: its owner still runs


def test_own_folder_and_other_programs_folders_are_never_touched(tmp_path):
    own = _bundle(tmp_path, "_MEI2001", owner=_dead_owner())
    other = _bundle(tmp_path, "_MEI2002", ours=False)          # another one-file program's copy
    plain = tmp_path / "elmerstudio-work"
    (plain / "elmerstudio").mkdir(parents=True)
    assert X.stale(str(tmp_path), own=str(own)) == []
    assert own.exists() and other.exists() and plain.exists()


@pytest.mark.skip_budget_exempt   # Windows-only behaviour: skipping elsewhere is expected
@pytest.mark.skipif(sys.platform != "win32", reason="unmarked folders are only taken on Windows")
def test_an_unmarked_older_build_folder_is_taken_only_when_quiet(tmp_path):
    old = _bundle(tmp_path, "_MEI3001", age_s=3600)
    fresh = _bundle(tmp_path, "_MEI3002", age_s=5)             # could be unpacking right now
    assert X.stale(str(tmp_path)) == [str(old)]
    X.purge(str(tmp_path))
    assert not old.exists() and fresh.exists()


@pytest.mark.skip_budget_exempt   # Windows-only behaviour: skipping elsewhere is expected
@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses to rename a folder with an open file")
def test_a_folder_in_use_is_never_deleted(tmp_path):
    busy = _bundle(tmp_path, "_MEI4001", owner=_dead_owner())  # its owner looks ended, but a file is open
    with open(busy / "python312.dll", "rb"):
        assert X.purge(str(tmp_path)) == (0, 0)
        assert (busy / "python312.dll").exists()
    assert X.purge(str(tmp_path))[0] == 1                       # once closed, it goes
    assert not busy.exists()


@pytest.mark.skip_budget_exempt   # Windows-only behaviour: skipping elsewhere is expected
@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loading")
def test_a_folder_a_running_program_loaded_code_from_is_never_deleted(tmp_path):
    """The real case: a DLL loaded from the folder (as a running Elmer Studio loads python3*.dll). Windows still lets
    the folder be renamed, so only the write probe tells that it is in use."""
    import ctypes
    import glob
    busy = _bundle(tmp_path, "_MEI6001", owner=_dead_owner())
    src = (glob.glob(os.path.join(os.path.dirname(sys.executable), "python3.dll"))
           + glob.glob(os.path.join(sys.base_prefix, "python3.dll")))[0]
    dll = busy / "python3.dll"
    shutil.copyfile(src, dll)
    h = ctypes.WinDLL(str(dll))
    try:
        assert X.in_use(str(busy))
        assert X.purge(str(tmp_path)) == (0, 0)
        assert (busy / "python312.dll").exists() and busy.exists()
    finally:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(h._handle))
    assert not X.in_use(str(busy))                               # the control: unloaded, it goes
    assert X.purge(str(tmp_path))[0] == 1 and not busy.exists()


def test_an_interrupted_deletion_is_finished(tmp_path):
    half = tmp_path / ("_MEI5001" + X.PURGING)
    (half / "PySide6").mkdir(parents=True)
    assert X.purge(str(tmp_path))[0] == 1
    assert not half.exists()


def test_claim_names_this_process(tmp_path):
    X.claim(str(tmp_path))
    owner = json.loads((tmp_path / X.OWNER).read_text())
    assert owner["pid"] == os.getpid()
    assert X._owner_running(owner)


def test_a_source_checkout_does_nothing():
    assert X.clean_up_in_background() is None                  # not frozen: no unpacked copy to claim


def test_onedir_install_and_generic_deleting_directory_are_ignored(tmp_path, monkeypatch):
    own = tmp_path / "_internal"
    own.mkdir()
    unrelated = _bundle(tmp_path, "_MEIother.deleting", ours=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(own), raising=False)
    assert X.clean_up_in_background() is None
    assert not (own / X.OWNER).exists()
    assert X.stale(str(tmp_path)) == []
    assert unrelated.exists()
