"""Leftover unpacked copies of the one-file Elmer Studio, removed at start.

The one-file executable (Windows, macOS) unpacks itself, about 0.6 GB with its solvers, into a new ``_MEI*``
folder in the temporary folder at every start. Its launcher process deletes that folder when the app exits. When
the app is ended by force (NovoSurface OS ending its job, Task Manager, a power loss), the launcher dies with it and
the folder stays: one PC collected 84 of them (11.9 GB) in four weeks. So every start marks its own folder (an owner
file with its process id and start time) and deletes the folders that earlier Elmer Studio runs left behind.

A folder is deleted only when all of these hold:
- it is Elmer Studio's: it holds the owner file or, for builds made before the owner file, the ``elmerstudio`` data
  folder;
- its run has ended: the owner process (same pid and start time) no longer runs. A folder without an owner file
  (Windows only) must also be untouched for 10 minutes, so an extraction in progress is never taken;
- no program runs code from it: Windows refuses to open a loaded DLL, .pyd or exe for writing, so any such file in
  the folder that cannot be opened that way means it is in use. (A loaded DLL does not stop the folder from being
  renamed, so the rename is no test.)
- Windows lets it be renamed: a file someone has open blocks that. It is then deleted under the new name, and a
  deletion that was interrupted is finished next time.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time

OWNER = ".elmerstudio-owner.json"
PURGING = ".elmerstudio-deleting"
_MEI = re.compile(r"^_MEI\w+$")
QUIET_S = 600                            # an unmarked folder untouched this long is not being unpacked


def _start_time(pid: int) -> float | None:
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001 - no such process, or no access
        return None


def claim(bundle_dir: str) -> None:
    """Mark *bundle_dir* (this run's unpacked copy) as Elmer Studio's, owned by this process."""
    pid = os.getpid()
    with open(os.path.join(bundle_dir, OWNER), "w", encoding="utf-8") as f:
        json.dump({"pid": pid, "started": _start_time(pid) or 0.0}, f)


def _owner(d: str) -> dict | None:
    try:
        with open(os.path.join(d, OWNER), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _owner_running(owner: dict) -> bool:
    pid = int(owner.get("pid", -1))
    if pid == os.getpid():
        return True
    started = _start_time(pid)
    # a different process may have reused the pid: compare its start time
    return started is not None and abs(started - float(owner.get("started", 0))) < 2.0


def _ended_run(d: str, now: float) -> bool:
    """*d* is an unpacked Elmer Studio whose run has ended (see the module docstring)."""
    owner = _owner(d)
    if owner is not None:
        return not _owner_running(owner)
    if sys.platform != "win32" or not os.path.isdir(os.path.join(d, "elmerstudio")):
        return False            # not ours, or no way to tell that it is not in use
    try:
        return now - os.path.getmtime(d) > QUIET_S
    except OSError:
        return False


def stale(base: str, own: str | None = None, now: float | None = None) -> list[str]:
    """Folders in *base* that earlier, ended Elmer Studio runs left behind (never *own*)."""
    now = time.time() if now is None else now
    own_n = os.path.normcase(os.path.abspath(own)) if own else None
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for name in names:
        d = os.path.join(base, name)
        if os.path.islink(d) or not os.path.isdir(d) or os.path.normcase(os.path.abspath(d)) == own_n:
            continue
        if name.endswith(PURGING) and _MEI.fullmatch(name.removesuffix(PURGING)):
            out.append(d)                                   # an interrupted deletion
        elif _MEI.match(name) and _ended_run(d, now):
            out.append(d)
    return out


CODE = (".dll", ".pyd", ".exe", ".so", ".dylib")


def in_use(d: str) -> bool:
    """A program runs code from *d*: one of its DLL, .pyd or exe files is loaded (it cannot be opened for writing)."""
    try:
        names = os.listdir(d)
    except OSError:
        return False
    for name in names:
        if not name.lower().endswith(CODE):
            continue
        try:
            with open(os.path.join(d, name), "r+b"):
                pass
        except PermissionError:
            return True
        except OSError:
            pass
    return False


def purge(base: str, own: str | None = None, now: float | None = None) -> tuple[int, int]:
    """Delete what :func:`stale` finds. Returns (folders deleted, bytes freed)."""
    count = freed = 0
    for d in stale(base, own, now):
        target = d
        if sys.platform == "win32" and in_use(d):
            continue
        if not d.endswith(PURGING):
            target = d + PURGING
            try:
                os.rename(d, target)       # refused while any file in it is open
            except OSError:
                continue
        size = 0
        for root, _dirs, files in os.walk(target):
            for f in files:
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        shutil.rmtree(target, ignore_errors=True)
        if not os.path.exists(target):
            count += 1
            freed += size
    return count, freed


def clean_up_in_background() -> threading.Thread | None:
    """In a one-file build: claim this run's folder and delete earlier runs' leftovers without delaying the start."""
    own = getattr(sys, "_MEIPASS", None)
    if (not getattr(sys, "frozen", False) or not own or not os.path.isdir(own)
            or not _MEI.fullmatch(os.path.basename(os.path.normpath(own)))):
        return None
    try:
        claim(own)
    except OSError:
        pass
    base = os.path.dirname(os.path.abspath(own))

    def run():
        try:
            n, freed = purge(base, own)
            if n:
                print(f"Removed {n} leftover unpacked Elmer Studio folder(s), {freed / 1e9:.1f} GB, from {base}",
                      flush=True)
        except Exception as exc:  # noqa: BLE001 - housekeeping must never stop the app
            print(f"Could not remove leftover unpacked folders: {exc}", flush=True)

    t = threading.Thread(target=run, name="extraction-cleanup", daemon=True)
    t.start()
    return t
