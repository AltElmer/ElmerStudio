"""Locate an OpenFOAM installation and build the command lines that run its utilities in a case folder.

Any distribution will do: OpenCFD's (openfoam.com), the Foundation's (openfoam.org) or foam-extend.  Which one it is, and
its version, are read from etc/bashrc (dialect.py knows what differs between them).  OpenFOAM's binaries resolve only after
that file is sourced.  Three ways to get there:

* ``msys``: the OpenCFD Windows (MinGW) tree.  ``etc/bashrc`` must be sourced inside the tree's OWN bundled msys64 bash,
  with HOME=/home/ofuser and MSYSTEM=MSYS, and case paths translated by that bash's cygpath;
* ``linux``: a Linux install (/usr/lib/openfoam/openfoamNNNN, /opt/openfoamN, ~/OpenFOAM/OpenFOAM-N, foam-extend-N.N);
* ``wsl``: a Linux install inside WSL, driven from Windows through wsl.exe (case paths through wslpath).

Discovery order: explicit setting -> OPENFOAM_ROOT -> WM_PROJECT_DIR -> common install locations -> (Windows) WSL; the
newest version first within a location.  OPENFOAM_ROOT may name a Windows tree, a Linux project directory, or
``wsl:/usr/lib/openfoam/openfoam2606``.
"""
from __future__ import annotations

import glob
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .dialect import DEV, FoamDialect, dialect_for, identify

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _kill_linux_session(session: int):
    """Open MPI ranks can have separate process groups within the launcher's session."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            if os.getsid(pid) != session:
                continue
            # A pidfd prevents signalling a recycled PID between validation and delivery.
            fd = os.pidfd_open(pid)
            try:
                if os.getsid(pid) == session:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
        except OSError:
            continue


@dataclass
class FoamInstall:
    root: str                 # msys: the tree holding msys64; linux/wsl: the OpenFOAM project directory
    bash: str                 # msys/linux: bash; wsl: wsl.exe
    bashrc: str               # as the bash sees it
    kind: str                 # msys | linux | wsl
    version: str = ""
    family: str = ""          # OpenCFD | Foundation | foam-extend; "" = from the version

    @property
    def dialect(self) -> FoamDialect:
        return dialect_for(self.family or identify(self.version)[0], self.version)

    def env(self) -> dict:
        env = dict(os.environ)
        if self.kind == "msys":
            env.update({"MSYSTEM": "MSYS", "HOME": "/home/ofuser", "CHERE_INVOKING": "1"})
        for k in ("WM_PROJECT_DIR", "FOAM_APPBIN", "FOAM_LIBBIN"):   # a sourced environment of another install
            env.pop(k, None)
        return env

    def posix_path(self, path: str) -> str:
        path = os.path.abspath(path)
        if self.kind == "linux":
            return path
        if self.kind == "msys":
            q = path.replace("'", "'\\''")
            argv = [self.bash, "-lc", f"cygpath -u '{q}'"]
        else:
            argv = [self.bash, "-e", "wslpath", "-u", path]
        r = subprocess.run(argv, capture_output=True, text=True, env=self.env(), timeout=60, creationflags=_NOWIN)
        out = r.stdout.strip()
        if r.returncode != 0 or not out:
            raise RuntimeError(f"Could not translate the case path {path} for OpenFOAM: {r.stderr.strip()}")
        return out

    def argv(self, command: str, case: str) -> list[str]:
        """bash -lc "source etc/bashrc; cd <case>; exec <command>": the exit code is the command's, and the
        command's process id goes to .foam_pid so that Stop can kill it inside WSL."""
        c = self.posix_path(case).replace("'", "'\\''")
        # foam-extend's bashrc looks for itself in ~/foam unless told where it is
        where = f"export FOAM_INST_DIR='{posixpath.dirname(posixpath.dirname(posixpath.dirname(self.bashrc)))}'; " \
            if self.dialect.extend else ""
        inner = f"{where}source '{self.bashrc}' >/dev/null 2>&1; cd '{c}' || exit 97; echo $$ > .foam_pid; exec {command}"
        if self.kind == "wsl":
            return [self.bash, "-e", "bash", "-lc", inner]
        return [self.bash, "-lc", inner]

    def popen_kwargs(self) -> dict:
        if os.name == "nt":
            return {"creationflags": _NOWIN}
        return {"start_new_session": True}

    def kill(self, proc: subprocess.Popen, case: str):
        """Stop the running utility and everything it started."""
        if self.kind == "wsl":
            try:
                with open(os.path.join(case, ".foam_pid")) as f:
                    pid = int(f.read().strip())
                subprocess.run([self.bash, "-e", "kill", "-9", str(pid)], capture_output=True, timeout=30,
                               creationflags=_NOWIN)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, creationflags=_NOWIN)
        else:
            try:
                # Stop the launcher first so it cannot create more ranks during cleanup.
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        if sys.platform.startswith("linux") and hasattr(os, "pidfd_open") and Path("/proc").is_dir():
            _kill_linux_session(proc.pid)
        try:
            proc.kill()
        except OSError:
            pass

    def describe(self) -> str:
        where = {"msys": "Windows (bundled msys64)", "linux": "Linux", "wsl": "WSL"}[self.kind]
        return f"{self.dialect.name}, {where}, at {self.root}"


def _windows_tree(root: str) -> FoamInstall | None:
    bash = os.path.join(root, "msys64", "usr", "bin", "bash.exe")
    if not os.path.isfile(bash) or os.path.getsize(bash) == 0:      # a 0-byte cloud placeholder is no install
        return None
    rcs = sorted(glob.glob(os.path.join(root, "msys64", "home", "ofuser", "OpenFOAM", "OpenFOAM-v*", "etc", "bashrc")),
                 reverse=True)
    if not rcs:
        return None
    proj = os.path.basename(os.path.dirname(os.path.dirname(rcs[0])))
    return FoamInstall(root, bash, f"/home/ofuser/OpenFOAM/{proj}/etc/bashrc", "msys", proj.replace("OpenFOAM-", ""),
                       "OpenCFD")


def _linux_tree(root: str) -> FoamInstall | None:
    rc = os.path.join(root, "etc", "bashrc")
    bash = shutil.which("bash") or "/bin/bash"
    if not os.path.isfile(rc) or not os.path.isfile(bash):
        return None
    family, version = identify(root, _read(rc), _read(os.path.join(root, "META-INFO", "api-info")))
    return FoamInstall(root, bash, rc, "linux", version, family)


def _read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def _newest_first(installs: list[FoamInstall]) -> list[FoamInstall]:
    """Releases before development versions; within them the newest first.  The family orders versions that cannot be
    compared: OpenCFD's year and month against the Foundation's counter."""
    families = ("foam-extend", "Foundation", "OpenCFD")
    return sorted(installs, key=lambda i: (i.dialect.note() is None, i.dialect.version != DEV,
                                           families.index(i.dialect.family), i.dialect.version), reverse=True)


# where Linux packages and source builds put the project folder (~ is the home folder)
_PLACES = ("/usr/lib/openfoam/openfoam*", "/opt/openfoam*", "/opt/OpenFOAM/OpenFOAM-*", "/opt/OpenFOAM*/OpenFOAM-*",
           "~/OpenFOAM/OpenFOAM-*", "/usr/lib/foam/foam-extend-*", "/opt/foam/foam-extend-*", "/opt/foam-extend-*",
           "/usr/local/foam/foam-extend-*", "~/foam/foam-extend-*")
_WSL: dict = {}


def _wsl_trees(root: str | None = None) -> list[FoamInstall]:
    """The OpenFOAMs inside the default WSL distribution, newest first (looked up once per process)."""
    wsl = shutil.which("wsl") if os.name == "nt" else None
    if not wsl:
        return []
    key = root or ""
    if key not in _WSL:
        places = [f"'{root}'"] if root else _PLACES
        probe = ("for d in " + " ".join(places) + "; do [ -f \"$d/etc/bashrc\" ] || continue; echo \"@@ $d\"; "
                 "grep -E '^ *export WM_(PROJECT|FORK|PROJECT_VERSION)=' \"$d/etc/bashrc\"; "
                 "cat \"$d/META-INFO/api-info\"; done 2>/dev/null")
        try:
            r = subprocess.run([wsl, "-e", "bash", "-lc", probe], capture_output=True, text=True, timeout=60,
                               creationflags=_NOWIN)
            text = r.stdout
        except (OSError, subprocess.SubprocessError):
            text = ""
        found = []
        for part in text.split("@@ ")[1:]:
            proj, _, info = part.partition("\n")
            proj = proj.strip()
            family, version = identify(proj, info, info)
            found.append(FoamInstall(proj, wsl, proj + "/etc/bashrc", "wsl", version, family))
        _WSL[key] = _newest_first(found)
    return _WSL[key]


def _candidates() -> list[str]:
    home = os.path.expanduser("~")
    if os.name == "nt":
        pats = [os.path.join(r, "OpenFOAM*", "v*") for r in ("C:\\", home, os.path.join(home, "Apps"))]
        pats += [os.path.join(r, "OpenFOAM*") for r in ("C:\\", home, os.path.join(home, "Apps"),
                                                         os.environ.get("ProgramFiles", r"C:\Program Files"))]
    else:
        pats = [os.path.expanduser(p) for p in _PLACES]
    return [d for p in pats for d in sorted(glob.glob(p), reverse=True)]


def _tree(root: str) -> FoamInstall | None:
    if root.lower().startswith("wsl"):
        return next(iter(_wsl_trees(root.split(":", 1)[1] if ":" in root else None)), None)
    if not os.path.isdir(root):
        return None
    return _windows_tree(root) if os.name == "nt" else _linux_tree(root)


def installed(preferred: str | None = None) -> list[FoamInstall]:
    """Every OpenFOAM on this machine: the one asked for first, then the newest of the tested versions."""
    asked = [t for r in (preferred, os.environ.get("OPENFOAM_ROOT"), os.environ.get("WM_PROJECT_DIR")) if r and (t := _tree(r))]
    found = _newest_first([t for r in _candidates() if (t := _tree(r))]) + _wsl_trees()
    out, seen = [], set()
    for t in asked + found:
        key = (t.kind, os.path.realpath(t.root) if t.kind != "wsl" else t.root)
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def spec(inst: FoamInstall) -> str:
    """What OPENFOAM_ROOT and the Preferences call this installation."""
    return f"wsl:{inst.root}" if inst.kind == "wsl" else inst.root


def find_openfoam(preferred: str | None = None) -> FoamInstall | None:
    for root in (preferred, os.environ.get("OPENFOAM_ROOT"), os.environ.get("WM_PROJECT_DIR")):
        if root and (t := _tree(root)):
            return t                                        # without asking WSL, which takes seconds to start
    return next(iter(installed()), None)
