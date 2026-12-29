"""Elmer Studio's own solvers: pinned versions, verified by SHA-256, installed into Elmer Studio's data folder.

Nothing has to be installed beside Elmer Studio.  Every solver package is pinned below by version, download URL,
size and SHA-256 for each platform.  ``ensure()`` returns the folder of an installed package and installs it when
it is missing, from

1. the copy of the archive bundled inside the release executable (``solvers/`` in the frozen data folder), or
2. the pinned download URL,

after checking the archive's size and SHA-256.  It unpacks into ``<data>/solvers/<package>/<version>-<platform>``
through a temporary folder renamed into place, so an interrupted install never looks installed.  A
``.installed.json`` marker records the archive digest; a different digest (a new pin) installs next to the old one.

The data folder is ``%LOCALAPPDATA%\\ElmerStudio`` (Windows), ``~/Library/Application Support/ElmerStudio``
(macOS) or ``$XDG_DATA_HOME/ElmerStudio`` (Linux); ``ELMERSTUDIO_DATA`` overrides it.

Command line:  python -m elmerstudio.core.solvers [list | install <package> | path <package>]
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass

# --------------------------------------------------------------------------- the pins
# Elmer FEM 26.2.1: the unmodified upstream release (ElmerCSC/elmerfem tag release-26.2.1, commit a19504ac), built
# by AltElmer/elmer-portable into archives that carry every shared library beyond the operating system, plus Elmer
# Studio's own module ElementAssembly (elmerstudio/elmer_modules).  Before the release was published the archives
# solved Elmer's ComponentResistance test and gave the module's exact answers on clean runners (Ubuntu 22.04/24.04
# x64 and arm64, Windows x64 and Windows on ARM) and on QEMU's baseline x86-64 CPU.  The macOS archive is compiled on
# Linux for macOS 11 and newer, and each of its files is checked there.  It also solved both on macOS 15.
# All builds are serial.  Digests: the release's asset digests and SHA256SUMS.  Windows on ARM runs the x64 build
# under the operating system's x64 emulation.
# Intel Macs: fill in the next three once AltElmer/elmer-portable has published a release with the macos-x86_64 archive
# (that release's tag, and the archive's size in bytes and SHA-256).  While they are empty there is no Intel macOS
# package: packaging/macos/package.py --arch x86_64 stops.
_INTEL_MAC_TAG = ""
_INTEL_MAC_SIZE = 0
_INTEL_MAC_SHA256 = ""
_ELMER_URL = "https://github.com/AltElmer/elmer-portable/releases/download/v26.2.1-3/"
PACKAGES: dict = {
    "elmer": {
        "title": "Elmer FEM",
        "version": "26.2.1",
        "build": "3",
        "license": "GPL-2.0-or-later (sources: https://github.com/ElmerCSC/elmerfem/tree/release-26.2.1)",
        "platforms": {
            "windows-x64": {"file": "elmerfem-26.2.1-windows-x86_64.tar.gz", "size": 45484040,
                            "sha256": "e3e0a534d6e41fc59aaf4d0a95afecd25fd7dbd2be9d28a91edf5cd79e705f7e"},
            "windows-arm64": {"file": "elmerfem-26.2.1-windows-x86_64.tar.gz", "size": 45484040,
                              "sha256": "e3e0a534d6e41fc59aaf4d0a95afecd25fd7dbd2be9d28a91edf5cd79e705f7e"},
            "linux-x86_64": {"file": "elmerfem-26.2.1-linux-x86_64.tar.gz", "size": 39335454, "min_glibc": "2.35",
                             "sha256": "d17a47564071a2a383182f22623e0fabd61c1c9673d9555e49dd0268a13f363a"},
            "linux-aarch64": {"file": "elmerfem-26.2.1-linux-arm64.tar.gz", "size": 33508317, "min_glibc": "2.35",
                              "sha256": "0a3825d3209c4fc3e9621444274127a70c6adc63a4c99f29c49fe249ebe935c0"},
            "macos-arm64": {"file": "elmerfem-26.2.1-macos-arm64.tar.gz", "size": 30791884,
                            "sha256": "dfa0cb12ea58c929962b1150f11f18c0f0532616e9518f8ebe53a7dda4982676"},
        },
        "url": _ELMER_URL,
        "check": ["bin/ElmerSolver.exe", "bin/ElmerSolver"],     # one of these must exist after unpacking
    },
}
if _INTEL_MAC_SHA256:
    PACKAGES["elmer"]["platforms"]["macos-x86_64"] = {
        "file": "elmerfem-26.2.1-macos-x86_64.tar.gz", "size": _INTEL_MAC_SIZE, "sha256": _INTEL_MAC_SHA256,
        "url": f"https://github.com/AltElmer/elmer-portable/releases/download/{_INTEL_MAC_TAG}/"}

MARKER = ".installed.json"
CHUNK = 1 << 20


class SolverError(RuntimeError):
    """A package cannot be installed here; the message says why in words a user can act on."""


# --------------------------------------------------------------------------- platform and folders
def platform_key() -> str:
    """The platform key of this machine, the same names as the release files: windows-x64, linux-x86_64, ..."""
    m = platform.machine().lower()
    if sys.platform == "win32":
        # a 32-bit Python on 64-bit Windows reports x86; PROCESSOR_ARCHITEW6432 names the machine
        m = (os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get("PROCESSOR_ARCHITECTURE") or m).lower()
        return "windows-" + ("arm64" if m in ("arm64", "aarch64") else "x64")
    if sys.platform == "darwin":
        return "macos-" + ("arm64" if m in ("arm64", "aarch64") else "x86_64")
    return "linux-" + ("aarch64" if m in ("arm64", "aarch64") else "x86_64")


def data_dir() -> str:
    if os.environ.get("ELMERSTUDIO_DATA"):
        return os.environ["ELMERSTUDIO_DATA"]
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "ElmerStudio")


def bundle_dirs() -> list[str]:
    """Folders that may hold archives shipped with the application (the frozen data folder first)."""
    out = []
    if os.environ.get("ELMERSTUDIO_BUNDLE"):
        out.append(os.environ["ELMERSTUDIO_BUNDLE"])
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        out.append(os.path.join(meipass, "solvers"))
    if getattr(sys, "frozen", False):
        out.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "solvers"))
    return out


@dataclass
class Pin:
    name: str
    version: str
    build: str
    plat: str
    file: str
    url: str
    size: int
    sha256: str
    check: list
    min_glibc: str = ""

    @property
    def label(self) -> str:
        return f"{PACKAGES[self.name]['title']} {self.version}"

    def home(self) -> str:
        return os.path.join(data_dir(), "solvers", self.name, f"{self.version}-{self.build}-{self.plat}")


def pin(name: str, plat: str | None = None) -> Pin:
    if name not in PACKAGES:
        raise SolverError(f"unknown solver package {name!r}")
    pkg = PACKAGES[name]
    plat = plat or platform_key()
    p = pkg["platforms"].get(plat)
    if p is None:
        raise SolverError(f"{pkg['title']} {pkg['version']} has no build for {plat}")
    return Pin(name, pkg["version"], pkg.get("build", ""), plat, p["file"], p.get("url", pkg["url"]) + p["file"], int(p["size"]),
               p["sha256"].lower(), list(pkg.get("check", [])), p.get("min_glibc", ""))


# --------------------------------------------------------------------------- checks
def glibc_version() -> str:
    try:
        name = os.confstr("CS_GNU_LIBC_VERSION") or ""       # "glibc 2.35"
    except (AttributeError, ValueError, OSError):
        return ""
    m = re.search(r"(\d+\.\d+)", name)
    return m.group(1) if m else ""


def _ver(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def offline() -> bool:
    """ELMERSTUDIO_OFFLINE=1: never download a solver (locked-down machines; the test suite)."""
    return os.environ.get("ELMERSTUDIO_OFFLINE", "").strip().lower() not in ("", "0", "false", "no")


def obtainable(p: Pin) -> str | None:
    """Why the pinned package can be neither used nor installed here (None: it is installed or can be)."""
    why = unsupported(p)
    if why:
        return why
    if offline() and not installed(p) and not bundled_archive(p):
        return f"{p.label} is not installed and downloads are off (ELMERSTUDIO_OFFLINE)"
    return None


def unsupported(p: Pin) -> str | None:
    """Why the pinned build cannot run on this machine (None: it can)."""
    if p.min_glibc and sys.platform.startswith("linux"):
        have = glibc_version()
        if have and _ver(have) < _ver(p.min_glibc):
            return f"{p.label} for Linux needs glibc {p.min_glibc} or newer; this system has glibc {have}"
    return None


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(p: Pin, path: str):
    size = os.path.getsize(path)
    if size != p.size:
        raise SolverError(f"{p.file}: {size} bytes, the pinned {p.label} archive has {p.size}")
    got = sha256_of(path)
    if got != p.sha256:
        raise SolverError(f"{p.file}: SHA-256 {got} does not match the pinned {p.sha256}")


def installed(p: Pin) -> str | None:
    """The package's root folder (where bin/ is) when this pin is installed completely, else None."""
    home = p.home()
    try:
        with open(os.path.join(home, MARKER), encoding="utf-8") as f:
            mark = json.load(f)
    except (OSError, ValueError):
        return None
    if mark.get("sha256") != p.sha256:
        return None
    root = os.path.join(home, mark.get("root", ""))
    if not any(os.path.isfile(os.path.join(root, c)) for c in p.check):
        return None
    return root


# --------------------------------------------------------------------------- obtaining the archive
def bundled_archive(p: Pin) -> str | None:
    for d in bundle_dirs():
        f = os.path.join(d, p.file)
        if os.path.isfile(f) and os.path.getsize(f) == p.size:
            return f
    return None


def download(p: Pin, dest: str, progress=None):
    """Download the pinned archive to *dest*, checking its size and SHA-256; progress(done, total)."""
    part = dest + ".part"
    req = urllib.request.Request(p.url, headers={"User-Agent": "ElmerStudio"})
    h = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if done > p.size:
                    raise SolverError(f"{p.url} is larger than the pinned {p.size} bytes")
                if progress:
                    progress(done, p.size)
    except SolverError:
        _rm(part)
        raise
    except OSError as e:
        _rm(part)
        raise SolverError(f"could not download {p.label} from {p.url}: {e}") from e
    if done != p.size or h.hexdigest() != p.sha256:
        _rm(part)
        raise SolverError(f"the download of {p.url} does not match the pin ({done} bytes, SHA-256 {h.hexdigest()})")
    os.replace(part, dest)


# --------------------------------------------------------------------------- unpacking
def _rm(path: str):
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.lexists(path):
            os.remove(path)
    except OSError:
        pass


def _extract(archive: str, dest: str):
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                t = os.path.realpath(os.path.join(dest, m))
                if not t.startswith(os.path.realpath(dest) + os.sep) and t != os.path.realpath(dest):
                    raise SolverError(f"{archive}: member {m!r} would land outside the install folder")
            z.extractall(dest)
        return
    with tarfile.open(archive, "r:*") as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, filter="data")       # refuses absolute paths, '..' and links leaving the folder
        else:                                        # Python < 3.12 without the backported filter
            root = os.path.realpath(dest)
            for m in t.getmembers():
                target = os.path.realpath(os.path.join(dest, m.name))
                if not (target == root or target.startswith(root + os.sep)) or m.isdev():
                    raise SolverError(f"{archive}: member {m.name!r} is not allowed in a solver archive")
            t.extractall(dest)


def _root_of(tmp: str) -> str:
    """The archive's top folder when it has exactly one (elmerfem-windows-x86_64/...), else ''."""
    entries = [e for e in os.listdir(tmp) if not e.startswith(".")]
    if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])):
        return entries[0]
    return ""


class _Lock:
    """An install lock (a second Elmer Studio waits for the first one's install instead of racing it)."""

    def __init__(self, path: str, wait=600):
        self.path, self.wait, self.fd = path, wait, None

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.path) > self.wait:   # left behind by a killed install
                        os.remove(self.path)
                        continue
                except OSError:
                    continue
                if time.time() - t0 > self.wait:
                    raise SolverError(f"another install holds {self.path}")
                time.sleep(0.5)

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        _rm(self.path)


def install(name: str, progress=None, allow_download=True, plat: str | None = None) -> str:
    """Install the pinned package (when needed) and return its root folder.  Raises SolverError."""
    p = pin(name, plat)
    why = unsupported(p)
    if why:
        raise SolverError(why)
    root = installed(p)
    if root:
        return root
    allow_download = allow_download and not offline()
    if not allow_download and not bundled_archive(p):
        raise SolverError(f"{p.label} is not installed and this build carries no copy of it")
    home = p.home()
    parent = os.path.dirname(home)
    os.makedirs(parent, exist_ok=True)
    with _Lock(home + ".lock"):
        root = installed(p)                          # installed by another process while this one waited
        if root:
            return root
        tmp = tempfile.mkdtemp(prefix=".install-", dir=parent)
        try:
            src = bundled_archive(p)
            origin = "bundled" if src else "download"
            if src:
                _verify(p, src)
            elif allow_download:
                src = os.path.join(tmp, p.file)
                download(p, src, progress)
            else:
                raise SolverError(f"{p.label} is not installed and this build carries no copy of it")
            unpack = os.path.join(tmp, "unpack")
            os.makedirs(unpack)
            _extract(src, unpack)
            top = _root_of(unpack)
            if not any(os.path.isfile(os.path.join(unpack, top, c)) for c in p.check):
                raise SolverError(f"{p.file} unpacked without {' or '.join(p.check)}")
            with open(os.path.join(unpack, MARKER), "w", encoding="utf-8") as f:
                json.dump({"package": p.name, "version": p.version, "build": p.build, "platform": p.plat,
                           "file": p.file, "url": p.url, "sha256": p.sha256, "root": top,
                           "source": origin,
                           "installed": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
            _rm(home)                                # an incomplete earlier install of the same pin
            os.replace(unpack, home)
        finally:
            _rm(tmp)
    root = installed(p)
    if not root:
        raise SolverError(f"{p.label} was unpacked into {home} but does not check out")
    return root


def ensure(name: str, progress=None, allow_download=False) -> tuple[str | None, str | None]:
    """(root folder, None) when the package is or can be made available, else (None, reason).  Without
    allow_download only an installed copy or the copy bundled with the application are used."""
    try:
        return install(name, progress=progress, allow_download=allow_download), None
    except SolverError as e:
        return None, str(e)
    except OSError as e:
        return None, f"could not install {name}: {e}"


def status(name: str) -> dict:
    p = pin(name)
    return {"package": name, "version": p.version, "build": p.build, "platform": p.plat, "file": p.file,
            "url": p.url, "sha256": p.sha256, "installed": installed(p), "bundled": bundled_archive(p),
            "unsupported": unsupported(p), "home": p.home()}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m elmerstudio.core.solvers", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    i = sub.add_parser("install")
    i.add_argument("package")
    i.add_argument("--platform")
    f = sub.add_parser("fetch", help="download a pinned archive into a folder (for bundling into a build)")
    f.add_argument("package")
    f.add_argument("dest")
    f.add_argument("--platform")
    pa = sub.add_parser("path")
    pa.add_argument("package")
    a = ap.parse_args(argv)
    if a.cmd in (None, "list"):
        print(json.dumps([status(n) for n in PACKAGES], indent=1))
    elif a.cmd == "install":
        def prog(done, total):
            print(f"\r{done / 2**20:7.1f} / {total / 2**20:.1f} MiB", end="", file=sys.stderr, flush=True)
        print(install(a.package, progress=prog, plat=a.platform))
    elif a.cmd == "fetch":
        p = pin(a.package, a.platform)
        os.makedirs(a.dest, exist_ok=True)
        dest = os.path.join(a.dest, p.file)
        if not (os.path.isfile(dest) and os.path.getsize(dest) == p.size and sha256_of(dest) == p.sha256):
            download(p, dest)
        print(dest)
    elif a.cmd == "path":
        r = installed(pin(a.package))
        print(r or "")
        return 0 if r else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
