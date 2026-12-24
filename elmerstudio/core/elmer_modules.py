"""Elmer Studio's own solver modules for Elmer (elmerstudio/elmer_modules/*.F90): find the library, or compile it.

A module belongs to one Elmer: it is compiled against that Elmer's module files, with the same C runtime.  It is looked for in
Elmer's own module folder first (AltElmer/elmer-portable ships it from v26.2.1-2 on, with its source), then among the ones
compiled before (in Elmer Studio's data folder), and otherwise compiled with gfortran.  A shipped module made from another
version of the source is used only if there is no compiler and it reads the same files.  Copy a changed source to
elmer-portable's modules/ and change its Magic number whenever the layout of the files changes.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys

from .elmer import ElmerInstall, fortran_compiler, module_dir
from .solvers import data_dir

SOURCES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "elmer_modules")
SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
FLAGS = ["-fopenmp", "-fallow-argument-mismatch", "-DCONTIG=", "-DUSE_ISO_C_BINDINGS", "-DUSE_ARPACK", "-O2", "-shared",
         *([] if os.name == "nt" else ["-fPIC"])]


class ModuleMissing(Exception):
    """This Elmer lacks the module, and it cannot be compiled here."""


def find(name: str, inst: ElmerInstall) -> str:
    """What to write in front of the procedure's name in a SIF: the module's name, or its path without the suffix."""
    own = module_dir(inst)
    src = os.path.join(SOURCES, name + ".F90")
    shipped = bool(own) and any(os.path.isfile(os.path.join(own, name + s)) for s in {SUFFIX, ".so"})
    theirs = os.path.join(inst.home, "share", "elmersolver", "src", name + ".F90")   # the source it was compiled from
    if shipped and (not os.path.isfile(theirs) or _text(theirs) == _text(src)):
        return name
    try:
        return _compiled(name, src, inst)
    except ModuleMissing:
        if shipped and _format(theirs) == _format(src):      # another version, but it reads the same files
            return name
        raise


def _text(path: str) -> str:
    with open(path, encoding="utf-8") as f:                  # line ends do not matter
        return f.read()


def _format(path: str) -> str:
    """The number that names the layout of a module's files."""
    m = re.search(r"\bMagic = (\d+)", _text(path))
    return m.group(1) if m else ""


def _compiled(name: str, src: str, inst: ElmerInstall) -> str:
    key = hashlib.sha256()
    with open(src, "rb") as f:
        key.update(f.read())
    st = os.stat(inst.solver)
    key.update(f"{inst.home}|{st.st_size}|{st.st_mtime_ns}|{FLAGS}".encode())
    folder = os.path.join(data_dir(), "elmer_modules", key.hexdigest()[:16])
    out = os.path.join(folder, name + SUFFIX)
    if not os.path.isfile(out):
        _compile(name, src, out, inst)
    return os.path.join(folder, name).replace("\\", "/")


def _runtime(path: str) -> str:
    """The C runtime a Windows library uses: modules that use another one corrupt Elmer's memory."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError:
        return ""
    return "ucrt" if b"api-ms-win-crt" in blob else "msvcrt" if b"msvcrt.dll" in blob else ""


def _compiler(inst: ElmerInstall) -> str | None:
    fc = fortran_compiler(inst)
    if os.name != "nt" or not fc:
        return fc
    root = os.path.dirname(os.path.dirname(os.environ.get("MSYS2_UCRT_BIN", r"C:\msys64\ucrt64\bin")))
    want = _runtime(os.path.join(inst.bin, "libelmersolver.dll"))
    if fc.endswith(".bat"):                               # the batch file calls a compiler that packages leave out
        fc = None
    for c in (fc, *(os.path.join(root, d, "bin", "gfortran.exe") for d in ("ucrt64", "mingw64"))):
        if c and os.path.isfile(c) and _runtime(c) == want:
            return c
    return None


def _compile(name: str, src: str, out: str, inst: ElmerInstall):
    about = f"This Elmer ({inst.home}) has no {name} module"
    include = next((d for d in (os.path.join(inst.home, "share", "elmersolver", "include"), os.path.join(inst.home, "fem", "src", "modules"),
                                os.path.join(inst.home, "fem", "src")) if os.path.isfile(os.path.join(d, "defutils.mod"))), None)
    fc = _compiler(inst)
    if not include:
        raise ModuleMissing(f"{about}, and it cannot be compiled: this Elmer comes without its Fortran module files (*.mod)")
    if not fc:
        raise ModuleMissing(f"{about}, and there is no gfortran to compile it with"
                            + (" that uses the same C runtime (MSYS2: pacman -S mingw-w64-ucrt-x86_64-gcc-fortran)" if os.name == "nt" else ""))
    folder = os.path.dirname(out)
    os.makedirs(folder, exist_ok=True)
    part = out + f".{os.getpid()}.part"
    libs = [d for d in (inst.bin, os.path.join(inst.home, "lib"), os.path.join(inst.home, "lib", "elmersolver"),
                        os.path.join(inst.home, "fem", "src")) if os.path.isdir(d)]
    cmd = [fc, src, "-o", part, "-J", folder]
    if not os.path.basename(fc).startswith("elmerf90"):   # elmerf90 brings its own flags
        cmd += [*FLAGS, "-I", include, *(f"-L{d}" for d in libs), "-lelmersolver"]
    env = dict(os.environ, ELMER_HOME=inst.home)
    env["PATH"] = os.pathsep.join([os.path.dirname(fc), env.get("PATH", "")])
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=300, check=False,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        text = p.stderr or p.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        text = str(exc)
    if not os.path.isfile(part):
        lines = [ln for ln in text.splitlines() if "rror" in ln] or text.splitlines() or ["no message"]
        raise ModuleMissing(f"{about}, and compiling it with {fc} failed: {lines[0].strip()}")
    os.replace(part, out)
