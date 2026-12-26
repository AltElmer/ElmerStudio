"""Find pdae-asymp, or install it into Elmer Studio's data folder.

pdae-asymp is a Python package.  Elmer Studio never imports it: a solve runs in a separate process under the Python
the package is installed in, so that a run can be stopped at any moment and an application without the package starts
as before.  ``find_pdae`` returns that Python, looking in this order:

1. the environment variable PDAE_ASYMP_PYTHON (a Python executable, or the folder of its environment),
2. the folder set in Preferences,
3. Elmer Studio's own installation (``install_pdae``), in ``<data>/solvers/pdae-asymp``,
4. the Python that runs Elmer Studio,
5. the environment of the ``pdae-asymp`` command on PATH.

Command line:  python -m elmerstudio.core.backends.pdae.install [find | install]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

from ... import solvers

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The tested version: pdae-asymp is not on PyPI and has no release tags, so the commit is the pin.
VERSION = "0.2.0"
COMMIT = "23b123569485075154bea1a0db9735c3d0b3134c"
HOMEPAGE = "https://github.com/Foadsf/pdae-asymp"
SOURCE = f"{HOMEPAGE}/archive/{COMMIT}.zip"
REQUIREMENT = f"pdae-asymp[plot] @ {SOURCE}"
LICENSE = "MIT"
MIN_PYTHON = (3, 10)
MARKER = ".installed.json"

# What a Python has: read from the package's metadata, without importing it (SymPy and SciPy take seconds).
_PROBE = """
import sys
sys.path = [p for p in sys.path if p]
import importlib.metadata as m, importlib.util as u, json
out = {"python": list(sys.version_info[:3]), "version": None, "commit": ""}
try:
    d = m.distribution("pdae-asymp")
    out["version"] = d.version
    try:
        info = json.loads(d.read_text("direct_url.json") or "{}")
        out["commit"] = (info.get("vcs_info") or {}).get("commit_id") or info.get("url") or ""
    except Exception:
        pass
except m.PackageNotFoundError:
    if u.find_spec("pdae_asymp"):
        out["version"] = "unknown"
print(json.dumps(out))
"""


@dataclass
class PdaeInstall:
    python: str            # the Python executable that has the package
    version: str
    commit: str = ""       # the commit it was installed from, when pip recorded it
    source: str = ""       # how it was found: env | preference | own | current | path

    @property
    def tested(self) -> bool:
        """True for the version this backend was written and tested with."""
        return self.version == VERSION and (not self.commit or self.commit == COMMIT)

    def argv(self, script: str, *args: str) -> list[str]:
        return [self.python, "-X", "utf8", "-u", script, *args]

    def describe(self) -> str:
        c = f", commit {self.commit[:7]}" if self.commit else ""
        return f"pdae-asymp {self.version}{c} ({self.python})"


def python_env() -> dict:
    """The environment for another Python: without what this application set for its own."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    if getattr(sys, "frozen", False):           # PyInstaller points the loader at its own libraries
        for k in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            old = env.pop(k + "_ORIG", None)
            env.pop(k, None)
            if old:
                env[k] = old
    return env


_CACHE: dict[tuple, PdaeInstall | None] = {}


def forget():
    """Look again at the next ``find_pdae`` (after an installation, or a change of the preference)."""
    _CACHE.clear()


def env_python(folder: str) -> str | None:
    """The Python executable of an environment folder (or the path itself when it is one)."""
    if not folder:
        return None
    if os.path.isfile(folder):
        return folder
    for rel in (("Scripts", "python.exe"), ("bin", "python3"), ("bin", "python"), ("python.exe",)):
        p = os.path.join(folder, *rel)
        if os.path.isfile(p):
            return p
    return None


def probe(python: str, source: str = "") -> PdaeInstall | None:
    """The package in *python*, None when it does not have it (or cannot run)."""
    try:
        key = (os.path.abspath(python), os.path.getmtime(python))
    except OSError:
        return None
    if key not in _CACHE:
        found = None
        try:
            r = subprocess.run([python, "-c", _PROBE], capture_output=True, text=True, timeout=60,
                               env=python_env(), creationflags=_NOWIN)
            d = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
            if d.get("version") and tuple(d["python"][:2]) >= MIN_PYTHON:
                m = re.search(r"[0-9a-f]{40}", str(d.get("commit") or ""))
                found = PdaeInstall(python, str(d["version"]), m.group(0) if m else "")
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            found = None
        _CACHE[key] = found
    hit = _CACHE[key]
    return None if hit is None else PdaeInstall(hit.python, hit.version, hit.commit, source)


def own_home() -> str:
    """Where ``install_pdae`` puts the tested version; another pin installs next to it."""
    return os.path.join(solvers.data_dir(), "solvers", "pdae-asymp", f"{VERSION}-{COMMIT[:7]}")


def _own() -> str | None:
    home = own_home()
    return env_python(home) if os.path.isfile(os.path.join(home, MARKER)) else None


def _of_command() -> str | None:
    """The Python behind the ``pdae-asymp`` command on PATH: the one next to it in the environment."""
    exe = shutil.which("pdae-asymp")
    if not exe:
        return None
    d = os.path.dirname(os.path.realpath(exe))
    for p in (os.path.join(d, "python.exe"), os.path.join(d, "python3"), os.path.join(d, "python"),
              os.path.join(os.path.dirname(d), "python.exe")):
        if os.path.isfile(p):
            return p
    return None


def find_pdae(preferred: str | None = None) -> PdaeInstall | None:
    """The pdae-asymp to use, None when there is none."""
    frozen = getattr(sys, "frozen", False)
    places = [("env", lambda: env_python(os.environ.get("PDAE_ASYMP_PYTHON", ""))),
              ("preference", lambda: env_python(str(preferred or ""))),
              ("own", _own),
              ("current", lambda: None if frozen else sys.executable),
              ("path", _of_command)]
    for source, where in places:
        python = where()
        found = probe(python, source) if python else None
        if found is not None:
            return found
    return None


# --------------------------------------------------------------------------- installing
def _python_version(argv: list[str]) -> tuple | None:
    try:
        r = subprocess.run([*argv, "-c", "import sys, venv, ensurepip; print(sys.version_info[0], sys.version_info[1])"],
                           capture_output=True, text=True, timeout=60, env=python_env(), creationflags=_NOWIN)
        return tuple(int(x) for x in r.stdout.split()[:2]) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def base_python() -> list[str] | None:
    """A Python that can make a virtual environment: the one Elmer Studio runs on, else (in the packaged
    application, which has none of its own) one on PATH."""
    candidates = [] if getattr(sys, "frozen", False) else [[sys.executable]]
    if os.name == "nt" and shutil.which("py"):
        candidates.append([shutil.which("py"), "-3"])
    candidates += [[p] for p in (shutil.which("python3"), shutil.which("python")) if p]
    for argv in candidates:
        v = _python_version(argv)
        if v is not None and v >= MIN_PYTHON:
            return argv
    return None


def installable() -> str | None:
    """Why pdae-asymp cannot be installed here (None: it can)."""
    if solvers.offline():
        return "downloads are off (ELMERSTUDIO_OFFLINE)"
    if base_python() is None:
        return ("no Python {}.{} or newer with the venv module was found to install it into; install Python from "
                "python.org, then try again".format(*MIN_PYTHON))
    return None


def install_pdae(progress=None) -> PdaeInstall:
    """Install the tested version into Elmer Studio's data folder and return it.  *progress(line)* receives what the
    installation prints.  Raises solvers.SolverError with a message a user can act on."""
    say = progress or (lambda line: None)
    why = installable()
    if why:
        raise solvers.SolverError(f"pdae-asymp cannot be installed: {why}.")
    home = own_home()
    os.makedirs(os.path.dirname(home), exist_ok=True)
    with solvers._Lock(home + ".lock"):
        forget()
        if _own() is None:
            shutil.rmtree(home, ignore_errors=True)          # an installation that was interrupted
            say(f"Creating a Python environment in {home}")
            _run([*base_python(), "-m", "venv", home], say)
            python = env_python(home)
            if python is None:
                raise solvers.SolverError(f"no Python was created in {home}")
            say(f"Installing {REQUIREMENT}")
            _run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", REQUIREMENT], say)
            if probe(python) is None:
                raise solvers.SolverError(f"the installation finished, but {python} does not find pdae-asymp")
            with open(os.path.join(home, MARKER), "w", encoding="utf-8") as f:      # last: marks it complete
                json.dump({"version": VERSION, "commit": COMMIT}, f)
    forget()
    found = probe(_own() or "", "own")
    if found is None:
        raise solvers.SolverError(f"pdae-asymp was not found in {home} after its installation")
    return found


def _run(argv: list[str], say):
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                             errors="replace", env=python_env(), creationflags=_NOWIN)
    except OSError as e:
        raise solvers.SolverError(f"could not start {argv[0]}: {e}") from e
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail = [*tail[-7:], line]
        say(line)
    if p.wait() != 0:
        raise solvers.SolverError(f"{' '.join(argv[1:4])} failed (exit code {p.returncode}):\n" + "\n".join(tail))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    what = argv[0] if argv else "find"
    if what == "install":
        try:
            print(install_pdae(print).describe())
            return 0
        except solvers.SolverError as e:
            print(e, file=sys.stderr)
            return 1
    found = find_pdae()
    print(found.describe() if found else f"pdae-asymp was not found.  Install it with: python -m {__spec__.name} install")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
