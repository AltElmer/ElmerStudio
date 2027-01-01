"""Build the single-file executable for the current platform.

    python packaging/build.py [--skip-pyinstaller] [--no-smoke]

Output, the only file in dist/release/ (download and run, nothing to unpack or install):
  Windows  ElmerStudio-<v>-windows-<arch>.exe   (self-unpacking launcher + one-folder build)
  macOS    ElmerStudio-<v>-macos-<arch>         (PyInstaller onefile, a command-line executable)
  Linux    ElmerStudio-<v>-linux-<arch>.AppImage (needs appimagetool; x86_64 and aarch64)
The self-test runs on that file itself, so what is released is what was tested.

The released macOS package is not made here: PyInstaller would need a Mac for it.  packaging/macos/package.py makes it
on Linux; --clean-only and --smoke-only test it on a Mac (.github/workflows/macos-package.yml).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "packaging")
DIST = os.path.join(ROOT, "dist")
RELEASE = os.path.join(DIST, "release")
sys.path.insert(0, ROOT)
from elmerstudio import __version__ as VERSION  # noqa: E402


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def arch():
    m = platform.machine().lower()
    return {"amd64": "x64", "x86_64": "x86_64" if sys.platform.startswith("linux") else "x64",
            "arm64": "arm64", "aarch64": "aarch64"}.get(m, m)


def plat():
    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


# --------------------------------------------------------------------------- icons
def make_icons():
    """Render the app icon (from the SVG icon set) to PNG/ICO/ICNS with Qt; iconutil on macOS."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtCore import QByteArray, Qt
    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    from elmerstudio.ui.icons import SVG
    out = os.path.join(PKG, "icons")
    os.makedirs(out, exist_ok=True)
    r = QSvgRenderer(QByteArray(SVG["app"].encode()))

    def render(size):
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        r.render(p)
        p.end()
        return img
    render(512).save(os.path.join(out, "elmerstudio.png"))
    render(256).save(os.path.join(out, "elmerstudio.ico"), "ICO")
    if sys.platform == "darwin":
        iconset = os.path.join(out, "elmerstudio.iconset")
        os.makedirs(iconset, exist_ok=True)
        for s in (16, 32, 128, 256, 512):
            render(s).save(os.path.join(iconset, f"icon_{s}x{s}.png"))
            render(2 * s).save(os.path.join(iconset, f"icon_{s}x{s}@2x.png"))
        run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(out, "elmerstudio.icns")])
        shutil.rmtree(iconset, ignore_errors=True)


# --------------------------------------------------------------------------- packaging
def _current_commit():
    try:
        return subprocess.check_output(["git", "describe", "--always", "--dirty", "--exclude", "*"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip() or "unknown"
    except Exception:
        return "unknown"


SOLVERS = os.path.join(PKG, "solvers")


def fetch_solvers():
    """Put the pinned Elmer archive of this platform into packaging/solvers/ (checked against its SHA-256); the
    spec ships it inside the executable, and the app unpacks it into its data folder on first start."""
    from elmerstudio.core import solvers
    shutil.rmtree(SOLVERS, ignore_errors=True)
    os.makedirs(SOLVERS)
    p = solvers.pin("elmer")
    cache = os.environ.get("ELMERSTUDIO_SOLVER_CACHE")         # a folder of already downloaded archives
    src = os.path.join(cache, p.file) if cache else ""
    dest = os.path.join(SOLVERS, p.file)
    if src and os.path.isfile(src):
        shutil.copy2(src, dest)
    else:
        print(f"downloading {p.url}", flush=True)
        solvers.download(p, dest)
    if solvers.sha256_of(dest) != p.sha256:
        raise SystemExit(f"{dest}: SHA-256 does not match the pin {p.sha256}")
    print(f"bundled solver: {p.label} {p.plat} {p.file} sha256={p.sha256}", flush=True)


def write_commit():
    """The commit goes into the build as a data file (packaging/.commit, collected by the spec): a onefile
    executable has no folder to write it into afterwards."""
    commit = _current_commit()
    with open(os.path.join(PKG, ".commit"), "w") as f:
        f.write(commit)
    print(f"embedded commit: {commit}", flush=True)


def frozen_output():
    """What PyInstaller made: the onefile executable (macOS) or the one-folder build (Windows, Linux)."""
    return os.path.join(DIST, "ElmerStudio")


DESKTOP = """[Desktop Entry]
Type=Application
Name=Elmer Studio
Comment=Model builder for the Elmer FEM multiphysics solver
Exec=ElmerStudio %f
Icon=elmerstudio
Categories=Science;Engineering;Physics;
Terminal=false
"""


def appimage(dest):
    tool = shutil.which("appimagetool") or os.environ.get("APPIMAGETOOL")
    if not tool:
        raise SystemExit("appimagetool not found: the AppImage is the Linux release file")
    appdir = os.path.join(DIST, "ElmerStudio.AppDir")
    shutil.rmtree(appdir, ignore_errors=True)
    shutil.copytree(frozen_output(), os.path.join(appdir, "usr", "lib", "elmerstudio"), symlinks=True)
    with open(os.path.join(appdir, "elmerstudio.desktop"), "w") as f:
        f.write(DESKTOP)
    shutil.copy(os.path.join(PKG, "icons", "elmerstudio.png"), os.path.join(appdir, "elmerstudio.png"))
    apprun = os.path.join(appdir, "AppRun")
    with open(apprun, "w") as f:
        # clean_env can omit /usr/bin when it contains a system ElmerSolver.
        f.write('#!/bin/sh\nexec "${0%/*}/usr/lib/elmerstudio/ElmerStudio" "$@"\n')
    os.chmod(apprun, 0o755)
    # APPIMAGE_EXTRACT_AND_RUN=1 (set in CI) lets appimagetool run without FUSE
    run([tool, appdir, dest], env=dict(os.environ, ARCH=platform.machine()))


def _load_windows_packer():
    import importlib.util
    path = os.path.join(PKG, "windows", "pack.py")
    spec = importlib.util.spec_from_file_location("elmerstudio_windows_pack", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def windows_launcher(dest):
    """Compile the Windows self-unpacking launcher with icon and version info and attach the one-folder build."""
    winpack = _load_windows_packer()
    tc = winpack.find_toolchain()
    if tc is None:
        raise SystemExit(
            "No Windows GCC with static zlib (libz.a and zlib.h) found: "
            "set CC/CXX or install MSYS2 mingw-w64-x86_64-gcc and mingw-w64-x86_64-zlib."
        )
    icon = os.path.join(PKG, "icons", "elmerstudio.ico")
    launcher = os.path.join(DIST, "windows-launcher.exe")
    print(f"+ compiling Windows launcher with {tc.gcc} (zlib: {tc.libz})", flush=True)
    winpack.build_launcher(launcher, toolchain=tc, icon=icon if os.path.isfile(icon) else None, version=VERSION)
    res = winpack.pack(launcher, frozen_output(), dest, VERSION)
    print(f"packed {res.file_count} files ({res.total_raw_size / 2**20:.1f} MiB raw) -> {dest} "
          f"[{res.install_dir_name}]", flush=True)


def release_file():
    """Put the single release file into dist/release/ and return its path."""
    shutil.rmtree(RELEASE, ignore_errors=True)
    os.makedirs(RELEASE)
    name = f"ElmerStudio-{VERSION}-{plat()}-{arch()}"
    if sys.platform == "win32":
        dest = os.path.join(RELEASE, name + ".exe")
        windows_launcher(dest)
    elif sys.platform == "darwin":
        dest = os.path.join(RELEASE, name)
        shutil.copy2(frozen_output(), dest)
    else:
        dest = os.path.join(RELEASE, name + ".AppImage")
        appimage(dest)
    os.chmod(dest, 0o755)
    return dest


def clean_env(data_dir):
    """The environment of a machine without Elmer: no ELMER_HOME, no folder holding ElmerSolver on PATH, and a new
    empty data folder, so the release file has to install and run its own Elmer."""
    env = dict(os.environ)
    env.pop("ELMER_HOME", None)
    keep = []
    for d in env.get("PATH", "").split(os.pathsep):
        if d and not any(os.path.isfile(os.path.join(d, n)) for n in ("ElmerSolver", "ElmerSolver.exe",
                                                                     "ElmerSolver_mpi", "ElmerSolver_mpi.exe")):
            keep.append(d)
    env["PATH"] = os.pathsep.join(keep)
    shutil.rmtree(data_dir, ignore_errors=True)
    os.makedirs(data_dir)
    env["ELMERSTUDIO_DATA"] = data_dir
    return env


def own_elmer_supported():
    """False where the pinned Elmer cannot run (Linux older than its glibc): the build still ships it."""
    from elmerstudio.core import solvers
    why = solvers.unsupported(solvers.pin("elmer"))
    if why:
        print(f"own Elmer not checked on this runner: {why}", flush=True)
    return why is None


def clean_selftest(exe, example="busbar"):
    """The acceptance check of the release file: on a machine without Elmer it solves an example with its own Elmer.
    --example busbar --no-new --selftest-out <json> --selftest-compute --quit-after 20 must report
    "elmer": true, "elmer_source": "own" and compute "converged"."""
    res = os.path.join(DIST, f"selftest-clean-{example}.json")
    if os.path.exists(res):
        os.remove(res)
    env = clean_env(os.path.join(DIST, "clean-data"))
    cmd = [exe, "--example", example, "--no-new", "--selftest-out", res, "--selftest-compute", "--quit-after", "20"]
    print("+ (clean environment)", " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, timeout=600, capture_output=True, text=True, env=env)
    except subprocess.TimeoutExpired:
        raise SystemExit("clean self-test timed out")
    txt = open(res).read().strip() if os.path.exists(res) else ""
    print(f"clean self-test ({time.time() - t0:.1f} s, exit {proc.returncode}):", txt or "(no output)", flush=True)
    if proc.returncode != 0 or not txt:
        print((proc.stdout or "")[-4000:], (proc.stderr or "")[-4000:], flush=True)
        raise SystemExit(f"clean self-test failed with exit code {proc.returncode}")
    report = json.loads(txt)
    if report.get("elmer") is not True or report.get("elmer_source") != "own":
        raise SystemExit(f"clean self-test did not use Elmer Studio's own Elmer: elmer={report.get('elmer')!r} "
                         f"source={report.get('elmer_source')!r} problem={report.get('elmer_problem')!r}")
    if report.get("stages", {}).get("compute") != "converged":
        raise SystemExit(f"clean self-test compute: {report.get('stages', {}).get('compute')!r}")
    return report


def optical_selftest(exe):
    """Exercise the bundled native library with the build toolchain off PATH."""
    if sys.platform not in ("win32", "linux"):
        return
    output = os.path.join(DIST, "selftest-optical.json")
    if os.path.isfile(output):
        os.remove(output)
    env = dict(os.environ)
    env.pop("CXX", None)
    if sys.platform == "win32":
        system = env.get("SystemRoot", r"C:\Windows")
        env["PATH"] = os.pathsep.join((os.path.join(system, "System32"), system))
        env.setdefault("ELMERSTUDIO_DATA", os.path.join(DIST, "optical-data"))
        env.setdefault("ELMERSTUDIO_RECOVERY_DIR", os.path.join(DIST, "optical-recovery"))
    proc = subprocess.run([exe, "--selftest-optical", output], env=env, timeout=180)
    with open(output, encoding="utf-8") as stream:
        report = json.load(stream)
    print("Bundled optical self-test:", report, flush=True)
    library = "transport.dll" if sys.platform == "win32" else "transport.so"
    if proc.returncode or report.get("ok") is not True or report.get("library") != library:
        raise SystemExit("The bundled native optical backend did not pass its execution check.")


def smoke(exe):
    """Start the release file on an example, build its geometry and mesh, quit; fail unless it reports OK."""
    res = os.path.join(DIST, "selftest.txt")
    if os.path.exists(res):
        os.remove(res)
    cmd = [exe, "--example", "heat_sink", "--quit-after", "5", "--selftest-out", res, "--selftest-compute",
           "--selftest-ui"]
    env = dict(os.environ)
    env.setdefault("ELMERSTUDIO_DATA", os.path.join(DIST, "smoke-data"))
    env.setdefault("ELMERSTUDIO_RECOVERY_DIR", os.path.join(DIST, "smoke-recovery"))
    print("+", " ".join(cmd), flush=True)
    try:
        # the first start unpacks the Windows launcher (or a macOS onefile executable): allow for that
        proc = subprocess.run(cmd, timeout=300, capture_output=True, text=True, env=env)
    except subprocess.TimeoutExpired:
        print("frozen application did not exit (modal error dialog?)", flush=True)
        raise SystemExit("frozen application timed out")

    if proc.returncode != 0:
        print((proc.stdout or "")[-4000:], (proc.stderr or "")[-4000:], flush=True)
        raise SystemExit(f"frozen application exited with code {proc.returncode}")

    txt = open(res).read() if os.path.exists(res) else ""
    print("selftest:", txt.strip() or "(no output)", flush=True)

    try:
        report = json.loads(txt.strip())
    except json.JSONDecodeError as e:
        raise SystemExit(f"selftest report is not valid JSON: {e}")

    if report.get("schema") != 1:
        raise SystemExit(f"selftest report has unsupported schema version: {report.get('schema')}")

    # the executable reads the commit it was built from (packaging/.commit, inside the build)
    current_commit = _current_commit()
    if report.get("commit") != current_commit:
        raise SystemExit(f"selftest report commit {report.get('commit')!r} does not match current {current_commit!r}")

    # Compute and plot are required whenever the run has an Elmer: the release file brings its own, so that is every
    # runner except a Linux one older than the pinned Elmer's glibc (elmer=false, compute "not-run"; the AppImage is
    # then checked on a newer Linux by the release workflow's verify job).
    elmer = report.get("elmer")
    if not isinstance(elmer, bool):
        raise SystemExit(f"selftest report has no boolean 'elmer' field: {elmer!r}")
    stages = report.get("stages", {})
    required_stages = ["geometry", "mesh", "ui", "integral"] + (["compute", "plot"] if elmer else [])
    for stage in required_stages:
        if stages.get(stage) not in ("built", "converged", "rendered", "ok"):
            raise SystemExit(f"selftest stage {stage} failed: {stages.get(stage)!r}")

    counts = report.get("counts", {})
    if elmer and counts.get("frames") != 1:
        raise SystemExit(f"selftest frames={counts.get('frames')} expected 1")
    if elmer and not (isinstance(counts.get("plots"), int) and counts["plots"] >= 1):
        raise SystemExit(f"selftest plots={counts.get('plots')} expected at least 1")   # the heat_sink example has 2
    if not isinstance(counts.get("nodes"), int) or counts["nodes"] < 1:
        raise SystemExit(f"selftest nodes={counts.get('nodes')} expected >= 1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pyinstaller", action="store_true")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--clean-only", metavar="FILE", help="only run the clean-machine self-test on a release file")
    ap.add_argument("--smoke-only", metavar="FILE", help="only run the example, plot and window self-test on a release file")
    args = ap.parse_args()
    os.makedirs(DIST, exist_ok=True)          # the self-tests write their reports there
    if args.clean_only:
        optical_selftest(os.path.abspath(args.clean_only))
        clean_selftest(os.path.abspath(args.clean_only))
        return
    if args.smoke_only:
        smoke(os.path.abspath(args.smoke_only))
        return
    make_icons()
    if not args.skip_pyinstaller:
        write_commit()
        fetch_solvers()
        run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST,
             "--workpath", os.path.join(ROOT, "build"), os.path.join(PKG, "elmerstudio.spec")])
    out = release_file()
    if not args.no_smoke:
        optical_selftest(out)
        if own_elmer_supported():
            clean_selftest(out)      # first: the release file installs its own Elmer into an empty data folder
        smoke(out)
    print("RELEASE FILE:")
    print(f"  {out}  ({os.path.getsize(out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
