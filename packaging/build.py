"""Build the single-file executable for the current platform.

    python packaging/build.py [--skip-pyinstaller] [--no-smoke]

Output, the only file in dist/release/ (download and run, nothing to unpack or install):
  Windows  ElmerStudio-<v>-windows-<arch>.exe   (PyInstaller onefile)
  macOS    ElmerStudio-<v>-macos-<arch>         (PyInstaller onefile, a command-line executable)
  Linux    ElmerStudio-<v>-linux-<arch>.AppImage (needs appimagetool)
The self-test runs on that file itself, so what is released is what was tested.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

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
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip() or "unknown"
    except Exception:
        return "unknown"


def write_commit():
    """The commit goes into the build as a data file (packaging/.commit, collected by the spec): a onefile
    executable has no folder to write it into afterwards."""
    commit = _current_commit()
    with open(os.path.join(PKG, ".commit"), "w") as f:
        f.write(commit)
    print(f"embedded commit: {commit}", flush=True)


def frozen_output():
    """What PyInstaller made: the onefile executable (Windows, macOS) or the one-folder build (Linux)."""
    if sys.platform == "win32":
        return os.path.join(DIST, "ElmerStudio.exe")
    if sys.platform == "darwin":
        return os.path.join(DIST, "ElmerStudio")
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
        f.write('#!/bin/sh\nHERE="$(dirname "$(readlink -f "$0")")"\n'
                'exec "$HERE/usr/lib/elmerstudio/ElmerStudio" "$@"\n')
    os.chmod(apprun, 0o755)
    # APPIMAGE_EXTRACT_AND_RUN=1 (set in CI) lets appimagetool run without FUSE
    run([tool, appdir, dest], env=dict(os.environ, ARCH=platform.machine()))


def release_file():
    """Put the single release file into dist/release/ and return its path."""
    shutil.rmtree(RELEASE, ignore_errors=True)
    os.makedirs(RELEASE)
    name = f"ElmerStudio-{VERSION}-{plat()}-{arch()}"
    if sys.platform == "win32":
        dest = os.path.join(RELEASE, name + ".exe")
        shutil.copy2(frozen_output(), dest)
    elif sys.platform == "darwin":
        dest = os.path.join(RELEASE, name)
        shutil.copy2(frozen_output(), dest)
    else:
        dest = os.path.join(RELEASE, name + ".AppImage")
        appimage(dest)
    os.chmod(dest, 0o755)
    return dest


def smoke(exe):
    """Start the release file on an example, build its geometry and mesh, quit; fail unless it reports OK."""
    res = os.path.join(DIST, "selftest.txt")
    if os.path.exists(res):
        os.remove(res)
    cmd = [exe, "--example", "heat_sink", "--quit-after", "5", "--selftest-out", res, "--selftest-compute",
           "--selftest-ui"]
    print("+", " ".join(cmd), flush=True)
    try:
        # a onefile executable unpacks itself into a temporary folder first: allow for that
        proc = subprocess.run(cmd, timeout=300, capture_output=True, text=True)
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

    # Compute and plot are required only when the smoke run found Elmer: the release runners build without it
    # (the app reports elmer=false, compute "not-run").
    elmer = report.get("elmer")
    if not isinstance(elmer, bool):
        raise SystemExit(f"selftest report has no boolean 'elmer' field: {elmer!r}")
    stages = report.get("stages", {})
    required_stages = ["geometry", "mesh", "ui"] + (["compute", "plot"] if elmer else [])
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
    args = ap.parse_args()
    make_icons()
    if not args.skip_pyinstaller:
        write_commit()
        run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST,
             "--workpath", os.path.join(ROOT, "build"), os.path.join(PKG, "elmerstudio.spec")])
    out = release_file()
    if not args.no_smoke:
        smoke(out)
    print("RELEASE FILE:")
    print(f"  {out}  ({os.path.getsize(out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
