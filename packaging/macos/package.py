"""Makes a macOS package on Linux x86-64, without a Mac:  python3.12 packaging/macos/package.py [--arch arm64|x86_64]

arm64 (Apple silicon) is the default, x86_64 is for Intel Macs.

Output: dist/release/ElmerStudio-<v>-macos-<arch>.dmg, a disk image with "Elmer Studio.app".  The application holds

  Contents/MacOS/ElmerStudio          launcher.c, compiled with zig cc: runs Python inside its own process
  Contents/Resources/python           a relocatable CPython, with the macOS wheels of requirements.lock and Elmer Studio
  Contents/Resources/solvers          the pinned Elmer archive (elmerstudio/core/solvers.py)

and, in Elmer Studio's core folder, transport.so: the Ray Optics library, compiled here with zig c++.

PyInstaller, which packaging/build.py uses for Windows and Linux, has to run on the system it builds for, and GitHub
often has no Mac to give.  Every download is pinned with its SHA-256 (toolchain.toml, requirements.lock, solvers.py).
The method is that of https://github.com/Foadsf/floss-macos-gui-mwe.

verify.py checks the result.  Nothing here runs it: that takes a Mac (.github/workflows/macos-package.yml).
Needs on the host: Python 3.12, git, cmake, a C compiler, the headers of zlib, bzip2, lzma and OpenSSL, dpkg-deb.
"""
from __future__ import annotations

import argparse
import compileall
import hashlib
import os
import plistlib
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
import verify  # noqa: E402
from elmerstudio import APP_NAME, __version__ as VERSION  # noqa: E402
from elmerstudio.core import solvers  # noqa: E402
from macpack import dmg, icns, macho  # noqa: E402

BUNDLE_ID = "io.github.altelmer.elmerstudio"
MACOS_MIN = "15.0"                       # what PySide6's modules and the pinned Elmer were built for; verify.py compares
LOCK = os.path.join(HERE, "requirements.lock")          # one for both: it names the digest of every wheel of a version
TRIPLE = {"arm64": "aarch64", "x86_64": "x86_64"}      # what zig and uv call the processor

# The parts of Qt that Elmer Studio, pyvistaqt, VTK's Qt widget and matplotlib use.  The frameworks these need are found
# by following them; everything else of PySide6 (Qt Quick, Designer, translations, ...) stays out.
QT_MODULES = ("QtCore", "QtGui", "QtWidgets", "QtSvg", "QtOpenGL", "QtOpenGLWidgets", "QtNetwork", "QtPrintSupport", "QtTest")
QT_PLUGINS = ("platforms", "styles", "imageformats", "iconengines")
SKIP_WHEELS = ("pyside6-addons",)        # Qt WebEngine, 3D, Multimedia, ...


def log(text):
    print(f"==> {text}", flush=True)


def run(*cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **kw)
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{r.stdout[-6000:]}")
    return r.stdout


def delete(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


# --------------------------------------------------------------------------- tools
def fetch(spec, folder):
    """Download the pinned file, check it, unpack it; the path of the program (or library) it is for."""
    dest = os.path.join(folder, spec["sha256"][:16])
    result = os.path.join(dest, spec["bin"])
    if os.path.isfile(result):
        return result
    name = spec["url"].rsplit("/", 1)[-1]
    archive = os.path.join(folder, name)
    print(f"    {name}", flush=True)
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "ElmerStudio"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as r, open(archive, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != spec["sha256"]:
        os.remove(archive)
        raise SystemExit(f"{spec['url']}\n  SHA-256 {digest.hexdigest()}\n  pinned  {spec['sha256']}")
    part = dest + ".part"
    delete(part)
    os.makedirs(part)
    if name.endswith(".deb"):
        run("dpkg-deb", "-x", archive, part)
    else:
        with tarfile.open(archive) as t:
            t.extractall(part, filter="data")
    os.remove(archive)
    if not os.path.isfile(os.path.join(part, spec["bin"])):
        raise SystemExit(f"{spec['url']} holds no {spec['bin']}")
    delete(dest)
    os.replace(part, dest)
    return result


def build_libdmg(spec, folder):
    src = os.path.join(folder, "libdmg-" + spec["commit"][:16])
    out = {"dmg": os.path.join(src, "build", "dmg", "dmg"), "hfsplus": os.path.join(src, "build", "hfs", "hfsplus")}
    if not all(os.path.isfile(p) for p in out.values()):
        print("    libdmg-hfsplus (from source)", flush=True)
        delete(src)
        run("git", "clone", "--quiet", spec["repo"], src)
        run("git", "-C", src, "checkout", "--quiet", "--detach", spec["commit"])
        run("cmake", "-S", src, "-B", os.path.join(src, "build"), "-DCMAKE_BUILD_TYPE=Release")
        run("cmake", "--build", os.path.join(src, "build"), "--target", "dmg-bin", "hfsplus", "-j", os.cpu_count() or 2)
    return out


def get_tools(folder, arch="arm64"):
    with open(os.path.join(HERE, "toolchain.toml"), "rb") as f:
        pins = tomllib.load(f)
    os.makedirs(folder, exist_ok=True)
    with ThreadPoolExecutor() as pool:
        libdmg = pool.submit(build_libdmg, pins["libdmg"], folder)
        jobs = {name: pool.submit(fetch, spec, folder) for name, spec in pins.items()
                if "url" in spec and (not name.startswith("python-") or name == f"python-{arch}")}
        tools = {**{name: job.result() for name, job in jobs.items()}, **libdmg.result()}
    tools["python"] = tools.pop(f"python-{arch}")
    return tools


# --------------------------------------------------------------------------- Python and its packages
def lock_entries(text):
    """{package: its lines} of a requirements file with hashes, as uv pip compile writes it."""
    blocks = re.split(r"(?m)^(?=[a-z0-9])", text)
    return {re.match(r"[a-z0-9._-]+", b).group(): b for b in blocks if not b.startswith("#") and b.strip()}


def add_python(tools, resources):
    """The relocatable CPython: libpython and the standard library, without its programs, headers, Tk and tests.
    Returns the folder of the standard library."""
    source = os.path.dirname(tools["python"])
    name = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    if not os.path.isdir(os.path.join(source, name)):
        raise SystemExit(f"this is Python {sys.version_info[0]}.{sys.version_info[1]}; the package's Python is another one, "
                         "whose bytecode this one cannot write")
    lib = os.path.join(resources, "python", "lib")
    os.makedirs(lib)
    shutil.copy2(tools["python"], lib)
    drop = shutil.ignore_patterns("__pycache__", "site-packages", "config-*", "*.a", *(n + ".py" for n in verify.LEFT_OUT),
                                  *verify.LEFT_OUT, *(n + ".*.so" for n in verify.LEFT_OUT))
    stdlib = os.path.join(lib, name)
    shutil.copytree(os.path.join(source, name), stdlib, symlinks=True, ignore=drop)
    os.makedirs(os.path.join(stdlib, "site-packages"))
    return stdlib


def add_packages(tools, site, work, arch):
    with open(LOCK, encoding="utf-8") as f:
        entries = lock_entries(f.read())
    chosen = os.path.join(work, "requirements.txt")
    with open(chosen, "w", encoding="utf-8") as f:
        f.writelines(text for name, text in entries.items() if name not in SKIP_WHEELS)
    run(tools["uv"], "pip", "install", "--no-config", "--target", site, "--python", sys.executable,
        "--python-platform", f"{TRIPLE[arch]}-apple-darwin", "--python-version", f"{sys.version_info[0]}.{sys.version_info[1]}",
        "--only-binary", ":all:", "--require-hashes", "--no-deps", "--link-mode", "copy", "-r", chosen,
        env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET=MACOS_MIN))
    for name in ("bin", "include", "share", ".lock"):        # command line programs, headers and manuals of the wheels
        delete(os.path.join(site, name))


def prune_qt(site, arch="arm64"):
    """Leave only the Qt that is used: the modules and plugins named above and the frameworks they need."""
    top = os.path.join(site, "PySide6")
    qt = os.path.join(top, "Qt")
    keep = {m + ".abi3.so" for m in QT_MODULES}
    for n in os.listdir(top):
        path = os.path.join(top, n)
        if n.endswith((".pyi", ".app", ".json")) or n.endswith(".abi3.so") and n not in keep or n.startswith("libpyside6qml"):
            delete(path)
        elif os.path.isfile(path) and not n.endswith((".py", ".so", ".dylib", ".typed")):
            delete(path)                                     # Qt's command line tools
        elif os.path.isdir(path) and n not in ("Qt", "support"):
            delete(path)                                     # typesystems, include, scripts, glue, doc
    for n in os.listdir(qt):
        if n not in ("lib", "plugins"):
            delete(os.path.join(qt, n))                      # qml, translations, libexec, metatypes
    for n in os.listdir(os.path.join(qt, "plugins")):
        if n not in QT_PLUGINS:
            delete(os.path.join(qt, "plugins", n))
    delete(os.path.join(qt, "plugins", "imageformats", "libqpdf.dylib"))          # needs QtPdf, one of the addons
    lib = os.path.join(qt, "lib")
    todo = [p for p in macho.binaries(top) if not p.startswith(lib + os.sep)]
    used = set()
    while todo:
        path = todo.pop()
        with open(path, "rb") as f:
            im = macho.parse(macho.thin(f.read(), arch))
        for name in im.dylibs:
            found = verify.locate(name, im, path, "")
            if found and found not in used:
                used.add(found)
                todo.append(found)
    needed = {os.path.relpath(p, lib).split(os.sep)[0] for p in used if p.startswith(lib + os.sep)}
    for n in os.listdir(lib):
        if n not in needed:
            delete(os.path.join(lib, n))


def add_application(stdlib, resources, arch):
    site = os.path.join(stdlib, "site-packages")
    shutil.copytree(os.path.join(ROOT, "elmerstudio"), os.path.join(site, "elmerstudio"),
                    ignore=shutil.ignore_patterns("__pycache__", ".commit"))
    commit = run("git", "-C", ROOT, "rev-parse", "--short", "HEAD").strip()
    with open(os.path.join(site, "elmerstudio", ".commit"), "w", encoding="utf-8") as f:
        f.write(commit)                                      # elmerstudio/app.py reads it for About and the self-test
    shutil.copy(os.path.join(HERE, "main.py"), resources)
    shutil.copy(os.path.join(ROOT, "LICENSE"), resources)
    shutil.copytree(os.path.join(ROOT, "packaging", "licenses"), os.path.join(resources, "licenses"))
    pin, folder = solvers.pin("elmer", f"macos-{arch}"), os.path.join(resources, "solvers")
    cache = os.environ.get("ELMERSTUDIO_SOLVER_CACHE")          # already downloaded archives, as in packaging/build.py
    if cache and os.path.isfile(os.path.join(cache, pin.file)):
        os.makedirs(folder)
        shutil.copy2(os.path.join(cache, pin.file), folder)     # fetch keeps it only if it is the pinned one
    solvers.main(["fetch", "elmer", folder, "--platform", pin.plat])
    print(f"    Elmer Studio {VERSION}, commit {commit}", flush=True)


def tidy_binaries(top, arch):
    """Only the code of one processor, and no search path that leaves the package: some wheels still name folders of the machine
    they were built on, where a user's Mac may hold another library of the same name (/usr/local/lib, Homebrew)."""
    for path in macho.binaries(top):
        with open(path, "rb") as f:
            data = f.read()
        new = macho.without_rpaths(macho.thin(data, arch), lambda r: not r.startswith(("@loader_path", "@executable_path")))
        if new != data:
            with open(path, "wb") as f:
                f.write(new)


# --------------------------------------------------------------------------- the application
def zig_env(work):
    cache = os.path.join(work, "zig-cache")
    return dict(os.environ, ZIG_GLOBAL_CACHE_DIR=cache, ZIG_LOCAL_CACHE_DIR=cache)


def compile_optics(tools, stdlib, work, arch):
    """The Ray Optics library, next to core/optical_native.py where a frozen application looks for it: it never compiles.
    Without -fopenmp (macOS has no OpenMP runtime of its own): one thread, the same results."""
    core = os.path.join(stdlib, "site-packages", "elmerstudio", "core")
    run(tools["zig"], "c++", "-target", f"{TRIPLE[arch]}-macos.{MACOS_MIN}", "-std=c++17", "-O3", "-shared",
        "-Wl,-headerpad_max_install_names", os.path.join(core, "optical_kernel.cpp"), "-o",
        os.path.join(core, "transport.so"), env=zig_env(work))


def compile_launcher(tools, stdlib, exe, work, arch):
    lib = os.path.dirname(stdlib)
    include = os.path.join(os.path.dirname(os.path.dirname(tools["python"])), "include", os.path.basename(stdlib))
    run(tools["zig"], "cc", "-target", f"{TRIPLE[arch]}-macos.{MACOS_MIN}", "-O2", "-Wall", "-Werror", "-s", "-I", include,
        os.path.join(HERE, "launcher.c"), "-L", lib, "-l" + os.path.basename(stdlib),
        "-Wl,-rpath,@executable_path/../Resources/python/lib", "-Wl,-headerpad_max_install_names", "-o", exe,
        env=zig_env(work))
    os.chmod(exe, 0o755)


def add_icon(tools, resources, work):
    pngs = {}
    for size in icns.SIZES:
        pngs[size] = Path(work, f"icon_{size}.png")
        run(tools["resvg"], "-w", size, "-h", size, os.path.join(HERE, "icon.svg"), pngs[size])
    out = os.path.join(resources, "ElmerStudio.icns")
    icns.write_icns(pngs, Path(out))
    return out


def info_plist():
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP_NAME,
        "CFBundleExecutable": "ElmerStudio",
        "CFBundleIconFile": "ElmerStudio",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": VERSION,
        "CFBundleSupportedPlatforms": ["MacOSX"],
        "CFBundleVersion": VERSION,
        "LSApplicationCategoryType": "public.app-category.developer-tools",
        "LSMinimumSystemVersion": MACOS_MIN,
        "NSHighResolutionCapable": True,
        "NSPrincipalClass": "NSApplication",
    }


def compile_python(stdlib):
    """Bytecode that Python takes without looking at the sources' dates: nothing is written into the application later."""
    if not compileall.compile_dir(stdlib, quiet=2, workers=0, stripdir=stdlib, prependdir="",
                                  invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH):
        print("    (some files of the packages are templates or tests for another Python and stay uncompiled)")


def sign(tools, app):
    """Ad hoc, without an Apple account: Apple silicon runs no unsigned code (Intel Macs get the same signature).  First every file, then the application."""
    exe = os.path.join(app, "Contents", "MacOS", "ElmerStudio")
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        list(pool.map(lambda p: run(tools["rcodesign"], "sign", p), [p for p in macho.binaries(app) if p != exe]))
    run(tools["rcodesign"], "sign", "--shallow", app)


def make_app(tools, work, arch):
    app = os.path.join(work, "volume", verify.APP)
    delete(os.path.dirname(app))
    resources = os.path.join(app, "Contents", "Resources")
    os.makedirs(resources)
    os.makedirs(os.path.join(app, "Contents", "MacOS"))
    log("Python and its packages")
    stdlib = add_python(tools, resources)
    site = os.path.join(stdlib, "site-packages")
    add_packages(tools, site, work, arch)
    prune_qt(site, arch)
    tidy_binaries(resources, arch)
    log("Elmer Studio and Elmer")
    add_application(stdlib, resources, arch)
    compile_optics(tools, stdlib, work, arch)
    compile_python(stdlib)
    log("launcher, icon, signature")
    compile_launcher(tools, stdlib, os.path.join(app, "Contents", "MacOS", "ElmerStudio"), work, arch)
    icon = add_icon(tools, resources, work)
    with open(os.path.join(app, "Contents", "Info.plist"), "wb") as f:
        plistlib.dump(info_plist(), f)
    with open(os.path.join(app, "Contents", "PkgInfo"), "wb") as f:
        f.write(b"APPL????")
    sign(tools, app)
    return app, icon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "macos"), help="folder for tools and intermediate files")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist", "release"))
    ap.add_argument("--arch", choices=verify.ARCHS, default="arm64", help="the Mac's processor")
    args = ap.parse_args()
    if not sys.platform.startswith("linux"):
        raise SystemExit("run this on Linux x86-64 (the tools in toolchain.toml are for it)")
    plat = f"macos-{args.arch}"
    if plat not in solvers.PACKAGES["elmer"]["platforms"]:       # before the downloads
        raise SystemExit(f"no Elmer is pinned for {plat} in elmerstudio/core/solvers.py")
    work = os.path.abspath(args.work)
    log("tools")
    tools = get_tools(os.path.join(work, "tools"), args.arch)
    app, icon = make_app(tools, work, args.arch)
    log("disk image")
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(os.path.abspath(args.out), f"ElmerStudio-{VERSION}-{plat}.dmg")
    dmg.build(os.path.dirname(app), APP_NAME, icon, out, work, tools["mkfs"], tools["hfsplus"], tools["dmg"])
    print(f"RELEASE FILE:\n  {out}  ({os.path.getsize(out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
