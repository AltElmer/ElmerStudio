"""Checks the macOS package without a Mac:  python packaging/macos/verify.py [--arch arm64|x86_64] <ElmerStudio-...-macos-<arch>.dmg | Elmer Studio.app>

The processor is that of the file's name; --arch says it for an .app.

It shows what files can show, not that the program runs:
  * every Mach-O file is for that processor only, and its signature matches the file page by page;
  * every library a file names is found inside the package, through the file's own search paths, or belongs to macOS,
    and no search path leads out of the package;
  * the application's seal lists every file with the right digest, and the executable's signature covers seal and Info.plist;
  * the macOS version the application asks for is new enough for each of its files;
  * every module that Elmer Studio imports, directly or through its dependencies, is in the package;
  * the Elmer archive inside is the pinned one, and its programs are complete in themselves too;
  * the Ray Optics library is there, with the source it was made from and the functions Elmer Studio calls.
A .dmg is unpacked with 7-Zip, a program that had no part in making it.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import plistlib
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
from macpack import macho  # noqa: E402

APP = "Elmer Studio.app"
ARCHS = ("arm64", "x86_64")      # one package each; its platform is macos-<arch>
# left out of the seal by Apple's own rules: signed in another way (Info.plist) or meaningless
OPTICAL_SYMBOLS = ("optical_run", "optical_phase_samples", "optical_abg_samples")     # what optical_native.py calls
UNSEALED = {"Contents/Info.plist", "Contents/PkgInfo", "Contents/_CodeSignature/CodeResources"}


# --------------------------------------------------------------------------- libraries
def expand(name, loader, exe_dir):
    """The path that @loader_path/... or @executable_path/... stands for in the file *loader*; None for another name."""
    for word, folder in (("@loader_path", os.path.dirname(loader)), ("@executable_path", exe_dir)):
        if name == word or name.startswith(word + "/"):
            return os.path.normpath(folder + name[len(word):])
    return None


def locate(name, im, loader, exe_dir, more_rpaths=()):
    """The file that the library *name* of the image *im*, stored at *loader*, means; None when there is none.
    *more_rpaths* are those of the executable (already expanded): macOS searches them as well."""
    if name.startswith("@rpath/"):
        folders = [expand(r, loader, exe_dir) for r in im.rpaths] + list(more_rpaths)
        tries = [os.path.join(f, name[len("@rpath/"):]) for f in folders if f]
    else:
        tries = [expand(name, loader, exe_dir)]
    return next((os.path.normpath(p) for p in tries if p and os.path.isfile(p)), None)


def inside(path, top):
    return os.path.realpath(path).startswith(os.path.realpath(top) + os.sep)


def check_binaries(top, exe_dir, executable=None, others_archive=False, arch="arm64"):
    """(problems, notes, number of files, newest macOS any of them needs) of the Mach-O files below *top*.
    *others_archive*: a pinned archive that must stay as it is; files for several processors and search paths that lead
    out of it are only noted."""
    bad, notes, newest = [], [], (0, 0)
    more = []
    if executable:
        with open(executable, "rb") as f:
            im = macho.parse(f.read())
        more = [p for p in (expand(r, executable, exe_dir) for r in im.rpaths) if p]
    paths = macho.binaries(top)
    for path in paths:
        name = os.path.relpath(path, top).replace(os.sep, "/")
        with open(path, "rb") as f:
            data = f.read()
        try:
            thin = macho.thin(data, arch)
            if thin is not data:
                (notes if others_archive else bad).append(f"{name}: holds the code of several processors")
            im = macho.parse(thin)
        except macho.MachOError as e:
            bad.append(f"{name}: {e}")
            continue
        if im.arch != arch or im.subtype != macho.BASE_SUBTYPE[arch]:
            bad.append(f"{name}: is for {im.arch} (subtype {im.subtype}), not {arch}")
        if im.minos:
            newest = max(newest, im.minos)
        else:
            bad.append(f"{name}: does not say which macOS it needs")
        try:
            macho.check_signature(thin, im)
        except macho.MachOError as e:
            bad.append(f"{name}: {e}")
        for lib in im.dylibs:
            if lib.startswith(macho.SYSTEM) and ".." not in lib:
                continue
            found = locate(lib, im, path, exe_dir, more)
            if found and not inside(found, top):
                bad.append(f"{name}: takes {lib} from outside the package ({found})")
            elif not found and lib not in im.weak:
                bad.append(f"{name}: needs {lib}, which is not in the package")
        for r in im.rpaths:
            where = expand(r, path, exe_dir)
            if where is None or not inside(os.path.join(where, "x"), top):
                (notes if others_archive else bad).append(f"{name}: searches for libraries outside the package: {r}")
    return bad, notes, len(paths), newest


# --------------------------------------------------------------------------- the application's seal
def check_seal(app):
    contents = os.path.join(app, "Contents")
    bad = []
    try:
        with open(os.path.join(contents, "Info.plist"), "rb") as f:
            info_bytes = f.read()
        info = plistlib.loads(info_bytes)
        with open(os.path.join(contents, "_CodeSignature", "CodeResources"), "rb") as f:
            seal_bytes = f.read()
        sealed = plistlib.loads(seal_bytes)["files2"]
        exe = os.path.join(contents, "MacOS", info["CFBundleExecutable"])
        with open(exe, "rb") as f:
            directories = macho.check_signature(f.read())
    except (OSError, KeyError, plistlib.InvalidFileException, macho.MachOError) as e:
        return [f"the application is not sealed: {e}"]
    for d in directories:
        for slot, data, what in ((macho.SLOT_INFO, info_bytes, "Info.plist"), (macho.SLOT_RESOURCES, seal_bytes, "the seal")):
            if d.special.get(slot) != hashlib.new(d.hash_name, data).digest():
                bad.append(f"the executable's signature does not cover {what}")
        if d.identifier != info.get("CFBundleIdentifier"):
            bad.append(f"signed as {d.identifier}, but the application is {info.get('CFBundleIdentifier')}")
    present = {os.path.relpath(p, app).replace(os.sep, "/"): p for p in macho.files(app)}
    present.pop("Contents/MacOS/" + info["CFBundleExecutable"], None)
    for name, path in present.items():
        if name in UNSEALED:
            continue
        entry = sealed.get(name[len("Contents/"):])
        if entry is None:
            bad.append(f"{name}: not in the seal")
            continue
        with open(path, "rb") as f:
            data = f.read()
        if isinstance(entry, dict) and "cdhash" in entry:                # signed code: the seal names its signature
            digests = [hashlib.new("sha256", _directory(data)).digest()[:20]] if macho.is_macho(path) else []
            if entry["cdhash"] not in digests:
                bad.append(f"{name}: is not the code that was sealed")
        elif (entry.get("hash2") if isinstance(entry, dict) else None) != hashlib.sha256(data).digest():
            bad.append(f"{name}: differs from the seal")
    for name, entry in sealed.items():
        if "Contents/" + name not in present and not (isinstance(entry, dict) and entry.get("optional")):
            bad.append(f"Contents/{name}: sealed, but missing")
    return bad


def _directory(data):
    """The bytes of a signed file's SHA-256 code directory (what a cdhash is the digest of)."""
    sig = macho.parse(data).signature
    for i in range(struct.unpack_from(">I", sig, 8)[0]):
        at = struct.unpack_from(">I", sig, 16 + 8 * i)[0]
        magic, size = struct.unpack_from(">2I", sig, at)
        if magic == macho.CODE_DIRECTORY and sig[at + 37] == 2:
            return sig[at:at + size]
    return b""


# --------------------------------------------------------------------------- Python modules
def _imports(tree, package, everything):
    """(module names) that a module imports for certain: at its top level, not under if or try.  With *everything* also
    those inside functions, but never one that an except clause or an if may skip."""
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, ()
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
            yield base, tuple(a.name for a in node.names)
        elif isinstance(node, (ast.ClassDef, ast.With)) or everything and isinstance(node, (ast.FunctionDef, ast.For, ast.While)):
            todo += node.body


def _find(name, folders):
    """The file of module *name* in *folders*, a folder for a namespace package, None when it is not there."""
    rel = name.replace(".", os.sep)
    for top in folders:
        base = os.path.join(top, rel)
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py")
        parent, leaf = os.path.split(base)
        if os.path.isdir(parent):
            hits = sorted(n for n in os.listdir(parent) if n == leaf + ".py" or n.startswith(leaf + ".") and n.endswith(".so"))
            if hits:
                return os.path.join(parent, hits[0])
        if os.path.isdir(base):
            return base
    return None


def check_imports(stdlib, start="elmerstudio", also=()):
    """Follows the imports of the package *start* through site-packages; the names of modules that are not there."""
    site = os.path.join(stdlib, "site-packages")
    folders = [stdlib, os.path.join(stdlib, "lib-dynload"), site]
    todo, seen, bad = [], set(), []
    for path in macho.files(os.path.join(site, start)):
        if path.endswith(".py"):
            parts = os.path.relpath(path, site)[:-3].split(os.sep)
            todo.append((".".join(parts[:-1] if parts[-1] == "__init__" else parts), "the application"))
    if not todo:
        return [f"{start} is not in the package"]
    todo = [t for t in todo if t[0] not in RUN_ELSEWHERE] + [(m, "the list in verify.py") for m in also]
    while todo:
        name, by = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        top = name.split(".")[0]
        path = _find(name, folders)
        if path is None:
            # part of this Python's standard library, compiled into libpython (or known only to another system)
            if top not in sys.stdlib_module_names or _find(top, folders) is None and top in LEFT_OUT:
                bad.append(f"the module {name}, imported by {by}, is not in the package")
            continue
        if not path.endswith(".py") or not inside(path, site):
            continue
        with open(path, "rb") as f:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                  # other people's string escapes
                tree = ast.parse(f.read())
        package = name if os.path.basename(path) == "__init__.py" else name.rpartition(".")[0]
        for base, names in _imports(tree, package, top == start):
            todo.append((base, name))
            # "from package import x": x is a module, or a name that the package defines
            todo += [(f"{base}.{n}", name) for n in names if n != "*" and _find(f"{base}.{n}", folders)]
            if base == "PySide6":
                todo += [(f"{base}.{n}", name) for n in names]
    return sorted(bad)


# parts of Python and of Qt that package.py leaves out (it reads these lists)
LEFT_OUT = ("tkinter", "_tkinter", "turtle", "turtledemo", "idlelib", "test", "ensurepip", "lib2to3", "venv", "pydoc_data")
# what must be there although Elmer Studio imports it under "try", or by name: the packages of requirements.txt and the
# modules that packaging/elmerstudio.spec names for PyInstaller
REQUIRED = ("PySide6", "vtk", "pyvista", "pyvistaqt", "gmsh", "numpy", "matplotlib", "psutil", "yaml", "vtkmodules.all",
            "vtkmodules.qt.QVTKRenderWindowInteractor", "vtkmodules.util.numpy_support", "matplotlib.backends.backend_qtagg",
            "matplotlib.backends.backend_agg", "vtkmodules.numpy_interface.array_overrides",
            "vtkmodules.util.data_array_selection")
# a file of Elmer Studio that another Python runs, one with pdae-asymp in it (core/backends/pdae/runner.py)
RUN_ELSEWHERE = ("elmerstudio.core.backends.pdae.worker",)


# --------------------------------------------------------------------------- the whole package
def check_solver(resources, arch):
    """The Elmer archive inside: the pinned one, and complete in itself."""
    from elmerstudio.core import solvers
    pin = solvers.pin("elmer", f"macos-{arch}")
    archive = os.path.join(resources, "solvers", pin.file)
    if not os.path.isfile(archive) or solvers.sha256_of(archive) != pin.sha256:
        return [f"{pin.file}: missing, or not the pinned archive"], [], 0, (0, 0)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as t:
            t.extractall(tmp, filter="data")
        (top,) = [os.path.join(tmp, n) for n in os.listdir(tmp)]
        solver = os.path.join(top, "bin", "ElmerSolver")
        if not os.access(solver, os.X_OK):
            return [f"{pin.file}: no program bin/ElmerSolver"], [], 0, (0, 0)
        # ElmerSolver loads the solver modules, which find Elmer's libraries through its search paths
        bad, notes, count, newest = check_binaries(top, os.path.dirname(solver), solver, others_archive=True, arch=arch)
    return [f"{pin.file}: {b}" for b in bad], notes, count, newest


def check_optics(stdlib):
    """The Ray Optics library where a frozen application looks for it (core/optical_native.py).  Its processor,
    signature and libraries are checked with every other binary of the package."""
    core = os.path.join(stdlib, "site-packages", "elmerstudio", "core")
    library = os.path.join(core, "transport.so")
    if not os.path.isfile(library):
        return ["Ray Optics: no elmerstudio/core/transport.so"]
    bad = []
    if not os.path.isfile(os.path.join(core, "optical_kernel.cpp")):       # its digest goes into saved results
        bad.append("Ray Optics: no elmerstudio/core/optical_kernel.cpp")
    with open(library, "rb") as f:
        data = f.read()
    try:
        macho.parse(data)
        missing = sorted(set(OPTICAL_SYMBOLS) - macho.exports(data))
    except (macho.MachOError, ValueError, struct.error) as e:
        return bad + [f"Ray Optics: transport.so cannot be read: {e}"]
    return bad + [f"Ray Optics: transport.so does not export {name}" for name in missing]


def check_app(app, arch="arm64"):
    contents = os.path.join(app, "Contents")
    resources = os.path.join(contents, "Resources")
    with open(os.path.join(contents, "Info.plist"), "rb") as f:
        info = plistlib.load(f)
    exe = os.path.join(contents, "MacOS", info["CFBundleExecutable"])
    bad, _notes, count, newest = check_binaries(app, os.path.dirname(exe), exe, arch=arch)
    print(f"{count} Mach-O files, the newest needs macOS {newest[0]}.{newest[1]}")
    if count < 300:
        bad.append(f"only {count} Mach-O files")
    if not os.access(exe, os.X_OK):
        bad.append("the executable has no execute permission")
    bad += check_seal(app)
    solver_bad, notes, solver_count, solver_newest = check_solver(resources, arch)
    print(f"{solver_count} Mach-O files in the Elmer archive, the newest needs macOS {solver_newest[0]}.{solver_newest[1]}")
    if notes:
        print(f"  note, not changed because the archive is pinned: {len(notes)} remarks, e.g. {notes[0]}")
    bad += solver_bad
    asks = tuple(int(x) for x in info["LSMinimumSystemVersion"].split("."))
    if max(newest, solver_newest) > asks:
        bad.append(f"the application asks for macOS {info['LSMinimumSystemVersion']}, but a file needs {max(newest, solver_newest)}")
    lib = os.path.join(resources, "python", "lib")
    stdlib = os.path.join(lib, next(n for n in sorted(os.listdir(lib)) if n.startswith("python3.")))
    bad += check_imports(stdlib, also=REQUIRED)
    bad += check_optics(stdlib)
    return bad


def unpack(image, dest):
    """The contents of a .dmg, unpacked with 7-Zip: (the application's path, whether a link to Applications is next to it)."""
    seven = shutil.which("7z") or shutil.which("7zz")
    if not seven:
        raise SystemExit("7-Zip (7z) is needed to look into a .dmg")
    with open(image, "rb") as f:
        f.seek(-512, os.SEEK_END)
        if f.read(4) != b"koly":
            raise SystemExit(f"{image}: not a disk image")
    def seven_zip(*args):
        return subprocess.run([seven, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout

    # in two steps, the image and then the volume in it: at once, 7-Zip decompresses parts of the image again and again
    raw = os.path.join(dest, "volume")
    out = seven_zip("x", "-y", "-tdmg", f"-o{raw}", image)
    volumes = [n for n in (os.listdir(raw) if os.path.isdir(raw) else []) if n.endswith((".hfs", ".hfsx"))]
    if len(volumes) != 1:
        raise SystemExit(f"{image}: no HFS+ volume in it\n{out[-3000:]}")
    volume = os.path.join(raw, volumes[0])
    out = seven_zip("x", "-y", "-snl", f"-o{os.path.join(dest, 'files')}", volume)
    apps = [os.path.join(top, d) for top, dirs, _f in os.walk(os.path.join(dest, "files")) for d in dirs if d == APP]
    if len(apps) != 1:
        raise SystemExit(f"{image}: no {APP} in it\n{out[-3000:]}")
    # 7-Zip does not unpack a link that leaves its folder, but lists it
    link = any(line.startswith("Path = ") and line.endswith("/Applications") for line in seven_zip("l", "-slt", volume).splitlines())
    os.remove(volume)
    return apps[0], link

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package")
    ap.add_argument("--arch", choices=ARCHS)
    args = ap.parse_args()
    package = os.path.abspath(args.package)
    arch = args.arch or next((a for a in ARCHS if package.endswith(f"-macos-{a}.dmg")), None)
    if not arch:
        ap.error("the file's name does not say the processor: give --arch")
    with tempfile.TemporaryDirectory() as tmp:
        if os.path.isdir(package):
            bad = check_app(package, arch)
        else:
            app, link = unpack(package, tmp)
            bad = check_app(app, arch)
            if not link:
                bad.append("the disk image has no link to Applications")
    for b in bad[:60]:
        print("FAIL", b)
    if bad:
        raise SystemExit(f"{len(bad)} problem(s) in {package}")
    print(f"ok: {os.path.basename(package)} is complete, signed and for {arch} only (checked without running it)")


if __name__ == "__main__":
    main()
