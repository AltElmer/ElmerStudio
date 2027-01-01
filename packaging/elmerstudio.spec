# PyInstaller spec.  Windows and Linux: a one-folder build that packaging/build.py packs behind the native
# self-unpacking launcher (Windows) or turns into a single AppImage (Linux).
# macOS: one self-contained executable (onefile); the released macOS .dmg is built by packaging/macos/package.py.
# Build with:  python packaging/build.py
import os
import sys

import gmsh
from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICONS = os.path.join(SPECPATH, "icons")
sys.path.insert(0, ROOT)
from elmerstudio import __version__  # noqa: E402

ONEFILE = sys.platform == "darwin"

# gmsh.py looks for its shared library next to itself; in the bundle that is the bundle root
binaries = [(gmsh.libpath, ".")]
datas = collect_data_files("pyvista")
datas.append((os.path.join(SPECPATH, "licenses"), "licenses"))        # the libraries' licences that no wheel brings along
# Build on the target runner. Include the exact source for kernel_sha256 in saved results.
# PyInstaller examines the shared library for dependencies, including the OpenMP runtime.
core = os.path.join("elmerstudio", "core")
datas += [(os.path.join(ROOT, core, "optical_kernel.cpp"), core), (os.path.join(ROOT, "LICENSE"), ".")]
if sys.platform in ("win32", "linux") or os.environ.get("CXX"):
    from elmerstudio.core import optical_native
    native = optical_native.build()
    binaries.append((str(native), core))
    if sys.platform == "win32":
        binaries += [(str(native.with_name(name)), core) for name in optical_native.WINDOWS_RUNTIME]
        notices = optical_native.compiler_path().parent.parent / "share" / "licenses"
        gpl_runtime = ("COPYING3", "COPYING.RUNTIME")
        for component, files in (("libgomp", gpl_runtime), ("libgcc", gpl_runtime),
                                 ("libstdc++", gpl_runtime), ("libwinpthread", ("COPYING",))):
            for name in files:
                notice = notices / component / name
                if not notice.is_file() and component in ("libgomp", "libgcc", "libstdc++"):
                    notice = notices / "gcc-libs" / name
                if not notice.is_file():
                    raise RuntimeError(f"Missing MinGW runtime notice: {notice}. Use the documented MSYS2 toolchain.")
                datas.append((str(notice), f"licenses/{component}"))
    # Debian/Ubuntu builders ship the GCC runtime exception in the libgomp package notice.
    for notice in ("/usr/share/doc/libgomp1/copyright", "/usr/share/common-licenses/GPL-3"):
        if sys.platform.startswith("linux") and os.path.isfile(notice):
            datas.append((notice, "licenses/libgomp"))
else:
    print("Ray Optics unavailable in this package: set CXX to an OpenMP-capable GCC compiler to enable it.")
# the STEP file of the capacitance example; examples.py looks for it next to itself (elmerstudio/core/cad)
datas += [(os.path.join(ROOT, "elmerstudio", "core", "cad"), os.path.join("elmerstudio", "core", "cad"))]
# the solver modules that are compiled against the user's Elmer (core/elmer_modules.py)
datas += [(os.path.join(ROOT, "elmerstudio", "elmer_modules"), os.path.join("elmerstudio", "elmer_modules"))]
# the script that pdae-asymp's own Python runs (core/backends/pdae/runner.py starts it): it must be a file
PDAE = os.path.join("elmerstudio", "core", "backends", "pdae")
datas += [(os.path.join(ROOT, PDAE, "worker.py"), PDAE)]
# Elmer Studio's own solvers: the pinned archive(s) packaging/build.py fetched and checked (core/solvers.py unpacks
# them into the user's data folder on first start)
SOLVERS = os.path.join(SPECPATH, "solvers")
if os.path.isdir(SOLVERS):
    datas += [(os.path.join(SOLVERS, f), "solvers") for f in os.listdir(SOLVERS)]
# the commit the build was made from (written by packaging/build.py); the app reads it from its data folder
commit = os.path.join(SPECPATH, ".commit")
if os.path.exists(commit):
    datas += [(commit, ".")]
for pkg in ("pyvista", "pyvistaqt", "vtk", "gmsh", "matplotlib", "numpy", "PySide6"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    # VTK imports the two override modules by name (MODULE_MAPPER in vtkmodules/__init__.py) and says nothing when they
    # are missing: without them its implicit arrays do not convert to numpy, and every line integral was nan (issue #33)
    hiddenimports=["vtkmodules.all", "vtkmodules.numpy_interface.array_overrides", "vtkmodules.util.data_array_selection",
                   "vtkmodules.util.numpy_support", "vtkmodules.qt.QVTKRenderWindowInteractor",
                   "pyvistaqt", "matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg", "psutil"],
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "pytest", "jupyter", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = os.path.join(ICONS, "elmerstudio.ico" if sys.platform == "win32" else "elmerstudio.icns")
icon = icon if os.path.exists(icon) else None
if ONEFILE:
    # macOS keeps a console executable: PyInstaller's windowed onefile mode needs an .app bundle (a folder)
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="ElmerStudio", console=sys.platform == "darwin",
              icon=icon, upx=False)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ElmerStudio", console=False, icon=icon, upx=False)
    coll = COLLECT(exe, a.binaries, a.datas, name="ElmerStudio", upx=False)
