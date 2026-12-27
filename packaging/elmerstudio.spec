# PyInstaller spec.  Windows and macOS: one self-contained executable (onefile) that runs where it is downloaded.
# Linux: a one-folder build that packaging/build.py turns into a single AppImage.
# Build with:  python packaging/build.py
import os
import sys

import gmsh
from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICONS = os.path.join(SPECPATH, "icons")
sys.path.insert(0, ROOT)
from elmerstudio import __version__  # noqa: E402

ONEFILE = not sys.platform.startswith("linux")

# gmsh.py looks for its shared library next to itself; in the bundle that is the bundle root
binaries = [(gmsh.libpath, ".")]
datas = collect_data_files("pyvista")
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
    hiddenimports=["vtkmodules.all", "vtkmodules.util.numpy_support", "vtkmodules.qt.QVTKRenderWindowInteractor",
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
