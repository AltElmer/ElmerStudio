"""Small, optional C++/OpenMP backend. Built explicitly; importing Studio never invokes a compiler."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np


class Config(ct.Structure):
    _fields_ = ([(k, ct.c_int64) for k in
                 ("cells", "faces", "packets", "batches", "max_events", "histories", "threads", "gx", "gy", "gz",
                  "path_depth", "ambient", "ax", "ay", "az")]
                + [(k, ct.c_double) for k in ("outside_index", "tolerance")]
                + [(k, ct.c_void_p) for k in ("planes", "properties", "surfaces", "launch", "evaluation", "phase_tables",
                                              "surface_tables", "accel", "points",
                                              "neighbours", "face_ids", "initial_cells", "seeds",
                                              "face_nodes", "exterior", "accel_start", "accel_items", "face_labels",
                                              "cell_domains")])


SURFACE_RECORD = 8  # specular, Lambertian, absorbed, coating front/back table, front cell, BRDF/BTDF table
SURFACE_CHANNELS = 6  # incident, absorbed, left the model, transmitted low->high cell, high->low, entered


def library_path():
    name = "transport.dll" if os.name == "nt" else "transport.so"
    if getattr(sys, "frozen", False):
        # Never substitute the user's development cache for a release binary.
        return Path(__file__).with_name(name)
    source = Path(__file__).with_name("optical_kernel.cpp")
    key = platform.machine().encode()
    if os.name == "nt":
        key += f":windows-mingw64:{ct.sizeof(ct.c_void_p)}".encode()
    digest = hashlib.sha256(source.read_bytes() + key).hexdigest()[:20]
    default_cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) if os.name == "nt" else Path.home() / ".cache"
    cache = Path(os.environ.get("XDG_CACHE_HOME", default_cache))
    return cache / "elmerstudio" / "optical" / digest / name


WINDOWS_RUNTIME = ("libgomp-1.dll", "libwinpthread-1.dll", "libgcc_s_seh-1.dll", "libstdc++-6.dll")


def compiler_path():
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("Optics needs a GCC/MinGW-w64 C++17 compiler with OpenMP. Set CXX to its executable.")
    return Path(compiler).resolve()


def windows_runtime(compiler):
    """Use matching MinGW runtime files from the selected compiler prefix."""
    paths = [compiler.parent / name for name in WINDOWS_RUNTIME]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError(f"Missing MinGW-w64 runtime DLLs beside {compiler}: {', '.join(missing)}.")
    return paths


def build():
    """Compile with GCC/MinGW C++17 and OpenMP. No downloaded code or optional GPU runtime."""
    if getattr(sys, "frozen", False):
        raise RuntimeError("Use a release with the optical CPU backend or build from source.")
    target = library_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    compiler = compiler_path()
    runtime = []
    if os.name == "nt":
        triplet = subprocess.check_output([str(compiler), "-dumpmachine"], text=True).strip()
        if not triplet.startswith("x86_64-") or "mingw" not in triplet or ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("Use native x86-64 MinGW-w64 GCC and 64-bit Python for the Windows optical backend.")
        runtime = windows_runtime(compiler)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        command = [str(compiler), "-std=c++17", "-O3", "-fopenmp", "-shared"]
        if os.name != "nt":
            command.append("-fPIC")
        command += [str(Path(__file__).with_name("optical_kernel.cpp")), "-o", str(output)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise RuntimeError("Optics needs a GCC/MinGW C++17 compiler with OpenMP; set CXX to its executable.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Optical backend compilation failed:\n{exc.stderr}") from exc
        for path in runtime:
            shutil.copy2(path, Path(tmp) / path.name)
            os.replace(Path(tmp) / path.name, target.with_name(path.name))
        os.replace(output, target)
    return target


def _library():
    path = library_path()
    if not path.is_file():
        if getattr(sys, "frozen", False):
            raise RuntimeError(f"No optical CPU backend in this build ({platform.system()} {platform.machine()}). "
                               "Install a release with Ray Optics or run from source with GCC and OpenMP.")
        raise RuntimeError("Build the optical CPU backend first: python -m elmerstudio.optical build")
    try:
        if os.name == "nt":
            missing = [name for name in WINDOWS_RUNTIME if not path.with_name(name).is_file()]
            if missing:
                raise RuntimeError(f"Optical runtime DLLs missing beside {path}: {', '.join(missing)}. "
                                   "Rebuild from source or reinstall the complete release.")
            with os.add_dll_directory(str(path.parent.resolve())):
                return ct.CDLL(str(path.resolve()))
        return ct.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {path}. Check CPU architecture and OpenMP runtime dependencies: {exc}") from exc


def run(mesh, properties, surfaces, launch, cells, seeds, settings, histories=0, evaluation_grid=None,
        phase_tables=(), surface_tables=(), ambient=None, path_depth=0):
    """One native wave. *surfaces* is faces x SURFACE_RECORD; *ambient* the exterior acceleration grid
    (see :func:`optics.ambient_grid`) or None for a void exterior that absorbs nothing and returns nothing."""
    lib = _library()
    grid_shape = (0, 0, 0) if evaluation_grid is None else evaluation_grid.shape
    evaluation = np.zeros(6) if evaluation_grid is None else np.r_[evaluation_grid.origin, evaluation_grid.spacing]
    if ambient is None:
        accel_shape, accel_box = (1, 1, 1), np.zeros(6)
        start, items, exterior = np.zeros(2, np.int64), np.zeros(1, np.int64), mesh.exterior
    else:
        accel_shape, accel_box, start, items = ambient["shape"], ambient["box"], ambient["start"], ambient["items"]
        exterior = mesh.exterior
    surface_tables = np.asarray(surface_tables, np.float64)
    arrays = [np.ascontiguousarray(a, dtype=dtype) for a, dtype in
              ((mesh.planes, np.float64), (properties, np.float64), (surfaces, np.float64),
               (launch, np.float64), (evaluation, np.float64), (phase_tables, np.float64),
               (surface_tables if surface_tables.size else np.zeros(1), np.float64), (accel_box, np.float64),
               (mesh.points, np.float64),
               (mesh.neighbours, np.int64), (mesh.face_ids, np.int64),
               (cells, np.int64), (seeds, np.uint64), (mesh.faces, np.int64), (exterior, np.int64),
               (start, np.int64), (items, np.int64), (mesh.face_labels, np.int64), (mesh.domains, np.int64))]
    if np.shape(surfaces) != (len(mesh.faces), SURFACE_RECORD):
        raise ValueError("Surface records must be faces x %d." % SURFACE_RECORD)
    b = len(seeds)
    cfg = Config(mesh.n_cells, len(mesh.faces), len(launch) // b, b, settings.max_events, histories,
                 settings.threads, *grid_shape, int(path_depth), int(ambient is not None), *accel_shape,
                 settings.outside_index, mesh.tolerance, *(a.ctypes.data for a in arrays))
    score = np.zeros((b, mesh.n_cells, 5))
    surface = np.zeros((b, len(mesh.faces), SURFACE_CHANNELS))
    balance = np.zeros((b, 6))
    events = np.zeros((b, 3), np.int64)
    history = np.full((histories, settings.max_events + 1, 4), np.nan)
    grid_score = np.zeros((b, int(np.prod(grid_shape)), 5))
    n = len(launch) if path_depth else 1
    paths = np.zeros((n, max(1, int(path_depth))), np.int32)
    path_count = np.zeros(n, np.int64)
    terminal = np.zeros(n)
    outputs = (score, surface, balance, events, history, grid_score, paths, path_count, terminal)
    lib.optical_run.argtypes = [ct.POINTER(Config)] + [ct.c_void_p] * 9
    lib.optical_run.restype = None
    lib.optical_run(ct.byref(cfg), *(a.ctypes.data for a in outputs))
    return outputs


def phase_samples(material, count, seed=1):
    """Verification helper exercising the actual native scattering sampler."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Phase sample count must be a positive integer.")
    properties = np.ascontiguousarray(material.coefficients([254])[0])
    table = np.ascontiguousarray(material.phase_distribution())
    properties[5:7] = [0, len(table)]
    out = np.empty(count)
    lib = _library()
    lib.optical_phase_samples.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_uint64, ct.c_void_p]
    lib.optical_phase_samples.restype = None
    lib.optical_phase_samples(properties.ctypes.data, table.ctypes.data, count, seed, out.ctypes.data)
    return out


def abg_samples(table, axis, specular, count, seed=1):
    """Verification helper: directions sampled by the native ABg sampler (NaN rows: sampling failed)."""
    table, axis, specular = (np.ascontiguousarray(a, np.float64) for a in (table, axis, specular))
    out = np.empty((int(count), 3))
    lib = _library()
    lib.optical_abg_samples.argtypes = [ct.c_void_p] * 3 + [ct.c_int64, ct.c_uint64, ct.c_void_p]
    lib.optical_abg_samples.restype = None
    lib.optical_abg_samples(table.ctypes.data, axis.ctypes.data, specular.ctypes.data, int(count), seed,
                            out.ctypes.data)
    return out
