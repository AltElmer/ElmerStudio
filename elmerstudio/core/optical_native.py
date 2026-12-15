"""Small, optional C++/OpenMP backend. Built explicitly; importing Studio never invokes a compiler."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np


class Config(ct.Structure):
    _fields_ = ([(k, ct.c_int64) for k in
                 ("cells", "faces", "packets", "batches", "max_events", "histories", "threads", "gx", "gy", "gz")]
                + [(k, ct.c_double) for k in ("outside_index", "tolerance")]
                + [(k, ct.c_void_p) for k in ("planes", "properties", "surfaces", "launch", "evaluation", "phase_tables",
                                              "neighbours", "face_ids", "initial_cells", "seeds")])


def library_path():
    source = Path(__file__).with_name("optical_kernel.cpp")
    digest = hashlib.sha256(source.read_bytes() + platform.machine().encode()).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "elmerstudio" / "optical" / digest / ("transport.dll" if os.name == "nt" else "transport.so")


def build():
    """Compile with GCC/MinGW C++17 and OpenMP. No downloaded code or optional GPU runtime."""
    target = library_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        command = [os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp", "-shared"]
        if os.name != "nt":
            command.append("-fPIC")
        command += [str(Path(__file__).with_name("optical_kernel.cpp")), "-o", str(output)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise RuntimeError("Optics needs a GCC/MinGW C++17 compiler with OpenMP; set CXX to its executable.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Optical backend compilation failed:\n{exc.stderr}") from exc
        os.replace(output, target)
    return target


SURFACE_CHANNELS = 5  # incident, absorbed, escaped, transmitted low->high cell, high->low cell


def run(mesh, properties, surfaces, launch, cells, seeds, settings, histories=0, evaluation_grid=None,
        phase_tables=()):
    path = library_path()
    if not path.is_file():
        raise RuntimeError("Build the optical CPU backend first: python -m elmerstudio.optical build")
    lib = ct.CDLL(str(path))
    grid_shape = (0, 0, 0) if evaluation_grid is None else evaluation_grid.shape
    evaluation = np.zeros(6) if evaluation_grid is None else np.r_[evaluation_grid.origin, evaluation_grid.spacing]
    arrays = [np.ascontiguousarray(a, dtype=dtype) for a, dtype in
              ((mesh.planes, np.float64), (properties, np.float64), (surfaces, np.float64),
               (launch, np.float64), (evaluation, np.float64), (phase_tables, np.float64),
               (mesh.neighbours, np.int64), (mesh.face_ids, np.int64),
               (cells, np.int64), (seeds, np.uint64))]
    b = len(seeds)
    cfg = Config(mesh.n_cells, len(mesh.faces), len(launch) // b, b, settings.max_events, histories,
                 settings.threads, *grid_shape, settings.outside_index, mesh.tolerance,
                 *(a.ctypes.data for a in arrays))
    score = np.zeros((b, mesh.n_cells, 5))
    surface = np.zeros((b, len(mesh.faces), SURFACE_CHANNELS))
    balance = np.zeros((b, 6))
    events = np.zeros((b, 3), np.int64)
    history = np.full((histories, settings.max_events + 1, 4), np.nan)
    grid_score = np.zeros((b, int(np.prod(grid_shape)), 5))
    outputs = (score, surface, balance, events, history, grid_score)
    lib.optical_run.argtypes = [ct.POINTER(Config)] + [ct.c_void_p] * 6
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
    lib = ct.CDLL(str(library_path()))
    lib.optical_phase_samples.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_uint64, ct.c_void_p]
    lib.optical_phase_samples.restype = None
    lib.optical_phase_samples(properties.ctypes.data, table.ctypes.data, count, seed, out.ctypes.data)
    return out
