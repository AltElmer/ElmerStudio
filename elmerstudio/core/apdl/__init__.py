"""APDL input files (the language of Mechanical APDL) as a native input of Elmer Studio.

``run_file`` executes a file the way the original program does, from the first line to the last: parameters, loops and macros,
the model, SOLVE on the chosen solver, and the commands that read the results back.
"""
from __future__ import annotations

import os

from . import (archive, couple, etable, geom, getdata, interp, meshing, modal, post, prep, solidload, solu, spectrum,  # noqa: F401
               substructure, topology)                                        # they register the commands
from .interp import Cancelled, Session
from .parser import parse  # noqa: F401
from .values import ApdlError

TARGETS = ("elmer",)
EXTENSIONS = (".inp", ".mac", ".ans", ".cdb", ".dat", ".txt")


def run_file(path: str, workdir: str, target="elmer", on_output=print, check_only=False, allow_sys=False,
             cancelled=lambda: False, parameters: dict | None = None, save=()) -> Session:
    s = Session(workdir, os.path.dirname(os.path.abspath(path)), on_output, target, check_only)
    s.allow_sys, s.cancelled = allow_sys, cancelled
    os.makedirs(workdir, exist_ok=True)
    s.par.vars.update({k.upper(): v for k, v in (parameters or {}).items()})
    try:
        s.run_text(s.read_text(path), os.path.basename(path))
        for name in save:
            try:
                archive.save(s, name)
            except (ApdlError, OSError) as exc:
                s.diag("error", f"{name}: {exc}")
    except Cancelled:
        s.diag("error", "stopped by the user")
    finally:
        s.db.close()
    return s
