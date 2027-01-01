"""OpenCourant (OpenRadioss) explicit-dynamics backend, run as external processes.

OpenCourant is the community continuation of OpenRadioss (AGPLv3).  Its starter and engine are only ever run as
separate programs, so nothing here links against them.

What is mapped, and nothing else: linear elastic (``/MAT/ELAST`` = LAW1) or elastic-plastic with linear hardening
(``/MAT/PLAS_JOHNS`` = LAW2) solids (4-node tetrahedra, 8-node bricks) and plane-stress shells (triangles and
quadrilaterals of a 2D component), Fixed Constraints, initial velocities on the whole body or on selected domains and
boundaries, an end time and an output interval.

Real usage, from the release's INSTALL.md::

    export OPENCOURANT_PATH=<release root>   RAD_CFG_PATH=$OPENCOURANT_PATH/hm_cfg_files
    export RAD_H3D_PATH=$OPENCOURANT_PATH/extlib/h3d/lib/linux64
    export LD_LIBRARY_PATH=$OPENCOURANT_PATH/extlib/hm_reader/linux64/:$LD_LIBRARY_PATH
    starter_linux64_gf -i model_0000.rad -np 1       # reads the starter deck, writes the restart files
    engine_linux64_gf  -i model_0001.rad             # reads the engine deck and the restart files

The engine writes time histories (``modelT01``) and animation frames (``modelA001`` ...); the release ships
``th_to_csv_*`` and ``anim_to_vtk_*`` to convert them, and this module runs those and reads their output.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "OpenCourantInstall", "find_opencourant", "OpenCourantRefusal",
    "Deck", "PartSpec", "Material", "write_starter_deck", "write_engine_deck",
    "run_case", "parse_th_csv", "energies", "parse_vtk", "check_model", "plan_deck", "OpCourantStudy",
]

TIMEOUT = float(os.environ.get("ELMERSTUDIO_OPENCOURANT_TIMEOUT", "3600"))
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)          # Windows: no console window for the programs


class OpenCourantRefusal(RuntimeError):
    """The model cannot be solved by the OpenCourant backend."""


# --------------------------------------------------------------------------- installation

def _platform() -> tuple[str, str]:
    """(platform tag of the release's binaries, executable suffix)."""
    import platform
    if sys.platform.startswith("win"):
        return "win64", ".exe"
    if sys.platform == "darwin":
        return "macosx64", ""
    return ("linuxa64" if platform.machine().lower() in ("aarch64", "arm64") else "linux64"), ""


def _tool(exec_dir: str, name: str) -> str | None:
    """The default (double precision, SMP) build of a tool: ``starter_linux64_gf``, ``engine_win64.exe``, ...  The
    single precision (``_sp``) and MPI (``_ompi``, ``_impi``) builds are other files."""
    tag, ext = _platform()
    try:
        files = os.listdir(exec_dir)
    except OSError:
        return None
    pat = re.compile(rf"^{re.escape(name)}_{tag}(?:_gf)?{re.escape(ext)}$")
    for fn in sorted(files):
        if pat.match(fn):
            return os.path.join(exec_dir, fn)
    return None


_VERSIONS: dict[tuple[str, int, int], str] = {}              # (starter, its time, its size) -> version


@dataclass
class OpenCourantInstall:
    root: str
    starter: str
    engine: str
    th_to_csv: str | None
    anim_to_vtk: str | None

    @property
    def version(self) -> str:
        """What the starter says about itself; "" when it does not run.  The program is only started when a solve
        asks for it (the window looks for the installation at every click), and once for each starter file."""
        try:
            st = os.stat(self.starter)
        except OSError:
            return ""
        key = (self.starter, st.st_mtime_ns, st.st_size)
        if not _VERSIONS.get(key):             # no answer is not kept: it may run once its libraries are in place
            try:
                out = subprocess.run([self.starter, "-v"], capture_output=True, text=True, errors="replace",
                                     timeout=60, env=self.env(), creationflags=_NOWIN).stdout
            except (OSError, subprocess.SubprocessError):
                return ""
            m = re.search(r"CommitID:\s*(\w+)", out)
            r = re.search(r"Reader\s*:\s*(\S+)", out)
            _VERSIONS[key] = ("commit " + m.group(1)[:10] if m else "") + (f", reader {r.group(1)}" if r else "")
        return _VERSIONS[key]

    @property
    def exec_dir(self) -> str:
        return os.path.dirname(self.starter)

    def env(self) -> dict[str, str]:
        """The environment the release's INSTALL.md asks for (variables for both the OpenCourant and the
        OpenRadioss names; the starter reads RAD_CFG_PATH, the engine RAD_H3D_PATH)."""
        tag, _ext = _platform()
        e = dict(os.environ)
        e["OPENCOURANT_PATH"] = self.root
        e["OPENRADIOSS_PATH"] = self.root
        e["RAD_CFG_PATH"] = os.path.join(self.root, "hm_cfg_files")
        h3d = os.path.join(self.root, "extlib", "h3d", "lib", tag)
        e["RAD_H3D_PATH"] = h3d
        libs = [os.path.join(self.root, "extlib", "hm_reader", tag), h3d, self.exec_dir,
                os.path.join(self.root, "extlib", "intelOneAPI_runtime", tag)]
        var = "PATH" if sys.platform.startswith("win") else "LD_LIBRARY_PATH"
        e[var] = os.pathsep.join([p for p in libs if os.path.isdir(p)] + ([e[var]] if e.get(var) else []))
        e.setdefault("OMP_STACKSIZE", "400m")
        e.setdefault("KMP_STACKSIZE", "400m")
        e.setdefault("OMP_NUM_THREADS", "1")
        return e

    def describe(self) -> str:
        return f"OpenCourant {self.version or '(version unknown)'} at {self.root}"


def _install_at(root: str) -> OpenCourantInstall | None:
    exec_dir = os.path.join(root, "exec")
    starter, engine = _tool(exec_dir, "starter"), _tool(exec_dir, "engine")
    if not starter or not engine:
        return None
    return OpenCourantInstall(root, starter, engine, _tool(exec_dir, "th_to_csv"), _tool(exec_dir, "anim_to_vtk"))


def find_opencourant(preferred: str | None = None) -> OpenCourantInstall | None:
    """Locate an OpenCourant (or OpenRadioss) release: a folder with ``exec/starter_*`` and ``exec/engine_*``.

    Looks at the folder given, ``OPENCOURANT_PATH`` / ``OPENCOURANT_ROOT`` (``OPENRADIOSS_PATH`` /
    ``OPENRADIOSS_ROOT`` for OpenRadioss) and a few conventional places; None when there is none.  Only files are looked
    at and nothing is started, so this is cheap enough for every refresh of the window."""
    home = os.path.expanduser("~")
    candidates = [preferred, os.environ.get("OPENCOURANT_PATH"), os.environ.get("OPENCOURANT_ROOT"),
                  os.environ.get("OPENRADIOSS_PATH"), os.environ.get("OPENRADIOSS_ROOT"),
                  os.path.join(home, "OpenCourant"), os.path.join(home, "OpenRadioss"),
                  "/opt/OpenCourant", "/opt/OpenRadioss", "C:\\OpenCourant", "C:\\OpenRadioss"]
    seen: set[str] = set()
    for root in candidates:
        if not root or root in seen or not os.path.isdir(root):
            continue
        seen.add(root)
        inst = _install_at(root)
        if inst is not None:
            return inst
    return None


# --------------------------------------------------------------------------- the deck (Radioss block format)

@dataclass
class Material:
    rho: float
    E: float
    nu: float
    yield_stress: float = 0.0       # 0: linear elastic (LAW1); > 0: elastic-plastic (LAW2)
    hardening: float = 0.0          # plastic modulus d(sigma)/d(eps_p) for the linear hardening of LAW2


@dataclass
class PartSpec:
    name: str
    kind: str                       # "brick" | "tetra4" | "shell"
    conn: np.ndarray                # (M, 8 | 4 | 4) 0-based node indices (a triangle repeats its last node)
    material: Material
    thickness: float = 1.0          # shells


@dataclass
class Deck:
    nodes: np.ndarray               # (N, 3) coordinates, SI
    parts: list[PartSpec]
    end_time: float
    output_interval: float
    fixed: list[tuple[str, str, np.ndarray]] = field(default_factory=list)   # (tra "111", rot "111", 0-based nodes)
    velocity: tuple[float, float, float] | None = None                       # initial velocity of every node (fallback)
    membrane: bool = False          # shells in the xy-plane act as plane stress: out-of-plane motion is locked
    min_dt: float = 0.0             # > 0: /DT/NODA/CST mass scaling that keeps the step above this
    title: str = "ElmerStudio"
    name: str = "model"
    # ((vx, vy, vz), 0-based node indices) in precedence order (later overrides earlier, fixed nodes stay at rest)
    velocities: list[tuple[tuple[float, float, float], np.ndarray]] = field(default_factory=list)


def _i(v) -> str:
    return f"{int(v):10d}"


def _f(v) -> str:
    return f"{float(v):20.12e}"


def _title(text: str) -> str:
    return text[:80]


def _block(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _id_rows(ids, per_line: int = 10) -> list[str]:
    ids = [int(i) for i in ids]
    return ["".join(_i(i) for i in ids[k:k + per_line]) for k in range(0, len(ids), per_line)]


_ELEM_CARD = {"brick": "BRICK", "tetra4": "TETRA4", "shell": "SHELL"}


def write_starter_deck(deck: Deck, path: str | None = None) -> str:
    """The starter deck (``<name>_0000.rad``): ``/BEGIN``, units, materials, nodes, node groups, elements, properties,
    parts, boundary conditions and the initial velocity."""
    if not deck.parts:
        raise OpenCourantRefusal("The model has no element to solve.")
    out = ["#RADIOSS STARTER\n",
           _block("/BEGIN", _title(deck.title), _i(2022) + _i(0),
                  "                  kg                   m                   s",
                  "                  kg                   m                   s")]
    mats, props, parts, elems = [], [], [], []
    eid = 1
    for k, p in enumerate(deck.parts, start=1):
        m = p.material
        if m.yield_stress > 0:
            # Johnson-Cook with c = m = 0: sigma = a + b eps_p^n, so n = 1 is linear hardening with b = the plastic modulus
            mats.append(_block(f"/MAT/PLAS_JOHNS/{k}", _title(p.name),
                               _f(m.rho) + _f(0),
                               _f(m.E) + _f(m.nu) + _i(0),
                               _f(m.yield_stress) + _f(m.hardening) + _f(1.0) + _f(1e30) + _f(1e30),
                               _f(0) + _f(0) + _i(0) + _i(0) + _f(0) + _f(0),
                               _f(0) + _f(0) + _f(0) + _f(0)))
        else:
            mats.append(_block(f"/MAT/ELAST/{k}", _title(p.name), _f(m.rho), _f(m.E) + _f(m.nu)))
        if p.kind == "shell":
            props.append(_block(f"/PROP/SHELL/{k}", _title(p.name),
                                _i(24) + _i(0) + _i(0) + _i(0) + " " * 20 + _f(0),
                                _f(0) * 5,
                                _i(3 if m.yield_stress > 0 else 0) + _i(0) + _f(p.thickness) + _f(0) + f"{1:20d}" + _i(1)))
        else:
            props.append(_block(f"/PROP/SOLID/{k}", _title(p.name),
                                _i(24 if p.kind == "brick" else 0) + _i(0 if p.kind == "brick" else -1) + " " * 10
                                + _i(0) + _i(0) + _i(0) + _i(3 if p.kind == "tetra4" else 0) + _i(0) + _f(0),
                                _f(0) * 5, _f(0)))
        parts.append(_block(f"/PART/{k}", _title(p.name), _i(k) + _i(k) + _i(0)))
        rows = []
        for row in np.asarray(p.conn, int):
            rows.append(_i(eid) + "".join(_i(n + 1) for n in row))
            eid += 1
        elems.append(_block(f"/{_ELEM_CARD[p.kind]}/{k}", *rows))
    out += mats
    nodes = np.asarray(deck.nodes, float)
    out.append(_block("/NODE", *[_i(i + 1) + _f(x) + _f(y) + _f(z) for i, (x, y, z) in enumerate(nodes)]))
    groups, bcs = [], []
    gid = 0
    # one condition per node, which is what the solver wants: two conditions on one node are "incompatible kinematic
    # conditions" even when they agree.  Each node gets the union of the translations and rotations it is held in.
    held: dict[int, tuple[set, set]] = {}
    def hold(ids, tra: str, rot: str):
        for n in ids:
            a, b = held.setdefault(int(n), (set(), set()))
            a.update(k for k, c in enumerate(tra) if c == "1")
            b.update(k for k, c in enumerate(rot) if c == "1")
    if deck.membrane:
        hold(range(len(nodes)), "001", "110")
    for tra, rot, ids in deck.fixed:
        hold(np.asarray(ids, int), tra, rot)
    by_flags: dict[tuple[str, str], list[int]] = {}
    for n, (a, b) in sorted(held.items()):
        by_flags.setdefault(("".join("1" if k in a else "0" for k in range(3)),
                             "".join("1" if k in b else "0" for k in range(3))), []).append(n)
    for (tra, rot), ids in by_flags.items():
        gid += 1
        what = "plane stress: no out-of-plane motion" if (tra, rot) == ("001", "110") else f"held {tra} {rot}"
        groups.append(_block(f"/GRNOD/NODE/{gid}", what, *_id_rows(np.asarray(ids) + 1)))
        bcs.append(_block(f"/BCS/{gid}", what, f"   {tra} {rot}" + _i(0) + _i(gid)))
    inivels: list[str] = []
    if not deck.velocities:
        if deck.velocity is not None and any(deck.velocity):
            gid += 1
            groups.append(_block(f"/GRNOD/NODE/{gid}", "all nodes", *_id_rows(np.arange(len(nodes)) + 1)))
            inivels.append(_block("/INIVEL/TRA/1", "initial velocity",
                                  "".join(_f(v) for v in deck.velocity) + _i(gid) + _i(0)))
    else:
        def _norm_vel(v) -> tuple[float, float, float]:
            return (float(v[0]) + 0.0, float(v[1]) + 0.0, float(v[2]) + 0.0)

        assigned: dict[int, tuple[float, float, float]] = {}
        if deck.velocity is not None:
            v_step = _norm_vel(deck.velocity)
            if any(v_step):
                for n in range(len(nodes)):
                    assigned[n] = v_step
        for vel, ids in deck.velocities:
            v_norm = _norm_vel(vel)
            for n in np.asarray(ids, int):
                n_int = int(n)
                if not (0 <= n_int < len(nodes)):
                    raise OpenCourantRefusal(
                        f"Initial velocity node index {n_int} is out of range (0..{len(nodes) - 1}).")
                if any(v_norm):
                    assigned[n_int] = v_norm
                else:
                    assigned.pop(n_int, None)
        for n, (a, _b) in held.items():
            if len(a) == 3:                                  # Fixed Constraint: all three translations held
                assigned.pop(n, None)
        by_vel: dict[tuple[float, float, float], list[int]] = {}
        for n, vel in sorted(assigned.items()):
            by_vel.setdefault(vel, []).append(n)
        for ivid, (vel, ids) in enumerate(by_vel.items(), start=1):
            gid += 1
            what = f"initial velocity {ivid}"
            groups.append(_block(f"/GRNOD/NODE/{gid}", what, *_id_rows(np.asarray(ids) + 1)))
            inivels.append(_block(f"/INIVEL/TRA/{ivid}", what, "".join(_f(v) for v in vel) + _i(gid) + _i(0)))
    out += groups + bcs + inivels + props + parts + elems
    out.append("/END\n")
    text = "".join(out)
    if path:
        with open(path, "w", newline="\n") as f:
            f.write(text)
    return text


def write_engine_deck(deck: Deck, path: str | None = None) -> str:
    """The engine deck (``<name>_0001.rad``): ``/RUN`` with the end time, ``/TFILE`` and ``/ANIM/DT`` with the output
    interval, and the animation fields the backend reads."""
    if deck.end_time <= 0 or deck.output_interval <= 0:
        raise OpenCourantRefusal("The end time and the output interval must be positive.")
    dt = f"{deck.output_interval:.10g}"
    lines = ["#RADIOSS ENGINE", f"/RUN/{deck.name}/1/", f" {deck.end_time:.10g}",
             "/TFILE", f" {dt}",
             "/ANIM/DT", f" 0. {dt}",
             "/ANIM/VECT/DISP", "/ANIM/VECT/VEL", "/ANIM/ELEM/VONM", "/ANIM/ELEM/EPSP",
             "/PRINT/-100"]
    if deck.min_dt > 0:
        lines += ["/DT/NODA/CST", f" 0.9 {deck.min_dt:.10g}"]
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "w", newline="\n") as f:
            f.write(text)
    return text


# --------------------------------------------------------------------------- running the solver

def _run(argv: list[str], cwd: str, env: dict, log: list[str], stdout_to: str | None = None) -> subprocess.CompletedProcess:
    log.append(f"===== {' '.join(os.path.basename(a) if i == 0 else a for i, a in enumerate(argv))} =====")
    try:
        if stdout_to:
            with open(stdout_to, "w", newline="\n") as f:
                r = subprocess.run(argv, cwd=cwd, env=env, stdout=f, stderr=subprocess.PIPE, text=True,
                                   errors="replace", timeout=TIMEOUT, creationflags=_NOWIN)
            log.append(r.stderr or "")
        else:
            r = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, errors="replace",
                               timeout=TIMEOUT, creationflags=_NOWIN)
            log += [r.stdout, r.stderr]
    except OSError as exc:               # not executable, not a program of this platform, a missing library ...
        raise RuntimeError(f"{os.path.basename(argv[0])} could not be started: {exc}") from exc
    return r


def run_case(inst: OpenCourantInstall, case: str, deck: Deck, log: list[str] | None = None) -> dict[str, Any]:
    """Write both decks into ``case``, run the starter and the engine, convert the time history and every animation
    frame with the release's own converters, and return ``{"th": ..., "frames": [...], "log": ...}``.

    Raises ``RuntimeError`` with the solver's own message when a program stops abnormally; success is the
    program's own ``NORMAL TERMINATION`` and zero errors, not only an exit code."""
    log = [] if log is None else log
    os.makedirs(case, exist_ok=True)
    write_starter_deck(deck, os.path.join(case, f"{deck.name}_0000.rad"))
    write_engine_deck(deck, os.path.join(case, f"{deck.name}_0001.rad"))
    env = inst.env()
    r = _run([inst.starter, "-i", f"{deck.name}_0000.rad", "-np", "1"], case, env, log)
    starter_listing = r.stdout
    if r.returncode != 0 or not _finished(r.stdout):
        raise RuntimeError(f"OpenCourant starter failed (exit code {r.returncode}): "
                           f"{_errors(r.stdout) or r.stderr.strip() or 'see the starter listing'}")
    r = _run([inst.engine, "-i", f"{deck.name}_0001.rad"], case, env, log)
    if r.returncode != 0 or not _finished(r.stdout):
        raise RuntimeError(f"OpenCourant engine failed (exit code {r.returncode}): "
                           f"{_errors(r.stdout) or r.stderr.strip() or 'see the engine listing'}")
    result: dict[str, Any] = {"th": None, "frames": [], "log": log, "warnings": _warnings(starter_listing)}
    if inst.th_to_csv is None or inst.anim_to_vtk is None:
        raise RuntimeError("The OpenCourant release has no th_to_csv / anim_to_vtk converters in its exec folder.")
    th = os.path.join(case, f"{deck.name}T01")
    if not os.path.isfile(th):
        raise RuntimeError(f"The engine wrote no time history ({deck.name}T01) in {case}.")
    r = _run([inst.th_to_csv, f"{deck.name}T01"], case, env, log)
    csvs = sorted(fn for fn in os.listdir(case) if fn.lower().endswith(".csv"))
    if not csvs:
        raise RuntimeError(f"th_to_csv wrote no CSV file (exit code {r.returncode}).")
    result["th"] = parse_th_csv(os.path.join(case, csvs[0]))
    anims = sorted(fn for fn in os.listdir(case) if re.fullmatch(rf"{re.escape(deck.name)}A\d+", fn))
    for fn in anims:
        vtk = os.path.join(case, fn + ".vtk")
        _run([inst.anim_to_vtk, fn], case, env, log, stdout_to=vtk)
        result["frames"].append(parse_vtk(vtk))
    if not result["frames"]:
        raise RuntimeError(f"The engine wrote no animation frame ({deck.name}A001 ...) in {case}.")
    return result


def _finished(listing: str) -> bool:
    """The program ended by itself with no error: its closing banner is NORMAL TERMINATION, or TERMINATION WITH
    WARNING (the starter says so when it has warnings), and the count of errors is 0."""
    counts = [int(n) for n in re.findall(r"(\d+)\s+ERROR\(S\)", listing)]
    ok = "NORMAL TERMINATION" in listing or "TERMINATION WITH WARNING" in listing
    return ok and "ERROR TERMINATION" not in listing and all(n == 0 for n in counts)


def _warnings(listing: str) -> list[str]:
    return list(dict.fromkeys(ln.strip() for ln in listing.splitlines()
                              if "WARNING" in ln.upper() and "WARNING(S)" not in ln.upper()
                              and "TERMINATION WITH WARNING" not in ln.upper()))


def _errors(listing: str) -> str:
    lines = [ln.strip() for ln in listing.splitlines() if "ERROR" in ln.upper() and ln.strip()]
    return "; ".join(dict.fromkeys(lines))[:600]


# --------------------------------------------------------------------------- converted output

def parse_th_csv(path: str) -> dict[str, np.ndarray]:
    """The time history written by ``th_to_csv``: ``{column name: array}``, the first column being the time."""
    with open(path, "r", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    return _table(lines)


def _table(lines: list[str]) -> dict[str, np.ndarray]:
    import csv
    rows = list(csv.reader(lines))
    if not rows or not rows[0] or rows[0][0].strip().lower() != "time":
        raise ValueError("a th_to_csv file starts with a header row whose first column is time")
    names = [c.strip() for c in rows[0]]
    while names and not names[-1]:
        names.pop()
    data = []
    for r in rows[1:]:
        vals = [c for c in r[:len(names)] if c.strip() != ""]
        if len(vals) != len(names):
            raise ValueError(f"a th_to_csv row has {len(vals)} values for {len(names)} columns: {r[:3]}...")
        data.append([float(c) for c in vals])
    arr = np.asarray(data, float).reshape(len(data), len(names))
    return {n: arr[:, i] for i, n in enumerate(names)}


def energies(th: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``t``, ``Eint``, ``Ekin`` and ``Etot`` = Eint + Ekin from a parsed time history.  Hourglass energy is a
    separate item of the solver's balance and plastic work is already part of the internal energy, so neither is
    added; both are returned for inspection.  ``Etot_solver`` is the solver's own total, which th_to_csv writes in
    the last column, the one with no name (``NO NAME``): None when the file has no such column.  It sums every energy
    of the solver's balance (hourglass, contact, external work ...), so it differs from ``Etot`` where such a term is
    not zero."""
    eint, ekin = th["INTERNAL ENERGY"], th["KINETIC ENERGY"]
    return {"t": th["time"], "Eint": eint, "Ekin": ekin, "Etot": eint + ekin, "Etot_solver": th.get("NO NAME"),
            "Ehg": th.get("HOURGLASS ENERGY", np.zeros_like(eint)), "Eplast": th.get("PLASTIC WORK", np.zeros_like(eint))}


def parse_vtk(path: str) -> dict[str, Any]:
    """One legacy ASCII VTK file written by ``anim_to_vtk``.

    Returns ``{"time", "cycle", "points" (N, 3), "cells" (list of index lists), "types", "point": {name: array},
    "cell": {name: array}}``; vector fields are (N, 3).  Raises ``ValueError`` on anything that is not that
    format, and on a field with fewer values than it declares."""
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    if len(lines) < 4 or not lines[0].startswith("# vtk DataFile") or lines[2].strip().upper() != "ASCII":
        raise ValueError(f"{path} is not a legacy ASCII VTK file")
    tok = " ".join(lines[3:]).split()
    pos = 0

    def take(n: int = 1) -> list[str]:
        nonlocal pos
        if pos + n > len(tok):
            raise ValueError(f"{path}: ends before the data it declares")
        pos += n
        return tok[pos - n:pos]

    def floats(n: int) -> np.ndarray:
        return np.asarray([float(x) for x in take(n)], float)

    out: dict[str, Any] = {"time": 0.0, "cycle": 0, "points": np.zeros((0, 3)), "cells": [], "types": np.zeros(0, int),
                           "point": {}, "cell": {}}
    where = None
    n_data = 0
    while pos < len(tok):
        key = take()[0].upper()
        if key in ("DATASET", "ASCII"):
            if key == "DATASET":
                take()
        elif key == "FIELD":
            take(1)
            for _ in range(int(take()[0])):
                name, ncomp, ntup, _dt = take(4)
                vals = floats(int(ncomp) * int(ntup))
                if name.upper() == "TIME":
                    out["time"] = float(vals[0])
                elif name.upper() == "CYCLE":
                    out["cycle"] = int(vals[0])
        elif key == "POINTS":
            n = int(take()[0]); take()
            out["points"] = floats(3 * n).reshape(n, 3)
        elif key == "CELLS":
            n, size = int(take()[0]), int(take()[0])
            flat = [int(x) for x in take(size)]
            k, cells = 0, []
            for _ in range(n):
                m = flat[k]
                cells.append(flat[k + 1:k + 1 + m])
                k += 1 + m
            out["cells"] = cells
        elif key == "CELL_TYPES":
            n = int(take()[0])
            out["types"] = np.asarray([int(x) for x in take(n)], int)
        elif key in ("POINT_DATA", "CELL_DATA"):
            where = "point" if key == "POINT_DATA" else "cell"
            n_data = int(take()[0])
        elif key == "SCALARS":
            if where is None:
                raise ValueError(f"{path}: SCALARS before POINT_DATA / CELL_DATA")
            name, _dt = take(2)
            ncomp = 1
            if tok[pos].upper() != "LOOKUP_TABLE":
                ncomp = int(take()[0])
            take(2)                                               # LOOKUP_TABLE default
            vals = floats(n_data * ncomp)
            out[where][name] = vals if ncomp == 1 else vals.reshape(n_data, ncomp)
        elif key == "VECTORS":
            if where is None:
                raise ValueError(f"{path}: VECTORS before POINT_DATA / CELL_DATA")
            name, _dt = take(2)
            out[where][name] = floats(3 * n_data).reshape(n_data, 3)
        else:
            raise ValueError(f"{path}: unknown VTK keyword {key!r}")
    return out


# --------------------------------------------------------------------------- from the Studio model to a deck

SUPPORTED_FEATURES = {"solid.lemm", "solid.init", "solid.free", "solid.fixed", "solid.initvel", "solid.binitvel"}
# gmsh element type -> (deck element kind, dimension)
_MESH_KINDS = {2: ("shell", 2), 3: ("shell", 2), 9: ("shell", 2), 4: ("tetra4", 3), 11: ("tetra4", 3), 5: ("brick", 3)}


def _linear_cells(gt: int, conn: np.ndarray) -> np.ndarray:
    """Linear cells of one block of mesh elements, with every mesh node kept: a 6-node triangle becomes 4 triangles
    and a 10-node tetrahedron 8 tetrahedra (the splitting NASTRAN-95 uses too); a triangle repeats its last node,
    the way the solver wants a 3-node shell; tetrahedra are given positive volume."""
    from .nastran.deck import TET10_SPLIT, TRI6_SPLIT
    conn = np.asarray(conn, int)
    if gt == 2:
        return np.column_stack([conn, conn[:, 2]])
    if gt == 9:
        return np.vstack([np.column_stack([conn[:, list(s)], conn[:, s[2]]]) for s in TRI6_SPLIT])
    if gt in (4, 11):
        tets = conn if gt == 4 else np.vstack([conn[:, list(s)] for s in TET10_SPLIT])
        return tets
    return conn


def _orient_tets(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    tets = tets.copy()
    p = nodes[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    flip = vol < 0
    tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()
    return tets


_GMSH_NAMES = {1: "2-node line", 8: "3-node line", 9: "6-node triangle", 10: "9-node quadrilateral",
               16: "8-node quadrilateral", 11: "10-node tetrahedron", 17: "20-node hexahedron",
               12: "27-node hexahedron", 6: "prism", 18: "quadratic prism", 7: "pyramid", 14: "pyramid"}


def _fail(msg: str):
    raise OpenCourantRefusal(msg + " Choose Elmer as the solver backend for this study.")


def _only_step(study):
    """The study's one enabled step, which must be an Explicit Dynamics step (``study_steps`` of the builder lists the
    other kinds only)."""
    from ..nodes import STEP_KINDS
    steps = [c for c in study.children if c.kind in STEP_KINDS and c.enabled]
    if len(steps) != 1 or steps[0].kind != "study.explicit":
        _fail(f"{study.label} must have exactly one enabled step, an Explicit Dynamics one: OpenCourant solves "
              f"nothing else.")
    if str(steps[0].get("initsol", "") or ""):
        _fail(f"{steps[0].label} takes its initial values from another study's solution.")
    return steps[0]


def check_model(model, study) -> str | None:
    """The reason the OpenCourant backend cannot solve this model and study, or None."""
    from ..builder import physics_nodes, study_sweep
    from ..model import is_axisymmetric
    from ..physics import COUPLINGS, FEATURES, physics_def
    try:
        _only_step(study)
        if study_sweep(study) is not None:
            _fail("A Parametric Sweep is not mapped to OpenCourant.")
        comps = model.components()
        if len(comps) != 1:
            _fail(f"The model has {len(comps)} components; OpenCourant solves one.")
        comp = comps[0]
        with model.scoped(comp):
            if is_axisymmetric(comp):
                _fail("2D axisymmetric components are not mapped to OpenCourant.")
            active = [ph for ph in physics_nodes(model, comp) if ph.enabled]
            if len(active) != 1 or physics_def(active[0].kind).id != "solid":
                _fail("OpenCourant solves one Solid Mechanics interface and nothing else.")
            for f in active[0].children:
                if f.enabled and f.kind == "solid.init" and any(str(f.get(f"u{c}", "0")).strip() not in ("", "0")
                                                                for c in "xyz"):
                    _fail(f"{f.label} sets an initial displacement; initial velocity is the only initial state "
                          f"OpenCourant takes.")
                if not f.enabled or f.kind in SUPPORTED_FEATURES:
                    continue
                if f.kind in FEATURES and FEATURES[f.kind].section == "post":
                    continue
                _fail(f"{f.label} is not mapped to OpenCourant: only Linear Elastic Material, Fixed Constraint "
                      f"and Initial Velocity are.")
            mp = comp.child("multiphysics")
            for c in (mp.children if mp is not None and mp.enabled else []):
                if c.enabled and c.kind in COUPLINGS:
                    _fail(f"{c.label} is a multiphysics coupling.")
    except OpenCourantRefusal as exc:
        return str(exc)
    return None


def _number(text: str, model, what: str) -> float:
    from .. import units
    try:
        return float(np.real(units.evaluate(str(text), model.parameters(None))))
    except Exception as exc:
        raise OpenCourantRefusal(f"{what}: cannot evaluate {text!r} ({exc}).") from exc


def _velocity(text, model, sdim: int):
    toks = re.sub(r"[\[\],;]", " ", str(text or "")).split()
    if not toks:
        return None
    if len(toks) != sdim:
        raise OpenCourantRefusal(f"The initial velocity needs {sdim} components (vx vy{' vz' if sdim == 3 else ''}) "
                                 f"in m/s, not {len(toks)}.")
    v = [_number(t, model, "Initial velocity") for t in toks] + [0.0] * (3 - sdim)
    return (v[0], v[1], v[2])


def _feature_velocity(f, model, sdim: int) -> tuple[float, float, float]:
    comps = [_number(str(f.get(f"v{c}", "0") or "").strip() or "0", model, f"{f.label} (v{c})")
             for c in "xyz"[:sdim]]
    comps += [0.0] * (3 - sdim)
    return (comps[0], comps[1], comps[2])


def _entity_nodes(f, table: dict, kind_word: str) -> np.ndarray:
    sel = f.selection
    ents = [] if sel is None else sel.resolve(table)
    ids: set[int] = set()
    for e in ents:
        for _gt, conn in table[e]:
            ids.update(int(i) for i in np.asarray(conn).ravel())
    if not ids:
        raise OpenCourantRefusal(f"{f.label} selects no {kind_word} of the mesh.")
    return np.array(sorted(ids), int)


def plan_deck(model, study, mesh) -> Deck:
    """The deck for the (only) Explicit Dynamics step of ``study`` on ``mesh``, from the Solid Mechanics interface of
    the (only) component: its Linear Elastic Material per domain, its Fixed Constraints, and the step's end time,
    output interval, initial velocity and optional yield stress."""
    from ..builder import physics_nodes
    reason = check_model(model, study)
    if reason:
        raise OpenCourantRefusal(reason)
    step = _only_step(study)
    comp = model.component
    ph = next(p for p in physics_nodes(model, comp) if p.enabled)
    sdim = int(getattr(mesh, "sdim", 3))
    scale = float(getattr(mesh, "scale", 1.0))
    nodes = np.asarray(mesh.nodes, float) * scale
    if sdim == 2:
        nodes = nodes.copy()
        nodes[:, 2] = 0.0
    plane_strain = sdim == 2 and ph.get("plane", "strain") != "stress"
    yield_stress = _number(step.get("yield_stress", "") or "0", model, "Yield stress")
    hardening = _number(step.get("hardening", "") or "0", model, "Hardening modulus")
    if plane_strain and yield_stress > 0:
        raise OpenCourantRefusal(
            "A Yield stress with the Plane strain 2D approximation is not mapped: plane strain is reproduced by "
            "changing E and the Poisson's ratio of an elastic plane stress shell, which does not give the plastic "
            "response of plane strain. Set the 2D approximation of Solid Mechanics to Plane stress, or use a 3D "
            "model. Choose Elmer as the solver backend for this study.")
    if yield_stress < 0 or hardening < 0:
        raise OpenCourantRefusal("The yield stress and the hardening modulus cannot be negative.")
    if hardening > 0 and yield_stress == 0:
        raise OpenCourantRefusal("A hardening modulus needs a yield stress.")

    mats = comp.child("materials")
    parts: list[PartSpec] = []
    for dom, blocks in mesh.bulk.items():
        mat_vals: dict = {}
        for mn in (mats.children if mats else []):
            if mn.enabled and mn.kind == "material" and (mn.selection is None or mn.selection.all
                                                         or dom in mn.selection.entities):
                mat_vals = mn.get("values") or {}
                break
        lemm = next((f for f in ph.children if f.enabled and f.kind == "solid.lemm"
                     and (f.selection is None or f.selection.all or dom in f.selection.entities)), None)
        if lemm is None:
            raise OpenCourantRefusal(f"Domain {dom} has no Linear Elastic Material.")
        vals = {}
        for key, default in (("E", "2.0e11"), ("nu", "0.3"), ("rho", "7850")):
            src = lemm.get(f"{key}_src", "mat")
            vals[key] = _number(lemm.get(key, default) if src == "user" else mat_vals.get(key, default),
                                model, f"{lemm.label} ({key})")
        E, nu, rho = vals["E"], vals["nu"], vals["rho"]
        if E <= 0 or rho <= 0 or not (-1 < nu < 0.5):
            raise OpenCourantRefusal(f"Domain {dom}: Young's modulus, density and Poisson's ratio must be positive, "
                                     f"positive and between -1 and 0.5 (got E={E:g}, rho={rho:g}, nu={nu:g}).")
        if plane_strain:                 # a plane-stress shell with these constants has the in-plane response of plane strain
            # (the converted ratio nu/(1-nu) is 0.5 or more from nu = 1/3 up; that is fine for a plane stress law, which
            # only needs it below 1, and test_plane_strain_wave_speed runs it at nu = 0.4)
            E, nu = E / (1 - nu * nu), nu / (1 - nu)
        material = Material(rho, E, nu, yield_stress, hardening)
        by_kind: dict[str, list] = {}
        for gt, conn in blocks:
            if gt not in _MESH_KINDS or _MESH_KINDS[gt][1] != sdim:
                what = _GMSH_NAMES.get(gt, f"type {gt}")
                raise OpenCourantRefusal(
                    f"The mesh has {what} elements, which are not mapped to OpenCourant: use triangles or "
                    f"quadrilaterals (2D), or tetrahedra or 8-node hexahedra (3D).")
            kind = _MESH_KINDS[gt][0]
            cells = _linear_cells(gt, conn)
            if kind == "tetra4":
                cells = _orient_tets(nodes, cells)
            by_kind.setdefault(kind, []).append(cells)
        for kind, lst in by_kind.items():
            parts.append(PartSpec(f"domain {dom}", kind, np.vstack(lst), material))

    fixed = []
    for f in ph.children:
        if not (f.enabled and f.kind == "solid.fixed"):
            continue
        ids: set[int] = set()
        sel = f.selection
        ents = [] if sel is None else (sorted(mesh.bnd) if sel.all else [e for e in sel.entities if e in mesh.bnd])
        for e in ents:
            for _gt, conn in mesh.bnd[e]:
                ids.update(int(i) for i in np.asarray(conn).ravel())
        if sel is not None and not sel.all:
            for e in sel.entities:
                if e in getattr(mesh, "point_nodes", {}) and e not in mesh.bnd:
                    ids.add(int(mesh.point_nodes[e]))
        if not ids:
            raise OpenCourantRefusal(f"{f.label} selects no boundary of the mesh.")
        fixed.append(("111", "111", np.array(sorted(ids), int)))
    dom_vels = [(_feature_velocity(f, model, sdim), _entity_nodes(f, mesh.bulk, "domain"))
                for f in ph.children if f.enabled and f.kind == "solid.initvel"]
    bnd_vels = [(_feature_velocity(f, model, sdim), _entity_nodes(f, mesh.bnd, "boundary"))
                for f in ph.children if f.enabled and f.kind == "solid.binitvel"]
    velocities = dom_vels + bnd_vels
    end_time = _number(step.get("end_time", "1"), model, "End time")
    interval = _number(step.get("output_interval", "0.1"), model, "Output interval")
    if end_time <= 0 or interval <= 0:
        raise OpenCourantRefusal("The end time and the output interval must be positive.")
    if end_time / interval > 2000:
        raise OpenCourantRefusal(f"{end_time / interval:.0f} output frames are asked for; at most 2000.")
    min_dt = _number(step.get("min_dt", "") or "0", model, "Minimum time step")
    return Deck(nodes, parts, end_time, interval, fixed, _velocity(step.get("initial_velocity", ""), model, sdim),
                membrane=sdim == 2, min_dt=min_dt, title=f"{study.label}", velocities=velocities)


# --------------------------------------------------------------------------- the study runner entry point

class OpCourantStudy:
    """Counterpart of NastranStudy: mesh -> deck -> starter/engine -> converters -> Studio solution folder."""

    def __init__(self, r, inst: OpenCourantInstall | None = None):
        self.r = r
        self.inst = inst or find_opencourant()

    def run(self) -> list[str]:
        import time
        from ..study_runner import StudyCancelled, component_dir
        r = self.r
        reason = check_model(r.model, r.study)
        if reason:
            raise OpenCourantRefusal(reason)
        if self.inst is None:
            raise RuntimeError("OpenCourant was not found. Install a release of OpenCourant (or OpenRadioss) and set "
                               "OPENCOURANT_PATH to its folder (the one that holds exec/starter_*).")
        sdir = r.study_dir()
        if os.path.isdir(sdir):
            shutil.rmtree(sdir, ignore_errors=True)
        os.makedirs(sdir, exist_ok=True)
        comp = r.model.component
        step = _only_step(r.study)
        t0 = time.time()
        r.emit("message", f"Solver backend: {self.inst.describe()}")
        if r._stop.is_set():
            raise StudyCancelled()
        from ..meshing import build_mesh
        with r.model.scoped(comp):
            r.emit("progress", (0.0, "Meshing"))
            mesh = build_mesh(r.model, None, inst=getattr(r, "inst", None))
            mesh.comp_tag = comp.tag
            r.emit("mesh", mesh)
            deck = plan_deck(r.model, r.study, mesh)
            folder = os.path.join(component_dir(r.model, sdir, comp.tag), "sol_0_0")
            case = os.path.join(folder, "opencourant")
            r.emit("message", f"{step.label}: running OpenCourant starter and engine...")
            r.emit("progress", (0.2, "Solving"))
            log: list[str] = []
            try:
                res = run_case(self.inst, case, deck, log)
            finally:
                for chunk in log:
                    for line in str(chunk).splitlines():
                        r.emit("log", line)
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "solver.log"), "w", errors="replace") as f:
                    f.write("\n".join(str(c) for c in log))
            if r._stop.is_set():
                raise StudyCancelled()
            self._write_solution(folder, mesh, deck, res, step, t0)
        r.folders.append(folder)
        r.emit("progress", (1.0, "Done"))
        r.emit("message", f"Solution time: {time.time() - t0:.1f} s")
        return r.folders

    def _write_solution(self, folder, mesh, deck, res, step, t0):
        import time
        from ..results import Topology, topology_to_npz, write_solution_meta
        r = self.r
        n = len(mesh.nodes)
        sdim = int(getattr(mesh, "sdim", 3))
        times = []
        os.makedirs(os.path.join(folder, "results"), exist_ok=True)
        for k, fr in enumerate(res["frames"], start=1):
            pt = {}
            ids = np.asarray(fr["point"]["NODE_ID"], int) - 1
            if ids.min() < 0 or ids.max() >= n:
                raise RuntimeError("An animation frame refers to a node the mesh does not have.")
            for name, key in (("displacement", "Displacement"), ("velocity", "Velocity")):
                a = np.zeros((n, 3))
                a[ids] = fr["point"][key]
                pt[name] = a
            for name, a in (("u", pt["displacement"][:, 0]), ("v", pt["displacement"][:, 1]),
                            ("w", pt["displacement"][:, 2])):
                pt[name] = a
            pt["disp_mag"] = np.linalg.norm(pt["displacement"], axis=1)
            pt["vel_mag"] = np.linalg.norm(pt["velocity"], axis=1)
            for name, key in (("vonmises", "3DELEM_Von_Mises"), ("plastic_strain", "3DELEM_Plastic_Strain"),
                              ("vonmises", "SHELL_Von_Mises"), ("plastic_strain", "SHELL_Plastic_Strain")):
                if key in fr["cell"] and name not in pt:
                    acc, cnt = np.zeros(n), np.zeros(n)
                    for cell, val in zip(fr["cells"], fr["cell"][key]):
                        for p in cell:
                            acc[ids[p]] += val
                            cnt[ids[p]] += 1
                    pt[name] = np.divide(acc, cnt, out=np.zeros(n), where=cnt > 0)
            g = Topology(mesh_result=mesh).bulk_grid()
            for key, a in pt.items():
                g.point_data[key] = np.asarray(a, float)
            g.save(os.path.join(folder, "results", f"case_t{k:04d}.vtu"), binary=True)
            times.append(float(fr["time"]))
        topology_to_npz(mesh, os.path.join(folder, "mesh.npz"))
        en = energies(res["th"])
        meta = {
            "kind": "study.time", "times": times, "tunit": "s", "freqs": [], "neig": 0, "warnings": list(res.get("warnings", [])),
            "physics": [ph.tag for ph in r.model.component.children if ph.kind == "physics.solid"],
            "axi": False, "catalog": [], "var_domains": {}, "backend": "opencourant",
            "opencourant": {"version": self.inst.version, "end_time": deck.end_time, "frames": len(times),
                            "energy": {"t": en["t"].tolist(), "Eint": en["Eint"].tolist(), "Ekin": en["Ekin"].tolist(),
                                       "Etot": en["Etot"].tolist()}},
            "mesh_stats": getattr(mesh, "stats", {}), "comp": r.model.component.tag, "xrefs": {}, "eigen": [],
            "sweep_param": None, "sweep_value": None, "sweep_params": {}, "step_index": 0, "sweep_index": 0,
            "returncode": 0, "elapsed": time.time() - t0, "status": "converged", "diagnostics": [],
            "params": dict(r.model.parameters(None)),
        }
        meta["selections"] = {nd.tag: list(nd.selection.entities) for nd in r.model.root.walk()
                              if nd.selection is not None and nd.selection.named}
        for tag, (_lvl, ents) in getattr(mesh.geometry, "named", {}).items():
            meta["selections"].setdefault(tag, [int(e) for e in ents])
        write_solution_meta(folder, meta)
        with open(os.path.join(folder, "model.json"), "w") as f:
            f.write(r.model.to_json())
