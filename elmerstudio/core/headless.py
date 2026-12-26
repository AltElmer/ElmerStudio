"""Headless CLI: ``python -m elmerstudio run <model.esm|--example KEY> ...``.

Runs a study without opening the Qt main window, applies parameter overrides,
exports derived-value tables and plot images, and writes a structured JSON
summary of model metadata, solver status, derived values and result statistics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any

import numpy as np

from .backends import study_backend
from .elmer import find_elmer
from .examples import EXAMPLES
from .model import Model
from .project import discard_workdir, load as load_project, new_workdir
from .results import Solution
from .study_runner import StudyRunner, StudyRunError


class HeadlessError(RuntimeError):
    """Base error for headless CLI."""
    exit_code = 2  # usage / bad arguments


class SolverError(HeadlessError):
    """Solver did not converge or failed."""
    exit_code = 1


class InternalError(HeadlessError):
    """Unexpected internal error."""
    exit_code = 3


def _apply_params(model: Model, overrides: dict[str, str]) -> None:
    """Write *overrides* into the model's global ``params`` table so the SIF
    and mesh see them (mirrors the GUI parameter editor).

    Raises HeadlessError(exit_code=2) if *overrides* contains a parameter
    name that does not exist in the model's parameter table.
    """
    params = model.global_defs.child("params")
    if params is None:
        if not overrides:
            return
        raise HeadlessError("model has no parameter table; cannot apply overrides")
    table = list(params.props.get("table") or [])
    names = {str(row.get("name")) for row in table}
    for k, v in overrides.items():
        if k not in names:
            raise HeadlessError(f"unknown parameter '{k}' (available: {sorted(names)})")
        row = next(r for r in table if str(r.get("name")) == k)
        row["expr"] = str(v)
    params.props["table"] = table


def _load_source(source: str | None, example: str | None) -> tuple[Model, str, str | None]:
    """Return ``(model, workdir, source_path)``. *source_path* is None for examples."""
    if example:
        if example not in EXAMPLES:
            raise HeadlessError(f"unknown example '{example}' (try: {', '.join(sorted(EXAMPLES))})")
        entry = EXAMPLES[example]
        factory = entry[1] if isinstance(entry, tuple) else entry
        m = factory()
        return m, new_workdir(), None
    if not source:
        raise HeadlessError("no model file given (pass a .esm path or --example KEY)")
    if not os.path.isfile(source):
        raise HeadlessError(f"model file not found: {source}")
    if not source.lower().endswith(".esm"):
        raise HeadlessError(f"not an ElmerStudio model file (.esm): {source}")
    m, workdir = load_project(source)
    m.file_path = source
    return m, workdir, source


def _pick_study(model: Model, wanted: str | None):
    studies = model.studies()
    if not studies:
        raise HeadlessError("model has no study")
    if wanted:
        for s in studies:
            if s.tag == wanted or s.label == wanted:
                return s
        raise HeadlessError(f"study '{wanted}' not found (have: {[s.tag for s in studies]})")
    return studies[0]


def _derived_table(sol: Solution, errors: list[str] | None = None) -> tuple[list[str], list[list]]:
    """A small derived-values table for the solution's last frame, in COMSOL
    style: frame value plus mean/max/min/domain integral of the default field (the integral is in field unit times m^3, m^2 or m by dimension)."""
    exprs = [r for r in (sol.available() or [])]
    scalar = None
    for a, _l, _u, kind in exprs:
        if kind == "scalar":
            scalar = a
            break
    if scalar is None:
        scalar = "x"
    label, si = sol.describe(scalar)
    nf = len(sol.frames)
    cols = ["frame", "time", f"{label} mean", f"{label} max", f"{label} min", f"{label} integral"]
    rows = []
    for fi in range(nf):
        fr = sol.frames[fi]
        try:
            vals = sol.evaluate(scalar, fi)
            finite = vals[np.isfinite(vals)] if vals.size else np.array([float("nan")])
            mean = float(finite.mean()) if finite.size else float("nan")
            mx, mn = sol.maxmin(scalar, fi, "domain")
            integ = sol.integrate(scalar, fi, "domain")
        except Exception as exc:
            # no value rather than a made-up one: the row carries None (JSON null, an empty CSV cell) and the
            # reason goes to *errors*, which the JSON summary reports under derived.errors
            mean = mx = mn = integ = None
            if errors is not None:
                errors.append(f"frame {fi + 1}: {type(exc).__name__}: {exc}")
        t = fr.value
        rows.append([fi + 1, t, mean, mx, mn, integ])
    return cols, rows


def _finite(obj):
    """*obj* with every non-finite float replaced by None: JSON has no NaN or Infinity."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _write_json(obj: dict, dest: str | None) -> None:
    """The JSON document of a run: to the file *dest*, to stdout for ``-``. Without a destination a report with
    ``"ok": true`` goes to stdout and any other (usage or internal error, solver failure, not converged) to stderr,
    so that stdout carries results of converged runs only."""
    text = json.dumps(_finite(obj), indent=1, default=str, allow_nan=False)
    if dest and dest != "-":
        os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text, file=sys.stdout if dest == "-" or obj.get("ok") else sys.stderr)


def _export_table(cols, rows, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([("" if v is None or (isinstance(v, float) and v != v) else v) for v in row])


def _export_plot(sol: Solution, path: str) -> None:
    """Render the last frame's default scalar field to a PNG (off-screen).

    The off-screen flag is passed to this Plotter only; the pyvista ``OFF_SCREEN`` global is not touched.
    """
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=[700, 500])
    try:
        g = sol.bulk_grid()
        expr = None
        for a, _l, _u, kind in (sol.available() or []):
            if kind == "scalar":
                expr = a
                break
        if expr is not None:
            try:
                vals = sol.evaluate(expr, sol.frame_index("last"))
                g.point_data[expr] = vals
                pl.add_mesh(g, scalars=expr, show_scalar_bar=True)
            except Exception:
                pl.add_mesh(g, show_scalar_bar=False)
        else:
            pl.add_mesh(g, show_scalar_bar=False)
        pl.camera_position = "iso"
        pl.screenshot(path)
    finally:
        pl.close()


def run_headless(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="elmerstudio run", add_help=True)
    ap.add_argument("source", nargs="?", help="model file (.esm) to run")
    _EXAMPLE_LIST = object()  # sentinel: --example given without a value
    ap.add_argument("--example", nargs="?", const=_EXAMPLE_LIST, default=None,
                    help='run a built-in example instead of a .esm file (capacitor, busbar, ...). '
                         'Pass --example without a value to list them')
    ap.add_argument("--study", help="study tag/label to run (default: first study)")
    ap.add_argument("--param", action="append", default=[], metavar="K=V",
                    help="global parameter override (repeatable), e.g. --param V0=2[V]")
    ap.add_argument("--export", action="append", default=[], metavar="KIND:PATH",
                    help="export kind:path (table:<csv> or plot:<png>), repeatable")
    ap.add_argument("--json", help="write the structured JSON summary to this file (default: stdout; - is stdout too)")
    ap.add_argument("--keep", action="store_true",
                    help="keep the case folders listed under solve.folders (mesh, SIF, results, solver log); "
                         "they are deleted when the command ends otherwise")
    args = ap.parse_args(argv)

    if args.example is _EXAMPLE_LIST:
        print("Built-in examples: " + ", ".join(sorted(EXAMPLES)))
        return 0

    summary: dict[str, Any] = {"ok": False, "model": {}, "study": {}, "solve": {},
                               "derived": {"columns": [], "rows": []}, "exports": {}}
    summary["model"] = {"file": args.source, "example": args.example}   # what is known if loading fails
    workdir: str | None = None
    try:
        overrides: dict[str, str] = {}
        for item in args.param:
            if "=" not in item:
                raise HeadlessError(f"--param must be K=V, got: {item!r}")
            k, v = item.split("=", 1)
            overrides[k.strip()] = v.strip()
        # Validate every --export before anything is solved: a usage error must exit 2 at once, not after a
        # full solve (or as exit 3 on a machine without Elmer).
        exports: list[tuple[str, str]] = []
        for exp in args.export:
            if ":" not in exp:
                raise HeadlessError(f"--export must be KIND:PATH, got: {exp!r}")
            kind, path = (s.strip() for s in exp.split(":", 1))
            kind = {"csv": "table", "png": "plot"}.get(kind.lower(), kind.lower())
            if kind not in ("table", "plot"):
                raise HeadlessError(f"unknown --export kind '{kind}' (use table or plot)")
            if not path:
                raise HeadlessError(f"--export {kind}: no path given")
            # a missing folder must fail now (exit 2), not as exit 3 after the full solve
            parent = os.path.dirname(os.path.abspath(path))
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError as exc:
                raise HeadlessError(f"--export {kind}: cannot create the folder {parent}: {exc}") from None
            if os.path.isdir(path):
                raise HeadlessError(f"--export {kind}: {path} is a folder, not a file")
            exports.append((kind, path))

        model, workdir, source_path = _load_source(args.source, args.example)
        summary["model"] = {
            "label": model.root.label,
            "file": source_path,
            "example": args.example,
            "studies": [{"tag": s.tag, "label": s.label} for s in model.studies()],
            "params": dict(model.parameters()),
        }
        _apply_params(model, overrides)
        summary["model"]["params"] = dict(model.parameters())
        study = _pick_study(model, args.study)
        summary["study"] = {"tag": study.tag, "label": study.label}

        inst = find_elmer() if study_backend(study) == "elmer" else None
        try:
            folders = StudyRunner(model, study, workdir, inst).run()
        except StudyRunError as exc:
            summary["solve"] = {
                "status": exc.status,
                "folders": [exc.folder] if exc.folder else [],
                "frames": 0,
                "diagnostics": exc.diagnostics,
                "folders_kept": args.keep,
            }
            summary["ok"] = False
            _write_json(summary, args.json)
            return SolverError("solver run did not converge").exit_code

        if study_backend(study) == "optical":           # a Ray Tracing study: radiometric report, no Elmer fields
            from .ray_optics import load_result, report_rows
            # The production pointer deliberately does not advance for a preview or partial run.
            run_id = os.path.basename(folders[-1])
            result = load_result(model, workdir, study, run_id=run_id)
            rows = [[k, _finite(v) if isinstance(v, (int, float)) else str(v)] for k, v in report_rows(model, result)]
            preview = result.metadata["case"]["metadata"].get("preview", False)
            status = "cancelled" if result.metadata.get("cancelled") else ("preview" if preview else "completed")
            summary["solve"] = {"status": status, "run_id": run_id, "case_index": result.metadata["case_index"],
                                "folders": folders, "frames": 0, "diagnostics": None,
                                "folders_kept": args.keep}
            summary["derived"] = {"columns": ["Quantity", "Value"], "rows": rows, "errors": []}
            for kind, path in exports:
                if kind != "table":
                    raise HeadlessError("A ray tracing study exports its report as a table only.")
                _export_table(["Quantity", "Value"], rows, path)
                summary["exports"].setdefault(kind, []).append(path)
            summary["ok"] = status in ("completed", "preview")
            _write_json(summary, args.json)
            return 0 if summary["ok"] else SolverError("ray tracing was stopped").exit_code

        sols = [Solution(f) for f in folders]
        last = sols[-1]
        status = last.meta.get("status", "unknown")
        summary["solve"] = {
            "status": status,
            "folders": folders,
            "frames": len(last.frames),
            "diagnostics": last.meta.get("diagnostics"),
            "folders_kept": args.keep,
        }
        if last.meta.get("pdae"):               # a solver that estimates its own error (pdae-asymp)
            summary["solve"]["accuracy"] = {k: last.meta["pdae"].get(k) for k in ("estimated_error", "tolerance", "degree")}
        derr: list[str] = []
        cols, rows = _derived_table(last, derr)
        summary["derived"] = {"columns": cols, "rows": rows, "errors": derr}

        for kind, path in exports:
            if kind == "table":
                _export_table(cols, rows, path)
            else:
                _export_plot(last, path)
            summary["exports"].setdefault(kind, []).append(path)

        summary["ok"] = status == "converged"
        _write_json(summary, args.json)
        return 0 if summary["ok"] else SolverError("solver did not converge").exit_code
    except SystemExit:
        raise
    except HeadlessError as exc:
        err = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "model": summary.get("model", {}),
               "study": summary.get("study", {})}
        _write_json(err, args.json)
        return exc.exit_code
    except Exception as exc:
        err = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "model": summary.get("model", {}),
               "study": summary.get("study", {})}
        _write_json(err, args.json)
        return InternalError(str(exc)).exit_code
    finally:
        if workdir and not args.keep:
            discard_workdir(workdir)
