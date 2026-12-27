"""``python -m elmerstudio apdl model.inp``: run, check or translate an APDL input file.

Exit codes: 0 done, 1 the input has errors or a solve failed, 2 wrong usage."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import TARGETS, commands, run_file


def coverage() -> dict[str, int]:
    out: dict[str, int] = {}
    for states in commands.table().values():
        for k, names in states.items():
            out[k] = out.get(k, 0) + len(names)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="elmerstudio apdl", description="Run an APDL input file (.inp, .mac, .cdb)")
    ap.add_argument("file", nargs="?", help="the input file")
    ap.add_argument("--target", choices=TARGETS, default="elmer", help="the solver that SOLVE uses (default: elmer)")
    ap.add_argument("--out", help="run folder (default: <file>_run next to the input)")
    ap.add_argument("--check", action="store_true", help="read and translate the input, but do not solve")
    ap.add_argument("--param", action="append", default=[], metavar="K=V", help="set a parameter before the first line")
    ap.add_argument("--allow-sys", action="store_true",
                    help="carry out /SYS and /SYP: the input file may then run any program on this computer")
    ap.add_argument("--save", action="append", default=[], metavar="FILE",
                    help="write the model after the run: .cdb, .msh, .unv, .vtk, .bdf, .step, .brep, .iges, or a folder for an Elmer mesh")
    ap.add_argument("--json", help="write the diagnostics and a summary of the results to this file")
    ap.add_argument("--commands", action="store_true", help="list what is done with every APDL command, and stop")
    args = ap.parse_args(argv)
    if args.commands:
        for g, states in commands.table().items():
            for k, names in states.items():
                print(f"{g} - {k} ({len(names)}): {' '.join(names)}")
        print("total:", ", ".join(f"{k} {n}" for k, n in coverage().items()))
        return 0
    if not args.file or not os.path.isfile(args.file):
        print(f"no such file: {args.file}" if args.file else "no input file given", file=sys.stderr)
        return 2
    par = {}
    for item in args.param:
        k, eq, v = item.partition("=")
        if not eq:
            print(f"--param must be K=V, not {item}", file=sys.stderr)
            return 2
        try:
            par[k.strip()] = float(v)
        except ValueError:
            par[k.strip()] = v
    out = args.out or os.path.splitext(os.path.abspath(args.file))[0] + "_run"
    s = run_file(args.file, out, args.target, print, args.check, args.allow_sys, parameters=par, save=args.save)
    if s.ignored:
        print(" without effect on the results: " + ", ".join(sorted(s.ignored)))
    warnings = sum(d.severity == "warning" for d in s.diagnostics)
    print(f" {len(s.errors)} errors, {warnings} warnings, {len(s.solutions)} solutions; files in {out}")
    if args.json:
        doc = {"ok": not s.errors, "file": args.file, "target": args.target, "folder": out,
               "diagnostics": [vars(d) for d in s.diagnostics], "ignored": s.ignored,
               "solutions": [{"folder": r.folder, "time": r.time, "frequencies": r.freqs, "imbalance": r.imbalance}
                             for r in s.solutions],
               "parameters": {k: v for k, v in s.par.vars.items() if isinstance(v, (float, str))}}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
    return 1 if s.errors else 0
