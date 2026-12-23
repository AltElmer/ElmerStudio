#!/usr/bin/env python
"""Solve the example models with pdae-asymp (Taylor polynomials, no mesh) and compare with closed forms, and with Elmer
where it is installed.

    python examples/pdae/run.py [name ...] [--elmer] [--save]

Without names all models are solved.  --save writes <name>.esm, to open in Elmer Studio, next to this file.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

from models import MODELS

from elmerstudio.core import project
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner


def solve(model, backend, folder, inst=None):
    study = model.studies()[0]
    study.props["backend"] = backend
    t0 = time.time()
    folders = StudyRunner(model, study, folder, inst).run()
    return bind_results(model, Solution(folders[0])), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help=", ".join(MODELS))
    ap.add_argument("--elmer", action="store_true", help="solve with Elmer as well")
    ap.add_argument("--save", action="store_true", help="write <name>.esm next to this file")
    a = ap.parse_args()
    unknown = [n for n in a.names if n not in MODELS]
    if unknown:
        ap.error(f"no model {unknown[0]} (there are: {', '.join(MODELS)})")
    inst = None
    if a.elmer:
        from elmerstudio.core.elmer import find_elmer
        inst = find_elmer()
        if inst is None:
            print("Elmer was not found")
            return 1
    for name in a.names or MODELS:
        model, checks = MODELS[name]()
        print(f"\n{name}: {' '.join(MODELS[name].__doc__.split())}")
        work = project.new_workdir()
        try:
            s, sec = solve(model, "pdae", work)
            if a.save:
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.esm")
                project.save(model, path, work)
            other = None
            if inst is not None:
                other, sec2 = solve(MODELS[name]()[0], "elmer", os.path.join(work, "elmer"), inst)
            d = s.meta["pdae"]
            print(f"  pdae-asymp: {s.meta['status']}, estimated relative error {d['estimated_error']:.1e}, degree {d['degree']}, "
                  f"{d['coefficients']} coefficients, {sec:.0f} s")
            if other is not None:
                print(f"  Elmer: {len(other.topo.nodes)} nodes, {sec2:.0f} s")
            for what, unit, how, exact in checks:
                row = f"  {what:38s} {how(s):.9g} {unit}"
                if exact is not None:
                    row += f"   exact {exact:.9g}"
                if other is not None:
                    row += f"   Elmer {how(other):.9g}"
                print(row)
        finally:
            project.discard_workdir(work)
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
