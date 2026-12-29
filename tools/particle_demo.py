"""Reproduce the cylinder pathline demonstration, with an optional existing solution (no solver rerun).

    .venv/bin/python tools/particle_demo.py --output /tmp/particle-demo
    .venv/bin/python tools/particle_demo.py --transient --output /tmp/particle-transient
    .venv/bin/python tools/particle_demo.py --solution /path/to/sol_0_0 --output /tmp/particle-existing
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elmerstudio.core import builder as B, project  # noqa: E402
from elmerstudio.core.elmer import find_elmer  # noqa: E402
from elmerstudio.core.examples import particle_cylinder  # noqa: E402
from elmerstudio.core.nodes import bind_results  # noqa: E402
from elmerstudio.core.particle_nodes import configuration, input_signature, source_digest  # noqa: E402
from elmerstudio.core.particles import make_release, trace  # noqa: E402
from elmerstudio.core.results import Solution  # noqa: E402
from elmerstudio.core.study_runner import StudyRunner  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory (must not exist)")
    parser.add_argument("--solution", type=Path, help="Existing cylinder solution folder; never rerun Elmer")
    parser.add_argument("--transient", action="store_true", help="Short transient start-up, not a shedding benchmark")
    parser.add_argument("--particles", type=int, default=100)
    args = parser.parse_args()
    if args.particles <= 0:
        parser.error("--particles must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    model = particle_cylinder()
    study = model.studies()[0]
    node = model.results.child("results.particles")
    node.props["count"] = args.particles
    work = args.output / "work"
    if args.transient:
        study.remove(B.study_steps(study)[0])
        model.create("study.time", study, times="range(0,0.2,1)")
    if args.solution:
        folder = work / study.tag / "sol_0_0"
        shutil.copytree(args.solution, folder)
    else:
        installation = find_elmer()
        if installation is None:
            parser.error("ElmerSolver not found; supply --solution to trace a previously computed cylinder dataset")
        folder = Path(StudyRunner(model, study, str(work), installation).run()[-1])
    sol = bind_results(model, Solution(str(folder)))
    if sol.kind == "study.time":
        node.props["start"] = str(sol.meta["times"][0])
    field, release_kwargs, settings = configuration(model, node, sol)
    release = make_release(field, **release_kwargs)
    result = trace(field, release, settings)
    ds = model.by_tag(node.get("data"))
    result.metadata.update(input_signature=input_signature(model, node, ds), source_digest=source_digest(sol))
    out = work / "particle_tracing" / node.tag
    out.mkdir(parents=True)
    result.save(out / "trace.npz")
    mesh = field.grid.copy()
    mesh.point_data["background"] = sol.evaluate(node.get("background"), len(sol.frames) - 1)
    mesh.save(out / "mesh.vtu")
    (out / "meta.json").write_text(json.dumps({"kind": "particle_tracing"}), encoding="utf-8")
    result.export_csv(args.output / "trajectories.csv")
    result.polydata().save(args.output / "trajectories.vtp")
    project.save(model, str(args.output / "particle_cylinder.esm"), str(work))
    statistics = result.statistics()
    print(json.dumps({"model": str(args.output / "particle_cylinder.esm"),
                      "particles": len(result.trajectories), "mesh_cells": field.grid.n_cells,
                      "samples": sum(len(p.time) for p in result.trajectories),
                      "tracking_seconds": result.metadata["duration_s"],
                      "statuses": statistics["counts"], "outlet_recovery": statistics["outlet_recovery_fraction"],
                      "conditional_mean_residence_time_s": statistics["mean"]}, indent=2))


if __name__ == "__main__":
    main()
