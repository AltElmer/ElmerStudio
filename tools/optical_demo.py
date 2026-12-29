"""Headless 3D CAD -> Elmer plug flow -> optics -> particle fluence -> saved Studio model.

Synthetic optical properties, not a validated disinfection reactor.
Usage: .venv/bin/python tools/optical_demo.py --output NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elmerstudio.core import builder as B, project  # noqa: E402
from elmerstudio.core.elmer import find_elmer  # noqa: E402
from elmerstudio.core.geometry import build_geometry  # noqa: E402
from elmerstudio.core.nodes import bind_results  # noqa: E402
from elmerstudio.core.optical_fields import OpticalExposure, add_exposure  # noqa: E402
from elmerstudio.core.optical_nodes import configuration as optical_configuration, input_signature as optical_signature  # noqa: E402
from elmerstudio.core.optics import solve  # noqa: E402
from elmerstudio.core.particle_nodes import configuration, input_signature, source_digest  # noqa: E402
from elmerstudio.core.particles import make_release, trace  # noqa: E402
from elmerstudio.core.results import Solution  # noqa: E402
from elmerstudio.core.study_runner import StudyRunner  # noqa: E402


def demo(output, packets=100000, threads=4):
    output = Path(output)
    if output.exists():
        raise ValueError("Demo output directory must not exist.")
    model = B.new_model("3D", ["spf"], "stationary")
    model.root.label = "Optical exposure verification channel"
    model.create("geom.block", model.component.child("geometry"), index=0, w="0.1", d="0.02", h="0.02")
    B.add_material(model, "Water, liquid", all_domains=True)
    model.component.child("mesh").props["size"] = "6"
    geo = build_geometry(model, display=False)
    inlet, outlet = geo.select("boundary", xmax=0), geo.select("boundary", xmin=0.1)
    walls = [b for b in geo.numbers["boundary"] if b not in inlet+outlet]
    physics = model.component.child("physics.spf")
    B.add_feature(model, physics, "spf.inlet", inlet, spec="field", ux="0.01", uy="0", uz="0")
    B.add_feature(model, physics, "spf.outlet", outlet)
    B.add_feature(model, physics, "spf.wall", walls, cond="slip")
    optical = model.create("results.optical", model.results, packets=packets, threads=threads, batches=16,
                           mesh_size=5, grid_shape="20 4 4")
    material = model.create("optical.material", optical, absorption="10",
                            provenance="Synthetic matched-index non-scattering verification liquid; not measured water")
    material.selection.all = True
    model.create("optical.source", optical, angular="collimated", position="1e-10 0 0", direction="1 0 0",
                 edge_u="0 0.02 0", edge_v="0 0 0.02", power="1")
    detector = model.create("optical.detector", optical)
    detector.selection.entities = outlet
    study = model.studies()[0]
    dataset = B.solution_dataset(model, study)
    tracer = model.create("results.particles", model.results, data=dataset.tag, count=100, distribution="flux",
                          max_time="12", max_step="0.2", optical_result=optical.tag, color="integral_optical_fluence")
    tracer.selection.entities = inlet
    model.create("particle.outlet", tracer).selection.entities = outlet
    model.create("particle.wall", tracer).selection.entities = walls
    case = optical_configuration(model, optical)
    optical_result = solve(case)
    optical_result.require_resolved()
    installation = find_elmer()
    if installation is None:
        raise RuntimeError("This end-to-end demonstration requires an installed ElmerSolver.")
    work = output/"work"
    folder = StudyRunner(model, study, str(work), installation).run()[-1]
    solution = bind_results(model, Solution(str(folder)))
    field, release, tracking = configuration(model, tracer, solution)
    particles = trace(field, make_release(field, **release), tracking)
    coupled = add_exposure(particles, {"optical_fluence": OpticalExposure(optical_result)})
    optical_dir = work/"optical"/optical.tag
    optical_dir.mkdir(parents=True)
    optical_result.metadata["input_signature"] = optical_signature(model, optical)
    optical_result.save(optical_dir/"result.npz")
    (optical_dir/"meta.json").write_text(json.dumps({"kind": "optical"}))
    case.save(output/"optical_case.npz")
    optical_result.export(output/"fluence.vtu")
    optical_result.export(output/"fluence.csv")
    optical_result.export_grid(output/"fluence_grid.vti")
    particle_dir = work/"particle_tracing"/tracer.tag
    particle_dir.mkdir(parents=True)
    coupled.metadata.update(input_signature=input_signature(model, tracer, dataset),
                            source_digest=source_digest(solution),
                            optical_kernel_sha256=optical_result.metadata["kernel_sha256"])
    coupled.save(particle_dir/"trace.npz")
    mesh = field.grid.copy()
    mesh.point_data["background"] = solution.evaluate("spf.U")
    mesh.save(particle_dir/"mesh.vtu")
    (particle_dir/"meta.json").write_text(json.dumps({"kind": "particle_tracing"}))
    coupled.export_csv(output/"trajectories.csv")
    coupled.polydata().save(output/"trajectories.vtp")
    dose = coupled.statistics(integral="optical_fluence")
    expected = (1/0.02**2)*(1-np.exp(-10*0.1))/(0.01*10)
    report = {"optics": optical_result.diagnostics(), "optical_cells": case.mesh.n_cells,
              "cfd_cells": field.grid.n_cells, "optical_seconds": optical_result.metadata["seconds"],
              "tracking_seconds": particles.metadata["duration_s"],
              "rtd": coupled.statistics(), "fluence_distribution": dose,
              "analytic_fluence_J_m2": expected,
              "mean_fluence_relative_error": abs(dose["mean"]/expected-1) if dose["mean"] else None,
              "assumptions": "Synthetic index-matched non-scattering liquid, plug flow/slip walls, "
                             "steady collimated 1 W illumination; no biological validation"}
    (output/"verification.json").write_text(json.dumps(report, indent=2))
    project.save(model, str(output/"optical_channel.esm"), str(work))
    if report["rtd"]["outlet_recovery_fraction"] != 1 or report["mean_fluence_relative_error"] > 0.04:
        raise AssertionError(f"Demonstration acceptance failed; inspect {output/'verification.json'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--packets", type=int, default=100000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(demo(args.output, args.packets, args.threads), indent=2))
