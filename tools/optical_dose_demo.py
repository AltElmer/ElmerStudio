"""Build a portable synthetic dose project and CSV/NPZ reports for all three modes."""
import argparse
from pathlib import Path

import numpy as np

from elmerstudio.core import builder, dose_nodes, project, ray_optics
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.particles import TraceResult, Trajectory
from elmerstudio.core.study_runner import StudyRunner


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = builder.new_model("3D", ["optics"], "raytrace")
    component = model.component
    geo_node = component.child("geometry")
    model.create("geom.block", geo_node, index=0, w="0.1", d="0.02", h="0.02")
    geo = build_geometry(model, display=False)
    physics = component.child("physics.optics")
    physics.child("optics.medium").props.update(src="user", n="1", absorption="8")
    source = model.create("optics.surfsrc", physics, angular="normal", power_kind="bands", band_powers="0.4 0.6")
    source.selection.entities = geo.select("boundary", xmax=0)
    study = model.studies()[0]
    ray_optics.raytrace_step(study).props.update(spectral_mode="centres", wavelengths="254 310",
                                                packets=2048, histories=0, path_depth=0,
                                                grid="fit", grid_counts="16 6 6")
    work = output / "work"
    StudyRunner(model, study, str(work), None).run()
    dataset, _ = ray_optics.ensure_results(model, study)
    tracking = model.create("results.particles", model.results, label="Synthetic saved trajectories")
    particle_path = work / "particle_tracing" / tracking.tag
    particle_path.mkdir(parents=True)
    (particle_path / "meta.json").write_text('{"kind":"particle_tracing"}', encoding="utf-8")
    paths = []
    for i, (y, duration, weight, status) in enumerate(
            [(0.004, 1., 2., "outlet"), (.009, 2., 3., "outlet"), (.014, 1., 1., "max_time")]):
        pos = np.array([[.005, y, .009], [.095, y, .009]])
        length = np.linalg.norm(pos[1] - pos[0])
        paths.append(Trajectory(i+1, 0., weight, np.array([0., duration]), pos,
                                np.tile((pos[1]-pos[0])/duration, (2, 1)), np.array([0., length]), {},
                                status, 2 if status == "outlet" else None, "synthetic path"))
    TraceResult(paths, {"source_component": component.tag,
                        "release": {"weight_interpretation": "assigned synthetic statistical weights"}}).save(
                            particle_path / "trace.npz")
    boundaries = " ".join(map(str, geo.select("boundary", xmin=.1)))
    for mode, props in (("lagrangian", {"trajectories": tracking.tag}),
                        ("volume", {"representation": "voxels", "duration_s": "2", "view": "volume"}),
                        ("surface", {"entities": boundaries, "duration_s": "2"})):
        node = model.create("results.dose", model.results, label=f"Synthetic {mode} dose",
                            mode=mode, optical_result=dataset.tag, **props)
        result = dose_nodes.compute_analysis(model, work, node)
        folder = dose_nodes.folder(work, node)
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text('{"kind":"optical_dose"}', encoding="utf-8")
        result.save(folder / "dose.npz")
        result.export(output / f"{mode}.csv")
        result.save(output / f"{mode}.npz")
    project.save(model, str(output / "synthetic-dose.esm"), str(work))
    return output / "synthetic-dose.esm"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    print(build(parser.parse_args().output))
