"""Build a synthetic polychromatic reactor cell with four transmission cases."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from elmerstudio.core import builder, project, ray_optics
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.study_runner import StudyRunner


def build(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    model = builder.new_model("3D", ["optics"], "raytrace")
    model.root.label = "Synthetic polychromatic irradiation cell"
    model.create("geom.block", model.component.child("geometry"), index=0, w="0.1", d="0.02", h="0.02")
    geo = build_geometry(model, display=False)
    optics = model.component.child("physics.optics")
    study = model.studies()[0]
    # Gray absorption is an assumed engineering comparison, with matched n=1 so no reflection.
    model.global_defs.child("params").props["table"] = [
        {"name": "mu_demo", "expr": "0", "descr": "Constant absorption coefficient in inverse metres"}]
    optics.child("optics.medium").props.update(src="user", n="1", absorption="mu_demo")
    source = model.create("optics.surfsrc", optics)
    source.selection.entities = geo.select("boundary", xmax=0)
    source.props.update(angular="normal", spectrum_mode="density", spectrum="[[190,0],[250,1],[330,0]]",
                        power_kind="total", power="1", power_reference="full")
    detector = model.create("optics.detector", optics)
    detector.selection.entities = geo.select("boundary", xmin=0.1)
    coefficients = [-math.log(t)/.01 for t in (1.0, .90, .80, .60)]
    model.create("study.sweep", study, index=0, pname="mu_demo", pvalues=" ".join(map(str, coefficients)))
    ray_optics.raytrace_step(study).props.update(spectral_mode="range", range_min_nm="200", range_max_nm="310",
                                                band_max_nm="5", packets=1024, batches=8, threads=2,
                                                grid="fit", grid_counts="30 10 10", path_depth=0)
    work = output / "work"
    StudyRunner(model, study, str(work), None).run()
    base, _ = ray_optics.ensure_results(model, study)
    # Integral of the triangle minus the two omitted triangles, independently of the band integrator.
    retained = (70 - 10**2/(2*60) - 20**2/(2*80))/70
    rows = []
    for i, mu in enumerate(coefficients, 1):
        dataset = base if i == 1 else model.create("dset.optical", base.parent, study=study.tag)
        dataset.props["sweep_case"] = i
        dataset.label = f"{(100, 90, 80, 60)[i-1]}% internal transmittance per cm"
        plot = model.create("raytrace.plot", model.results, data=dataset.tag, view="volume")
        plot.label = dataset.label
        plot.props.update(color_limits="fixed", color_min="0", color_max="2500", optical_mesh_context=True)
        result, _ = ray_optics.resolve_dataset(model, str(work), dataset)
        observed = result.detector(detector.selection.entities)["power"]
        reference = retained * math.exp(-mu * .1)
        assert np.isclose(observed, reference, rtol=2e-7, atol=1e-12), (observed, reference)
        balance = result.energy_balance()
        rows.append(dict(case=i, absorption_inv_m=mu, detector_W=observed, reference_W=reference,
                         launched_W=balance["emitted_W"], closure_W=balance["closure_W"]))
    project.save(model, str(output / "spectral-cell.esm"), str(work))
    report = {"selected_interval_nm": [200, 310], "bands": 22, "retained_fraction": retained, "cases": rows}
    (output / "reference.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory for the project and power reference")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    print(json.dumps(build(args.output), indent=2))
