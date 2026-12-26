"""Derive synthetic spectral, survival and photochemical results from a dose project."""
import argparse
from pathlib import Path

from elmerstudio.core import dose_nodes, project
from elmerstudio.core.biological_response import SurvivalModel, evaluate_biological
from elmerstudio.core.photochemistry import evaluate_photochemistry
from elmerstudio.core.spectral_response import ResponseProfile, evaluate_response
from tools.optical_dose_demo import build as build_dose


def build(output, source=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(source).resolve() if source else build_dose(output / "physical")
    model, work = project.load(str(source))
    try:
        tracking = next(n for n in model.results.children if n.kind == "results.dose" and n.get("mode") == "lagrangian")
        physical = dose_nodes.load_analysis(work, tracking)
        spectrum = ResponseProfile("Illustrative sensitivity", "relative_energy", "1",
                                   ((240, 1.), (320, .4)), source="Synthetic engineering exercise")
        effective = evaluate_response(physical, spectrum, physical_spectrum_confirmed=True, use_band_centres=True)
        calibration = SurvivalModel("Illustrative endpoint calibration", "synthetic viable fraction",
                                    "Synthetic exercise at constant conditions", basis="effective",
                                    profile_sha256=spectrum.digest(), d10=1000., valid_dose=(0., 1.e8))
        survival = evaluate_biological(effective, calibration, reference_model=calibration, population="recovered")
        folder = dose_nodes.folder(work, tracking)
        effective.save(folder / "response.npz")
        survival.save(folder / "biological.npz")

        absorbing = model.create("results.dose", model.results, label="Synthetic absorbed volume",
                                 optical_result=tracking.get("optical_result"), mode="volume",
                                 representation="voxels", volume_quantity="absorbed_volume", duration_s="2")
        absorbed = dose_nodes.compute_analysis(model, work, absorbing)
        species = "Synthetic absorber"
        yield_curve = ResponseProfile("Synthetic yield", "quantum_yield", "events/absorbed photon",
                                      ((240, .5), (320, .5)), applicability=species,
                                      conditions="Constant fixed-field synthetic exercise")
        share = ResponseProfile("Synthetic absorption attribution", "absorption_share", "1",
                                ((240, .2), (320, .2)), applicability=species,
                                source="Assigned synthetic attribution", conditions="Spatially uniform share")
        chemical = evaluate_photochemistry(absorbed, yield_curve, share, species=species,
                                          reaction="Illustrative single event", physical_spectrum_confirmed=True,
                                          use_band_centres=True)
        folder = dose_nodes.folder(work, absorbing)
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text('{"kind":"optical_dose"}', encoding="utf-8")
        absorbed.save(folder / "dose.npz")
        chemical.save(folder / "photochemical.npz")
        for name, result in (("effective", effective), ("survival", survival), ("photochemical", chemical)):
            result.export(output / (name + ".csv"))
        archive = output / "synthetic-spectral-process.esm"
        project.save(model, str(archive), work)
        return archive
    finally:
        project.discard_workdir(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--dose-project", type=Path, help="Reuse the archived output of tools.optical_dose_demo")
    args = parser.parse_args()
    print(build(args.output, args.dose_project))
