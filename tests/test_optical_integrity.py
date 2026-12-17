"""Regression probes from the optical transport recovery report."""
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from elmerstudio.core import optics, project, ray_optics as RO
from elmerstudio.core.optical_nodes import configuration as legacy_configuration
from elmerstudio.core.study_runner import StudyRunner
from elmerstudio.ui.particle_tracing import ParticleTracing
from test_gui_optics import model3d
from test_optical_tracepro import ambient, beam, slabs
from test_optics import optical_backend  # noqa: F401
from test_ray_optics import slab, with_parameter


def test_preview_cancel_and_failed_run_preserve_production(tmp_path, monkeypatch):
    model, _physics, study, _faces = slab()
    runner = StudyRunner(model, study, str(tmp_path), None)
    production = runner.run()[0]
    good = RO.load_result(model, tmp_path, study)
    step = RO.raytrace_step(study)
    step.props["mode"] = "preview"
    preview = runner.run()[0]
    sample = optics.OpticalResult.load(f"{preview}/result.npz")
    with pytest.raises(ValueError, match="preview"):
        sample.require_resolved()
    step.props["mode"] = "production"

    native_solve = RO.solve
    monkeypatch.setattr(RO, "solve", lambda case, **_: native_solve(case, cancel=iter([False, True]).__next__))
    partial = runner.run()[0]
    assert optics.OpticalResult.load(f"{partial}/result.npz").metadata["cancelled"]
    def fail(*args, **kwargs):
        raise ValueError("failed trace")
    monkeypatch.setattr(RO, "solve", fail)
    with pytest.raises(ValueError, match="failed trace"):
        runner.run()
    assert str(RO.result_folder(tmp_path, study.tag)) == production
    assert RO.load_result(model, tmp_path, study).identity() == good.identity()


def test_particle_dataset_resolves_exact_case_and_reopens(tmp_path):
    model, _physics, study, faces = slab(absorption="k")
    with_parameter(model, "k", "0")
    model.create("study.sweep", study, index=0, pname="k", pvalues="0 10")
    StudyRunner(model, study, str(tmp_path), None).run()
    dataset, _ = RO.ensure_results(model, study)
    dataset.props["sweep_case"] = 1
    context = SimpleNamespace(w=SimpleNamespace(model=model, workdir=tmp_path))
    first, path = ParticleTracing.optical_source(context, {"optical_result": dataset.tag})
    assert first.detector([faces["x+"]])["power"] == pytest.approx(1)
    assert optics.OpticalResult.load(path).identity() == first.identity()
    dataset.props["run_id"] = first.metadata["run_id"]
    StudyRunner(model, study, str(tmp_path), None).run()
    assert RO.load_result(model, tmp_path, study).metadata["run_id"] != first.metadata["run_id"]
    archive = tmp_path / "sweep.esm"
    project.save(model, str(archive), str(tmp_path))
    reopened, work = project.load(str(archive))
    try:
        pinned, _ = RO.resolve_dataset(reopened, work, reopened.by_tag(dataset.tag))
        assert pinned.identity() == first.identity()
        reopened.by_tag(dataset.tag).props["sweep_case"] = 2
        second, _ = RO.resolve_dataset(reopened, work, reopened.by_tag(dataset.tag))
        assert second.identity() != first.identity()
        assert second.detector([faces["x+"]])["power"] == pytest.approx(np.exp(-1))
    finally:
        project.discard_workdir(work)


def test_nonfinite_coating_and_tally_are_rejected():
    mesh = slabs([0])
    case = optics.Case(mesh, {1: optics.Material(n=1.5)}, [beam()], [500.0],
                       surfaces={10: optics.Surface(coating={"layers": [[0.2, 3, 25000]]})},
                       settings=ambient(packets=400, max_events=30))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="Nonfinite thin-film"):
            optics.solve(case)
    case.surfaces = {}
    result = optics.solve(case)
    result.balances[..., 1] = np.nan
    assert not result.diagnostics()["transport_resolved"]
    with pytest.raises(ValueError, match="nonfinite"):
        result.require_resolved()


def test_legacy_conversion_preserves_disabled_source():
    model, node = model3d()
    model.create("optical.source", node).enabled = False
    physics, study = RO.convert_legacy(model, node)
    assert [n.enabled for n in physics.children if n.kind == "optics.regsrc"] == [True, False]
    np.testing.assert_array_equal(RO.configuration(model, study).band_powers(),
                                  legacy_configuration(model, node).band_powers())


def test_small_ambient_gap_keeps_second_intersection():
    mesh = slabs([0, 0.1 + 1.2e-9])
    case = optics.Case(mesh, {1: optics.Material(), 2: optics.Material(absorption=10)},
                       [beam()], [500.0], settings=ambient(packets=400))
    result = optics.solve(case)
    assert result.detector([20], measurement="entered")["power"] == pytest.approx(1)
    assert result.energy_balance()["volume_absorbed_W"] == pytest.approx(-np.expm1(-1))


def test_native_line_and_real_independent_mesh_exposure(tmp_path):
    from elmerstudio.core.optical_fields import OpticalExposure

    model, physics, study, _faces = slab(absorption="0", spectrum="1")
    source = next(n for n in physics.children if n.kind == "optics.surfsrc")
    source.props["line_nm"] = "254"
    RO.raytrace_step(study).props.update(wavelengths="254", grid="none", packets=16000)
    StudyRunner(model, study, str(tmp_path), None).run()
    dataset, _ = RO.ensure_results(model, study)
    result, _ = RO.resolve_dataset(model, tmp_path, dataset)
    field = OpticalExposure(result)
    # Particle path and timestamps are independent of optical cell geometry.
    x0, x1 = 0.005, 0.095
    dose, _ = field.integrate([[x0, .01, .01], [x1, .01, .01]], [0, x1 - x0])
    assert dose[-1] == pytest.approx((x1 - x0) / (0.02**2), rel=.1)
    assert field.metadata["run_id"] == result.metadata["run_id"]
    assert field.metadata["case_index"] == 0


@pytest.mark.parametrize("fraction", [0, 0.35, 1])
def test_native_reflector_power_partition(fraction):
    from elmerstudio.core.optical_profiles import opaque_reflector

    props = opaque_reflector(.8, fraction)
    mesh = optics.OpticalMesh.box(divisions=(1, 1, 1))
    optical_surface = optics.Surface(**{key: float(props[key]) for key in ("specular", "diffuse", "absorption")})
    src = optics.Source([1.0], [.1, .5, .5], [1, 0, 0], "collimated")
    case = optics.Case(mesh, {1: optics.Material()}, [src], [254.0], {2: optical_surface},
                       settings=optics.Settings(packets=2000, batches=4))
    result = optics.solve(case)
    power = result.energy_balance()
    assert power["surface_absorbed_W"] == pytest.approx(.2)
    assert power["escaped_W"] == pytest.approx(.8)
    assert result.diagnostics()["transport_resolved"]


def test_optical_edits_preserve_fem_status_signature():
    from elmerstudio.core import builder
    from elmerstudio.core.materials import apply_optical_material, make_material
    from elmerstudio.core.optical_library import water_uvt
    from elmerstudio.ui.main_window import _inputs

    model = builder.new_model("3D", ["ht"], "stationary")
    material = make_material(model, model.component.child("materials"), "Water, liquid", all_domains=True)
    previous = _inputs(model, solvers=False)
    builder.add_physics(model, "optics")
    builder.add_study(model, "raytrace")
    apply_optical_material(material, water_uvt(90))
    assert _inputs(model, solvers=False) == previous
    material.props["values"]["rho"] = "999"
    assert _inputs(model, solvers=False) != previous


def test_geometry_refresh_preserves_optical_and_exposure_identity(tmp_path):
    """Opening the archive in Studio builds CAD and populates manual-selection remapping hints."""
    from elmerstudio.core.geometry import build_geometry
    from elmerstudio.core.particle_nodes import input_signature as particle_signature

    model, physics, study, faces = slab()
    StudyRunner(model, study, str(tmp_path), None).run()
    ds, _ = RO.ensure_results(model, study)
    particle = model.create("results.particles", model.results, optical_result=ds.tag)
    before = particle_signature(model, particle, None)
    run = RO.resolve_dataset(model, tmp_path, ds)[0].identity()
    build_geometry(model, display=False)
    detector = physics.child("optics.detector")
    assert detector.selection.sig
    assert particle_signature(model, particle, None) == before
    assert RO.resolve_dataset(model, tmp_path, ds)[0].identity() == run

    detector.selection.entities = [faces["x-"]]
    assert particle_signature(model, particle, None) != before
    with pytest.raises(ValueError, match="changed"):
        RO.resolve_dataset(model, tmp_path, ds)
    ds.props["run_id"] = run.split("/")[0]
    assert RO.resolve_dataset(model, tmp_path, ds)[0].identity() == run
    assert ParticleTracing.optical_source(SimpleNamespace(w=SimpleNamespace(model=model, workdir=tmp_path)),
                                          {"optical_result": ds.tag})[0].identity() == run
