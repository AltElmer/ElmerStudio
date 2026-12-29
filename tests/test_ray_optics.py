"""Ray Optics physics + Ray Tracing study: model -> optical case adapter, runner, results, library and integration."""
import json

import numpy as np
import pytest

from elmerstudio.core import builder as B, project
from elmerstudio.core import ray_optics as RO
from elmerstudio.core.backends import study_backend
from elmerstudio.core.materials import make_material
from elmerstudio.core.optical_library import OPTICAL_LIBRARY, index_at, save_user_material, user_library
from elmerstudio.core.study_runner import StudyRunner
from test_optics import optical_backend  # noqa: F401  (fixture)

L, W = 0.1, 0.02


def slab(absorption="[[450,10],[650,0]]", spectrum="[[450,0.6],[650,0.4]]"):
    """100 x 20 x 20 mm block, n = 1 medium, 1 W normal surface source on x = 0 and a detector on x = L."""
    m = B.new_model("3D", ["optics"], "raytrace")
    m.create("geom.block", m.component.child("geometry"), index=0, w=str(L), d=str(W), h=str(W))
    ph = next(c for c in m.component.children if c.kind == "physics.optics")
    st = m.studies()[0]
    medium = ph.children[0]
    medium.props.update(src="user", n="1", absorption=absorption)
    mesh, _ = RO.optical_mesh(m, st)
    faces = face_ids(mesh)
    src = m.create("optics.surfsrc", ph)
    src.selection.entities = [faces["x-"]]
    src.props.update(power="1", spectrum=spectrum, angular="normal")
    det = m.create("optics.detector", ph)
    det.selection.entities = [faces["x+"]]
    RO.raytrace_step(st).props.update(wavelengths="450 650", packets=8000, batches=8, threads=2, grid="fit",
                                      grid_counts="10 1 1")
    return m, ph, st, faces


def face_ids(mesh):
    centre = mesh.points[mesh.faces].mean(axis=1)
    out = {}
    for label in np.unique(mesh.face_labels[mesh.face_labels >= 0]):
        c = centre[mesh.face_labels == label].mean(axis=0)
        for axis, name in enumerate("xyz"):
            hi = (L, W, W)[axis]
            if abs(c[axis]) < 1e-9:
                out[name + "-"] = int(label)
            elif abs(c[axis] - hi) < 1e-9:
                out[name + "+"] = int(label)
    return out


def test_physics_study_and_elmer_separation():
    m = B.new_model("3D", ["ht", "optics"], "stationary")
    st = m.studies()[0]
    step = next(c for c in st.children if c.kind == "study.stationary")
    ph = {p.kind: p for p in B.all_physics(m)}
    assert step.props["physics"][ph["physics.optics"].tag] is False
    assert step.props["physics"][ph["physics.ht"].tag] is True
    assert study_backend(st) != "optical"
    ray = B.add_study(m, "raytrace")
    assert study_backend(ray) == "optical"
    rstep = RO.raytrace_step(ray)
    assert rstep.props["physics"][ph["physics.optics"].tag] is True
    assert rstep.props["physics"][ph["physics.ht"].tag] is False
    from elmerstudio.core.sif import SifContext
    step.props["physics"][ph["physics.optics"].tag] = True          # even if selected, Elmer never sees it
    fake = type("Ctx", (), {"model": m, "step": step})()
    assert [p.kind for p in SifContext._active_physics(fake)] == ["physics.ht"]


def test_two_line_acceptance_end_to_end(optical_backend, tmp_path):
    m, ph, st, faces = slab()
    folders = StudyRunner(m, st, str(tmp_path), None).run()
    assert folders == [str(RO.result_folder(tmp_path, st.tag))]
    result = RO.load_result(m, str(tmp_path), st)
    rows = dict((k, v) for k, v in RO.report_rows(m, result))
    expected = 0.6 * np.exp(-10 * L) + 0.4
    assert rows["Detector Detector 1: power"] == pytest.approx(expected, rel=1e-9)
    assert rows["volume_absorbed_W"] == pytest.approx(1 - expected, rel=1e-9)
    assert abs(rows["closure_W"]) < 1e-12
    mean, _se = result.grid_values("fluence_rate")
    x = (np.arange(10) + 0.5) * L / 10
    exact = 2500 * (0.6 * (np.exp(-10 * (x - 0.005)) - np.exp(-10 * (x + 0.005))) / (10 * 0.01) + 0.4)
    assert np.asarray(mean).ravel() == pytest.approx(exact, rel=1e-6)
    # results tree: dataset, plots and report, created once
    ds, made = RO.ensure_results(m, st)
    assert ds.kind == "dset.optical" and RO.dataset_study(m, ds) is st
    assert {n.get("view") for n in made if n.kind == "raytrace.plot"} == {"slice", "surface", "rays"}
    assert RO.ensure_results(m, st)[1] == []
    # changing an optical input invalidates the stored result; a display setting does not
    made[0].props["cmap"] = "jet"
    RO.load_result(m, str(tmp_path), st)
    ph.children[0].props["absorption"] = "0"
    with pytest.raises(ValueError, match="changed"):
        RO.load_result(m, str(tmp_path), st)
    # the folder persists in project files
    m2_file = tmp_path / "m.esm"
    project.save(m, str(m2_file), str(tmp_path))
    assert m2_file.stat().st_size > 1000


def test_surface_source_area_weighting(optical_backend):
    m, ph, st, faces = slab(absorption="0", spectrum="1")
    src = next(c for c in ph.children if c.kind == "optics.surfsrc")
    src.selection.entities = [faces["x-"], faces["y-"]]
    det = next(c for c in ph.children if c.kind == "optics.detector")
    det.selection.entities = [faces["x+"]]
    det2 = m.create("optics.detector", ph)
    det2.selection.entities = [faces["y+"]]
    RO.raytrace_step(st).props.update(wavelengths="550", grid="none")
    case = RO.configuration(m, st)
    from elmerstudio.core.optics import solve
    result = solve(case)
    a_x, a_y = W * W, L * W
    dx, dy = result.detector([faces["x+"]]), result.detector([faces["y+"]])
    # emitting faces are sampled in proportion to area: unbiased, within the reported batch standard error
    assert abs(dx["power"] - a_x / (a_x + a_y)) < 4 * dx["standard_error"] + 1e-12
    assert abs(dy["power"] - a_y / (a_x + a_y)) < 4 * dy["standard_error"] + 1e-12
    assert dx["power"] + dy["power"] == pytest.approx(1, rel=1e-12)


def test_exitance_power_mode_and_validation_errors():
    m, ph, st, faces = slab(absorption="0", spectrum="1")
    src = next(c for c in ph.children if c.kind == "optics.surfsrc")
    src.props.update(power_kind="exitance", exitance="1000")     # W/m2 over 4 cm2
    RO.raytrace_step(st).props.update(wavelengths="550", grid="none")
    case = RO.configuration(m, st)
    assert sum(case.metadata["sources"][0]["power_W"]) == pytest.approx(1000 * W * W, rel=1e-9)
    src.selection.entities = []
    with pytest.raises(ValueError, match="(?i)boundar"):
        RO.configuration(m, st)
    src.selection.entities = [faces["x-"]]
    ph.children[0].props["n"] = '{"formula": "1 + 0*lambda_um", "range_nm": [600, 700]}'
    with pytest.raises(ValueError, match="extrapolation"):
        RO.configuration(m, st)


def test_material_library_drives_medium():
    m, ph, st, faces = slab(absorption="0", spectrum="1")
    medium = ph.children[0]
    medium.props["src"] = "mat"
    with pytest.raises(ValueError, match="(?i)material"):
        RO.configuration(m, st)
    mat = make_material(m, m.component.child("materials"), "N-BK7", all_domains=True)
    assert mat.get("opt_n").startswith("{")
    RO.raytrace_step(st).props.update(wavelengths="589.3", grid="none")
    case = RO.configuration(m, st)
    n = next(iter(case.materials.values())).coefficients([589.3])[0]
    assert float(n[0]) == pytest.approx(1.51673, abs=2e-5)
    assert index_at("Fused silica")[1] == pytest.approx(1.4584, abs=1e-4)
    assert set(OPTICAL_LIBRARY) >= {"Air", "Water, liquid", "N-BK7", "Fused silica", "Sapphire (ordinary ray)",
                                    "PMMA", "Polycarbonate", "Vacuum"}


def test_user_optical_library(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(ValueError):
        save_user_material("Bad", {"n": "[[500, 1.5]]"})
    save_user_material("My glass", {"n": "[[400, 1.52], [800, 1.50]]", "absorption": "0.5",
                                    "provenance": "measured 2024"})
    assert user_library()["My glass"]["absorption"] == "0.5"
    m = B.new_model("3D", ["optics"], "raytrace")
    mat = make_material(m, m.component.child("materials"), "My glass", all_domains=True)
    assert mat.get("opt_n") == "[[400, 1.52], [800, 1.50]]" and mat.get("opt_provenance") == "measured 2024"


def test_mixed_and_sweep_studies_are_refused(optical_backend, tmp_path):
    m, ph, st, faces = slab()
    with pytest.raises(ValueError, match="own study"):
        B.add_step(m, st, "stationary")
    # A pre-existing project can still contain the invalid combination.
    m.create("study.stationary", st)
    with pytest.raises(RuntimeError, match="own study"):
        StudyRunner(m, st, str(tmp_path), None).run()


def test_convert_legacy_node(optical_backend):
    from test_gui_optics import model3d
    from elmerstudio.core.optical_nodes import configuration as legacy_configuration
    m, node = model3d()
    legacy = legacy_configuration(m, node)
    ph, st = RO.convert_legacy(m, node)
    assert study_backend(st) == "optical" and ph.kind == "physics.optics"
    case = RO.configuration(m, st)
    assert case.settings.packets == legacy.settings.packets and case.settings.batches == legacy.settings.batches
    assert len(case.sources) == len(legacy.sources)
    assert case.mesh.volumes.sum() == pytest.approx(legacy.mesh.volumes.sum())
    assert json.dumps(case.materials[next(iter(case.materials))].coefficients([254.0]), default=str) == \
        json.dumps(legacy.materials[next(iter(legacy.materials))].coefficients([254.0]), default=str)


def test_headless_ray_tracing(optical_backend, tmp_path, monkeypatch):
    monkeypatch.setattr("elmerstudio.core.headless.find_elmer", lambda: pytest.fail("Unexpected FEM discovery"))
    from elmerstudio.core.headless import run_headless
    m, ph, st, faces = slab()
    f = tmp_path / "slab.esm"
    project.save(m, str(f), str(tmp_path / "w"))
    out = tmp_path / "summary.json"
    code = run_headless([str(f), "--json", str(out), "--export", f"table:{tmp_path / 'report.csv'}"])
    summary = json.loads(out.read_text())
    assert code == 0 and summary["ok"], summary
    rows = dict(map(tuple, summary["derived"]["rows"]))
    assert rows["Detector Detector 1: power"] == pytest.approx(0.6 * np.exp(-1) + 0.4, rel=1e-9)
    assert (tmp_path / "report.csv").read_text().startswith("Quantity,Value")


# ------------------------------------------------------------------ TracePro-class features through the physics
def with_parameter(m, name, expr):
    m.global_defs.child("params").props["table"] = [{"name": name, "expr": expr, "descr": ""}]


def test_finish_maps_thin_film_and_abg():
    m, ph, st, faces = slab()
    fin = m.create("optics.finish", ph)
    fin.selection.entities = [faces["x+"]]
    fin.props.update(finish="coating", specular="0", diffuse="0", absorption="0.01", film=True,
                     layers=[{"n": "1.38", "k": "", "thickness": "100"}, {"n": "[[400, 2.1], [700, 2.0]]",
                                                                         "k": "0", "thickness": "50"}],
                     scatter="both", brdf_A="0.002", brdf_B="0.01", brdf_g="2", btdf_A="0.001")
    surface = RO._finish_surface(RO._Values(m), fin)
    assert surface.coating == {"layers": [[1.38, 0.0, 100.0], [[[400, 2.1], [700, 2.0]], 0.0, 50.0]],
                               "front_domain": None}
    assert surface.brdf == {"A": 0.002, "B": 0.01, "g": 2.0} and surface.btdf == {"A": 0.001, "B": 0.001, "g": 2.0}
    case = RO.configuration(m, st)
    assert case.surfaces[faces["x+"]].coating is not None
    fin.props["finish"] = "absorber"
    assert RO._finish_surface(RO._Values(m), fin).coating is None


def test_ambient_exterior_with_ar_coating_and_outside_source(optical_backend, tmp_path):
    m, ph, st, faces = slab()
    ph.props["exterior"] = "ambient"
    ph.children[0].props.update(n="1.5", absorption="0")
    for f in [c for c in ph.children if c.kind == "optics.surfsrc"]:
        f.parent.children.remove(f)
    src = m.create("optics.regsrc", ph)
    src.props.update(position=f"-0.01 {W/2} {W/2}", direction="1 0 0", angular="collimated", power="1",
                     spectrum="1")
    RO.raytrace_step(st).props.update(wavelengths="500", packets=200000, batches=4, grid="none")    # 5 standard deviations
    det_in = m.create("optics.detector", ph, label="Front")
    det_in.selection.entities = [faces["x-"]]
    det_in.props["measurement"] = "entered"
    StudyRunner(m, st, str(tmp_path), None).run()
    rows = dict(RO.report_rows(m, RO.load_result(m, str(tmp_path), st)))
    R = 0.04
    assert rows["Detector Detector 1: power"] == pytest.approx((1 - R) / (1 + R), abs=3e-3)
    assert rows["Detector Front: power"] == pytest.approx(1 - R, abs=3e-3)
    fin = m.create("optics.finish", ph)
    fin.selection.entities = [faces["x-"]]
    nc = 1.5 ** 0.5
    fin.props.update(finish="coating", specular="0", diffuse="0", absorption="0", film=True,
                     layers=[{"n": str(nc), "k": "0", "thickness": str(500 / (4 * nc))}])
    StudyRunner(m, st, str(tmp_path), None).run()
    result = RO.load_result(m, str(tmp_path), st)
    rows = dict(RO.report_rows(m, result))
    assert rows["Detector Front: power"] == pytest.approx(1.0, abs=2e-3)
    assert rows["Detector Detector 1: power"] == pytest.approx(1 - R, abs=3e-3)
    headers, paths = RO.path_rows(m, result, 5)
    assert headers[1] == "Power (W)" and "Front" in paths[0][-1] and "Surface Finish" in paths[0][-1]
    ph.props["exterior"] = "void"
    with pytest.raises(ValueError, match="(?i)outside|inside"):
        StudyRunner(m, st, str(tmp_path), None).run()


def test_ray_file_source_through_physics(optical_backend, tmp_path):
    m, ph, st, faces = slab(absorption="10")
    ph.props["exterior"] = "ambient"
    for f in [c for c in ph.children if c.kind == "optics.surfsrc"]:
        f.parent.children.remove(f)
    rng = np.random.default_rng(1)
    power = rng.random(50)
    rays = np.column_stack((np.full(50, -5.0), rng.uniform(3, 17, 50), rng.uniform(3, 17, 50),
                            np.tile([1.0, 0, 0], (50, 1)), power))
    np.savetxt(tmp_path / "rays.csv", rays, delimiter=",", header="x,y,z,dx,dy,dz,power")
    src = m.create("optics.raysrc", ph)
    src.props.update(file=str(tmp_path / "rays.csv"), unit="0.001", scale="2")
    RO.raytrace_step(st).props.update(wavelengths="550", grid="none")
    StudyRunner(m, st, str(tmp_path), None).run()
    rows = dict(RO.report_rows(m, RO.load_result(m, str(tmp_path), st)))
    assert rows["emitted_W"] == pytest.approx(2 * power.sum(), rel=1e-12)
    assert rows["Detector Detector 1: power"] == pytest.approx(2 * power.sum() * np.exp(-10 * L), rel=1e-9)
    old = RO.input_signature(m, st)
    rays[:, 6] *= 2
    np.savetxt(tmp_path / "rays.csv", rays, delimiter=",")
    assert RO.input_signature(m, st) != old                         # editing the ray file makes the result stale


def test_parametric_sweep_of_ray_tracing(optical_backend, tmp_path):
    m, ph, st, faces = slab(absorption="k")
    with_parameter(m, "k", "0")
    m.create("study.sweep", st, index=0, pname="k", pvalues="0 5 10")
    StudyRunner(m, st, str(tmp_path), None).run()
    title, headers, rows = RO.sweep_table(str(tmp_path), st)
    assert title == "Parametric sweep" and headers[:2] == ["Case", "k"]
    assert [r[1] for r in rows] == [0, 5, 10]
    assert [r[headers.index("Detector 1 (W)")] for r in rows] == pytest.approx(np.exp(-np.array([0, 5, 10]) * L))
    second = RO.load_result(m, str(tmp_path), st, case=2)
    assert second.metadata["case"]["metadata"]["parameters"] == {"k": 5.0}
    assert RO.load_result(m, str(tmp_path), st).metadata["case"]["metadata"]["parameters"] == {"k": 10.0}
    with pytest.raises(ValueError, match="no parametric sweep case 4"):
        RO.load_result(m, str(tmp_path), st, case=4)
    assert RO._geometry_parameters(m, st) == set()
    m.component.child("geometry").children[0].props["w"] = "wb"
    m.global_defs.child("params").props["table"].append({"name": "wb", "expr": "2*half", "descr": ""})
    m.global_defs.child("params").props["table"].append({"name": "half", "expr": "0.05", "descr": ""})
    assert RO._geometry_parameters(m, st) == {"wb", "half"}


def test_optical_optimization_reaches_target(optical_backend, tmp_path):
    m, ph, st, faces = slab(absorption="k")
    with_parameter(m, "k", "1")
    opt = m.create("study.opticopt", st, index=0)
    opt.props.update(params=[{"name": "k", "lower": "0", "upper": "20"}], detector="Detector 1", goal="target",
                     target="0.5", eval_packets=2000, max_evals=40, xtol="0.0005")
    StudyRunner(m, st, str(tmp_path), None).run()
    report = json.loads((RO.result_folder(str(tmp_path), st.tag) / "optimization.json").read_text())
    assert report["converged"] and report["optimum"]["parameters"]["k"] == pytest.approx(np.log(2) / L, abs=0.03)
    assert report["optimum"]["power_W"] == pytest.approx(0.5, abs=2e-3)
    title, headers, rows = RO.sweep_table(str(tmp_path), st)
    assert title == "Optimization (target)" and rows[-1][0].startswith("Optimum")
    assert len(rows) == report["evaluations"] + 1 <= 41
    m.create("study.sweep", st, index=0, pname="k", pvalues="1 2")
    with pytest.raises(RuntimeError, match="either the Parametric Sweep or the Optical Optimization"):
        StudyRunner(m, st, str(tmp_path), None).run()
    opt.props["detector"] = "nope"
    with pytest.raises(ValueError, match="exactly one enabled Detector"):
        RO.optimization_problem(m, st, opt)


def test_headless_preview_reports_its_own_run(optical_backend, tmp_path):
    """A preview must never export the archive's previous production report."""
    from elmerstudio.core.headless import run_headless
    model, _, study, _ = slab()
    work = str(tmp_path / "work")
    StudyRunner(model, study, work, None).run()
    production = RO.load_result(model, work, study).metadata["run_id"]
    RO.raytrace_step(study).props["mode"] = "preview"
    archive, summary = tmp_path / "preview.esm", tmp_path / "summary.json"
    project.save(model, str(archive), work)
    assert run_headless([str(archive), "--json", str(summary)]) == 0
    report = json.loads(summary.read_text())
    rows = dict(report["derived"]["rows"])
    assert report["solve"]["status"] == "preview"
    assert rows["Status"].startswith("PREVIEW")
    assert rows["Optical run"] != production
    assert report["solve"]["run_id"] == rows["Optical run"]
