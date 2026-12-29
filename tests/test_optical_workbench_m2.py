"""Independent synthetic fixtures for M2 import and spectral transport."""
import json
import sqlite3

import numpy as np
import pytest

from elmerstudio.core import optics
from elmerstudio.core.optical_spectrum import band_weights
from elmerstudio.core.tracepro_import import open_database, source_profile, surface_profile
from elmerstudio.core.study_runner import StudyRunner
from elmerstudio.core import ray_optics as RO
from test_optics import optical_backend  # noqa: F401
from test_ray_optics import slab


def surface_record():
    header = dict(Name="Synthetic filter", AngleType=1, InteractionType=0, Polarization=0,
                  ScatterModel=0, SolveName="NONE")
    rows = []
    for wl, r in [(0.2, .1), (0.3, .3)]:
        row = dict(Temperature=300, Wavelength=wl, Side=0, IncidentAngle=0, ACoefBRDF=0, BCoefBRDF=.1)
        row.update({f"{p}-Spec{k}": v for p in ("S", "P") for k, v in
                    (("Refl", r), ("Abso", .2), ("Tran", 1-r-.2))})
        rows.append(row)
    return dict(kind="surface", catalog="Synthetic", header=header, tables={"data": rows})


def test_absolute_filter_power_and_matched_media_requirement():
    record = surface_record()
    values = surface_profile(record, 300, confirm_scalar=True)
    surface = optics.Surface(**{k: json.loads(values[k]) for k in ("specular", "transmission", "absorption")})
    mesh = optics.OpticalMesh.box(divisions=(1, 1, 1))
    src = optics.Source([1.0], [.1, .4, .4], [1, 0, 0], "collimated")
    case = optics.Case(mesh, {1: optics.Material()}, [src], [250.0], {2: surface},
                       settings=optics.Settings(packets=20000, batches=8))
    result = optics.solve(case)
    assert result.energy_balance()["surface_absorbed_W"] == pytest.approx(.2)
    for label, target in ((2, .6), (1, .2)):
        measurement = result.detector([label])
        assert abs(measurement["power"] - target) < 5 * measurement["standard_error"] + 1e-5
    case.materials[1] = optics.Material(n=1.5)
    with pytest.raises(ValueError, match="index matching"):
        case.validate()


def test_surface_refuses_unverified_scatter_polarization_and_closure():
    record = surface_record()
    with pytest.raises(ValueError, match="Confirm"):
        surface_profile(record, 300)
    for key, value in (("P-SpecRefl", .8), ("ACoefBRDF", .1), ("IncidentAngle", 40), ("Side", 1)):
        row = record["tables"]["data"][0]
        original = row.get(key, 0)
        row[key] = value
        with pytest.raises(ValueError):
            surface_profile(record, 300, confirm_scalar=True)
        row[key] = original


def test_duplicate_surface_warning_uses_local_rows(tmp_path):
    path = tmp_path / "synthetic.db"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE SurfaceCatalogs (Name, "Table");
            INSERT INTO SurfaceCatalogs VALUES ('Synthetic', 'Synthetic');
            CREATE TABLE "SURF-Synthetic" (ID, Name);
            INSERT INTO "SURF-Synthetic" VALUES (1, 'Surface A'), (2, 'Surface B'), (3, 'Surface C');
            CREATE TABLE "SURF-Synthetic-Data" (ID, Name, Wavelength, "S-SpecRefl");
            INSERT INTO "SURF-Synthetic-Data" VALUES
                (1, 'Surface A', 0.25, 0.90), (2, 'Surface B', 0.25, 0.90), (3, 'Surface C', 0.25, 0.75);
        """)
    with open_database(path) as db:
        catalog, = db.catalogs()
        assert "identical numerical row" in db.duplicate_surface_warning(catalog, db.read(catalog, "Surface A"))
        assert not db.duplicate_surface_warning(catalog, db.read(catalog, "Surface C"))


def test_density_quadrature_preserves_narrow_peak_and_total():
    # A narrow peak entirely inside a coarse bin, away from its midpoint.
    table = [[200, 1], [220, 1], [221, 101], [222, 1], [300, 1]]
    assert band_weights(table, "density", [225, 275], [200, 250, 300]).tolist() == [150, 50]
    assert band_weights(table, "lines", [225, 275], [200, 250, 300]).tolist() == [104, 1]
    with pytest.raises(ValueError, match="missing"):
        band_weights(table, "lines", [200, 300])
    with pytest.raises(ValueError, match="complete"):
        band_weights(table, "density", [225, 275], [201, 250, 300])


def test_source_import_preserves_physical_mapping_and_blocks_weighted_or_joint():
    header = {"Name": "Synthetic spectrum", "Description": "without germ-response", "SpectralType": 3,
              "AngularType": 1}
    data = [{"Wavelength": w, "Temperature": 300, "PolarAngle": 0, "AzimuthAngle": 0, "Emissivity": s}
            for w, s in [(0.2, 1), (0.25, 5), (0.3, 1)]]
    record = dict(kind="source", catalog="Synthetic", header=header, tables={"data": data})
    kwargs = dict(interpretation="density", angular="Lambertian", confirm_physical=True)
    assert json.loads(source_profile(record, 300, **kwargs)["spectrum"])[1] == [250, 5]
    header["Description"] = "source with germ-responce weighting"
    with pytest.raises(ValueError, match="weighted"):
        source_profile(record, 300, **kwargs)
    header["AngularType"] = 4
    with pytest.raises(ValueError, match="joint"):
        source_profile(record, 300, **kwargs)


def test_study_edges_compile_normalized_spectral_source(tmp_path):
    model, physics, study, faces = slab(absorption="0")
    source = next(n for n in physics.children if n.kind == "optics.surfsrc")
    source.props.update(spectrum_mode="density", spectrum="[[200,1],[220,1],[221,101],[222,1],[300,1]]")
    RO.raytrace_step(study).props.update(spectral_edges="200 250 300", packets=400, batches=4)
    StudyRunner(model, study, str(tmp_path), None).run()
    result = RO.load_result(model, tmp_path, study)
    assert result.wavelengths_nm.tolist() == [225, 275]
    assert result.detector([faces["x+"]], [1, 0])["power"] == pytest.approx(.75)
    assert result.detector([faces["x+"]], [0, 1])["power"] == pytest.approx(.25)


def test_water_interpolation_matches_target_and_stays_inside_overlap(monkeypatch):
    from elmerstudio.core import optical_library as library

    def fixture(mu_low, mu_high):
        return {"n": "[[210,1.4],[300,1.3]]", "absorption": json.dumps([[210,mu_low],[300,mu_high]]),
                "scattering": "0", "optical_origin": {"temperature_K": 300,
                                                     "original": {"catalog": "Water-UV"}}}
    entries = {"clear": fixture(8, 3), "absorbing": fixture(40, 25)}
    monkeypatch.setattr(library, "lookup", entries.get)
    data = library.interpolate_water("clear", "absorbing", 80)
    loss = optics.spectral(json.loads(data["absorption"]), [254], "absorption")[0]
    assert np.exp(-.01*loss) == pytest.approx(.8)
    assert data["optical_origin"]["shared_range_nm"] == [210, 300]
    with pytest.raises(ValueError, match="between"):
        library.interpolate_water("clear", "absorbing", 99)


def test_concentric_geometry_matches_radial_attenuation():
    from tools.optical_reactor_benchmark import reactor_mesh, INNER, SLEEVE, OUTER

    mesh, _, _ = reactor_mesh(32)
    case = optics.Case(mesh, {1: optics.Material(absorption=1), 2: optics.Material(absorption=10)},
                       [optics.Source(kind="surface", boundaries=[1], angular="normal", medium=1)], [254.0],
                       settings=optics.Settings(packets=800, batches=4))
    result = optics.solve(case)
    analytic = np.exp(-(SLEEVE-INNER)-10*(OUTER-SLEEVE))
    assert result.detector([2])["power"] == pytest.approx(analytic, rel=.002)
    assert abs(result.energy_balance()["closure_W"]) < 1e-10


def test_profile_portability_and_stable_identity(tmp_path, monkeypatch):
    from elmerstudio.core import optical_profiles as profiles

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    record = surface_record()
    profile = surface_profile(record, 300, confirm_scalar=True)
    profiles.save_profile("surface", "Local filter", profile, origin={"original": record}, catalog="Optics")
    old_id = profiles.user_profiles()["surface"]["Local filter"]["property_id"]
    profiles.organize_profile("surface", "Local filter", "Filter copy", "Lab")
    saved = profiles.user_profiles()["surface"]["Filter copy"]
    assert saved["property_id"] == old_id
    assert saved["properties"] == profile and saved["origin"]["original"] == record
    assert saved["catalog"] == "Lab"


def test_line_weights_allow_unit_conversion_roundoff():
    wavelength = 1000 * .2542
    converted = band_weights([[wavelength, 5]], "lines", [254.2])
    np.testing.assert_array_equal(converted, [5])
