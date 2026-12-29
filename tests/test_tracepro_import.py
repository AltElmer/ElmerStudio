"""Small independent SQLite fixture. No vendor or company data is distributed."""
import json
import sqlite3

import numpy as np
import pytest

from elmerstudio.core import builder, optical_library as library, tracepro_import
from elmerstudio.core.materials import apply_optical_material, make_material
from elmerstudio.core.optics import spectral


def test_name_association_and_material_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "input.db"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE MaterialCatalogs (Name TEXT, "Table" TEXT);
            INSERT INTO MaterialCatalogs VALUES ('Fixture', 'Water');
            CREATE TABLE "MATL-Water" (ID INTEGER, Name TEXT, Type INTEGER, NTerm INTEGER, Description TEXT);
            INSERT INTO "MATL-Water" VALUES (1, 'Synthetic', 0, 0, 'Fixture'),
                                           (2, 'Formula', 1, 3, 'Requires another model');
            CREATE TABLE "MATL-Water-Data" (ID INTEGER, Name TEXT, Temperature REAL, Wavelength REAL,
                                           "Index-real" REAL, "Index-imag" REAL);
            INSERT INTO "MATL-Water-Data" VALUES (2, 'Synthetic', 300, 0.250, 1.4, 0.01),
                                                (19, 'Synthetic', 300, 0.260, 1.3, 0.02),
                                                (20, 'Synthetic', 310, 0.250, 1.4, 0.99);
        """)
    original = path.read_bytes()
    with tracepro_import.open_database(path) as catalog:
        water, = catalog.catalogs()
        record = catalog.read(water, "Synthetic")
        assert tracepro_import.temperatures(record) == [300, 310]
        with pytest.raises(ValueError, match="scattering"):
            tracepro_import.material_values(record, 300)
        values = tracepro_import.material_values(record, 300, assume_no_scattering=True)
        with pytest.raises(ValueError, match="Reference only"):
            tracepro_import.material_values(catalog.read(water, "Formula"), 300, assume_no_scattering=True)
    assert path.read_bytes() == original
    assert spectral(json.loads(values["absorption"]), [254], "mu_a")[0] == pytest.approx(14)
    with pytest.raises(ValueError, match="extrapolation"):
        spectral(json.loads(values["n"]), [249], "n")
    library.save_user_material("Fixture / Synthetic", values)
    model = builder.new_model("3D", ["optics"], "raytrace")
    mat = make_material(model, model.component.child("materials"), "Water, liquid")
    original_properties = dict(mat.props["values"])
    apply_optical_material(mat, library.lookup("Fixture / Synthetic"))
    assert mat.props["values"] == original_properties
    reloaded = type(model).from_dict(json.loads(model.to_json())).by_tag(mat.tag)
    assert reloaded.props["opt_absorption"] == values["absorption"]
    assert reloaded.meta["optical_origin"]["original"]["header"]["ID"] == 1


@pytest.mark.parametrize("uvt", library.WATER_PRESETS)
def test_native_water_has_exact_internal_uvt(uvt):
    value = library.lookup(f"Water UVT{uvt} · 254 nm / 10 mm")
    loss = json.loads(value["absorption"])
    assert np.exp(-0.01 * spectral(loss, [254], "mu_a")[0]) == pytest.approx(uvt/100, abs=1e-14)
    with pytest.raises(ValueError, match="extrapolation"):
        spectral(loss, [255], "mu_a")


def test_sellmeier_formula_uses_coefficients_and_separate_absorption():
    header = {"Name": "Synthetic dispersive medium", "Type": 2, "NTerm": 0,
              "WavelengthStart": 0.3, "WavelengthEnd": 0.8}
    header.update({f"Term{i}": value for i, value in enumerate([1, .1, .2, .01, .02, 10])})
    rows = [{"Temperature": 300, "Wavelength": wavelength, "Index-real": 0, "Index-imag": loss}
            for wavelength, loss in [(0.3, 0.02), (0.8, 0.0)]]
    record = {"kind": "bulk", "catalog": "Synthetic", "header": header, "tables": {"data": rows}}
    material = tracepro_import.material_values(record, 300, assume_no_scattering=True)
    square = 0.5**2
    expected = np.sqrt(1 + square/(square-.01) + .1*square/(square-.02) + .2*square/(square-10))
    assert spectral(json.loads(material["n"]), [500], "n")[0] == pytest.approx(expected)
    assert spectral(json.loads(material["absorption"]), [500], "mu_a")[0] == pytest.approx(12)
