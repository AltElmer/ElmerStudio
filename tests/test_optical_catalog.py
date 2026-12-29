"""The public fixture is synthetic and intentionally includes ambiguous and unsupported records."""
import json
import sqlite3
from contextlib import closing

import pytest

from elmerstudio.core import optical_catalog as native, optical_library as library, tracepro_import as external


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "synthetic.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE MaterialCatalogs (Name, "Table");
            INSERT INTO MaterialCatalogs VALUES ('Test catalog','Test');
            CREATE TABLE "MATL-Test" (Name, Type, NTerm, Description);
            INSERT INTO "MATL-Test" VALUES
                ('Clear',0,0,'Synthetic Test Manufacturer'), ('Ambiguous',0,0,'A'), ('Ambiguous',2,0,'B'),
                ('Bad',0,0,''), ('Different model',4,0,'');
            CREATE TABLE "MATL-Test-Data" (Name, Temperature, Wavelength, "Index-real", "Index-imag");
            INSERT INTO "MATL-Test-Data" VALUES
                ('Clear',300,.25,1.4,.01), ('Clear',300,.26,1.41,.02),
                ('Bad',300,.25,1.4,-1), ('Bad',300,.26,1.41,0),
                ('Different model',300,.25,1.4,0);
            CREATE TABLE FluoresCatalogs (Name, "Table");
            INSERT INTO FluoresCatalogs VALUES ('Synthetic fluorescence','Example');
            CREATE TABLE "FLUORES-Example" (Name, Custom);
            INSERT INTO "FLUORES-Example" VALUES ('Fluor',x'52');
        """)
    return path


def test_catalog_dry_run_import_update_and_portability(source, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    library.save_user_material("My material", {"n": "1.5"})
    custom = library.user_library_path().read_bytes()
    original = source.read_bytes()
    with external.open_database(source) as db:
        stats = native.import_catalog(db)
        assert stats == {"Conditional": 1, "Invalid": 2, "Reference only": 2, "added": 5}
        assert not native.catalog_path().exists()
        assert native.import_catalog(db, dry_run=False) == stats
        assert native.import_catalog(db)["unchanged"] == 5
    assert source.read_bytes() == original
    assert library.user_library_path().read_bytes() == custom
    local = native.NativeCatalog()
    material, fluor = local.catalogs()
    match, = local.entries(material, search="manufacturer", wavelength=254., status="Conditional")
    assert match["name"] == "Clear"
    duplicate = local.read(material, "Ambiguous")
    assert len(duplicate["ambiguous_headers"]) == 2
    with pytest.raises(ValueError, match="multiple headers"):
        external.material_values(duplicate, 300., assume_no_scattering=True)
    assert local.read(fluor, "Fluor")["header"]["Custom"]["bytes"] == "Ug=="
    with closing(sqlite3.connect(source)) as db, db:
        db.execute('UPDATE "MATL-Test" SET Description=? WHERE Name=?', ("Updated", "Clear"))
    with external.open_database(source) as db:
        assert native.import_catalog(db, dry_run=False)["conflict"] == 1
        assert "Manufacturer" in local.read(material, "Clear")["header"]["Description"]
        assert native.import_catalog(db, dry_run=False, replace=True)["updated"] == 1
    source.unlink()
    updated = local.read(material, "Clear")
    assert updated["native_id"] == match["id"]
    assert updated["header"]["Description"] == "Updated"
    values = external.material_values(updated, 300., assume_no_scattering=True)
    assert json.loads(values["absorption"]) == [[250., 10.], [260., 20.]]
    assert list(native.catalog_path().parent.glob("*.bak"))


def test_cancelled_import_rolls_back(source, tmp_path):
    dest = tmp_path / "out.sqlite3"

    def cancel(done, total):
        assert total == 5
        if done >= 2:
            raise InterruptedError

    with external.open_database(source) as db, pytest.raises(InterruptedError):
        native.import_catalog(db, path=dest, dry_run=False, progress=cancel)
    assert not native.NativeCatalog(dest).catalogs()


def test_desktop_catalog_filter_and_explicit_activation(source, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from elmerstudio.ui.tracepro_browser import TraceProBrowser

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    with external.open_database(source) as db:
        native.import_catalog(db, dry_run=False)
    source.unlink()
    dialog = TraceProBrowser(native.NativeCatalog())
    try:
        dialog.search.setText("test manufacturer")
        assert dialog.properties.count() == 1
        assert dialog.record["header"]["Name"] == "Clear"
        assert dialog.index.lines and dialog.loss.lines
        assert not dialog.save.isEnabled()
        dialog.assumption.setChecked(True)
        assert dialog.save.isEnabled()
        monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
        dialog.import_selected()
        dialog.import_selected()
        values, = library.user_library().values()
        assert json.loads(values["absorption"]) == [[250., 10.], [260., 20.]]
        assert values["optical_origin"]["original"]["native_id"] == dialog.record["native_id"]
        dialog.wavelength.setValue(270.0)
        assert not dialog.properties.count()
    finally:
        dialog.close()
        app.processEvents()
