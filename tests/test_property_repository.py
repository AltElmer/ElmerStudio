"""Synthetic known-unit TracePro conversions and the generated library lifecycle."""
import json
import math

import pytest

from elmerstudio.core import optical_catalog, tracepro_import as tp
from elmerstudio.core.optics import spectral
from test_optical_catalog import source  # noqa: F401 (fixture)
from elmerstudio.core.property_repository import (ConversionPolicy, imported_names, imported_property,
                                                   material_snapshot, rebuild_conversions)


def sample(wavelength, absorption=.015):
    return {"Temperature": 293., "Wavelength": wavelength, "Index-real": 0., "Index-imag": absorption}


def trace_record(kind, header, rows):
    return dict(kind=kind, catalog="Synthetic examples", header={"Name": "Synthetic", **header},
                tables={"data": rows})


def test_schott_and_duplicate_repairs_respect_bounds():
    a = [2.25, .02, .003, .00004, 0, 0]
    record = trace_record("bulk", dict(Type=1, NTerm=0, WavelengthStart=.45, WavelengthEnd=.65,
                                       **{f"Term{i}": x for i, x in enumerate(a)}),
                          [sample(.7), sample(.4), sample(.4)])
    values = tp.material_values(record, 293., assume_no_scattering=True)
    expected = math.sqrt(2.25+.02*.5**2+.003/.5**2+.00004/.5**4)
    assert spectral(json.loads(values["n"]), [500.], "index")[0] == pytest.approx(expected)
    assert spectral(json.loads(values["absorption"]), [500.], "absorption")[0] == 15
    assert any(note.startswith("Removed") for note in values["optical_origin"]["conversion_notes"])
    with pytest.raises(ValueError, match="validity"):
        spectral(json.loads(values["n"]), [651.], "index")
    record["tables"]["data"].append(sample(.4, .2))
    with pytest.raises(ValueError, match="Conflicting"):
        tp.material_values(record, 293., assume_no_scattering=True)


def test_abg_constant_integrates_to_a_passive_absolute_partition():
    rec = trace_record("surface", dict(InteractionType=0, AngleType=1, ScatterModel=1, Polarization=0, SolveName="BRDF"), [
        {"Temperature": 293, "Wavelength": 0, "Side": 0, "IncidentAngle": 0,
         "S-SpecRefl": .1, "S-SpecAbso": .6, "S-SpecTran": 0,
         "P-SpecRefl": .1, "P-SpecAbso": .6, "P-SpecTran": 0,
         "ACoefBRDF": .3*1.1/math.pi, "BCoefBRDF": .1, "gCoefBRDF": 0}])
    result = tp.surface_profile(rec, 293, confirm_scalar=True)
    assert result["finish"] == "absolute"
    assert float(result["diffuse"]) == pytest.approx(.3)
    assert sum(float(result[k]) for k in ("specular", "diffuse", "absorption", "transmission")) == pytest.approx(1)
    rec["tables"]["data"][0]["ACoefBRDF"] *= .5
    with pytest.raises(ValueError, match="complete"):
        tp.surface_profile(rec, 293, confirm_scalar=True)
    rec["tables"]["data"][0]["ACoefBRDF"] *= 2.
    rec["tables"]["data"][0]["gCoefBRDF"] = 2
    with pytest.raises(ValueError, match="nonconstant"):
        tp.surface_profile(rec, 293, confirm_scalar=True)


def test_source_mapping_requires_physical_basis_and_supports_documented_cone():
    h = dict(SpectralType=3, AngularType=0, Angle1=25, Units=0, Quantity=1)
    row = dict(Temperature=293, Wavelength=.254, Emissivity=.4, PolarAngle=0, AzimuthAngle=0)
    rec = trace_record("source", h, [row])
    result = tp.radiometric_source_profile(rec, 293)
    assert result["cone_deg"] == "25.0"
    assert result["angular"] == "Lambertian"
    assert json.loads(result["spectrum"]) == [[254, .4]]
    rec["tables"]["data"].append(dict(row, Wavelength=.40))
    with pytest.raises(ValueError, match="broadband conversion"):
        tp.radiometric_source_profile(rec, 293, broadband="density")
    rec["header"]["Description"] = "Unweighted physical spectrum"
    assert tp.radiometric_source_profile(rec, 293, broadband="density")["spectrum_mode"] == "density"
    rec["header"]["Description"] = "Germicidally weighted lamp spectrum"
    with pytest.raises(ValueError, match="broadband conversion"):
        tp.radiometric_source_profile(rec, 293, broadband="density")


def test_batch_rebuild_idempotent_and_cancelled_changes_are_atomic(source, tmp_path):
    native = tmp_path / "native.sqlite3"
    with tp.open_database(source) as db:
        optical_catalog.import_catalog(db, path=native, dry_run=False)
    policy = ConversionPolicy(zero_scattering=True, symmetric_surfaces=True)
    first = rebuild_conversions(policy, path=native)
    assert first["bulk"] > 0
    names = imported_names("bulk", path=native)
    material = material_snapshot(names[0][0], path=native)
    assert material["optical_origin"]["raw_sha256"]
    assert rebuild_conversions(policy, path=native)["unchanged"] >= first["bulk"]
    with pytest.raises(InterruptedError):
        rebuild_conversions(ConversionPolicy(), path=native, progress=lambda *_: False)
    source.rename(tmp_path / "hidden.db")
    assert material_snapshot(names[0][0], path=native) == material
    assert imported_property("bulk", names[0][0], path=native)["property_id"] == material["property_id"]


@pytest.mark.parametrize("angular", ["Lambertian", "isotropic"])
def test_truncated_surface_emission_preserves_power_and_nonuniform_solid_angle(angular):
    import numpy as np
    from elmerstudio.core import optics, ray_optics
    from test_ray_optics import slab

    model, physics, study, _ = slab()
    feature = physics.child("optics.surfsrc")
    feature.props.update(angular=angular, cone_deg="30")
    ray_optics.raytrace_step(study).props.update(packets=12000, histories=0)
    case = ray_optics.configuration(model, study)
    packets, _ = optics._launch(case, 0, 0)
    mu_min = math.cos(math.radians(30))
    forward = packets[:, 3]
    expected = (2*(1-mu_min**3)/(3*(1-mu_min**2)) if angular == "Lambertian" else (1+mu_min)/2)
    assert np.all(forward >= mu_min-1e-12)
    assert forward.mean() == pytest.approx(expected, abs=.002)
    assert packets[:, 6].sum() == pytest.approx(.6)
    assert case.description()["sources"][0]["cone_deg"] == 30
    assert "cone_deg" not in optics.Source().description()
