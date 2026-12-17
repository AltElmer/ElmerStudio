"""Rate boundary setup, physical inlet areas and conservative OpenFOAM outlet flux."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam import dicts
from elmerstudio.core.backends.openfoam.case import FoamPlan, boundary_specs
from elmerstudio.core.backends.openfoam.polymesh import PolyMesh
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.sif import SifError, build_sif
from elmerstudio.core.study_runner import StudyRunner
from test_openfoam import L_thick, _is_time, channel


def test_elmer_rate_sif_and_revolved_inlet_area():
    for space, speed, measure in (("2D", .001, .1), ("2Daxi", .001/np.pi, np.pi/100.)):
        model = B.new_model(space, ["spf"], "stationary")
        model.create("geom.rectangle", model.component.child("geometry"), index=0, w=".1", h=".2")
        geo = build_geometry(model, display=False)
        ph = model.component.child("physics.spf")
        B.add_material(model, "Water, liquid", all_domains=True)
        faces = geo.select("boundary", ymax=0)
        rate = speed * measure
        model.global_defs.child("params").props["table"] = [{"name": "Q", "expr": f"{rate}[m^3/s]", "descr": ""}]
        inlet = B.add_feature(model, ph, "spf.inlet", faces, type="volume_rate", volume_rate="Q")
        st = model.studies()[0]
        step = B.study_steps(st)[0]
        text = build_sif(model, st, step, geo).text
        values = [float(line.split()[-1]) for line in text.splitlines() if "Velocity 1 =" in line]
        assert min(values) == pytest.approx(-speed)
        if space == "2Daxi":
            assert geo.revolved_boundary_measure[faces[0]] == pytest.approx(measure)
        inlet.props["volume_rate"] = "1[kg/s]"
        with pytest.raises(SifError, match="expected a rate"):
            build_sif(model, st, step, geo)


def test_openfoam_distributes_one_group_rate_over_unequal_patches():
    points = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1],
                       [0, 2, 0], [0, 4, 0], [0, 4, 1], [0, 2, 1]], float)
    faces = np.arange(8).reshape(2, 4)
    mesh = SimpleNamespace(points=points, faces=faces, face_centres=points[faces].mean(axis=1),
                           owner=np.arange(2), cell_centres=np.array([[.5, .5, .5], [.5, 3., .5]]),
                           patch_faces=lambda name: np.array([int(name[-1]) - 1]))
    plan = FoamPlan("spf", "simpleFoam", False, {}, sdim=3,
                    bcs={1: ("inlet_normal", {}), 2: ("inlet_normal", {})},
                    inlet_rates={1: ("common", .3), 2: ("common", .3)})
    specs = boundary_specs(plan, mesh)
    assert [s["volume_flow_rate"] for s in specs.values()] == pytest.approx([.1, .2])
    assert np.concatenate([s["values"]["U0"] for s in specs.values()]) == pytest.approx([.1, .1])


@pytest.mark.parametrize(("kind", "value", "turbulent"), [
    ("volume_rate", ".6[L/min]", False), ("mass_rate", "36[kg/h]", True),
])
def test_openfoam_rate_outlet_flux(openfoam, tmp_path, kind, value, turbulent):
    model, _, _, outlets = channel(N=10, Lf=4., inlet="uniform", rho=1000.)
    ph = model.component.child("physics.spf")
    ph.child("spf.inlet").props.update(type=kind, **{kind: value})
    if turbulent:
        ph.props.update(turbulence_model="k_omega_sst")
    st = model.studies()[0]
    st.props["backend"] = "openfoam"
    folder = StudyRunner(model, st, str(tmp_path), None).run()[0]
    case = Path(folder) / "foam"
    mesh = PolyMesh(str(case))
    t = max((float(x), x) for x in os.listdir(case) if _is_time(x) and float(x) > 0)[1]
    U = dicts.read_internal_field(str(case / t / "U"), 3)[0]
    fl = np.concatenate([mesh.patch_faces(f"bnd{b}") for b in outlets])
    points = mesh.points[mesh.faces[fl]]
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 3] - points[:, 0])
    flux = float(np.einsum("ij,ij->", U[mesh.owner[fl]], cross)) / L_thick(mesh)
    print(f"{kind}, turbulent={turbulent}: independently integrated outlet {flux:.12g} m^3/s per metre")
    assert flux == pytest.approx(1e-5, rel=1e-5)
    inlet_dict = (case / "0" / "U").read_text()
    assert "type flowRateInletVelocity;" in inlet_dict
    assert "volumetricFlowRate " in inlet_dict
