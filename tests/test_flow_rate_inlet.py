"""Rate boundary setup, physical inlet areas and conservative OpenFOAM outlet flux."""
import os
import tempfile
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
    areas = np.array([[-1., 0, 0], [-2., 0, 0]])
    mesh = SimpleNamespace(points=points, faces=faces, face_areas=areas, face_centres=points[faces].mean(axis=1),
                           owner=np.arange(2), cell_centres=np.array([[.5, .5, .5], [.5, 3., .5]]),
                           patch_faces=lambda name: np.array([int(name[-1]) - 1]))
    plan = FoamPlan("spf", "simpleFoam", False, {}, sdim=3,
                    bcs={1: ("inlet_normal", {}), 2: ("inlet_normal", {})},
                    inlet_rates={1: ("common", .3), 2: ("common", .3)})
    specs = boundary_specs(plan, mesh)
    assert [s["volume_flow_rate"] for s in specs.values()] == pytest.approx([.1, .2])
    assert np.concatenate([s["values"]["U0"] for s in specs.values()]) == pytest.approx([.1, .1])


def rate_pipe(dim, family="OpenCFD", version="v2606", **inlet):
    """A round pipe (R = 5 mm) with a rate at its inlet, on the component's own mesh: the specs of the inlet, its faces and
    0/U.  The case is only written, so no OpenFOAM is needed."""
    from elmerstudio.core.backends.openfoam import case as foam_case, gmshmesh, runner
    from elmerstudio.core.backends.openfoam.dialect import dialect_for
    m = B.new_model(dim, ["spf"], "stationary")
    geometry = m.component.child("geometry")
    if dim == "2Daxi":
        m.create("geom.rectangle", geometry, index=0, w="0.005", h="0.02")
    else:
        m.create("geom.cylinder", geometry, index=0, r="0.005", h="0.02")
    B.add_material(m, "Water, liquid", all_domains=True)
    mesh = m.component.child("mesh")
    mesh.props["sequence"] = "user"
    m.create("mesh.size", mesh, mode="custom", hmax="0.0025", hmin="0.0005", hcurve="0.5", hgrad="1.3")
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.spf")
    ph.props["stokes"] = inlet.pop("stokes", False)
    next(f for f in ph.children if f.kind == "spf.fp").props.update(rho_src="user", rho="800[kg/m^3]", mu_src="user", mu="0.01")
    at = {"ymax": 0} if dim == "2Daxi" else {"zmax": 0}
    out = {"ymin": 0.02} if dim == "2Daxi" else {"zmin": 0.02}
    faces = geo.select("boundary", **at)
    B.add_feature(m, ph, "spf.inlet", faces, **inlet)
    B.add_feature(m, ph, "spf.outlet", geo.select("boundary", **out))
    st = m.studies()[0]
    st.props.update(backend="openfoam", foam_mesh="component")
    layout = gmshmesh.lay_out(m, st)
    P = foam_case.plan_case(m, st, B.study_steps(st)[0], layout, dialect=dialect_for(family, version))
    with tempfile.TemporaryDirectory(prefix="es_rate_") as d:
        pm = runner.own_mesh(P, layout, d)
        foam_case.write_case(P, layout, d)
        specs = foam_case.write_fields(P, pm, d)
        text = (Path(d) / "0" / "U").read_text()
    fl = pm.patch_faces(f"bnd{faces[0]}")
    return specs[faces[0]], np.linalg.norm(pm.face_areas[fl], axis=1), pm.faces[fl], text


RATE = 2e-3 * np.pi * 0.005 ** 2            # a mean velocity of 2 mm/s


def test_the_rate_of_an_axisymmetric_inlet_is_that_of_the_full_turn():
    spec, area, _, text = rate_pipe("2Daxi", type="volume_rate", volume_rate=repr(RATE))
    assert spec["values"]["U0"] == pytest.approx(2e-3)
    assert spec["volume_flow_rate"] == pytest.approx(2e-3 * area.sum()) and "flowRateInletVelocity" in text


def test_the_rate_through_triangles_is_conserved():
    """The faces of tetrahedra: fewer corners than the widest face of the mesh file may have."""
    spec, area, faces, _ = rate_pipe("3D", type="volume_rate", volume_rate=repr(RATE))
    assert ((faces >= 0).sum(axis=1) == 3).all()
    assert (spec["values"]["U0"] * area).sum() == pytest.approx(RATE)
    assert spec["values"]["U0"][0] == pytest.approx(2e-3, rel=0.1)          # the polygon is smaller than the circle


@pytest.mark.parametrize("stokes", [False, True])
def test_a_mass_rate_takes_the_real_density(stokes):
    """Stokes flow is solved with a density close to zero, which must not reach the inlet."""
    spec, *_ = rate_pipe("2Daxi", type="mass_rate", mass_rate=repr(800 * RATE), stokes=stokes)
    assert spec["values"]["U0"] == pytest.approx(2e-3)


def test_foam_extend_gets_the_rate_as_a_velocity():
    spec, _, _, text = rate_pipe("2Daxi", "foam-extend", "5.0", type="volume_rate", volume_rate=repr(RATE))
    assert spec["values"]["U0"] == pytest.approx(2e-3) and "flowRateInletVelocity" not in text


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
