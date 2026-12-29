import numpy as np
import pytest

from elmerstudio.core.optics import Case, Material, OpticalMesh, Settings, Source, solve
from elmerstudio.core.optical_fields import OpticalExposure, add_exposure
from elmerstudio.core.particles import MeshField, Release, TrackingSettings, trace
from test_optics import optical_backend


def test_independent_3d_mesh_exposure_no_narrow_region_skipping():
    optical_mesh = OpticalMesh.box(divisions=(100, 1, 1))
    result = solve(Case(optical_mesh, {1: Material()}, [Source()],
                        settings=Settings(packets=400, batches=4)))
    # Known discontinuous cell-average field, independent of optical sampling noise.
    intensity = np.where((optical_mesh.centers[:, 0] > 0.50)
                         & (optical_mesh.centers[:, 0] < 0.51), 1000.0, 2.0)
    result.scores[:, :, :, 0] = intensity * optical_mesh.volumes
    field = OpticalExposure(result)
    cfd_mesh = OpticalMesh.box(divisions=(1, 2, 2))
    velocity = np.tile([1, 0, 0], (len(cfd_mesh.points), 1))
    flow = MeshField(cfd_mesh.grid, lambda i: velocity)
    trajectory = trace(flow, Release([[0.1, 0.23, 0.37]]),
                       TrackingSettings(max_time=0.8, max_step=0.8))
    coupled = add_exposure(trajectory, {"fluence": field})
    p = coupled.trajectories[0]
    assert p.integrals["fluence"][-1] == pytest.approx(2*0.79+1000*0.01, abs=1e-10)
    assert "fluence" not in trajectory.trajectories[0].integrals
    assert p.particle_id == 0 and p.status == "max_time" and p.statistical_weight == 1
    assert coupled.metadata["exposure_standard_error_J_m2"]["fluence"]["0"] == 0
    print("Independent-mesh narrow-sheet dose", p.integrals["fluence"][-1], "exact", 11.58)


def test_segment_exposure_outside_and_spectral_action_weights():
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    result = solve(Case(mesh, {1: Material()}, [Source(power=[1, 2])], [254, 280],
                        settings=Settings(packets=400, batches=4)))
    result.scores[:, 0, :, 0] = 3*mesh.volumes
    result.scores[:, 1, :, 0] = 5*mesh.volumes
    field = OpticalExposure(result, action_weights=[0.1, 0.4])
    dose, se = field.integrate([[0.2, 0.3, 0.4], [0.8, 0.3, 0.4]], [7, 9])
    assert dose[-1] == pytest.approx(4.6)
    assert se == pytest.approx(0)
    with pytest.raises(ValueError, match="leaves"):
        field.integrate([[0.2, 0.3, 0.4], [1.8, 0.3, 0.4]], [0, 1])
    with pytest.raises(ValueError, match="outside"):
        field.evaluate([[2, 2, 2]])
