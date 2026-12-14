"""Analytical and statistical verification of the native optical estimator."""
import json
import time

import numpy as np
import pytest

from elmerstudio.core import optical_native
from elmerstudio.core.optics import (
    Case, EvaluationGrid, Material, OpticalMesh, OpticalResult, Settings, Source, Surface,
    absorption_from_transmittance, fresnel, solve,
)


@pytest.fixture(scope="session", autouse=True)
def optical_backend():
    if not optical_native.library_path().is_file():
        optical_native.build()


def beam(power=1.0, x=1e-10):
    return Source([power], [x, 0, 0], [1, 0, 0], "collimated",
                  edge_u=[0, 1, 0], edge_v=[0, 0, 1])


def settings(**kwargs):
    return Settings(**{"packets": 16000, "batches": 16, "max_events": 2000, **kwargs})


@pytest.mark.parametrize("mua", [0, 1e-10, 0.7, 40])
def test_beer_lambert_volume_estimator_zero_absorption(mua):
    mesh = OpticalMesh.box(divisions=(8, 1, 1))
    result = solve(Case(mesh, {1: Material(absorption=mua)}, [beam(3)], settings=settings()))
    x0 = mesh.points[mesh.tetrahedra, 0].min(axis=1)
    slab = (x0*8 + 0.1).astype(int)
    got = np.bincount(slab, result.values()*mesh.volumes)
    edges = np.linspace(0, 1, 9)
    exact = 3*np.diff(edges) if mua == 0 else 3*np.exp(-mua*edges[:-1])*(-np.expm1(-mua/8))/mua
    assert np.allclose(got, exact, rtol=2e-7, atol=3e-10)
    assert np.allclose(result.values("absorbed_power_density"), mua*result.values(), atol=1e-12)
    energy = result.energy_balance()
    assert abs(energy["closure_W"]) < 1e-11
    assert energy["escaped_W"] == pytest.approx(3*np.exp(-mua), abs=2e-8)
    assert result.detector([2])["power"] == pytest.approx(energy["escaped_W"])
    assert energy["numerically_lost_W"] == 0
    print(f"Beer-Lambert mua={mua}: max slab fluence-integral error {np.max(abs(got-exact)):.3g} W m")


def test_fresnel_snell_tir_and_multilayer():
    assert fresnel(1, 1.5, 0)[0] == pytest.approx(0.04)
    reflect, angle = fresnel(1, 1.5, np.pi/4)
    assert np.sin(angle) == pytest.approx(np.sin(np.pi/4)/1.5)
    assert fresnel(1.5, 1, np.pi/3) == (1.0, None)
    mesh = OpticalMesh.box(divisions=(4, 1, 1))
    mesh.domains[mesh.centers[:, 0] >= 0.5] = 2
    result = solve(Case(mesh, {1: Material(), 2: Material(n=1.5)}, [beam()],
                        settings=settings(packets=64000)))
    # Slab between matched ambient half-space and outside: incoherent infinite-reflection sum.
    expected = (1-0.04)/(1+0.04)
    detector = result.detector([2])
    assert abs(detector["power"]-expected) < max(5*detector["standard_error"], 0.002)
    assert result.energy_balance()["escaped_W"] == pytest.approx(1)
    assert result.events[:, :, 2].sum() > 1000
    print("Multilayer transmission", detector, "exact", expected)


def diffuse_illumination():
    sources = []
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for side in (0, 1):
            position, direction, u, v = [0.0]*3, [0.0]*3, [0.0]*3, [0.0]*3
            position[axis] = 1e-10 if side == 0 else 1-1e-10
            direction[axis] = 1 if side == 0 else -1
            u[other[0]], v[other[1]] = 1, 1
            sources.append(Source([1/6], position, direction, "Lambertian", u, v))
    return sources


@pytest.mark.parametrize("phase,g,mus", [("isotropic", 0, 0), ("isotropic", 0, 8),
                                       ("HG", 0.8, 12), ("Rayleigh", 0, 8)])
def test_scattering_mean_path_invariance(phase, g, mus):
    # Isotropic illumination: <L>=4V/A=2/3 m, independent of elastic scattering.
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    result = solve(Case(mesh, {1: Material(scattering=mus, phase=phase, g=g)}, diffuse_illumination(),
                        settings=settings(packets=32000)))
    paths = result.scores[:, 0, :, 0].sum(axis=1)
    se = paths.std(ddof=1)/np.sqrt(len(paths))
    assert abs(paths.mean()-2/3) < max(5*se, 0.006)
    assert result.energy_balance()["escaped_W"] == pytest.approx(1, abs=1e-10)
    assert result.diagnostics()["transport_resolved"]
    if mus:
        assert result.events[:, :, 1].sum() > 32000
    print(f"Mean-path invariance {phase} mu_s={mus}: {paths.mean():.7f} +/- {se:.3g} m, exact 2/3")


def test_spectral_heterogeneity_and_surface_accounting():
    mesh = OpticalMesh.box(divisions=(4, 2, 2))
    mesh.domains[mesh.centers[:, 0] > 0.5] = 2
    source = beam()
    source.power = [2, 3]
    mat = Material(absorption=[[200, 1], [300, 2]])
    case = Case(mesh, {1: Material(), 2: mat}, [source], [200, 300],
                {2: Surface(absorption=0.25)}, settings())
    result = solve(case)
    expected = sum(p*np.exp(-mu*0.5) for p, mu in [(2, 1), (3, 2)])
    eb = result.energy_balance()
    assert eb["escaped_W"] == pytest.approx(expected*0.75, abs=1e-8)
    assert eb["surface_absorbed_W"] == pytest.approx(expected*0.25, abs=1e-8)
    assert abs(eb["closure_W"]) < 1e-10
    assert np.allclose(result.values(), sum(result.values(band=i) for i in (0, 1)))


def test_reflective_cavity_and_divergence_guard():
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    surfaces = {i: Surface(specular=1) for i in range(1, 7)}
    case = Case(mesh, {1: Material()}, [Source()], surfaces=surfaces, settings=settings(packets=1600))
    with pytest.raises(ValueError, match="finite steady-state"):
        solve(case)
    case.materials[1].absorption = 2
    result = solve(case)
    assert result.energy_balance()["volume_absorbed_W"] == pytest.approx(1, abs=1e-8)
    assert np.dot(result.values(), mesh.volumes) == pytest.approx(0.5, abs=1e-8)
    assert result.diagnostics()["transport_resolved"]


def test_thread_reproducibility_uncertainty_and_roundtrip(tmp_path):
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    case = Case(mesh, {1: Material(absorption=0.2, scattering=3)}, [Source()],
                settings=settings(packets=4000, threads=1))
    one = solve(case)
    case.settings.threads = 4
    many = solve(case)
    assert np.array_equal(one.scores, many.scores)
    assert np.array_equal(one.balances, many.balances)
    assert np.all(np.isfinite(one.standard_error()))
    case.save(tmp_path / "case.npz")
    assert Case.load(tmp_path / "case.npz").digest() == case.digest()
    many.save(tmp_path / "result.npz")
    restored = OpticalResult.load(tmp_path / "result.npz")
    assert np.array_equal(restored.values(), many.values())
    restored.export(tmp_path / "cells.csv")
    restored.export(tmp_path / "cells.vtu")
    assert json.loads((tmp_path / "cells.json").read_text())["units"]["fluence_rate"] == "W/m^2"
    assert np.isfinite(restored.evaluate([[0.3, 0.4, 0.5]])).all()
    with pytest.raises(ValueError, match="outside"):
        restored.evaluate([[10, 0, 0]])


def test_partial_results_are_not_silent_physical_fields():
    case = Case(OpticalMesh.box(divisions=(1, 1, 1)), {1: Material(scattering=100)},
                [Source()], settings=settings(packets=160, max_events=2))
    result = solve(case)
    assert result.energy_balance()["event_limited_W"] > 0.5
    with pytest.raises(ValueError, match="unresolved"):
        result.evaluate([[0.5, 0.5, 0.5]])
    done = []
    result = solve(case, cancel=lambda: bool(done), progress=lambda n, total: done.append(n))
    assert result.metadata["cancelled"]
    with pytest.raises(ValueError, match="partial"):
        result.evaluate([[0.5, 0.5, 0.5]])
    with pytest.raises(ValueError, match="cancelled"):
        solve(case, cancel=lambda: True)


def test_validation_properties_and_transmission():
    assert absorption_from_transmittance(0.9, 0.01, nonscattering=True) == pytest.approx(10.5360515658)
    with pytest.raises(ValueError, match="scattering"):
        absorption_from_transmittance(0.9, 0.01)
    with pytest.raises(ValueError, match="not both"):
        Material(absorption=1, kappa=0.1).coefficients([254])
    with pytest.raises(ValueError, match="extrapolation"):
        Material(n=[[300, 1], [400, 2]]).coefficients([254])
    assert Material(kappa=1e-6).coefficients([254])[0, 1] == pytest.approx(4*np.pi*1e-6/254e-9)
    with pytest.raises(ValueError, match="phase"):
        Material(phase="Mie").coefficients([254])
    with pytest.raises(ValueError, match="sum"):
        Surface(specular=0.8, diffuse=0.3).coefficients([254])


def test_cpu_performance(capsys):
    case = Case(OpticalMesh.box(divisions=(4, 4, 4)), {1: Material(absorption=0.1, scattering=5)},
                [Source()], settings=settings(packets=100000, threads=4))
    start = time.perf_counter()
    result = solve(case)
    duration = time.perf_counter()-start
    assert result.diagnostics()["transport_resolved"]
    with capsys.disabled():
        print(f"\nOptical 100k packets/4 threads: {duration:.3f}s, {result.events.sum(axis=(0,1))} events")


def test_independent_voxel_tracklength_not_resampled_cell_averages(tmp_path):
    mesh = OpticalMesh.box(divisions=(1, 1, 1))
    grid = EvaluationGrid([0, 0, 0], [1/13, 1/3, 1/5], [13, 3, 5])
    case = Case(mesh, {1: Material(absorption=2)}, [beam(4)], settings=settings(packets=4000),
                evaluation_grid=grid, bandwidths_nm=[2])
    result = solve(case)
    values, se = result.grid_values()
    got = values.reshape(grid.shape).sum(axis=(1, 2))*grid.volume
    edges = np.linspace(0, 1, 14)
    expected = 2*np.exp(-2*edges[:-1])*(-np.expm1(-2/13))
    assert np.allclose(got, expected, atol=1e-9)
    assert np.sum(values)*grid.volume == pytest.approx(np.dot(result.values(), mesh.volumes), abs=1e-10)
    assert np.allclose(result.spectral_density()[0], result.values()/2)
    result.save(tmp_path/"independent.npz")
    restored = OpticalResult.load(tmp_path/"independent.npz")
    assert np.array_equal(restored.grid_scores, result.grid_scores)
    restored.export_grid(tmp_path/"independent.vti")
    print("Independent 13x3x5 evaluation grid on 6 transport tetrahedra, max slab error",
          np.max(abs(got-expected)))


def test_independent_grid_scores_repeated_scattering_paths():
    mesh = OpticalMesh.box(divisions=(3, 3, 3))
    case = Case(mesh, {1: Material(absorption=0.2, scattering=8)}, [Source()],
                settings=settings(packets=4000), evaluation_grid=EvaluationGrid([0, 0, 0], [0.25]*3, [4]*3))
    result = solve(case)
    for quantity in ("fluence_rate", "absorbed_power_density"):
        values, _ = result.grid_values(quantity)
        assert values.sum()*0.25**3 == pytest.approx(np.dot(result.values(quantity), mesh.volumes), abs=1e-10)


@pytest.mark.parametrize("phase,g,expected_mean,expected_second", [
    ("isotropic", 0, 0, 1/3), ("HG", 0.8, 0.8, (1+2*0.8**2)/3),
    ("HG", 0.99, 0.99, (1+2*0.99**2)/3), ("HG", -0.5, -0.5, 0.5),
    ("Rayleigh", 0, 0, 0.4), ("tabulated", 0, 0.2, 1/3)])
def test_actual_native_phase_function_moments(phase, g, expected_mean, expected_second):
    table = [[-1, 0.4/(4*np.pi)], [1, 1.6/(4*np.pi)]] if phase == "tabulated" else None
    material = Material(phase=phase, g=g, phase_table=table)
    mu = optical_native.phase_samples(material, 200000)
    assert abs(mu.mean()-expected_mean) < 5*mu.std()/np.sqrt(len(mu))
    assert abs((mu*mu).mean()-expected_second) < 5*(mu*mu).std()/np.sqrt(len(mu))
    print(phase, "mean cosine", mu.mean(), "second moment", (mu*mu).mean())


def test_tabulated_scattering_mean_path_and_normalisation():
    table = [[-1, 0.4/(4*np.pi)], [1, 1.6/(4*np.pi)]]
    mat = Material(scattering=8, phase="tabulated", phase_table=table)
    result = solve(Case(OpticalMesh.box(divisions=(2, 2, 2)), {1: mat}, diffuse_illumination(),
                        settings=settings(packets=32000)))
    paths = result.scores[:, 0, :, 0].sum(axis=1)
    assert abs(paths.mean()-2/3) < 5*paths.std(ddof=1)/np.sqrt(len(paths))
    with pytest.raises(ValueError, match="integrate to one"):
        Material(phase="tabulated", phase_table=[[-1, 1], [1, 1]]).phase_distribution()


@pytest.mark.parametrize("mua,mus", [(0, 8), (2, 8)])
def test_spatially_uniform_radiance_equilibrium(mua, mus):
    # Phi=1: isotropic boundary inflow P=A/4 and volume emission P=mu_a*V.
    # This is an exact local RTE solution, including absorption AND multiple scattering.
    sources = diffuse_illumination()
    for s in sources:
        s.power = [0.25]
    if mua:
        sources.append(Source([mua], [0, 0, 0], edge_u=[1, 0, 0], edge_v=[0, 1, 0], edge_w=[0, 0, 1]))
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    result = solve(Case(mesh, {1: Material(absorption=mua, scattering=mus)}, sources,
                        settings=settings(packets=128000), evaluation_grid=EvaluationGrid([0,0,0], [0.25]*3, [4]*3)))
    for mean, se in ((result.values(), result.standard_error()), result.grid_values()):
        z = (mean-1)/se
        assert np.mean(z*z) < 2.5
        assert np.max(abs(z)) < 6
        assert np.sqrt(np.mean((mean-1)**2)) < 0.04
    assert result.diagnostics()["transport_resolved"]
    eb = result.energy_balance()
    assert abs(eb["volume_absorbed_W"]-mua) <= 5*eb["standard_error_W"]["volume_absorbed_W"]+1e-10
    print(f"Spatial RTE equilibrium mu_a={mua} mu_s={mus}: RMS error {np.sqrt(np.mean((result.values()-1)**2)):.4g}")


def test_isotropic_point_source_inverse_square_volume_field():
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    grid = EvaluationGrid([0, 0, 0], [0.125]*3, [8]*3)
    result = solve(Case(mesh, {1: Material()}, [Source()],
                        settings=settings(packets=256000), evaluation_grid=grid))
    centers = np.stack(np.meshgrid(*([np.arange(8)*0.125+0.0625]*3), indexing="ij"), axis=-1).reshape(-1, 3)
    selected = np.linalg.norm(centers-0.5, axis=1) > 0.2
    nodes, weights = np.polynomial.legendre.leggauss(6)
    offsets = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)*0.0625
    quadrature = np.einsum("i,j,k->ijk", weights, weights, weights).ravel()/8
    expected = (1/(4*np.pi*((centers[:, None, :]+offsets[None, :, :]-0.5)**2).sum(axis=2))) @ quadrature
    mean, se = result.grid_values()
    z = ((mean-expected)/se)[selected]
    assert np.mean(z*z) < 2
    relative = np.sqrt(np.mean(((mean/expected-1)[selected])**2))
    assert relative < 0.04
    print("Inverse-square voxel-average RMS relative error:", relative)


def test_native_refraction_and_total_internal_reflection_histories():
    mesh = OpticalMesh.box(divisions=(2, 1, 1))
    mesh.domains[mesh.centers[:, 0] > 0.5] = 2
    src = Source([1], [0.25, 0.1, 0.37], [np.cos(np.pi/6), np.sin(np.pi/6), 0], "collimated")
    case = Case(mesh, {1: Material(), 2: Material(n=1.5)}, [src],
                settings=settings(packets=1024, histories=64, max_events=100))
    result = solve(case)
    expected_y = 0.1+0.25*np.tan(np.pi/6)+0.5*np.tan(np.arcsin(1/3))
    direct = []
    for history in result.histories:
        p = history[np.isfinite(history[:, 0]), :3]
        if np.isclose(p[-1, 0], 1) and np.all(np.diff(p[:, 0]) >= -1e-12):
            direct.append(p[-1, 1])
    assert len(direct) > 40
    assert np.allclose(direct, expected_y, atol=1e-12)
    case.sources[0] = Source([1], [0.75, 0.1, 0.37], [-0.5, np.sqrt(3)/2, 0], "collimated")
    tir = solve(case)
    for history in tir.histories:
        p = history[np.isfinite(history[:, 0]), :3]
        assert p[:, 0].min() >= 0.5-1e-12
    assert tir.events[:, :, 2].sum() >= 1024


def test_surface_export_and_histories_across_native_waves(tmp_path):
    import pyvista as pv
    case = Case(OpticalMesh.box(divisions=(2, 1, 1)), {1: Material()}, [beam()],
                surfaces={2: Surface(absorption=0.25)},
                settings=settings(packets=128, batches=8, histories=48, max_events=100))
    result = solve(case)
    assert len(result.histories) == 48
    rays = result.ray_polydata()
    assert rays.n_lines == 48
    assert np.array_equal(np.unique(rays["photon_id"]), np.arange(48))
    assert rays["batch_packet_power_W"].max() == pytest.approx(1/16)
    rays.save(tmp_path/"rays.vtp")
    assert pv.read(tmp_path/"rays.vtp").n_lines == 48
    surface = result.surface_mesh()
    assert surface["area_m2"].sum() == pytest.approx(6)
    assert surface["absorbed_W"].sum() == pytest.approx(0.25)
    assert surface["escaped_W"].sum() == pytest.approx(0.75)
    assert np.all(surface["exterior"] == 1)
    surface.save(tmp_path/"surfaces.vtp")
    assert pv.read(tmp_path/"surfaces.vtp")["escaped_W"].sum() == pytest.approx(0.75)
    case.settings.threads = 4
    parallel = solve(case)
    assert np.array_equal(parallel.histories, result.histories, equal_nan=True)


def test_packet_count_uncertainty_convergence():
    mesh = OpticalMesh.box(divisions=(2, 2, 2))
    ratios, errors = [], []
    for seed in (3, 17, 31):
        uncertainty, error = [], []
        for packets in (8000, 128000):
            sources = diffuse_illumination()
            for source in sources:
                source.power = [0.25]
            result = solve(Case(mesh, {1: Material(scattering=8)}, sources,
                                settings=settings(packets=packets, seed=seed)))
            uncertainty.append(np.sqrt(np.mean(result.standard_error()**2)))
            error.append(np.sqrt(np.mean((result.values()-1)**2)))
        ratios.append(uncertainty[0]/uncertainty[1])
        errors.append(error)
    assert 3.3 < np.mean(ratios) < 4.7  # sqrt(128000/8000)
    assert np.mean(errors, axis=0)[1] < np.mean(errors, axis=0)[0]/2
    print("16-fold packet increase: uncertainty ratios", ratios, "RMS errors", errors)


def test_lambertian_surface_reflection_angular_moments():
    case = Case(OpticalMesh.box(divisions=(1, 1, 1)), {1: Material()},
                [Source([1], [0.5, 0.5, 0.5], [1, 0, 0], "collimated")],
                surfaces={2: Surface(diffuse=1)},
                settings=settings(packets=4000, batches=8, histories=4000, max_events=100))
    result = solve(case)
    result.require_resolved()
    cosines = []
    for history in result.histories:
        p = history[np.isfinite(history[:, 0]), :3]
        hit = np.flatnonzero(abs(p[:, 0]-1) < 1e-12)[0]
        segments = np.diff(p[hit:], axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        first = np.flatnonzero(lengths > 1e-12)[0]
        cosines.append(-segments[first, 0]/lengths[first])
    cosines = np.array(cosines)
    for sample, exact in ((cosines, 2/3), (cosines**2, 0.5)):
        assert abs(sample.mean()-exact) < 5*sample.std(ddof=1)/np.sqrt(len(sample))


def test_curved_dielectric_sphere_mesh_convergence():
    from elmerstudio.core import builder as B
    from elmerstudio.core.optical_nodes import configuration
    model = B.new_model("3D", [], None)
    model.create("geom.sphere", model.component.child("geometry"), index=0, r="0.5")
    node = model.create("results.optical", model.results, packets=128000, batches=16, threads=4)
    model.create("optical.material", node, n="1.5").selection.all = True
    model.create("optical.source", node, position="0 0 0")
    # Central isotropic emitter: first path R, then 2R per reflected diameter.
    exact = 0.5*(1+0.04)/(1-0.04)
    errors = []
    for preset in (9, 5, 3):
        node.props["mesh_size"] = preset
        case = configuration(model, node)
        result = solve(case)
        result.require_resolved()
        assert result.energy_balance()["numerically_lost_W"] == 0
        paths = result.scores[:, 0, :, 0].sum(axis=1)
        errors.append(abs(paths.mean()/exact-1))
        print("Dielectric sphere:", case.mesh.n_cells, "cells, relative path error", errors[-1])
    assert errors[-1] < 0.01
    assert errors[-1] < errors[0]/2
