"""Analytical and statistical verification of the native optical estimator."""
import json
import time

import numpy as np
import pytest

from elmerstudio.core import optical_native
from elmerstudio.core.optics import (
    Case, Material, OpticalMesh, OpticalResult, Settings, Source, Surface,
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
