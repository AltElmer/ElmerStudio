"""TracePro-class optical engine features checked against analytic results: thin-film coatings (transfer matrix),
ABg scatter, ambient exterior with re-entry, ray-file sources, path sorting and the bounded optimizer."""
import numpy as np
import pytest

from elmerstudio.core import optical_native as nat, optical_surfaces as osf, optics as o
from elmerstudio.core.bounded_search import minimise
from test_optics import optical_backend  # noqa: F401  (fixture)


def slabs(z0s, thickness=0.1):
    """Disjoint 1 x 1 x thickness slabs at heights z0s; faces z0 -> label 10(i+1), z0+t -> 10(i+1)+1."""
    pts, tets, doms, off = [], [], [], 0
    for i, z0 in enumerate(z0s):
        b = o.OpticalMesh.box((1, 1, thickness), (2, 2, 1), (0, 0, z0))
        pts.append(b.points)
        tets.append(b.tetrahedra + off)
        doms += [i + 1] * len(b.tetrahedra)
        off += len(b.points)
    m = o.OpticalMesh(np.vstack(pts), np.vstack(tets), np.array(doms))
    for i, z0 in enumerate(z0s):
        for k, z in ((0, z0), (1, z0 + thickness)):
            m.face_labels[np.all(np.abs(m.points[m.faces, 2] - z) < 1e-9, axis=1)] = 10 * (i + 1) + k
    return m


def beam():
    return o.Source(power=[1.0], position=[0.5, 0.5, -0.3], direction=[0, 0, 1], angular="collimated")


def ambient(**kw):
    return o.Settings(**{"packets": 40000, "batches": 8, "threads": 2, "ambient": True, **kw})


# ------------------------------------------------------------------ thin films
def test_transfer_matrix_against_closed_forms():
    n0, n1, ns = 1.0, 1.38, 1.52
    R, T, A = osf.stack_response(n0, [(n1, 0, 550 / (4 * n1))], ns, 550, [1.0])
    assert R[0] == pytest.approx(((n0 * ns - n1 ** 2) / (n0 * ns + n1 ** 2)) ** 2, rel=1e-9)
    assert R[0] + T[0] + A[0] == pytest.approx(1, abs=1e-12)
    for theta in (0, 30, 60, 80):
        R, _T, _A = osf.stack_response(1.0, [], 1.5, 500, [np.cos(np.radians(theta))])
        assert R[0] == pytest.approx(o.fresnel(1.0, 1.5, np.radians(theta))[0], rel=1e-9)
    R, T, A = osf.stack_response(1.5, [(2.0, 0, 100)], 1.0, 500, [np.cos(np.radians(60))])
    assert R[0] == pytest.approx(1) and T[0] == pytest.approx(0, abs=1e-12)          # TIR through a layer
    R, T, A = osf.stack_response(1.0, [(0.2, 3.0, 100)], 1.5, 500, np.linspace(0.01, 1, 5))
    assert np.all(A > 0) and np.allclose(R + T + A, 1, atol=1e-12)                    # lossy metal film
    table = osf.coating_table(1.0, [(1.38, 0, 100)], 1.5, 550)
    assert table[0] == osf.COATING_SAMPLES and table.size == 1 + 2 * osf.COATING_SAMPLES
    assert table[1] == pytest.approx(1.0) and table[1 + osf.COATING_SAMPLES] == 0                   # grazing


def test_ar_coating_traced_in_ambient():
    m = slabs([0.0])
    nc = np.sqrt(1.5)
    surf = {10: o.Surface(coating={"layers": [[nc, 0, 500 / (4 * nc)]], "front_domain": None})}
    r = o.solve(o.Case(m, {1: o.Material(n=1.5)}, [beam()], [500.0], surfaces=surf, settings=ambient()))
    assert r.detector([10], measurement="entered")["power"] == pytest.approx(1.0, abs=2e-3)
    assert r.detector([11])["power"] == pytest.approx(0.96, abs=4e-3)                 # bare back face
    assert abs(r.energy_balance()["closure_W"]) < 1e-9


def test_coating_validation():
    m = o.OpticalMesh.box((1, 1, 1), (1, 1, 1))
    case = o.Case(m, {1: o.Material(n=1.5)}, [o.Source()], [500.0],
                  surfaces={1: o.Surface(coating={"layers": [[1.4, -1, 10]]})})
    with pytest.raises(ValueError, match="k >= 0"):
        case.validate()


# ------------------------------------------------------------------ ABg
def test_abg_total_integrated_scatter_and_sampling():
    m = osf.ABg(0.01, 0.001, 2)
    assert m.tis(0)[0] == pytest.approx(np.pi * 0.01 * np.log(1 + 1 / 0.001), rel=1e-3)
    m = osf.ABg(0.1, 0.5, 0)
    assert np.allclose(m.tis([0, 0.5, 0.9]), np.pi * 0.1 / 1.5, rtol=1e-3)            # Lambertian: no β0 dependence
    d = nat.abg_samples(m.table(), np.array([0, 0, 1.0]), np.array([0, 0, 1.0]), 100000)
    assert np.nanmean(d[:, 2]) == pytest.approx(2 / 3, abs=5e-3)                      # cosine-weighted hemisphere
    # off-normal lobe: the radial distribution in direction-cosine space follows the BSDF (projected solid angle)
    A, B, g = 1e-3, 1e-4, 2.5
    spec = np.array([np.sin(0.5), 0, np.cos(0.5)])
    d = nat.abg_samples(osf.ABg(A, B, g).table(), np.array([0, 0, 1.0]), spec, 100000)
    assert not np.isnan(d).any() and np.allclose(np.linalg.norm(d, axis=1), 1) and np.all(d[:, 2] > 0)
    radius = np.linalg.norm(d[:, :2] - spec[:2], axis=1)
    rho = np.linspace(0, 1 - spec[0], 200001)
    cumulative = np.concatenate(([0], np.cumsum(np.diff(rho) * (rho[1:] / (B + rho[1:] ** g)))))
    total = osf.ABg(A, B, g).tis(spec[0])[0] / (2 * np.pi * A)
    for r0 in (0.01, 0.05, 0.2, 0.5):
        expected = np.interp(r0, rho, cumulative) / total
        assert np.mean(radius < r0) == pytest.approx(expected, abs=6e-3)


def test_abg_lambertian_equals_diffuse_finish():
    m = slabs([0.0])
    out = []
    for surface in (o.Surface(diffuse=0.3), o.Surface(brdf={"A": 0.3 / np.pi * 1.5, "B": 0.5, "g": 0})):
        r = o.solve(o.Case(m, {1: o.Material(n=1.0, absorption=1.0)}, [beam()], [500.0], surfaces={10: surface},
                           settings=ambient(packets=60000)))
        out.append(r.energy_balance()["escaped_W"])
    assert out[0] == pytest.approx(out[1], abs=3e-3)


def test_abg_exceeding_unity_is_refused():
    with pytest.raises(ValueError, match="total integrated scatter"):
        o.Surface(specular=0.9, brdf={"A": 0.1, "B": 0.1, "g": 0}).coefficients([500.0])


# ------------------------------------------------------------------ ambient exterior, paths
def test_ambient_two_slabs_and_path_sort():
    R = 0.04
    T1 = (1 - R) / (1 + R)
    m = slabs([0.0, 0.5])
    r = o.solve(o.Case(m, {1: o.Material(n=1.5), 2: o.Material(n=1.5)}, [beam()], [500.0],
                       settings=ambient(packets=60000, path_depth=12)))
    assert r.detector([21])["power"] == pytest.approx(T1 * T1 / (1 - (1 - T1) ** 2), abs=3e-3)
    assert r.detector([10], measurement="entered")["power"] == pytest.approx(1 - R, abs=3e-3)
    assert abs(r.energy_balance()["closure_W"]) < 1e-9
    assert r.path_power.sum(axis=(1, 2)) == pytest.approx(np.ones(8), abs=1e-9)       # escapes: all power
    top = r.paths(top=3)
    assert top[0]["path"] == ("entered @ boundary 10 -> escaped @ boundary 11 -> entered @ boundary 20 -> "
                              "escaped @ boundary 21")
    assert top[0]["power_W"] == pytest.approx((1 - R) ** 4, abs=3e-3) and top[0]["ends"] == "escaped"
    assert top[1]["power_W"] < top[0]["power_W"] and top[0]["events"] == 4


def test_paths_roundtrip(tmp_path):
    m = slabs([0.0])
    r = o.solve(o.Case(m, {1: o.Material(n=1.5)}, [beam()], [500.0], settings=ambient(packets=4000, path_depth=6)))
    r.save(tmp_path / "r.npz")
    back = o.OpticalResult.load(tmp_path / "r.npz")
    assert back.paths(top=5) == r.paths(top=5)


def test_void_exterior_refuses_outside_source():
    m = slabs([0.0])
    with pytest.raises(ValueError):
        o.solve(o.Case(m, {1: o.Material(n=1.5)}, [beam()], [500.0], settings=o.Settings(packets=400, batches=2)))


def test_point_source_in_ambient_captures_its_solid_angle():
    m = o.OpticalMesh.box((1, 1, 0.1), (2, 2, 1))
    src = o.Source(power=[1.0], position=[0.5, 0.5, 2.0], angular="isotropic")
    r = o.solve(o.Case(m, {1: o.Material(n=1.0)}, [src], [500.0], settings=ambient(packets=200000)))
    a, h = 0.5, 1.9
    omega = 4 * np.arcsin(a * a / np.sqrt((a * a + h * h) * (a * a + h * h)))
    assert r.detector([6], measurement="entered")["power"] == pytest.approx(omega / (4 * np.pi), abs=1.5e-3)


def test_surface_source_into_ambient():
    m = o.OpticalMesh.box((1, 1, 0.1), (2, 2, 1))
    src = o.Source(kind="surface", boundaries=[6], medium=0, angular="Lambertian", power=[2.0])
    r = o.solve(o.Case(m, {1: o.Material(n=1.5)}, [src], [500.0], settings=ambient()))
    assert r.energy_balance()["escaped_W"] == pytest.approx(2.0, rel=1e-12)
    assert r.detector([6], measurement="entered")["power"] == 0


# ------------------------------------------------------------------ ray files
def test_ray_file_source(tmp_path):
    m = o.OpticalMesh.box((1, 1, 0.1), (2, 2, 1))
    rng = np.random.default_rng(0)
    n = 300
    pos = np.column_stack((rng.random(n) * 0.5 + 0.25, rng.random(n) * 0.5 + 0.25, np.full(n, -0.2)))
    power, wl = rng.random(n), np.where(rng.random(n) < 0.3, 400.0, 600.0)
    path = tmp_path / "rays.txt"
    with open(path, "w") as f:
        f.write("# x y z dx dy dz power wl\nX Y Z\n")
        for row in np.column_stack((pos * 1000, np.tile([0, 0, 1.0], (n, 1)), power, wl)):
            f.write(" ".join(map(str, row)) + "\n")
    src = o.Source(kind="rays", file=str(path), unit=1e-3, scale=2.0, name="RF")
    case = o.Case(m, {1: o.Material(n=1.0, absorption=2.0)}, [src], [400.0, 600.0],
                  settings=ambient(packets=20000, path_depth=4))
    r = o.solve(case)
    e = r.energy_balance()
    assert e["emitted_W"] == pytest.approx(2 * power.sum(), rel=1e-12)
    assert r.balances[:, :, 0].mean(0) == pytest.approx([2 * power[wl == 400].sum(), 2 * power[wl == 600].sum()])
    assert e["volume_absorbed_W"] == pytest.approx(2 * power.sum() * (1 - np.exp(-0.2)), rel=1e-9)
    with pytest.raises(ValueError, match="outside every spectral band"):
        o.solve(o.Case(m, {1: o.Material()}, [src], [400.0], settings=ambient(packets=400, batches=4)))
    np.savez(tmp_path / "rays.npz", position=pos * 1000, direction=np.tile([0, 0, 1.0], (n, 1)), power=power)
    src = o.Source(kind="rays", file=str(tmp_path / "rays.npz"), unit=1e-3)
    r = o.solve(o.Case(m, {1: o.Material()}, [src], [500.0], settings=ambient(packets=4000, batches=4)))
    assert r.energy_balance()["emitted_W"] == pytest.approx(power.sum(), rel=1e-12)


# ------------------------------------------------------------------ optimizer
def test_bounded_search():
    x, value, ok = minimise(lambda x: (x[0] - 0.3) ** 2, [0.8], 1e-3, 40)
    assert ok and x[0] == pytest.approx(0.3, abs=1e-3)
    x, _value, ok = minimise(lambda x: -x[0], [0.2], 1e-3, 40)
    assert x[0] == pytest.approx(1.0)                                                 # optimum on a bound
    x, _value, ok = minimise(lambda x: (x[0] - 0.7) ** 2 + 3 * (x[1] - 0.2) ** 2, [0.5, 0.5], 1e-3, 200)
    assert ok and x == pytest.approx([0.7, 0.2], abs=2e-3)
    calls = []
    x, _value, ok = minimise(lambda x: calls.append(1) or float(np.sum(x)), [0.5, 0.5, 0.5], 1e-6, 10)
    assert not ok and len(calls) == 10                                                # budget respected
