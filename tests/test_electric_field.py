"""es.E on quadratic elements is the gradient of the solved potential (issue #49), without a solver: the potential of a
saved solution is known exactly and its "electric field" array is wrong, as StatElecSolver wrote it.  The same check
with Elmer, linear and quadratic, planar and axisymmetric, is test_pipeline.test_capacitor_2d."""
import json
import os

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.results import Solution, topology_to_npz
from elmerstudio.core.sif import build_sif

WRONG = 1e3


def _model(sdim, pid="es", order="2", two=False):
    m = B.new_model(sdim, [pid], "stationary")
    g = m.component.child("geometry")
    if sdim == "3D":
        m.create("geom.block", g, index=0, w="1", d="1", h="1")
    else:
        m.create("geom.rectangle", g, index=0, w="1", h="1", x="1", y="0")
        if two:
            m.create("geom.rectangle", g, index=1, w="1", h="1", x="2", y="0")
    B.add_material(m, "Air" if pid == "es" else "Copper", all_domains=True)
    mn = m.component.child("mesh")
    mn.props.update(sequence="user", order=order)
    m.create("mesh.size", mn, mode="custom", hmax="0.4", hmin="0.2")
    return m


def _saved(folder, m, V, **meta):
    """A saved solution with the nodal potential V(x, y, z) and an electric field that is WRONG everywhere."""
    mesh = build_mesh(m)
    os.makedirs(folder / "results")
    topology_to_npz(mesh, str(folder / "mesh.npz"))
    (folder / "meta.json").write_text(json.dumps({
        "kind": "study.stationary", "physics": ["es"], "solvers": [{"sid": 1, "equation": "Electrostatics"}], **meta}))
    sol = Solution(str(folder))
    g = sol.topo.bulk_grid()
    g.points = np.asarray(mesh.nodes) * mesh.scale
    x, y, z = np.asarray(g.points).T
    g.point_data["potential"] = V(x, y, z)
    g.point_data["electric field"] = np.full((g.n_points, 3), WRONG)
    g.save(str(folder / "results" / "case_t0001.vtu"))
    return Solution(str(folder)), x, y, z


@pytest.mark.parametrize("sdim", ["2D", "2Daxi", "3D"])
def test_field_is_the_gradient_of_a_quadratic_potential(tmp_path, sdim):
    dz = 1.0 if sdim == "3D" else 0.0
    s, x, y, z = _saved(tmp_path, _model(sdim), lambda x, y, z: x ** 2 - 2 * y ** 2 + x * y + dz * z ** 2, axi=sdim == "2Daxi")
    exact = np.column_stack([-2 * x - y, 4 * y - x, -2 * dz * z])        # quadratic elements hold this V exactly
    on = np.unique(np.concatenate([np.asarray(c).ravel() for blocks in s.topo.bulk.values() for _gt, c in blocks]))
    for j, name in enumerate(("es.Ex", "es.Ey", "es.Ez")[:s.sdim]):
        assert np.abs(s.evaluate(name, 0) - exact[:, j])[on].max() < 1e-9, name
    assert np.abs(s.evaluate("es.normE", 0) - np.linalg.norm(exact, axis=1))[on].max() < 1e-9


def test_field_stays_the_solvers_own_where_the_gradient_is_not_it(tmp_path):
    V = lambda x, y, z: x ** 2  # noqa: E731
    keep = {"linear elements": (_model("2D", order="1"), {}),
            "another solver wrote it": (_model("2D"), {"backend": "pdae"}),
            "E has -dA/dt": (_model("2D"), {"physics": ["mf"], "solvers": [{"sid": 1, "equation": "MgDyn2D"}]})}
    for i, (why, (m, meta)) in enumerate(keep.items()):
        s, *_ = _saved(tmp_path / str(i), m, V, **meta)
        assert np.allclose(s.evaluate("es.Ex", 0), WRONG), why


def test_field_next_to_a_domain_without_electrostatics(tmp_path):
    """V is undefined in the other domain: it takes no part, also not at the nodes of the common boundary."""
    s, x, y, _z = _saved(tmp_path, _model("2D", two=True), lambda x, y, z: np.where(x < 2 + 1e-9, x ** 2, 0.0),
                         var_domains={"potential": [1]})
    left = s.topo.bulk[1]
    on = np.unique(np.concatenate([np.asarray(c).ravel() for _gt, c in left]))
    assert x[on].max() == pytest.approx(2) and x.max() == pytest.approx(3)
    assert np.abs(s.evaluate("es.Ex", 0) + 2 * x)[on].max() < 1e-9


@pytest.mark.parametrize("pid, solver", [("es", "StatElecSolver"), ("ec", "StatCurrentSolver")])
def test_nodal_fields_are_averaged_with_equal_weights(pid, solver):
    """Elmer's devel branch otherwise divides by the integral of a shape function, zero at the corners of a triangle."""
    m = _model("2D", pid)
    geo = build_geometry(m, display=False)
    B.add_feature(m, m.component.child("physics." + pid), pid + ".pot", geo.numbers["boundary"], V0="x")
    st = m.studies()[0]
    text = build_sif(m, st, B.study_steps(st)[0], geo, 100).text
    section = next(s for s in text.split("\nEnd") if solver in s)
    assert "Constant Weights = Logical True" in section
