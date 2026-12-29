"""Regression tests for spherical surface meshing, local mesh-size clamping,
Physics/User mode determinism (Issue #38), and 3D quad-algorithm crash protection (Issue #40)."""
from __future__ import annotations

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import build_mesh


def _box_with_sphere_cavity():
    """Cube of side 2 m with a centered spherical cavity of radius 0.1 m (dipole geometry archetype)."""
    m = B.new_model("3D")
    g = m.component.child("geometry")
    b = m.create("geom.block", g, index=0, w="2", d="2", h="2", base="center")
    s = m.create("geom.sphere", g, index=1, r="0.1", x="0", y="0", z="0")
    m.create("geom.difference", g, index=2, input=[b.tag], tools=[s.tag])
    geo = build_geometry(m, display=False)
    # The spherical cavity face is the boundary whose bounding box stays inside [-0.15, 0.15]
    sphere_bnds = [
        num for num, bb in geo.bbox_of["boundary"].items()
        if max(abs(c) for c in bb) < 0.2
    ]
    assert sphere_bnds, "Expected spherical cavity boundary"
    return m, sphere_bnds


def test_local_boundary_size_on_sphere_not_clamped_by_global_hmin():
    """Issue #38: local Size on a small curved boundary inside a large box must not be clamped by global MeshSizeMin."""
    m, sphere_bnds = _box_with_sphere_cavity()
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    mn.props["order"] = "1"
    sz = m.create("mesh.size", mn)
    sz.props["scope"] = "boundary"
    sz.props["mode"] = "custom"
    sz.props["hmax"] = "0.025"
    sz.props["hmin"] = "0.01"
    sz.selection.all = False
    sz.selection.entities = list(sphere_bnds)

    res = build_mesh(m)
    n_sphere = sum(sum(len(c) for _, c in res.bnd.get(b, [])) for b in sphere_bnds)
    assert n_sphere > 300, f"Expected fine sphere triangulation (>300 tris), got {n_sphere}"


def test_user_controlled_mesh_has_no_memory_effect_from_physics_preset():
    """Issue #38 comment: changing the hidden Physics-controlled Element size must not alter User-controlled meshes."""
    m, sphere_bnds = _box_with_sphere_cavity()
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    mn.props["order"] = "1"
    sz = m.create("mesh.size", mn)
    sz.props["scope"] = "boundary"
    sz.props["mode"] = "custom"
    sz.props["hmax"] = "0.03"
    sz.props["hmin"] = "0.01"
    sz.selection.all = False
    sz.selection.entities = list(sphere_bnds)

    mn.props["size"] = "5"  # Normal
    r1 = build_mesh(m)
    mn.props["size"] = "1"  # Extremely fine (hidden in user-controlled mode)
    r2 = build_mesh(m)
    assert r1.stats["elements"] == r2.stats["elements"]
    assert r1.stats["boundary_elements"] == r2.stats["boundary_elements"]


def test_explicit_curvature_elements_per_2pi_refines_sphere():
    """Issue #38 addition: setting curve_pts (Mesh.MeshSizeFromCurvature) refines curved surfaces cleanly."""
    m, sphere_bnds = _box_with_sphere_cavity()
    mn = m.component.child("mesh")
    mn.props["sequence"] = "physics"
    mn.props["size"] = "6"  # Coarse
    mn.props["order"] = "1"

    mn.props["curve_pts"] = 0
    r_auto = build_mesh(m)
    n_auto = sum(sum(len(c) for _, c in r_auto.bnd.get(b, [])) for b in sphere_bnds)

    mn.props["curve_pts"] = 36
    r_36 = build_mesh(m)
    n_36 = sum(sum(len(c) for _, c in r_36.bnd.get(b, [])) for b in sphere_bnds)
    assert n_36 > n_auto * 3, f"Expected curve_pts=36 to substantially refine sphere ({n_auto} -> {n_36})"


def test_3d_quad_2d_algorithm_with_hxt_does_not_crash():
    """Issue #40: algo2='8' (Frontal-Delaunay for quads) + algo3='10' (HXT) on 3D spheres must not crash Gmsh."""
    m, sphere_bnds = _box_with_sphere_cavity()
    mn = m.component.child("mesh")
    mn.props["sequence"] = "physics"
    mn.props["size"] = "6"
    mn.props["order"] = "1"
    mn.props["algo2"] = "8"   # Frontal-Delaunay for quads (previously segfaulted Gmsh in 3D)
    mn.props["algo3"] = "10"  # HXT parallel Delaunay

    res = build_mesh(m)
    assert res.stats["elements"] > 0
    assert any("Frontal-Delaunay for quads" in msg for msg in res.messages)
