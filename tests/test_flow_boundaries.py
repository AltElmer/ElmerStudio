"""Boundary conditions of a flow solved with Elmer: corners between an inlet and its neighbours, and the axis r = 0.

An inlet, a wall with wall functions and a Symmetry all fix the normal velocity.  Where two of them met, Elmer averaged
their normals at the shared node, and the channel lost or gained flow.  These tests read the solver input; the solved
cases are test_turbulent_flow.py::test_turbulent_channel_solve and test_pipeline.py::test_poiseuille_2d.
"""
import math
import re

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.sif import build_sif
from test_turbulent_flow import _channel

def test_flow_bc_cartesian_splitting_and_curved_fallback():
    """Flat inlets/axis-aligned walls/symmetry/outlets emit plain Cartesian components and split per-boundary
    without renumbering; curved boundaries and laminar inlets touching no-slip walls keep Normal-Tangential."""
    # 1. Stepped channel with one spf.wall feature splits horizontal and vertical walls into two BC sections
    m = B.new_model("2D", ["spf"], "stationary")
    m.create("geom.polygon", m.component.child("geometry"), index=0, ptype="solid",
             xs="0 0.05 0.05 0.15 0.15 0", ys="0.01 0.01 0 0 0.02 0.02")
    B.add_material(m, "Water, liquid", all_domains=True)
    geo = build_geometry(m, display=False)
    inlet = geo.select("boundary", xmax=0)
    outlet = geo.select("boundary", xmin=0.15)
    walls = sorted(set(geo.exterior_boundaries()) - set(inlet) - set(outlet))
    ph = m.component.child("physics.spf")
    ph.props["turbulence_model"] = "k_epsilon"
    B.add_feature(m, ph, "spf.inlet", inlet, type="volume_rate", volume_rate="0.02[m^3/s]",
                  turb_I="0.05", turb_L="0.0014")
    B.add_feature(m, ph, "spf.outlet", outlet, normal=True)
    B.add_feature(m, ph, "spf.wall", walls, delta_w="2e-4")
    st = m.studies()[0]
    sif = build_sif(m, st, B.study_steps(st)[0], geo, 1)
    assert "Normal-Tangential Velocity" not in sif.text
    assert "Velocity 1 = Real 2.0" in sif.text or "Velocity 1 = Real 2" in sif.text
    assert "Velocity 1 = Real 0.0" in sif.text and "Velocity 2 = Real 0.0" in sif.text
    assert any("On curved inlets" in w for w in sif.meta["warnings"])
    assert not any("especially at shared wall nodes" in w for w in sif.meta["warnings"])

    # 2. 30-degree turned turbulent channel: flat inlet is Cartesian, oblique walls keep Normal-Tangential
    m30 = B.new_model("2D", ["spf"], "stationary")
    m30.create("geom.rectangle", m30.component.child("geometry"), index=0, w="0.1", h="0.01", rot="30")
    B.add_material(m30, "Water, liquid", all_domains=True)
    geo30 = build_geometry(m30, display=False)
    th = math.radians(30.0)
    inl30 = [b for b in geo30.numbers["boundary"]
             if abs(0.5 * (geo30.bbox_of["boundary"][b][0] + geo30.bbox_of["boundary"][b][3]) * math.cos(th)
                    + 0.5 * (geo30.bbox_of["boundary"][b][1] + geo30.bbox_of["boundary"][b][4]) * math.sin(th)) < 1e-6]
    out30 = [b for b in geo30.numbers["boundary"]
             if abs(0.5 * (geo30.bbox_of["boundary"][b][0] + geo30.bbox_of["boundary"][b][3]) * math.cos(th)
                    + 0.5 * (geo30.bbox_of["boundary"][b][1] + geo30.bbox_of["boundary"][b][4]) * math.sin(th)
                    - 0.1) < 1e-6]
    w30 = sorted(set(geo30.numbers["boundary"]) - set(inl30) - set(out30))
    ph30 = m30.component.child("physics.spf")
    ph30.props["turbulence_model"] = "k_epsilon"
    B.add_feature(m30, ph30, "spf.inlet", inl30, U0="4", turb_I="0.05", turb_L="0.0014")
    B.add_feature(m30, ph30, "spf.outlet", out30)
    B.add_feature(m30, ph30, "spf.wall", w30, delta_w="2e-4")
    sif30 = build_sif(m30, m30.studies()[0], B.study_steps(m30.studies()[0])[0], geo30, 1).text
    bcs30 = re.findall(r"Boundary Condition \d+.*?End", sif30, re.S)
    inl_bc = next(b for b in bcs30 if f"= {inl30[0]}\n" in b)
    wal_bc = next(b for b in bcs30 if "Wall Law = Logical True" in b)
    assert "Normal-Tangential Velocity" not in inl_bc
    assert "Normal-Tangential Velocity = Logical True" in wal_bc

    # 3. Curved inlet (circle arc) keeps Normal-Tangential Velocity
    mc = B.new_model("2D", ["spf"], "stationary")
    mc.create("geom.circle", mc.component.child("geometry"), index=0, r="0.05", sector="90")
    B.add_material(mc, "Water, liquid", all_domains=True)
    geoc = build_geometry(mc, display=False)
    curved = [b for b in geoc.numbers["boundary"] if b not in geoc.boundary_normal]
    assert len(curved) == 1
    phc = mc.component.child("physics.spf")
    B.add_feature(mc, phc, "spf.inlet", curved, U0="1")
    B.add_feature(mc, phc, "spf.outlet", [b for b in geoc.numbers["boundary"] if b != curved[0]])
    sifc = build_sif(mc, mc.studies()[0], B.study_steps(mc.studies()[0])[0], geoc, 1).text
    assert "Normal-Tangential Velocity = Logical True" in sifc

    # 4. 3D laminar half-channel: symmetry face uses plain Velocity 2 = 0.0, inlet touching no-slip keeps NT
    m3 = B.new_model("3D", ["spf"], "stationary")
    m3.create("geom.block", m3.component.child("geometry"), index=0, w="0.05", d="0.005", h="0.01")
    B.add_material(m3, "Water, liquid", all_domains=True)
    geo3 = build_geometry(m3, display=False)
    ph3 = m3.component.child("physics.spf")
    inl3 = geo3.select("boundary", xmax=0)
    sym3 = geo3.select("boundary", ymin=0.005)
    B.add_feature(m3, ph3, "spf.inlet", inl3, U0="0.01")
    B.add_feature(m3, ph3, "spf.outlet", geo3.select("boundary", xmin=0.05))
    B.add_feature(m3, ph3, "spf.symmetry", sym3)
    sif3 = build_sif(m3, m3.studies()[0], B.study_steps(m3.studies()[0])[0], geo3, 1).text
    bcs3 = re.findall(r"Boundary Condition \d+.*?End", sif3, re.S)
    sym_bc = next(b for b in bcs3 if f"= {sym3[0]}\n" in b)
    inl3_bc = next(b for b in bcs3 if f"= {inl3[0]}\n" in b)
    assert "Normal-Tangential Velocity" not in sym_bc and "Velocity 2 = Real 0.0" in sym_bc
    assert "Normal-Tangential Velocity = Logical True" in inl3_bc


def test_the_axis_of_a_flow_is_no_wall_and_wall_functions_need_a_distance():
    """r = 0 gets a zero radial velocity only, whether the default Wall, a Wall or a Symmetry is selected there, and an
    annulus keeps its inner wall.  A turbulent model whose default Wall still acts asks for the wall distance."""
    from elmerstudio.core.sif import SifError

    def pipe(r0, on_axis=None):
        m = B.new_model("2Daxi", ["spf"], "stationary")
        m.create("geom.rectangle", m.component.child("geometry"), index=0, w="0.005", h="0.05", x=str(r0))
        B.add_material(m, "Water, liquid", all_domains=True)
        geo = build_geometry(m, display=False)
        ph = m.component.child("physics.spf")
        B.add_feature(m, ph, "spf.inlet", geo.select("boundary", ymax=0), U0="0.01")
        B.add_feature(m, ph, "spf.outlet", geo.select("boundary", ymin=0.05))
        inner = geo.select("boundary", xmax=r0)
        if on_axis:
            B.add_feature(m, ph, on_axis, inner)
        st = m.studies()[0]
        sif = build_sif(m, st, B.study_steps(st)[0], geo, 1)
        bc = [s for s in re.findall(r"Boundary Condition \d+\n(.*?)\nEnd", sif.text, re.S)
              if str(inner[0]) in re.search(r"Target Boundaries\(\d+\) = ([\d ]+)", s).group(1).split()]
        return re.findall(r"Velocity \d = Real \S+", bc[0]), [w for w in sif.meta["warnings"] if "axis" in w]

    for feature, warned in ((None, 0), ("spf.symmetry", 0), ("spf.wall", 1)):
        got, warnings = pipe(0.0, feature)
        assert got == ["Velocity 1 = Real 0.0"] and len(warnings) == warned, (feature, got, warnings)
    assert pipe(0.002)[0] == ["Velocity 1 = Real 0.0", "Velocity 2 = Real 0.0"]

    m = B.new_model("2D", ["spf"], "stationary")
    geo, ph = _channel(m, "k_epsilon", U0="4")
    for f in [f for f in ph.children if f.kind == "spf.wall" and not f.meta.get("default")]:
        f.enabled = False
    st = m.studies()[0]
    with pytest.raises(SifError, match="Wall distance"):
        build_sif(m, st, B.study_steps(st)[0], geo, 1)
