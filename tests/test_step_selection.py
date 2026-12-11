"""A study step that carries no selection for a physics interface solves it (the rule of the SIF compiler, the
settings window and the other backends: a physics missing from the step's selection is selected).  The study
runner must apply the same rule when it plans the components and when it looks for circular uses between them,
and a physics the step deselects must not take part in a circle."""
import tempfile

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.study_runner import StudyRunner, component_order


def _heat_model():
    m = B.new_model("2D", ["ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.25")
    B.add_material(m, "Copper", all_domains=True)
    with m.scoped(m.component):
        geo = build_geometry(m, display=False)
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.temperature", geo.select("boundary", xmax=0), T0="300[K]")
    B.add_feature(m, ht, "ht.temperature", geo.select("boundary", xmin=1), T0="400[K]")
    return m, geo


def _cyclic_model():
    """comp2 uses comp1's result (comp1.aveop1) and comp1 uses comp2's (comp2.maxop1)."""
    m, _geo1 = _heat_model()
    c1 = m.component
    ave = m.create("cpl.average", c1.child("definitions"))
    ave.props["opname"] = "aveop1"
    ave.selection.all = True
    c2 = B.add_component(m, "3D")
    with m.scoped(c2):
        g2 = c2.child("geometry")
        g2.props["unit"] = "mm"
        m.create("geom.block", g2, index=0, w="10", d="2", h="2")
        ht2 = B.add_physics(m, "ht")
        B.add_material(m, "Aluminum", all_domains=True)
        geo2 = build_geometry(m, display=False)
        B.add_feature(m, ht2, "ht.temperature", geo2.select("boundary", xmax=0), T0="comp1.aveop1(T)")
        B.add_feature(m, ht2, "ht.temperature", geo2.select("boundary", xmin=10), T0="300[K]")
        maxop = m.create("cpl.maximum", c2.child("definitions"))
        maxop.props["opname"] = "maxop1"
    t1 = next(f for f in c1.child("physics.ht").children if f.get("T0") == "400[K]")
    t1.props["T0"] = "comp2.maxop1(T)"
    return m, c1, c2


def test_a_circular_use_through_a_physics_without_a_stored_selection_is_found():
    """With no selection stored in the step both physics are solved, so the circle must be refused (it was
    skipped, as if the physics were not solved)."""
    m, _c1, _c2 = _cyclic_model()
    step = B.study_steps(m.studies()[0])[0]
    step.props["physics"] = {}
    with pytest.raises(RuntimeError, match="circle|circular"):
        component_order(m, step)


def test_a_circular_use_through_a_physics_the_step_does_not_solve_is_no_circle():
    """The circle exists only between the physics a step solves: deselect comp1's physics and comp1 uses nothing."""
    m, c1, _c2 = _cyclic_model()
    step = B.study_steps(m.studies()[0])[0]
    step.props["physics"] = {ph.tag: True for ph in B.all_physics(m)}
    with pytest.raises(RuntimeError, match="circle|circular"):
        component_order(m, step)
    step.props["physics"][c1.child("physics.ht").tag] = False
    assert [c.tag for c in component_order(m, step)] == ["comp1", "comp2"]


def test_a_step_without_a_physics_selection_solves(elmer):
    """End to end with ElmerSolver: a step with no stored selection is solved (the run planned no component and
    returned no solution)."""
    m, _geo = _heat_model()
    st = m.studies()[0]
    B.study_steps(st)[0].props["physics"] = {}
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_nosel_"), elmer).run()
    assert len(folders) == 1
