"""Geometry sequence: COMSOL-like feature nodes built with the gmsh OpenCASCADE kernel.

Each feature produces a named geometry object (``blk1``, ``uni1`` ...). The finalizing
``Form Union`` fragments everything into a conforming cell complex whose domains,
boundaries, edges and points are numbered by position, as COMSOL does.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import units
from .gmsh_session import session
from .model import Model, Node, NodeType, Prop, is_axisymmetric, register, space_dim

LENGTH_UNITS = [("m", "m"), ("mm", "mm"), ("cm", "cm"), ("um", "µm"), ("nm", "nm"), ("km", "km"),
                ("in", "in"), ("ft", "ft")]
OCC_PAD = 1e-7
OCC_UNIT = {"m": "M", "mm": "MM", "cm": "CM", "um": "UM", "nm": "NM", "km": "KM", "in": "IN", "ft": "FT"}

_axis_choices = [("x", "x-axis"), ("y", "y-axis"), ("z", "z-axis"), ("cartesian", "Cartesian")]
_base_choices = [("corner", "Corner"), ("center", "Center")]


def _pos3(section="Position"):
    return [Prop("x", "x:", default="0", unit="LEN", section=section),
            Prop("y", "y:", default="0", unit="LEN", section=section),
            Prop("z", "z:", default="0", unit="LEN", section=section)]


def _pos2(section="Position"):
    return [Prop("x", "x:", default="0", unit="LEN", section=section),
            Prop("y", "y:", default="0", unit="LEN", section=section)]


def _axis():
    return [Prop("axis", "Axis type:", "choice", "z", choices=_axis_choices, section="Axis"),
            Prop("ax", "x:", default="0", section="Axis", visible=lambda p: p.get("axis") == "cartesian"),
            Prop("ay", "y:", default="0", section="Axis", visible=lambda p: p.get("axis") == "cartesian"),
            Prop("az", "z:", default="1", section="Axis", visible=lambda p: p.get("axis") == "cartesian")]


def _rot(section="Rotation Angle"):
    return [Prop("rot", "Rotation:", default="0", unit="deg", section=section)]


def _keep():
    return [Prop("keep", "Keep input objects", "bool", False, section="Input")]


def _layers_note():
    return []


SEL_KINDS = ("geom.boxsel", "geom.expsel", "geom.cylsel", "geom.ballsel",
             "geom.unionsel", "geom.diffsel", "geom.compsel")
GEOM3D = ["geom.block", "geom.sphere", "geom.cylinder", "geom.cone", "geom.torus", "geom.ellipsoid",
          "geom.workplane", "geom.extrude", "geom.revolve", "geom.union", "geom.difference",
          "geom.intersection", "geom.move", "geom.rotate", "geom.scale", "geom.mirror", "geom.array",
          "geom.copy", "geom.import", "geom.fillet3d", "geom.chamfer3d", *SEL_KINDS]
GEOM2D = ["geom.rectangle", "geom.circle", "geom.ellipse", "geom.polygon", "geom.paramcurve", "geom.tosolid",
          "geom.union", "geom.difference",
          "geom.intersection", "geom.move", "geom.rotate", "geom.scale", "geom.mirror", "geom.array",
          "geom.copy", "geom.import", "geom.fillet2d", "geom.chamfer2d", *SEL_KINDS]
WP_KINDS = ["geom.rectangle", "geom.circle", "geom.ellipse", "geom.polygon", "geom.paramcurve", "geom.tosolid",
            "geom.union", "geom.difference",
            "geom.intersection", "geom.move", "geom.rotate", "geom.copy", "geom.array", "geom.fillet2d",
            "geom.chamfer2d"]


def _geom_children(node: Node):
    comp = node.ancestor("component")
    sd = space_dim(comp)
    return GEOM3D if sd == 3 else GEOM2D


register(NodeType("geometry", "Geometry", "geom", "geometry", label="Geometry", numbered=True,
                  deletable=False, can_disable=False, children=_geom_children,
                  props=[Prop("unit", "Length unit:", "choice", "m", choices=LENGTH_UNITS, section="Units"),
                         Prop("angunit", "Angular unit:", "choice", "deg", choices=[("deg", "Degrees"), ("rad", "Radians")],
                              section="Units"),
                         Prop("repair_tol", "Default repair tolerance:", "choice", "auto",
                              choices=[("auto", "Automatic"), ("relative", "Relative")], section="Advanced")]))

# ---- 3D primitives
register(NodeType("geom.block", "Block", "blk", "block", dims=(3,), props=[
    Prop("w", "Width:", default="1", unit="LEN", section="Size and Shape"),
    Prop("d", "Depth:", default="1", unit="LEN", section="Size and Shape"),
    Prop("h", "Height:", default="1", unit="LEN", section="Size and Shape"),
    Prop("base", "Base:", "choice", "corner", choices=_base_choices, section="Position"),
    *_pos3(), *_axis(), *_rot()]))
register(NodeType("geom.sphere", "Sphere", "sph", "sphere", dims=(3,), props=[
    Prop("r", "Radius:", default="1", unit="LEN", section="Size"),
    *_pos3(), *_axis(), *_rot()]))
register(NodeType("geom.cylinder", "Cylinder", "cyl", "cylinder", dims=(3,), props=[
    Prop("r", "Radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("h", "Height:", default="1", unit="LEN", section="Size and Shape"),
    *_pos3(), *_axis(), *_rot()]))
register(NodeType("geom.cone", "Cone", "cone", "cone", dims=(3,), props=[
    Prop("r", "Bottom radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("h", "Height:", default="1", unit="LEN", section="Size and Shape"),
    Prop("spec", "Specify top size using:", "choice", "radius",
         choices=[("radius", "Top radius"), ("angle", "Semiangle")], section="Size and Shape"),
    Prop("rtop", "Top radius:", default="0", unit="LEN", section="Size and Shape",
         visible=lambda p: p.get("spec") == "radius"),
    Prop("ang", "Semiangle:", default="30", unit="deg", section="Size and Shape",
         visible=lambda p: p.get("spec") == "angle"),
    *_pos3(), *_axis(), *_rot()]))
register(NodeType("geom.torus", "Torus", "tor", "torus", dims=(3,), props=[
    Prop("rmaj", "Major radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("rmin", "Minor radius:", default="0.5", unit="LEN", section="Size and Shape"),
    Prop("angle", "Revolution angle:", default="360", unit="deg", section="Size and Shape"),
    *_pos3(), *_axis(), *_rot()]))
register(NodeType("geom.ellipsoid", "Ellipsoid", "elp", "sphere", dims=(3,), props=[
    Prop("a", "a-semiaxis:", default="1", unit="LEN", section="Size"),
    Prop("b", "b-semiaxis:", default="0.6", unit="LEN", section="Size"),
    Prop("c", "c-semiaxis:", default="0.4", unit="LEN", section="Size"),
    *_pos3(), *_axis(), *_rot()]))

# ---- 2D primitives (also used inside work planes)
register(NodeType("geom.rectangle", "Rectangle", "r", "rectangle", dims=(2, 3), props=[
    Prop("w", "Width:", default="1", unit="LEN", section="Size and Shape"),
    Prop("h", "Height:", default="1", unit="LEN", section="Size and Shape"),
    Prop("base", "Base:", "choice", "corner", choices=_base_choices, section="Position"),
    *_pos2(), *_rot()]))
register(NodeType("geom.circle", "Circle", "c", "circle", dims=(2, 3), props=[
    Prop("r", "Radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("sector", "Sector angle:", default="360", unit="deg", section="Size and Shape"),
    Prop("base", "Base:", "choice", "center", choices=_base_choices, section="Position"),
    *_pos2(), *_rot()]))
register(NodeType("geom.ellipse", "Ellipse", "e", "ellipse", dims=(2, 3), props=[
    Prop("a", "a-semiaxis:", default="1", unit="LEN", section="Size and Shape"),
    Prop("b", "b-semiaxis:", default="0.5", unit="LEN", section="Size and Shape"),
    *_pos2(), *_rot()]))
register(NodeType("geom.polygon", "Polygon", "pol", "polygon", dims=(2, 3), props=[
    Prop("ptype", "Type:", "choice", "solid", choices=[("solid", "Solid"), ("closed", "Closed curve"), ("open", "Open curve")],
         section="Object Type"),
    Prop("xs", "x:", "string", "0 1 1 0", section="Coordinates", tip="Space- or comma-separated x coordinates"),
    Prop("ys", "y:", "string", "0 0 1 1", section="Coordinates", tip="Space- or comma-separated y coordinates")]))
register(NodeType("geom.paramcurve", "Parametric Curve", "pc", "parametric_curve", dims=(2, 3), props=[
    Prop("par", "Parameter name:", "string", "s", section="Parameter"),
    Prop("smin", "Minimum:", "string", "0", section="Parameter"),
    Prop("smax", "Maximum:", "string", "1", section="Parameter"),
    Prop("xexpr", "x:", "string", "s", section="Expressions", tip="In the geometry length unit; may use parameters"),
    Prop("yexpr", "y:", "string", "0.1*cos(2*pi*s)", section="Expressions"),
    Prop("npts", "Number of interpolation points:", "int", 60, section="Expressions",
         tip="The curve is a spline through this many points (an exact polyline for 2)"),
    Prop("ctype", "Curve type:", "choice", "spline", choices=[("spline", "Interpolating spline"), ("polyline", "Polyline")],
         section="Expressions")],
    description="A curve x(s), y(s); combine curves into a domain with Convert to Solid."))
register(NodeType("geom.tosolid", "Convert to Solid", "csol", "union", dims=(2, 3), props=[
    Prop("input", "Input objects:", "objects", [], section="Input"),
    Prop("keep", "Keep input objects", "bool", False, section="Input")],
    description="Curves (and the boundaries of solids) that together close a region become one solid domain."))

# ---- selections: named entity sets that follow the geometry when parameters change
SEL_LEVELS = [("domain", "Domain"), ("boundary", "Boundary"), ("edge", "Edge"), ("point", "Point")]
_box = lambda key, lab: Prop(key, lab, "expr", "", unit="LEN", section="Box Limits",  # noqa: E731
                             tip="Blank = unbounded; unitless numbers are in the geometry length unit",
                             visible=(lambda p: p.get("__sdim", 3) == 3) if key[0] == "z" else None)
register(NodeType("geom.boxsel", "Box Selection", "boxsel", "box_selection", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Selection"),
    _box("xmin", "x minimum:"), _box("xmax", "x maximum:"), _box("ymin", "y minimum:"), _box("ymax", "y maximum:"),
    _box("zmin", "z minimum:"), _box("zmax", "z maximum:"),
    Prop("cond", "Include entity if:", "choice", "inside",
         choices=[("inside", "Entity inside box"), ("intersects", "Entity intersects box")], section="Output Entities")],
    description="Entities inside (or touching) a box. Physics, mesh and result features that use this selection "
                "keep the right entities when a parameter change renumbers the geometry."))
register(NodeType("geom.expsel", "Explicit Selection", "sel", "selection_node", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Input Entities"),
    Prop("entities", "Entities (numbers):", "string", "", section="Input Entities",
         tip="Space- or comma-separated entity numbers (e.g. 1 2 5)")],
    description="Named explicit list of entity numbers reusable across physics, mesh, couplings and results."))
register(NodeType("geom.cylsel", "Cylinder Selection", "cylsel", "box_selection", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Selection"),
    Prop("r", "Outer radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("rin", "Inner radius:", default="0", unit="LEN", section="Size and Shape"),
    _box("zbot", "Bottom:"), _box("ztop", "Top:"),
    Prop("x", "x:", default="0", unit="LEN", section="Position"),
    Prop("y", "y:", default="0", unit="LEN", section="Position"),
    Prop("z", "z:", default="0", unit="LEN", section="Position", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("axis", "Axis type:", "choice", "z", choices=[("z", "z-axis"), ("x", "x-axis"), ("y", "y-axis")],
         section="Axis", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("cond", "Include entity if:", "choice", "inside",
         choices=[("inside", "Entity inside cylinder"), ("intersects", "Entity intersects cylinder")],
         section="Output Entities")],
    description="Entities inside (or intersecting) a cylinder or annulus (a disc/ring in 2D)."))
register(NodeType("geom.ballsel", "Ball Selection", "ballsel", "box_selection", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Selection"),
    Prop("r", "Radius:", default="1", unit="LEN", section="Size and Shape"),
    Prop("x", "x:", default="0", unit="LEN", section="Position"),
    Prop("y", "y:", default="0", unit="LEN", section="Position"),
    Prop("z", "z:", default="0", unit="LEN", section="Position", visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("cond", "Include entity if:", "choice", "inside",
         choices=[("inside", "Entity inside ball"), ("intersects", "Entity intersects ball")],
         section="Output Entities")],
    description="Entities inside (or intersecting) a sphere (a circle in 2D)."))
register(NodeType("geom.unionsel", "Union Selection", "unisel", "selection_node", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Level"),
    Prop("inputs", "Selections to add (tags):", "string", "", section="Input Entities",
         tip="Comma- or space-separated selection tags, e.g. boxsel1, cylsel1")],
    description="Union of two or more named selections at the same entity level."))
register(NodeType("geom.diffsel", "Difference Selection", "difsel", "selection_node", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Level"),
    Prop("add", "Selections to add (tags):", "string", "", section="Input Entities",
         tip="Comma- or space-separated selection tags (blank = all entities at this level)"),
    Prop("sub", "Selections to subtract (tags):", "string", "", section="Input Entities",
         tip="Comma- or space-separated selection tags to remove")],
    description="Entities in the added selections minus those in the subtracted selections."))
register(NodeType("geom.compsel", "Complement Selection", "comsel", "selection_node", props=[
    Prop("level", "Geometric entity level:", "choice", "boundary", choices=SEL_LEVELS, section="Geometric Entity Level"),
    Prop("inputs", "Selections to invert (tags):", "string", "", section="Input Entities",
         tip="Comma- or space-separated selection tags; output is all entities not in them")],
    description="All entities at the chosen level that are not in the listed selections."))

# ---- work plane, extrude, revolve
WP_PLANES = {   # plane: (xw, yw, n) in global axes; offset is the coordinate along |n|
    "xy": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "yz": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "zx": ((0, 0, 1), (1, 0, 0), (0, 1, 0)), "yx": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "zy": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), "xz": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
register(NodeType("geom.workplane", "Work Plane", "wp", "work_plane", dims=(3,), children=WP_KINDS, selection="boundary",
                  selection_visible=lambda p: p.get("ptype") == "face", single_select=True, props=[
    Prop("ptype", "Plane type:", "choice", "quick", choices=[("quick", "Quick"), ("face", "Face parallel")],
         section="Plane Definition"),
    Prop("plane", "Plane:", "choice", "xy", choices=[(k, f"{k}-plane") for k in WP_PLANES],
         section="Plane Definition", visible=lambda p: p.get("ptype", "quick") == "quick"),
    Prop("face", "Planar face (boundary number):", "int", 1, section="Plane Definition",
         visible=lambda p: p.get("ptype") == "face",
         tip="Boundary number of the geometry built so far; the plane origin is the face centre, the normal points out"),
    Prop("offset", "Offset:", default="0", unit="LEN", section="Plane Definition",
         tip="Coordinate along the plane normal axis (quick planes) or distance along the face normal")]))
register(NodeType("geom.fillet2d", "Fillet", "fil", "fillet", dims=(2, 3), selection="point",
                  description="Click the vertices to fillet in the Graphics window (numbered by position).", props=[
    Prop("points", "Vertices to fillet (point numbers, if not picked):", "string", "", section="Points",
         tip="Point numbers of the plane geometry built so far (numbered by position, x then y)"),
    Prop("r", "Radius:", default="0.1", unit="LEN", section="Radius")]))
register(NodeType("geom.chamfer2d", "Chamfer", "cha", "chamfer", dims=(2, 3), selection="point",
                  description="Click the vertices to chamfer in the Graphics window.", props=[
    Prop("points", "Vertices to chamfer (point numbers, if not picked):", "string", "", section="Points"),
    Prop("d", "Distance from vertex:", default="0.1", unit="LEN", section="Distance")]))
register(NodeType("geom.extrude", "Extrude", "ext", "extrude", dims=(3,), props=[
    Prop("input", "Input objects:", "objects", [], section="General"),
    Prop("dist", "Distance from work plane:", default="1", unit="LEN", section="Distances"),
    Prop("reverse", "Reverse direction", "bool", False, section="Distances"),
    Prop("keep", "Keep input objects", "bool", False, section="General")]))
register(NodeType("geom.revolve", "Revolve", "rev", "revolve", dims=(3,), props=[
    Prop("input", "Input objects:", "objects", [], section="General"),
    Prop("angle", "End angle:", default="360", unit="deg", section="Revolution Angles"),
    Prop("px", "Point on axis, xw:", default="0", unit="LEN", section="Revolution Axis"),
    Prop("py", "Point on axis, yw:", default="0", unit="LEN", section="Revolution Axis"),
    Prop("dx", "Direction, xw:", default="0", section="Revolution Axis"),
    Prop("dy", "Direction, yw:", default="1", section="Revolution Axis"),
    Prop("keep", "Keep input objects", "bool", False, section="General")]))

# ---- booleans
register(NodeType("geom.union", "Union", "uni", "union", props=[
    Prop("input", "Input objects:", "objects", [], section="Union"),
    Prop("keep", "Keep input objects", "bool", False, section="Union"),
    Prop("interior", "Keep interior boundaries", "bool", True, section="Union")]))
register(NodeType("geom.difference", "Difference", "dif", "difference", props=[
    Prop("input", "Objects to add:", "objects", [], section="Difference"),
    Prop("tools", "Objects to subtract:", "objects", [], section="Difference"),
    Prop("keep", "Keep input objects", "bool", False, section="Difference")]))
register(NodeType("geom.intersection", "Intersection", "int", "intersection", props=[
    Prop("input", "Input objects:", "objects", [], section="Intersection"),
    Prop("keep", "Keep input objects", "bool", False, section="Intersection")]))

# ---- transforms
_vec3 = lambda sec, pre="", d=("0", "0", "0"), unit="LEN": [  # noqa: E731
    Prop(pre + "x", "x:", default=d[0], unit=unit, section=sec),
    Prop(pre + "y", "y:", default=d[1], unit=unit, section=sec),
    Prop(pre + "z", "z:", default=d[2], unit=unit, section=sec, visible=lambda p: p.get("__sdim", 3) == 3)]
register(NodeType("geom.move", "Move", "mov", "move", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"), *_keep(),
    *_vec3("Displacement", "d")]))
register(NodeType("geom.copy", "Copy", "copy", "transform_copy", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"),
    *_vec3("Displacement", "d")]))
register(NodeType("geom.rotate", "Rotate", "rot", "rotate", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"), *_keep(),
    Prop("angle", "Angle:", default="45", unit="deg", section="Rotation"),
    Prop("axis", "Axis of rotation:", "choice", "z", choices=_axis_choices, section="Rotation",
         visible=lambda p: p.get("__sdim", 3) == 3),
    Prop("ax", "x:", default="0", section="Rotation", visible=lambda p: p.get("axis") == "cartesian"),
    Prop("ay", "y:", default="0", section="Rotation", visible=lambda p: p.get("axis") == "cartesian"),
    Prop("az", "z:", default="1", section="Rotation", visible=lambda p: p.get("axis") == "cartesian"),
    *_vec3("Center of Rotation", "c")]))
register(NodeType("geom.scale", "Scale", "sca", "scale", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"), *_keep(),
    Prop("factor", "Scale factor:", default="1", section="Scale Factor"),
    *_vec3("Center of Scaling", "c")]))
register(NodeType("geom.mirror", "Mirror", "mir", "mirror", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"),
    Prop("keep", "Keep input objects", "bool", True, section="Input"),
    *_vec3("Point on Plane of Reflection", "p"),
    *_vec3("Normal Vector to Plane of Reflection", "n", ("1", "0", "0"), unit="")]))
register(NodeType("geom.array", "Array", "arr", "array", props=[
    Prop("input", "Input objects:", "objects", [], section="Input"),
    Prop("nx", "x size:", "int", 2, section="Size"),
    Prop("ny", "y size:", "int", 1, section="Size"),
    Prop("nz", "z size:", "int", 1, section="Size", visible=lambda p: p.get("__sdim", 3) == 3),
    *_vec3("Displacement", "d", ("1", "1", "1"))]))
register(NodeType("geom.fillet3d", "Fillet", "fil", "fillet", dims=(3,), props=[
    Prop("input", "Input object:", "objects", [], section="Input"),
    Prop("edges", "Edges (numbers, after build of input):", "string", "", section="Edges",
         tip="Edge numbers of the input object, space separated; empty = all edges"),
    Prop("r", "Radius:", default="0.1", unit="LEN", section="Radius")]))
register(NodeType("geom.chamfer3d", "Chamfer", "cha", "chamfer", dims=(3,), props=[
    Prop("input", "Input object:", "objects", [], section="Input"),
    Prop("edges", "Edges (numbers, after build of input):", "string", "", section="Edges"),
    Prop("d", "Distance:", default="0.1", unit="LEN", section="Distance")]))
register(NodeType("geom.import", "Import", "imp", "import", props=[
    Prop("file", "Filename:", "file", "", section="Import",
         tip="STEP (*.step, *.stp), IGES (*.iges, *.igs) or BREP (*.brep) file"),
    Prop("heal", "Repair imported geometry", "bool", True, section="Import")]))
register(NodeType("geom.finalize", "Form Union/Assembly", "fin", "form_union", label="Form Union",
                  numbered=False, deletable=False, can_disable=False, props=[
                      Prop("action", "Action:", "choice", "union",
                           choices=[("union", "Form a union"), ("none", "Form an assembly")],
                           section="Finalize",
                           tip="An assembly keeps the objects separate (their meshes need not match) and connects "
                               "touching objects with identity pairs"),
                      Prop("pairs", "Create pairs", "bool", True, section="Finalize",
                           visible=lambda p: p.get("action") == "none"),
                      Prop("tol", "Repair tolerance (relative):", default="1e-6", section="Finalize")]))


# --------------------------------------------------------------------------- results
@dataclass
class GeometryResult:
    sdim: int
    unit: str
    scale: float                       # geometry unit -> meters
    bbox: tuple                        # (xmin,ymin,zmin,xmax,ymax,zmax) in geometry units
    numbers: dict = field(default_factory=dict)       # level -> [1..N]
    tag_of: dict = field(default_factory=dict)        # level -> {number: gmsh tag}
    num_of: dict = field(default_factory=dict)        # level -> {gmsh tag: number}
    adj_up: dict = field(default_factory=dict)        # level -> {number: [numbers one level up]}
    adj_down: dict = field(default_factory=dict)      # level -> {number: [numbers one level down]}
    display: dict = field(default_factory=dict)       # level -> {number: geometry arrays}
    bbox_of: dict = field(default_factory=dict)       # level -> {number: (xmin,ymin,zmin,xmax,ymax,zmax)}
    measure: dict = field(default_factory=dict)       # level -> {number: length/area/volume in SI}
    objects: list = field(default_factory=list)       # object names alive before finalize
    named: dict = field(default_factory=dict)         # selection tag -> (level, [numbers])
    object_domains: dict = field(default_factory=dict)  # geometry object name -> its domains (after the union)
    pairs: list = field(default_factory=list)          # assembly contacts: (object a|object b, [a's], [b's] boundaries)
    messages: list = field(default_factory=list)
    built_upto: str = ""
    revolved_boundary_measure: dict = field(default_factory=dict)
    boundary_normal: dict = field(default_factory=dict)  # flat boundary -> {domain: unit outward normal}

    @property
    def diag(self) -> float:
        b = self.bbox
        return float(math.dist(b[:3], b[3:])) or 1.0

    def count(self, level):
        return len(self.numbers.get(level, []))

    def boundaries_of_domains(self, doms):
        out = set()
        for d in doms:
            out.update(self.adj_down.get("domain", {}).get(d, []))
        return sorted(out)

    def select(self, level, xmin=None, xmax=None, ymin=None, ymax=None, zmin=None, zmax=None, tol=None):
        """Entities whose bounding box lies inside the given (inclusive) box - like COMSOL box selection."""
        tol = max(self.diag * 1e-6, 1e-12) if tol is None else tol
        lo = [xmin, ymin, zmin]
        hi = [xmax, ymax, zmax]
        out = []
        for num, bb in self.bbox_of.get(level, {}).items():
            ok = True
            for i in range(3):
                if lo[i] is not None and bb[i] < lo[i] - tol:
                    ok = False
                if hi[i] is not None and bb[i + 3] > hi[i] + tol:
                    ok = False
            if ok:
                out.append(num)
        return out

    def _domains_of(self, level, num) -> set:
        if level == "domain":
            return {num}
        order = list(levels_for(self.sdim))
        ents, lvl = {num}, level
        while lvl != "domain":
            up = order[order.index(lvl) - 1]
            ents = {u for e in ents for u in self.adj_up.get(lvl, {}).get(e, [])}
            lvl = up
        return ents

    def _owner(self, level, num):
        """(owning object names, their bounding box) of an entity: the geometry objects whose domains it touches."""
        doms = self._domains_of(level, num)
        names = sorted(nm for nm, ds in self.object_domains.items() if doms & set(ds))
        if not names:
            return "", None
        boxes = [self.bbox_of["domain"][d] for nm in names for d in self.object_domains[nm] if d in self.bbox_of["domain"]]
        return "+".join(names), [min(b[i] for b in boxes) for i in range(3)] + [max(b[i + 3] for b in boxes)
                                                                                 for i in range(3)]

    def signature(self, level, num):
        """What identifies an entity across rebuilds: its bounding-box centre and extents (geometry unit), its
        length/area/volume (SI), the geometry objects it belongs to, and its centre and extents relative to those
        objects' box (which a resize or a move of the object leaves unchanged)."""
        b = self.bbox_of.get(level, {}).get(num)
        if b is None:
            return None
        c = [(b[i] + b[i + 3]) / 2 for i in range(3)]
        e = [b[i + 3] - b[i] for i in range(3)]
        owner, ob = self._owner(level, num)
        rel = [0.0] * 6
        if ob is not None:
            for i in range(3):
                size = ob[i + 3] - ob[i]
                rel[i] = (c[i] - ob[i]) / size if size > 1e-12 * self.diag else 0.5
                rel[i + 3] = e[i] / size if size > 1e-12 * self.diag else 0.0
        r = lambda v: round(v, 12)  # noqa: E731
        return [r(v) for v in c + e] + [float(self.measure.get(level, {}).get(num, 0.0) or 0.0), owner] \
            + [r(v) for v in rel]

    def match(self, level, sig, exclude=()):
        """The entity at *level* that is *sig* (a signature from another build), with its score (0: the same;
        below about 0.15: the same entity moved or resized), or (None, inf). Entities of the same geometry object
        are compared by their place in the object; others (or older signatures) by absolute position."""
        best, score = None, float("inf")
        d = self.diag
        owner = sig[7] if len(sig) > 7 else ""
        flat0 = [i for i in range(3) if abs(sig[3 + i]) <= 1e-9 * d]
        for num in self.numbers.get(level, []):
            if num in exclude:
                continue
            t = self.signature(level, num)
            flat = [i for i in range(3) if abs(t[3 + i]) <= 1e-9 * d] != flat0
            if owner and t[7] == owner:
                sc = math.dist(t[8:11], sig[8:11]) + 0.5 * math.dist(t[11:14], sig[11:14])
            else:
                dc = math.dist(t[:3], sig[:3]) / d
                de = math.dist(t[3:6], sig[3:6]) / d
                m0, m1 = abs(sig[6]), abs(t[6])
                dm = abs(math.log((m1 + 1e-300) / (m0 + 1e-300))) if m0 > 0 and m1 > 0 else (0.0 if m0 == m1 else 1.0)
                sc = dc + 0.5 * de + 0.1 * dm + (0.5 if owner else 0.0)
            sc += 1.0 if flat else 0.0                       # a face that turned around is another face
            if sc < score:
                best, score = num, sc
        return best, score

    def exterior_boundaries(self):
        up = self.adj_up.get("boundary", {})
        return [b for b in self.numbers.get("boundary", []) if len(up.get(b, [])) <= 1]


LEVEL_DIM3 = {"domain": 3, "boundary": 2, "edge": 1, "point": 0}
LEVEL_DIM2 = {"domain": 2, "boundary": 1, "point": 0}


def levels_for(sdim):
    return LEVEL_DIM3 if sdim == 3 else LEVEL_DIM2


class GeometryError(RuntimeError):
    pass


def _circumcenter(a, b, c):
    a, b, c = (np.asarray(v, float)[:2] for v in (a, b, c))
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-30:
        return (a + c) / 2
    ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
    uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
    return np.array([ux, uy])


def _chain(segs):
    """Order and orient segments head-to-tail into a closed loop."""
    if len(segs) <= 1:
        return segs
    out = [segs[0]]
    rest = segs[1:]
    tol = 1e-9 * (1 + max(np.abs(s[1]).max() for s in segs))
    while rest:
        end = out[-1][2]
        for i, s in enumerate(rest):
            if np.linalg.norm(s[1] - end) < tol:
                out.append(s)
                break
            if np.linalg.norm(s[2] - end) < tol:
                out.append([s[0], s[2], s[1], s[3]])
                break
        else:
            raise GeometryError("Could not order the edges of a face (open boundary?)")
        rest.pop(i)
    return out


def _floats(s: str) -> list[float]:
    return [float(x) for x in re.split(r"[\s,;]+", str(s).strip()) if x]


class GeometryBuilder:
    """Builds a geometry node sequence into the active gmsh model."""

    def __init__(self, model: Model, geom: Node, overrides: dict | None = None):
        self.model = model
        self.geom = geom
        comp = geom.ancestor("component")
        self.sdim = space_dim(comp)
        self.axi = is_axisymmetric(comp)
        self.unit = geom.get("unit", "m")
        self.ufac = units.unit_info(self.unit)[0]
        self.params = model.parameters(overrides)
        self.param_has_units = self._param_units()
        self.objects: dict[str, list[tuple[int, int]]] = {}
        self.wp_objects: dict[str, dict] = {}
        self.messages: list[str] = []
        self.in_plane = False
        self.selections: list[Node] = []     # Box Selections, evaluated on the finished geometry

    # ---- expression helpers (COMSOL semantics: unitless numbers are in the geometry unit)
    def _param_units(self):
        return units.parameter_unit_flags(self.model.parameter_rows())   # row order does not matter

    def _has_units(self, expr) -> bool:
        return units.expr_has_units(expr, flags=self.param_has_units)

    def L(self, node: Node, key: str) -> float:
        expr = node.get(key, "0")
        try:
            v = float(np.real(units.evaluate(expr, self.params)))
        except Exception as exc:
            raise GeometryError(f"{node.label}: cannot evaluate '{expr}' ({exc})") from exc
        return v / self.ufac if self._has_units(expr) else v

    def A(self, node: Node, key: str) -> float:
        """Angle in radians (unitless numbers are degrees)."""
        expr = node.get(key, "0")
        try:
            v = float(np.real(units.evaluate(expr, self.params)))
        except Exception as exc:
            raise GeometryError(f"{node.label}: cannot evaluate '{expr}' ({exc})") from exc
        if self._has_units(expr):
            return v
        return math.radians(v) if self.geom.get("angunit", "deg") == "deg" else v

    def N(self, node: Node, key: str) -> float:
        expr = node.get(key, "0")
        try:
            return float(np.real(units.evaluate(expr, self.params)))
        except Exception as exc:
            raise GeometryError(f"{node.label}: cannot evaluate '{expr}' ({exc})") from exc

    # ---- object bookkeeping
    def _take(self, names, keep=False) -> list[tuple[int, int]]:
        out = []
        for nm in names or []:
            if nm not in self.objects:
                raise GeometryError(f"Input object '{nm}' does not exist (already consumed or not built)")
            out.extend(self.objects[nm])
            if not keep:
                del self.objects[nm]
        return out

    def _input(self, node, key="input", keep=None):
        names = node.get(key, []) or []
        if isinstance(names, str):
            names = [s for s in re.split(r"[\s,]+", names) if s]
        if not names:
            raise GeometryError(f"{node.label}: no input objects selected")
        keep = node.get("keep", False) if keep is None else keep
        return names, self._take(names, keep)

    # ---- placement
    def _axis_vec(self, node):
        ax = node.get("axis", "z")
        if ax == "x":
            return (1.0, 0.0, 0.0)
        if ax == "y":
            return (0.0, 1.0, 0.0)
        if ax == "z":
            return (0.0, 0.0, 1.0)
        v = np.array([self.N(node, "ax"), self.N(node, "ay"), self.N(node, "az")], float)
        n = np.linalg.norm(v)
        if n == 0:
            raise GeometryError(f"{node.label}: zero axis vector")
        return tuple(v / n)

    def _orient(self, occ, dimtags, node, origin):
        """Rotate objects built along +z so that +z maps to the node axis, then apply rotation angle."""
        axis = np.array(self._axis_vec(node))
        z = np.array([0.0, 0.0, 1.0])
        rot = self.A(node, "rot") if "rot" in node.props else 0.0
        if rot:
            occ.rotate(dimtags, *origin, 0, 0, 1, rot)
        c = np.cross(z, axis)
        s = np.linalg.norm(c)
        if s > 1e-12:
            ang = math.atan2(s, float(np.dot(z, axis)))
            occ.rotate(dimtags, *origin, *(c / s), ang)
        elif np.dot(z, axis) < 0:
            occ.rotate(dimtags, *origin, 1, 0, 0, math.pi)

    # ---- build
    def build(self, upto: Node | None = None, display=True, finalize=True) -> GeometryResult:
        import gmsh
        occ = gmsh.model.occ
        gmsh.option.setNumber("Geometry.OCCParallel", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", OCC_UNIT.get(self.unit, "M"))
        built_upto = ""
        fin_node = None
        for feat in self.geom.children:
            if feat.kind == "geom.finalize":
                fin_node = feat
                continue
            if not feat.enabled:
                continue
            try:
                self._build_feature(occ, feat)
            except GeometryError:
                raise
            except Exception as exc:
                raise GeometryError(f"{feat.label}: {exc}") from exc
            built_upto = feat.tag
            if upto is not None and feat is upto:
                finalize = False
                break
        occ.synchronize()
        object_names = list(self.objects.keys())
        # which entities each object became: its "Resulting objects" selection (COMSOL), which follows the object
        # through the union however its faces are split
        self.result_of = {nm: list(dts) for nm, dts in self.objects.items()}
        if finalize and fin_node is not None and fin_node.get("action", "union") == "union":
            all_dt = [dt for v in self.objects.values() for dt in v]
            owner = [nm for nm, v in self.objects.items() for _dt in v]
            top = max((d for d, _ in all_dt), default=0)
            if len(all_dt) > 1:
                try:
                    _out, outmap = occ.fragment(all_dt, [])
                except Exception as exc:
                    raise GeometryError(f"Form Union failed: {exc}") from exc
                self.result_of = {nm: [] for nm in self.objects}
                for nm, got in zip(owner, outmap):
                    self.result_of[nm] += [tuple(dt) for dt in got]
                occ.removeAllDuplicates()
            occ.synchronize()
            built_upto = fin_node.tag
        elif finalize and fin_node is not None:
            built_upto = fin_node.tag
            self._assembly = bool(fin_node.get("pairs", True))
        res = self._number(object_names)
        top = self.sdim
        for nm, dts in self.result_of.items():
            doms = sorted({res.num_of["domain"][t] for d, t in dts if d == top and t in res.num_of["domain"]})
            if doms:
                res.object_domains[nm] = doms
                res.named[f"{nm}:domain"] = ("domain", doms)
                res.named[f"{nm}:boundary"] = ("boundary", res.boundaries_of_domains(doms))
        if getattr(self, "_assembly", False):
            res.pairs = self._contacts(res)
        res.built_upto = built_upto
        for s in self.selections:
            res.named[s.tag] = (s.get("level", "boundary"), self._eval_selection(res, s))
        if display:
            self._tessellate(res)
        res.messages = self.messages
        return res

    def _build_feature(self, occ, f: Node):
        k = f.kind
        sd = self.sdim
        if k == "geom.block":
            w, d, h = self.L(f, "w"), self.L(f, "d"), self.L(f, "h")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            if min(w, d, h) <= 0:
                raise GeometryError(f"{f.label}: size must be positive")
            if f.get("base") == "center":
                ox, oy, oz = x - w / 2, y - d / 2, z - h / 2
            else:
                ox, oy, oz = x, y, z
            t = occ.addBox(ox, oy, oz, w, d, h)
            dt = [(3, t)]
            self._orient(occ, dt, f, (x, y, z))
            self.objects[f.tag] = dt
        elif k == "geom.sphere":
            r = self.L(f, "r")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            t = occ.addSphere(x, y, z, r)
            self.objects[f.tag] = [(3, t)]
        elif k == "geom.ellipsoid":
            a, b, c = self.L(f, "a"), self.L(f, "b"), self.L(f, "c")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            t = occ.addSphere(x, y, z, 1.0)
            occ.dilate([(3, t)], x, y, z, a, b, c)
            dt = [(3, t)]
            self._orient(occ, dt, f, (x, y, z))
            self.objects[f.tag] = dt
        elif k == "geom.cylinder":
            r, h = self.L(f, "r"), self.L(f, "h")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            ax = self._axis_vec(f)
            t = occ.addCylinder(x, y, z, ax[0] * h, ax[1] * h, ax[2] * h, r)
            dt = [(3, t)]
            rot = self.A(f, "rot")
            if rot:
                occ.rotate(dt, x, y, z, *ax, rot)
            self.objects[f.tag] = dt
        elif k == "geom.cone":
            r, h = self.L(f, "r"), self.L(f, "h")
            if f.get("spec") == "angle":
                rt = max(r - h * math.tan(self.A(f, "ang")), 0.0)
            else:
                rt = self.L(f, "rtop")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            ax = self._axis_vec(f)
            t = occ.addCone(x, y, z, ax[0] * h, ax[1] * h, ax[2] * h, r, rt)
            self.objects[f.tag] = [(3, t)]
        elif k == "geom.torus":
            R, r = self.L(f, "rmaj"), self.L(f, "rmin")
            x, y, z = self.L(f, "x"), self.L(f, "y"), self.L(f, "z")
            ang = self.A(f, "angle")
            t = occ.addTorus(x, y, z, R, r, angle=ang if ang < 2 * math.pi - 1e-9 else 2 * math.pi)
            dt = [(3, t)]
            self._orient(occ, dt, f, (x, y, z))
            self.objects[f.tag] = dt
        elif k in ("geom.rectangle", "geom.circle", "geom.ellipse", "geom.polygon"):
            self.objects[f.tag] = self._prim2d(occ, f, z=0.0)
        elif k == "geom.paramcurve":
            self.objects[f.tag] = self._paramcurve(occ, f, z=0.0)
        elif k == "geom.tosolid":
            self.objects[f.tag] = self._tosolid(occ, f)
            if sd == 3 and f.parent is self.geom:
                raise GeometryError(f"{f.label}: 2D primitives must be placed in a Work Plane in 3D")
        elif k == "geom.workplane":
            self._workplane(occ, f)
        elif k == "geom.extrude":
            self._extrude(occ, f)
        elif k == "geom.revolve":
            self._revolve(occ, f)
        elif k == "geom.union":
            names, dts = self._input(f)
            if len(dts) < 1:
                raise GeometryError(f"{f.label}: needs input objects")
            if len(dts) == 1:
                out = dts
            elif f.get("interior", True):
                out, _ = occ.fragment(dts[:1], dts[1:])
            else:
                out, _ = occ.fuse(dts[:1], dts[1:])
            self.objects[f.tag] = out
        elif k == "geom.difference":
            names, add = self._input(f)
            sub_names = f.get("tools", []) or []
            sub = self._take(sub_names, f.get("keep", False))
            if not sub:
                raise GeometryError(f"{f.label}: select objects to subtract")
            out, _ = occ.cut(add, sub)
            self.objects[f.tag] = out
        elif k == "geom.intersection":
            names, dts = self._input(f)
            if len(dts) < 2:
                raise GeometryError(f"{f.label}: needs at least two input objects")
            cur = dts[:1]
            for o in dts[1:]:
                cur, _ = occ.intersect(cur, [o])
            self.objects[f.tag] = cur
        elif k in ("geom.move", "geom.copy"):
            keep = True if k == "geom.copy" else f.get("keep", False)
            names, dts = self._input(f, keep=keep)
            if keep:
                dts = occ.copy(dts)
            dz = self.L(f, "dz") if sd == 3 else 0.0
            occ.translate(dts, self.L(f, "dx"), self.L(f, "dy"), dz)
            self.objects[f.tag] = dts
        elif k == "geom.rotate":
            keep = f.get("keep", False)
            names, dts = self._input(f, keep=keep)
            if keep:
                dts = occ.copy(dts)
            ax = self._axis_vec(f) if sd == 3 else (0, 0, 1)
            cz = self.L(f, "cz") if sd == 3 else 0.0
            occ.rotate(dts, self.L(f, "cx"), self.L(f, "cy"), cz, *ax, self.A(f, "angle"))
            self.objects[f.tag] = dts
        elif k == "geom.scale":
            keep = f.get("keep", False)
            names, dts = self._input(f, keep=keep)
            if keep:
                dts = occ.copy(dts)
            s = self.N(f, "factor")
            cz = self.L(f, "cz") if sd == 3 else 0.0
            occ.dilate(dts, self.L(f, "cx"), self.L(f, "cy"), cz, s, s, s if sd == 3 else 1.0)
            self.objects[f.tag] = dts
        elif k == "geom.mirror":
            keep = f.get("keep", True)
            names, dts = self._input(f, keep=keep)
            if keep:
                dts = occ.copy(dts)
            n = np.array([self.N(f, "nx"), self.N(f, "ny"), self.N(f, "nz") if sd == 3 else 0.0])
            p = np.array([self.L(f, "px"), self.L(f, "py"), self.L(f, "pz") if sd == 3 else 0.0])
            if np.linalg.norm(n) == 0:
                raise GeometryError(f"{f.label}: zero normal vector")
            n = n / np.linalg.norm(n)
            occ.mirror(dts, n[0], n[1], n[2], -float(np.dot(n, p)))
            self.objects[f.tag] = dts
        elif k == "geom.array":
            names, dts = self._input(f, keep=False)
            nx, ny = int(f.get("nx", 1)), int(f.get("ny", 1))
            nz = int(f.get("nz", 1)) if sd == 3 else 1
            dx, dy = self.L(f, "dx"), self.L(f, "dy")
            dz = self.L(f, "dz") if sd == 3 else 0.0
            out = list(dts)
            for i in range(nx):
                for j in range(ny):
                    for kk in range(nz):
                        if i == j == kk == 0:
                            continue
                        c = occ.copy(dts)
                        occ.translate(c, i * dx, j * dy, kk * dz)
                        out.extend(c)
            self.objects[f.tag] = out
        elif k in ("geom.fillet2d", "geom.chamfer2d"):
            self._corner_ops(occ, f)
        elif k in ("geom.fillet3d", "geom.chamfer3d"):
            names, dts = self._input(f, keep=False)
            vols = [t for d, t in dts if d == 3]
            occ.synchronize()
            import gmsh
            edges = []
            for v in vols:
                _, ed = gmsh.model.getAdjacencies(3, v)
                faces = gmsh.model.getBoundary([(3, v)], combined=False, oriented=False, recursive=False)
                for _, ft in faces:
                    for _, et in gmsh.model.getBoundary([(2, ft)], combined=False, oriented=False):
                        edges.append(abs(et))
            edges = sorted(set(edges))
            want = [int(x) for x in _floats(f.get("edges", ""))] if str(f.get("edges", "")).strip() else None
            if want:
                edges = [edges[i - 1] for i in want if 0 < i <= len(edges)]
            if k == "geom.fillet3d":
                out = occ.fillet(vols, edges, [self.L(f, "r")])
            else:
                faces = []
                for e in edges:
                    up, _ = gmsh.model.getAdjacencies(1, e)
                    faces.append(int(up[0]))
                out = occ.chamfer(vols, edges, faces, [self.L(f, "d")])
            self.objects[f.tag] = out
        elif k == "geom.import":
            path = str(f.get("file", "")).strip()
            if not path:
                raise GeometryError(f"{f.label}: no file selected")
            import os
            if not os.path.isfile(path):
                raise GeometryError(f"{f.label}: file not found: {path}")
            self.objects[f.tag] = self._import(occ, f, path)
        elif k in SEL_KINDS:
            self.selections.append(f)
        else:
            raise GeometryError(f"Unsupported geometry feature {k}")

    # what a repair may change of the imported measure (volume, or area for a surface model) and still be a repair
    HEAL_RTOL = 1e-3

    def _import(self, occ, f: Node, path: str) -> list[tuple[int, int]]:
        """The highest-dimension entities of a CAD file, repaired when 'heal' is on and the repair keeps the geometry.

        Three things about ``occ.healShapes`` (gmsh 4.15) decide how this is written:

        * it works in place, and its sewing step rebuilds each solid from one closed shell, so a solid with internal
          cavities (a void; the balls cut out of a sphere in issue #10) comes back as loose faces: the volume is gone
          and cannot be had back from the entities that were passed in;
        * the dimTags it returns are those of every entity in the model, not of the shapes it was given, so they
          cannot say what the import consists of (taking them made the import own the earlier objects' entities);
        * it can leave the faces it replaced behind as loose copies, which would become boundaries of their own.

        * any of its fixes turns a sphere read from a file into a face of the same area that gmsh cannot mesh
          ("Impossible to mesh periodic surface"): counting and measuring the result is not enough.

        So the import is identified as the entities that were not there before, and a repair that changed anything is
        kept only when it gives at least as many entities of the highest dimension with the same total measure (or a
        higher dimension) and its surfaces can still be meshed; what then does not bound those entities is removed.
        Otherwise the file is read again and repaired without sewing, and when that does not hold either it is taken
        as it is.  Each step back leaves a message.

        A file that holds faces only (IGES) is not joined into solids by healShapes at any tolerance.  In a 3D
        geometry the solids are therefore made here: they are the regions that the faces cut out of a box around
        them (one for each body, also for bodies that touch; a void is a region too, the file does not say which side
        of a face is material), or, where curved faces do not cut the box, the one closed shell they sew into."""
        import gmsh
        before = set(occ.getEntities())

        def new():
            return [e for e in occ.getEntities() if e not in before]

        def top():
            dim = max((d for d, _t in new()), default=-1)
            ents = sorted(e for e in new() if e[0] == dim)
            return dim, ents, sum(occ.getMass(d, t) for d, t in ents)

        def load():
            left = new()
            if left:
                occ.remove(left, recursive=True)
            if not occ.importShapes(path, highestDimOnly=True):
                raise GeometryError(f"{f.label}: nothing imported from {path}")
            return top()

        def only(ents):
            """remove what the import left that is not one of these entities or on their boundary"""
            occ.synchronize()
            keep, level = set(ents), list(ents)
            while level and level[0][0] > 0:
                level = sorted(set(gmsh.model.getBoundary(level, combined=False, oriented=False, recursive=False)))
                keep.update(level)
            loose = [e for e in new() if e not in keep]
            if loose:
                occ.remove(loose)
            return ents

        def meshable():
            """a coarse surface mesh of what the import left: the test of a repair that changed the geometry"""
            keys = ("Mesh.MeshSizeMin", "Mesh.MeshSizeMax", "Mesh.MeshSizeFromCurvature", "Mesh.ElementOrder",
                    "Mesh.MeshOnlyVisible")
            saved = {k: gmsh.option.getNumber(k) for k in keys}
            occ.synchronize()
            everything = gmsh.model.getEntities()
            shown = [e for e in everything if gmsh.model.getVisibility(*e)]     # restored as they were, not all to 1
            hidden = [e for e in everything if e not in shown]
            try:
                for k, v in zip(keys, (0.0, 1e22, 0, 1, 1)):
                    gmsh.option.setNumber(k, v)
                gmsh.model.setVisibility(everything, 0)
                gmsh.model.setVisibility(new(), 1, recursive=True)
                gmsh.model.mesh.generate(2)
                return True
            except Exception:
                return False
            finally:
                gmsh.model.mesh.clear()
                gmsh.model.setVisibility(shown, 1)
                gmsh.model.setVisibility(hidden, 0)
                for k, v in saved.items():
                    gmsh.option.setNumber(k, v)

        dim, ents, measure = load()
        if not f.get("heal", True):
            return ents
        what = {3: "solid", 2: "surface", 1: "curve"}.get(dim, "entity")
        kept = None                     # the options of the repair that was kept
        for options, name in (({}, "repair"), ({"sewFaces": False, "makeSolids": False}, "repair without sewing")):
            asread = set(new())
            try:
                occ.healShapes(ents, **options)
                hdim, healed, hmeasure = top()
            except Exception as e:      # OpenCASCADE gave up: what it left is not to be trusted either
                why = str(e)
            else:
                same = hdim == dim and len(healed) >= len(ents) and abs(hmeasure - measure) <= self.HEAL_RTOL * abs(measure)
                if not (healed and (hdim > dim or same)):
                    why = (f"{len(ents)} {what}(s) of measure {measure:.6g} became {len(healed)} of dimension {hdim}"
                           f" and measure {hmeasure:.6g}")
                elif set(new()) == asread or meshable():
                    dim, ents, kept = hdim, only(healed), options
                    break
                else:
                    why = "the repaired surfaces cannot be meshed"
            dim, ents, measure = load()
            self.messages.append(f"{f.label}: the {name} was not applied ({why}); " +
                                 ("trying a repair without sewing" if not options else "the file is used as read"))
        else:
            self.messages.append(f"{f.label}: imported without repair")
        if not (self.sdim == 3 and dim == 2):
            return ents

        def faces():
            """the surfaces of the file once more, as they were before an attempt to make solids of them"""
            found = load()[1]
            if kept is not None:
                occ.healShapes(found, **kept)
                found = only(top()[1])
            return found

        def skin(of, combined=False):
            return set(gmsh.model.getBoundary(of, combined=combined, oriented=False))

        def cells(surfaces):
            """the regions that the surfaces cut out of a box around them"""
            boxes = [occ.getBoundingBox(d, t) for d, t in surfaces]
            lo = [min(b[i] for b in boxes) for i in range(3)]
            size = [max(b[i + 3] for b in boxes) - lo[i] for i in range(3)]
            pad = 0.1 * max(size)
            box = occ.addBox(*(v - pad for v in lo), *(s + 2 * pad for s in size))
            out = occ.fragment([(3, box)], surfaces)[0]
            occ.synchronize()
            outer = [e for e in out if e[0] == 3 and occ.getBoundingBox(*e)[0] < lo[0] - pad / 2]
            inner = sorted(e for e in out if e[0] == 3 and e not in outer)
            if len(outer) != 1 or not inner:
                return []
            inside, outside = skin(inner), skin(outer)
            # the box has six faces of its own; a surface that bounds no region is one that closes nothing
            if len(outside - inside) != 6 or {e for e in out if e[0] == 2} - inside - outside:
                return []
            occ.remove(outer)
            return inner

        def shell(surfaces):
            """the one solid of the surfaces sewn into a closed shell"""
            area = sum(occ.getMass(d, t) for d, t in surfaces)
            solid = (3, occ.addVolume([occ.addSurfaceLoop([t for _d, t in surfaces], sewing=True)]))
            occ.synchronize()
            sides = sorted(skin([solid]))
            between = {}
            for s in sides:
                for e in skin([s], combined=True):          # the outline: a seam counts twice and drops out
                    between.setdefault(e, []).append(s)
            # closed and two-manifold (bodies that touch sew into a shell that is neither) and in one piece
            if any(len(pair) != 2 for pair in between.values()):
                return []
            reached, front = set(sides[:1]), sides[:1]
            while front:
                front = [s for pair in between.values() if set(pair) & set(front) for s in pair if s not in reached]
                reached.update(front)
            total = sum(occ.getMass(d, t) for d, t in sides)
            if len(reached) != len(sides) or occ.getMass(*solid) <= 0 or abs(total - area) > self.HEAL_RTOL * area:
                return []
            return [solid]

        errors = []
        for make in (cells, shell):
            try:
                solids = make(ents)
                if solids and only(solids) and meshable():
                    self.messages.append(f"{f.label}: the file holds surfaces only; the {len(solids)} region(s) they "
                                         "enclose became solids")
                    return solids
            except Exception as e:      # OpenCASCADE gave up on this way of making solids: try the next, say so at the end
                errors.append(f"{make.__name__}: {e}")
            ents = faces()
        self.messages.append(f"{f.label}: the file holds {len(ents)} surface(s) that enclose no volume: "
                             "there is no solid, so no domain" + (f" ({'; '.join(errors)})" if errors else ""))
        return ents

    def _entity_sample_points(self, res: GeometryResult, level: str, num: int) -> list[tuple[float, float, float]]:
        import gmsh
        dim = {"domain": res.sdim, "boundary": res.sdim - 1, "edge": 1, "point": 0}[level]
        tag = res.tag_of[level][num]
        pts = []
        try:
            com = gmsh.model.occ.getCenterOfMass(dim, tag)
            pts.append((float(com[0]), float(com[1]), float(com[2])))
        except Exception:
            bb = res.bbox_of[level][num]
            pts.append(((bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2))
        if dim == 0:
            try:
                v = gmsh.model.getValue(0, tag, [])
                pts = [(float(v[0]), float(v[1]), float(v[2]))]
            except Exception:
                pass
        else:
            try:
                verts = gmsh.model.getBoundary([(dim, tag)], combined=False, oriented=False, recursive=True)
                for vd, vt in verts:
                    if vd == 0:
                        v = gmsh.model.getValue(0, vt, [])
                        pts.append((float(v[0]), float(v[1]), float(v[2])))
            except Exception:
                pass
        return pts

    def _resolve_sel_tags(self, res: GeometryResult, level: str, raw: str) -> set[int]:
        out: set[int] = set()
        for tok in re.split(r"[\s,;]+", str(raw or "").strip()):
            if not tok:
                continue
            if tok in res.named and res.named[tok][0] == level:
                out.update(res.named[tok][1])
            elif f"{tok}:{level}" in res.named:
                out.update(res.named[f"{tok}:{level}"][1])
        return out

    def _eval_selection(self, res: GeometryResult, f: Node) -> list[int]:
        k = f.kind
        level = f.get("level", "boundary")
        if level not in res.numbers:
            raise GeometryError(f"{f.label}: no {level} level in a {res.sdim}D geometry")
        if k == "geom.boxsel":
            return self._box_entities(res, f)
        if k == "geom.expsel":
            avail = set(res.numbers[level])
            ents = []
            for tok in re.split(r"[\s,;]+", str(f.get("entities", "") or "").strip()):
                if tok:
                    try:
                        v = int(tok)
                        if v in avail and v not in ents:
                            ents.append(v)
                    except ValueError:
                        pass
            return sorted(ents)
        if k in ("geom.cylsel", "geom.ballsel"):
            tol = max(res.diag * 1e-6, 1e-12)
            cx = self.L(f, "x")
            cy = self.L(f, "y")
            cz = self.L(f, "z") if res.sdim == 3 else 0.0
            r_out = self.L(f, "r")
            cond = f.get("cond", "inside")
            if k == "geom.ballsel":
                def _in(p):
                    d = math.dist(p, (cx, cy, cz)) if res.sdim == 3 else math.hypot(p[0] - cx, p[1] - cy)
                    return d <= r_out + tol
            else:
                r_in = self.L(f, "rin") if str(f.get("rin", "0") or "").strip() else 0.0
                zbot = self.L(f, "zbot") if (res.sdim == 3 and str(f.get("zbot", "") or "").strip()) else None
                ztop = self.L(f, "ztop") if (res.sdim == 3 and str(f.get("ztop", "") or "").strip()) else None
                axis = f.get("axis", "z") if res.sdim == 3 else "z"

                def _in(p):
                    dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
                    if axis == "x":
                        rad, ax = math.hypot(dy, dz), dx
                    elif axis == "y":
                        rad, ax = math.hypot(dx, dz), dy
                    else:
                        rad, ax = math.hypot(dx, dy), dz
                    if rad > r_out + tol or rad < r_in - tol:
                        return False
                    if zbot is not None and ax < zbot - tol:
                        return False
                    if ztop is not None and ax > ztop + tol:
                        return False
                    return True

            out = []
            for num in res.numbers[level]:
                pts = self._entity_sample_points(res, level, num)
                ok = all(_in(p) for p in pts) if cond == "inside" else any(_in(p) for p in pts)
                if ok:
                    out.append(num)
            return out
        if k == "geom.unionsel":
            return sorted(self._resolve_sel_tags(res, level, f.get("inputs", "")))
        if k == "geom.diffsel":
            add_raw = str(f.get("add", "") or "").strip()
            base = self._resolve_sel_tags(res, level, add_raw) if add_raw else set(res.numbers[level])
            sub = self._resolve_sel_tags(res, level, f.get("sub", ""))
            return sorted(base - sub)
        if k == "geom.compsel":
            inv = self._resolve_sel_tags(res, level, f.get("inputs", ""))
            return sorted(set(res.numbers[level]) - inv)
        return []

    def _box_entities(self, res: GeometryResult, f: Node) -> list[int]:
        level = f.get("level", "boundary")
        if level not in res.numbers:
            raise GeometryError(f"{f.label}: no {level} level in a {res.sdim}D geometry")
        lim = {}
        for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            lim[key] = self.L(f, key) if str(f.get(key, "") or "").strip() else None
        if f.get("cond", "inside") == "inside":
            return res.select(level, **lim)
        tol = max(res.diag * 1e-6, 1e-12)
        lo = [lim["xmin"], lim["ymin"], lim["zmin"]]
        hi = [lim["xmax"], lim["ymax"], lim["zmax"]]
        return [n for n, bb in res.bbox_of[level].items()
                if all((lo[i] is None or bb[i + 3] >= lo[i] - tol) and (hi[i] is None or bb[i] <= hi[i] + tol)
                       for i in range(3))]

    # ---- 2D primitives (built in the local xy-plane at height z)
    def _prim2d(self, occ, f: Node, z=0.0):
        k = f.kind
        if k == "geom.rectangle":
            w, h = self.L(f, "w"), self.L(f, "h")
            x, y = self.L(f, "x"), self.L(f, "y")
            if f.get("base") == "center":
                x0, y0 = x - w / 2, y - h / 2
            else:
                x0, y0 = x, y
            t = occ.addRectangle(x0, y0, z, w, h)
        elif k == "geom.circle":
            r = self.L(f, "r")
            x, y = self.L(f, "x"), self.L(f, "y")
            if f.get("base") == "corner":
                x, y = x + r, y + r
            sec = self.A(f, "sector")
            if sec >= 2 * math.pi - 1e-9:
                # four quarter arcs like COMSOL: vertices at 0, 90, 180 and 270 degrees
                pc = occ.addPoint(x, y, z)
                ps = [occ.addPoint(x + r * math.cos(a), y + r * math.sin(a), z) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi)]
                arcs = [occ.addCircleArc(ps[i], pc, ps[(i + 1) % 4]) for i in range(4)]
                t = occ.addPlaneSurface([occ.addCurveLoop(arcs)])
                occ.remove([(0, pc)])
            else:
                # sector: radial lines and arcs sharing their end points (each arc at most 90 degrees)
                narc = max(1, math.ceil(sec / (math.pi / 2) - 1e-9))
                p0 = occ.addPoint(x, y, z)
                ps = [occ.addPoint(x + r * math.cos(sec * j / narc), y + r * math.sin(sec * j / narc), z)
                      for j in range(narc + 1)]
                arcs = [occ.addCircleArc(ps[j], p0, ps[j + 1]) for j in range(narc)]
                loop = occ.addCurveLoop([occ.addLine(p0, ps[0]), *arcs, occ.addLine(ps[-1], p0)])
                t = occ.addPlaneSurface([loop])
            x0, y0 = x, y
        elif k == "geom.ellipse":
            a, b = self.L(f, "a"), self.L(f, "b")
            x, y = self.L(f, "x"), self.L(f, "y")
            if a >= b:
                t = occ.addDisk(x, y, z, a, b)
            else:
                t = occ.addDisk(x, y, z, b, a)
                occ.rotate([(2, t)], x, y, z, 0, 0, 1, math.pi / 2)
            x0, y0 = x, y
        else:  # polygon
            def coords(key):
                out = []
                for v in re.split(r"[\s,;]+", str(f.get(key, "")).strip()):
                    if v:
                        x = float(np.real(units.evaluate(v, self.params)))
                        out.append(x / self.ufac if self._has_units(v) else x)
                return out

            xs, ys = coords("xs"), coords("ys")
            ptype = f.get("ptype", "solid")
            if len(xs) != len(ys) or len(xs) < (2 if ptype == "open" else 3):
                raise GeometryError(f"{f.label}: need {'2' if ptype == 'open' else '3'} or more points with matching x and y counts")
            pts = [occ.addPoint(xx, yy, z) for xx, yy in zip(xs, ys)]
            nseg = len(pts) - 1 if ptype == "open" else len(pts)
            lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(nseg)]
            if ptype != "solid":                # curves: Convert to Solid turns closed sets of curves into domains
                return [(1, ln) for ln in lines]
            loop = occ.addCurveLoop(lines)
            t = occ.addPlaneSurface([loop])
            x0, y0 = xs[0], ys[0]
        dt = [(2, t)]
        if "rot" in f.props:
            rot = self.A(f, "rot")
            if rot:
                occ.rotate(dt, x0, y0, z, 0, 0, 1, rot)
        return dt

    def _paramcurve(self, occ, f: Node, z=0.0):
        """Parametric Curve: a spline (or polyline) through x(s), y(s) sampled at npts parameter values."""
        par = str(f.get("par", "s")).strip() or "s"
        s0, s1 = self.N(f, "smin"), self.N(f, "smax")
        n = max(2, int(f.get("npts", 60) or 60))
        s = np.linspace(s0, s1, n)
        names = {**self.params, par: s}
        def coord(key, dflt):
            e = str(f.get(key, dflt))
            v = np.broadcast_to(np.real(units.evaluate(e, names)), s.shape)
            return v / self.ufac if self._has_units(e) else v       # COMSOL: unitless numbers are geometry units

        xs, ys = coord("xexpr", "s"), coord("yexpr", "0")
        pts = [occ.addPoint(float(x), float(y), z) for x, y in zip(xs, ys)]
        closed = np.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) < 1e-12 * max(np.ptp(xs) + np.ptp(ys), 1e-300)
        if closed:
            pts[-1] = pts[0]
        if f.get("ctype", "spline") == "polyline" or n == 2:
            return [(1, occ.addLine(pts[i], pts[i + 1])) for i in range(len(pts) - 1)]
        sp = occ.addSpline(pts)
        inner = [(0, p) for p in pts[1:-1] if p != pts[0]]
        if inner:                                    # interpolation points are construction aids, not vertices
            occ.remove(inner)
        return [(1, sp)]

    def _tosolid(self, occ, f: Node):
        """Convert to Solid: the input curves (and solids' boundaries) are split at their crossings and every
        closed loop they form becomes a planar face."""
        _names, dts = self._input(f, keep=bool(f.get("keep", False)))
        curves = [t for d, t in dts if d == 1]
        faces = [(d, t) for d, t in dts if d == 2]
        if faces:
            occ.synchronize()
            import gmsh
            for d, t in faces:
                curves += [ct for _cd, ct in gmsh.model.getBoundary([(d, t)], combined=False, oriented=False)]
        if not curves:
            raise GeometryError(f"{f.label}: no curves to convert")
        if faces and not f.get("keep", False):
            occ.remove(faces, recursive=False)
        # split a larger rectangle with the curves: every closed region becomes a face; the one touching the
        # rectangle's own edges is the outside and is discarded
        import gmsh
        occ.synchronize()
        bb = np.array([gmsh.model.getBoundingBox(1, c) for c in curves])
        lo, hi = bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)
        span = float(np.max(hi - lo)) or 1.0
        pad = 0.1 * span
        z = float(lo[2])
        rect = occ.addRectangle(lo[0] - pad, lo[1] - pad, z, hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad)
        out, _m = occ.fragment([(2, rect)], [(1, c) for c in curves])
        occ.synchronize()
        tol = 1e-6 * span
        outer_bb = (lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)
        keep, drop = [], []
        for d, t in out:
            if d != 2:
                continue
            b = gmsh.model.getBoundingBox(2, t)
            touches = any(abs(b[i] - outer_bb[j]) < tol + 2 * OCC_PAD for i, j in ((0, 0), (1, 1), (3, 2), (4, 3)))
            (drop if touches else keep).append((2, t))
        if not keep:
            occ.remove(out, recursive=True)
            raise GeometryError(f"{f.label}: the curves do not close a region")
        drop_curves = {t for _d, t in gmsh.model.getBoundary(drop, combined=False, oriented=False)} if drop else set()
        occ.remove(drop, recursive=False)
        occ.synchronize()
        used = {t for d, t in gmsh.model.getBoundary(keep, combined=False, oriented=False)}
        used_pts = {t for d, t in gmsh.model.getBoundary(keep, combined=False, oriented=False, recursive=True) if d == 0}
        loose = [(1, t) for t in ({t for d, t in out if d == 1} | drop_curves) if t not in used]
        if loose:
            pts = {t for d, t in gmsh.model.getBoundary(loose, combined=False, oriented=False) if d == 0}
            occ.remove(loose, recursive=False)
            occ.remove([(0, p) for p in pts if p not in used_pts], recursive=False)
        occ.removeAllDuplicates()
        return keep

    # ---- work planes
    # ---- 2D fillet / chamfer on numbered vertices
    def _corner_ops(self, occ, f: Node):
        import gmsh
        occ.synchronize()
        faces_of = {nm: [t for d, t in dts if d == 2] for nm, dts in self.objects.items()}
        pts = {}
        for fs in faces_of.values():
            for t in fs:
                for d, p in gmsh.model.getBoundary([(2, t)], combined=False, oriented=False, recursive=True):
                    if d == 0:
                        pts[p] = np.array(gmsh.model.getValue(0, p, []))
        if not pts:
            raise GeometryError(f"{f.label}: there is no plane geometry to modify")
        span = max(np.ptp(np.array(list(pts.values())), axis=0)[:2].max(), 1e-12)
        tol = span * 1e-9
        order = sorted(pts, key=lambda p: (round(pts[p][0] / tol), round(pts[p][1] / tol)))
        picked = list(f.selection.entities) if (f.selection is not None and f.selection.entities) else []
        want = picked or [int(x) for x in _floats(f.get("points", ""))]
        if not want:
            raise GeometryError(f"{f.label}: select the vertices (point numbers 1..{len(order)})")
        bad = [w for w in want if not 1 <= w <= len(order)]
        if bad:
            raise GeometryError(f"{f.label}: point(s) {bad} do not exist (1..{len(order)})")
        targets = [pts[order[w - 1]][:2] for w in want]
        size = self.L(f, "r" if f.kind == "geom.fillet2d" else "d")
        out = []
        for nm in list(self.objects):
            fs = faces_of.get(nm, [])
            touched = False
            new = []
            for t in fs:
                loops = self._face_loops(t)
                hit = any(np.linalg.norm(seg[1] - v) < span * 1e-7 for lp in loops for seg in lp for v in targets)
                if not hit:
                    new.append((2, t))
                    continue
                touched = True
                loops = [self._round_corners(lp, targets, size, f, span) for lp in loops]
                new.append((2, self._make_face(occ, loops)))
                occ.remove([(2, t)], recursive=True)
            if touched:
                del self.objects[nm]
                out.extend(new)
        if not out:
            raise GeometryError(f"{f.label}: the selected points are not corners of any object")
        self.objects[f.tag] = out

    def _face_loops(self, ftag):
        """Boundary loops of a planar face as ordered segments ('line'|'arc'|'circle', start, end, center)."""
        import gmsh
        _ltags, ctags = gmsh.model.occ.getCurveLoops(ftag)
        loops = []
        for cl in ctags:
            segs = []
            for c in cl:
                c = abs(int(c))
                lo, hi = gmsh.model.getParametrizationBounds(1, c)
                a = np.array(gmsh.model.getValue(1, c, [lo[0]]))[:2]
                b = np.array(gmsh.model.getValue(1, c, [hi[0]]))[:2]
                m = np.array(gmsh.model.getValue(1, c, [(lo[0] + hi[0]) / 2]))[:2]
                typ = gmsh.model.getType(1, c)
                if typ == "Line":
                    segs.append(["line", a, b, None])
                elif typ == "Circle":
                    if np.linalg.norm(a - b) < 1e-12 * (1 + np.linalg.norm(a)):
                        q = np.array(gmsh.model.getValue(1, c, [lo[0] + (hi[0] - lo[0]) / 4]))[:2]
                        segs.append(["circle", a, a, _circumcenter(a, q, m)])
                    else:
                        segs.append(["arc", a, b, _circumcenter(a, m, b)])
                else:
                    raise GeometryError(f"Fillet/Chamfer supports straight and circular edges only (found {typ})")
            loops.append(_chain(segs))
        return loops

    def _round_corners(self, segs, targets, size, f, span):
        out = [list(s) for s in segs]
        n = len(out)
        if n < 2:
            return out
        for v in targets:
            for i in range(n):
                s_in, s_out = out[i], out[(i + 1) % n]
                if np.linalg.norm(s_in[2] - v) > span * 1e-7:
                    continue
                if s_in[0] != "line" or s_out[0] != "line":
                    raise GeometryError(f"{f.label}: only corners between two straight edges can be modified")
                u1 = s_in[1] - v
                u2 = s_out[2] - v
                l1, l2 = np.linalg.norm(u1), np.linalg.norm(u2)
                u1, u2 = u1 / l1, u2 / l2
                th = math.acos(max(-1.0, min(1.0, float(np.dot(u1, u2)))))
                if f.kind == "geom.fillet2d":
                    t = size / math.tan(th / 2)
                    if t >= min(l1, l2) - 1e-12:
                        raise GeometryError(f"{f.label}: radius {size:g} is too large for the corner")
                    p1, p2 = v + u1 * t, v + u2 * t
                    bis = (u1 + u2) / np.linalg.norm(u1 + u2)
                    c = v + bis * size / math.sin(th / 2)
                    corner = ["arc", p1, p2, c]
                else:
                    if size >= min(l1, l2) - 1e-12:
                        raise GeometryError(f"{f.label}: distance {size:g} is too large for the corner")
                    p1, p2 = v + u1 * size, v + u2 * size
                    corner = ["line", p1, p2, None]
                s_in[2] = p1
                s_out[1] = p2
                out.insert(i + 1, corner)
                n += 1
                break
        return out

    def _make_face(self, occ, loops):
        def area(lp):
            P = np.array([s[1] for s in lp])
            return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
        cache = {}

        def pt(p):
            key = (round(p[0], 12), round(p[1], 12))
            if key not in cache:
                cache[key] = occ.addPoint(p[0], p[1], 0.0)
            return cache[key]
        tags = []
        centres = []           # arc centres are construction points only: removed below, or they stay as free vertices
        for lp in loops:
            if len(lp) == 1 and lp[0][0] == "circle":
                c = lp[0][3]
                r = float(np.linalg.norm(lp[0][1] - c))
                ct = occ.addCircle(c[0], c[1], 0.0, r)
                tags.append((math.pi * r * r, occ.addCurveLoop([ct])))
                continue
            cs = []
            for kind, a, b, c in lp:
                if kind == "line":
                    cs.append(occ.addLine(pt(a), pt(b)))
                else:
                    centres.append(occ.addPoint(c[0], c[1], 0.0))
                    cs.append(occ.addCircleArc(pt(a), centres[-1], pt(b)))
            tags.append((area(lp), occ.addCurveLoop(cs)))
        tags.sort(key=lambda x: -x[0])
        face = occ.addPlaneSurface([t for _a, t in tags])
        if centres:
            occ.remove([(0, t) for t in centres])
        return face

    def _wp_frame(self, wp: Node):
        """(origin, xw, yw, n) of a work plane in global coordinates (computed from the geometry built so far)."""
        import gmsh
        off = self.L(wp, "offset")
        if wp.get("ptype", "quick") != "face":
            ex, ey, n = (np.array(v, float) for v in WP_PLANES[wp.get("plane", "xy")])
            return np.abs(n) * off, ex, ey, n
        gmsh.model.occ.synchronize()
        sel = wp.selection.entities if (wp.selection is not None and wp.selection.entities) else []
        num = int(sel[0]) if sel else int(wp.get("face", 1) or 1)
        faces = self._numbered(2)
        if not 1 <= num <= len(faces):
            raise GeometryError(f"{wp.label}: face {num} does not exist (the geometry has {len(faces)} boundaries here)")
        ftag = faces[num - 1]
        c = np.array(gmsh.model.occ.getCenterOfMass(2, ftag))
        lo, hi = gmsh.model.getParametrizationBounds(2, ftag)
        uvs = [(lo[0] + (hi[0] - lo[0]) * a, lo[1] + (hi[1] - lo[1]) * b) for a, b in ((.5, .5), (.2, .3), (.8, .7))]
        normals = [np.array(gmsh.model.getNormal(ftag, list(uv))) for uv in uvs]
        n = normals[0] / np.linalg.norm(normals[0])
        if any(abs(abs(np.dot(n, v / np.linalg.norm(v))) - 1) > 1e-6 for v in normals[1:]):
            raise GeometryError(f"{wp.label}: face {num} is not planar")
        uv = gmsh.model.getParametrization(2, ftag, list(c))
        n = np.array(gmsh.model.getNormal(ftag, list(uv)))
        n /= np.linalg.norm(n)
        vols = gmsh.model.getAdjacencies(2, ftag)[0]
        if len(vols):                     # make the normal point out of the solid
            eps = 1e-4 * self._extent()
            if gmsh.model.isInside(3, int(vols[0]), list(c + eps * n)):
                n = -n
        ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        ex = ref - np.dot(ref, n) * n
        ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        return c + off * n, ex, ey, n

    def _extent(self):
        import gmsh
        b = gmsh.model.getBoundingBox(-1, -1)
        return float(np.linalg.norm(np.array(b[3:]) - np.array(b[:3]))) or 1.0

    def _numbered(self, dim):
        """Entity tags of the current (intermediate) geometry, ordered by position like the final numbering."""
        import gmsh
        tol = max(self._extent() * 1e-9, 1e-14)
        keys = []
        for _d, t in gmsh.model.getEntities(dim):
            b = gmsh.model.getBoundingBox(dim, t)
            b = tuple(b[i] + OCC_PAD for i in range(3)) + tuple(b[i] - OCC_PAD for i in range(3, 6))
            keys.append((tuple(round(v / tol) for v in b), t))
        return [t for _k, t in sorted(keys)]

    def _workplane(self, occ, wp: Node):
        frame = self._wp_frame(wp)          # before building the plane geometry (face numbers refer to the 3D model)
        outer = self.objects
        self.objects = {}
        saved_sdim = self.sdim
        try:
            self.sdim = 2
            self.in_plane = True
            for f in wp.children:
                if f.enabled:
                    self._build_feature(occ, f)
            dts = [dt for v in self.objects.values() for dt in v]
        finally:
            self.sdim = saved_sdim
            self.in_plane = False
            self.objects = outer
        if not dts:
            raise GeometryError(f"{wp.label}: the work plane is empty")
        o, ex, ey, n = frame
        # rigid motion (rotation + translation) keeps planes planar; affineTransform would make B-splines
        R = np.column_stack([ex, ey, n])
        ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
        if ang > 1e-12:
            if abs(ang - math.pi) < 1e-9:
                axis = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
                i = int(np.argmax(axis))
                axis = R[:, i] + np.eye(3)[i]
                axis /= np.linalg.norm(axis)
            else:
                axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
            occ.rotate(dts, 0, 0, 0, *axis, ang)
        if np.linalg.norm(o) > 0:
            occ.translate(dts, *o)
        self.objects[wp.tag] = dts
        self.wp_objects[wp.tag] = {"normal": tuple(n), "frame": frame, "node": wp}

    def _extrude(self, occ, f: Node):
        names, dts = self._input(f)
        dist = self.L(f, "dist") * (-1 if f.get("reverse") else 1)
        normal = (0, 0, 1)
        for nm in names:
            if nm in self.wp_objects:
                normal = self.wp_objects[nm]["normal"]
        faces = [dt for dt in dts if dt[0] == 2]
        out = occ.extrude(faces, normal[0] * dist, normal[1] * dist, normal[2] * dist)
        vols = [dt for dt in out if dt[0] == 3]
        if not f.get("keep", False):
            occ.remove(faces, recursive=True)
        self.objects[f.tag] = vols

    def _revolve(self, occ, f: Node):
        names, dts = self._input(f)
        frame = None
        for nm in names:
            if nm in self.wp_objects:
                frame = self.wp_objects[nm]["frame"]
        px, py = self.L(f, "px"), self.L(f, "py")
        dx, dy = self.N(f, "dx"), self.N(f, "dy")
        if frame is None:
            frame = (np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
        o, ex, ey, _n = frame
        p = o + px * ex + py * ey
        q = dx * ex + dy * ey
        faces = [dt for dt in dts if dt[0] == 2]
        ang = self.A(f, "angle")
        out = occ.revolve(faces, *p, *q, min(ang, 2 * math.pi))
        vols = [dt for dt in out if dt[0] == 3]
        if not f.get("keep", False):
            occ.remove(faces, recursive=True)
        self.objects[f.tag] = vols

    # ---- numbering
    def _number(self, object_names) -> GeometryResult:
        import gmsh
        sd = self.sdim
        lv = levels_for(sd)
        # In 3D, drop free 2D faces that are not part of a volume only if volumes exist? keep all (COMSOL keeps).
        try:
            bb = gmsh.model.getBoundingBox(-1, -1)
        except Exception:
            bb = (0, 0, 0, 1, 1, 1)
        if bb[0] > bb[3]:
            bb = (0, 0, 0, 1, 1, 1)
        res = GeometryResult(sd, self.unit, self.ufac, tuple(bb))
        tol = max(res.diag * 1e-9, 1e-14)
        for level, dim in lv.items():
            ents = [t for d, t in gmsh.model.getEntities(dim)]
            keys = []
            boxes = {}
            for t in ents:
                b = gmsh.model.getBoundingBox(dim, t)
                # OpenCASCADE pads boxes by Precision::Confusion (1e-7); remove it
                b = tuple(b[i] + OCC_PAD for i in range(3)) + tuple(b[i] - OCC_PAD for i in range(3, 6))
                boxes[t] = b
                keys.append((tuple(round(v / tol) for v in b), t))
            keys.sort()
            res.bbox_of[level] = {i + 1: boxes[t] for i, (_, t) in enumerate(keys)}
            if dim > 0:   # length/area/volume in SI
                res.measure[level] = {}
                for i, (_, t) in enumerate(keys):
                    try:
                        res.measure[level][i + 1] = gmsh.model.occ.getMass(dim, t) * self.ufac ** dim
                    except Exception:
                        res.measure[level][i + 1] = float("nan")
            if level == "boundary" and dim == 1 and self.axi:
                for i, (_, t) in enumerate(keys, 1):
                    if boxes[t][0] >= -tol and math.isfinite(res.measure[level][i]):
                        radius = gmsh.model.occ.getCenterOfMass(dim, t)[0] * self.ufac
                        res.revolved_boundary_measure[i] = 2 * math.pi * radius * res.measure[level][i]
            res.numbers[level] = list(range(1, len(keys) + 1))
            res.tag_of[level] = {i + 1: t for i, (_, t) in enumerate(keys)}
            res.num_of[level] = {t: i + 1 for i, (_, t) in enumerate(keys)}
        order = list(lv.keys())   # domain, boundary, (edge), point
        for i, level in enumerate(order):
            dim = lv[level]
            up_level = order[i - 1] if i > 0 else None
            down_level = order[i + 1] if i + 1 < len(order) else None
            res.adj_up[level] = {}
            res.adj_down[level] = {}
            for num, tag in res.tag_of[level].items():
                up, down = gmsh.model.getAdjacencies(dim, tag)
                if up_level:
                    res.adj_up[level][num] = sorted(res.num_of[up_level][int(t)] for t in up
                                                    if int(t) in res.num_of[up_level])
                if down_level:
                    res.adj_down[level][num] = sorted(res.num_of[down_level][int(t)] for t in down
                                                      if int(t) in res.num_of[down_level])
        res.objects = object_names
        self._boundary_normals(res)
        return res

    def _boundary_normals(self, res: GeometryResult) -> None:
        """Unit outward normal per adjacent domain for every flat boundary (line in 2D, plane in 3D).
        Curved boundaries are omitted so callers keep Normal-Tangential conditions on them."""
        import gmsh

        def _snap(vec: np.ndarray) -> tuple[float, ...]:
            v = np.where(np.abs(vec) < 1e-12, 0.0, vec)
            ln = float(np.linalg.norm(v))
            if ln > 0.0:
                v = v / ln
            return tuple(0.0 if x == 0.0 else float(x) for x in v)

        bnds = res.tag_of.get("boundary", {})
        if self.sdim == 2:
            for b, t in bnds.items():
                doms = res.adj_up.get("boundary", {}).get(b, ())
                if not doms:
                    continue
                try:
                    typ = gmsh.model.getType(1, t)
                    lo, hi = gmsh.model.getParametrizationBounds(1, t)
                    p0 = np.asarray(gmsh.model.getValue(1, t, [lo[0]]), float)[:2]
                    p1 = np.asarray(gmsh.model.getValue(1, t, [hi[0]]), float)[:2]
                except (RuntimeError, ValueError):
                    continue
                dv = p1 - p0
                seg_len = float(np.hypot(dv[0], dv[1]))
                if seg_len <= 1e-14 * res.diag:
                    continue
                n = np.array([dv[1] / seg_len, -dv[0] / seg_len], dtype=float)
                if typ != "Line":
                    try:
                        mass = float(gmsh.model.occ.getMass(1, t))
                        if abs(mass - seg_len) > 1e-6 * seg_len:
                            continue
                        flat = True
                        for frac in (0.25, 0.5, 0.75):
                            pt = np.asarray(gmsh.model.getValue(1, t, [lo[0] + (hi[0] - lo[0]) * frac]), float)[:2]
                            if abs(float(np.dot(pt - p0, n))) > 1e-6 * seg_len:
                                flat = False
                                break
                        if not flat:
                            continue
                    except (RuntimeError, ValueError):
                        continue
                pm = 0.5 * (p0 + p1)
                span = min(seg_len, res.diag)
                for d in doms:
                    ftag = res.tag_of["domain"].get(d)
                    if ftag is None:
                        continue
                    out_n = None
                    for fac in (1e-3, 1e-4, 1e-5, 1e-6):
                        eps = fac * span
                        try:
                            in_p = gmsh.model.isInside(2, ftag, [float(pm[0] + eps * n[0]),
                                                                 float(pm[1] + eps * n[1]), 0.0]) > 0
                            in_m = gmsh.model.isInside(2, ftag, [float(pm[0] - eps * n[0]),
                                                                 float(pm[1] - eps * n[1]), 0.0]) > 0
                        except (RuntimeError, ValueError):
                            break
                        if in_p != in_m:
                            out_n = -n if in_p else n
                            break
                    if out_n is not None:
                        res.boundary_normal.setdefault(b, {})[d] = _snap(out_n)
        elif self.sdim == 3:
            for b, t in bnds.items():
                doms = res.adj_up.get("boundary", {}).get(b, ())
                if not doms:
                    continue
                try:
                    if gmsh.model.getType(2, t) != "Plane":
                        continue
                    lo, hi = gmsh.model.getParametrizationBounds(2, t)
                except (RuntimeError, ValueError):
                    continue
                p_in, n = None, None
                for fa, fb in ((0.5, 0.5), (0.25, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25),
                               (0.5, 0.25), (0.25, 0.5)):
                    uv = [lo[0] + (hi[0] - lo[0]) * fa, lo[1] + (hi[1] - lo[1]) * fb]
                    try:
                        if gmsh.model.isInside(2, t, uv, True) > 0:
                            p_in = np.asarray(gmsh.model.getValue(2, t, uv), float)[:3]
                            nv = np.asarray(gmsh.model.getNormal(t, uv), float)[:3]
                            ln = float(np.linalg.norm(nv))
                            if ln > 0.0:
                                n = nv / ln
                                break
                    except (RuntimeError, ValueError):
                        continue
                if p_in is None or n is None:
                    continue
                area = res.measure.get("boundary", {}).get(b, float("nan"))
                span = min(math.sqrt(area) / self.ufac, res.diag) if (math.isfinite(area) and area > 0.0) else res.diag
                for d in doms:
                    vtag = res.tag_of["domain"].get(d)
                    if vtag is None:
                        continue
                    out_n = None
                    for fac in (1e-3, 1e-4, 1e-5, 1e-6):
                        eps = fac * span
                        try:
                            in_p = gmsh.model.isInside(3, vtag, [float(p_in[k] + eps * n[k]) for k in range(3)]) > 0
                            in_m = gmsh.model.isInside(3, vtag, [float(p_in[k] - eps * n[k]) for k in range(3)]) > 0
                        except (RuntimeError, ValueError):
                            break
                        if in_p != in_m:
                            out_n = -n if in_p else n
                            break
                    if out_n is not None:
                        res.boundary_normal.setdefault(b, {})[d] = _snap(out_n)

    def _contacts(self, res: GeometryResult) -> list:
        """Where objects of an assembly touch: per pair of objects, the coinciding boundaries of each (a boundary
        coincides with another when its middle point lies on the other one, and the other's on it)."""
        import gmsh
        bdim = self.sdim - 1
        tol = max(res.diag * 1e-7, 1e-12)
        owner = {}
        for nm, doms in res.object_domains.items():
            for b in res.boundaries_of_domains(doms):
                owner.setdefault(b, nm)

        def samples(b):
            """Points spread over a boundary: its parametric middle and four points around it."""
            t = res.tag_of["boundary"][b]
            lo, hi = gmsh.model.getParametrizationBounds(bdim, t)
            pts = []
            for f in ((0.5, 0.5), (0.25, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25)):
                par = [a + (c - a) * f[i % 2] for i, (a, c) in enumerate(zip(lo, hi))]
                try:                                 # a parameter point in a hole is not on the boundary
                    if gmsh.model.isInside(bdim, t, par, True) <= 0:
                        continue
                except Exception:  # noqa: BLE001
                    pass
                pts.append(gmsh.model.getValue(bdim, t, par))
            return pts

        def on(b, x):
            # on the boundary's (unbounded) surface, within its box, and inside the face itself (not in a hole)
            t = res.tag_of["boundary"][b]
            p = gmsh.model.getClosestPoint(bdim, t, list(x))[0]
            bb = res.bbox_of["boundary"][b]
            if not all(bb[i] - tol * 10 <= x[i] <= bb[i + 3] + tol * 10 for i in range(3)):
                return False
            if math.dist(p[:3], x[:3]) > tol * 10:
                return False
            try:
                return gmsh.model.isInside(bdim, t, list(x[:3])) > 0
            except Exception:  # noqa: BLE001 - older gmsh: the projection test only
                return True

        def overlap(a, b):
            ba, bb = res.bbox_of["boundary"][a], res.bbox_of["boundary"][b]
            return all(ba[i] <= bb[i + 3] + tol and bb[i] <= ba[i + 3] + tol for i in range(3))
        found: dict = {}
        bnds = sorted(owner)
        for i, a in enumerate(bnds):
            for b in bnds[i + 1:]:
                oa, ob = owner[a], owner[b]
                if oa == ob or not overlap(a, b):
                    continue
                try:
                    hit = any(on(b, x) for x in samples(a)) or any(on(a, x) for x in samples(b))
                except Exception:  # noqa: BLE001 - an entity gmsh cannot parametrize
                    hit = False
                if hit:
                    first, second = sorted((oa, ob), key=lambda n: list(res.object_domains).index(n))
                    src, dst = found.setdefault(f"{first}|{second}", (set(), set()))
                    (src if owner[a] == first else dst).add(a)
                    (src if owner[b] == first else dst).add(b)
        return [(k, sorted(s), sorted(d)) for k, (s, d) in found.items()]

    # ---- display tessellation
    def _tessellate(self, res: GeometryResult):
        import gmsh
        sd = res.sdim
        diag = res.diag
        try:
            gmsh.option.setNumber("Mesh.MeshSizeMax", diag / 12)
            gmsh.option.setNumber("Mesh.MeshSizeMin", diag / 2000)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 28)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.model.mesh.generate(2 if sd >= 2 else 1)
        except Exception as exc:
            self.messages.append(f"Display tessellation incomplete: {exc}")
        disp = {"boundary": {}, "domain": {}, "edge": {}, "point": {}}
        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        if len(ntags):
            idx = np.full(int(ntags.max()) + 1, -1, dtype=np.int64)
            idx[ntags.astype(np.int64)] = np.arange(len(ntags))
            xyz = ncoords.reshape(-1, 3)
        else:
            idx, xyz = np.zeros(1, int), np.zeros((0, 3))
        face_level = "boundary" if sd == 3 else "domain"
        for num, tag in res.tag_of.get(face_level, {}).items():
            tris = []
            try:
                types, _, conns = gmsh.model.mesh.getElements(2, tag)
                for t, c in zip(types, conns):
                    if t == 2:
                        tris.append(idx[c.astype(np.int64)].reshape(-1, 3))
                    elif t == 3:
                        q = idx[c.astype(np.int64)].reshape(-1, 4)
                        tris.append(np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
            except Exception:
                pass
            if tris:
                T = np.vstack(tris)
                used = np.unique(T)
                disp[face_level][num] = (xyz[used].copy(), np.searchsorted(used, T))
        curve_level = "edge" if sd == 3 else "boundary"
        for num, tag in res.tag_of.get(curve_level, {}).items():
            segs = []
            try:
                types, _, conns = gmsh.model.mesh.getElements(1, tag)
                for t, c in zip(types, conns):
                    if t == 1:
                        segs.append(idx[c.astype(np.int64)].reshape(-1, 2))
            except Exception:
                pass
            if segs:
                S = np.vstack(segs)
                used = np.unique(S)
                disp[curve_level][num] = (xyz[used].copy(), np.searchsorted(used, S))
        for num, tag in res.tag_of.get("point", {}).items():
            try:
                disp["point"][num] = np.array(gmsh.model.getValue(0, tag, []), float)
            except Exception:
                pass
        res.display = disp
        try:
            gmsh.model.mesh.clear()
        except Exception:
            pass


def build_geometry(model: Model, geom: Node | None = None, upto: Node | None = None, overrides=None,
                   display=True) -> GeometryResult:
    comp = model.component
    geom = geom or comp.child("geometry")
    with session("geometry"):
        res = GeometryBuilder(model, geom, overrides).build(upto=upto, display=display)
    if upto is None:
        res.messages = list(res.messages) + apply_named_selections(model, res)
    return res


def apply_named_selections(model: Model, res: GeometryResult) -> list[str]:
    """Point every feature that uses a named selection at that selection's entities in *res*; then carry the
    typed entity numbers of the component's other selections over to the new geometry (associative selections).
    Returns messages about selections that changed or lost entities."""
    for n in model.root.walk():
        sel = n.selection
        if sel is not None and sel.named and sel.named in res.named:
            level, ents = res.named[sel.named]
            if level == sel.level:
                sel.entities = list(ents)
                sel.all = False
    msgs = remap_selections(model, res)
    sync_pairs(model, res)
    return msgs


def sync_pairs(model: Model, res: GeometryResult) -> None:
    """Identity pair nodes of the active component follow the assembly's contacts (created, updated, removed;
    a pair the user disabled stays disabled)."""
    comp = model.component
    defs = comp.child("definitions") if comp is not None else None
    if defs is None:
        return
    have = {n.meta.get("pair_key"): n for n in defs.children if n.kind == "pair.identity"}
    keep = set()
    for key, src, dst in res.pairs:
        n = have.get(key)
        if n is None:
            n = model.create("pair.identity", defs)
            n.meta["pair_key"] = key
        a, b = key.split("|")
        n.props.update({"objects": f"{a} and {b}", "source": ", ".join(map(str, src)),
                        "destination": ", ".join(map(str, dst))})
        n.meta["src"], n.meta["dst"] = list(src), list(dst)
        keep.add(key)
    for key, n in have.items():
        if key not in keep:
            defs.remove(n)


def active_pairs(model: Model, geo: GeometryResult) -> list:
    """(pair tag, source boundaries, destination boundaries) of the enabled identity pairs on this geometry."""
    comp = model.component
    defs = comp.child("definitions") if comp is not None else None
    nodes = {n.meta.get("pair_key"): n for n in (defs.children if defs else []) if n.kind == "pair.identity"}
    out = []
    for key, src, dst in getattr(geo, "pairs", []) or []:
        n = nodes.get(key)
        if n is None or n.enabled:
            out.append((n.tag if n is not None else key, list(src), list(dst)))
    return out


MATCH_LIMIT = 0.15


def remap_selections(model: Model, res: GeometryResult) -> list[str]:
    """Manual selections of the active component's features follow the geometry: each selected entity is found
    again in the new build by its signature (position, extent, size) and renumbered; one that has no counterpart is
    dropped and recorded in the node's meta ``lost`` (the Model Builder marks it). Signatures are then refreshed."""
    comp = model.component
    if comp is None:
        return []
    msgs = []
    lv = levels_for(res.sdim)
    for n in comp.walk():
        sel = n.selection
        if sel is None or sel.all or sel.named or sel.level not in lv:
            continue
        sig = getattr(sel, "sig", None) or {}
        if sig and sel.entities:
            new, lost, used = [], [], set()
            for e in sel.entities:
                old = sig.get(str(e)) or sig.get(e)
                if old is None:                     # selected before the last build: keep its number
                    new.append(e)
                    continue
                if res.signature(sel.level, e) == old:
                    new.append(e)
                    used.add(e)
                    continue
                hit, score = res.match(sel.level, old, exclude=used)
                if hit is not None and score < MATCH_LIMIT:
                    new.append(hit)
                    used.add(hit)
                else:
                    lost.append(e)
            new = sorted(set(new))
            if new != sorted(sel.entities):
                moved = sorted(set(sel.entities) - set(new) - set(lost))
                if moved:
                    msgs.append(f"{n.label}: {sel.level} {', '.join(map(str, moved))} renumbered to "
                                f"{', '.join(map(str, sorted(set(new) - set(sel.entities))))} (the geometry changed)")
                sel.entities = new
            if lost:
                n.meta["lost"] = sorted(set(n.meta.get("lost", [])) | set(lost))
                msgs.append(f"{n.label}: {sel.level} {', '.join(map(str, lost))} no longer exist in the geometry; "
                            "check the selection")
            elif n.meta.get("lost") and not lost:
                n.meta.pop("lost", None)
        sel.sig = {str(e): res.signature(sel.level, e) for e in sel.entities
                   if res.signature(sel.level, e) is not None}
    return msgs


def named_selections(model: Model, level: str) -> list[tuple[str, str]]:
    """(tag, label) of the geometry's selections at *level*, for the Selection combo boxes: Box Selections, and
    at the domain and boundary levels each geometry object's resulting entities ("Block 1 (blk1)")."""
    geom = model.component.child("geometry") if model.component is not None else None
    if geom is None:
        return []
    out = [(f.tag, f.label) for f in geom.children if f.kind in SEL_KINDS and f.enabled
           and f.get("level", "boundary") == level]
    if level in ("domain", "boundary"):
        fin = next((f for f in geom.children if f.kind == "geom.finalize"), None)
        names = object_names_before(geom, fin) if fin is not None else []
        for nm in names:
            node = next((f for f in geom.walk() if f.tag == nm), None)
            if node is not None and node.kind not in SEL_KINDS:
                out.append((f"{nm}:{level}", f"{node.label} ({nm})"))
    return out


def build_context_geometry(model: Model, node: Node, overrides=None) -> GeometryResult:
    """Geometry a geometry feature *sees* (what COMSOL shows while you edit it):

    * a feature inside a Work Plane -> the plane's 2D sketch built up to (excluding) the feature;
    * any other geometry feature    -> the 3D sequence built up to (excluding) the feature, not finalized.
    Entity numbers in this result are the ones face/vertex selections of the feature refer to."""
    comp = model.component
    geom = comp.child("geometry")
    with session("context"):
        gb = GeometryBuilder(model, geom, overrides)
        import gmsh
        occ = gmsh.model.occ
        if node.parent is not None and node.parent.kind == "geom.workplane":
            gb.sdim = 2
            gb.in_plane = True
            for f in node.parent.children:
                if f is node:
                    break
                if f.enabled:
                    gb._build_feature(occ, f)
            occ.synchronize()
            res = gb._number(list(gb.objects))
        else:
            seq = [f for f in geom.children if f.enabled and f.kind != "geom.finalize"]
            for f in seq:
                if f is node:
                    break
                gb._build_feature(occ, f)
            occ.synchronize()
            res = gb._number(list(gb.objects))
        gb._tessellate(res)
        res.messages = gb.messages
        return res


def object_names_before(geom: Node, node: Node) -> list[str]:
    """Names of objects that exist just before *node* in the sequence (for input pickers)."""
    alive: list[str] = []
    seq = geom.children if node.parent is geom else node.parent.children
    for f in seq:
        if f is node:
            break
        if not f.enabled or f.kind == "geom.finalize":
            continue
        if f.kind in ("geom.fillet2d", "geom.chamfer2d"):   # replaces the modified objects
            alive = [f.tag]
            continue
        consumed = []
        for key in ("input", "tools"):
            v = f.get(key) or []
            if f.get("keep", False) or f.kind == "geom.copy":
                continue
            consumed.extend(v)
        alive = [a for a in alive if a not in consumed]
        alive.append(f.tag)
    return alive
