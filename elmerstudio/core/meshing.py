"""Mesh sequence (physics- or user-controlled) generated with gmsh and exported to Elmer."""
from __future__ import annotations

import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .elmer_mesh import GMSH_TO_ELMER, ElmerMesh
from .geometry import GeometryBuilder, GeometryError, GeometryResult, apply_named_selections, levels_for
from .gmsh_session import session
from .model import Model, NodeType, Prop, register, space_dim

SIZE_PRESETS = [  # label, hmax, hmin, hgrad, hcurve, hnarrow  (fractions of the largest geometry side)
    ("Extremely fine", 0.02, 0.0002, 1.3, 0.2, 1.0),
    ("Extra fine", 0.035, 0.0015, 1.35, 0.3, 0.85),
    ("Finer", 0.055, 0.004, 1.4, 0.4, 0.7),
    ("Fine", 0.08, 0.01, 1.45, 0.5, 0.6),
    ("Normal", 0.1, 0.018, 1.5, 0.6, 0.5),
    ("Coarse", 0.15, 0.03, 1.6, 0.7, 0.4),
    ("Coarser", 0.2, 0.04, 1.7, 0.8, 0.3),
    ("Extra coarse", 0.3, 0.056, 1.8, 0.9, 0.2),
    ("Extremely coarse", 0.5, 0.1, 2.0, 1.0, 0.1),
]
SIZE_CHOICES = [(str(i + 1), p[0]) for i, p in enumerate(SIZE_PRESETS)]


def _distribution(n: int, ratio: float, method="geometric", symmetric=False, reverse=False):
    """gmsh transfinite law for COMSOL's Distribution (n elements, last/first element ratio)."""
    ratio = float(ratio) if ratio and ratio > 0 else 1.0
    if reverse:
        ratio = 1.0 / ratio
    if abs(ratio - 1.0) < 1e-12 or n < 2:
        return "Progression", 1.0
    if symmetric:                                  # finest (or coarsest) at both ends: gmsh's Bump
        return "Bump", 1.0 / ratio if ratio > 1 else ratio
    if method == "arithmetic":                     # gmsh has no arithmetic law: equivalent geometric ratio
        method = "geometric"
    return "Progression", ratio ** (1.0 / (n - 1))
NORMAL = "5"

register(NodeType("mesh", "Mesh", "mesh", "mesh", deletable=False, can_disable=False,
                  children=lambda n: (["mesh.size", "mesh.ftet", "mesh.distribution"] if space_dim(n.ancestor("component")) == 3
                                      else ["mesh.size", "mesh.ftri", "mesh.fquad", "mesh.mapped", "mesh.distribution",
                                            "mesh.bl"])
                  if n.get("sequence") == "user" else [],
                  props=[
                      Prop("sequence", "Sequence type:", "choice", "physics",
                           choices=[("physics", "Physics-controlled mesh"), ("user", "User-controlled mesh")],
                           section="Physics-Controlled Mesh"),
                      Prop("size", "Element size:", "choice", NORMAL, choices=SIZE_CHOICES, section="Physics-Controlled Mesh",
                           visible=lambda p: p.get("sequence") != "user"),
                      Prop("order", "Geometry shape order / element order:", "choice", "auto",
                           choices=[("auto", "Automatic (from physics discretization)"), ("1", "Linear"), ("2", "Quadratic")],
                           section="Element Order"),
                      Prop("mesher", "Mesher:", "choice", "gmsh",
                           choices=[("gmsh", "Gmsh"), ("elmergrid", "ElmerGrid (structured)")], section="Mesher",
                           tip="ElmerGrid makes structured meshes of layouts of axis-aligned rectangles (2D) or "
                               "blocks (3D); other geometries need Gmsh"),
                      Prop("eg_shape", "Element shape:", "choice", "quad",
                           choices=[("quad", "Quadrilaterals (hexahedra in 3D)"), ("tri", "Triangles (prisms in 3D)")],
                           section="Mesher", visible=lambda p: p.get("mesher") == "elmergrid"),
                      Prop("algo3", "3D algorithm:", "choice", "1",
                           choices=[("1", "Delaunay"), ("4", "Frontal (Netgen)"), ("10", "HXT (parallel Delaunay)")],
                           section="Advanced", visible=lambda p: p.get("mesher", "gmsh") == "gmsh"),
                      Prop("algo2", "2D algorithm:", "choice", "6",
                           choices=[("6", "Frontal-Delaunay"), ("5", "Delaunay"), ("8", "Frontal-Delaunay for quads"),
                                    ("1", "MeshAdapt")], section="Advanced",
                           visible=lambda p: p.get("mesher", "gmsh") == "gmsh"),
                      Prop("curve_pts", "Curvature elements per 2pi (0 = auto):", "int", 0, section="Advanced",
                           visible=lambda p: p.get("mesher", "gmsh") == "gmsh",
                           tip="Sets Gmsh Mesh.MeshSizeFromCurvature directly (e.g. 24 or 36 for smooth spheres "
                               "and curved CAD faces); 0 computes it from the Size curvature factor."),
                      Prop("optimize", "Optimize element quality", "bool", True, section="Advanced",
                           visible=lambda p: p.get("mesher", "gmsh") == "gmsh"),
                  ]))
register(NodeType("mesh.size", "Size", "size", "mesh_size", selection="domain", selection_all=True, props=[
    Prop("scope", "Geometric entity level:", "choice", "entire",
         choices=[("entire", "Entire geometry"), ("domain", "Domain"), ("boundary", "Boundary"), ("edge", "Edge"),
                  ("point", "Point")], section="Geometric Entity Selection"),
    Prop("mode", "Element size:", "choice", "predefined", choices=[("predefined", "Predefined"), ("custom", "Custom")],
         section="Element Size"),
    Prop("preset", "Size:", "choice", NORMAL, choices=SIZE_CHOICES, section="Element Size",
         visible=lambda p: p.get("mode") != "custom"),
    Prop("hmax", "Maximum element size:", default="0.1", unit="LEN", section="Element Size Parameters",
         visible=lambda p: p.get("mode") == "custom"),
    Prop("hmin", "Minimum element size:", default="0.018", unit="LEN", section="Element Size Parameters",
         visible=lambda p: p.get("mode") == "custom"),
    Prop("hgrad", "Maximum element growth rate:", default="1.3", section="Element Size Parameters",
         visible=lambda p: p.get("mode") == "custom" and p.get("scope", "entire") == "entire"),
    Prop("hcurve", "Curvature factor:", default="0.6", section="Element Size Parameters",
         visible=lambda p: p.get("mode") == "custom"),
    Prop("hnarrow", "Resolution of narrow regions:", default="0.5", section="Element Size Parameters",
         visible=lambda p: p.get("mode") == "custom",
         tip="Approximate number of element layers in narrow regions (higher = finer)"),
]))
register(NodeType("mesh.ftet", "Free Tetrahedral", "ftet", "free_tet", selection="domain", selection_all=True, props=[]))
register(NodeType("mesh.ftri", "Free Triangular", "ftri", "free_tri", selection="domain", selection_all=True, props=[]))
register(NodeType("mesh.fquad", "Free Quad", "fq", "free_tri", selection="domain", selection_all=True, props=[]))
register(NodeType("mesh.mapped", "Mapped", "map", "free_tri", selection="domain", selection_all=True,
                  description="Structured quadrilateral mesh on four-sided domains; set the element counts and "
                              "grading with Distribution on the boundaries (opposite sides must match).", props=[]))
register(NodeType("mesh.distribution", "Distribution", "dis", "distribution", selection="boundary", props=[
    Prop("n", "Number of elements:", "int", 10, section="Distribution"),
    Prop("ratio", "Element ratio:", "string", "1", section="Distribution",
         tip="Size of the last element over the first (COMSOL: Element ratio)"),
    Prop("method", "Distribution method:", "choice", "geometric",
         choices=[("geometric", "Geometric sequence"), ("arithmetic", "Arithmetic sequence")], section="Distribution"),
    Prop("symmetric", "Symmetric distribution", "bool", False, section="Distribution"),
    Prop("reverse", "Reverse direction", "bool", False, section="Distribution")]))
# COMSOL's Boundary Layers node with its Boundary Layer Properties (the boundaries carry the layers here).  gmsh's
# boundary-layer field is two-dimensional: 2D and 2D axisymmetric models.
register(NodeType("mesh.bl", "Boundary Layers", "bl", "distribution", selection="boundary", dims=(2,),
                  description="Layers of thin quadrilaterals along the selected boundaries (walls of a flow, thin "
                              "diffusion or thermal layers): the first layer's thickness, the number of layers and "
                              "their stretching factor.", props=[
    Prop("n", "Number of boundary layers:", "int", 8, section="Layers"),
    Prop("stretch", "Boundary layer stretching factor:", "string", "1.2", section="Layers",
         tip="Thickness of a layer over the one inside it"),
    Prop("first", "Thickness of first layer:", "choice", "auto",
         choices=[("auto", "Automatic"), ("manual", "Manual")], section="Layers"),
    Prop("adjust", "Thickness adjustment factor:", "string", "1", section="Layers",
         visible=lambda p: p.get("first", "auto") == "auto",
         tip="Automatic: 1/20 of the maximum element size, times this factor"),
    Prop("h1", "Thickness:", default="0.001", unit="LEN", section="Layers",
         visible=lambda p: p.get("first") == "manual")]))


def boundary_layer_sizes(n: int, stretch: float, first: float) -> list[float]:
    """Thicknesses of the n layers, from the wall."""
    return [first * stretch ** i for i in range(max(int(n), 0))]


@dataclass
class MeshResult:
    sdim: int
    unit: str
    scale: float
    nodes: np.ndarray
    bulk: dict = field(default_factory=dict)       # domain -> list[(gmsh type, conn (M,k) 0-based)]
    bnd: dict = field(default_factory=dict)        # boundary -> list[(gmsh type, conn)]
    quality: dict = field(default_factory=dict)    # domain -> array
    point_nodes: dict = field(default_factory=dict)  # geometry point number -> node index
    stats: dict = field(default_factory=dict)
    geometry: GeometryResult | None = None
    order: int = 1
    messages: list = field(default_factory=list)

    def to_elmer(self) -> ElmerMesh:
        em = ElmerMesh()
        em.nodes = self.nodes * self.scale
        if self.sdim == 2:
            em.nodes[:, 2] = 0.0
        for dom, blocks in sorted(self.bulk.items()):
            for gt, conn in blocks:
                et, perm = GMSH_TO_ELMER[gt]
                c = conn[:, perm] if perm else conn
                em.bulk.append((dom, et, c + 1))
        for b, blocks in sorted(self.bnd.items()):
            for gt, conn in blocks:
                et, perm = GMSH_TO_ELMER[gt]
                c = conn[:, perm] if perm else conn
                em.boundary.append((b, et, c + 1))
        return em

    def surface_triangles(self):
        """Linear display triangles for boundaries (3D) or domains (2D): returns (tris, ids)."""
        src = self.bnd if self.sdim == 3 else self.bulk
        tris, ids = [], []
        for num, blocks in src.items():
            for gt, conn in blocks:
                if gt in (2, 9):
                    t = conn[:, :3]
                elif gt in (3, 16, 10):
                    q = conn[:, :4]
                    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                else:
                    continue
                tris.append(t)
                ids.append(np.full(len(t), num))
        if not tris:
            return np.zeros((0, 3), int), np.zeros(0, int)
        return np.vstack(tris), np.concatenate(ids)


def physics_order(model: Model) -> int:
    comp = model.component
    if comp is None:
        return 1
    orders = []
    for n in comp.children:
        if n.kind.startswith("physics.") and n.enabled:
            disc = n.get("disc", "2")
            orders.append(int(disc) if str(disc).isdigit() else 1)
    return min(orders) if orders else 1


def _preset(i) -> tuple:
    try:
        return SIZE_PRESETS[int(i) - 1]
    except (ValueError, IndexError):
        return SIZE_PRESETS[4]


class Mesher:
    def __init__(self, model: Model, overrides=None, inst=None):
        self.model = model
        self.comp = model.component
        self.mesh_node = self.comp.child("mesh")
        self.geom_node = self.comp.child("geometry")
        self.overrides = overrides
        self._inst = inst

    @property
    def inst(self):
        """The Elmer installation whose ElmerGrid meshes (found on first use)."""
        if self._inst is None:
            from .elmer import find_elmer
            self._inst = find_elmer()
        return self._inst

    def _has_flow(self) -> bool:
        return any(c.kind == "physics.spf" and c.enabled for c in self.comp.children)

    def run(self, progress=None, order: int | None = None) -> MeshResult:
        """Mesh the component; *order* overrides the element order of the Mesh node."""
        import gmsh
        t0 = time.time()
        with session("mesh"):
            gb = GeometryBuilder(self.model, self.geom_node, self.overrides)
            geo = gb.build(display=False)
            apply_named_selections(self.model, geo)    # mesh features may use them below
            sd = geo.sdim
            L = max(geo.bbox[3] - geo.bbox[0], geo.bbox[4] - geo.bbox[1],
                    geo.bbox[5] - geo.bbox[2] if sd == 3 else 0.0) or 1.0
            mn = self.mesh_node
            order = order or mn.get("order", "auto")
            order = physics_order(self.model) if order == "auto" else int(order)
            # In User-controlled mode never inherit the hidden Physics-controlled Element size preset
            # (prevents state leakage when switching Physics-controlled <-> User-controlled).
            preset = _preset(NORMAL if mn.get("sequence") == "user" else mn.get("size", NORMAL))
            hmax, hmin, hcurve = preset[1] * L, preset[2] * L, preset[4]
            hnarrow, hgrad = preset[5], preset[3]
            messages: list[str] = []
            if mn.get("sequence") != "user" and self._has_flow():
                # "Fluid dynamics" calibration of the physics-controlled mesh: about twice as fine
                hmax, hmin, hcurve, hnarrow = hmax * 0.5, hmin * 0.5, hcurve * 0.6, min(1.0, hnarrow * 1.4)
            if mn.get("sequence") != "user":
                # acoustics calibration (as COMSOL): at most a fifth of the shortest wavelength
                from .acoustics import acoustic_hmax
                hw = acoustic_hmax(self.model)
                if hw:
                    from . import units as _u
                    hw /= _u.unit_info(self.geom_node.get("unit", "m"))[0]
                    if hw < hmax:
                        hmax, hmin = hw, min(hmin, hw / 4)
            local = []
            if mn.get("sequence") != "user":
                # Electrochemistry / species transport calibration: automatically refine near active electrode
                # and fixed-concentration boundaries so current crowding and diffusion layers are resolved.
                has_tds = any(c.kind == "physics.tds" and c.enabled for c in self.comp.children)
                frac = 0.25 if has_tds else 0.35
                h_elec = max(hmin, hmax * frac)
                for ph in self.comp.children:
                    if not ph.enabled or ph.kind not in ("physics.cd", "physics.tds"):
                        continue
                    for f in ph.children:
                        if f.enabled and f.kind in ("cd.es", "cd.ies", "cd.pot", "tds.esc", "tds.conc") and f.selection is not None:
                            local.append(("boundary", f.selection, h_elec))
            recombine = False
            dists = []
            mapped = []
            layers_bl = []
            if mn.get("sequence") == "user":
                for ch in mn.children:
                    if not ch.enabled:
                        continue
                    if ch.kind == "mesh.size":
                        if ch.get("mode") == "custom":
                            h1 = gb.L(ch, "hmax")
                            h0 = gb.L(ch, "hmin")
                            hc = gb.N(ch, "hcurve")
                            if ch.get("scope", "entire") == "entire":
                                hnarrow = gb.N(ch, "hnarrow") if "hnarrow" in ch.props else hnarrow
                                hgrad = gb.N(ch, "hgrad") if "hgrad" in ch.props else hgrad
                        else:
                            p = _preset(ch.get("preset", NORMAL))
                            h1, h0, hc = p[1] * L, p[2] * L, p[4]
                        if ch.get("scope", "entire") == "entire":
                            hmax = h1
                            hmin = min(h0, h1) if h0 > 0 else h1
                            hcurve = hc
                            if ch.get("mode") != "custom":
                                hnarrow, hgrad = _preset(ch.get("preset", NORMAL))[5], _preset(ch.get("preset", NORMAL))[3]
                        else:
                            # Local size must never be clamped by a coarser global MeshSizeMin
                            eff_h = min(h1, h0) if (h0 > 0 and h1 > 0) else (h1 if h1 > 0 else h0)
                            if eff_h > 0:
                                hmin = min(hmin, eff_h)
                            if hc > 0:
                                hcurve = min(hcurve, hc)
                            local.append((ch.get("scope"), ch.selection, h1))
                    elif ch.kind == "mesh.fquad":
                        recombine = True
                    elif ch.kind == "mesh.mapped":
                        mapped.append(ch.selection)
                    elif ch.kind == "mesh.distribution":
                        dists.append((ch.selection, int(ch.get("n", 10)), ch))
                    elif ch.kind == "mesh.bl":
                        layers_bl.append(ch)
            if layers_bl and (sd != 2 or mn.get("mesher", "gmsh") == "elmergrid"):
                raise GeometryError(f"{layers_bl[0].label}: boundary layers are available for Gmsh meshes of 2D and "
                                    "2D axisymmetric models")
            if mn.get("mesher", "gmsh") == "elmergrid":    # structured mesh of the same geometry, same numbering
                from . import elmergrid
                res = elmergrid.mesh(self, gb, geo, hmax, order, progress)
                res.stats["time"] = time.time() - t0
                return res
            curve_pts = int(mn.get("curve_pts", 0) or 0)
            if curve_pts > 0:
                # Explicit curvature resolution must not be clamped by a coarse global MeshSizeMin
                hmin = min(hmin, hmax / max(float(curve_pts), 1.0))
            gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(hmin, hmax))
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",
                                  float(curve_pts) if curve_pts > 0 else max(4.0, 2 * math.pi / max(hcurve, 0.05)))
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            algo2 = int(mn.get("algo2", "6"))
            if sd == 3 and algo2 == 8:
                # Frontal-Delaunay for quads (8) crashes or fails on closed curved 3D surfaces (e.g. spheres)
                algo2 = 6
                messages.append("2D algorithm 'Frontal-Delaunay for quads' is for 2D quad meshes; "
                                "using Frontal-Delaunay for 3D surface meshing.")
            gmsh.option.setNumber("Mesh.Algorithm", algo2)
            gmsh.option.setNumber("Mesh.Algorithm3D", int(mn.get("algo3", "1")))
            gmsh.option.setNumber("Mesh.Optimize", 1 if mn.get("optimize", True) else 0)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 0)
            lv = levels_for(sd)
            # resolution of narrow regions = approximate number of element layers across a domain's thinnest
            # side (COMSOL reference manual); below 1 it does not force refinement
            layers = float(hnarrow)
            point_h: dict[int, float] = {}
            for num, tag in geo.tag_of["domain"].items():
                b = geo.bbox_of["domain"][num]
                sides = [b[3] - b[0], b[4] - b[1]] + ([b[5] - b[2]] if sd == 3 else [])
                sides = [s for s in sides if s > 0]
                if not sides or layers <= 0:
                    continue
                hd = min(hmax, min(sides) / layers)
                if hd < hmax * 0.999:
                    pts = gmsh.model.getBoundary([(sd, tag)], combined=False, oriented=False, recursive=True)
                    for pdim, ptag in pts:
                        if pdim == 0:
                            point_h[ptag] = min(point_h.get(ptag, hd), hd)
            for ptag, hp in point_h.items():
                gmsh.model.mesh.setSize([(0, ptag)], hp)
            growth = max(1.01, float(hgrad))
            fields = []

            def grow_from(dim, tags, h):
                """COMSOL's maximum element growth rate: h(d) = h + (g - 1) d away from the sized entities."""
                fd = gmsh.model.mesh.field.add("Distance")
                key = {0: "PointsList", 1: "CurvesList", 2: "SurfacesList"}.get(dim)
                if key is None:
                    return
                gmsh.model.mesh.field.setNumbers(fd, key, list(tags))
                if dim > 0:
                    gmsh.model.mesh.field.setNumber(fd, "Sampling", 200)
                fm = gmsh.model.mesh.field.add("MathEval")
                gmsh.model.mesh.field.setString(fm, "F", f"{h!r} + {growth - 1!r}*F{fd}")
                fields.append(fm)

            for ptag, hp in point_h.items():
                grow_from(0, [ptag], hp)
            for scope, sel, h in local:
                if sel is None:
                    continue
                level = scope
                dim = lv.get(level)
                if dim is None:
                    continue
                nums = sel.resolve(geo.numbers.get(level, []))
                dts = [(dim, geo.tag_of[level][n]) for n in nums]
                pts = gmsh.model.getBoundary(dts, combined=False, oriented=False, recursive=True) if dim > 0 else dts
                gmsh.model.mesh.setSize(list({p for p in pts if p[0] == 0}), h)
                if dim == sd:                       # a domain: refine inside it, grow outward from its boundary
                    bnd = gmsh.model.getBoundary(dts, combined=True, oriented=False)
                    grow_from(sd - 1, [t for _d, t in bnd], h)
                    fc = gmsh.model.mesh.field.add("Constant")
                    gmsh.model.mesh.field.setNumber(fc, "VIn", h)
                    gmsh.model.mesh.field.setNumber(fc, "VOut", 1e22)
                    gmsh.model.mesh.field.setNumbers(fc, {2: "SurfacesList", 3: "VolumesList"}[sd], [t for _d, t in dts])
                    fields.append(fc)
                else:
                    grow_from(dim, [t for _d, t in dts], h)
            if fields:
                fmin = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
                gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
                gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            for sel, n, dn in dists:
                if sel is None:
                    continue
                level = "edge" if sd == 3 else "boundary"
                nums = sel.resolve(geo.numbers.get(level, []))
                kind, coef = _distribution(n, gb.N(dn, "ratio") if str(dn.get("ratio", "1")).strip() else 1.0,
                                           dn.get("method", "geometric"), dn.get("symmetric", False), dn.get("reverse", False))
                for num in nums:
                    gmsh.model.mesh.setTransfiniteCurve(geo.tag_of[level][num], n + 1, kind, coef)
            for sel in mapped:
                doms = sel.resolve(geo.numbers["domain"]) if sel is not None else geo.numbers["domain"]
                for num in doms:
                    tag = geo.tag_of["domain"][num]
                    gmsh.model.mesh.setTransfiniteSurface(tag)
                    gmsh.model.mesh.setRecombine(2, tag)
            if recombine and sd == 2:
                for num, tag in geo.tag_of["domain"].items():
                    gmsh.model.mesh.setRecombine(2, tag)
            bl_info = []
            for bn in layers_bl:
                nums = bn.selection.resolve(geo.numbers["boundary"]) if bn.selection is not None else []
                if not nums:
                    continue
                nl = int(bn.get("n", 8))
                r = gb.N(bn, "stretch") if str(bn.get("stretch", "1.2")).strip() else 1.2
                if nl < 1 or not r >= 1.0:
                    raise GeometryError(f"{bn.label}: at least one layer and a stretching factor of 1 or more")
                h1 = gb.L(bn, "h1") if bn.get("first") == "manual" else hmax / 20 * gb.N(bn, "adjust")
                if not h1 > 0:
                    raise GeometryError(f"{bn.label}: the first layer needs a positive thickness")
                sizes = boundary_layer_sizes(nl, r, h1)
                if h1 < hmin:                              # the minimum element size must not clip the layers
                    hmin = h1
                    gmsh.option.setNumber("Mesh.MeshSizeMin", hmin)
                fb = gmsh.model.mesh.field.add("BoundaryLayer")
                curves = [geo.tag_of["boundary"][b] for b in nums]
                gmsh.model.mesh.field.setNumbers(fb, "CurvesList", curves)
                # the layers' end points: without them gmsh 4.15 joins layer nodes to far boundaries (elements
                # half the domain long); with them every element stays local
                ends = sorted({t for c in curves for _d, t in gmsh.model.getBoundary([(1, c)], oriented=False)})
                gmsh.model.mesh.field.setNumbers(fb, "PointsList", ends)
                gmsh.model.mesh.field.setNumber(fb, "Size", h1)
                gmsh.model.mesh.field.setNumber(fb, "Ratio", r)
                gmsh.model.mesh.field.setNumber(fb, "NbLayers", nl)
                gmsh.model.mesh.field.setNumber(fb, "Thickness", sum(sizes) * (1 + 1e-9))
                gmsh.model.mesh.field.setNumber(fb, "Quads", 1)
                gmsh.model.mesh.field.setAsBoundaryLayer(fb)
                bl_info.append({"node": bn.tag, "boundaries": nums, "first": h1 * geo.scale, "layers": nl,
                                "stretch": r, "thickness": sum(sizes) * geo.scale})
            if progress:
                progress(0.2, "Generating mesh")
            try:
                gmsh.model.mesh.generate(sd)
            except Exception as exc:
                raise GeometryError(f"Meshing failed: {exc}") from exc
            if order == 2:
                if progress:
                    progress(0.7, "Creating second-order elements")
                gmsh.model.mesh.setOrder(2)
            if progress:
                progress(0.8, "Extracting mesh")
            res = self._extract(geo, order)
            if messages:
                res.messages.extend(messages)
            if bl_info:
                res.stats["boundary_layers"] = bl_info
        res.stats["time"] = time.time() - t0
        return res

    def _extract(self, geo: GeometryResult, order: int) -> MeshResult:
        import gmsh
        sd = geo.sdim
        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        ntags = ntags.astype(np.int64)
        idx = np.full(int(ntags.max()) + 1 if len(ntags) else 1, -1, dtype=np.int64)
        idx[ntags] = np.arange(len(ntags))
        xyz = ncoords.reshape(-1, 3).copy()
        res = MeshResult(sd, geo.unit, geo.scale, xyz, geometry=geo, order=order)
        qual_all = []
        n_bulk = 0
        type_counts: dict[str, int] = {}
        for num, tag in geo.tag_of["domain"].items():
            blocks = []
            qs = []
            types, etags, conns = gmsh.model.mesh.getElements(sd, tag)
            for t, et, c in zip(types, etags, conns):
                t = int(t)
                if t not in GMSH_TO_ELMER:
                    continue
                nper = gmsh.model.mesh.getElementProperties(t)[3]
                conn = idx[c.astype(np.int64)].reshape(-1, nper)
                blocks.append((t, conn))
                n_bulk += len(conn)
                name = gmsh.model.mesh.getElementProperties(t)[0]
                type_counts[name] = type_counts.get(name, 0) + len(conn)
                try:
                    q = np.asarray(gmsh.model.mesh.getElementQualities(et, "minSICN"))
                    qs.append(q)
                except Exception:
                    pass
            res.bulk[num] = blocks
            if qs:
                res.quality[num] = np.concatenate(qs)
                qual_all.append(res.quality[num])
        bdim = sd - 1
        n_bnd = 0
        for num, tag in geo.tag_of["boundary"].items():
            if not geo.adj_up["boundary"].get(num):
                continue
            blocks = []
            types, _, conns = gmsh.model.mesh.getElements(bdim, tag)
            for t, c in zip(types, conns):
                t = int(t)
                if t not in GMSH_TO_ELMER:
                    continue
                nper = gmsh.model.mesh.getElementProperties(t)[3]
                conn = idx[c.astype(np.int64)].reshape(-1, nper)
                blocks.append((t, conn))
                n_bnd += len(conn)
            res.bnd[num] = blocks
        for num, tag in geo.tag_of.get("point", {}).items():      # geometry vertices -> mesh node index
            try:
                pt, _c, _p = gmsh.model.mesh.getNodes(0, tag)
                if len(pt):
                    res.point_nodes[num] = int(idx[int(pt[0])])
            except Exception:
                pass
        q = np.concatenate(qual_all) if qual_all else np.zeros(0)
        res.stats.update({
            "nodes": len(xyz), "elements": n_bulk, "boundary_elements": n_bnd, "types": type_counts,
            "min_quality": float(q.min()) if q.size else float("nan"),
            "avg_quality": float(q.mean()) if q.size else float("nan"),
            "order": order,
        })
        if n_bulk == 0:
            raise GeometryError("The mesh has no domain elements (is the geometry empty?)")
        return res


def build_mesh(model: Model, overrides=None, progress=None, inst=None, order: int | None = None) -> MeshResult:
    """Mesh the component; *inst* is the Elmer installation for the ElmerGrid mesher (found when None), *order* an element
    order that overrides the one of the Mesh node."""
    return Mesher(model, overrides, inst).run(progress, order)


class MeshCancelled(RuntimeError):
    """Raised when a mesh build is cancelled by the user."""


def _terminate_process_tree(proc: subprocess.Popen):
    """Terminate *proc* and any child processes (e.g. ElmerGrid), falling back to force kill."""
    if proc is None or proc.poll() is not None:
        return
    try:
        import psutil
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for ch in children:
            try:
                ch.terminate()
            except psutil.Error:
                pass
        try:
            parent.terminate()
        except psutil.Error:
            pass
        _gone, alive = psutil.wait_procs(children + [parent], timeout=2.0)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
        return
    except Exception:
        pass
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass


def _worker_command(req_path: str, res_path: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--mesh-worker", req_path, res_path]
    # Run through package __main__ so MeshResult is always pickled under elmerstudio.core.meshing (never __main__)
    return [sys.executable, "-m", "elmerstudio", "--mesh-worker", req_path, res_path]


class MeshRunner:
    """Runs meshing in an isolated child process so long-running Gmsh or ElmerGrid builds can be cancelled cleanly."""

    def __init__(self, model: Model, overrides=None, inst=None):
        self.model = model
        self.overrides = overrides
        self.inst = inst
        self._proc: subprocess.Popen | None = None
        self._cancelled = False
        self._lock = threading.Lock()

    def stop(self):
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is not None:
            _terminate_process_tree(proc)

    def run(self, progress=None) -> MeshResult:
        with self._lock:
            if self._cancelled:
                raise MeshCancelled("Meshing stopped by the user.")
        comp = self.model.component
        payload = {
            "model": self.model.to_dict(),
            "comp_tag": comp.tag if comp is not None else None,
            "overrides": self.overrides,
            "elmer_home": self.inst.home if self.inst is not None else None,
        }
        with tempfile.TemporaryDirectory(prefix="es_mesh_") as tmp:
            req_path = os.path.join(tmp, "request.pkl")
            res_path = os.path.join(tmp, "result.pkl")
            with open(req_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            cmd = _worker_command(req_path, res_path)
            env = os.environ.copy()
            # Ensure development checkouts resolve the current package tree even if cwd is tmp
            pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if not getattr(sys, "frozen", False):
                prev = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = pkg_root + (os.pathsep + prev if prev else "")
            proc = subprocess.Popen(
                cmd,
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            with self._lock:
                self._proc = proc
                cancelled = self._cancelled
            if cancelled:
                _terminate_process_tree(proc)
                raise MeshCancelled("Meshing stopped by the user.")
            try:
                while proc.poll() is None:
                    with self._lock:
                        if self._cancelled:
                            _terminate_process_tree(proc)
                            raise MeshCancelled("Meshing stopped by the user.")
                    time.sleep(0.05)
                _out, err = proc.communicate()
            finally:
                with self._lock:
                    self._proc = None
            with self._lock:
                if self._cancelled:
                    raise MeshCancelled("Meshing stopped by the user.")
            if not os.path.isfile(res_path):
                tail = (err or b"").decode("utf-8", errors="replace").strip().splitlines()[-6:]
                detail = " / ".join(ln.strip() for ln in tail if ln.strip()) or f"exit code {proc.returncode}"
                raise GeometryError(f"Meshing worker terminated unexpectedly: {detail}")
            with open(res_path, "rb") as f:
                out = pickle.load(f)
            if not out.get("ok"):
                err_msg = out.get("error", "Meshing failed")
                if out.get("error_type") == "GeometryError":
                    raise GeometryError(err_msg)
                raise RuntimeError(err_msg)
            return out["result"]


def run_mesh_worker(req_path: str, res_path: str) -> int:
    """Entry point executed inside the isolated meshing subprocess."""
    try:
        with open(req_path, "rb") as f:
            req = pickle.load(f)
        model = Model.from_dict(req["model"])
        comp_tag = req.get("comp_tag")
        comp = model.by_tag(comp_tag) if comp_tag else model.component
        inst = None
        if req.get("elmer_home"):
            from .elmer import find_elmer
            inst = find_elmer(req["elmer_home"])
        if comp is not None:
            with model.scoped(comp):
                res = build_mesh(model, overrides=req.get("overrides"), inst=inst)
        else:
            res = build_mesh(model, overrides=req.get("overrides"), inst=inst)
        out = {"ok": True, "result": res}
    except Exception as exc:
        out = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
    tmp_res = res_path + ".tmp"
    with open(tmp_res, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_res, res_path)
    return 0
