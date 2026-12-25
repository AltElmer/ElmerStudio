"""From the solver's polynomials to Elmer Studio's results.

The solver has no mesh and none is made for it.  To draw a finished solution, VTK needs triangles, so the parts are
triangulated once, finely, with curved edges on the exact outline, and the polynomials are evaluated at the corners and
edge middles.  This triangulation has nothing to do with the accuracy of the solution and does not depend on the
model's Mesh node.  Every domain keeps nodes of its own: a flux or stress that jumps between two materials jumps in the
picture as well.
"""
from __future__ import annotations

import math
import os

import numpy as np

from ... import units
from ...geometry import GeometryBuilder, apply_named_selections
from ...gmsh_session import session
from ...meshing import Mesher
from ...results import Topology, topology_to_npz
from .step import write_domain

EPS0 = units.CONSTANTS["epsilon0_const"]
TARGET = {2: 9000, 3: 24000}                # triangles or tetrahedra for the whole picture
PER_TURN = {2: 60, 3: 36}                   # elements on a full circle


def prepare(model, overrides, folder, domains=None):
    """Build the geometry once: write a STEP file per domain into *folder* (None: do not) and triangulate for drawing.
    Returns (GeometryResult, MeshResult with separate nodes per domain)."""
    import gmsh
    with session("pdae"):
        mesher = Mesher(model, overrides)
        geo = GeometryBuilder(model, mesher.geom_node, overrides).build(display=False)
        apply_named_selections(model, geo)
        if folder is not None:
            for d in (geo.numbers["domain"] if domains is None else domains):
                with _quiet():
                    write_domain(geo, d, os.path.join(folder, f"domain{d}.step"))
        mesh = _triangulate(mesher, geo, gmsh)
    return geo, mesh


def geometry_only(model, overrides=None):
    with session("pdae"):
        geo = GeometryBuilder(model, model.component.child("geometry"), overrides).build(display=False)
        apply_named_selections(model, geo)
        return geo


class _quiet:
    """OpenCASCADE prints statistics of every STEP file it writes straight to the process's standard output, which would
    mix with what the headless command prints."""

    def __enter__(self):
        self.saved = None
        try:
            import sys
            if sys.stdout is not None:
                sys.stdout.flush()
            self.saved = os.dup(1)
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, 1)
            os.close(null)
        except (OSError, ValueError, AttributeError):         # a windowed application has no standard output
            pass

    def __exit__(self, *exc):
        if self.saved is not None:
            os.dup2(self.saved, 1)
            os.close(self.saved)


def _triangulate(mesher, geo, gmsh):
    sd = geo.sdim
    size = {d: geo.measure["domain"][d] / geo.scale ** sd for d in geo.numbers["domain"]}
    dens = 0.43 if sd == 2 else 0.12                    # area of an equilateral triangle, volume of a tetrahedron of side 1
    side = lambda v, n: (v / (dens * n)) ** (1.0 / sd)  # noqa: E731
    h = side(sum(size.values()), TARGET[sd])
    for k, v in {"MeshSizeMax": h, "MeshSizeMin": h / 50, "MeshSizeFromCurvature": PER_TURN[sd], "MeshSizeExtendFromBoundary": 1,
                 "Algorithm": 6, "Algorithm3D": 1, "Optimize": 1, "ElementOrder": 1, "SecondOrderLinear": 0,
                 "HighOrderOptimize": 0}.items():
        gmsh.option.setNumber(f"Mesh.{k}", v)
    fine = {}
    for d, v in size.items():                           # a small part still gets enough triangles of its own
        hd = side(v, TARGET[sd] / 8)
        if hd < h:
            for dim, p in gmsh.model.getBoundary([(sd, geo.tag_of["domain"][d])], combined=False, oriented=False, recursive=True):
                if dim == 0:
                    fine[p] = min(fine.get(p, hd), hd)
    for p, hp in fine.items():
        gmsh.model.mesh.setSize([(0, p)], hp)
    gmsh.model.mesh.generate(sd)
    gmsh.model.mesh.setOrder(2)
    return _separate(mesher._extract(geo, 2), geo)


def _separate(mesh, geo):
    """Give every domain its own copy of the nodes on the boundaries it shares."""
    nodes, start, new = [], 0, {}
    for d, blocks in mesh.bulk.items():
        mine = np.unique(np.concatenate([c.ravel() for _t, c in blocks])) if blocks else np.zeros(0, int)
        at = np.full(len(mesh.nodes), -1, dtype=np.int64)
        at[mine] = start + np.arange(len(mine))
        new[d] = at
        mesh.bulk[d] = [(t, at[c]) for t, c in blocks]
        nodes.append(mesh.nodes[mine])
        start += len(mine)
    for b, blocks in mesh.bnd.items():
        owner = new[geo.adj_up["boundary"][b][0]]
        mesh.bnd[b] = [(t, owner[c]) for t, c in blocks]
    points = {}
    for p, n in mesh.point_nodes.items():
        i = next((int(at[n]) for at in new.values() if at[n] >= 0), None)
        if i is not None:
            points[p] = i
    mesh.point_nodes = points
    mesh.nodes = np.concatenate(nodes)
    mesh.stats["nodes"] = len(mesh.nodes)
    return mesh


def domain_nodes(mesh) -> dict[int, np.ndarray]:
    return {d: np.unique(np.concatenate([c.ravel() for _t, c in blocks])) for d, blocks in mesh.bulk.items() if blocks}


# --------------------------------------------------------------------------- fields
def _names(plan, d, xyz, t, values) -> dict:
    """What an expression of the model can use on domain *d*: coordinates in SI, time and the unknowns."""
    out = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
    if plan.ctx.axi:
        out.update(r=xyz[:, 0], z=xyz[:, 1])
    if t is not None:
        out["t"] = t
    for u in plan.unknowns:
        if u.domain == d and u.pid != "acpr":
            out[u.sym] = values[u.name][:, 0] + u.ref
    return out


def fields(plan, mesh, values, frame: int = 0) -> dict[str, np.ndarray]:
    """The arrays of one frame on the nodes of *mesh*, under the names Elmer's results have."""
    n, sd, L, ctx = len(mesh.nodes), mesh.sdim, plan.scale, plan.ctx
    out: dict[str, np.ndarray] = {}
    xyz = mesh.nodes * L

    def put(name, idx, v):
        v = np.asarray(v, float)
        a = out.setdefault(name, np.full((n,) + v.shape[1:], np.nan))
        a[idx] = v

    def grad(v):
        g = np.zeros((len(v), 3))
        g[:, :sd] = v[:, 1:1 + sd] / L
        return g

    t = plan.times[frame + 1] if plan.times else None               # as Elmer: the start itself is not a frame
    for d, idx in domain_nodes(mesh).items():
        mine = [u for u in plan.unknowns if u.domain == d]
        if not mine:
            continue
        vals = {u.name: values[u.name][frame] for u in mine}
        names = _names(plan, d, xyz[idx], t, vals)
        num = lambda v: np.broadcast_to(np.asarray(ctx.numeric(v, names) if v is not None and not isinstance(v, (int, float))  # noqa: E731,B023
                                                   else (v or 0.0), float), (len(idx),))
        for tag in dict.fromkeys(u.physics for u in mine):
            us = [u for u in mine if u.physics == tag]
            law, pid, v0 = plan.laws[tag, d], us[0].pid, vals[us[0].name]
            if pid in ("ht", "tds", "ec", "es", "pde"):
                value, g = v0[:, 0] + us[0].ref, grad(v0)
                flux = -num(law["k"])[:, None] * g
                if pid == "ht":
                    put("temperature", idx, value)
                    put("temperature flux", idx, flux)
                elif pid == "es":
                    put("potential", idx, value)
                    put("electric field", idx, -g)
                    put("electric flux", idx, EPS0 * flux)
                    put("electric energy density", idx, 0.5 * EPS0 * num(law["k"]) * np.sum(g * g, axis=1))
                elif pid == "ec":
                    put("potential", idx, value)
                    put("volume current", idx, flux)
                    put("joule heating", idx, num(law["k"]) * np.sum(g * g, axis=1))
                else:
                    name = array_name(ctx, tag)
                    put(name, idx, value)
                    put(f"{name} flux", idx, flux)
            elif pid == "acpr":
                put("pressure wave", idx, np.column_stack([vals[u.name][:, 0] for u in us]))
            else:
                U = np.zeros((len(idx), 3))
                for u in us:
                    U[:, u.comp] = vals[u.name][:, 0]
                put("displacement", idx, U)
                s = stress(law, np.array([grad(vals[u.name]) for u in us]), num, names, sd)
                put("stress", idx, s)
                put("vonmises", idx, von_mises(s))
    for src, name in (("temperature flux", "temperature normal flux"), ("volume current", "normal current density"),
                      ("electric flux", "normal electric flux"),
                      *((f"{array_name(ctx, p.tag)} flux", f"{array_name(ctx, p.tag)} normal flux")
                        for p in ctx.active if p.kind == "physics.tds")):
        if src in out:
            out[name] = _normal(mesh, out[src])
    return out


def array_name(ctx, tag: str) -> str:
    """The name of the results array of an interface that names its own variable (species, coefficient form PDE)."""
    from ...physics import instance_variable
    return instance_variable(next(p for p in ctx.active if p.tag == tag))[1].lower()


def stress(law, G, num, names, sd) -> np.ndarray:
    """xx yy zz xy yz xz from the displacement gradients G[i, node, j]."""
    E, nu = num(law["E"]), num(law["nu"])
    e = np.zeros((G.shape[1], 3, 3))
    for i in range(sd):
        for j in range(sd):
            e[:, i, j] += 0.5 * G[i, :, j]
            e[:, j, i] += 0.5 * G[i, :, j]
    th = num(law["alpha"]) * (names["T"] - num(law["Tref"])) if law.get("alpha") is not None else np.zeros(len(e))
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    if law["plane_stress"]:
        e[:, 2, 2] = (-nu * (e[:, 0, 0] + e[:, 1, 1]) + (1 + nu) * th) / (1 - nu)
    s = 2 * mu[:, None, None] * e
    p = lam * np.trace(e, axis1=1, axis2=2) - (3 * lam + 2 * mu) * th
    for i in range(3):
        s[:, i, i] += p
    if law["plane_stress"]:
        s[:, 2, 2] = 0.0
    return np.column_stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2], s[:, 0, 1], s[:, 1, 2], s[:, 0, 2]])


def von_mises(s) -> np.ndarray:
    a, b, c, d, e, f = s.T
    return np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f))


def _normal(mesh, flux) -> np.ndarray:
    """flux . n on the outer nodes (n outward from the domain whose nodes the boundary uses); a node in a corner takes
    the mean of its sides.  Integrals over a boundary come from the solver itself (meta "exact")."""
    n, sd = len(mesh.nodes), mesh.sdim
    middle = np.zeros((n, 3))                            # a point inside the domain, seen from its boundary nodes
    count = np.zeros(n)
    for blocks in mesh.bulk.values():
        for _t, c in blocks:
            m = mesh.nodes[c].mean(axis=1)
            for k in range(c.shape[1]):
                np.add.at(middle, c[:, k], m)
                np.add.at(count, c[:, k], 1)
    middle /= np.maximum(count, 1)[:, None]
    total, hits = np.zeros(n), np.zeros(n)
    for blocks in mesh.bnd.values():
        for _t, c in blocks:
            P = mesh.nodes[c]
            if sd == 2:
                # derivative of the quadratic edge at its nodes: start, end, middle
                p, q, m = P[:, 0], P[:, 1], P[:, 2] if c.shape[1] > 2 else 0.5 * (P[:, 0] + P[:, 1])
                tang = np.stack([4 * m - 3 * p - q, 3 * q + p - 4 * m, q - p], axis=1)[:, :c.shape[1]]
                nor = np.stack([tang[..., 1], -tang[..., 0], np.zeros(tang.shape[:2])], axis=2)
            else:
                nor = np.repeat(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, None], c.shape[1], axis=1)
            nor /= np.maximum(np.linalg.norm(nor, axis=2, keepdims=True), 1e-300)
            out = np.sum(nor * (P - middle[c]), axis=(1, 2)) >= 0
            nor[~out] *= -1
            v = np.sum(nor * flux[c], axis=2)
            np.add.at(total, c.ravel(), v.ravel())
            np.add.at(hits, c.ravel(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hits > 0, total / hits, np.nan)


def write_frame(mesh, arrays: dict, path: str):
    g = Topology(mesh_result=mesh).bulk_grid()
    g.points = mesh.nodes * mesh.scale                  # SI, as Elmer writes
    for k, v in arrays.items():
        g.point_data[k] = np.asarray(v, float)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    g.save(path, binary=True)


def save_topology(mesh, path):
    topology_to_npz(mesh, path)


def catalog(plan) -> list[tuple]:
    """Results entries of this solution that Elmer's catalog does not have."""
    from ...physics import instance_variable, physics_def
    out = []
    for ph in plan.ctx.active:
        pid, t = physics_def(ph.kind).id, ph.tag
        if pid == "ht":
            out.append((f"{t}.ndflux", "temperature normal flux", None, "Normal conductive heat flux (outward)", "W/m^2", "scalar"))
        elif pid == "ec":
            out.append((f"{t}.nJ", "normal current density", None, "Normal current density (outward)", "A/m^2", "scalar"))
        elif pid == "es":
            out.append((f"{t}.nD", "normal electric flux", None, "Normal electric displacement (outward)", "C/m^2", "scalar"))
        elif pid == "tds":
            sym, v = instance_variable(ph)[0], instance_variable(ph)[1].lower()
            if v != "concentration":
                out += [(sym, v, None, f"Concentration {sym}", "mol/m^3", "scalar"),
                        (f"{t}.tflux", f"{v} flux", "vec", f"Diffusive flux of {sym}", "mol/(m^2*s)", "vector"),
                        (f"{t}.tfluxMag", f"{v} flux", "mag", f"Diffusive flux magnitude of {sym}", "mol/(m^2*s)", "scalar")]
            out.append((f"{t}.ndflux", f"{v} normal flux", None, f"Normal diffusive flux of {sym} (outward)", "mol/(m^2*s)", "scalar"))
        elif pid == "pde":
            v = instance_variable(ph)[1].lower()
            out += [(f"{t}.flux", f"{v} flux", "vec", f"Flux -c grad {v}", "1", "vector"),
                    (f"{t}.fluxMag", f"{v} flux", "mag", f"Flux magnitude |c grad {v}|", "1", "scalar")]
    return out


def turn(v: float) -> float:
    """Eigenfrequency (Hz) of omega^2."""
    return math.sqrt(abs(v)) / (2 * math.pi)
