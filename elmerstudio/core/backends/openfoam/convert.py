"""OpenFOAM cell values -> Studio node values, written as the VTU files a Solution reads.

A node on a boundary with a fixed value of the field (wall, inlet, fixed temperature, fixed pressure) takes that
boundary value; where a no-slip wall meets another fixed-velocity boundary the wall wins (as at Elmer's corner
nodes).  Every other node gets a linear least-squares fit to the cell centres around it (at a boundary also the
next layer of cells inward) and to the boundary faces whose value is a physical condition; the fit is exact for a
linear field and second order otherwise.  Pressure goes back from kinematic (p/rho) to Pa.

The heat through the boundaries of fixed temperature is OpenFOAM's own face flux, k (T_face - T_cell)/d per area.  It
is written as nodal loads (the heat that enters at each node, W, or W/m in 2D), the form of Elmer's reaction loads, so
their integral is exactly the flux that the finite volumes balance.
"""
from __future__ import annotations

import os

import numpy as np

from . import dicts
from .case import FoamPlan
from .gmshmesh import WEDGE

# boundary kinds whose face value is fixed, per field
DIRICHLET = {
    "U": {"wall", "inlet_normal", "inlet_field"},
    "p": {"pressure", "pressure_normal", "open"},
    "T": {"temp"},
    "turb": {"wall", "inlet_normal", "inlet_field"},
}
# boundary kinds whose face value is a physical condition and enters the fit (flux, Robin, symmetry, slip)
INFORMATIVE = {
    "U": {"slip", "symmetry"},
    "p": {"symmetry"},
    "T": {"flux", "conv"},
    "turb": {"pressure", "pressure_normal", "open", "slip", "symmetry"},
}


class Converter:
    def __init__(self, P: FoamPlan, pm, specs: dict, topo, point_map: np.ndarray):
        self.P, self.pm, self.specs, self.topo = P, pm, specs, topo
        self.point_map = point_map
        self.sd = P.sdim
        nc = pm.n_cells
        # boundary faces in sample order (after the cells)
        self.bfaces = []
        self.bkind = []
        for b, s in sorted(specs.items()):
            self.bfaces.append(s["faces"])
            self.bkind += [s["kind"]] * len(s["faces"])
        self.bfaces = np.concatenate(self.bfaces) if self.bfaces else np.zeros(0, np.int64)
        self.bkind = np.array(self.bkind)
        node_of = np.full(len(pm.points), -1, np.int64)
        node_of[point_map] = np.arange(len(point_map))
        self._node_of = node_of
        # point -> cells (all points: the wider boundary stencils reach the back plane in 2D), node -> boundary slots
        n = len(point_map)
        self.pcells = [[] for _ in range(len(pm.points))]
        for c, row in enumerate(pm.hexes):
            for p in row:
                self.pcells[p].append(c)
        cells_of = [self.pcells[p] for p in point_map]
        # neighbour cells across internal faces, per axis (the grid is axis-aligned)
        self.nbrs = [dict() for _ in range(3)]
        own, nb = pm.owner[:pm.n_internal], pm.neighbour
        ax = np.argmax(np.abs(pm.face_centres[:pm.n_internal] - pm.cell_centres[own]), axis=1)
        for o, q, a in zip(own, nb, ax):
            self.nbrs[a].setdefault(int(o), []).append(int(q))
            self.nbrs[a].setdefault(int(q), []).append(int(o))
        faces_of = [[] for _ in range(n)]
        for k, f in enumerate(self.bfaces):
            for p in pm.faces[f]:
                j = node_of[p]
                if j >= 0:
                    faces_of[j].append(k)
        self.cells_of, self.faces_of = cells_of, faces_of
        self.ncells = nc
        self._ops: dict = {}
        self.warnings: list[str] = []

    def _operator(self, field: str):
        """(rows, cols, weights): node value = sum of weights * samples (cell values, then boundary face values)."""
        if field in self._ops:
            return self._ops[field]
        pm, sd = self.pm, self.sd
        X = np.vstack([pm.cell_centres, pm.face_centres[self.bfaces]])[:, :sd]
        nodes = self.pm.points[self.point_map][:, :sd]
        tol = 1e-9 * float(np.ptp(pm.points, axis=0).max())
        dirich = DIRICHLET[field]
        rows, cols, wts = [], [], []
        for j in range(len(nodes)):
            fs = self.faces_of[j]
            kinds = self.bkind[fs] if fs else np.array([])
            fixed = [k for k, kd in zip(fs, kinds) if kd in dirich]
            if field == "U":
                walls = [k for k, kd in zip(fs, kinds) if kd == "wall"]
                fixed = walls or fixed
            if fixed:
                idx = np.array(fixed) + self.ncells
                w = np.full(len(idx), 1.0 / len(idx))
            else:
                # the cells around the node, and the boundary faces whose value carries the physics (a zero-gradient
                # face value is a first-order closure, e.g. the pressure at a velocity inlet, and is left out)
                faces = [k + self.ncells for k, kd in zip(fs, kinds) if kd in INFORMATIVE[field]]
                cells = set(self.cells_of[j])
                for _layer in range(2):
                    # a boundary node: its cells lie in one layer along the boundary normal; add the next layer
                    # inward along exactly those axes (never sideways, which would smear the profile)
                    D = X[list(cells) + faces] - nodes[j]
                    flat = [a for a in range(sd) if np.ptp(D[:, a]) <= tol]
                    add = {q for c in cells for a in flat for q in self.nbrs[a].get(c, [])} - cells
                    if not add:
                        break
                    cells |= add
                idx = np.array(sorted(cells) + faces, np.int64)
                D = X[idx] - nodes[j]
                fit = [a for a in range(sd) if np.ptp(D[:, a]) > tol]     # a single cell layer: no slope there
                A = np.hstack([np.ones((len(idx), 1)), D[:, fit] / (np.max(np.abs(D)) or 1.0)])
                w = np.linalg.pinv(A)[0]
            rows.append(np.full(len(idx), j))
            cols.append(idx)
            wts.append(w)
        op = (np.concatenate(rows), np.concatenate(cols), np.concatenate(wts))
        self._ops[field] = op
        return op

    def _apply(self, field, samples):
        r, c, w = self._operator(field)
        n = len(self.point_map)
        if samples.ndim == 1:
            return np.bincount(r, weights=w * samples[c], minlength=n)
        return np.column_stack([np.bincount(r, weights=w * samples[c, i], minlength=n) for i in range(samples.shape[1])])

    def face_values(self, field, cell):
        """Boundary face values implied by each patch's condition (sample order)."""
        out = []
        for b, s in sorted(self.specs.items()):
            kind, cv = s["kind"], cell[s["cells"]]
            if field == "U":
                n = s["normals"]
                un = np.einsum("ij,ij->i", cv, n)[:, None] * n
                v = {"wall": np.zeros_like(cv), "slip": cv - un, "symmetry": cv - un, "pressure": cv, "open": cv,
                     "pressure_normal": un}.get(kind)
                if kind in ("inlet_normal", "inlet_field"):
                    v = s["U"]
            elif field == "p":
                v = s["p"] if kind in DIRICHLET["p"] else cv
            else:
                if kind == "temp":
                    v = s["values"]["T"]
                elif kind == "flux":
                    v = cv + s["values"]["q"] / self.P.k * s["delta"]
                elif kind == "conv":
                    v = s["f"] * s["values"]["Text"] + (1 - s["f"]) * cv
                else:
                    v = cv
            out.append(np.asarray(v, float))
        if not out:
            return np.zeros((0,) + cell.shape[1:])
        return np.concatenate(out)

    def nodal(self, field, cell):
        samples = np.concatenate([cell, self.face_values(field, cell)])
        out = self._apply(field, samples)
        if field == "U":
            self._constrain(out)
        return out

    def _constrain(self, vel):
        """Velocity constraints that hold exactly on the boundary: no normal component on symmetry and slip
        boundaries, no tangential component on a normal-flow outlet (fixed-velocity nodes keep their value)."""
        for j, fs in enumerate(self.faces_of):
            if not fs:
                continue
            kinds = self.bkind[fs]
            if any(k in DIRICHLET["U"] for k in kinds):
                continue
            for k, kd in zip(fs, kinds):
                n = self._face_normal(k)
                if kd in ("slip", "symmetry"):
                    vel[j] -= np.dot(vel[j], n) * n
            for k, kd in zip(fs, kinds):
                if kd == "pressure_normal":
                    n = self._face_normal(k)
                    vel[j] = np.dot(vel[j], n) * n

    def _face_normal(self, k):
        if not hasattr(self, "_bnormals"):
            self._bnormals = np.vstack([s["normals"] for _b, s in sorted(self.specs.items())]) if self.specs \
                else np.zeros((0, 3))
        return self._bnormals[k]

    def convert_time(self, tdir: str) -> dict:
        """Node arrays (SI, Elmer's names) from one time directory."""
        P, nc = self.P, self.pm.n_cells
        out = {}
        if P.physics == "spf":
            U = _read_field(os.path.join(tdir, "U"), 3, nc)
            p = kinematic_pressure(P, tdir, self.pm.cell_centres)
            vel = self.nodal("U", U)
            if self.sd == 2:
                vel[:, 2] = 0.0
            out["velocity"] = vel
            # kinematic -> Pa, and the potential of a uniform volume force, which the solver did not see
            out["pressure"] = self.nodal("p", p) * P.rho + self.pm.points[self.point_map] @ P.force
            if P.turbulence:
                out.update(self._turbulence_fields(tdir))
        else:
            T = _read_field(os.path.join(tdir, "T"), 1, nc)
            out["temperature"] = self.nodal("T", T)
            out["temperature loads"] = self.heat_loads(T)
            out["temperature flux"] = -P.k * self.gradient("T", T)
        return out

    def heat_loads(self, cell) -> np.ndarray:
        """Heat entering through the fixed-temperature faces, shared equally between the nodes of each face."""
        pm, out = self.pm, np.zeros(len(self.point_map))
        depth = 2 * WEDGE if self.P.axi else float(np.ptp(pm.points[:, 2])) if self.sd == 2 else 1.0     # axisymmetric: per radian
        for _b, s in sorted(self.specs.items()):
            if s["kind"] != "temp":
                continue
            area = np.linalg.norm(pm.face_areas[s["faces"]], axis=1)
            q = self.P.k * (s["values"]["T"] - cell[s["cells"]]) / s["delta"] * area / depth
            corners = pm.faces[s["faces"]]
            nodes = self._node_of[corners]                        # 2D: the two corners on the back plane are no nodes
            on = (nodes >= 0) & (corners >= 0)
            np.add.at(out, nodes[on], np.repeat((q / on.sum(axis=1))[:, None], nodes.shape[1], axis=1)[on])
        return out

    def gradient(self, field: str, cell) -> np.ndarray:
        """Nodal gradient: the slope of the least-squares fit to the cells around a node (as in nodal) and to the
        boundary faces whose value is known.  First order at boundaries."""
        pm, sd = self.pm, self.sd
        X = np.vstack([pm.cell_centres, pm.face_centres[self.bfaces]])[:, :sd]
        nodes = pm.points[self.point_map][:, :sd]
        samples = np.concatenate([cell, self.face_values(field, cell)])
        tol = 1e-9 * float(np.ptp(pm.points, axis=0).max())
        known = DIRICHLET[field] | INFORMATIVE[field]
        if not hasattr(self, "_gops"):
            self._gops = []
            for j in range(len(nodes)):
                faces = [k + self.ncells for k in self.faces_of[j] if self.bkind[k] in known]
                cells = set(self.cells_of[j])
                flat = [a for a in range(sd) if np.ptp(X[list(cells)][:, a]) <= tol]
                cells |= {q for c in cells for a in flat for q in self.nbrs[a].get(c, [])}
                idx = np.array(sorted(cells) + faces, np.int64)
                D = X[idx] - nodes[j]
                fit = [a for a in range(sd) if np.ptp(D[:, a]) > tol]
                h = np.max(np.abs(D)) or 1.0
                W = np.zeros((3, len(idx)))
                W[fit] = np.linalg.pinv(np.hstack([np.ones((len(idx), 1)), D[:, fit] / h]))[1:] / h
                self._gops.append((idx, W))
        return np.array([W @ samples[idx] for idx, W in self._gops])

    def nodal_scalar_file(self, path: str, nonnegative: bool = True) -> np.ndarray:
        """Convert an OpenFOAM scalar field (k, epsilon, omega, nut) to node values, using the boundary face values
        that OpenFOAM wrote on each patch when present and the owner cell value otherwise."""
        cell = _read_field(path, 1, self.pm.n_cells)
        bvals = []
        for b, s in sorted(self.specs.items()):
            nf = len(s["faces"])
            v = dicts.read_boundary_field(path, f"bnd{b}", 1, nf)
            bvals.append(cell[s["cells"]] if v is None else v)
        samples = np.concatenate([cell] + bvals) if bvals else cell
        out = self._apply("turb", samples)
        return np.maximum(out, 0.0) if nonnegative else out

    def wall_nodal(self, patch_values: dict[int, np.ndarray]) -> np.ndarray:
        """Area-weighted projection of per-face wall values onto wall nodes; non-wall nodes are NaN."""
        n = len(self.point_map)
        num = np.zeros(n, dtype=float)
        den = np.zeros(n, dtype=float)
        for b, vals in sorted(patch_values.items()):
            s = self.specs.get(b)
            if s is None or len(vals) != len(s["faces"]):
                continue
            fl = s["faces"]
            area = np.linalg.norm(self.pm.face_areas[fl], axis=1)
            corners = self.pm.faces[fl]
            nodes = np.where(corners >= 0, self._node_of[np.where(corners >= 0, corners, 0)], -1)
            on = (corners >= 0) & (nodes >= 0)
            w = np.broadcast_to(area[:, None], corners.shape)
            v = np.broadcast_to(np.asarray(vals, float)[:, None], corners.shape)
            np.add.at(num, nodes[on], (w * v)[on])
            np.add.at(den, nodes[on], w[on])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)

    def _turbulence_fields(self, tdir: str) -> dict:
        """Turbulence node arrays read directly from the fields OpenFOAM wrote (no second formula).

        A missing or unreadable turbulence or post-processing file records a warning and omits only that field.
        """
        P = self.P
        out: dict = {}

        def _read_scalar(fname: str, key: str) -> np.ndarray | None:
            path = os.path.join(tdir, fname)
            if not os.path.isfile(path):
                return None
            try:
                val = self.nodal_scalar_file(path)
                out[key] = val
                return val
            except (OSError, ValueError, IndexError) as exc:
                self.warnings.append(f"OpenFOAM {fname} field could not be read: {exc}")
                return None

        _read_scalar("k", "kinetic energy")
        if P.turbulence == "k_epsilon":
            _read_scalar("epsilon", "kinetic dissipation")
        elif P.turbulence == "k_omega_sst":
            _read_scalar("omega", "specific dissipation")
        nut = _read_scalar("nut", "turbulent viscosity")
        if nut is not None:
            out["turbulent dynamic viscosity"] = P.rho * nut
        wall_bnds = [b for b, s in sorted(self.specs.items()) if s["kind"] == "wall"]
        yp_path = os.path.join(tdir, "yPlus")
        if wall_bnds and os.path.isfile(yp_path):
            try:
                yp_faces = {}
                for b in wall_bnds:
                    v = dicts.read_boundary_field(yp_path, f"bnd{b}", 1, len(self.specs[b]["faces"]))
                    if v is not None:
                        yp_faces[b] = v
                if yp_faces:
                    out["wall yplus"] = self.wall_nodal(yp_faces)
            except (OSError, ValueError, IndexError) as exc:
                self.warnings.append(f"OpenFOAM yPlus field could not be read: {exc}")
        wss_path = os.path.join(tdir, "wallShearStress")
        if wall_bnds and os.path.isfile(wss_path):
            try:
                ut_faces = {}
                for b in wall_bnds:
                    tau = dicts.read_boundary_field(wss_path, f"bnd{b}", 3, len(self.specs[b]["faces"]))
                    if tau is not None:
                        ut_faces[b] = np.sqrt(np.linalg.norm(tau, axis=1))
                if ut_faces:
                    out["friction velocity"] = self.wall_nodal(ut_faces)
            except (OSError, ValueError, IndexError) as exc:
                self.warnings.append(f"OpenFOAM wallShearStress field could not be read: {exc}")
        return out

    def write_vtu(self, arrays: dict, path: str):
        from ...results import Topology
        g = Topology(mesh_result=self.topo).bulk_grid()
        for k, v in arrays.items():
            g.point_data[k] = np.asarray(v, float)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        g.save(path, binary=True)


class MeshConverter(Converter):
    """The same for cells of any shape.  Every node gets a linear fit, weighted by the distance, to the cells around it; where
    they do not span every direction (a boundary node of a layer of quadrilaterals, a corner) the cells behind them join in.
    A node with a fixed value takes the value of the condition at its own place: on a curved boundary the faces are chords, and
    their centres lie inside."""

    SPAN = 0.05                                 # smallest spread of the points of a fit, relative to the largest

    def __init__(self, P: FoamPlan, pm, specs: dict, topo, point_map: np.ndarray):
        self.P, self.pm, self.specs, self.topo, self.point_map = P, pm, specs, topo, point_map
        self.sd, self.ncells, self._ops = P.sdim, pm.n_cells, {}
        self.warnings: list[str] = []
        order = [s for _b, s in sorted(specs.items())]
        self.bfaces = np.concatenate([s["faces"] for s in order]) if order else np.zeros(0, np.int64)
        self.bkind = np.array([s["kind"] for s in order for _ in s["faces"]])
        n = len(point_map)
        node_of = np.full(len(pm.points) + 1, -1, np.int64)       # the last one: the filling -1 of a short face
        node_of[point_map] = np.arange(n)
        self._node_of = node_of
        ni, nf = pm.n_internal, len(pm.faces)
        face = np.concatenate([np.arange(nf), np.arange(ni)])
        cell = np.concatenate([pm.owner, pm.neighbour])
        nodes = node_of[pm.faces[face]]
        j = nodes >= 0
        pairs = np.unique(nodes[j] * self.ncells + np.repeat(cell[:, None], nodes.shape[1], axis=1)[j])
        self.around = pairs // self.ncells, pairs % self.ncells    # (node, cell) of every cell that touches a node
        bn = node_of[pm.faces[self.bfaces]]
        j = bn >= 0
        self.at_faces = bn[j], np.repeat(np.arange(len(self.bfaces))[:, None], bn.shape[1], axis=1)[j]
        self.faces_of = [[] for _ in range(n)]
        for a, k in zip(*(x.tolist() for x in self.at_faces)):
            self.faces_of[a].append(k)
        # the cells behind every cell, one after the other
        a, b = np.concatenate([pm.owner[:ni], pm.neighbour]), np.concatenate([pm.neighbour, pm.owner[:ni]])
        o = np.argsort(a, kind="stable")
        self._next, self._first = b[o], np.searchsorted(a[o], np.arange(self.ncells + 1))
        self._X = np.vstack([pm.cell_centres] + [s["centres"] for s in order])[:, :self.sd]
        self._nodes = pm.points[point_map][:, :self.sd]

    def _behind(self, node, cell):
        """The pairs (node, cell) together with the neighbours of the cells."""
        cnt = self._first[cell + 1] - self._first[cell]
        idx = np.repeat(self._first[cell] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())
        got = np.unique(np.concatenate([node * self.ncells + cell, np.repeat(node, cnt) * self.ncells + self._next[idx]]))
        return got // self.ncells, got % self.ncells

    def _fit(self, todo: np.ndarray, extra):
        """(node, sample, weights (N, 1 + dim)) of the linear fits at the nodes *todo*: the value, then the gradient.  *extra*:
        (node, sample) pairs besides the cells."""
        n, sd = len(self._nodes), self.sd
        out = []
        pick = todo[self.around[0]]
        node, cell = self.around[0][pick], self.around[1][pick]
        for layer in range(4):
            keep = todo[extra[0]]
            r, c = np.concatenate([node, extra[0][keep]]), np.concatenate([cell, extra[1][keep]])
            D = self._X[c] - self._nodes[r]
            dist = np.linalg.norm(D, axis=1)
            size = np.zeros(n)
            np.maximum.at(size, r, dist)
            D = D / size[r][:, None]
            w = 1 / np.maximum(dist / size[r], 1e-3) ** 2
            R = np.column_stack([np.ones(len(r)), D])
            A = np.zeros((n, sd + 1, sd + 1))
            for a in range(sd + 1):
                for b in range(a, sd + 1):
                    A[:, a, b] = A[:, b, a] = np.bincount(r, w * R[:, a] * R[:, b], n)
            total = np.where(A[:, 0, 0] > 0, A[:, 0, 0], 1)
            mean = A[:, 0, 1:] / total[:, None]
            cov = A[:, 1:, 1:] / total[:, None, None] - mean[:, :, None] * mean[:, None, :]
            ev = np.linalg.eigvalsh(cov)
            good = todo & ((ev[:, 0] > self.SPAN ** 2 * ev[:, -1]) | (layer == 3)) & (A[:, 0, 0] > 0)
            inv = np.zeros_like(A)
            inv[good] = np.linalg.pinv(A[good], rcond=1e-10, hermitian=True)
            on = good[r]
            W = np.einsum("ijk,ik->ij", inv[r[on]], R[on]) * w[on][:, None]
            W[:, 1:] /= size[r[on]][:, None]
            out.append((r[on], c[on], W))
            todo = todo & ~good
            if not todo.any() or layer == 3:
                break
            on = todo[node]
            node, cell = self._behind(node[on], cell[on])
        return tuple(np.concatenate(x) for x in zip(*out))

    def _known(self, kinds) -> tuple:
        """(node, sample) of the boundary faces with a condition of *kinds*."""
        node, k = self.at_faces
        on = np.isin(self.bkind[k], list(kinds)) if len(k) else np.zeros(0, bool)
        return node[on], k[on] + self.ncells

    def _operator(self, field: str):
        if field not in self._ops:
            n = len(self._nodes)
            node, k = self._known(DIRICHLET[field])
            if field == "U":                                      # where a wall meets another one, the wall wins
                wall = np.zeros(n, bool)
                wall[self._known({"wall"})[0]] = True
                on = ~wall[node] | (self.bkind[k - self.ncells] == "wall")
                node, k = node[on], k[on]
            w = 1 / np.bincount(node, minlength=n)[node]          # replaced by the condition itself in nodal()
            todo = np.ones(n, bool)
            todo[node] = False
            r, c, W = self._fit(todo, self._known(INFORMATIVE[field]))
            self._ops[field] = np.concatenate([node, r]), np.concatenate([k, c]), np.concatenate([w, W[:, 0]])
        return self._ops[field]

    def _node_normals(self, s) -> tuple:
        """(nodes, unit normals) of a boundary: the mean normal of its faces around each node."""
        corners, N = self._node_of[self.pm.faces[s["faces"]]], np.zeros((len(self._nodes), 3))
        for j in range(corners.shape[1]):
            has = corners[:, j] >= 0
            np.add.at(N, corners[has, j], s["normals"][has])
        on = np.unique(corners[corners >= 0])
        return on, N[on] / np.linalg.norm(N[on], axis=1)[:, None]

    def _constrain(self, vel):
        given = np.zeros(len(vel), bool)
        given[self._known(DIRICHLET["U"])[0]] = True
        for kinds in (("slip", "symmetry"), ("pressure_normal",)):
            # up to three normals per node; boundaries that continue each other smoothly (the arcs of a circle) share one
            normals = np.zeros((3, len(vel), 3))
            for _b, s in sorted(self.specs.items()):
                if s["kind"] not in kinds:
                    continue
                on, N = self._node_normals(s)
                for known in normals:
                    size = np.linalg.norm(known[on], axis=1)
                    fits = (size == 0) | (np.einsum("ij,ij->i", known[on], N) > 0.8 * size)
                    known[on[fits]] += N[fits]
                    on, N = on[~fits], N[~fits]
            for known in normals:
                on = np.nonzero(~given & (np.linalg.norm(known, axis=1) > 0))[0]
                N = known[on] / np.linalg.norm(known[on], axis=1)[:, None]
                along = np.einsum("ij,ij->i", vel[on], N)[:, None] * N
                vel[on] = along if kinds == ("pressure_normal",) else vel[on] - along

    def _prescribed(self, field: str, out: np.ndarray):
        """The fixed values at the nodes of their boundaries (the mean where two boundaries meet; a wall wins)."""
        P, n = self.P, len(self._nodes)
        xyz = self.pm.points[self.point_map]
        total, count, wall = np.zeros((n, 3 if field == "U" else 1)), np.zeros(n), np.zeros(n, bool)
        for _b, s in sorted(self.specs.items()):
            kind = s["kind"]
            if kind not in DIRICHLET[field]:
                continue
            corners = self._node_of[self.pm.faces[s["faces"]]]
            on = np.unique(corners[corners >= 0])
            v = {k: P.values(e, xyz[on]) for k, e in s["expr"].items()}
            if kind == "wall":
                wall[on] = True
                continue
            if kind == "inlet_normal":
                value = -v["U0"][:, None] * self._node_normals(s)[1]
            elif kind == "inlet_field":
                value = np.column_stack([v[c] for c in "xyz"])
            else:
                value = (v["T"] if field == "T" else (v["p"] - xyz[on] @ P.force) / P.rho)[:, None]
            total[on] += value
            count[on] += 1
        on = count > 0
        mean = total[on] / count[on][:, None]
        out[on] = mean if field == "U" else mean[:, 0]
        if field == "U":
            out[wall] = 0.0

    def nodal(self, field, cell):
        out = self._apply(field, np.concatenate([cell, self.face_values(field, cell)]))
        self._prescribed(field, out)
        if field == "U":
            self._constrain(out)
        return out

    def gradient(self, field: str, cell) -> np.ndarray:
        samples = np.concatenate([cell, self.face_values(field, cell)])
        if not hasattr(self, "_slopes"):
            self._slopes = self._fit(np.ones(len(self._nodes), bool), self._known(DIRICHLET[field] | INFORMATIVE[field]))
        r, c, W = self._slopes
        out = np.zeros((len(self._nodes), 3))
        for a in range(self.sd):
            out[:, a] = np.bincount(r, W[:, 1 + a] * samples[c], len(out))
        return out


def kinematic_pressure(P: FoamPlan, tdir: str, centres) -> np.ndarray:
    """p/rho at the cell centres, without the weight of the fluid at rest, as Elmer's pressure."""
    p = _read_field(os.path.join(tdir, P.dialect.pressure_field(P)), 1, len(centres))
    T = _read_field(os.path.join(tdir, "T"), 1, len(centres)) if P.heat is not None else None
    return P.dialect.kinematic_pressure(P, p, centres, T)


def _read_field(path: str, width: int, n: int) -> np.ndarray:
    arr, uni = dicts.read_internal_field(path, width)
    if arr is None:
        return np.tile(np.asarray(uni, float), (n, 1)) if width > 1 else np.full(n, float(uni))
    if len(arr) != n:
        raise ValueError(f"{path}: {len(arr)} values for {n} cells")
    return arr
