"""Beams, pipes, links, springs and point masses: from APDL elements to members, and from displacements to member forces.

A member is a straight piece between two nodes with an exact stiffness: the cubic beam with shear deformation (BEAM3, BEAM4 and the
higher shape functions of BEAM188), or the linear one (BEAM188 by default, with one integration point).  Both are the same matrix
with another shear stiffness, which is also how they are given to a solver (see target_elmer.py)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import section, warmth
from .material import free_strain
from .values import ApdlError, NeedsModule, Unsupported

FRAME = ("beam", "link", "spring", "mass")


@dataclass
class Member:
    elem: int
    name: str
    ends: tuple[int, int]                 # positions in Problem.xyz
    L: float
    R: np.ndarray                         # rows: the element's x, y and z axes
    E: float
    G: float
    A: float
    Iy: float = 0.0
    Iz: float = 0.0
    J: float = 0.0
    ky: float = 0.0                       # shear correction for forces along y (bending about z); 0: no shear deformation
    kz: float = 0.0
    turn: float = 0.0                     # from the element's axes to the principal axes of the section
    sc: tuple = (0.0, 0.0)                # shear centre from the centroid
    link: bool = False
    flat: bool = False                    # a 2D beam: bends in the x-y plane only
    linear: bool = False
    m: float = 0.0                        # mass per length
    eps0: float = 0.0                     # initial strain less the free thermal strain
    q: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))      # force per length at I and J, in element axes
    fibre: tuple = (0.0, 0.0, 0.0, 0.0)   # ymin, ymax, zmin, zmax
    inertia: tuple = (0.0, 0.0)           # Iy and Iz about the element's own axes, for stresses
    first: bool = True                    # holds node I, node J of the element (BEAM189 is two members)
    last: bool = True
    arm: np.ndarray | None = None         # from the nodes to the centroid (SECOFFSET), in global axes

    def arms(self) -> np.ndarray:
        """The displacements of the member's ends from those of its nodes."""
        out = np.eye(12)
        if self.arm is not None:
            x, y, z = self.arm
            for k in (0, 6):
                out[k:k + 3, k + 3:k + 6] = [[0, z, -y], [-z, 0, x], [y, -x, 0]]
        return out

    @property
    def axes(self) -> np.ndarray:
        """The principal axes of the section: rows x, y, z."""
        if not self.turn:
            return self.R
        c, s = np.cos(self.turn), np.sin(self.turn)
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ self.R

    def shear(self, plane: str, length=None) -> float:
        """Stiffness against v' - theta of a piece of the member: exact at its nodes, or that of the linear element."""
        k, i = (self.ky, self.Iz) if plane == "y" else (self.kz, self.Iy)
        if self.linear:
            return k * self.G * self.A
        ln = self.L if length is None else length
        return 1.0 / (ln * ln / (12 * self.E * i) + (1 / (k * self.G * self.A) if k else 0.0))

    def modes(self) -> tuple[np.ndarray, np.ndarray]:
        """The deformations as rows over the 12 displacements in principal axes, and the stiffness of each."""
        L = self.L
        b = np.zeros((6, 12))
        b[0, [0, 6]] = -1, 1
        c = [self.E * self.A / L]
        if self.link:
            return b[:1], np.array(c)
        b[1, [3, 9]] = -1, 1                                                  # twist
        b[2, [5, 11]] = -1, 1                                                 # curvature in x-y
        b[3, [1, 7, 5, 11]] = -1, 1, -L / 2, -L / 2                           # shear in x-y
        b[4, [4, 10]] = -1, 1
        b[5, [2, 8, 4, 10]] = -1, 1, L / 2, L / 2
        co, si = np.cos(self.turn), np.sin(self.turn)
        sy, sz = co * self.sc[0] + si * self.sc[1], co * self.sc[1] - si * self.sc[0]
        b[3, [3, 9]] += sz, -sz                                               # the shear centre moves with the twist
        b[5, [3, 9]] += -sy, sy
        c += [self.G * self.J / L, self.E * self.Iz / L, self.shear("y") / L]
        c += [0.0, 0.0] if self.flat else [self.E * self.Iy / L, self.shear("z") / L]
        return b, np.array(c)

    def loads(self) -> np.ndarray:
        """Nodal forces of the distributed load and the initial strain, in element axes."""
        f, L = np.zeros(12), self.L
        for x, w in ((-0.6 ** 0.5, 5 / 9), (0.0, 8 / 9), (0.6 ** 0.5, 5 / 9)):
            s, w = (1 + x) / 2, w * L / 2
            q = (1 - s) * self.q[0] + s * self.q[1]
            f[[0, 6]] += w * q[0] * np.array([1 - s, s])
            for ax, rot, sign, k, i in ((1, 5, 1, self.ky, self.inertia[1]), (2, 4, -1, self.kz, self.inertia[0])):
                p = 12 * self.E * i / (k * self.G * self.A * L * L) if k and not self.linear else 0.0
                n = np.array([1 - s, 0, s, 0]) if self.linear or self.link else np.array(
                    [1 - 3 * s ** 2 + 2 * s ** 3 + p * (1 - s), L * (s - 2 * s ** 2 + s ** 3 + p * (s - s * s) / 2),
                     3 * s ** 2 - 2 * s ** 3 + p * s, L * (s ** 3 - s ** 2 - p * (s - s * s) / 2)]) / (1 + p)
                f[[ax, rot, ax + 6, rot + 6]] += w * q[ax] * n * [1, sign, 1, sign]
        f[[0, 6]] += np.array([1, -1]) * self.E * self.A * self.eps0
        return f


def turn12(R) -> np.ndarray:
    out = np.zeros((12, 12))
    for k in range(4):
        out[3 * k:3 * k + 3, 3 * k:3 * k + 3] = R
    return out


def axes(a, b, theta: float = 0.0, third=None) -> np.ndarray:
    """The element's axes: x from I to J; y parallel to the global X-Y plane, or z towards the orientation node."""
    x = (b - a) / np.linalg.norm(b - a)
    if third is not None:
        z = third - a
        z = z - (z @ x) * x
        if np.linalg.norm(z) < 1e-6 * np.linalg.norm(third - a):
            raise ApdlError("the orientation node of a beam lies on its axis")
        y = np.cross(z, x)
    elif np.hypot(x[0], x[1]) <= 1e-4:
        y = np.array([0.0, 1.0, 0.0])
        y = y - (y @ x) * x
    else:
        y = np.array([-x[1], x[0], 0.0])
    y = y / np.linalg.norm(y)
    R = np.array([x, y, np.cross(x, y)])
    if theta:
        c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        R = np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ R
    return R


def _reals(s, e, name, need: int) -> list[float]:
    r = s.db.reals.get(e.real)
    if r is None or not any(r):
        raise ApdlError(f"element with {name} needs real constants (R,{e.real},...)")
    r = list(r) + [0.0] * 24
    if any(v <= 0 for v in r[:need]):
        raise ApdlError(f"{name}: real constants 1 to {need} (R,{e.real},...) must be positive")
    return r


def _refuse(name, *pairs):
    for what, v in pairs:
        if v:
            raise Unsupported(f"{name}: {what} is not translated yet")


def build(s, P, elems, at):
    """Fills Problem *P* with members, masses, springs to ground, and their loads."""
    from .solve import constant, poisson
    db = s.db
    warm = warmth.strained(s, elems)
    faces: dict = {}
    for (i, face), loads in db.sfe.items():
        faces.setdefault(i, []).append((face, loads))
    turning = set()                                                          # positions whose rotations a beam holds
    alone = set()
    for i, e in elems.items():
        t = db.etype(e.type)
        fam = t.spec.family
        n = list(e.nodes) + [0] * 4
        if fam == "mass":
            _mass(s, P, t, e, at[n[0]])
            continue
        ends = [n[0], n[1]]
        a, b = db.nodes[n[0]].xyz, db.nodes[n[1]].xyz
        if fam == "spring":
            m = _spring(s, P, t, e, i, at, a, b)
            if m is not None:
                P.members.append(m)
                alone |= set(m.ends)
            continue
        if np.linalg.norm(b - a) <= 1e-12 * (np.abs(a).max() + np.abs(b).max() + 1e-300):
            raise ApdlError(f"element {i} has no length")
        mat = warmth.material(s, i, e)
        E = constant(mat, "EX")
        if E is None:
            raise ApdlError(f"material {e.mat} has no EX")
        G = constant(mat, "GXY") or E / (2 * (1 + poisson(mat)))
        rho = constant(mat, "DENS", 0.0) or 0.0
        kw: dict = {"E": E, "G": G}
        third, theta, strain, add, arm = None, 0.0, 0.0, 0.0, None
        if fam == "link":
            if t.name == "LINK180":
                r = list(db.reals.get(e.real) or []) + [0.0] * 6
                sec = db.sections.get(e.sec)
                A = r[0] or (sec["data"][0][0] if sec and sec["type"] == "LINK" and sec["data"] else 0.0)
                _refuse(t.name, ("tension-only or compression-only behaviour", r[2]))
                add = r[1]
            else:
                r = _reals(s, e, t.name, 1)
                A, strain = r[0], r[1]
            if A <= 0:
                raise ApdlError(f"element {i} ({t.name}) needs an area")
            kw |= {"A": A, "link": True}
        elif t.name == "BEAM3":
            r = _reals(s, e, t.name, 2)
            strain, add = r[4], r[5]
            kw |= {"A": r[0], "Iz": r[1], "Iy": r[1], "J": 2 * r[1], "ky": 1 / r[3] if r[3] else 0.0, "flat": True,
                   "fibre": (-r[2] / 2, r[2] / 2, 0, 0)}
        elif t.name == "BEAM4":
            r = _reals(s, e, t.name, 3)
            theta, strain, add = r[5], r[6], r[11]
            _refuse(t.name, ("SPIN", r[10]))
            kw |= {"A": r[0], "Iz": r[1], "Iy": r[2], "J": r[7] or r[1] + r[2], "ky": 1 / r[8] if r[8] else 0.0,
                   "kz": 1 / r[9] if r[9] else 0.0, "fibre": (-r[4] / 2, r[4] / 2, -r[3] / 2, r[3] / 2)}
            third = n[2]
        elif t.name == "PIPE16":
            r = _reals(s, e, t.name, 1)
            _refuse(t.name, ("real constants 3 and up (stress factors, flexibility, fluid, insulation)", any(r[2:])))
            kw |= _section(section.circle(r[0] / 2, r[0] / 2 - (r[1] or r[0] / 2)))
        else:                                                                # BEAM188, BEAM189, PIPE288, PIPE289
            _refuse(t.name, ("the warping degree of freedom (KEYOPT(1) = 1)", t.k(1) and t.name.startswith("BEAM")))
            sec = db.sections.get(e.sec)
            if sec is None:
                raise ApdlError(f"element {i} ({t.name}) needs a section (SECTYPE,{e.sec} and SECNUM)")
            kw |= _section(section.of(sec))
            loc, dy, dz = sec["offset"]
            p = section.of(sec)
            arm = {"SHRC": kw["sc"], "ORIGIN": (-p.cy, -p.cz), "USER": (dy - p.cy, dz - p.cz)}.get(loc, (0.0, 0.0))
            arm = arm if np.hypot(*arm) > 1e-9 * (p.ymax - p.ymin + p.zmax - p.zmin) else None
            if arm and not P.mixed:
                raise NeedsModule(f"{t.name} has an offset (SECOFFSET)")
            kw["linear"] = t.spec.order == 1 and t.k(3) == 0
            if t.spec.order == 2 and n[2]:
                ends = [n[0], n[2], n[1]]
            third = n[3 if t.spec.order == 2 else 2]
        ln = float(np.linalg.norm(b - a))
        if t.name == "BEAM3" and max(abs(a[2]), abs(b[2])) > 1e-9 * ln:
            raise ApdlError(f"element {i} ({t.name}) must lie in the X-Y plane")
        R = axes(a, b, theta, db.node_xyz(third) if third else None)
        if arm:
            kw["arm"] = -(arm[0] * R[1] + arm[1] * R[2])
        q = _pressure(s, i, t, P, at, n, R, faces.get(i, ()))
        mass = rho * kw["A"] + add
        q = q - (R @ P.acel) * mass
        eps0 = strain - (float(free_strain(mat, warmth.on_beam(s, i, t, n[:2]), db.tref)[0]) if e.mat in warm else 0.0)
        cuts = np.linspace(0, 1, len(ends))
        if len(ends) == 3 and np.linalg.norm(db.nodes[ends[1]].xyz - (a + b) / 2) > 1e-6 * ln:
            _refuse(t.name, ("a curved element", True))
        for k in range(len(ends) - 1):
            P.members.append(Member(i, t.name, (at[ends[k]], at[ends[k + 1]]), ln * (cuts[k + 1] - cuts[k]), R, m=mass, eps0=eps0,
                                    q=np.array([(1 - c) * q[0] + c * q[1] for c in cuts[k:k + 2]]), first=k == 0,
                                    last=k == len(ends) - 2, **({"inertia": (kw.get("Iy", 0.0), kw.get("Iz", 0.0))} | kw)))
        (alone if fam == "link" else turning).update(at[k] for k in ends)
    if P.mixed:
        return
    if any(any(m.sc) for m in P.members):
        from .mixed import ready
        if ready():
            raise NeedsModule("the shear centre of a section is not its centroid")
    if P.analysis == 2 and not P.masses and not any(m.m for m in P.members):
        raise ApdlError("a modal analysis needs mass: DENS of the material, or MASS21")
    used = turning | alone | set(P.springs) | set(P.masses)
    flat = P.dim == 2
    for k in used:
        turns = [ax for ax in (3, 4, 5) if P.springs.get(k, np.zeros(6))[ax]]
        P.hold[k] = set() if k in turning else {3, 4, 5} - set(turns)
        if flat:
            P.hold[k] |= {2, 3, 4}
    if any(m.linear for m in P.members):
        s.out(" BEAM188 uses its default linear shape functions, as in APDL: mesh it finely, or set KEYOPT(3)=3 for the cubic ones")
    if any(any(m.sc) for m in P.members):
        s.warn("the shear centre of a section is not its centroid: the solver leaves out the twist that shear forces cause there; "
               "the check after the solution tells whether that matters for this model")


def _section(p: section.Section) -> dict:
    t = p.principal_angle()
    q = p.turned(t) if t else p
    return {"A": p.A, "Iy": q.Iy, "Iz": q.Iz, "J": p.J, "ky": p.ky, "kz": p.kz, "turn": t, "inertia": (p.Iy, p.Iz),
            "sc": (p.sy, p.sz) if p.offset else (0.0, 0.0), "fibre": (p.ymin, p.ymax, p.zmin, p.zmax)}


def _pressure(s, i, t, P, at, n, R, faces) -> np.ndarray:
    """SFBEAM: force per length at I and J in element axes; the loads on the end faces are forces."""
    q = np.zeros((2, 3))
    if not P.loaded:
        return q
    sides = {1: (1, -1), 2: (0, 1), 3: "I", 4: "J"} if t.spec.dim == 2 else {1: (2, -1), 2: (1, -1), 3: (0, 1), 4: "I", 5: "J"}
    for face, loads in faces:
        for lab, v in loads.items():
            if t.spec.family == "link":
                raise ApdlError(f"element {i} ({t.name}) takes no surface loads")
            if lab != "PRES" or face not in sides:
                raise Unsupported(f"surface load {lab} on face {face} of {t.name} is not translated yet")
            vi, vj = v
            if not isinstance(vi, float) or not isinstance(vj, float):
                raise Unsupported("a table as the pressure on a beam is not translated yet")
            to = sides[face]
            if to in ("I", "J"):
                k = at[n["IJ".index(to)]]
                P.force[k] = P.force.get(k, np.zeros(6)) + np.r_[R[0] * vi * (1 if to == "I" else -1), 0, 0, 0]
            else:
                q[:, to[0]] += to[1] * np.array([vi, vj])
    return q


def _mass(s, P, t, e, k):
    r = list(s.db.reals.get(e.real) or []) + [0.0] * 6
    _refuse(t.name, ("KEYOPT(1) or KEYOPT(2)", t.k(1) or t.k(2)))
    v = {0: r[:6], 2: [r[0]] * 3 + [0.0] * 3, 3: [r[0], r[0], 0, 0, 0, r[1]], 4: [r[0], r[0], 0, 0, 0, 0]}[t.k(3)]
    v = np.array(v, float)
    P.masses[k] = P.masses.get(k, np.zeros(6)) + v
    if P.loaded and np.any(P.acel):
        P.force[k] = P.force.get(k, np.zeros(6)) - np.r_[v[:3] * P.acel, 0, 0, 0]


def _spring(s, P, t, e, i, at, a, b):
    r = list(s.db.reals.get(e.real) or []) + [0.0] * 6
    if P.analysis in (3, 4, 7, 2) and P.mixed and r[1] and not r[0]:         # a dashpot alone
        r[0] = 1e-9 * r[1]
    if r[0] <= 0:
        raise ApdlError(f"element {i} ({t.name}) needs a stiffness (R,{e.real},k)")
    if r[1] and P.mixed:
        P.dashpots[i] = r[1] / r[0]
    if r[2] and P.analysis not in (0, 1, 2):
        _refuse(t.name, ("nonlinear damping (CV2)", True))
    if r[1] and P.analysis < 3:
        s.warn(f"{t.name}: damping has no effect in a static or an undamped modal analysis")
    _refuse(t.name, ("KEYOPT(1), a nonlinear spring", t.k(1)), 
            ("initial length or preload", r[3] or r[4] or r[5]))
    n = e.nodes[:2]
    if P.mixed and t.k(2):
        ax = t.k(2) - 1
        if ax > 5:
            _refuse(t.name, (f"KEYOPT(2)={t.k(2)}", True))
        P.pairs.append((at[n[0]], at[n[1]], np.eye(6)[ax], r[0], i, True))
        return None
    if t.k(3) == 1 and not t.k(2):                                           # resists twist about its axis
        if not P.mixed:
            raise NeedsModule(f"{t.name} is a torsional spring (KEYOPT(3) = 1)")
        x = (b - a) / (np.linalg.norm(b - a) or 1.0)
        if not np.any(x):
            raise ApdlError(f"element {i} ({t.name}) needs two nodes at a distance, or KEYOPT(2)")
        P.pairs.append((at[n[0]], at[n[1]], np.r_[0, 0, 0, x], r[0], i, False))
        return None
    if t.k(2):                                                               # one degree of freedom: a spring to ground here
        ax = t.k(2) - 1
        if ax > 5:
            _refuse(t.name, (f"KEYOPT(2)={t.k(2)}", True))
        lab = ("UX", "UY", "UZ", "ROTX", "ROTY", "ROTZ")[ax]
        held = [s.db.d.get(k, {}).get(lab) == 0.0 for k in n]
        if all(held):
            return None
        if not any(held):
            raise NeedsModule(f"{t.name} with KEYOPT(2) joins two free nodes")
        k = at[n[held.index(False)]]
        P.springs[k] = P.springs.get(k, np.zeros(6))
        P.springs[k][ax] += r[0]
        P.grounded.append((k, at[n[held.index(True)]], ax, r[0], i))
        return None
    ln = float(np.linalg.norm(b - a))
    if ln == 0:
        raise ApdlError(f"element {i} ({t.name}) needs two nodes at a distance, or KEYOPT(2)")
    return Member(i, t.name, (at[n[0]], at[n[1]]), ln, axes(a, b), r[0] * ln, r[0] * ln, 1.0, link=True)


def forces(P) -> np.ndarray:
    """All loads as forces and moments on the nodes."""
    f = np.zeros((len(P.xyz), 6))
    for k, v in P.force.items():
        f[k] += v
    for m in P.members:
        g = turn12(m.R).T @ m.loads()
        f[m.ends[0]] += g[:6]
        f[m.ends[1]] += g[6:]
    return f


def member_results(m: Member, u: np.ndarray, table: dict):
    """Fills in the results of a member; gives what its nodes put on it, and the sizes of its own forces."""
    T = turn12(m.R) @ m.arms()
    d = T @ np.concatenate([u[m.ends[0]], u[m.ends[1]]])
    b, c = m.modes()
    if m.turn:
        b = b @ turn12(m.axes @ m.R.T)
    force = b.T @ (c * (b @ d))
    f = force - m.loads()                                                    # what the nodes put on the element, in its axes
    _items(m, f, d, table)
    return T.T @ f, np.abs(force)


def recover(P, u: np.ndarray):
    """Reactions, how well the members are in balance, and the results of every element."""
    rest, size = np.zeros((len(P.xyz), 6)), np.zeros(2)
    table: dict[int, dict] = {}
    for m in P.members:
        g, own = member_results(m, u, table)
        rest[m.ends[0]] += g[:6]
        rest[m.ends[1]] += g[6:]
        size = np.maximum(size, [own[[0, 1, 2, 6, 7, 8]].max(), own[[3, 4, 5, 9, 10, 11]].max()])
    for k, g, ax, k_s, i in P.grounded:
        rest[k, ax] += k_s * u[k, ax]
        rest[g, ax] -= k_s * u[k, ax]
        size[int(ax > 2)] = max(size[int(ax > 2)], abs(k_s * u[k, ax]))
        table[i] = {"SMISC": {1: k_s * u[k, ax]}}
    # the applied loads are in the members' own already; what is left are the loads on nodes
    for k, v in P.force.items():
        rest[k] -= v
    react, free = np.zeros_like(rest), rest.copy()
    for i, d in P.fixed.items():
        for ax in d:
            react[i, ax], free[i, ax] = rest[i, ax], 0.0
    for i, h in P.hold.items():
        free[i, list(h)] = 0.0
    span = float(np.ptp(P.xyz, axis=0).max()) or 1.0
    size = np.maximum(size, [size[1] / span, size[0] * min((m.L for m in P.members), default=span)])
    imb = max(np.abs(free[:, :3]).max() / max(size[0], 1e-300), np.abs(free[:, 3:]).max() / max(size[1], 1e-300))
    return react, float(imb), table


def _items(m: Member, f, d, table):
    """The numbered results of ETABLE.  *f*: forces on the ends in element axes."""
    t = table.setdefault(m.elem, {"SMISC": {}, "LS": {}, "NMISC": {}, "LEPEL": {}})
    sm, ls, nm = t["SMISC"], t["LS"], t["NMISC"]
    if m.link:
        N = f[6]
        sm[1] = N
        if not m.name.startswith("COMBIN"):
            ls[1] = N / m.A
            t["LEPEL"][1] = N / m.A / m.E
            if m.name == "LINK180":
                sm[2], ls[2] = m.A, N / m.A
        return
    y0, y1, z0, z1 = m.fibre
    Iy, Iz = m.inertia
    for end, k in ((0, 0), (1, 6)):
        if not (m.first, m.last)[end]:
            continue
        r = (f[k:k + 6] if end else -f[k:k + 6]).copy()                      # what the section carries: N Vy Vz T My Mz
        if m.linear:                                                         # one integration point, halfway
            r = (f[6:12] - f[0:6]) / 2
        stress = [r[0] / m.A, -r[5] * y1 / Iz, -r[5] * y0 / Iz, r[4] * z1 / Iy, r[4] * z0 / Iy]
        if m.name in ("BEAM188", "BEAM189", "PIPE288", "PIPE289"):
            at = 14 if end else 1
            ga = [m.kz * m.G * m.A, m.ky * m.G * m.A]
            v = [r[0], r[4], r[5], r[3], r[2], r[1], r[0] / m.E / m.A, r[4] / m.E / Iy, r[5] / m.E / Iz, r[3] / m.G / m.J,
                 r[2] / ga[0] if ga[0] else 0.0, r[1] / ga[1] if ga[1] else 0.0, m.A]
            sm.update({at + j: float(x) for j, x in enumerate(v)})
            sm.update({(36 if end else 31) + j: float(x) for j, x in enumerate(stress)})
            sm.update({(46 if end else 41) + j: float(x / m.E) for j, x in enumerate(stress)})
            continue
        n = 3 if m.name == "BEAM3" else 5
        for j in range(6):
            if m.name != "BEAM3" or j in (0, 1, 5):
                sm[6 * end + j + 1] = float(f[k + j])
        for j in range(n):
            ls[n * end + j + 1] = float(stress[j])
        top = stress[0] + max(stress[1:3]) + (max(stress[3:5]) if n == 5 else 0.0)
        low = stress[0] + min(stress[1:3]) + (min(stress[3:5]) if n == 5 else 0.0)
        nm[2 * end + 1], nm[2 * end + 2] = float(top), float(low)
