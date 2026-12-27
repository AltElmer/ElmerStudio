"""What is worked out from the modes of vibration: damped modes, mode superposition, participation factors and effective masses."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import dynamics, mixed, stepping
from .commands import command
from .values import ApdlError, Unsupported

DIRECTIONS = ("X", "Y", "Z", "ROTX", "ROTY", "ROTZ")


@dataclass
class Modes:
    """The modes of a model, with the matrices they come from."""
    P: object
    freqs: np.ndarray
    shapes: np.ndarray                                   # (modes, 6 n) in global axes, of unit modal mass
    load: object = None                                  # the load vector of the modal analysis: {node: 6 values}, or why there is none
    cache: dict = field(default_factory=dict)

    @property
    def w(self) -> np.ndarray:
        return 2 * np.pi * self.freqs

    def part(self, first=1, last=0) -> Modes:
        k = slice(max(first, 1) - 1, last or None)
        return Modes(self.P, self.freqs[k], self.shapes[k], self.load)

    def participation(self, u: np.ndarray) -> np.ndarray:
        """phi^T M u for displacements (6 n) in global axes."""
        return self.shapes @ mixed.times(self.P, "M", u)

    def rigid(self, d) -> np.ndarray:
        """The displacements (6 n) of the model moved as a whole along X, Y, Z and turned about them."""
        d = np.asarray(d, float)
        out = np.zeros((len(self.P.xyz), 6))
        out[:, :3] = d[:3] + np.cross(d[3:], self.P.xyz) if len(d) > 3 else d
        out[:, 3:] = d[3:] if len(d) > 3 else 0.0
        active = self.P.active.reshape(-1, 6)
        return (np.where(active | np.isin(np.arange(len(out)), list(self.P.turned))[:, None], out, 0.0)).reshape(-1)

    def factor(self, direction: str) -> np.ndarray:
        if direction not in DIRECTIONS:
            raise ApdlError(f"'{direction}' is not one of {', '.join(DIRECTIONS)}")
        if direction not in self.cache:
            self.cache[direction] = self.participation(self.rigid(np.eye(6)[DIRECTIONS.index(direction)]))
        return self.cache[direction]


def after(s, P, freqs, modes):
    """Called by a modal analysis: keeps its modes, and its loads for a mode superposition (LVSCALE)."""
    db = s.db
    M = Modes(P, np.array(freqs), np.array([m.reshape(-1) for m in modes])) if P.mixed else None
    db.modal = {"modes": M, "freqs": np.array(freqs), "count": P.modes, "load": None}
    if not (db.sfe or db.bf or db.bfe or db.hgen or np.any(db.acel) or db.tunif not in (None, db.tref)):
        return
    try:
        Q = _loaded(s, "elements")
        db.modal["load"] = dict(zip(Q.ids, Q.total.reshape(-1, 6)))
    except (ApdlError, Unsupported) as exc:
        db.modal["load"] = str(exc)


def _loaded(s, what: str, tables=None):
    """The model with a part of its loads: those on the *elements*, or those on the *nodes* (forces and accelerations)."""
    db, kind = s.db, s.db.an.get("type", 0)
    kept = {k: getattr(db, k) for k in ("f", "sfe", "bf", "bfe", "hgen", "tunif")}
    try:
        db.an["type"] = 0 if what == "elements" else kind
        if what == "elements":
            db.f = {}
        else:
            db.sfe, db.bf, db.bfe, db.hgen, db.tunif = {}, {}, {}, {}, None
        P = dynamics.problem(s, tables or {})
        mixed.prepare(P)
        return P
    finally:
        db.an["type"] = kind
        for k, v in kept.items():
            setattr(db, k, v)


def modes_of(s, what: str) -> Modes:
    """The modes of the last modal analysis, solved again with the module where Elmer's own solver found them."""
    have = s.db.modal
    if have is None:
        raise ApdlError(f"{what} needs the modes of the model: solve a modal analysis (ANTYPE,MODAL) first")
    if have["modes"] is None:
        from .target_elmer import _run_mixed
        kind = s.db.an.get("type", 0)
        try:
            s.db.an["type"] = 2
            P = dynamics.problem(s, {})
            if s.db.an.get("pstres"):
                dynamics.stiffened(s, P)
        finally:
            s.db.an["type"] = kind
        P.modes = have["count"]
        r = _run_mixed(P, dynamics.folder(s) + "modes", True)
        f = np.array(r["freqs"])
        m = min(len(f), len(have["freqs"]))
        if np.abs(f[:m] - have["freqs"][:m]).max() > 0.02 * have["freqs"][:m].max():
            raise ApdlError("the model or its supports changed after the modal analysis: solve it again")
        have["modes"] = Modes(P, f, np.array([x.reshape(-1) for x in r["modes"]]))
    M = have["modes"]
    M.load = have["load"]
    return M


def ratios(s, M: Modes) -> np.ndarray:
    """The damping ratio of every mode: DMPRAT, MDAMP, ALPHAD, BETAD, DMPSTR, MP: DMPR, ALPD and BETD, and dashpots."""
    an, w = s.db.an, M.w
    out = np.full(len(w), an.get("dmprat", 0.0))
    for k, z in an.get("mdamp", {}).items():
        if k <= len(w):
            out[k - 1] += z
    dynamics.dampen(s, M.P, materials=False)
    safe = np.where(w > 1e-6 * max(w.max(), 1e-300), w, np.inf)
    for k, phi in enumerate(M.shapes):
        out[k] += phi @ mixed.times(M.P, "C", phi) / (2 * safe[k]) + phi @ mixed.times(M.P, "H", phi) / (2 * safe[k] ** 2)
    own = {m: p for m, p in dynamics.by_material(s, "DMPR").items() if p}
    if own:
        for b in M.P.blocks:
            if b.elems is not None:
                g = np.array([own.get(s.db.elems[i].mat, 0.0) for i in b.elems])
                x = M.shapes[:, b.dofs]
                out += np.einsum("mei,eij,mej,e->m", x, b.K, x, g, optimize=True) / safe ** 2
    dynamics.undamp(M.P)
    return out


# ------------------------------------------------------------------------------------------------ damped modes
def damped(s, P, freqs, modes):
    """Modes with damping (MODOPT,QRDAMP or DAMP), as combinations of the undamped ones."""
    from .solve import Solution
    shapes, w = np.array([m.reshape(-1) for m in modes]), 2 * np.pi * np.array(freqs)
    dynamics.dampen(s, P)
    C = shapes @ np.array([mixed.times(P, "C", x) + 0.0 for x in shapes]).T
    if any(b.H is not None for b in P.blocks):
        s.warn("structural damping (DMPSTR, DMPR) takes no part in the damped modes")
    n = len(w)
    lam, V = np.linalg.eig(np.block([[np.zeros((n, n)), np.eye(n)], [-np.diag(w ** 2), -(C + C.T) / 2]]))
    on = np.flatnonzero(lam.imag > 1e-9 * max(w.max(), 1e-300))
    if len(on) < n:
        s.out(f" {n - len(on)} mode(s) are damped so much that they do not vibrate; they are left out")
    on = on[np.argsort(np.abs(lam[on]))]
    if not len(on):
        raise ApdlError("no mode vibrates: all are damped too much")
    Z = V[:n, on].T @ shapes
    Z = Z / Z[np.arange(len(Z)), np.abs(Z).argmax(axis=1)][:, None] * np.abs(Z).max(axis=1)[:, None]
    f = [float(x) for x in lam[on].imag / (2 * np.pi)]
    sol = Solution(P, s.target, None, None, None, None, 0.0, f, [z.reshape(-1, 6) for z in Z], "", kind="damped",
                   stability=[float(x) for x in lam[on].real / (2 * np.pi)])

    def detail(k):
        stress, table = dynamics.both(P, sol.shapes[k])
        return {"stress": stress, "table": table, "reaction": np.zeros((len(P.xyz), 6), complex), "applied": np.zeros((len(P.xyz), 6), complex)}
    sol.detail = detail
    s.out(" damped frequencies (Hz): " + "  ".join(f"{x:.6g}" for x in f))
    s.out(" stability (Hz, negative: dies out): " + "  ".join(f"{x:.6g}" for x in sol.stability))
    dynamics.undamp(P)
    return sol


# ------------------------------------------------------------------------------------------------ mode superposition
def _loads(s, M: Modes, keys, ramped, was=None):
    """(patterns, factors): the loads on the nodes, and the load vector of the modal analysis times LVSCALE."""
    P = _loaded(s, "nodes")
    if np.any(P.const):
        raise Unsupported("prescribed displacements in a mode superposition are not translated yet: use the full method")
    db, kept = s.db, {}
    for k in ("sfe", "bf", "bfe"):
        kept[k] = getattr(db, k)
        setattr(db, k, {})
    try:
        L, c, fr, _fi, plain = dynamics.loads(s, P, keys, ramped)
    finally:
        for k, v in kept.items():
            setattr(db, k, v)
    if np.any(c):
        raise Unsupported("prescribed displacements in a mode superposition are not translated yet: use the full method")
    scale, more = db.an.get("lvscale", 0.0), np.zeros(6 * len(P.xyz))
    if scale:
        if isinstance(M.load, str):
            raise ApdlError(f"LVSCALE: the loads of the modal analysis could not be worked out: {M.load}")
        if M.load is None:
            raise ApdlError("LVSCALE: the modal analysis had no loads on its elements")
        more = scale * np.array([M.load.get(n, np.zeros(6)) for n in P.ids]).reshape(-1)
    elif kept["sfe"]:
        s.warn("a mode superposition takes pressures from the modal analysis only: LVSCALE,1 (as in APDL)")
    if P.ids != M.P.ids:
        raise ApdlError("the selected elements are not those of the modal analysis")
    L[0] += more
    if was is not None:
        L, fr = np.vstack([L, was]), np.vstack([fr, 1.0 - ramped])
    return L, fr, plain


def _push(M: Modes, L: np.ndarray) -> np.ndarray:
    """The forces (modes, patterns) that load patterns in nodal axes put on the modes."""
    return M.shapes @ np.array([mixed.to_global(M.P, x.reshape(-1, 6)).reshape(-1) for x in L]).T


def harmonic(s):
    f, ramped = dynamics.frequencies(s)
    if s.db.an.get("hrout", (True, False))[1]:
        raise Unsupported("HROUT with frequencies in clusters around the modes is not supported yet")
    _m, last, first = s.db.an["hropt"]
    M = modes_of(s, "a mode superposition").part(first, last)
    imag = np.zeros(6 * len(M.P.ids))
    L, fr, _plain = _loads(s, M, f, ramped)
    at = {n: k for k, n in enumerate(M.P.ids)}
    for (n, lab), v in s.db.fi.items():
        if n in at and lab in s.db.f.get(n, {}):
            imag[6 * at[n] + "XYZ".index(lab[1]) + 3 * (lab[0] == "M")] += v
    z, w = ratios(s, M), M.w
    s.out(f" SOLVE: harmonic, {len(f)} frequencies, from {len(w)} modes" + ("" if np.any(z) else ", no damping"))
    if w.max() < 1.5 * 2 * np.pi * max(f):
        s.warn(f"the highest mode, {M.freqs.max():.6g} Hz, lies below 1.5 times the highest frequency: ask the modal analysis for more modes")
    q = _push(M, L) @ fr + 1j * _push(M, imag[None]) * ramped
    om = 2 * np.pi * f
    q = q / (w[:, None] ** 2 - om ** 2 + 2j * z[:, None] * w[:, None] * om)
    shapes = [(q[:, k] @ M.shapes).reshape(-1, 6) for k in range(len(f))]
    dynamics.keep_harmonic(s, M.P, f, shapes, [L.T @ fr[:, k] + 1j * ramped[k] * imag for k in range(len(f))], "", check=False)


def transient(s):
    from .solve import Solution
    opt = s.db.an.get("trnopt", {})
    M = modes_of(s, "a mode superposition").part(opt.get("first", 1), opt.get("last", 0))
    st, w = stepping.state(s, "superposition"), M.w
    z = ratios(s, M)
    if s.db.ic:
        raise Unsupported("IC in a mode superposition is not possible in APDL either: its first load step sets the start")
    n = len(w)
    if not st.step:                                                          # APDL: the first load step is a static one at time zero
        L, fr, plain = _loads(s, M, np.zeros(1), np.ones(1))
        F = _push(M, L) @ fr
        safe = np.where(w > 1e-6 * max(w.max(), 1e-300), w, np.inf)
        rows, times, kept = [(F[:, 0] / safe ** 2, np.zeros(n), np.zeros(n))], np.zeros(1), [0]
        s.out(f" SOLVE: transient, from {n} modes: the first load step gives the static start at time zero")
    else:
        Q = stepping.plan(s, st, True)
        times, dt = Q.times, Q.dt
        L, fr, plain = _loads(s, M, times, Q.part(), st.data["loads"])
        F = _push(M, L) @ fr
        g, b, af, am = dynamics.rule(s)
        if af or am:
            raise Unsupported("HHT time integration in a mode superposition is not translated yet")
        q, v, a = st.data["motion"]
        k = w ** 2 + g / (b * dt) * 2 * z * w + 1 / (b * dt * dt)
        kept, rows = stepping.stored(s, len(times)), []
        want = set(kept)
        for i in range(len(times)):
            mass = q / (b * dt * dt) + v / (b * dt) + (0.5 / b - 1) * a
            damp = g / (b * dt) * q + (g / b - 1) * v + dt * (g / (2 * b) - 1) * a
            new = (F[:, i] + mass + 2 * z * w * damp) / k
            acc = (new - q) / (b * dt * dt) - v / (b * dt) - (0.5 / b - 1) * a
            v = v + dt * ((1 - g) * a + g * acc)
            q, a = new, acc
            if i in want:
                rows.append((q, v, a))
        s.out(f" SOLVE: transient, {len(times)} time steps to {times[-1]:g}, from {n} modes")
        if dt * M.freqs.max() > 0.1:
            s.warn(f"a time step of {dt:g} is long for the highest mode ({M.freqs.max():.6g} Hz): 1/20 of its period is usual")
    motion = [[(x @ M.shapes).reshape(-1, 6) for x in row] for row in rows]
    P = M.P

    def detail(j):
        u, _v, acc = motion[j]
        total = L.T @ fr[:, kept[j]]
        rest = mixed.to_nodal(P, (mixed.times(P, "K", u.reshape(-1)) + mixed.times(P, "M", acc.reshape(-1))).reshape(-1, 6)).reshape(-1) - total
        stress, table = mixed.stresses(P, u)
        return {"stress": stress, "table": table, "reaction": mixed.balance(P, rest, np.abs(rest) + np.abs(total))[0], "vel": _v, "acc": acc,
                "applied": total.reshape(-1, 6)}
    s.solutions.append(Solution(P, s.target, None, None, None, None, 0.0, [], [m[0] for m in motion], "", kind="transient",
                                labels=[float(times[k]) for k in kept], substeps=[k + 1 for k in kept], detail=detail))
    s.out(f" solved; the largest displacement at time {times[-1]:g} is {np.abs(motion[-1][0][:, :3]).max():.6g}")
    st.time, st.step = float(times[-1]), st.step + 1
    st.data = {"motion": rows[-1], "loads": L[:plain].T @ fr[:plain, -1]}


# ------------------------------------------------------------------------------------------------ commands
@command("EXPASS")
def _expass(s, a):
    s.db.an["expass"] = a.raw(1).upper() in ("ON", "1")


@command("NUMEXP", "EXPSOL")
def _numexp(s, a):
    s.out(f" {a.name}: every result is worked out when it is asked for; nothing needs to be expanded")


@command("HREXP")
def _hrexp(s, a):
    if a.raw(1).upper() not in ("", "ALL"):
        raise Unsupported("HREXP with a phase angle is not supported yet: SET,,,,IMAG and SET,,,,AMPL read the parts of the results")


@command("LVSCALE")
def _lvscale(s, a):
    if a.int(2, 1) > 1:
        raise Unsupported("LVSCALE with several load vectors is not supported yet")
    s.db.an["lvscale"] = a.num(1, 0.0)


@command("RESVEC")
def _resvec(s, a):
    if a.raw(1).upper() in ("ON", "DYN", "RIGID"):
        raise Unsupported("RESVEC (residual vectors) is not supported yet: ask for more modes instead")


@command("MCFILE")
def _nothing(s, a):
    pass


def write_mcom(s):
    """What /INPUT,,MCOM reads: the combination is worked out already, as the last set of the results."""
    with open(os.path.join(s.workdir, f"{s.jobname}.mcom"), "w", encoding="utf-8") as f:
        f.write("! the combined results are the last set\nSET,LAST\n")
