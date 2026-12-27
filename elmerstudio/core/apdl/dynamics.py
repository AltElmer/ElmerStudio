"""Buckling, harmonic and transient structural analysis, all with Elmer Studio's module for Elmer (mixed.py).

The loads are taken apart into patterns: how they stood at the end of the last load step, what they become, and one for every
table over time or frequency.  The module adds the patterns up with a factor for every step, so the matrices go to it once."""
from __future__ import annotations

import os

import numpy as np

from . import mixed, stepping
from .material import prop
from .solu import ROT, U
from .values import ApdlError, TableRef, Unsupported

AXES = U + ROT
NAMES = {1: "buckling", 3: "harmonic", 4: "transient", 7: "substructure", 8: "spectrum"}


def solve(s):
    from . import modal
    kind = s.db.an.get("type", 0)
    if s.target != "elmer":
        raise Unsupported(f"solving a {NAMES[kind]} analysis with {s.target} is not connected yet")
    if kind == 1:
        return buckling(s)
    if kind == 3:
        return modal.harmonic(s) if s.db.an.get("hropt", ("FULL",))[0] == "MSUP" else harmonic(s)
    if kind == 4:
        return modal.transient(s) if s.db.an.get("trnopt", {}).get("method") == "MSUP" else transient(s)
    if kind == 7:
        from . import substructure
        return substructure.solve(s)
    from . import spectrum
    return spectrum.solve(s)


def folder(s) -> str:
    return os.path.join(s.workdir, f"solve{len(s.solutions) + 1}")


def begin(s, P, what: str) -> str:
    s.out(f" SOLVE: {len(P.ids)} nodes, {len(s.db.sel['ELEM'])} elements, {s.target}; {what}")
    return folder(s)


def problem(s, tables=None):
    """The model with its loads; *tables*: what tables over time or frequency are worth (0 for those left out)."""
    from .solve import build
    kept, s.tables = s.tables, tables
    try:
        P = build(s)
    finally:
        s.tables = kept
    if not P.mixed:
        raise ApdlError("this analysis needs structural elements")
    return P


def stiffened(s, P):
    """Adds what the stresses of the last static solution with PSTRES,ON do to the stiffness."""
    if s.db.prestress is None:
        raise ApdlError("there is no static solution with PSTRES,ON to take the stresses from")
    was, u = s.db.prestress
    if was.ids != P.ids:
        raise ApdlError("the selected elements are not those of the static solution with PSTRES,ON")
    P.stiffen = mixed.geometric(was, u)


# ------------------------------------------------------------------------------------------------ buckling
def buckling(s):
    from .solve import Solution
    method, n, shift, most = (*s.db.an.get("bucopt", ("LANB", 0)), 0.0, 0.0)[:4]
    if not n:
        raise ApdlError("a buckling analysis needs the number of modes: BUCOPT,LANB,n")
    if shift:
        raise Unsupported("BUCOPT with a shift is not translated yet")
    P = problem(s)
    P.modes = n
    stiffened(s, P)
    where = begin(s, P, f"{n} buckling modes")
    from .target_elmer import run_module
    out = run_module(P, where, not s.check_only, ask=n + 4, kind=1)
    if not out:
        return s.out(f" translated to {where}; not solved")
    with open(out, "rb") as f:
        count = int(np.fromfile(f, np.int32, 2)[1])
        v = np.fromfile(f, float).reshape(count, -1)
    v = v[np.abs(v[:, 0]) <= most] if most else v
    v = v[np.argsort(np.abs(v[:, 0]))][:n]
    if not len(v):
        raise ApdlError("no load factor was found: the stresses do not make this model buckle")
    v = v[np.argsort(v[:, 0])]
    shapes = []
    for row in v:
        u = mixed.to_global(P, row[1:].reshape(-1, 6))
        shapes.append(u / (np.abs(u[:, :3]).max() or 1.0))
        k, g = (mixed.times(P, x, shapes[-1].reshape(-1)) for x in ("K", "M"))
        rest = mixed.to_nodal(P, (k - row[0] * g).reshape(-1, 6)).reshape(-1)
        off = mixed.balance(P, rest, np.abs(k) + np.abs(row[0] * g), mixed.rough(P, shapes[-1]))[1]
        if off > 1e-4:
            raise ApdlError(f"the load factor {row[0]:.6g} is not in balance with its shape ({off:.1e} of the largest force)")
    factors = [float(x) for x in v[:, 0]]
    s.out(" load factors: " + "  ".join(f"{f:.6g}" for f in factors))
    if min(factors) < 0:
        s.out(" a negative factor means that the model buckles when its loads are turned round")
    none = np.zeros((len(P.xyz), 6))
    s.solutions.append(Solution(P, s.target, shapes[0], None, none, none, 0.0, factors, shapes, where, kind="buckling"))


# ------------------------------------------------------------------------------------------------ damping
def by_material(s, label: str) -> dict:
    return {m: float(prop(p, label, 0.0)(s.db.tref)) for m, p in s.db.mats.items()}


def undamp(P):
    for b in P.blocks:
        b.C = b.H = None


def dampen(s, P, ratio=0.0, materials=True):
    """Damping of the whole model (ALPHAD, BETAD, DMPSTR), of materials (MP: ALPD, BETD, DMPR, DMPS), and dashpots (COMBIN14).

    *ratio*: a constant damping ratio, which a harmonic analysis takes as structural damping of twice its size."""
    an = s.db.an
    undamp(P)
    alpha, beta, g = an.get("alphad", 0.0), an.get("betad", 0.0), an.get("dmpstr", 0.0) + 2 * ratio
    a, b, h, g_ = (by_material(s, k) for k in ("ALPD", "BETD", "DMPR", "DMPS"))
    own = {m: [a[m], b[m], 2 * h[m] * materials + g_[m]] for m in a}
    damped = False
    for b in P.blocks:
        if b.held:
            continue
        a_, b_, h_ = (np.full(len(b.dofs), v) for v in (alpha, beta, g))
        if b.elems is not None:
            more = np.array([own.get(s.db.elems[i].mat, [0.0] * 3) for i in b.elems])
            a_, b_, h_ = a_ + more[:, 0], b_ + more[:, 1], h_ + more[:, 2]
            b_ = b_ + np.array([P.dashpots.get(i, 0.0) for i in b.elems])
        C = b_[:, None, None] * b.K + (0.0 if b.M is None else a_[:, None, None] * b.M)
        if b.given is not None:
            C = C + b.given
        if np.any(C):
            b.C, damped = C, True
        if np.any(h_):
            b.H, damped = h_[:, None, None] * b.K, True
    return damped


# ------------------------------------------------------------------------------------------------ loads
def _tables(s) -> list[TableRef]:
    """The tables over time or frequency that loads refer to."""
    out = {}

    def look(v):
        if isinstance(v, TableRef):
            if any((k or "TIME").upper() in ("TIME", "FREQ") for k in v.table.var or ("TIME",)):
                out[v.name] = v
        elif isinstance(v, dict):
            for x in v.values():
                look(x)
        elif isinstance(v, tuple):
            for x in v:
                look(x)
    for table in (s.db.d, s.db.f, s.db.sfe, s.db.bf, s.db.bfe):
        look(table)
    return list(out.values())


def loads(s, P, keys: np.ndarray, ramped: np.ndarray, was=None, imag=None):
    """(loads, constants, factors, imaginary factors, plain): patterns (p, 6 n) in nodal axes, factors (p, steps).

    *keys*: the time or frequency of every step; *ramped*: how far the loads have gone; *was*: (loads, constants) of the last
    step, the constants with those of tables at the first of the keys.  The first *plain* patterns are not from tables."""
    n = 6 * len(P.xyz)
    tables, now, one = _tables(s), (P.total, P.const), []
    for t in tables:
        Q = problem(s, {t.name: 1.0})
        mixed.prepare(Q)
        one.append((Q.total - now[0], Q.const - now[1]))
    parts, factors = [now], [ramped]
    over = [np.array([t.at(TIME=float(k), FREQ=float(k)) for k in keys]) for t in tables]
    if was is not None:
        was = was[0], was[1] - sum((v[1] * f[0] for v, f in zip(one, over)), np.zeros(n))
        if np.any(was[0]) or np.any(was[1]):
            parts.append(was)
            factors.append(1.0 - ramped)
    plain = len(parts)
    parts, factors = parts + one, factors + over
    factors, zero = np.array(factors), None
    if imag is not None:
        parts.append(imag)
        zero = np.zeros((len(parts), len(keys)))
        zero[-1] = ramped
        factors = np.vstack([factors, np.zeros(len(keys))])
    return np.array([p[0] for p in parts]).reshape(-1, n), np.array([p[1] for p in parts]).reshape(-1, n), factors, zero, plain


def known(P, values: dict) -> np.ndarray:
    """The displacements that go with other values of the prescribed ones."""
    keep = P.relations.known
    rows = P.relations.rows
    try:
        P.relations.known = {d: values.get(d, 0.0) for d in keep}
        P.relations.rows = {d: (f, h, 0.0) for d, (f, h, _c) in rows.items()}
        return P.relations.map(P.is_active)[3]
    finally:
        P.relations.known, P.relations.rows = keep, rows


def _imaginary(s, P):
    """The imaginary parts of D and F, or None."""
    at = {n: k for k, n in enumerate(P.ids)}
    f = np.zeros(6 * len(P.xyz))
    for (n, lab), v in s.db.fi.items():
        if n in at and v and lab in s.db.f.get(n, {}):
            f[6 * at[n] + "XYZ".index(lab[1]) + 3 * (lab[0] == "M")] += v
    d = {6 * at[n] + AXES.index(lab): v for (n, lab), v in s.db.di.items() if n in at and lab in AXES and lab in s.db.d.get(n, {})}
    return (f, known(P, d)) if np.any(f) or any(d.values()) else None


# ------------------------------------------------------------------------------------------------ harmonic
def frequencies(s) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) of the substeps, and how far the loads have gone at each."""
    fb, fe = s.db.an.get("harfrq", (0.0, 0.0))
    n = int(s.db.an.get("nsubst", (1,))[0]) or 1
    if "harfrq" not in s.db.an:
        raise ApdlError("a harmonic analysis needs its frequencies: HARFRQ,FREQB,FREQE")
    if not fe or fe == fb:
        f = np.array([fb or fe])
    else:
        f = fb + (fe - fb) * np.arange(1, n + 1) / n
    if s.db.an.get("kbc", True):
        if "kbc" not in s.db.an and len(f) > 1:
            s.out(" KBC was not given: the loads have the same size at every frequency (KBC,0 would ramp them over the substeps)")
        return f, np.ones(len(f))
    return f, np.arange(1, len(f) + 1) / len(f)


def harmonic(s):
    from .target_elmer import run_module
    f, ramped = frequencies(s)
    P = problem(s, {})
    if s.db.an.get("pstres"):
        stiffened(s, P)
    mixed.prepare(P)
    damped = dampen(s, P, s.db.an.get("dmprat", 0.0))
    imag = _imaginary(s, P)
    L, c, fr, fi, _plain = loads(s, P, f, ramped, imag=imag)
    fi = np.zeros_like(fr) if fi is None else fi
    if warm(P) and np.ptp(ramped):
        raise Unsupported("temperatures that are ramped over the frequencies (KBC,0) are not translated yet")
    w = 2 * np.pi * f
    where = begin(s, P, f"harmonic, {len(f)} frequencies{'' if damped else ', no damping'}")
    tail = [np.array([len(f), len(L), 0, 0], np.int32), L, c, w, fr.T.astype(float), fi.T.astype(float)]
    out = run_module(P, where, not s.check_only, kind=2, tail=tail)
    if not out:
        return s.out(f" translated to {where}; not solved")
    v = np.fromfile(out, float, offset=8).reshape(len(f), 2, -1, 6)
    shapes = [mixed.to_global(P, x[0]) + 1j * mixed.to_global(P, x[1]) for x in v]
    total = [(L.T @ (fr[:, k] + 1j * fi[:, k])) for k in range(len(f))]
    keep_harmonic(s, P, f, shapes, total, where)


def keep_harmonic(s, P, f, shapes, total, where, check=True):
    from .solve import Solution
    w = 2 * np.pi * np.asarray(f)

    def detail(k):
        u = shapes[k].reshape(-1)
        parts = [mixed.times(P, "K", u), -w[k] ** 2 * mixed.times(P, "M", u), 1j * w[k] * mixed.times(P, "C", u), 1j * mixed.times(P, "H", u)]
        rest = mixed.to_nodal(P, sum(parts).reshape(-1, 6)).reshape(-1) - total[k]
        size = sum(np.abs(p) for p in parts) + np.abs(total[k])
        (r, a), (i, b) = (mixed.balance(P, x, size, mixed.rough(P, u)) for x in (rest.real, rest.imag))
        st, table = both(P, shapes[k])
        return {"stress": st, "reaction": r + 1j * i, "applied": total[k].reshape(-1, 6), "imbalance": max(a, b), "table": table}
    sol = Solution(P, s.target, None, None, None, None, 0.0, [], shapes, where, kind="harmonic", labels=[float(x) for x in f],
                   substeps=list(range(1, len(f) + 1)), detail=detail)
    top = [np.abs(np.asarray(u)[:, :3]).max() for u in shapes]
    k = int(np.argmax(top))
    s.out(f" solved; the largest displacement, {top[k]:.6g}, comes at {f[k]:.6g} Hz")
    if check:
        worst = max(sol.detail(k)["imbalance"] for k in {0, k, len(f) - 1})
        s.out(f" out of balance {worst:.2e}")
        if worst > 1e-4:
            s.diag("error", f"the solution is not in balance: {worst:.1e} of the largest force is left at a free node")
    s.solutions.append(sol)


def warm(P) -> bool:
    """Whether something strains the elements by itself, or acts along them: that is a part of their results."""
    return any(np.any(q.free) for q in P.sheets) or any(left is not None for *_r, left in P.solids) \
        or any(how[5] is not None for _c, _n, _k, how, _b, _l in P.solids) or any(m.eps0 or np.any(m.q) for m in P.members)


def _cold(P, u) -> tuple:
    """Stresses and element results of a displacement alone, without what heat and loads along the elements add."""
    sheets, solids, members = [(q, q.free) for q in P.sheets], P.solids, [(m, m.eps0, m.q) for m in P.members]
    try:
        P.solids = [(c, n, code, (*how[:5], None), B, None) for c, n, code, how, B, _l in solids]
        for q in P.sheets:
            q.free = np.zeros_like(q.free)
        for m in P.members:
            m.eps0, m.q = 0.0, np.zeros_like(m.q)
        return mixed.stresses(P, u)
    finally:
        P.solids = solids
        for q, v in sheets:
            q.free = v
        for m, e, q in members:
            m.eps0, m.q = e, q


def both(P, u) -> tuple:
    """Stresses and element results of a complex displacement."""
    from .solve import combine
    return tuple(combine(lambda x, y: x + 1j * y, a, b) for a, b in zip(mixed.stresses(P, u.real), _cold(P, u.imag)))


# ------------------------------------------------------------------------------------------------ transient
def rule(s) -> np.ndarray:
    """gamma, beta, alpha_f and alpha_m of the time integration (TINTP): APDL's Newmark method, or HHT."""
    t = s.db.an.get("tintp", {})
    g = t.get("GAMMA", 0.005)
    af, am = t.get("ALPHAF", 0.0), t.get("ALPHAM", 0.0)
    if s.db.an.get("trnopt", {}).get("rule") in ("HHT", "1") and "ALPHAF" not in t:
        af = g
    beta, gamma = t.get("ALPHA", (1 + g) ** 2 / 4), t.get("DELTA", 0.5 + g)
    if gamma < 0.5 or beta < (0.5 + gamma) ** 2 / 4 - 1e-12:
        s.warn("TINTP: these values can make the time integration unstable")
    return np.array([gamma, beta, af, am])


def _motion(s, P, st) -> list[np.ndarray]:
    """Displacement, velocity and acceleration (6 n, nodal axes) the load step starts from."""
    out = [np.zeros((len(P.ids), 6)) for _ in range(3)]
    if st.step:
        ids, was = st.data["ids"], st.data["motion"]
        at = {n: k for k, n in enumerate(ids)}
        for k, n in enumerate(P.ids):
            if n in at:
                for a, b in zip(out, was):
                    a[k] = b[at[n]]
    else:
        at = {n: k for k, n in enumerate(P.ids)}
        for n, v in s.db.ic.items():
            for lab, (x, rate) in v.items():
                if n in at and lab in AXES:
                    out[0][at[n], AXES.index(lab)], out[1][at[n], AXES.index(lab)] = x, rate
    return [a.reshape(-1) for a in out]


def _was(P, st, u0):
    """The loads at the end of the last step, for the nodes of this one; prescribed displacements start from where they are."""
    f = np.zeros((len(P.ids), 6))
    if "loads" in st.data:
        at = {n: k for k, n in enumerate(st.data["ids"])}
        for k, n in enumerate(P.ids):
            if n in at:
                f[k] = st.data["loads"][at[n]]
    c = known(P, {d: float(u0[d]) for d in P.relations.known})
    return f.reshape(-1), c + P.const - known(P, P.relations.known)         # the last: the constants of constraint equations


def transient(s):
    from .solve import Solution
    from .target_elmer import run_module
    st = stepping.state(s, "transient")
    moving = s.db.an.get("timint", {}).get("STRUC", True)
    Q = stepping.plan(s, st, moving)
    n = len(Q.times) if moving else 1
    P = problem(s, {})
    if s.db.an.get("pstres"):
        stiffened(s, P)
    mixed.prepare(P)
    dampen(s, P)
    if s.db.an.get("dmprat") or any(b.H is not None for b in P.blocks):
        s.warn("DMPRAT, DMPSTR, DMPR and DMPS have no effect in a full transient analysis: use ALPHAD and BETAD")
        for b in P.blocks:
            b.H = None
    u0, v0, a0 = _motion(s, P, st)
    was = _was(P, st, u0)
    times = np.concatenate([[Q.t0], Q.times]) if moving else Q.times[-1:]
    ramp = np.concatenate([[0.0], Q.part()]) if moving else np.ones(1)
    L, c, factors, _i, plain = loads(s, P, times, ramp, was)
    keep = stepping.stored(s, n)
    where = begin(s, P, f"transient, {n} time steps to {Q.times[-1]:g}" if moving else "transient, a static step (TIMINT,OFF)")
    R = rule(s)
    if moving:
        flags = np.zeros(n, np.int32)
        flags[keep] = 1
        tail = [np.array([n, len(L), 0, 0], np.int32), L, c, np.array([Q.dt, *R]), factors.T.astype(float), flags, u0, v0, a0]
    else:
        tail = [np.array([1, len(L), 0, 0], np.int32), L, c, factors.T.astype(float)]
    out = run_module(P, where, not s.check_only, kind=3 if moving else 4, tail=tail)
    if not out:
        return s.out(f" translated to {where}; not solved")
    v = np.fromfile(out, float, offset=8)
    if moving:
        v = v.reshape(len(keep), 3, -1)
    else:                                                                    # APDL takes the speed from how far a static step went
        u = v.reshape(-1)
        still = len(Q.times) > 1 and not Q.ramped
        v = np.array([[u, np.zeros_like(u) if still else (u - u0) / (Q.times[-1] - Q.t0), np.zeros_like(u)]])
    if not np.all(np.isfinite(v)):
        raise ApdlError("the model cannot be solved: a part of it can move freely")
    motion = [[mixed.to_global(P, x.reshape(-1, 6)) for x in row] for row in v]
    where_in = [k + 1 for k in keep] if moving else [0]

    def detail(k):
        u, vel, acc = (x.reshape(-1) for x in motion[k])
        total = L.T @ factors[:, where_in[k]]
        if ramp[where_in[k]] < 1 and warm(P):
            raise Unsupported("element results of a substep where temperatures or loads along beams are still being ramped are not "
                              "translated yet; those of the end of the load step are")
        parts = [mixed.times(P, "K", u)] + ([mixed.times(P, "M", acc), mixed.times(P, "C", vel)] if moving else [])
        rest = mixed.to_nodal(P, sum(parts).reshape(-1, 6)).reshape(-1) - total
        react, imb = mixed.balance(P, rest, sum(np.abs(p) for p in parts) + np.abs(total), mixed.rough(P, u))
        stress, table = mixed.stresses(P, motion[k][0])
        return {"stress": stress, "reaction": react, "applied": total.reshape(-1, 6), "imbalance": imb if not R[2] and not R[3] else 0.0,
                "table": table, "vel": motion[k][1], "acc": motion[k][2]}
    sol = Solution(P, s.target, None, None, None, None, 0.0, [], [m[0] for m in motion], where, kind="transient",
                   labels=[float(Q.times[k]) for k in keep] if moving else [float(Q.times[-1])], substeps=[k + 1 for k in keep], detail=detail)
    last = sol.view(len(motion) - 1)
    s.out(f" solved; the largest displacement at time {last.time:g} is {np.abs(last.u[:, :3]).max():.6g}; out of balance {last.imbalance:.2e}")
    if last.imbalance > 1e-4:
        s.diag("error", f"the solution is not in balance: {last.imbalance:.1e} of the largest force is left at a free node")
    st.time, st.step = float(Q.times[-1]), st.step + 1
    st.data = {"ids": list(P.ids), "motion": [x.reshape(-1, 6) for x in v[-1]], "loads": (L[:plain].T @ factors[:plain, -1]).reshape(-1, 6)}
    s.solutions.append(sol)
