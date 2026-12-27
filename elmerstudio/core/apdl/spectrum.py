"""Response spectra and random vibration: how a structure answers a shaken base or forces that are known by their spectrum."""
from __future__ import annotations

import numpy as np

from . import dynamics, mixed, modal
from .commands import command
from .values import ApdlError, Unsupported


# ------------------------------------------------------------------------------------------------ commands
@command("SPOPT")
def _spopt(s, a):
    s.db.an["spopt"] = (a.label(1, "SPRS", "MPRS", "DDAM", "PSD", default="SPRS"), a.int(2, 0))


@command("SVTYP")
def _svtyp(s, a):
    s.db.an["svtyp"] = (a.int(1, 0), a.num(2, 1.0, nonzero=True))


@command("SED")
def _sed(s, a):
    if not a.blank(4):
        raise Unsupported("SED for a named component is not supported yet")
    s.db.an["sed"] = np.array([a.num(k, 0.0) for k in (1, 2, 3)])


@command("FREQ")
def _freq(s, a):
    have = s.db.an.setdefault("sv", {"freq": [], "curves": {}})
    more = [a.num(k) for k in range(1, 10) if not a.blank(k)]
    if not more:
        s.db.an["sv"] = {"freq": [], "curves": {}}
    have["freq"] += more


@command("SV")
def _sv(s, a):
    have = s.db.an.setdefault("sv", {"freq": [], "curves": {}})
    have["curves"].setdefault(a.num(1, 0.0), []).extend(a.num(k) for k in range(2, 11) if not a.blank(k))


@command("SRSS", "CQC", "GRP", "DSUM", "NRLSUM", "ROSE")
def _combine(s, a):
    how, lab = a.name, a.label(2, "DISP", "VELO", "ACEL", default="DISP")
    td = a.num(3, 0.0) if how in ("DSUM", "ROSE") else 0.0
    if how in ("DSUM", "ROSE") and td <= 0:
        raise ApdlError(f"{how} needs the duration of the earthquake")
    if a.raw(4).upper() == "TOTAL" or a.raw(5).upper() == "TOTAL":
        raise Unsupported(f"{how} with the inertia forces (TOTAL) is not supported yet")
    absolute = "YES" in (a.raw(3).upper(), a.raw(4).upper())
    s.db.an["combine"] = (how, a.num(1, 0.001), lab, td, absolute)


@command("PSDUNIT")
def _psdunit(s, a):
    kind = a.label(2, "FORC", "PRES", "DISP", "VELO", "ACEL", "ACCG", default="ACEL")
    _psd(s, a.int(1, 1))["unit"] = (kind, a.num(3, 386.4, nonzero=True))


@command("PSDFRQ")
def _psdfrq(s, a):
    one, two = a.int(1, 1), a.int(2, 0)
    if two and two != one:
        raise Unsupported("cross spectra between two PSD tables are not supported yet")
    _psd(s, one)["freq"] += [a.num(k) for k in range(3, 10) if not a.blank(k)]


@command("PSDVAL")
def _psdval(s, a):
    _psd(s, a.int(1, 1))["value"] += [a.num(k) for k in range(2, 9) if not a.blank(k)]


@command("PFACT")
def _pfact(s, a):
    """How a PSD table shakes the model: the supports with the D that are there now (or along SED), or the forces F."""
    if a.label(3, "WAVE", "SPATIAL", default="") if not a.blank(3) else "":
        raise Unsupported("PFACT with partly correlated excitation is not supported yet")
    t = _psd(s, a.int(1, 1))
    if a.label(2, "BASE", "NODE", default="BASE") == "NODE":
        t["load"] = ("NODE", {n: dict(f) for n, f in s.db.f.items()})
    elif any(v for d in s.db.d.values() for v in d.values()):
        t["load"] = ("BASE", {n: dict(d) for n, d in s.db.d.items()})
    elif np.any(s.db.an.get("sed", np.zeros(3))):
        t["load"] = ("SED", s.db.an["sed"])
    else:
        raise ApdlError("PFACT,,BASE: give the supports that are shaken a unit displacement (D), or a direction with SED")


@command("PSDRES")
def _psdres(s, a):
    lab = a.label(1, "DISP", "VELO", "ACEL", default="DISP")
    s.db.an.setdefault("psdres", {})[lab] = a.label(2, "REL", "ABS", "OFF", default="REL")


@command("PSDCOM")
def _psdcom(s, a):
    if a.raw(3).upper() == "TOTAL":
        raise Unsupported("PSDCOM with the inertia forces (TOTAL) is not supported yet")
    s.db.an["psdcom"] = (a.num(1, 0.0001), a.int(2, 0))


def _psd(s, n: int) -> dict:
    return s.db.an.setdefault("psd", {}).setdefault(n, {"unit": ("ACEL", 1.0), "freq": [], "value": [], "load": None})


def solve(s):
    kind, count = s.db.an.get("spopt", ("SPRS", 0))
    if kind in ("MPRS", "DDAM"):
        raise Unsupported(f"SPOPT,{kind} is not supported yet")
    M = modal.modes_of(s, "a spectrum analysis").part(1, count)
    if M.freqs.min() < 1e-4 * M.freqs.max():
        raise ApdlError("the model can move freely (it has modes of 0 Hz): a spectrum analysis needs its supports")
    return response(s, M) if kind == "SPRS" else random(s, M)


# ------------------------------------------------------------------------------------------------ response spectrum
def value(s, f: float, z: float) -> float:
    """The spectrum at a frequency (Hz) and damping ratio, between its points on logarithmic scales, held at its ends."""
    table = s.db.an.get("sv", {"freq": [], "curves": {}})
    x, curves = np.array(table["freq"], float), dict(sorted(table["curves"].items()))
    if not len(x) or not curves:
        raise ApdlError("a response spectrum needs its frequencies (FREQ) and its values (SV)")
    if np.any(np.diff(x) <= 0) or x[0] <= 0:
        raise ApdlError("FREQ: the frequencies must be positive and ascend")
    rows = []
    for damp, y in curves.items():
        if len(y) != len(x):
            raise ApdlError(f"SV,{damp:g} has {len(y)} values for {len(x)} frequencies")
        if min(y) <= 0:
            raise ApdlError("SV: the values must be positive")
        rows.append(np.exp(np.interp(np.log(f), np.log(x), np.log(y))))
    d = np.array(list(curves))
    if len(d) == 1:
        return float(rows[0])
    d = np.maximum(d, 1e-6)
    return float(np.exp(np.interp(np.log(max(z, 1e-6)), np.log(d), np.log(rows))))


def response(s, M):
    from .solve import Solution, combine
    P, w = M.P, M.w
    kind, fact = s.db.an.get("svtyp", (0, 1.0))
    if kind not in (0, 1, 2, 3):
        raise Unsupported(f"SVTYP,{kind} is not supported yet: use SPOPT,PSD for random vibration" if kind == 4 else f"SVTYP,{kind} is not known")
    z = modal.ratios(s, M)
    S = np.array([value(s, f, d) for f, d in zip(M.freqs, z)]) * fact
    if kind == 1:
        g = modal._push(M, _nodes(s, M, s.db.f)[None])[:, 0]
        if not np.any(g):
            raise ApdlError("SVTYP,1 needs the forces the spectrum belongs to (F)")
    else:
        d = s.db.an.get("sed", np.zeros(3))
        if not np.any(d):
            raise ApdlError("a response spectrum needs the direction of the shaking: SED")
        d = d / np.linalg.norm(d)
        g = M.participation(M.rigid(d))
    A = S * g / {0: w, 1: w ** 2, 2: w ** 2, 3: 1.0}[kind]
    M.cache["MCOEF"], M.cache["PFACT"], M.cache["EFFM"] = A, g, g * g
    s.db.modal["spectrum"] = M
    s.out(f" SOLVE: response spectrum, {len(w)} modes")
    s.out("  mode    frequency      spectrum    participation   coefficient   mass share")
    whole = 1.0 if kind == 1 else float(M.rigid(d) @ mixed.times(P, "M", M.rigid(d)))
    for k in range(len(w)):
        s.out(f" {k + 1:5d} {M.freqs[k]:12.6g} {S[k]:13.6g} {g[k]:15.6g} {A[k]:13.6g}" + ("" if kind == 1 else f" {g[k] ** 2 / whole:12.4f}"))
    if kind != 1:
        s.out(f" these modes hold {100 * (g @ g) / whole:.1f} % of the mass")
    shapes, how = [m.reshape(-1, 6) for m in M.shapes], s.db.an.get("combine")
    parts = _parts(P, shapes)
    if how is None:
        s.out(" the modes are not combined: give SRSS, CQC, GRP, DSUM, NRLSUM or ROSE before SOLVE")
        sol = Solution(P, s.target, None, None, None, None, 0.0, [], shapes, "", kind="spectrum", labels=[float(f) for f in M.freqs], detail=parts)
        return s.solutions.append(sol)
    name, least, lab, td, absolute = how
    on = np.flatnonzero(np.abs(A) > least * np.abs(A).max())
    c = (A * w ** {"DISP": 0, "VELO": 1, "ACEL": 2}[lab])[on]
    W, keep = weights(name, w[on], z[on], td)
    keep = keep and not absolute
    s.out(f" {name}: {len(on)} of the {len(w)} modes count")

    def together(*x):
        r = np.array(x, float) * c.reshape(-1, *[1] * np.ndim(x[0]))
        if W is None:                                                        # NRLSUM: the largest one, and the root of the others
            r = np.abs(r)
            top = r.max(axis=0)
            return top + np.sqrt(np.maximum((r ** 2).sum(axis=0) - top ** 2, 0.0))
        r = r if keep else np.abs(r)
        return np.sqrt(np.abs(np.einsum("i...,ij,j...->...", r, W, r)))
    whole_u = together(*[shapes[k] for k in on])

    def detail(k):
        if k < len(shapes):
            return parts(k)
        own = [parts(j) for j in on]
        return {x: combine(together, *(o[x] for o in own)) for x in ("stress", "table", "reaction")} | {"applied": np.zeros((len(P.xyz), 6))}
    s.solutions.append(Solution(P, s.target, None, None, None, None, 0.0, [], [*shapes, whole_u], "", kind="spectrum",
                                labels=[*(float(f) for f in M.freqs), 0.0], detail=detail))
    modal.write_mcom(s)
    s.out(f" the largest combined displacement is {whole_u[:, :3].max():.6g}")


def _parts(P, shapes):
    """Results that go with every mode shape."""
    from .solve import of_mode
    return of_mode(P, shapes)


def weights(name: str, w, z, td):
    """(matrix, whether the signs count) of a rule to combine modes; None: NRLSUM."""
    r, n = w[None, :] / w[:, None], len(w)
    if name == "NRLSUM":
        return None, False
    if name == "SRSS" or n == 1:
        return np.eye(n), True
    if name == "GRP":
        r = np.maximum(r, 1 / r)
        return (r - 1 <= 0.1 + 1e-12).astype(float), False
    if name == "CQC":
        if np.any(z <= 0):
            raise ApdlError("CQC needs damping: DMPRAT, MDAMP, ALPHAD, BETAD or MP,DMPR")
        a, b = z[:, None], z[None, :]
        return 8 * np.sqrt(a * b) * (a + r * b) * r ** 1.5 / ((1 - r ** 2) ** 2 + 4 * a * b * r * (1 + r ** 2) + 4 * (a ** 2 + b ** 2) * r ** 2), True
    wd, zd = w * np.sqrt(np.maximum(1 - z ** 2, 0.0)), z + 2 / (td * w)
    zw = zd * w
    return 1 / (1 + ((wd[:, None] - wd[None, :]) / (zw[:, None] + zw[None, :])) ** 2), name == "ROSE"


def _nodes(s, M, forces: dict) -> np.ndarray:
    """Forces on nodes as a vector (6 n) in nodal axes."""
    at, out = {n: k for k, n in enumerate(M.P.ids)}, np.zeros(6 * len(M.P.ids))
    for n, f in forces.items():
        for lab, v in f.items():
            if n in at and v:
                out[6 * at[n] + "XYZ".index(lab[1]) + 3 * (lab[0] == "M")] += v
    return out


# ------------------------------------------------------------------------------------------------ random vibration
def _static(s, M, held: dict) -> np.ndarray:
    """The displacements (6 n, global axes) when the supports are moved slowly."""
    from .target_elmer import run_module
    P, at = M.P, {n: k for k, n in enumerate(M.P.ids)}
    known = {}
    for n, d in held.items():
        for lab, v in d.items():
            if n in at and lab in dynamics.AXES and 6 * at[n] + dynamics.AXES.index(lab) in P.relations.known:
                known[6 * at[n] + dynamics.AXES.index(lab)] = v
    c = dynamics.known(P, known)
    tail = [np.array([1, 1, 0, 0], np.int32), np.zeros((1, len(c))), c[None], np.ones((1, 1))]
    out = run_module(P, dynamics.folder(s) + "base", True, kind=4, tail=tail)
    return mixed.to_global(P, np.fromfile(out, float, offset=8).reshape(-1, 6)).reshape(-1)


def grid(lo: float, hi: float, freqs, z) -> np.ndarray:
    """Frequencies to integrate over, close together where a mode resonates."""
    x = [np.geomspace(lo, hi, 2000)]
    t = np.tan(np.linspace(-1.5, 1.5, 401))
    x += [f * (1 + max(d, 1e-5) * t) for f, d in zip(freqs, z)]
    x = np.unique(np.concatenate(x))
    return np.concatenate([[lo], x[(x > lo) & (x < hi)], [hi]])


def random(s, M):
    from .solve import Solution, combine
    P, w, z = M.P, M.w, modal.ratios(s, M)
    if np.any(z <= 0):
        raise ApdlError("random vibration needs damping: DMPRAT, MDAMP, ALPHAD, BETAD or MP,DMPR")
    tables = {k: t for k, t in s.db.an.get("psd", {}).items() if t["freq"] or t["value"]}
    if not tables:
        raise ApdlError("random vibration needs a spectrum: PSDUNIT, PSDFRQ, PSDVAL and PFACT")
    want = {"DISP": "REL", "VELO": "OFF", "ACEL": "OFF"} | s.db.an.get("psdres", {})
    m, statics, joint = len(w), [], {lab: [] for lab in want}
    for num, t in sorted(tables.items()):
        x, y, (unit, gravity) = np.array(t["freq"], float), np.array(t["value"], float), t["unit"]
        if len(x) != len(y) or len(x) < 2 or np.any(np.diff(x) <= 0) or x[0] <= 0 or y.min() <= 0:
            raise ApdlError(f"PSD table {num} needs as many positive values as frequencies, at least 2, and the frequencies must ascend")
        if t["load"] is None:
            raise ApdlError(f"PSD table {num} is not applied to the model: PFACT")
        how, what = t["load"]
        if unit == "PRES" or (unit == "FORC") != (how == "NODE"):
            raise Unsupported(f"PSDUNIT,,{unit} with PFACT,,{'NODE' if how == 'NODE' else 'BASE'} is not supported yet")
        f = grid(x[0], x[-1], M.freqs, z)
        om = 2 * np.pi * f
        S = np.exp(np.interp(np.log(f), np.log(x), np.log(y)))
        H = 1 / (w[:, None] ** 2 - om ** 2 + 2j * z[:, None] * w[:, None] * om)
        if how == "NODE":
            T, u = modal._push(M, _nodes(s, M, what)[None]) * H, None
        else:                                                                # what follows is per unit of base acceleration
            u = M.rigid(what) if how == "SED" else _static(s, M, what)
            T = -M.participation(u)[:, None] * H
            S = S * {"DISP": om ** 4, "VELO": om ** 2, "ACEL": 1.0, "ACCG": gravity ** 2}[unit]
        T = np.vstack([T, -1 / om ** 2 if u is not None else 0 * om])        # the last one: the base itself
        statics.append(u if u is not None else np.zeros(6 * len(P.xyz)))
        dx = np.diff(f)
        dx = np.concatenate([[dx[0] / 2], (dx[1:] + dx[:-1]) / 2, [dx[-1] / 2]])
        for k, lab in enumerate(("DISP", "VELO", "ACEL")):
            R = T * om ** k
            if want[lab] != "ABS":
                R = np.vstack([R[:-1], 0 * om])
            joint[lab].append(((R * (S * dx)) @ R.conj().T).real)
    least = s.db.an.get("psdcom", (0.0, 0))[0]
    shapes = [x.reshape(-1, 6) for x in M.shapes]
    bases = [x.reshape(-1, 6) for x in statics]
    s.out(f" SOLVE: random vibration, {m} modes, {len(tables)} PSD table(s)")
    parts, still = _parts(P, shapes), _parts(P, bases)
    made = {}

    def sigma(lab):
        def add(*x):
            r, out = np.array(x[:m], float), 0.0
            for k, Q in enumerate(joint[lab]):
                own = np.concatenate([r, np.array(x[m + k], float)[None]])
                size = np.sqrt(np.diag(Q))
                on = np.flatnonzero(size > least * size[:m].max())
                out = out + np.einsum("i...,ij,j...->...", own[on], Q[np.ix_(on, on)], own[on])
            return np.sqrt(np.maximum(out, 0.0))
        return add

    def detail(lab):
        def work(_k):
            own = made.setdefault("own", [*(parts(j) for j in range(m)), *(still(j) for j in range(len(bases)))])
            add = sigma(lab)
            new = {x: combine(add, *(o[x] for o in own)) for x in ("stress", "table", "reaction")}
            root = np.array([[1, -.5, -.5, 0, 0, 0], [-.5, 1, -.5, 0, 0, 0], [-.5, -.5, 1, 0, 0, 0], [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 0, 0, 3]])
            val, vec = np.linalg.eigh(root)
            half = vec * np.sqrt(np.maximum(val, 0.0))                       # eqv^2 = |stress . half|^2
            eqv = combine(lambda *x: np.sqrt((add(*(np.asarray(y) @ half for y in x)) ** 2).sum(axis=-1)), *(o["stress"] for o in own))
            return new | {"applied": np.zeros((len(P.xyz), 6)), "eqv": eqv}
        return work
    none = np.zeros((len(P.xyz), 6))
    s.db.first = len(s.solutions)
    s.solutions.append(Solution(P, s.target, None, None, None, None, 0.0, [], shapes, "", kind="modal", labels=[float(f) for f in M.freqs], detail=parts))
    s.solutions.append(Solution(P, s.target, None, None, None, None, 0.0, [], bases, "", kind="static", labels=[float(k) for k in sorted(tables)], detail=still))
    for lab in ("DISP", "VELO", "ACEL"):
        if want[lab] == "OFF":
            s.solutions.append(Solution(P, s.target, None, None, none, none, 0.0, [], [none], "", kind="psd", labels=[0.0], detail=_absent(lab)))
            continue
        u = sigma(lab)(*shapes, *bases)
        s.solutions.append(Solution(P, s.target, None, None, None, None, 0.0, [], [u], "", kind="psd", labels=[0.0], detail=detail(lab)))
        s.out(f" 1-sigma {dict(DISP='displacements', VELO='velocities', ACEL='accelerations')[lab]} "
              f"({'relative to the base' if want[lab] == 'REL' else 'absolute'}): SET,{dict(DISP=3, VELO=4, ACEL=5)[lab]},1; the largest is {u[:, :3].max():.6g}")
    s.db.result = (s.db.first + 2, 0)


def _absent(lab):
    def detail(_k):
        raise ApdlError(f"this result was not asked for: PSDRES,{lab},REL or ABS before SOLVE")
    return detail
