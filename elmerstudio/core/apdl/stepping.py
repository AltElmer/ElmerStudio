"""Load steps: their times, their substeps, and how the loads go from one step to the next (TIME, NSUBST, DELTIM, KBC)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .values import ApdlError, TableRef


@dataclass
class State:
    """What a load step hands to the next one of the same analysis."""
    time: float = 0.0
    loads: dict = field(default_factory=dict)         # load -> its value at the end
    step: int = 0
    data: dict = field(default_factory=dict)          # temperatures, displacements ... of the analysis


def state(s, kind: str) -> State:
    """The state the load step starts from; ANTYPE begins a new analysis."""
    have = s.db.state
    if have is None or have[0] != kind:
        s.db.state = have = (kind, State())
    return have[1]


@dataclass
class Steps:
    t0: float
    times: np.ndarray                                  # the ends of the substeps
    ramped: bool
    was: dict                                          # the loads of the last step
    now: dict = field(default_factory=dict)

    @property
    def dt(self) -> float:
        return float(self.times[-1] - self.t0) / len(self.times)

    def part(self) -> np.ndarray:
        """How far the loads have gone from their old to their new values at every substep."""
        return (self.times - self.t0) / (self.times[-1] - self.t0) if self.ramped else np.ones(len(self.times))

    def series(self, s, key, v, node=None, start=0.0) -> np.ndarray:
        """The values of a load at the ends of the substeps."""
        if isinstance(v, TableRef):
            out = np.array([table_value(s, v, node, t) for t in self.times])
        else:
            a = self.was.get(key, start)
            out = a + (v - a) * self.part()
        self.now[key] = float(out[-1])
        return out


def table_value(s, v: TableRef, node, t: float) -> float:
    where = {"TIME": float(t), "FREQ": float(t)}
    if node is not None:
        x = np.asarray(s.db.nodes[node].xyz if isinstance(node, (int, np.integer)) else node, float)
        where |= {"X": x[0], "Y": x[1], "Z": x[2]}
        if isinstance(node, (int, np.integer)):
            where["NODE"] = float(node)
    return v.at(**where)


def plan(s, st: State, transient: bool) -> Steps:
    an = s.db.an
    end = an.get("time") or 0.0
    if end <= st.time:
        end = st.time + 1.0
    n = 1
    if an.get("deltim", (0,))[0]:
        n = max(1, int(np.ceil((end - st.time) / an["deltim"][0] - 1e-9)))
    elif an.get("nsubst", (0,))[0]:
        n = max(1, int(an["nsubst"][0]))
    if n > 200000:
        raise ApdlError(f"the load step has {n} substeps: check TIME and DELTIM")
    if "kbc" in an:
        ramped = not an["kbc"]
    else:
        ramped = not transient                         # APDL's own choice
        if n > 1 and transient:
            s.out(" KBC was not given: the loads act in full from the first substep (KBC,0 would ramp them)")
    if transient and n == 1:
        s.warn("the load step has one time step: give NSUBST or DELTIM")
    return Steps(st.time, st.time + (end - st.time) * np.arange(1, n + 1) / n, ramped, st.loads)


def stored(s, n: int) -> list[int]:
    """The substeps whose results are kept (OUTRES), counted from 0; the last one always is."""
    args = [str(x).strip().upper() for x in s.db.an.get("control", {}).get("OUTRES", [])]
    how = args[1] if len(args) > 1 else ""
    if args and args[0] not in ("ALL", "BASIC", "NSOL", "RSOL", ""):
        how = ""
    if how == "ALL":
        return list(range(n))
    try:
        k = int(float(how))
    except ValueError:
        return [n - 1]
    if k < 0:                                          # that many, evenly spread
        return sorted({int(round((j + 1) * n / -k)) - 1 for j in range(-k)} | {n - 1})
    return sorted(set(range(k - 1, n, k)) | {n - 1}) if k else [n - 1]
