"""The dissolving anode example against linear theory with a reaction resistance.

h' = K J, J = V/(h/s + R) for the gap h, and a'/a = -K J q/(1 + R s q) with q = k coth(k h) for the amplitude a.
"""
import math
import tempfile

import numpy as np

from elmerstudio.core.examples import dissolving_anode
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyRunner

K = 55.845e-3 / (2 * 96485.33212 * 7870.0)
V, S, R, LAM, L = 1.0, 10.0, 2e-5, 200e-6, 300e-6


def theory(t, res=R, n=4000):
    k, h, y = 2 * math.pi / LAM, L, 0.0
    for _ in range(n):                                   # midpoint rule for the gap and for ln a
        d = t / n
        hm = h + 0.5 * d * K * V / (h / S + R)
        j = V / (hm / S + R)
        q = k / math.tanh(k * hm)
        h, y = h + d * K * j, y - d * K * j * q / (1 + res * S * q)
    return h, y


def test_dissolving_anode_levels_as_theory_says(elmer):
    m = dissolving_anode()
    an = next(f for f in m.component.child("physics.cd").children if f.kind == "cd.es")
    sol = Solution(StudyRunner(m, m.studies()[0], tempfile.mkdtemp(prefix="es_diss_"), elmer).run()[-1])
    ids = None
    amp, gap = [], []
    for i in range(len(sol.frames)):
        sol.frame_index(i)
        if ids is None:
            ids = np.unique(np.concatenate([np.asarray(c).ravel() for b in sol.meta["selections"][an.tag]
                                            for _t, c in sol.topo.bnd[b]]))
        p = sol.topo.nodes[ids] * sol.scale
        p = p[np.argsort(p[:, 0])]
        mean = np.trapezoid(p[:, 1], p[:, 0]) / LAM
        amp.append(2 * np.trapezoid((p[:, 1] - mean) * np.cos(2 * math.pi * p[:, 0] / LAM), p[:, 0]) / LAM)
        gap.append(L - mean)
    t = sol.frames[-1].value
    h, y = theory(t)
    assert abs((gap[-1] - gap[0]) / (h - L) - 1) < 0.01, (gap[-1] - gap[0], h - L)
    assert abs(math.log(amp[-1] / amp[0]) / y - 1) < 0.03, (amp[-1] / amp[0], math.exp(y))
    assert abs(math.log(amp[-1] / amp[0]) / theory(t, res=0.0)[1] - 1) > 0.1       # the reaction resistance matters
