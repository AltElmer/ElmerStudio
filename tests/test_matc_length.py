"""MATC, Elmer's expression language, holds 4096 characters per expression and does not check: what is longer is cut off,
and Elmer reports success with a wrong solution.  Studio writes tables as functions and refuses what stays too long."""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elmerstudio.core import builder as B  # noqa: E402
from elmerstudio.core import sif as S  # noqa: E402
from elmerstudio.core import units  # noqa: E402
from elmerstudio.core.geometry import build_geometry  # noqa: E402


def _call(defs: dict, name: str, x: float) -> float:
    """The value of a written helper function: its functions of functions evaluated by Studio's own evaluator."""
    arg, body = re.fullmatch(rf"\$ function {name}\((\w+)\) \{{ _{name} = (.*) \}}", defs[name]).groups()
    funcs = {n: (lambda v, n=n: _call(defs, n, v)) for n in defs if n != name}
    return float(np.real(units.evaluate(body, {arg: x}, funcs)))


@pytest.mark.parametrize("n", (2, 5, 60, 500))
def test_a_table_as_functions_is_the_table(n):
    xs = np.cumsum(np.random.default_rng(n).uniform(0.1, 2.0, n)) - 5
    pts = list(zip(xs.tolist(), np.sin(xs).tolist()))
    defs = S.matc_sum("tab", "a", S.interp_terms(pts, "a"))
    assert max(map(len, defs.values())) <= S.MATC_MAX and (len(defs) > 1) == (n >= 60)
    for x in (xs[0] - 3, xs[0], 0.5 * (xs[0] + xs[1]), xs[n // 2], xs[-1], xs[-1] + 3):
        assert _call(defs, "tab", float(x)) == pytest.approx(np.interp(x, *zip(*pts)), abs=1e-9)


def test_the_limit_is_the_last_length_that_elmer_reads():
    S.check_matc(f'  Heat Source = Variable Time\n    Real MATC "{"1" * 4095}"\n$ {"a" * 4094}\n')
    with pytest.raises(S.SifError, match="'Heat Source' becomes 4096 characters"):
        S.check_matc(f'  Heat Source = Variable Time\n    Real MATC "{"1" * 4096}"')
    with pytest.raises(S.SifError, match="helper function 'f\\(x\\)' becomes"):
        S.check_matc("$ function f(x) { _f = " + "1" * 4096 + " }")


def _heat(source: str):
    m = B.new_model("2D", ["ht"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="1")
    geo = build_geometry(m, display=False)
    B.add_material(m, "Copper", all_domains=True)
    ht = m.component.child("physics.ht")
    B.add_feature(m, ht, "ht.source", geo.select("domain"), Q0=source)
    B.add_feature(m, ht, "ht.temperature", geo.select("boundary", xmax=1e-9), T0="293.15[K]")
    return m, geo


def _sif(m, geo):
    study = m.studies()[0]
    step = next(c for c in study.children if c.kind.startswith("study."))
    return S.build_sif(m, study, step, geo).text


def test_a_long_table_in_an_expression_stays_short():
    m, geo = _heat("3*q(T)+q(x)")
    m.create("func.interp", m.global_defs, fname="q", table=[{"x": str(i), "y": str(i * i)} for i in range(300)])
    text = _sif(m, geo)
    assert re.search(r"MATC \"[^\"]*sttab_q\(tx\(\d\)\)[^\"]*sttab_q\(tx\(\d\)\)", text)
    assert text.index("$ function sttab_q(") < text.index("Header") and max(map(len, text.splitlines())) < S.MATC_MAX


def test_an_expression_that_is_too_long_is_refused():
    m, geo = _heat("+".join(["sin(T)*x"] * 500))
    with pytest.raises(S.SifError, match="'Volumetric Heat Source' becomes .* at most 4095"):
        _sif(m, geo)
