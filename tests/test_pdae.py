"""The pdae-asymp backend (Taylor polynomials, no mesh): discovery, refusals, the .pmo model with its STEP files, and
solutions compared with closed forms.

The tests of the first half need no solver.  Those with the ``pdae`` fixture run it, and skip where it is not installed.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time

import numpy as np
import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends import study_backend
from elmerstudio.core.backends.pdae import install, picture, runner
from elmerstudio.core.backends.pdae.pmo import check_model, translate
from elmerstudio.core.backends.pdae.refusal import PdaeRefusal
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.languages import parse
from elmerstudio.core.nodes import bind_results
from elmerstudio.core.results import Solution
from elmerstudio.core.study_runner import StudyCancelled, StudyNotConverged, StudyRunError, StudyRunner


# --------------------------------------------------------------------------- helpers
def _model(dim, physics, study="stationary", unit="mm"):
    m = B.new_model(dim, physics, study)
    g = m.component.child("geometry")
    g.props["unit"] = unit
    st = m.studies()[0]
    st.props["backend"] = "pdae"
    return m, g


def _add(m, g, kind, **props):
    n = m.create(kind, g)
    n.props.update(props)
    return n


def _material(m, domains=None, **values):
    n = B.add_material(m, "Air", domains, domains is None)
    n.props["values"] = {**(n.get("values") or {}), **{k: str(v) for k, v in values.items()}}
    return n


def _at(geo, axis, value, tol=1e-6):
    """The boundaries that lie in the plane x, y or z = value (geometry units)."""
    return [b for b, q in geo.bbox_of["boundary"].items() if abs(q[axis] - value) < tol and abs(q[axis + 3] - value) < tol]


def _physics(m, pid):
    return m.component.child(f"physics.{pid}")


def _solve(m, events=None, **study):
    st = m.studies()[0]
    st.props.update({"backend": "pdae", **study})
    cb = (lambda k, p: events.append((k, p))) if events is not None else None
    folders = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_pdae_"), None, on_event=cb).run()
    return [bind_results(m, Solution(f)) for f in folders]


def _pmo(m, step=None):
    with_geo = build_geometry(m, display=False)
    st = m.studies()[0]
    out = translate(m, st, step or st.children[0], with_geo)
    assert not [c for p in out for c in given_with_equals(p.text)], out[0].text
    return out


def given_with_equals(text: str) -> list[str]:
    """The boundary and initial conditions that give a value to one unknown or one slope and are written with = instead
    of :=.  Conditions that relate unknowns (convection, contact, tractions) are rightly written with =."""
    res = parse(text, language="pmo")
    assert res.ok, res.format_diagnostics(text)
    fields = {d.name for d in res.ast.decls if d.kind == "field"}

    def parts(e):
        if e.kind == "unary":
            return [e.value[1]]
        if e.kind == "binary":
            return list(e.value[1:])
        if e.kind == "call":
            return [a[1] if isinstance(a, tuple) else a for a in e.value[1]]
        return list(e.value) if e.kind in ("tuple", "if") else []

    def unknown(e) -> bool:
        name = e.value if e.kind == "ident" else e.value[0] if e.kind == "call" else None
        return name in fields or any(unknown(p) for p in parts(e))

    def alone(sides) -> bool:                        # the only unknown of a sum or product is one value or one slope
        having = [e for e in sides if unknown(e)]
        if len(having) != 1:
            return False
        (e,) = having
        if e.kind == "ident" or (e.kind == "call" and (e.value[0] in fields or e.value[0] == "pder")):
            return True
        return e.kind == "unary" or (e.kind == "binary" and e.value[0] != "^") if alone(parts(e)) else False

    return [text[eq.span.start:eq.span.end] for eq in res.ast.equations
            if eq.op == "=" and eq.section.startswith(("initial", "boundary")) and alone((eq.lhs, eq.rhs))]


def _hot_ring(tol="1e-6"):
    m, g = _model("2D", ["ht"])
    a, b = _add(m, g, "geom.circle", r="20"), _add(m, g, "geom.circle", r="10")
    _add(m, g, "geom.difference", input=[a.tag], tools=[b.tag])
    _material(m, k=50, rho=7850, Cp=475)
    geo = build_geometry(m, display=False)
    inner = [b for b, q in geo.bbox_of["boundary"].items() if max(map(abs, q)) < 11]
    outer = [b for b in geo.numbers["boundary"] if b not in inner]
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", inner, T0="373.15[K]")
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", outer, T0="293.15[K]")
    m.studies()[0].props["pdae_tol"] = tol
    return m, inner, outer


# =========================================================================== without the solver
def test_backend_is_a_choice_of_the_study():
    from elmerstudio.core.backends import BACKENDS
    assert "pdae" in dict(BACKENDS)
    m, _g = _model("2D", ["ht"])
    assert study_backend(m.studies()[0]) == "pdae"
    m2 = type(m).from_dict(json.loads(m.to_json()))
    assert study_backend(m2.studies()[0]) == "pdae"
    assert B.new_model("2D", ["ht"], "stationary").studies()[0].get("backend") == "elmer"      # nobody gets it unasked


@pytest.mark.parametrize("dim,physics,study", [
    ("2D", ["ht"], "stationary"), ("3D", ["ht"], "time"), ("2Daxi", ["ht"], "stationary"), ("2D", ["es"], "stationary"),
    ("2D", ["ec"], "stationary"), ("2D", ["tds"], "time"), ("2D", ["pde"], "stationary"), ("3D", ["solid"], "stationary"),
    ("2D", ["solid"], "eigen"), ("2D", ["acpr"], "freq"), ("2D", ["ec", "ht"], "stationary")])
def test_supported_combinations(dim, physics, study):
    m, _g = _model(dim, physics, study)
    assert check_model(m, m.studies()[0]) is None


@pytest.mark.parametrize("dim,physics,study,words", [
    ("2D", ["spf"], "stationary", "is not supported"), ("2Daxi", ["solid"], "stationary", "axisymmetric"),
    ("2D", ["solid"], "time", "cannot be solved in a"), ("2D", ["es"], "time", "cannot be solved in a"),
    ("2Daxi", ["acpr"], "freq", "axisymmetric")])
def test_refused_combinations_name_the_way_out(dim, physics, study, words):
    m, _g = _model(dim, physics, study)
    why = check_model(m, m.studies()[0])
    assert why and words in why and "Use Elmer" in why, why


@pytest.mark.parametrize("physics,kind,study", [("es", "es.terminal", "stationary"), ("es", "es.infinity", "stationary"),
                                                ("solid", "solid.damp", "eigen"), ("acpr", "acpr.efc", "freq")])
def test_refused_features_are_named(physics, kind, study):
    m, _g = _model("2D", [physics], study)
    f = m.create(kind, _physics(m, physics))
    why = check_model(m, m.studies()[0])
    assert why and f.label in why and "Use Elmer" in why, why
    f.enabled = False
    assert check_model(m, m.studies()[0]) is None


def test_every_feature_is_translated_or_refused():
    """A feature that is added to Elmer Studio later must not slip through: its keywords are checked one by one."""
    from elmerstudio.core.backends.pdae.pmo import Translator
    m, _g = _model("2D", ["ht"])
    ph = _physics(m, "ht")
    with pytest.raises(PdaeRefusal, match="'New Keyword' is not translated"):
        Translator.known(None, ph, "boundary 3", {"Heat Flux": 1.0, "New Keyword": 2.0}, {"Heat Flux"})


# settings that rightly change nothing in a stationary (acoustics: frequency domain) model
IDLE = {("pde.cfeq", "da"), ("solid.init", "ux"), ("solid.init", "uy"), ("pde.init", "u0"), ("tds.init", "c0"), ("ht.init", "T0")}


@pytest.mark.parametrize("pid", ["ht", "es", "ec", "tds", "pde", "solid", "acpr"])
def test_no_setting_is_dropped(pid):
    """Every feature of every supported interface, every number it asks for: it changes the .pmo model or is refused."""
    from elmerstudio.core.backends.pdae.pmo import STUDIES
    from elmerstudio.core.model import node_type
    from elmerstudio.core.physics import physics_def
    d, checked, lost = physics_def(f"physics.{pid}"), 0, []

    def text(kind, props):
        m, g = _model("2D", [pid], STUDIES[pid][0])
        _add(m, g, "geom.rectangle", w="20", h="10")
        _material(m, k=5, rho=1000, Cp=500, epsr=2, sigma=10, E=2e11, nu=0.3, c=343)
        geo = build_geometry(m, display=False)
        ph, t = _physics(m, pid), node_type(kind)
        f = ph.child(kind) if t.selection == "domain" else None
        f = f or B.add_feature(m, ph, kind, [1] if t.selection == "domain" else _at(geo, 0, 0))
        f.props.update(props)
        why = check_model(m, m.studies()[0])
        if why:
            raise PdaeRefusal(why)
        out = translate(m, m.studies()[0], m.studies()[0].children[0], geo)[0].text
        assert not given_with_equals(out), out
        return out

    for kind in [*d.domain, *d.boundary]:
        props = node_type(kind).props
        choices = [p for p in props if p.kind == "choice" and not p.key.endswith("_src")]
        for state in [{}] + [{c.key: v} for c in choices for v, _label in c.choices] + \
                [{p.key: True} for p in props if p.kind == "bool"]:
            shown = {**{p.key: p.default for p in props}, **state, "__sdim": 2}
            for p in props:
                if p.kind != "expr" or (kind, p.key) in IDLE or (p.visible is not None and not p.visible(shown)):
                    continue
                checked += 1
                try:
                    if text(kind, {**state, p.key: "7.25"}) == text(kind, {**state, p.key: "3.5"}):
                        lost.append((kind, state, p.key))
                except PdaeRefusal:
                    pass
    assert checked and not lost, lost


def test_model_text_and_step_names():
    m, inner, outer = _hot_ring()
    (p,) = _pmo(m)
    assert 'D1 = transclude("domain1.step", coords=(x, y))' in p.text
    assert "field Real T1(D1);" in p.text
    for b in inner:
        assert re.search(rf"on\(D1\.b{b}\): T1 := 373\.15 - ht_ref;", p.text), p.text
    for b in outer:
        assert f"on(D1.b{b}): T1 := 0;" in p.text
    assert "boundary algorithm" in p.text and "boundary equation" not in p.text          # nothing here relates unknowns
    assert "mesh" not in p.text.lower()
    d = tempfile.mkdtemp(prefix="es_pdae_")
    (path,) = runner.export_model(m, m.studies()[0], d)
    step = open(os.path.join(d, "domain1.step"), encoding="utf-8").read()
    assert open(path, encoding="utf-8").read() == p.text
    assert {f"b{b}" for b in inner + outer} == set(re.findall(r"EDGE_CURVE\s*\(\s*'(b\d+)'", step))
    assert "CIRCLE(" in step and "ELLIPSE(" not in step            # the exact outline, not a polygon
    assert ".MILLI.,.METRE." in step


def test_given_conditions_are_told_from_relations():
    text = ("model M\n  parameter Real k = 2;\n  domain Real x(start=0, end=1);\n  field Real u(x);\n  field Real v(x);\n"
            "equation\n  pder(u, x, 2) = 0;\n%s\nend M;\n")
    for given in ("u(0) = 1;", "k*u(0) = 1;", "at(x=1): -3*pder(u, x) = 5;", "at(x=0): 0 = u;", "at(x=0): k*(u - 3) = 0;"):
        assert given_with_equals(text % f"boundary equation\n  {given}") == [given]
        assert given_with_equals(text % f"initial equation\n  {given}") == [given]
    for other in ("equation\n  u(0) = u(1);", "equation\n  at(x=1): k*pder(u, x) = -2*u;", "equation\n  u(0)^2 = 1;",
                  "equation\n  at(x=1): k*(pder(u, x) + pder(v, x)) = 0;", "algorithm\n  u(0) := 1;"):
        assert not given_with_equals(text % f"boundary {other}"), other


def test_shipped_models_give_conditions_with_assignments():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = [os.path.join(d, f) for top in ("examples", "docs", "elmerstudio") for d, _s, fs in os.walk(os.path.join(root, top))
             for f in fs if f.endswith((".pmo", ".adoc", ".md"))]
    found = 0
    for path in files:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        whole = [text] if path.endswith(".pmo") else [t[0] for t in re.finditer(r"^model (\w+)\b.*?^end \1;", text, re.M | re.S)]
        for t in whole:
            found += 1
            assert not given_with_equals(t), path
    assert found


def test_editor_template_gives_conditions_with_assignments():
    pytest.importorskip("PySide6")
    from elmerstudio.ui.pdae import NEW_MODEL
    assert not given_with_equals(NEW_MODEL) and ":=" in NEW_MODEL


def test_example_models_are_written_with_assignments(monkeypatch):
    """The models of the examples and the tutorial, as the backend writes them."""
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "pdae"))
    from models import MODELS
    for name, make in MODELS.items():
        (p,) = _pmo(make()[0])
        assert "boundary algorithm" in p.text, name
        assert ("initial algorithm" in p.text) == ("field Real T1(x, y, t)" in p.text), name


def test_known_slopes_and_relations_are_told_apart():
    """A known flux is a slope divided by the conductivity.  Where the conductivity or the flux depends on the solution, the
    condition relates unknowns and stays an equation; so do convection and the contact of two domains."""
    def text(k, dim="2D", kind="ht.heatflux", **props):
        m, g = _model(dim, ["ht"])
        shape = {"kind": "geom.block", "w": "20", "d": "10", "h": "10"} if dim == "3D" else \
            {"kind": "geom.rectangle", "w": "20", "h": "10"}
        _add(m, g, **shape)
        _material(m, k=k, rho=1, Cp=1)
        geo = build_geometry(m, display=False)
        B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 20), T0="300[K]")
        b = _at(geo, 0, 0)
        B.add_feature(m, _physics(m, "ht"), kind, b, **props)
        return _pmo(m)[0].text, b[0]
    flux = {"type": "general", "q0": "1000"}
    t, b = text(5, **flux)
    assert f"on(D1.b{b}): pder(T1,n) := L*(1000)/5;" in t and "boundary equation" not in t
    t, b = text(5, "3D", **flux)                      # the normal points against x: the sign goes to the value
    assert "at(x=0): pder(T1,x) := -L*(1000)/5;" in t
    t, b = text("5*(1+x/0.05[m])", **flux)            # a conductivity that depends on the place is known
    assert f"on(D1.b{b}): pder(T1,n) := L*(1000)/(5*" in t
    t, b = text("5+T/100[K]", **flux)
    assert "= L*(1000);" in t.split("boundary equation")[1] and ":= L*(1000)" not in t
    t, b = text(5, type="general", q0="10*(400-T)")
    assert f"on(D1.b{b}): 5*pder(T1,n) = L*(" in t.split("boundary equation")[1]
    t, b = text(5, type="convective", h="100", Text="300[K]")
    assert f"on(D1.b{b}): 5*pder(T1,n) = L*(100*" in t.split("boundary equation")[1]


@pytest.mark.parametrize("unit,prefix", [("m", "$"), ("cm", ".CENTI."), ("mm", ".MILLI."), ("um", ".MICRO.")])
def test_step_file_keeps_the_numbers_of_the_geometry(unit, prefix):
    m, g = _model("2D", ["ht"], unit=unit)
    _add(m, g, "geom.rectangle", w="3", h="0.5")
    _material(m, k=1, rho=1, Cp=1)
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", [1], T0="300[K]")
    d = tempfile.mkdtemp(prefix="es_pdae_")
    runner.export_model(m, m.studies()[0], d)
    text = open(os.path.join(d, "domain1.step"), encoding="utf-8").read()
    assert f"SI_UNIT({prefix},.METRE.)" in text
    pts = [[float(v) for v in t.split(",")] for t in re.findall(r"CARTESIAN_POINT\s*\('',\(([^)]*)\)\)", text)]
    assert max(max(p) for p in pts) == pytest.approx(3.0)


def test_block_is_written_with_its_coordinates():
    m, g = _model("3D", ["ht"])
    _add(m, g, "geom.block", w="10", d="20", h="30")
    _material(m, k=1, rho=1, Cp=1)
    (p,) = _pmo(m)
    assert p.box and "domain Real z(start=0, end=30);" in p.text and "transclude" not in p.text


@pytest.mark.parametrize("expr,words", [("min(x,0.01[m])*1e6", "not smooth"), ("abs(x-0.01[m])*1e6", "not smooth"),
                                        ("1e5*(x>0.01[m])", "comparisons|operator")])
def test_rough_expressions_are_refused(expr, words):
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="20", h="10")
    _material(m, k=1, rho=1, Cp=1)
    B.add_feature(m, _physics(m, "ht"), "ht.source", [1], Q0=expr)
    with pytest.raises(PdaeRefusal, match=words):
        _pmo(m)


def test_study_settings_are_checked():
    m, _g = _model("2D", ["ht"])
    st = m.studies()[0]
    assert runner.settings(st)["tol"] == 1e-4
    for key, bad in (("pdae_tol", "2"), ("pdae_tol", "nonsense"), ("pdae_time", "0")):
        old = st.get(key)
        st.props[key] = bad
        with pytest.raises(PdaeRefusal):
            runner.settings(st)
        st.props[key] = old


def test_absent_solver_is_explained(monkeypatch):
    m, _i, _o = _hot_ring()
    monkeypatch.setattr(runner, "find_pdae", lambda *_a: None)
    with pytest.raises(RuntimeError, match="pdae-asymp was not found.*Preferences"):
        _solve(m)
    assert install.COMMIT in install.REQUIREMENT and len(install.COMMIT) == 40         # pinned, never a branch


def test_install_says_why_it_cannot(monkeypatch):
    from elmerstudio.core import solvers
    monkeypatch.setenv("ELMERSTUDIO_OFFLINE", "1")
    assert "downloads are off" in install.installable()
    with pytest.raises(solvers.SolverError, match="downloads are off"):
        install.install_pdae()
    monkeypatch.delenv("ELMERSTUDIO_OFFLINE")
    monkeypatch.setattr(install, "base_python", lambda: None)
    assert "Python 3.10 or newer" in install.installable()


def test_exit_codes_decide_the_status():
    m, _g = _model("2D", ["ht"])
    step = m.studies()[0].children[0]
    study = runner.PdaeStudy.__new__(runner.PdaeStudy)
    study.options = {"tol": 1e-4}
    plan = type("P", (), {"freq": None, "eigen": None})()

    def judge(**res):
        return study._judge(step, [plan], [res])
    assert judge(code=0, status="solved") == ("converged", [])
    status, why = judge(code=3, status="not_converged", estimated_error=2e-2)
    assert status == "not converged" and "2.0e-02 is above the tolerance" in why[0]
    status, why = judge(code=2, status="failed", message="one condition is missing")
    assert status == "failed" and "ill-posed" in why[0] and "one condition is missing" in why[0]
    status, why = judge(code=1, status="failed", message="a cone")
    assert status == "failed" and "a cone" in why[0] and "Use Elmer" in why[0]
    assert judge(code=3, status="failed", message="time")[0] == "failed"                # nothing to show: no solution


# =========================================================================== with the solver
def test_discovery(pdae):
    assert pdae.version and os.path.isfile(pdae.python)
    assert "pdae-asymp" in pdae.describe()
    assert install.probe(os.path.join(tempfile.gettempdir(), "no_such_python")) is None


def test_ring_logarithm_flux_and_extremes(pdae):
    """Heat conduction through a hollow cylinder: T = T2 + dT log(r2/r)/log 2, flux 2 pi k dT/log 2."""
    m, inner, outer = _hot_ring()
    events = []
    (s,) = _solve(m, events)
    P = [[0.015, 0], [0, 0.012], [-0.01, 0.01]]
    exact = [293.15 + 80 * math.log(0.02 / math.hypot(*p)) / math.log(2) for p in P]
    assert s.point_eval("T", 0, P) == pytest.approx(exact, abs=5e-4)
    q = 2 * math.pi * 50 * 80 / math.log(2)
    assert s.integrate("ht.ndflux", 0, "boundary", inner) == pytest.approx(-q, rel=1e-6)
    assert s.integrate("ht.ndflux", 0, "boundary", outer) == pytest.approx(q, rel=1e-6)
    hi, lo = s.maxmin("T", 0)
    assert (hi, lo) == pytest.approx((373.15, 293.15), abs=5e-4)
    assert s.meta["backend"] == "pdae" and s.meta["status"] == "converged"
    assert 0 <= s.meta["pdae"]["estimated_error"] <= 1e-6 and s.meta["pdae"]["degree"] > 0
    assert "estimated relative error" in s.accuracy_note
    shares = [p[0] for k, p in events if k == "progress"]
    assert shares[-1] == 1.0 and shares == sorted(shares)
    # the picture: flux density from the polynomials, not from differences of the drawing
    r = np.array([0.0105, 0.0195])
    flux = s.point_eval("ht.tfluxMag", 0, np.column_stack([r, 0 * r]))
    assert flux == pytest.approx(50 * 80 / math.log(2) / r, rel=2e-3)


def test_two_materials_exchange_heat(pdae):
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="20")
    _add(m, g, "geom.rectangle", w="30", h="20", x="10")
    _material(m, [1], k=1, rho=1000, Cp=1000)
    _material(m, [2], k=10, rho=1000, Cp=1000)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0), T0="400[K]")
    B.add_feature(m, ph, "ht.heatflux", _at(geo, 0, 40), type="convective", h="100", Text="300[K]")
    (s,) = _solve(m)
    q = 100 / (0.01 / 1 + 0.03 / 10 + 1 / 100)
    assert s.point_eval("T", 0, [[0.005, 0.01], [0.025, 0.005]]) == pytest.approx([400 - q * 0.005, 400 - q * 0.0115], abs=1e-3)
    assert s.integrate("ht.ndflux", 0, "boundary", _at(geo, 0, 40)) == pytest.approx(q * 0.02, rel=1e-5)


def test_headless_run_reports_the_error_estimate(pdae, tmp_path):
    from elmerstudio.core import project
    from elmerstudio.core.headless import run_headless
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="5")
    _material(m, k=1, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 0), T0="300[K]")
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 10), T0="310[K]")
    work = project.new_workdir()
    project.save(m, str(tmp_path / "m.esm"), work)
    project.discard_workdir(work)
    assert run_headless([str(tmp_path / "m.esm"), "--json", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out["ok"] and out["solve"]["accuracy"]["estimated_error"] <= out["solve"]["accuracy"]["tolerance"] == 1e-4


def test_axisymmetric_source(pdae):
    m, g = _model("2Daxi", ["ht"])
    _add(m, g, "geom.rectangle", w="20", h="50")
    _material(m, k=5, rho=1000, Cp=1000)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 20), T0="300[K]")
    B.add_feature(m, _physics(m, "ht"), "ht.source", [1], Q0="1e6")
    (s,) = _solve(m)
    assert s.point_eval("T", 0, [[0, 0.02], [0.01, 0.03]]) == pytest.approx([320.0, 315.0], abs=1e-3)
    # what leaves the cylinder is what the source makes
    out = s.integrate("ht.ndflux", 0, "boundary", _at(geo, 0, 20), revolved=True)
    assert out == pytest.approx(1e6 * math.pi * 0.02 ** 2 * 0.05, rel=1e-6)
    assert s.integrate("ht.ndflux", 0, "boundary", _at(geo, 0, 20)) == pytest.approx(1e4 * 0.05, rel=1e-6)
    assert s.integrate("T", 0, revolved=True) == pytest.approx(math.pi * 0.05 * 0.02 ** 2 * 310, rel=1e-6)      # mean 310 K


def test_temperature_dependent_conductivity(pdae):
    """Kirchhoff: k = 1 + (T - 300)/100 between 300 K and 400 K gives T = 300 + 100 (sqrt(1 + 3 x/L) - 1)."""
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="10")
    _material(m, k="1+(T-300[K])/100[K]", rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0), T0="300[K]")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 10), T0="400[K]")
    (s,) = _solve(m)
    x = np.array([0.2, 0.5, 0.8])
    assert s.point_eval("T", 0, np.column_stack([0.01 * x, 0 * x + 0.005])) == \
        pytest.approx(300 + 100 * (np.sqrt(1 + 3 * x) - 1), abs=0.02)


def test_surface_radiation(pdae):
    m, g = _model("2D", ["ht"], unit="m")
    _add(m, g, "geom.rectangle", w="1", h="1")
    _material(m, k=2, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0), T0="400[K]")
    B.add_feature(m, ph, "ht.radiation", _at(geo, 0, 1), eps="0.8", Tamb="300[K]")
    (s,) = _solve(m)
    T = float(s.point_eval("T", 0, [[1.0, 0.5]])[0])
    assert 2 * (400 - T) == pytest.approx(0.8 * 5.670374419e-8 * (T ** 4 - 300 ** 4), rel=1e-3)


def test_joule_heating(pdae):
    m, g = _model("2D", ["ec", "ht"])
    B.add_coupling(m, "mp.jh")
    _add(m, g, "geom.rectangle", w="100", h="10")
    _material(m, k=400, rho=8900, Cp=385, sigma=5.8e7)
    geo = build_geometry(m, display=False)
    left, right = _at(geo, 0, 0), _at(geo, 0, 100)
    B.add_feature(m, _physics(m, "ec"), "ec.ground", left)
    B.add_feature(m, _physics(m, "ec"), "ec.pot", right, V0="0.1[V]")
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", left + right, T0="300[K]")
    (s,) = _solve(m)
    assert s.maxmin("T", 0)[0] == pytest.approx(300 + 5.8e7 * 0.1 ** 2 / (8 * 400), rel=1e-6)
    assert s.integrate("ec.nJ", 0, "boundary", left) == pytest.approx(5.8e7 * 0.01, rel=1e-6)


def test_capacitor_with_two_dielectrics(pdae):
    m, g = _model("2D", ["es"])
    _add(m, g, "geom.rectangle", w="10", h="1")
    _add(m, g, "geom.rectangle", w="10", h="2", y="1")
    _material(m, [1], epsr=2)
    _material(m, [2], epsr=6)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "es"), "es.ground", _at(geo, 1, 0))
    B.add_feature(m, _physics(m, "es"), "es.pot", _at(geo, 1, 3), V0="10[V]")
    (s,) = _solve(m)
    D = 8.8541878128e-12 * 10 / (0.001 / 2 + 0.002 / 6)
    assert s.point_eval("V", 0, [[0.005, 0.001]])[0] == pytest.approx(D / 8.8541878128e-12 * 0.001 / 2, rel=1e-5)
    assert abs(s.integrate("es.nD", 0, "boundary", _at(geo, 1, 3))) == pytest.approx(D * 0.01, rel=1e-5)


def test_reaction_and_diffusion(pdae):
    """A first-order reaction in a slab: c = c0 cosh(phi (1 - x/L))/cosh phi, with the Thiele modulus phi = L sqrt(k/D)."""
    m, g = _model("2D", ["tds"])
    _add(m, g, "geom.rectangle", w="2", h="1")
    _material(m)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "tds")
    ph.child("tds.tp").props["D"] = "1e-9"
    B.add_feature(m, ph, "tds.reac", [1], k="2.25e-3")
    B.add_feature(m, ph, "tds.conc", _at(geo, 0, 0), c0="5")
    (s,) = _solve(m, pdae_tol="1e-6")
    phi = 0.002 * math.sqrt(2.25e-3 / 1e-9)
    x = np.array([0.0005, 0.001, 0.002])
    assert s.point_eval("c", 0, np.column_stack([x, 0 * x + 0.0005])) == \
        pytest.approx(5 * np.cosh(phi * (1 - x / 0.002)) / math.cosh(phi), abs=2e-3)
    used = 5 * 1e-9 * phi / 0.002 * math.tanh(phi)                   # what flows in is what reacts
    assert s.integrate("tds.ndflux", 0, "boundary", _at(geo, 0, 0)) == pytest.approx(-used * 0.001, rel=1e-4)


def test_coefficient_form_pde(pdae):
    """-c u'' + b u' + a u = f with u = x^2 as its solution: every coefficient takes part."""
    m, g = _model("2D", ["pde"], unit="m")
    _add(m, g, "geom.rectangle", w="1", h="1")
    geo = build_geometry(m, display=False)
    ph = _physics(m, "pde")
    ph.child("pde.cfeq").props.update({"c": "2", "a": "3", "bx": "4", "f": "3*x^2+8*x-4"})
    B.add_feature(m, ph, "pde.dir", _at(geo, 0, 0), r="0")
    B.add_feature(m, ph, "pde.flux", _at(geo, 0, 1), g="9", q="5")          # c du/dn = g - q u: 4 = 9 - 5
    (s,) = _solve(m)
    assert s.point_eval("u", 0, [[0.5, 0.2], [1.0, 0.7]]) == pytest.approx([0.25, 1.0], abs=1e-6)


def test_turned_bar_on_inclined_rollers(pdae):
    """A bar turned by 30 degrees on rollers, pulled along its axis: normals, tractions and rollers off the axes."""
    m, g = _model("2D", ["solid"])
    _add(m, g, "geom.rectangle", w="40", h="10", rot="30")
    _material(m, E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "solid")
    ph.props["plane"] = "stress"
    ax, ay = math.cos(math.pi / 6), math.sin(math.pi / 6)

    def side(along, value):                          # the edge on which x*e = value, e along or across the bar
        e = (ax, ay) if along else (-ay, ax)
        out = []
        for b, q in geo.bbox_of["boundary"].items():
            mid = ((q[0] + q[3]) / 2, (q[1] + q[4]) / 2)
            if abs(mid[0] * e[0] + mid[1] * e[1] - value) < 1e-3:
                out.append(b)
        return out
    B.add_feature(m, ph, "solid.roller", side(True, 0) + side(False, 0))
    B.add_feature(m, ph, "solid.bload", side(True, 40), type="pressure", p="-1e8")
    (s,) = _solve(m)
    end = [[0.04 * ax, 0.04 * ay]]
    along = s.point_eval("u", 0, end)[0] * ax + s.point_eval("v", 0, end)[0] * ay
    assert along == pytest.approx(1e8 / 2e11 * 0.04, rel=1e-4)
    mid = [[0.02 * ax - 0.005 * ay, 0.02 * ay + 0.005 * ax]]
    assert s.point_eval("solid.sx", 0, mid)[0] == pytest.approx(1e8 * ax * ax, rel=1e-4)
    assert s.point_eval("solid.sxy", 0, mid)[0] == pytest.approx(1e8 * ax * ay, rel=1e-4)


def test_two_materials_side_by_side_under_tension(pdae):
    """Steel and aluminium side by side, sharing the pull at equal strain."""
    m, g = _model("2D", ["solid"])
    _add(m, g, "geom.rectangle", w="40", h="10")
    _add(m, g, "geom.rectangle", w="40", h="10", y="10")
    _material(m, [1], E=2e11, nu=0.3, rho=7850)
    _material(m, [2], E=7e10, nu=0.3, rho=2700)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "solid")
    ph.props["plane"] = "stress"
    B.add_feature(m, ph, "solid.roller", _at(geo, 0, 0) + _at(geo, 1, 0))
    B.add_feature(m, ph, "solid.disp", _at(geo, 0, 40), **{"onx": True, "ux": "0.02[mm]"})
    (s,) = _solve(m)
    assert s.point_eval("solid.sx", 0, [[0.02, 0.005]])[0] == pytest.approx(1e8, rel=1e-4)
    assert s.point_eval("solid.sx", 0, [[0.02, 0.015]])[0] == pytest.approx(3.5e7, rel=1e-4)


def test_bar_in_tension(pdae):
    m, g = _model("3D", ["solid"])
    _add(m, g, "geom.block", w="100", d="10", h="10")
    _material(m, E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "solid")
    B.add_feature(m, ph, "solid.roller", _at(geo, 0, 0) + _at(geo, 1, 0) + _at(geo, 2, 0))
    B.add_feature(m, ph, "solid.bload", _at(geo, 0, 100), type="total", Ftx="1000")
    (s,) = _solve(m)
    assert s.point_eval("u", 0, [[0.1, 0.005, 0.005]])[0] == pytest.approx(5e-6, rel=1e-4)
    assert s.point_eval("v", 0, [[0.05, 0.01, 0]])[0] == pytest.approx(-0.3 * 5e-5 * 0.01, rel=1e-4)
    assert s.point_eval("mises", 0, [[0.05, 0.005, 0.005]])[0] == pytest.approx(1e7, rel=1e-4)


def test_heat_flow_through_a_block_and_its_cut_plane(pdae):
    """A linear temperature in 3D.  A cut plane has its own area: the solver's integral over the block is not used there."""
    from elmerstudio.core.datasets import CutPlane
    m, g = _model("3D", ["ht"])
    _add(m, g, "geom.block", w="20", d="10", h="10")
    _material(m, k=10, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 0), T0="300[K]")
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", _at(geo, 0, 20), T0="400[K]")
    (s,) = _solve(m)
    assert s.integrate("ht.ndflux", 0, "boundary", _at(geo, 0, 0)) == pytest.approx(10 * 100 / 0.02 * 1e-4, rel=1e-6)
    assert s.integrate("T", 0) == pytest.approx(350 * 2e-6, rel=1e-6)
    cut = CutPlane(s, [5, 0, 0], [1, 0, 0])
    assert cut.integrate("T", 0) == pytest.approx(325 * 1e-4, rel=1e-3)
    ends = cut.maxmin_locations("T", 0)
    assert (ends["min"], ends["max"]) == pytest.approx((325, 325), abs=1e-2)


def test_free_thermal_expansion_has_no_stress(pdae):
    m, g = _model("2D", ["ht", "solid"])
    B.add_coupling(m, "mp.te")
    _add(m, g, "geom.rectangle", w="100", h="10")
    _material(m, k=50, rho=7850, Cp=475, E=2e11, nu=0.3, alpha=1.2e-5)
    geo = build_geometry(m, display=False)
    _physics(m, "solid").props["plane"] = "stress"
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", list(geo.numbers["boundary"]), T0="393.15[K]")
    B.add_feature(m, _physics(m, "solid"), "solid.roller", _at(geo, 0, 0) + _at(geo, 1, 0))
    (s,) = _solve(m)
    assert s.point_eval("u", 0, [[0.1, 0.005]])[0] == pytest.approx(1.2e-5 * 100 * 0.1, rel=1e-5)
    assert s.maxmin("mises", 0)[0] < 1e-3 * 2e11 * 1.2e-5 * 100


def test_plane_wave_in_a_duct(pdae):
    """p = exp(-i k x): pressure 1 Pa at one end, a plane wave leaving at the other.  In metres, one model a frequency."""
    m, g = _model("2D", ["acpr"], "freq", unit="m")
    _add(m, g, "geom.rectangle", w="1", h="0.2")
    _material(m, c=343, rho=1.2)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "acpr"), "acpr.pressure", _at(geo, 0, 0), p0="1[Pa]")
    B.add_feature(m, _physics(m, "acpr"), "acpr.pwr", _at(geo, 0, 1))
    m.studies()[0].children[0].props["freqs"] = "100 200"
    (s,) = _solve(m, pdae_tol="1e-3")
    for i, f in enumerate((100, 200)):
        k = 2 * math.pi * f / 343
        assert s.point_eval("acpr.p_t", i, [[0.6, 0.1]])[0] == pytest.approx(math.cos(0.6 * k), abs=2e-3)
        assert s.point_eval("acpr.p_im", i, [[0.6, 0.1]])[0] == pytest.approx(-math.sin(0.6 * k), abs=2e-3)


def test_matched_impedance_swallows_the_wave(pdae):
    """An impedance rho c at the end is the plane wave condition: no echo."""
    m, g = _model("2D", ["acpr"], "freq", unit="m")
    _add(m, g, "geom.rectangle", w="1", h="0.2")
    _material(m, c=343, rho=1.2)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "acpr"), "acpr.pressure", _at(geo, 0, 0), p0="1[Pa]")
    B.add_feature(m, _physics(m, "acpr"), "acpr.imp", _at(geo, 0, 1), Z="1.2*343")
    m.studies()[0].children[0].props["freqs"] = "100"
    (s,) = _solve(m, pdae_tol="1e-3")
    k = 2 * math.pi * 100 / 343
    assert s.point_eval("acpr.p_t", 0, [[0.6, 0.1]])[0] == pytest.approx(math.cos(0.6 * k), abs=2e-3)
    assert s.point_eval("acpr.p_im", 0, [[0.6, 0.1]])[0] == pytest.approx(-math.sin(0.6 * k), abs=2e-3)


def test_cantilever_eigenfrequency(pdae):
    """First bending mode of a slender plane-stress beam: Euler-Bernoulli, 1.8751^2/(2 pi L^2) sqrt(E I/(rho A))."""
    m, g = _model("2D", ["solid"], "eigen")
    _add(m, g, "geom.rectangle", w="200", h="10")
    _material(m, E=2e11, nu=0.0, rho=7850)
    geo = build_geometry(m, display=False)
    _physics(m, "solid").props["plane"] = "stress"
    B.add_feature(m, _physics(m, "solid"), "solid.fixed", _at(geo, 0, 0))
    m.studies()[0].children[0].props["neig"] = 2
    (s,) = _solve(m, pdae_tol="1e-2")
    beam = 1.875104 ** 2 / (2 * math.pi * 0.2 ** 2) * math.sqrt(2e11 * 0.01 ** 2 / (12 * 7850))
    f = [fr.value for fr in s.frames]
    assert len(f) == 2 and f[0] == pytest.approx(beam, rel=5e-3) and 5.5 < f[1] / f[0] < 6.3


def test_heating_in_time(pdae):
    """A slab with a source from rest between two cold faces: the Fourier series of the heat equation."""
    m, g = _model("2D", ["ht"], "time")
    _add(m, g, "geom.rectangle", w="20", h="5")
    _material(m, k=10, rho=2000, Cp=500)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    ph.child("ht.init").props["T0"] = "300[K]"
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0) + _at(geo, 0, 20), T0="300[K]")
    B.add_feature(m, ph, "ht.source", [1], Q0="1e6")
    m.studies()[0].children[0].props["times"] = "0 5 20"
    (s,) = _solve(m, pdae_tol="1e-2", pdae_time="90", nonconv="keep")
    assert [f.value for f in s.frames] == [5, 20]
    for i, t in enumerate((5, 20)):
        exact = 300 + sum(4 * 1e6 * 0.02 ** 2 / (10 * (n * math.pi) ** 3) * math.sin(n * math.pi / 2)
                          * (1 - math.exp(-1e-5 * (n * math.pi / 0.02) ** 2 * t)) for n in range(1, 40, 2))
        assert s.point_eval("T", i, [[0.01, 0.0025]])[0] == pytest.approx(exact, abs=0.03), t


def test_sweep_over_a_dimension(pdae):
    m, g = _model("2D", ["ht"])
    m.global_defs.child("params").props["table"] = [{"name": "w0", "expr": "10[mm]", "descr": ""}]
    _add(m, g, "geom.rectangle", w="w0", h="5")
    _material(m, k=2, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0), T0="300[K]")
    B.add_feature(m, ph, "ht.heatflux", [b for b, q in geo.bbox_of["boundary"].items() if q[0] > 1e-3], type="general", q0="1000")
    m.create("study.sweep", m.studies()[0], index=0, pname="w0", pvalues="10 20", punit="mm")
    sols = _solve(m)
    assert [s.meta["sweep_value"] for s in sols] == pytest.approx([0.01, 0.02])
    assert [s.maxmin("T", 0)[0] for s in sols] == pytest.approx([305.0, 310.0], abs=1e-3)



def test_missing_level_is_ill_posed(pdae):
    """Heat flux in and nothing out: no steady temperature exists.  The solver's exit code 2 stops the study."""
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="10")
    _material(m, k=1, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "ht"), "ht.heatflux", _at(geo, 0, 0), type="general", q0="1000")
    with pytest.raises(StudyRunError, match="ill-posed") as e:
        _solve(m)
    assert e.value.status == "failed"


def test_two_temperatures_meet_in_a_corner(pdae):
    """The solver adds the functions of such a corner to its polynomial: the jump is resolved, not smeared."""
    m, g = _model("2D", ["ht"])
    _add(m, g, "geom.rectangle", w="10", h="10")
    _material(m, k=1, rho=1, Cp=1)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "ht")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 1, 0) + _at(geo, 0, 10) + _at(geo, 1, 10), T0="300[K]")
    B.add_feature(m, ph, "ht.temperature", _at(geo, 0, 0), T0="400[K]")
    (s,) = _solve(m)
    assert s.meta["status"] == "converged"
    assert s.point_eval("T", 0, [[0.005, 0.005]])[0] == pytest.approx(325, abs=0.01)         # by symmetry


def test_not_converged_never_looks_solved(pdae):
    """A clamped edge has infinite stresses at its ends: a tolerance of 1e-9 is out of reach, and that must be seen."""
    m, g = _model("2D", ["solid"])
    _add(m, g, "geom.rectangle", w="20", h="10")
    _material(m, E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    ph = _physics(m, "solid")
    B.add_feature(m, ph, "solid.fixed", _at(geo, 0, 0))
    B.add_feature(m, ph, "solid.bload", _at(geo, 0, 20), type="force", Fy="-1e6")
    limits = {"pdae_tol": "1e-9", "pdae_time": "4"}
    with pytest.raises(StudyNotConverged, match="above the tolerance"):
        _solve(m, nonconv="stop", **limits)
    events = []
    (s,) = _solve(m, events, nonconv="keep", **limits)
    assert s.meta["status"] == "not converged" and s.meta["pdae"]["estimated_error"] > 1e-9
    assert "NOT CONVERGED" in s.accuracy_note.upper()
    assert any(k == "warning" and "NOT CONVERGED" in str(p) for k, p in events)


def test_body_the_solver_cannot_describe(pdae):
    m, g = _model("3D", ["ht"])
    _add(m, g, "geom.cone", r="10", rtop="5", h="10")
    _material(m, k=1, rho=1, Cp=1)
    B.add_feature(m, _physics(m, "ht"), "ht.temperature", [1], T0="300[K]")
    with pytest.raises((StudyRunError, PdaeRefusal), match="Use Elmer"):
        _solve(m)


def test_stop_ends_the_solver_process(pdae):
    import psutil
    m, g = _model("2D", ["solid"], "eigen")
    _add(m, g, "geom.rectangle", w="50", h="20")
    _material(m, E=2e11, nu=0.3, rho=7850)
    geo = build_geometry(m, display=False)
    B.add_feature(m, _physics(m, "solid"), "solid.fixed", _at(geo, 0, 0))
    st = m.studies()[0]
    st.props.update({"pdae_tol": "1e-12", "pdae_time": "600"})
    log, result = [], []
    r = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_pdae_"), None, on_event=lambda k, p: log.append(k))

    def go():
        try:
            r.run()
        except BaseException as e:                     # noqa: BLE001
            result.append(e)
    th = threading.Thread(target=go)
    th.start()
    t0 = time.time()
    while "log" not in log and time.time() - t0 < 60:
        time.sleep(0.1)
    time.sleep(1.0)
    before = [p for p in psutil.Process().children(recursive=True) if any("worker.py" in a for a in _cmdline(p))]
    assert before
    r.stop()
    th.join(30)
    assert not th.is_alive() and isinstance(result[0], StudyCancelled)
    psutil.wait_procs(before, timeout=10)
    assert not any(p.is_running() and p.status() != psutil.STATUS_ZOMBIE for p in before)


def _cmdline(p):
    import psutil
    try:
        return p.cmdline()
    except psutil.Error:
        return []


def test_curves_are_drawn_smoothly():
    """The triangulation of the picture follows the circle: no visible corners, and it says that it is only a picture."""
    m, _i, _o = _hot_ring()
    d = tempfile.mkdtemp(prefix="es_pdae_")
    geo, mesh = picture.prepare(m, None, d)
    r = np.linalg.norm(mesh.nodes[:, :2], axis=1)
    assert r.max() == pytest.approx(20, rel=1e-6) and r.min() == pytest.approx(10, rel=1e-6)
    on = np.sort(np.arctan2(*mesh.nodes[np.isclose(r, 10, rtol=1e-6)][:, 1::-1].T))
    gaps = np.diff(np.append(on, on[0] + 2 * math.pi))
    assert (10 * (1 - np.cos(gaps / 2))).max() < 0.01          # the chord stays within 1/1000 of the radius
