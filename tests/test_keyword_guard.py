"""Keyword guard (part a): every `Keyword = ...` Elmer Studio emits must be listed, *in the section it is used in*,
in the installed SOLVER.KEYWORDS or (by name) in tests/keyword_allowlist.txt.

Section matters: Elmer reports a keyword listed only for another section as "Unlisted keyword" (the coil example
emitted `Az` in an Initial Condition, which SOLVER.KEYWORDS lists for boundary conditions only).  A check of the names
alone passed that case.  A trailing number matters the way Elmer treats it: `CheckKeyword` (ModelDescription.F90)
looks a keyword that is not listed up again with a trailing 1 to 3 digit number replaced by 1, so `Vector Field 2`
is accepted because `Vector Field 1` is listed.

Coverage (what `_cases` builds, and `test_the_cases_cover_every_feature_and_study_kind` checks):
  * every example, every study of it, every step of each study;
  * for every physics interface, every space dimension it offers and every study kind it supports: the interface on
    its own, then each registered feature kind of it on its own (a feature at a time, so that two features that
    cannot be combined do not hide each other), and every alternative of its choice and checkbox settings, of the
    study step, and of the solver configuration (direct, and each iterative method);
  * the multiphysics couplings, and a two-process (partitioned) SIF of each interface.
What it does not look at: the keywords of nodes that only exist in a result or a definition (probes, variables,
couplings of the Definitions node, Deforming Domain), because they do not write a SIF section of their own, and
combinations of features that add a keyword only together.  Part (b) (study_runner scanning solver.log for
"Unlisted keyword" / "not used" messages) is the check at run time.
"""
from __future__ import annotations

import contextlib
import functools
import os
import re
from typing import NamedTuple

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.examples import EXAMPLES
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.model import REGISTRY
from elmerstudio.core.physics import COUPLINGS, FEATURES, PHYSICS
from elmerstudio.core.sif import SifError, build_sif
from elmerstudio.core.study_runner import circuit_sources, solver_variables

_KEYWORD = re.compile(r"^\s+([A-Za-z][A-Za-z0-9 ]*?)\s*=\s", re.M)
_ARRAY_SUFFIX = re.compile(r"\s*\(\d+\)\s*$")


def _solver_keywords_path(inst) -> str:
    return os.path.join(inst.home, "share", "elmersolver", "lib", "SOLVER.KEYWORDS")


# SIF section title -> section name in SOLVER.KEYWORDS
_SECTION = {"simulation": "simulation", "constants": "constants", "body": "body", "equation": "equation",
            "solver": "solver", "material": "material", "body force": "bodyforce", "initial condition": "ic",
            "boundary condition": "bc"}


def _load_valid_keywords(path: str) -> set[tuple[str, str]]:
    """(section, keyword name) pairs listed in SOLVER.KEYWORDS: '<Section>:<Type>: '<Keyword>'', lower case."""
    names: set[tuple[str, str]] = set()
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("$"):
                continue
            m = re.match(r"^([A-Za-z]+)\:\w+\:\s*'(.+?)'\s*$", line)
            if m:
                names.add((m.group(1).lower(), _base(m.group(2)).lower()))
    return names


def _allowlist_names(lines) -> set[str]:
    names: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("#", 1)[0].strip()
        if name:
            names.add(_base(name).lower())
    return names


def _load_allowlist(path: str) -> set[str]:
    if not os.path.isfile(path):
        return set()
    with open(path, errors="replace") as f:
        return _allowlist_names(f)


def _uncited_allowlist_entries(lines) -> list[str]:
    """Entries of an allowlist that carry no `# <Elmer source>` citation, as 'line N: entry'."""
    out = []
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, _, cite = stripped.partition("#")
        if not name.strip() or not cite.strip():
            out.append(f"line {lineno}: {name.strip() or stripped}")
    return out


def _base(name: str) -> str:
    """Strip an Elmer array suffix such as `Coordinate Mapping(3)` -> `Coordinate Mapping`."""
    return _ARRAY_SUFFIX.sub("", name).strip()


def _numbered_alias(name: str) -> str | None:
    """The name Elmer looks up when `name` is not listed (CheckKeyword in ModelDescription.F90): a number of one to
    three digits at the end, after a blank, becomes 1.  A single digit must not be 0."""
    m = re.match(r"^(.*\s)(?:[1-9]|\d\d|\d\d\d)$", name)
    return m.group(1) + "1" if m else None


def _is_listed(section: str, name: str, valid: set[tuple[str, str]]) -> bool:
    if (section, name) in valid:
        return True
    alias = _numbered_alias(name)
    return alias is not None and (section, alias) in valid


_HEADER = re.compile(r"^([A-Za-z][A-Za-z ]*?)(?: \d+)?\s*$")


def _emit_keywords(sif_text: str) -> set[tuple[str, str]]:
    """(section, keyword name) pairs of a SIF, lower case; the section is as SOLVER.KEYWORDS names it."""
    out: set[tuple[str, str]] = set()
    section = None
    for line in sif_text.splitlines():
        h = None if line.startswith(" ") else _HEADER.match(line)
        if h:
            title = h.group(1).strip().lower()
            section = _SECTION.get(title, title)
            continue
        m = _KEYWORD.match(line)
        if m and section:
            out.add((section, _base(m.group(1)).lower()))
    return out


def _missing(sif_text: str, valid: set[tuple[str, str]], allowed: set[str]) -> set[str]:
    """'section: keyword' of what the SIF emits that its section does not list (and the allowlist does not name).
    The value of a variable the solvers solve for, given in an initial or boundary condition under the variable's
    name (`u`, `phil`), is read by Elmer and cannot be listed: it is not counted; nor is the body-force keyword of
    a circuit source, which the circuit definition names (`vsource1`)."""
    variables = solver_variables(sif_text)
    sources = circuit_sources(sif_text)
    return {f"{sec}: {name}" for sec, name in _emit_keywords(sif_text)
            if not _is_listed(sec, name, valid) and name not in allowed and _numbered_alias(name) not in allowed
            and not (sec in ("ic", "bc") and name in variables) and not (sec == "bodyforce" and name in sources)}


# ------------------------------------------------------------------ the SIFs the guard looks at


class Case(NamedTuple):
    label: str
    sif: str
    features: frozenset          # feature kinds on the model
    physics_study: tuple | None  # (physics id, study kind); None for an example or a coupling


def _example_cases():
    for key, (_, maker) in sorted(EXAMPLES.items()):
        m = maker()
        geo = build_geometry(m, display=False)
        feats = frozenset(n.kind for n in m.root.walk() if n.kind in FEATURES)
        for st in m.studies():
            for i, step in enumerate(B.study_steps(st)):
                yield Case(f"example {key} / {st.label} / step {i + 1}", build_sif(m, st, step, geo, 1000).text,
                           feats, None)


# An interface that does not make a complete model alone (a circuit needs a coil to drive) is listed here:
# {interface id: (ids of the interfaces to add before it, fn(model, interface node, geometry, feature kinds) that adds
# the rest)}.  Empty for the interfaces that stand alone.
def _complete_circuit(m, ph, geo, kinds):
    """A series loop: one source, one resistor, and a stranded coil of the Magnetic Fields interface to drive."""
    domains = geo.numbers["domain"]
    mf = m.component.child("physics.mf")
    B.add_feature(m, mf, "mf.coil", domains, type="stranded", N="100", cross_section="1e-4")
    if not any(k in ("cir.vsource", "cir.isource") for k in kinds):
        B.add_feature(m, ph, "cir.vsource", domains, V0="1[V]", phase="0")
    if "cir.resistor" not in kinds:
        m.create("cir.resistor", ph, R="10[ohm]")


COMPANIONS: dict = {"cir": (("mf",), _complete_circuit)}


def _model(pid, sdim, study, kinds=()):
    """A one-interface model of the unit square or cube, with the given [(feature kind, props)] on all domains or
    boundaries."""
    companions, complete = COMPANIONS.get(pid, ((), None))
    m = B.new_model(sdim, [*companions, pid], study)
    g = m.component.child("geometry")
    if sdim == "3D":
        m.create("geom.block", g, index=0, w="1", d="1", h="1")
    elif sdim == "2Daxi" and any(k == "mf.coil" and p.get("type") == "massive" for k, p in kinds):
        m.create("geom.rectangle", g, index=0, w="1", h="1", x="1")
    else:
        m.create("geom.rectangle", g, index=0, w="1", h="1")
    B.add_material(m, "Water, liquid" if pid in ("spf", "acpr", "tds") else "Copper", all_domains=True)
    geo = build_geometry(m, display=False)
    ph = m.component.child(f"physics.{pid}")
    for kind, props in kinds:
        if kind == "tds.esc" or props.get("mig"):    # these need a Current Distribution interface to refer to
            cd = B.add_physics(m, "cd")
            es = B.add_feature(m, cd, "cd.es", geo.numbers["boundary"][:1])
            props = {**props, "es": es.tag}
        if kind in ("cd.ies", "cd.epot", "cd.egnd", "cd.encd"):
            B.add_feature(m, ph, "cd.electrode", geo.numbers["domain"][:1])
        B.add_feature(m, ph, kind, geo.numbers[FEATURES[kind].level], **props)
    if complete:
        complete(m, ph, geo, [k for k, _ in kinds])
    return m, ph, geo


def _alternatives(node_kind):
    """[(label, {prop: value})]: every other choice of each choice setting and the other state of each checkbox."""
    out = []
    for p in REGISTRY[node_kind].props:
        if p.kind == "choice":
            for val, _ in p.choices:
                if val != p.default:
                    alt = {p.key: val}
                    if p.key.endswith("_src") and val == "user":      # a user-defined value needs a value: 1
                        alt[p.key[:-4]] = "1"
                    if any(q.key == val and not q.default for q in REGISTRY[node_kind].props):     # an inlet rate, too
                        alt[val] = "1"
                    out.append((f"{p.key}={val}", alt))
        elif p.kind == "bool":
            out.append((f"{p.key}={not p.default}", {p.key: not p.default}))
    return out


@contextlib.contextmanager
def _set(node, props):
    old = dict(node.props)
    node.props.update(props)
    try:
        yield
    finally:
        node.props.clear()
        node.props.update(old)


def _sif(m, geo, nproc=1):
    st = m.studies()[0]
    # under current control the electrode potential is a parameter that the run solves for: any value will do here
    params = {f"phis_{n.tag}": 0.0 for n in m.root.walk() if n.kind == "cd.es"}
    return build_sif(m, st, B.study_steps(st)[0], geo, 1000, overrides=params, nproc=nproc).text


def _interface_cases():
    iters = [v for v, _ in next(p for p in REGISTRY["study.solver"].props if p.key == "iter").choices]
    for pid, pd in PHYSICS.items():
        if not pd.elmer:        # traced by its own backend (Ray Optics): writes no SIF
            continue
        kinds = list(dict.fromkeys(pd.domain + pd.boundary + pd.edge + pd.point + [d[0] for d in pd.defaults]))
        for sdim in pd.dims:
            for study in pd.studies:
                tag = f"{pid} {sdim} {study}"
                ps = (pid, study)
                m, ph, geo = _model(pid, sdim, study)
                step = B.study_steps(m.studies()[0])[0]
                cfg = next(c for c in B.ensure_solver_configs(m, m.studies()[0]).children
                           if c.props.get("physics") == ph.tag)
                yield Case(tag, _sif(m, geo), frozenset(), ps)
                yield Case(f"{tag} partitioned", _sif(m, geo, nproc=2), frozenset(), ps)
                # the settings of the interface, of the study step and of the solver configuration
                for node in (ph, step):
                    for label, alt in _alternatives(node.kind):
                        with _set(node, alt):
                            try:
                                sif = _sif(m, geo)
                            except SifError:        # a combination the SIF builder refuses (e.g. buckling in 2D-axi) writes no
                                continue            # SIF, so it has no keyword to check
                            yield Case(f"{tag} {label}", sif, frozenset(), ps)
                for lin, key, values in (("direct", "direct", ("UMFPack", "MUMPS", "Banded")),
                                         ("iterative", "iter", iters)):
                    for v in values:
                        with _set(cfg, {"lin": lin, key: v}):
                            yield Case(f"{tag} solver {lin} {v}", _sif(m, geo), frozenset(), ps)
                # every feature kind of the interface, alone and in each of its alternative settings
                for kind in kinds:
                    if kind in FEATURES and FEATURES[kind].section == "none":
                        continue
                    for label, alt in [("", {})] + _alternatives(kind):
                        m2, _ph2, geo2 = _model(pid, sdim, study, [(kind, alt)])
                        yield Case(f"{tag} {kind} {label}".strip(), _sif(m2, geo2), frozenset({kind}), ps)


def _coupling_cases():
    for kind, c in sorted(COUPLINGS.items()):
        for study in ("stationary", "time"):
            m = B.new_model("2D", list(c["requires"]), study)
            m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="1")
            B.add_material(m, "Water, liquid" if "spf" in c["requires"] else "Copper", all_domains=True)
            geo = build_geometry(m, display=False)
            B.add_coupling(m, kind)
            yield Case(f"{kind} {study}", _sif(m, geo), frozenset(), None)


@functools.lru_cache(maxsize=1)
def _cases() -> tuple:
    return tuple([*_example_cases(), *_interface_cases(), *_coupling_cases()])


# ------------------------------------------------------------------ guard itself


@pytest.fixture
def keyword_rules(elmer):
    """(valid (section, name) pairs, allowlist names) from the installed Elmer + allowlist."""
    valid = _load_valid_keywords(_solver_keywords_path(elmer))
    allowlist = os.path.join(os.path.dirname(__file__), "keyword_allowlist.txt")
    allowed = _load_allowlist(allowlist)
    return valid, allowed


def test_emitted_keywords_are_listed(keyword_rules):
    """Every keyword Elmer Studio emits is in SOLVER.KEYWORDS (or the allowlist)."""
    valid, allowed = keyword_rules
    problems = {}
    for case in _cases():
        miss = _missing(case.sif, valid, allowed)
        if miss:
            problems[case.label] = sorted(miss)
    assert not problems, f"emitted keywords not in SOLVER.KEYWORDS/allowlist: {problems}"


def test_the_cases_cover_every_feature_and_study_kind():
    """The claim of the guard, checked: every registered feature kind (a part of another feature is reached through
    its parent), every physics interface in every dimension it offers, every study kind it supports, every coupling."""
    cases = _cases()
    seen = set().union(*(c.features for c in cases))
    parents = {"ht.fluid.eq": "ht.fluid", "cd.elyte.eq": "cd.elyte", "tds.tp.eq": "tds.tp",
               "tds.reac.mat": "tds.reac", "pde.cfeq.src": "pde.cfeq"}
    no_sif = ({k for pd in PHYSICS.values() if not pd.elmer
               for k in pd.domain + pd.boundary + pd.edge + pd.point + [d[0] for d in pd.defaults]}
              | {k for k, f in FEATURES.items() if f.section == "none"})
    expected = {parents.get(k, k) for k in FEATURES if k not in no_sif}
    assert not expected - seen, f"feature kinds no case builds: {sorted(expected - seen)}"
    grid = {c.physics_study for c in cases if c.physics_study}
    want = {(pid, s) for pid, pd in PHYSICS.items() if pd.elmer for s in pd.studies}
    assert grid == want, f"interface/study pairs not built: {sorted(want ^ grid)}"
    labels = [c.label for c in cases]
    for pid, pd in PHYSICS.items():
        for sdim in pd.dims if pd.elmer else ():
            for study in pd.studies:
                assert f"{pid} {sdim} {study}" in labels, f"{pid} not built in {sdim} / {study}"
    for kind in COUPLINGS:
        assert any(lb.startswith(kind + " ") for lb in labels), f"coupling {kind} not built"


def test_numbered_keywords_follow_elmers_lookup(keyword_rules):
    """Elmer accepts `Vector Field 2` when `Vector Field 1` is listed (it retries with the trailing number replaced
    by 1).  The guard has to say the same, or it flags what Elmer accepts; a misspelt name stays flagged."""
    valid, allowed = keyword_rules
    sif = 'Solver 1\n  Vector Field 2 = String "x"\n  Scalar Field 12 = String "y"\n  Vector Fielx 2 = String "z"\n'
    assert _missing(sif, valid, allowed) == {"solver: vector fielx 2"}
    assert _numbered_alias("vector field 0") is None and _numbered_alias("a 10") == "a 1"
    assert _numbered_alias("vector field 1234") is None


def test_allowlist_entries_cite_an_elmer_source():
    """Documented contract: every allowlist entry cites the Elmer source that reads it.  The parser is tried on
    sample lines (the allowlist itself may be empty), then on the allowlist."""
    sample = ["# a comment", "", "Cited Keyword   # src/modules/Some.F90: reads it", "Bare Keyword", "Empty Cite #  "]
    assert _uncited_allowlist_entries(sample) == ["line 4: Bare Keyword", "line 5: Empty Cite"]
    assert _allowlist_names(sample) == {"cited keyword", "bare keyword", "empty cite"}
    with open(os.path.join(os.path.dirname(__file__), "keyword_allowlist.txt"), errors="replace") as f:
        assert _uncited_allowlist_entries(f) == []


# ------------------------------------------------------------------ negative control


def test_invented_keyword_is_rejected(keyword_rules):
    """An invented keyword must fail the guard (not in SOLVER.KEYWORDS or allowlist)."""
    valid, allowed = keyword_rules
    sif = _cases()[0].sif
    bogus = sif.replace("Boundary Condition 1", "Boundary Condition 1\n  BogusKeyXyz = Real 1.23", 1)
    miss = _missing(bogus, valid, allowed)
    assert "bc: boguskeyxyz" in miss, f"invented keyword not rejected; missing={sorted(miss)}"


def test_keyword_listed_for_another_section_is_rejected(keyword_rules):
    """The case this guard exists for: `Az` is a boundary condition keyword, not an initial condition one (Elmer
    reports it as unlisted there).  Named in the right section it passes, so the check is not just strict about
    everything."""
    valid, allowed = keyword_rules
    sif = next(c.sif for c in _cases() if "Initial Condition 1\n" in c.sif and "Boundary Condition 1\n" in c.sif)
    wrong = sif.replace("Initial Condition 1\n", "Initial Condition 1\n  Az = Real 0.0\n", 1)
    assert "ic: az" in _missing(wrong, valid, allowed)
    right = sif.replace("Boundary Condition 1\n", "Boundary Condition 1\n  Az = Real 0.0\n", 1)
    assert "bc: az" not in _missing(right, valid, allowed)
