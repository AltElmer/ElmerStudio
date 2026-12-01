"""Keyword guard (part a): every `Keyword = ...` Elmer Studio emits must be listed, *in the section it is used in*,
in the installed SOLVER.KEYWORDS or (by name) in tests/keyword_allowlist.txt.

Section matters: Elmer reports a keyword listed only for another section as "Unlisted keyword" (the coil example
emitted `Az` in an Initial Condition, which SOLVER.KEYWORDS lists for boundary conditions only).  A check of the names
alone passed that case.  The guard covers the SIF of the bundled examples (first study step), which use 34 of the 87
feature kinds: a feature no example uses is not looked at.  Part (b) (study_runner scanning solver.log for
"Unlisted keyword" / "not used" messages) is the check at run time.
"""
from __future__ import annotations

import os
import re

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.examples import EXAMPLES
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.sif import build_sif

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


def _load_allowlist(path: str) -> set[str]:
    names: set[str] = set()
    if not os.path.isfile(path):
        return names
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = line.split("#", 1)[0].strip()
            if name:
                names.add(_base(name).lower())
    return names


def _base(name: str) -> str:
    """Strip an Elmer array suffix such as `Coordinate Mapping(3)` -> `Coordinate Mapping`."""
    return _ARRAY_SUFFIX.sub("", name).strip()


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
    """'section: keyword' of what the SIF emits that its section does not list (and the allowlist does not name)."""
    return {f"{sec}: {name}" for sec, name in _emit_keywords(sif_text) - valid if name not in allowed}


def _build_all_sifs():
    """Yield (example_key, sif_text) for every node/study type the package emits."""
    for key, (_, maker) in sorted(EXAMPLES.items()):
        m = maker()
        geo = build_geometry(m, display=False)
        st = m.studies()[0]
        step = B.study_steps(st)[0]
        sif = build_sif(m, st, step, geo, 1000).text
        yield key, sif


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
    for key, sif in _build_all_sifs():
        miss = _missing(sif, valid, allowed)
        if miss:
            problems[key] = sorted(miss)
    assert not problems, f"emitted keywords not in SOLVER.KEYWORDS/allowlist: {problems}"


def test_allowlist_entries_cite_an_elmer_source():
    """Documented contract: every allowlist entry cites the Elmer source that reads it."""
    allowlist = os.path.join(os.path.dirname(__file__), "keyword_allowlist.txt")
    with open(allowlist, errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "#" not in stripped:
                name = stripped.split()[0] if stripped else ""
                raise AssertionError(
                    f"tests/keyword_allowlist.txt:{lineno}: entry {name!r} has no Elmer source citation"
                )


# ------------------------------------------------------------------ negative control


def test_invented_keyword_is_rejected(keyword_rules):
    """An invented keyword must fail the guard (not in SOLVER.KEYWORDS or allowlist)."""
    valid, allowed = keyword_rules
    key, sif = next(iter(_build_all_sifs()))
    bogus = sif.replace("Boundary Condition 1", "Boundary Condition 1\n  BogusKeyXyz = Real 1.23", 1)
    miss = _missing(bogus, valid, allowed)
    assert "bc: boguskeyxyz" in miss, f"invented keyword not rejected; missing={sorted(miss)}"


def test_keyword_listed_for_another_section_is_rejected(keyword_rules):
    """The case this guard exists for: `Az` is a boundary condition keyword, not an initial condition one (Elmer
    reports it as unlisted there and ignores it).  Named in the right section it passes, so the check is not just
    strict about everything."""
    valid, allowed = keyword_rules
    sif = next(s for _k, s in _build_all_sifs() if "Initial Condition 1\n" in s and "Boundary Condition 1\n" in s)
    wrong = sif.replace("Initial Condition 1\n", "Initial Condition 1\n  Az = Real 0.0\n", 1)
    assert "ic: az" in _missing(wrong, valid, allowed)
    right = sif.replace("Boundary Condition 1\n", "Boundary Condition 1\n  Az = Real 0.0\n", 1)
    assert "bc: az" not in _missing(right, valid, allowed)
