"""Keyword guard (part b): study_runner flags solver.log lines that report a keyword
as not found / not used / wrong type as user-visible warnings.

Tests here run ElmerSolver (the `elmer` fixture) and are skipped when Elmer is not
installed.
"""
from __future__ import annotations

import os

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.elmer import run_case_blocking, write_case
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.meshing import build_mesh
from elmerstudio.core.sif import build_sif
from elmerstudio.core.study_runner import circuit_sources, keyword_problems, solver_variables

BOGUS_KEY = "BogusDeckKeyZ9"


def _build_example_case(key):
    """Return (sif_text, elmer_mesh) for an example's first study step."""
    from elmerstudio.core.examples import EXAMPLES

    _, maker = EXAMPLES[key]
    m = maker()
    geo = build_geometry(m, display=False)
    st = m.studies()[0]
    step = B.study_steps(st)[0]
    sif = build_sif(m, st, step, geo, 1000).text
    mesh = build_mesh(m)
    return sif, mesh.to_elmer()


def _bogus_sif(sif):
    """Inject an invented keyword into the first Boundary Condition section."""
    anchor = "Boundary Condition 1"
    assert anchor in sif, "example has no Boundary Condition 1 section"
    return sif.replace(anchor, anchor + f"\n  {BOGUS_KEY} = Real 1.23", 1)


def _run_sif(tmp_path, inst, sif, elmer_mesh):
    d = str(tmp_path / "case")
    write_case(d, elmer_mesh, sif)
    return run_case_blocking(d, inst, nproc=1, timeout=240)


# ------------------------------------------------------------------ scanner (no Elmer needed)


def test_keyword_problems_scanner():
    lines = [
        'CheckKeyword:  Unlisted keyword: [bogusdeckkeyz9] in section: [boundary condition 1]',
        "  ListTagKeywords: Setting weight for keywords!",
        "Unlisted keyword: [AnotherBogus] in section: [initial condition 2].",
        "WARNING:: GetPermittivity: Permittivity not defined in material, defaulting to that of vacuum",
    ]
    found = keyword_problems(lines)
    assert len(found) == 2
    assert any("bogusdeckkeyz9" in ln for ln in found)
    assert any("AnotherBogus" in ln for ln in found)


def test_keyword_problems_are_reported_once():
    """A parallel run reports a keyword once per partition: the scan returns it once, however many lines say so."""
    line = "CheckKeyword:  Unlisted keyword: [bogus] in section: [equation 1]"
    assert keyword_problems([line] * 4 + ["other", line + " "]) == [line]
    seen = set()                                   # the live scan, a line at a time, keeps its memory in `seen`
    assert [p for ln in [line, line, "other", line] for p in keyword_problems([ln], seen=seen)] == [line]


def test_values_under_a_solved_variables_name_are_not_keyword_problems():
    """`u = ...` in an Initial or Boundary Condition of a Coefficient Form PDE is read by Elmer; the name of a
    variable cannot be listed in SOLVER.KEYWORDS, so Elmer reports it as unlisted.  Any other name, or the same name
    in another section, still counts."""
    lines = ["CheckKeyword:  Unlisted keyword: [u] in section: [initial condition 1]",
             "CheckKeyword:  Unlisted keyword: [u] in section: [boundary condition 3]",
             "CheckKeyword:  Unlisted keyword: [u] in section: [material 1]",
             "CheckKeyword:  Unlisted keyword: [v] in section: [initial condition 1]"]
    assert keyword_problems(lines, variables={"u"}) == lines[2:]
    assert keyword_problems(lines) == lines
    sif = 'Solver 1\n  Variable = u\n  Variable = -dofs 2 Displacement\n  Variable = Flow Solution[Velocity:2 Pressure:1]\n'
    assert solver_variables(sif) == {"u", "displacement", "flow solution"}


def test_a_circuit_sources_keyword_is_not_a_keyword_problem():
    """The circuit definition names each source and CircuitsAndDynamics reads the body-force keyword of that name
    ("<name> re" / "<name> im" in a frequency study); Elmer reports it as unlisted.  The same name in another
    section, or a name the circuit does not declare, still counts."""
    sif = ('$ Circuits = 1\n$ C.1.source.1 = "vsource2"\n'
           'Body Force 1\n  vsource2 Re = Real 1\n  vsource2 Im = Real 0\nEnd\n')
    assert circuit_sources(sif) == {"vsource2", "vsource2 re", "vsource2 im"}
    lines = ["CheckKeyword:  Unlisted keyword: [vsource2 re] in section: [body force 1]",
             "CheckKeyword:  Unlisted keyword: [vsource2 im] in section: [body force 1]",
             "CheckKeyword:  Unlisted keyword: [vsource2 re] in section: [material 1]",
             "CheckKeyword:  Unlisted keyword: [vsource1] in section: [body force 1]"]
    assert keyword_problems(lines, sources=circuit_sources(sif)) == lines[2:]
    assert keyword_problems(lines) == lines


# ------------------------------------------------------------------ negative control: bogus deck is flagged


def test_bogus_deck_flagged(elmer, tmp_path):
    sif, elmer_mesh = _build_example_case("busbar")
    rs = _run_sif(tmp_path, elmer, _bogus_sif(sif), elmer_mesh)
    log = "\n".join(rs.lines)
    assert "unlisted keyword" in log.lower(), f"Elmer did not report the bogus keyword:\n{log[-1500:]}"
    problems = keyword_problems(rs.lines)
    assert problems, f"study_runner keyword_problems() found nothing in:\n{log[-1500:]}"
    assert any(BOGUS_KEY.lower() in ln.lower() for ln in problems), f"bogus keyword not flagged:\n{problems}"


# ------------------------------------------------------------------ pass on main: current output is clean


def test_coil_solver_log_clean_on_main(elmer, tmp_path):
    """The coil example previously emitted `Az` in an Initial Condition, which Elmer
    reports as an unlisted keyword.  After the emitter fix, main's output is clean."""
    sif, elmer_mesh = _build_example_case("coil")
    rs = _run_sif(tmp_path, elmer, sif, elmer_mesh)
    log = "\n".join(rs.lines)
    problems = keyword_problems(rs.lines)
    assert not problems, f"coil solver.log reports keyword problems on main:\n{problems}\n{log[-1500:]}"


# ------------------------------------------------------------------ the run loop emits the warning (no Elmer needed)


def test_run_elmer_emits_keyword_problems_as_warnings(monkeypatch):
    """keyword_problems() alone proves nothing about the study: the line must reach the user as a 'warning' event
    from StudyRunner._run_elmer, and a clean log line must not."""
    import threading
    from types import SimpleNamespace

    from elmerstudio.core import study_runner as S

    bad = "CheckKeyword:  Unlisted keyword: [az] in section: [initial condition 1]"
    log = ["MAIN: Reading Model: case.sif\n", bad + "\n", "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0 0.0 )\n"]

    class Proc:
        stdout = iter(log)
        returncode = 0

        def wait(self):
            pass

    r = S.StudyRunner.__new__(S.StudyRunner)
    r._nproc, r._stop, r._proc = 1, threading.Event(), None
    r.inst = SimpleNamespace(env=lambda: {})
    events = []
    r.emit = lambda kind, payload=None: events.append((kind, payload))
    monkeypatch.setattr(S, "partition_command", lambda inst, n: None)
    monkeypatch.setattr(S, "solver_command", lambda inst, n: ["ElmerSolver"])
    monkeypatch.setattr(S.subprocess, "Popen", lambda *a, **k: Proc())
    r._run_elmer(".", SimpleNamespace(label="Step 1"), 0, 1)
    assert [p for k, p in events if k == "warning"] == [bad]
    assert [p for k, p in events if k == "log"] == [ln.rstrip("\n") for ln in log]


@pytest.mark.parametrize("pid, kind", [("pde", "pde.dir"), ("cd", "cd.pot")])
def test_solver_variable_name_in_a_condition_is_not_reported(elmer, tmp_path, pid, kind):
    """Elmer reports `u` (a Coefficient Form PDE) and `phil` (a Current Distribution) as unlisted in the initial and
    boundary conditions, though it reads them (so the control: the raw log does contain the report); the run's
    warnings leave them out."""
    from test_keyword_guard import _model, _sif

    m, _ph, geo = _model(pid, "2D", "stationary", [(kind, {})])
    sif = _sif(m, geo)
    rs = _run_sif(tmp_path, elmer, sif, build_mesh(m).to_elmer())
    raw = keyword_problems(rs.lines)
    assert any("Unlisted keyword" in ln for ln in raw), "Elmer no longer reports the variable's name: drop the exemption"
    assert keyword_problems(rs.lines, solver_variables(sif)) == []
