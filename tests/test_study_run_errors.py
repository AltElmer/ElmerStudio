"""Run errors: a failed solver run is not a "not converged" one, every backend raises StudyRunError for both, and
the headless CLI maps them to exit code 1 (not 3) and writes strict JSON.

The backend tests replace the solver process by a fake that fails; they need no solver (gmsh meshes the NASTRAN
model).
"""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from elmerstudio.core import builder as B
from elmerstudio.core.backends.openfoam.dialect import OPENCFD
from elmerstudio.core import headless
from elmerstudio.core.geometry import build_geometry
from elmerstudio.core.study_runner import StudyNotConverged, StudyRunError, StudyRunner


def _strict(text: str):
    """json.loads that refuses NaN, Infinity and -Infinity (which json.dumps writes by default)."""
    def refuse(name):
        raise ValueError(f"not valid JSON: {name}")
    return json.loads(text, parse_constant=refuse)


# ------------------------------------------------------------------------------------- the exception classes
def test_a_failed_run_is_not_a_not_converged_run():
    failed = StudyRunError("solver stopped", "failed", "/f", ["d"])
    assert not isinstance(failed, StudyNotConverged)
    assert (failed.status, failed.folder, failed.diagnostics) == ("failed", "/f", ["d"])
    bare = StudyRunError("x")
    assert bare.status == "failed" and bare.folder is None and bare.diagnostics == []
    nc = StudyNotConverged("ran out of iterations")
    assert isinstance(nc, StudyRunError) and isinstance(nc, RuntimeError)
    assert nc.status == "not converged"
    try:
        raise failed
    except StudyNotConverged:                # what a convergence probe catches
        pytest.fail("a failed run was caught as 'not converged'")
    except StudyRunError:
        pass


# ------------------------------------------------------------------------------------------- the backends
class _FakeInstall:
    """Enough of an OpenFOAM / NASTRAN installation for the runners up to the solver process."""
    kind = "native"
    exe = "fake-solver"
    version = "fake"
    dialect = OPENCFD                   # the version an OpenFOAM case is written for

    def describe(self):
        return "fake solver"

    def env(self):
        return dict(os.environ)

    def popen_kwargs(self):
        return {}

    def prepare_case(self, case):
        pass

    def kill(self, proc, case=None):
        pass


def test_openfoam_blockmesh_failure_is_a_run_error_with_its_folder(monkeypatch):
    from test_openfoam import channel
    from elmerstudio.core.backends.openfoam import runner as foam
    from elmerstudio.core.backends.openfoam.runner import FoamRunState

    def fake_run(self, command, case, logs, job, total, step, P=None):
        return FoamRunState(returncode=1, fatal=["cannot open file system/blockMeshDict"], ended=True)

    monkeypatch.setattr(foam.FoamStudy, "_run", fake_run)
    m, *_ = channel(N=4)
    st = m.studies()[0]
    st.props["backend"] = "openfoam"
    r = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_foam_"), None)
    with pytest.raises(StudyRunError) as e:
        foam.FoamStudy(r, _FakeInstall()).run()
    assert not isinstance(e.value, StudyNotConverged)
    assert e.value.status == "failed" and "blockMesh" in str(e.value)
    assert e.value.folder and os.path.isdir(e.value.folder)
    assert e.value.diagnostics == [str(e.value)]


def _axial_bar():
    m = B.new_model("2D", ["solid"], "stationary")
    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.05")
    B.add_material(m, "Structural steel", all_domains=True)
    mn = m.component.child("mesh")
    mn.props["sequence"] = "user"
    m.create("mesh.size", mn, mode="custom", hmax="0.05", hmin="0.02")
    geo = build_geometry(m, display=False)
    ph = m.component.child("physics.solid")
    ph.props["plane"] = "stress"
    B.add_feature(m, ph, "solid.fixed", geo.select("boundary", xmax=0))
    bl = B.add_feature(m, ph, "solid.bload", geo.select("boundary", xmin=0.99))
    bl.props.update({"type": "force", "Fx": "2e7[N/m^2]", "Fy": "0[N/m^2]"})
    return m


def test_nastran_failed_run_is_a_run_error_with_its_folder(monkeypatch):
    from elmerstudio.core.backends.nastran import runner as nr

    class FakeProc:
        returncode = 3

        def __init__(self, *a, **k):
            pass

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(nr.subprocess, "Popen", FakeProc)
    m = _axial_bar()
    st = m.studies()[0]
    st.props["backend"] = "nastran"
    r = StudyRunner(m, st, tempfile.mkdtemp(prefix="es_nastran_"), None)
    with pytest.raises(StudyRunError) as e:
        nr.NastranStudy(r, _FakeInstall()).run()
    assert not isinstance(e.value, StudyNotConverged)
    assert e.value.status == "failed" and "NASTRAN" in str(e.value)
    assert e.value.folder and os.path.isfile(os.path.join(e.value.folder, "meta.json"))
    assert e.value.diagnostics


# ------------------------------------------------------------------------------------------ the headless CLI
@pytest.mark.parametrize("exc, status", [
    (StudyRunError("solver stopped", "failed", "/f", ["d1"]), "failed"),
    (StudyNotConverged("iterations ran out", "not converged", "/f", ["d2"]), "not converged"),
    (StudyRunError("no folder yet"), "failed"),
])
def test_headless_maps_run_errors_to_exit_1(monkeypatch, capsys, exc, status):
    class Runner:
        def __init__(self, *a, **k):
            pass

        def run(self):
            raise exc

    monkeypatch.setattr(headless, "find_elmer", lambda: object())
    monkeypatch.setattr(headless, "StudyRunner", Runner)
    assert headless.run_headless(["--example", "capacitor"]) == 1
    out, err = capsys.readouterr()
    assert out == "", "a failed run wrote to stdout"
    d = _strict(err)
    assert d["ok"] is False and d["solve"]["status"] == status
    assert d["model"]["example"] == "capacitor" and d["model"]["studies"]


def test_headless_other_exceptions_stay_internal_errors(monkeypatch, capsys):
    class Runner:
        def __init__(self, *a, **k):
            pass

        def run(self):
            raise RuntimeError("something else")

    monkeypatch.setattr(headless, "find_elmer", lambda: object())
    monkeypatch.setattr(headless, "StudyRunner", Runner)
    assert headless.run_headless(["--example", "capacitor"]) == 3
    assert _strict(capsys.readouterr().err)["ok"] is False


def test_error_report_names_what_was_known(capsys):
    assert headless.run_headless(["/no/such/model.esm"]) == 2
    d = _strict(capsys.readouterr().err)
    assert d["model"]["file"] == "/no/such/model.esm"
    # an unknown parameter is found after the model loaded: its label, studies and parameters are reported
    assert headless.run_headless(["--example", "capacitor", "--param", "NOPE=1"]) == 2
    d = _strict(capsys.readouterr().err)
    assert d["model"]["example"] == "capacitor" and d["model"]["studies"] and d["model"]["label"]


def test_derived_table_has_no_nan_in_json():
    import numpy as np

    class Frame:
        value = None                         # no time value

    class Sol:
        frames = [Frame(), Frame()]

        def available(self):
            return [("V", "Potential", "V", "scalar")]

        def describe(self, scalar):
            return "Potential", 0

        def evaluate(self, scalar, fi):
            if fi == 0:
                raise KeyError("no such field")
            return np.array([1.0, np.nan, 3.0])

        def maxmin(self, scalar, fi, where):
            return 3.0, 1.0

        def integrate(self, scalar, fi, where):
            return float("nan")

    errors: list[str] = []
    cols, rows = headless._derived_table(Sol(), errors)
    assert len(errors) == 1 and "frame 1" in errors[0] and "KeyError" in errors[0]
    assert rows[0][2:] == [None, None, None, None]
    text = json.dumps(headless._finite({"derived": {"columns": cols, "rows": rows}}), allow_nan=False)
    assert _strict(text)["derived"]["rows"][1][2] == 2.0
    assert _strict(text)["derived"]["rows"][1][5] is None        # the NaN integral
    with pytest.raises(ValueError):
        json.dumps({"x": float("nan")}, allow_nan=False)        # control: the unsanitized dump is what failed


def test_export_folders_are_made_before_the_solve(tmp_path, monkeypatch, capsys):
    """A missing export folder used to fail as exit 3 after the full solve."""
    def no_elmer():
        raise AssertionError("the solve started")

    monkeypatch.setattr(headless, "find_elmer", no_elmer)
    target = tmp_path / "a" / "b" / "t.csv"
    assert headless.run_headless(["--example", "capacitor", "--export", f"table:{target}"]) == 3
    assert target.parent.is_dir(), "the export folder was not created before the solve"
    assert "the solve started" in capsys.readouterr().err
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert headless.run_headless(["--example", "capacitor", "--export", f"table:{blocker / 'x.csv'}"]) == 2
    assert "cannot create the folder" in _strict(capsys.readouterr().err)["error"]


def test_two_exports_of_one_kind_are_both_reported(tmp_path, elmer, capsys):
    a, b = tmp_path / "one.csv", tmp_path / "two.csv"
    out = tmp_path / "s.json"
    rc = headless.run_headless(["--example", "capacitor", "--export", f"table:{a}", "--export", f"table:{b}",
                                "--json", str(out)])
    assert rc == 0
    assert a.is_file() and b.is_file()
    assert _strict(out.read_text())["exports"] == {"table": [str(a), str(b)]}


def test_converged_summary_goes_to_stdout_and_nothing_to_stderr(elmer, capsys):
    assert headless.run_headless(["--example", "capacitor"]) == 0
    out, err = capsys.readouterr()
    assert _strict(out)["ok"] is True and "ok" not in err
