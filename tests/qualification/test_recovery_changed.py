"""Crash recovery of models that differ from tests/test_recovery.py's (structural, time dependent, assembly with two
physics, parametrised geometry): a session that dies with unsaved edits leaves a checkpoint holding those edits,
the next session finds it, opens it as an unsaved model under its file name, and names the job that was running.

Both sessions run in child processes.  An earlier version created a second MainWindow in the pytest process and
crashed the macOS runner with a bus error (a second Qt/VTK window in one process); a child per phase is what
tests/test_recovery.py's crash test effectively does as well."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap

import pytest

pytest.importorskip("PySide6")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CRASH = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {root!r})
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    from elmerstudio.core import builder as B, project
    from elmerstudio.ui.main_window import MainWindow
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    {build}
    w._set_model(m, {path!r}, project.new_workdir())
    w.rename(m.component.child({physics!r}), {label!r})
    {edit}
    w.checkpoint()
    w.recovery.note_job({job!r})
    print("CHECKPOINT", flush=True)
    {hard_exit}
""")

# A crash ends the process with no close and no clean-up.  On Windows os._exit is not that: ExitProcess still runs
# every DLL's detach and thread-local destructors, and Qt's delivers the deleteLater still pending (the Settings form
# the edits replaced, whose fields have Python-connected signals) in a process that is half gone; PySide throws from
# that destructor and the child aborts with 0xC0000409 now and then (Windows CI, 2026-11-27 and 2026-12-11).
# TerminateProcess is the hard kill; elsewhere os._exit is.
HARD_EXIT = ('import ctypes; sys.platform == "win32" and '
             'ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), {code}); os._exit({code})')

RECOVER = textwrap.dedent("""
    import json, os, sys, tempfile
    sys.path.insert(0, {root!r})
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    from elmerstudio.core import recovery
    from elmerstudio.ui.main_window import MainWindow
    found = recovery.orphans()
    out = {{"orphans": len(found)}}
    w = MainWindow(None, show_new=False)
    w.no_modal = True
    w.qs = QSettings(os.path.join(tempfile.mkdtemp(prefix="es_qs_"), "s.ini"), QSettings.IniFormat)
    out["recovered"] = bool(found) and bool(w.recover(found[0]))
    if out["recovered"]:
        out["job"] = found[0]["job"]["title"]
        out["label"] = w.model.component.child({physics!r}).label
        out["dirty"] = bool(w.dirty)
        out["file_path"] = w.file_path
        out["messages"] = w.messages.view.toPlainText()
        out["orphans_after"] = len(recovery.orphans())
        out["holds_checkpoint"] = bool(w.recovery.has_checkpoint())
        out["ngeom"] = sum(1 for g in w.model.component.child("geometry").children if g.kind != "geom.finalize")
        tbl = w.model.global_defs.child("params").props.get("table") or []
        out["params"] = {{r["name"]: r["expr"] for r in tbl}}
        out["saved"] = bool(w.file_save_as({path!r}))
        out["checkpoint_after_save"] = bool(w.recovery.has_checkpoint())
    print("RESULT " + json.dumps(out), flush=True)
    {hard_exit}
""")

CASES = {
    "structural_3d": dict(
        build='m = B.new_model("3D", ["solid"], "stationary")\n'
              '    m.create("geom.block", m.component.child("geometry"), index=0, w="0.1", d="0.05", h="0.02")\n'
              '    B.add_material(m, "Structural steel", all_domains=True)',
        physics="physics.solid", label="Structural load changed", edit="pass", job="Computing Structural Study",
        ngeom=1, params={}),
    "time_dependent": dict(
        build='m = B.new_model("2D", ["tds"], "time")\n'
              '    m.create("geom.rectangle", m.component.child("geometry"), index=0, w="1", h="0.1")',
        physics="physics.tds", label="Transient diffusion edited", edit="pass", job="Solving Time Dependent",
        ngeom=1, params={}),
    "assembly_multiphysics": dict(
        build='m = B.new_model("2D", ["ht", "spf"], "stationary")\n'
              '    g = m.component.child("geometry")\n'
              '    m.create("geom.rectangle", g, index=0, w="0.5", h="0.1")\n'
              '    m.create("geom.rectangle", g, index=1, w="0.5", h="0.1", x="0.5")\n'
              '    g.child("geom.finalize").props["action"] = "none"\n'
              '    B.add_material(m, "Copper", all_domains=True)',
        physics="physics.ht", label="Assembly thermal edited", edit="pass", job="Computing Multiphysics Assembly",
        ngeom=2, params={}),
    "parametrised_geometry": dict(
        build='m = B.new_model("3D", ["ht"], "stationary")\n'
              '    m.global_defs.child("params").props["table"] = [\n'
              '        {"name": "L", "expr": "50[mm]", "descr": ""}, {"name": "W", "expr": "20[mm]", "descr": ""}]\n'
              '    m.create("geom.block", m.component.child("geometry"), index=0, w="L", d="W", h="10[mm]")\n'
              '    m.create("geom.cylinder", m.component.child("geometry"), index=1, r="W/4", h="10[mm]", x="L/2", y="W/2", z="0")\n'
              '    B.add_material(m, "Copper", all_domains=True)',
        physics="physics.ht", label="Complex busbar edited",
        edit='m.global_defs.child("params").props["table"][0]["expr"] = "60[mm]"',     # edited after the model was set
        job="Computing Complex Model", ngeom=2, params={"L": "60[mm]", "W": "20[mm]"}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_a_crashed_session_of_another_model_is_recovered(name, monkeypatch):
    c = CASES[name]
    rec_root = tempfile.mkdtemp(prefix="es_rec_changed_")
    monkeypatch.setenv("ELMERSTUDIO_RECOVERY_DIR", rec_root)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", ELMERSTUDIO_RECOVERY_DIR=rec_root)
    path = os.path.join(tempfile.mkdtemp(prefix="es_rec_"), f"{name}.esm")

    def run(code):
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                              timeout=240)

    r = run(CRASH.format(root=ROOT, path=path, build=c["build"].replace("\n    ", "\n"), physics=c["physics"], label=c["label"],
                         edit=c["edit"], job=c["job"], hard_exit=HARD_EXIT.format(code=3)))
    assert r.returncode == 3 and "CHECKPOINT" in r.stdout, f"exit {r.returncode:#x}\n{r.stdout}{r.stderr}"

    r = run(RECOVER.format(root=ROOT, physics=c["physics"], path=path, hard_exit=HARD_EXIT.format(code=0)))
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line, r.stdout + r.stderr
    out = json.loads(line[len("RESULT "):])
    assert out["orphans"] == 1 and out["recovered"], out
    assert out["label"] == c["label"] and out["dirty"] and out["file_path"] == path     # unsaved, under its file name
    assert out["ngeom"] == c["ngeom"]
    for k, v in c["params"].items():
        assert out["params"].get(k) == v, out["params"]       # the edit made after the model was set is in the checkpoint
    assert "Recovered the unsaved model" in out["messages"] and f"'{c['job']}' was running" in out["messages"]
    assert out["orphans_after"] == 0 and out["holds_checkpoint"]          # consumed, and this session holds the model
    assert out["saved"] and not out["checkpoint_after_save"]              # saving makes it unnecessary
    assert os.path.isfile(path)
