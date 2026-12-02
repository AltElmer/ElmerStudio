"""GraphicsView.snapshot in the interactive window must not leave the live render window in off-screen mode.

It runs in a child process on the platform's own Qt plugin (the tests of the suite run on the offscreen platform,
where the interactive path is not taken); without a display and OpenGL the test is skipped, which proves nothing."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r"""
import os, sys, tempfile
sys.path.insert(0, sys.argv[1])
from PySide6.QtWidgets import QApplication
app = QApplication([])
from elmerstudio.ui.graphics import GraphicsView
g = GraphicsView(); g.resize(400, 300); g.show()
for _ in range(20):
    app.processEvents()
if not g._ok or g.plotter is None or g.plotter.ren_win is None:
    print("NOGL"); sys.stdout.flush(); os._exit(0)
rw = g.plotter.ren_win
before = int(rw.GetOffScreenRendering())
path = os.path.join(tempfile.mkdtemp(prefix="es_snap_"), "s.png")
g.snapshot(path, 200, 100)
print("RESULT", before, int(rw.GetOffScreenRendering()), os.path.getsize(path) > 0)
sys.stdout.flush(); os._exit(0)
"""


def test_snapshot_leaves_the_live_window_on_screen():
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    run = subprocess.run([sys.executable, "-c", CHILD, ROOT], env=env, capture_output=True, text=True, timeout=180)
    out = run.stdout.strip().splitlines()
    if "Failed to initialize OpenGL" in run.stderr:           # a runner without an OpenGL driver (Qt aborts)
        pytest.skip("no OpenGL for the interactive window on this runner")
    assert run.returncode == 0 and out, f"the child crashed: {run.stderr.strip()[-400:]}"
    if out[-1] == "NOGL":
        pytest.skip("no display / OpenGL for the interactive window")
    assert out[-1] == "RESULT 0 0 True", out[-1]
