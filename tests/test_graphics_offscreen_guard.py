"""Qt's offscreen platform on macOS cannot do OpenGL and a VTK render there kills the process (macOS CI: the reference
corpus tool died with SIGSEGV after its first state), so GraphicsView must report 'no 3D graphics' instead of building
a view that crashes on first use.  Elsewhere the view is built as before (the control)."""
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402


def _make(monkeypatch, platform):
    from elmerstudio.ui.graphics import GraphicsView
    app = QApplication.instance() or QApplication([])
    from PySide6.QtGui import QGuiApplication
    # the guard looks at the platform name, so make it say offscreen whatever the real plugin is
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "offscreen"))
    monkeypatch.setattr(sys, "platform", platform)
    return GraphicsView()


def test_macos_offscreen_reports_no_3d_graphics(monkeypatch):
    g = _make(monkeypatch, "darwin")
    assert g._ok is False and g.plotter is None


def test_other_platforms_still_build_the_view(monkeypatch):
    g = _make(monkeypatch, "linux")
    assert g._ok is True and g.plotter is not None
    g.plotter.close()
