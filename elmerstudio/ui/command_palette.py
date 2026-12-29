"""Quick-jump Command Palette (Ctrl+K): instant fuzzy search over commands, model nodes, physics, and examples."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout


@dataclass
class PaletteEntry:
    category: str
    label: str
    detail: str
    callback: Callable[[], None]
    shortcut: str = ""


def fuzzy_score(query: str, text: str) -> int | None:
    """Return a higher-is-better score when *query* matches *text*, else None."""
    q = query.strip().lower()
    if not q:
        return 0
    t = text.lower()
    if q == t:
        return 1000
    if t.startswith(q):
        return 800 - len(t)
    tokens = q.split()
    if all(tok in t for tok in tokens):
        pos = sum(t.find(tok) for tok in tokens)
        return 600 - pos - len(t) // 4
    # Subsequence match fallback
    qi = 0
    bonus = 0
    for i, ch in enumerate(t):
        if qi < len(q) and ch == q[qi]:
            if i == 0 or t[i - 1] in " /_-:([":
                bonus += 10
            qi += 1
    if qi == len(q):
        return 200 + bonus - len(t)
    return None


def filter_entries(entries: list[PaletteEntry], query: str, limit: int = 50) -> list[PaletteEntry]:
    if not query.strip():
        return entries[:limit]
    scored: list[tuple[int, int, PaletteEntry]] = []
    for idx, e in enumerate(entries):
        s_lbl = fuzzy_score(query, e.label)
        s_all = fuzzy_score(query, f"{e.category} {e.label} {e.detail}")
        best = max(v for v in (s_lbl + 120 if s_lbl is not None else None, s_all) if v is not None) if (
            s_lbl is not None or s_all is not None
        ) else None
        if best is not None:
            scored.append((best, -idx, e))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [e for _s, _i, e in scored[:limit]]


class CommandPalette(QDialog):
    """Keyboard-first fuzzy command palette (Ctrl+K)."""

    def __init__(self, entries: list[PaletteEntry], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setModal(True)
        self.resize(580, 420)
        self._entries = entries
        self._visible: list[PaletteEntry] = []
        self.chosen: PaletteEntry | None = None

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(6)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Type a command, model node, physics interface, or example...")
        self.search.textChanged.connect(self._update)
        self.search.returnPressed.connect(self._activate)
        v.addWidget(self.search)

        self.list = QListWidget(self)
        self.list.itemActivated.connect(lambda _it: self._activate())
        v.addWidget(self.list, 1)

        hint = QLabel("Enter to run  |  Up/Down to navigate  |  Esc to close", self)
        hint.setObjectName("SettingsSubtitle")
        v.addWidget(hint)

        self._update("")
        self.search.setFocus()

    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (Qt.Key_Down, Qt.Key_Up) and self.list.count():
            cur = self.list.currentRow()
            nxt = (cur + (1 if k == Qt.Key_Down else -1)) % self.list.count()
            self.list.setCurrentRow(nxt)
            return
        if k in (Qt.Key_Return, Qt.Key_Enter):
            self._activate()
            return
        super().keyPressEvent(ev)

    def _update(self, text: str):
        self._visible = filter_entries(self._entries, text)
        self.list.clear()
        for e in self._visible:
            right = f"   [{e.shortcut}]" if e.shortcut else ""
            sub = f"  ({e.detail})" if e.detail else ""
            item = QListWidgetItem(f"[{e.category}]  {e.label}{sub}{right}")
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _activate(self):
        row = self.list.currentRow()
        if 0 <= row < len(self._visible):
            self.chosen = self._visible[row]
            self.accept()
