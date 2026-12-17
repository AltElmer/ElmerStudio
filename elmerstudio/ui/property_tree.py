"""Browsable optical property groups keyed by native library references."""
from __future__ import annotations

import re
from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem


@dataclass(frozen=True)
class PropertyEntry:
    key: str
    name: str
    category: tuple[str, ...]
    aliases: str = ""


def _natural(text):
    return tuple(float(part) if i % 2 else part for i, part in
                 enumerate(re.split(r"(\d+(?:\.\d+)?)", text.casefold())))


class PropertyTree(QTreeWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context)
        self.entries = {}
        self.items = {}

    def rebuild(self, entries, query="", *, select=None):
        self.entries = {entry.key: entry for entry in entries}
        with QSignalBlocker(self):
            self.clear()
            self.items = {}
            groups = {(): self.invisibleRootItem()}
            for entry in sorted(self.entries.values(),
                                key=lambda e: (tuple(map(_natural, e.category)), _natural(e.name))):
                parent = groups[()]
                for depth, label in enumerate(entry.category, 1):
                    path = entry.category[:depth]
                    if path not in groups:
                        groups[path] = QTreeWidgetItem(parent, [label])
                        groups[path].setFlags(groups[path].flags() & ~Qt.ItemIsSelectable)
                    parent = groups[path]
                item = QTreeWidgetItem(parent, [entry.name])
                item.setData(0, Qt.UserRole, entry.key)
                item.setToolTip(0, entry.name)
                self.items[entry.key] = item
            self.filter(query)
            if select in self.items and not self.items[select].isHidden():
                self.select_key(select)
        self.itemSelectionChanged.emit()

    def filter(self, query):
        words = query.casefold().split()
        groups = set()
        visible = set()
        for key, item in self.items.items():
            entry = self.entries[key]
            haystack = " ".join((entry.name, *entry.category, entry.aliases)).casefold()
            matches = all(word in haystack for word in words)
            item.setHidden(not matches)
            if not matches:
                item.setSelected(False)
            parent = item.parent()
            while parent:
                groups.add(id(parent))
                if matches:
                    visible.add(id(parent))
                parent = parent.parent()
        current = self.currentItem()
        if current is not None and current.isHidden():
            self.setCurrentItem(None)
        if not words:
            self.collapseAll()
        for item in self.items.values():
            parent = item.parent()
            while parent and id(parent) in groups:
                groups.remove(id(parent))
                parent.setHidden(id(parent) not in visible)
                if words and id(parent) in visible:
                    parent.setExpanded(True)
                parent = parent.parent()

    def select_key(self, key):
        item = self.items[key]
        if item.isHidden():
            return
        parent = item.parent()
        while parent:
            parent.setExpanded(True)
            parent = parent.parent()
        self.setCurrentItem(item)
        self.scrollToItem(item)

    def _context(self, point):
        menu = QMenu(self)
        menu.addAction("Expand All", self.expandAll)
        menu.addAction("Collapse All", self.collapseAll)
        menu.exec(self.viewport().mapToGlobal(point))


def optical_group(family, name, catalog="", properties=None):
    """Classify from descriptive metadata and supported model fields."""
    name_lower = f"{name} {catalog}".casefold()
    rules = {
        "bulk": (
            ("Quartz and fused silica", r"quartz|fused silica|suprasil|herasil"),
            ("Liquids", r"water|liquids?|aqueous|saline"),
            ("Gases", r"^air\b|\bgases?\b"),
            ("Polymers", r"polymer|plastic|acrylic|polycarbonate|pmma"),
            ("Semiconductors", r"semiconductor|\bsilicon\b|gallium arsenide"),
            ("Metals", r"metals?|stainless steel|aluminium|aluminum"),
            ("Optical glass", r"glass|schott|ohara|hoya|cdgm"),
        ),
        "surface": (
            ("Ideal surfaces", r"^perfect |^bare dielectric"),
            ("Optical coatings", r"coating|anti.reflect"),
            ("Diffuse reflectors", r"lambert|diffuse|spectralon"),
            ("Reflectors", r"mirror|reflector"),
            ("Absorbers", r"absorber|black"),
        ),
        "source": (
            ("Mercury lamps", r"mercury|\bhg\b|ozone.free"),
            ("LEDs", r"\bleds?\b"),
            ("Solar and standard illuminants", r"solar|illuminant"),
            ("Thermal emitters", r"blackbody|thermal"),
            ("Monochromatic emitters", r"monochromatic|^ideal \d"),
        ),
    }
    for group, pattern in rules[family]:
        if re.search(pattern, name_lower):
            return group
    if family == "source" and properties and properties.get("line_nm"):
        return "Monochromatic emitters"
    return {"bulk": "Other optical media", "surface": "Other surfaces", "source": "Other sources"}[family]


def property_import_button(parent, formats, *, diagnostics=None):
    from PySide6.QtWidgets import QPushButton

    button = QPushButton("Import Properties…", parent)
    menu = QMenu(button)
    for label, load in formats:
        menu.addAction(label, load)
    if diagnostics:
        menu.addMenu("Advanced").addAction("Import Diagnostics…", diagnostics)
    button.setMenu(menu)
    return button
