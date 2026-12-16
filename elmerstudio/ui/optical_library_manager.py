"""Bulk, surface and source libraries in a single Studio dialog."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QMessageBox, QPushButton, QTabWidget, QVBoxLayout, QWidget)

from ..core import optical_profiles as profiles
from ..core.optical_library import parse_spectral
from ..core.optics import spectral
from .material_browser import MaterialBrowser
from .spectral_editor import SpectralEditor


class OpticalLibraryManager(QDialog):
    def __init__(self, window, target=None, *, response_tab=False):
        super().__init__(window)
        self.setWindowTitle("Optical Property Library")
        self.resize(1050, 660)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        medium = target is not None and target.kind == "optics.medium"
        bulk = MaterialBrowser(self, medium=medium, optical_only=True)
        tabs.addTab(bulk, "Bulk Materials")
        bulk.addRequested.connect(lambda name: (window.add_library_material(name), self.accept()))
        def use_optics(name):
            if medium:
                from copy import deepcopy
                from ..core.optical_library import lookup

                values = lookup(name)
                if values is None:
                    QMessageBox.information(self, "Optical Medium", "Select an entry with optical properties.")
                    return
                window._push_undo()
                target.props.update(src="user", phase="isotropic", kappa="",
                                    provenance=values.get("provenance", ""),
                                    **{key: values.get(key, "0") for key in ("n", "absorption", "scattering", "g")})
                origin = deepcopy(values.get("optical_origin", {}))
                if values.get("property_id"):
                    origin["property_id"] = values["property_id"]
                target.meta["optical_origin"] = origin
                window.tree.refresh(select=target)
            else:
                window.apply_library_optics(name)
            self.accept()

        bulk.applyOpticalRequested.connect(use_optics)
        for kind, title in (("surface", "Surface Properties"), ("source", "Optical Sources")):
            panel = ProfileLibrary(kind, window, self, target)
            tabs.addTab(panel, title)
            bulk.opticalCatalogChanged.connect(panel.refresh)
        from .spectral_response import ResponseLibraryPanel
        tabs.addTab(ResponseLibraryPanel(self), "Spectral Responses")
        if response_tab:
            tabs.setCurrentIndex(tabs.count()-1)
        elif target is not None:
            tabs.setCurrentIndex({"optics.finish": 1, "optics.surfsrc": 2}.get(target.kind, 0))


class ProfileLibrary(QWidget):
    def __init__(self, kind, window, dialog, target):
        super().__init__(dialog)
        self.kind, self.window, self.dialog, self.target = kind, window, dialog, target
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="Search properties")
        browse = QHBoxLayout()
        browse.addWidget(self.search, 1)
        catalog = QPushButton("Local optical catalog…")
        catalog.clicked.connect(self.open_catalog)
        browse.addWidget(catalog)
        layout.addLayout(browse)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        body.addWidget(self.list, 2)
        figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.axes = figure.add_subplot(121 if kind == "source" else 111)
        self.angular = figure.add_subplot(122, projection="polar") if kind == "source" else None
        body.addWidget(self.canvas, 3)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, method in (("New…", self.new), ("Edit…", self.edit), ("Duplicate…", self.duplicate),
                              ("Organize…", self.organize), ("Delete…", self.delete), ("Import JSON…", self.load), ("Export selected…", self.export),
                              ("Apply to feature", self.apply)):
            button = QPushButton(title)
            button.clicked.connect(method)
            actions.addWidget(button)
        self.search.textChanged.connect(self.refresh)
        self.list.itemSelectionChanged.connect(self.plot)
        self.refresh()

    def open_catalog(self):
        import sqlite3
        from ..core.optical_catalog import NativeCatalog
        from .tracepro_browser import TraceProBrowser

        catalog = NativeCatalog()
        if not catalog.path.exists():
            self.info.setText("Import TracePro records from the Bulk Materials tab first.")
            return
        try:
            browser = TraceProBrowser(catalog, self, kind=self.kind)
            browser.exec()
            if browser.last_created:
                self.search.clear()
            self.refresh()
            if browser.last_created:
                for i in range(self.list.count()):
                    if self.list.item(i).text() == f"Imported / {browser.last_created}":
                        self.list.setCurrentRow(i)
                        break
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.info.setText(str(exc))

    def refresh(self):
        self.records = {f"Built-in / {name}": {"properties": props, "provenance": "Synthetic built-in"}
                        for name, props in profiles.builtin_profiles(self.kind).items()}
        for name, record in profiles.user_profiles()[self.kind].items():
            label = "Imported" if record.get("origin") else "User"
            self.records[f"{label} / {name}"] = record
        self.list.clear()
        self.list.addItems([name for name in self.records if self.search.text().casefold() in (name + " " + self.records[name].get("catalog", "")).casefold()])
        if self.list.count():
            self.list.setCurrentRow(0)

    def selected(self):
        return [item.text() for item in self.list.selectedItems()]

    def plot(self):
        self.axes.clear()
        if self.angular is not None:
            self.angular.clear()
            self.angular.set_theta_zero_location("N")
            self.angular.set_thetamin(-90)
            self.angular.set_thetamax(90)
            self.angular.set_ylim(0, 1.05)
            self.angular.set_title("Relative angular intensity")
        notes = []
        mode_labels = set()
        selected = self.selected()
        for name in selected[:4]:
            record = self.records[name]
            data = record["properties"]
            keys = (("spectrum",) if self.kind == "source" else
                    ("specular", "diffuse", "absorption", "transmission") if data.get("finish") in ("coating", "absolute")
                    else ("R",) if data.get("finish") in ("mirror", "diffuse") else ())
            for key in keys:
                try:
                    raw = parse_spectral(data.get(key) or "0")
                    label = f"{name.split(' / ', 1)[1]} · {key}"
                    if self.kind == "source" and data.get("line_nm"):
                        self.axes.stem([float(data["line_nm"])], [1], label=label)
                        mode_labels.add("Discrete line weights")
                    elif isinstance(raw, list):
                        x, y = np.asarray(raw, float).T
                        if self.kind == "source" and data.get("spectrum_mode") == "lines":
                            self.axes.stem(x, y, label=label)
                            mode_labels.add("Discrete line weights")
                        else:
                            self.axes.plot(x, y, label=label)
                            mode_labels.add("Relative values")
                    elif isinstance(raw, dict):
                        lo, hi = raw["range_nm"]
                        x = np.linspace(lo, hi, 1 if lo == hi else 300)
                        self.axes.plot(x, spectral(raw, x, key), "o" if lo == hi else "-", label=label)
                    else:
                        self.axes.axhline(float(raw), label=label)
                except (ValueError, KeyError, TypeError) as exc:
                    notes.append(str(exc))
            if record.get("catalog"):
                notes.append(f"Catalog · {record['catalog']}")
            if record.get("provenance"):
                notes.append(record["provenance"])
            if self.angular is not None:
                model = data.get("angular", "normal")
                if model in ("Lambertian", "isotropic"):
                    theta = np.linspace(-np.pi/2, np.pi/2, 121)
                    intensity = np.cos(theta) if model == "Lambertian" else np.ones_like(theta)
                    self.angular.plot(theta, intensity, label=model)
                elif model == "normal":
                    self.angular.plot([0, 0], [0, 1], label="Normal ray")
                else:
                    notes.append("Collimated direction is set on the emitting geometry.")
        self.axes.set(xlabel="Wavelength (nm)", ylabel="Incident power fraction" if self.kind == "surface"
                      else "Stored relative source values")
        if self.angular is not None and self.angular.lines:
            self.angular.legend(fontsize=7, loc="lower center")
            notes.append("Angles are measured from the emitting normal. Assign absolute radiant power on the source feature.")
        if len(mode_labels) > 1:
            notes.append("Line weights and density samples have different normalization conventions.")
        if len(selected) > 4:
            notes.append("Showing four selected records.")
        if self.axes.lines:
            self.axes.legend(fontsize=7)
        if self.kind == "surface" and not self.axes.has_data() and selected:
            notes.append("Inspect the interface law in Edit. Geometry and material properties determine its energy partition.")
        self.axes.set_visible(self.axes.has_data())
        self.info.setText("\n".join(dict.fromkeys(notes)))
        self.canvas.draw_idle()

    def _request_name(self, label, default=""):
        name, ok = QInputDialog.getText(self, label, "Name", text=default)
        if not ok:
            return ""
        name = name.strip()
        if name in profiles.user_profiles()[self.kind] or name in profiles.builtin_profiles(self.kind):
            QMessageBox.warning(self, label, "Choose a distinct property name.")
            return ""
        return name

    def new(self):
        if self.kind == "surface":
            reflectance, ok = QInputDialog.getDouble(self, "Opaque reflector", "Total reflectance", .9, 0, 1, 6)
            if not ok:
                return
            specularity, ok = QInputDialog.getDouble(self, "Opaque reflector", "Specular share of reflection", .5, 0, 1, 6)
            if not ok:
                return
            props = profiles.opaque_reflector(reflectance, specularity)
        else:
            wavelength, ok = QInputDialog.getDouble(self, "Line source", "Wavelength (nm)", 254, .001, 1e7, 6)
            if not ok:
                return
            props = {"angular": "Lambertian", "line_nm": str(wavelength), "spectrum": "1"}
        name = self._request_name("New optical property")
        if name:
            profiles.save_profile(self.kind, name, props)
            self.refresh()

    def duplicate(self):
        names = self.selected()
        if len(names) != 1:
            return
        record = self.records[names[0]]
        name = self._request_name("Duplicate optical property", names[0].split(" / ", 1)[1] + " (copy)")
        if name:
            profiles.save_profile(self.kind, name, record["properties"],
                                  provenance=record["provenance"], origin=record.get("origin"))
            self.refresh()

    def edit(self):
        names = self.selected()
        if len(names) != 1 or names[0].startswith("Built-in / "):
            self.info.setText("Select one editable property or duplicate a built-in.")
            return
        label = names[0]
        record = self.records[label]
        props = dict(record["properties"])
        keys = ("spectrum", "line_nm", "spectrum_mode", "angular") if self.kind == "source" else (
            ("specular", "diffuse", "absorption", "transmission") if props.get("finish") == "absolute" else
            ("specular", "diffuse", "absorption") if props.get("finish") == "coating" else ("R",))
        key, ok = QInputDialog.getItem(self, "Edit optical property", "Quantity", keys, 0, False)
        if not ok:
            return
        if key == "line_nm":
            wavelength, ok = QInputDialog.getDouble(self, "Line wavelength", "Wavelength (nm, zero clears line)",
                                                    float(props.get(key) or 0), 0, 1e7, 6)
            if not ok:
                return
            props[key] = str(wavelength) if wavelength else ""
        elif key in ("angular", "spectrum_mode"):
            options = (["Lambertian", "normal", "isotropic", "collimated"] if key == "angular"
                       else ["legacy", "lines", "density"])
            value, ok = QInputDialog.getItem(self, "Source definition", key.replace("_", " ").capitalize(),
                                             options, 0, False)
            if not ok:
                return
            props[key] = value
        else:
            editor = SpectralEditor(key.capitalize(), props.get(key) or "0", parent=self)
            if not editor.exec():
                return
            props[key] = editor.value()
        try:
            profiles.save_profile(self.kind, label.split(" / ", 1)[1], props, provenance="Edited in ElmerStudio",
                                  origin=record.get("origin"))
            self.refresh()
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save", str(exc))

    def organize(self):
        selected = self.selected()
        if len(selected) != 1 or selected[0].startswith("Built-in / "):
            self.info.setText("Select one editable entry to rename or group.")
            return
        record = self.records[selected[0]]
        old = selected[0].split(" / ", 1)[1]
        name, ok = QInputDialog.getText(self, "Organize property", "Name", text=old)
        if not ok:
            return
        catalog, ok = QInputDialog.getText(self, "Organize property", "Catalog", text=record.get("catalog", ""))
        if ok:
            try:
                profiles.organize_profile(self.kind, old, name.strip(), catalog)
                self.refresh()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot organize", str(exc))

    def delete(self):
        names = [name.split(" / ", 1)[1] for name in self.selected() if not name.startswith("Built-in / ")]
        if names and QMessageBox.question(self, "Delete optical properties",
                                          f"Remove {len(names)} properties from your library?") == QMessageBox.Yes:
            profiles.delete_profiles(self.kind, names)
            self.refresh()

    def export(self):
        names = self.selected()
        if not names:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export local optical properties", "", "Catalog (*.json)")
        if path:
            try:
                selected = {name.split(" / ", 1)[1]: self.records[name] for name in names}
                Path(path).write_text(json.dumps({"schema": 1, "kind": self.kind, "properties": selected},
                                                 indent=2, allow_nan=False), encoding="utf-8")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import local optical properties", "", "Catalog (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data.get("schema") != 1 or data.get("kind") != self.kind:
                raise ValueError("Select a compatible ElmerStudio property catalog.")
            names = set(profiles.user_profiles()[self.kind]) | set(profiles.builtin_profiles(self.kind))
            for original, record in data["properties"].items():
                name, i = original, 2
                while name in names:
                    name = f"{original} ({i})"
                    i += 1
                profiles.save_profile(self.kind, name, record["properties"],
                                      provenance=record.get("provenance", "Imported profile"), origin=record.get("origin"),
                                      catalog=record.get("catalog", ""))
                names.add(name)
        except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Import stopped", str(exc))
        self.refresh()

    def apply(self):
        names = self.selected()
        if len(names) != 1:
            self.info.setText("Select one property to apply.")
            return
        label = names[0]
        expected = "optics.finish" if self.kind == "surface" else "optics.surfsrc"
        node = self.target or self.window.tree.current()
        if node is None or node.kind not in (expected, "physics.optics"):
            self.info.setText("Select a compatible feature or Ray Optics in the model tree before opening the library.")
            return
        try:
            if node.kind == "physics.optics":
                node = self.window.create_node(expected, node)
            self.window.apply_optical_profile(node, label, self.records[label])
        except ValueError as exc:
            self.info.setText(str(exc))
            return
        self.dialog.accept()
