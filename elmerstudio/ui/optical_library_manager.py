"""Bulk, surface and source libraries in a single Studio dialog."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QAbstractItemView, QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from ..core import optical_profiles as profiles
from ..core.optical_library import parse_spectral
from ..core.optics import spectral
from ..core.property_repository import imported_names, imported_property
from .material_browser import MaterialBrowser
from .scientific_plot import scientific_axes
from .property_tree import PropertyEntry, PropertyTree, optical_group, property_import_button
from .surface_profile_editor import SurfaceProfileEditor
from .source_profile_editor import SourceProfileEditor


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
        from .process_response import CalibrationLibraryDialog

        responses = ResponseLibraryPanel(self)
        rs = tabs.addTab(responses, "Spectral Responses")
        survival = CalibrationLibraryDialog(self, embedded=True)
        tabs.addTab(survival, "Survival Models")
        chemistry = ResponseLibraryPanel(self, quantities=("quantum_yield", "absorption_share", "cross_section",
                                                          "molar_napierian", "molar_decadic"))
        photo = tabs.addTab(chemistry, "Photochemical")
        from .icons import icon
        tabs.tabBar().setUsesScrollButtons(True)
        for i, name in enumerate(("optical_medium", "optical_finish", "optical_surface_source", "spectral_response",
                                  "survival_response", "photochemical_response")):
            tabs.setTabIcon(i, icon(name))
        preferences = getattr(window, "qs", None)
        if preferences is not None:
            state = preferences.value("optical_library/geometry")
            if isinstance(state, QByteArray):
                self.restoreGeometry(state)
            self.finished.connect(lambda _: preferences.setValue("optical_library/geometry", self.saveGeometry()))
            for tree, scope in ((bulk.tree, "bulk"), (tabs.widget(1).list, "surface"), (tabs.widget(2).list, "source"),
                                (responses.list, "responses"), (survival.models, "survival"),
                                (chemistry.list, "photochemical")):
                tree.remember(preferences, scope)
            tabs.setCurrentIndex(min(tabs.count() - 1, max(0, preferences.value("optical_library/tab", 0, type=int))))
            tabs.currentChanged.connect(lambda index: preferences.setValue("optical_library/tab", index))
        if response_tab:
            tabs.setCurrentIndex(photo if response_tab == "Photochemical" else rs)
        elif target is not None:
            tabs.setCurrentIndex({"optics.finish": 1, "optics.surfsrc": 2}.get(target.kind, 0))


class ProfileLibrary(QWidget):
    def __init__(self, kind, window, dialog, target):
        super().__init__(dialog)
        self.kind, self.main_window, self.dialog, self.target = kind, window, dialog, target
        self._editor = None
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="Search properties")
        browse = QHBoxLayout()
        browse.addWidget(self.search, 1)
        browse.addWidget(property_import_button(self, (("Native properties (JSON)…", self.load),),
                                                diagnostics=self.open_catalog))
        layout.addLayout(browse)
        body = QSplitter(Qt.Horizontal)
        layout.addWidget(body, 1)
        self.list = PropertyTree()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        body.addWidget(self.list)
        figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.axes = figure.add_subplot(121 if kind == "source" else 111)
        self.angular = figure.add_subplot(122, projection="polar") if kind == "source" else None
        self.angular_view = QComboBox()
        if kind == "source":
            for label, mode in (("Polar emission", "polar"), ("Cartesian emission", "rectilinear")):
                self.angular_view.addItem(label, mode)
            browse.insertWidget(1, self.angular_view)
            self.angular_view.currentIndexChanged.connect(self.change_angular_view)
            self.canvas.mpl_connect("resize_event", self.reflow)
        self.log_scale = QCheckBox("Log spectrum")
        if kind == "source":
            browse.insertWidget(1, self.log_scale)
            self.log_scale.toggled.connect(self.plot)
        body.addWidget(self.canvas)
        body.setStretchFactor(1, 2)
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        details = QScrollArea()
        details.setWidgetResizable(True)
        details.setWidget(self.info)
        details.setFrameShape(QScrollArea.NoFrame)
        details.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        details.setFixedHeight(4 * self.fontMetrics().lineSpacing())
        layout.addWidget(details)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, method in (("New…", self.new), ("Edit…", self.edit), ("Duplicate…", self.duplicate),
                              ("Organize…", self.organize), ("Delete…", self.delete), ("Export selected…", self.export),
                              ("Apply to feature", self.apply)):
            button = QPushButton(title)
            button.clicked.connect(method)
            actions.addWidget(button)
        self.search.textChanged.connect(self.list.filter)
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
            browser = TraceProBrowser(catalog, self, kind=self.kind, diagnostics=True)
            browser.exec()
            self.refresh()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.info.setText(str(exc))

    def refresh(self, *, select=None):
        self.records = {f"Built-in / {name}": {"properties": props, "provenance": "Synthetic built-in"}
                        for name, props in profiles.builtin_profiles(self.kind).items()}
        for name, record in profiles.user_profiles()[self.kind].items():
            self.records[f"User / {name}"] = record
        self.imported = {f"Imported / {name}": (name, catalog) for name, catalog in imported_names(self.kind)}
        entries = []
        for label, record in self.records.items():
            name = label.split(" / ", 1)[1]
            catalog = (record.get("catalog") or "").removeprefix("TracePro / ")
            group = optical_group(self.kind, name, catalog, record["properties"])
            entries.append(PropertyEntry(label, name, (group, catalog) if catalog else (group,)))
        for label, (name, catalog) in self.imported.items():
            catalog = catalog.removeprefix("TracePro / ")
            display = name.removeprefix(catalog + " / ")
            entries.append(PropertyEntry(label, display, (optical_group(self.kind, name, catalog), catalog)))
        if select:
            self.search.clear()
        self.list.rebuild(entries, self.search.text(), select=select)

    def selected(self):
        return [item.data(0, Qt.UserRole) for item in self.list.selectedItems()]

    def profile_record(self, label):
        return self.records.get(label) or imported_property(self.kind, self.imported[label][0])

    def change_angular_view(self):
        figure = self.axes.figure
        figure.delaxes(self.angular)
        self.angular = figure.add_subplot(122, projection=self.angular_view.currentData())
        self.plot()

    def reflow(self, event=None):
        if self.angular is None:
            return
        figure = self.axes.figure
        if self.angular.get_visible() and self.axes.get_visible():
            grid = figure.add_gridspec(1, 2) if self.canvas.width() >= 530 else figure.add_gridspec(2, 1)
            self.axes.set_subplotspec(grid[0])
            self.angular.set_subplotspec(grid[1])
        else:
            slot = figure.add_gridspec(1, 1)[0]
            self.axes.set_subplotspec(slot)
            self.angular.set_subplotspec(slot)
        self.canvas.draw_idle()

    def plot(self):
        self.axes.clear()
        polar = self.angular is not None and self.angular.name == "polar"
        if self.angular is not None:
            self.angular.clear()
            self.angular.set_ylim(0, 1.05)
            if polar:
                self.angular.set_theta_zero_location("N")
                self.angular.set_thetamin(-90)
                self.angular.set_thetamax(90)
                self.angular.set_xticks(np.deg2rad([-90, -45, 0, 45, 90]))
                self.angular.set_yticks([.5, 1.])
                self.angular.set_title("Emission about the normal", fontsize=10, pad=12)
            else:
                self.angular.set(xlabel="Angle from normal (°)", ylabel="Relative intensity (1)", xlim=(-90, 90))
            scientific_axes(self.angular, ticks=4)
        notes = []
        mode_labels = set()
        selected = self.selected()
        partition = False
        for name in selected[:4]:
            record = self.profile_record(name)
            if not record:
                continue
            data = record["properties"]
            keys = (("spectrum",) if self.kind == "source" else
                    ("specular", "diffuse", "absorption", "transmission") if data.get("finish") in ("coating", "absolute")
                    else ("R",) if data.get("finish") in ("mirror", "diffuse") else ())
            curve_names = {"specular": "Specular", "diffuse": "Diffuse", "absorption": "Absorbed",
                           "transmission": "Transmitted", "R": "Reflectance"}
            if self.kind == "surface" and len(selected) == 1:
                partition = self._partition(data, keys, curve_names)
            for key in () if partition else keys:
                try:
                    raw = parse_spectral(data.get(key) or "0")
                    label = self.list.entries[name].name
                    if self.kind == "surface":
                        label = curve_names[key] if len(selected) == 1 else f"{label} · {curve_names[key]}"
                    if self.kind == "source" and data.get("line_nm"):
                        self.axes.stem([float(data["line_nm"])], [1], label=label)
                        mode_labels.add("Relative line weight (1)")
                        notes.append(f"{float(data['line_nm']):g} nm · exact monochromatic line")
                    elif isinstance(raw, list):
                        x, y = np.asarray(raw, float).T
                        if self.kind == "source" and data.get("spectrum_mode") == "lines":
                            self.axes.stem(x, y, label=label)
                            mode_labels.add("Relative line weight (1)")
                        else:
                            self.axes.plot(x, y, label=label)
                            mode_labels.add("Relative density\n(arb.)" if data.get("spectrum_mode") == "density"
                                             else "Relative response (1)")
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
                    half_angle = np.deg2rad(float(data.get("cone_deg", 90)))
                    theta = np.linspace(-half_angle, half_angle, 121)
                    intensity = np.cos(theta) if model == "Lambertian" else np.ones_like(theta)
                    self.angular.plot(theta if polar else np.rad2deg(theta), intensity, label=model)
                elif model == "normal":
                    self.angular.plot([0, 0], [0, 1], label="Normal ray")
                else:
                    notes.append("Collimated direction is set on the emitting geometry.")
        if not partition:
            self.axes.set(xlabel="Vacuum wavelength (nm)", ylabel="Incident power fraction" if self.kind == "surface"
                          else next(iter(mode_labels)) if len(mode_labels) == 1 else "Relative spectral ordinate")
            if self.kind == "source" and self.log_scale.isChecked() and self.axes.dataLim.ymax > 0:
                self.axes.set_yscale("log", nonpositive="mask")
            scientific_axes(self.axes, ticks=5)
        if self.angular is not None:
            self.angular.set_visible(bool(self.angular.lines))
            if self.angular.lines:
                models = list(dict.fromkeys(line.get_label() for line in self.angular.lines))
                notes.append(f"Peak-normalized angular intensity · {', '.join(models)}. "
                             "Assign radiant power on the source feature.")
        if len(mode_labels) > 1:
            notes.append("Line weights and density samples have different normalization conventions.")
        if len(selected) > 4:
            notes.append("Showing four selected records.")
        if not partition and self.axes.has_data() and (len(selected) > 1 or self.kind == "surface"):
            self.axes.legend(fontsize=8, loc="best")
        if self.kind == "surface" and not self.axes.has_data() and selected:
            notes.append("Inspect the interface law in Edit. Geometry and material properties determine its energy partition.")
        self.axes.set_visible(self.axes.has_data())
        self.info.setText("\n".join(dict.fromkeys(notes)) if selected else "Select a property to inspect it.")
        if self.angular is not None:
            self.reflow()
        self.canvas.draw_idle()

    def _partition(self, data, keys, labels):
        finish = data.get("finish")
        if finish == "absorber":
            fractions = {"Absorbed": 1.}
        elif finish in ("absolute", "coating"):
            try:
                fractions = {labels[key]: float(data.get(key) or 0) for key in keys
                             if key != "transmission" or finish == "absolute"}
            except (ValueError, TypeError):
                return False
            remaining = 1 - sum(fractions.values())
            if finish == "coating":
                fractions["Interface law"] = remaining
            if not np.isclose(sum(fractions.values()), 1, atol=1e-10, rtol=0):
                return False
        else:
            return False
        if any(not 0 <= fraction <= 1 + 1e-10 for fraction in fractions.values()):
            return False
        self.axes.barh(list(fractions), list(fractions.values()), color="tab:blue", height=.45)
        self.axes.bar_label(self.axes.containers[0], labels=[f"{v:.2%}" for v in fractions.values()], padding=4)
        self.axes.set(xlabel="Fraction of incident power", xlim=(0, 1.18))
        self.axes.set_xticks([0, .25, .5, .75, 1.])
        self.axes.invert_yaxis()
        return True

    def new(self):
        self._open_editor()

    def duplicate(self):
        selected = self.selected()
        if len(selected) == 1:
            self._open_editor(selected[0], copy=True)

    def edit(self):
        selected = self.selected()
        if len(selected) != 1:
            self.info.setText("Select one property to edit.")
            return
        self._open_editor(selected[0], copy=not selected[0].startswith("User / "))

    def _open_editor(self, label=None, *, copy=False):
        if self._editor is not None:
            self._editor.raise_()
            return

        record = self.profile_record(label) if label else {}
        if record is None:
            self.info.setText("This property is no longer available.")
            return
        name = self.list.entries[label].name if copy else label.split(" / ", 1)[1] if label else ""
        editable = bool(label and not copy)
        if self.kind == "source":
            defaults = {"angular": "Lambertian", "line_nm": "254", "spectrum": "1"}
            editor_type = SourceProfileEditor
        else:
            defaults = profiles.opaque_reflector(.9, .5)
            editor_type = SurfaceProfileEditor
        editor = editor_type(record.get("properties", defaults), self)
        self._editor = editor
        editor.setAttribute(Qt.WA_DeleteOnClose)
        editor.finished.connect(self._editor_closed)
        editor.setWindowTitle(("Edit" if editable else "Edit a copy of" if copy else "New")
                              + f" optical {self.kind}")
        name_field = QLineEdit(f"{name} (copy)" if copy else name)
        name_field.setObjectName("profileName")
        name_field.setReadOnly(editable)
        form = QFormLayout()
        form.addRow("Property name", name_field)
        editor.layout().insertLayout(0, form)
        editor.buttons.button(QDialogButtonBox.Ok).setText("Save" if editable else "Save as new")
        editor.buttons.accepted.disconnect()

        def save():
            new_name = name_field.text().strip()
            try:
                if not new_name:
                    raise ValueError("Enter a property name.")
                if not editable:
                    occupied = {name.casefold() for name in (*profiles.user_profiles()[self.kind],
                                                              *profiles.builtin_profiles(self.kind))}
                    occupied.update(name.casefold() for name, _ in self.imported.values())
                    if new_name.casefold() in occupied:
                        raise ValueError("Choose a distinct property name.")
                properties = editor.properties()
                provenance = record.get("provenance") or "User-defined in ElmerStudio"
                origin = dict(record.get("origin") or {})
                if copy:
                    origin["copied_from_name"] = label.split(" / ", 1)[1]
                    if record.get("property_id"):
                        origin["copied_from_property_id"] = record["property_id"]
                    provenance = f"User copy. Parent provenance: {provenance}"
                if record and properties != record["properties"]:
                    origin["user_edited"] = True
                profiles.save_profile(self.kind, new_name, properties, provenance=provenance,
                                      origin=origin or None, catalog=record.get("catalog", ""))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                editor.status.setText(str(exc))
                return
            self.refresh(select=f"User / {new_name}")
            editor.accept()

        editor.buttons.accepted.connect(save)
        editor.open()

    def _editor_closed(self):
        self._editor = None

    def organize(self):
        selected = self.selected()
        if len(selected) != 1 or not selected[0].startswith("User / "):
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
                self.refresh(select=f"User / {name.strip()}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot organize", str(exc))

    def delete(self):
        names = [name.split(" / ", 1)[1] for name in self.selected() if name.startswith("User / ")]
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
                selected = {name.split(" / ", 1)[1]: self.profile_record(name) for name in names}
                Path(path).write_text(json.dumps({"schema": 1, "kind": self.kind, "properties": selected},
                                                 indent=2, allow_nan=False), encoding="utf-8")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))

    def load(self):
        from .import_review import import_native_properties

        if names := import_native_properties(self, self.kind):
            self.refresh(select=f"User / {names[0]}")

    def apply(self):
        names = self.selected()
        if len(names) != 1:
            self.info.setText("Select one property to apply.")
            return
        label = names[0]
        expected = "optics.finish" if self.kind == "surface" else "optics.surfsrc"
        node = self.target or self.main_window.tree.current()
        if node is None or node.kind not in (expected, "physics.optics"):
            self.info.setText("Select a compatible feature or Ray Optics in the model tree before opening the library.")
            return
        try:
            if node.kind == "physics.optics":
                node = self.main_window.create_node(expected, node)
            self.main_window.apply_optical_profile(node, self.list.entries[label].name, self.profile_record(label))
        except ValueError as exc:
            self.info.setText(str(exc))
            return
        self.dialog.accept()
