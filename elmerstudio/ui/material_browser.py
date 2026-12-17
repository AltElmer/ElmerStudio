"""Add Material window: browse the material library and add materials to the component."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core.materials import MATPROPS, library_categories, library_entry
from . import icons
from .settings import pretty_unit


class MaterialBrowser(QWidget):
    addRequested = Signal(str)
    applyOpticalRequested = Signal(str)
    opticalCatalogChanged = Signal()

    def __init__(self, parent=None, *, medium=False, optical_only=False):
        super().__init__(parent)
        self.optical_only = optical_only
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.textChanged.connect(self._filter)
        v.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(16, 16))
        self.refresh()
        self.tree.currentItemChanged.connect(self._show)
        self.tree.itemDoubleClicked.connect(lambda it, c: it.data(0, Qt.UserRole) and self.addRequested.emit(it.data(0, Qt.UserRole)))
        v.addWidget(self.tree, 3)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        v.addWidget(self.note)
        self.props = QTableWidget(0, 3)
        self.props.setHorizontalHeaderLabels(["Property", "Value", "Unit"])
        self.props.verticalHeader().setVisible(False)
        self.props.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        v.addWidget(self.props, 2)
        row = QHBoxLayout()
        for caption, callback in (("Import TracePro…", self._import_database), ("Import Management…", self._browse_catalog), ("Water transmittance…", self._water),
                                  ("Compare…", self._compare)):
            button = QPushButton(caption)
            button.clicked.connect(callback)
            row.addWidget(button)
        v.addLayout(row)
        row = QHBoxLayout()
        apply = QPushButton("Use in Optical Medium" if medium else "Apply Optical Data")
        apply.setToolTip("Copy an optical snapshot to the selected medium." if medium else
                         "Copy optical data to the material selected in the model tree.")
        apply.clicked.connect(self._apply_optical)
        row.addWidget(apply)
        manage = QPushButton("Manage")
        menu = QMenu(manage)
        for title, action in (("New…", lambda: self._edit_material()), ("Edit…", lambda: self._edit_material("edit")),
                              ("Duplicate…", lambda: self._edit_material("copy")), ("Rename…", self._rename),
                              ("Delete…", self._delete), ("Export selected…", self._export),
                              ("Export catalog…", lambda: self._export(catalog=True)), ("Import native…", self._import_native),
                              ("Interpolate Water-UV…", self._interpolate_water)):
            menu.addAction(title, action)
        manage.setMenu(menu)
        row.addWidget(manage)
        b = QPushButton(icons.icon("add"), "Add to Component")
        b.clicked.connect(self._add)
        row.addWidget(b)
        v.addLayout(row)

    def refresh(self):
        self.tree.clear()
        optical_names = None
        if self.optical_only:
            from ..core.optical_library import builtin_names, user_library
            from ..core.property_repository import imported_names
            optical_names = {*builtin_names(), *user_library(), *(n for n, _ in imported_names("bulk"))}
        for cat, names in library_categories(imported_optics=self.optical_only).items():
            ci = QTreeWidgetItem([cat])
            ci.setIcon(0, icons.icon("materials"))
            for n in names:
                if optical_names is not None and n not in optical_names:
                    continue
                it = QTreeWidgetItem([n])
                it.setIcon(0, icons.icon("material"))
                it.setData(0, Qt.UserRole, n)
                ci.addChild(it)
            if ci.childCount():
                self.tree.addTopLevelItem(ci)
        self.tree.expandAll()
        self._filter(self.search.text())

    def _browse_catalog(self):
        import sqlite3

        from ..core.optical_catalog import NativeCatalog
        from .tracepro_browser import TraceProBrowser
        catalog = NativeCatalog()
        if not catalog.path.exists():
            QMessageBox.information(self, "Local optical catalog", "Save records through Import TracePro first.")
            return
        try:
            TraceProBrowser(catalog, self, diagnostics=True).exec()
            self.refresh()
            self.opticalCatalogChanged.emit()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot open optical catalog", str(exc))

    def _import_database(self):
        import sqlite3

        from ..core.tracepro_import import open_database
        from .tracepro_browser import TraceProBrowser
        path, _ = QFileDialog.getOpenFileName(self, "Import TracePro catalog", "", "TracePro database (*.db)")
        if not path:
            return
        try:
            with open_database(path) as catalog:
                TraceProBrowser(catalog, self, diagnostics=True).exec()
                self.opticalCatalogChanged.emit()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Cannot open catalog", str(exc))
        self.refresh()

    def _water(self):
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        import numpy as np
        from ..core.optical_library import parse_spectral, save_user_material, water_uvt

        dialog = QDialog(self)
        dialog.setWindowTitle("Water internal transmittance")
        form = QFormLayout(dialog)
        fields = []
        for label, default, maximum in (("Internal transmittance (%)", 90., 100.), ("Wavelength (nm)", 254., 1.e7),
                                         ("Optical path length (mm)", 10., 1.e7)):
            field = QDoubleSpinBox()
            field.setDecimals(6)
            field.setRange(.000001, maximum)
            field.setValue(default)
            form.addRow(label, field)
            fields.append(field)
        name = QLineEdit()
        form.addRow("Library name", name)
        preview = QLabel()
        preview.setWordWrap(True)
        form.addRow(preview)
        figure = Figure(figsize=(4.4, 2.4), layout="constrained")
        canvas = FigureCanvasQTAgg(figure)
        axis = figure.add_subplot()
        form.addRow(canvas)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        def refresh():
            percent, wavelength, length = [field.value() for field in fields]
            axis.clear()
            try:
                values = water_uvt(percent, wavelength, length)
                index = float(parse_spectral(values["n"])["formula"])
                absorption = float(parse_spectral(values["absorption"])["formula"])
                preview.setText(f"Absorption {absorption:.6g} m⁻¹ · refractive index {index:.6g}\n"
                                f"Valid at {wavelength:g} nm only. Internal transmittance excludes interface losses.")
                paths = np.linspace(0, 2*length, 128)
                axis.plot(paths, 100*np.exp(-absorption*paths/1000))
                axis.scatter([length], [percent], s=18)
                axis.set(xlabel="Optical path (mm)", ylabel="Internal transmittance (%)", ylim=(0, 105))
                buttons.button(QDialogButtonBox.Save).setEnabled(bool(name.text().strip()))
            except ValueError as exc:
                preview.setText(str(exc))
                buttons.button(QDialogButtonBox.Save).setEnabled(False)
            axis.set_visible(axis.has_data())
            canvas.draw_idle()

        for field in fields:
            field.valueChanged.connect(refresh)
        name.textChanged.connect(refresh)
        refresh()
        if dialog.exec():
            try:
                save_user_material(name.text().strip(), water_uvt(*(field.value() for field in fields)))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot save water material", str(exc))
            self.refresh()

    def _interpolate_water(self):
        from PySide6.QtWidgets import QInputDialog
        from ..core.optical_library import interpolate_water, save_user_material, user_library, water_uv_origin
        from ..core.property_repository import imported_names

        names = [name for name, record in user_library().items()
                 if water_uv_origin(record.get("optical_origin", {}))]
        names = list(dict.fromkeys(names + [name for name, catalog in imported_names("bulk")
                                           if catalog == "TracePro / Water-UV"]))
        if len(names) < 2:
            QMessageBox.information(self, "Interpolate Water-UV", "Import two bracketing Water-UV spectra first.")
            return
        first, ok = QInputDialog.getItem(self, "Interpolate Water-UV", "First spectrum", names, 0, False)
        if not ok:
            return
        second, ok = QInputDialog.getItem(self, "Interpolate Water-UV", "Second spectrum", names, 1, False)
        if not ok:
            return
        value, ok = QInputDialog.getDouble(self, "Interpolate Water-UV", "Target UVT254 through 10 mm (%)",
                                           90, .0001, 100, 4)
        if not ok:
            return
        name, ok = QInputDialog.getText(self, "Save engineered water model", "New property name",
                                       text=f"Derived UVT{value:g}")
        if ok:
            try:
                if name.strip() in user_library():
                    raise ValueError("Use a distinct name for the derived property.")
                save_user_material(name, interpolate_water(first, second, value))
                self.refresh()
            except (OSError, TypeError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot derive water model", str(exc))

    def _selected_name(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item else None

    def _edit_material(self, mode="new"):
        from ..core.optical_library import lookup, user_library
        from .optical_material_editor import OpticalMaterialEditor

        name = self._selected_name() if mode != "new" else ""
        if mode == "edit" and name not in user_library():
            QMessageBox.information(self, "Editable copy", "Duplicate a built-in or imported property to edit it.")
            return
        values = lookup(name) if name else None
        if mode != "new" and values is None:
            return
        if OpticalMaterialEditor(name, values, editing=mode == "edit", parent=self).exec():
            self.refresh()

    def _rename(self):
        from PySide6.QtWidgets import QInputDialog
        from ..core.optical_library import rename_user_material, user_library

        name = self._selected_name()
        if name in user_library():
            value, ok = QInputDialog.getText(self, "Rename optical material", "New name", text=name)
            if ok:
                try:
                    rename_user_material(name, value)
                    self.refresh()
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Cannot rename", str(exc))

    def _delete(self):
        from ..core.optical_library import delete_user_material, user_library

        name = self._selected_name()
        if name in user_library() and QMessageBox.question(self, "Delete library property",
                                                           f"Delete {name} from the user library?") == QMessageBox.Yes:
            try:
                delete_user_material(name)
                self.refresh()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot delete", str(exc))

    def _export(self, _checked=False, *, catalog=False):
        import json
        from pathlib import Path
        from ..core.optical_library import lookup

        item = self.tree.currentItem()
        if item is None:
            return
        if catalog:
            group = item.parent() or item
            names = [group.child(i).data(0, Qt.UserRole) for i in range(group.childCount())]
        else:
            names = [self._selected_name()]
        entries = {name: lookup(name) for name in names if name and lookup(name)}
        if not entries:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export optical properties", "", "Optical catalog (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps({"schema": 1, "kind": "bulk", "properties": entries}, indent=2),
                                      encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))

    def _import_native(self):
        import json
        from pathlib import Path
        from ..core.optical_library import OPTICAL_KEYS, builtin_names, save_user_material, user_library

        path, _ = QFileDialog.getOpenFileName(self, "Import optical properties", "", "Optical catalog (*.json)")
        if not path:
            return
        names = {k.casefold() for k in (*builtin_names(), *user_library())}
        imported, skipped = 0, []
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data.get("schema") != 1 or data.get("kind") != "bulk" or not isinstance(data.get("properties"), dict):
                raise ValueError("Expected a version 1 ElmerStudio bulk optical catalog.")
            for original, entry in data["properties"].items():
                name, version = original, 2
                while name.casefold() in names:
                    name = f"{original} ({version})"
                    version += 1
                try:
                    if not isinstance(entry, dict) or not all(k in entry for k in OPTICAL_KEYS):
                        raise ValueError("Native records need explicit index, absorption, scattering and anisotropy.")
                    save_user_material(name, entry)
                    names.add(name.casefold())
                    imported += 1
                except (ValueError, TypeError, KeyError) as exc:
                    skipped.append(f"{original}: {exc}")
        except (OSError, TypeError, ValueError, AttributeError) as exc:
            QMessageBox.warning(self, "Cannot import optical catalog", str(exc))
        else:
            QMessageBox.information(self, "Import complete", f"Imported {imported}, skipped {len(skipped)}.\n"
                                    + "\n".join(skipped[:12]))
        self.refresh()

    def _compare(self):
        from ..core.optical_library import lookup
        from .optical_comparison import OpticalComparison

        item = self.tree.currentItem()
        name = item.data(0, Qt.UserRole) if item else None
        if not name or lookup(name) is None:
            QMessageBox.information(self, "Compare optical materials", "Select a material with optical properties.")
            return
        OpticalComparison(name, self).exec()

    def _apply_optical(self):
        item = self.tree.currentItem()
        name = item.data(0, Qt.UserRole) if item else None
        if name:
            self.applyOpticalRequested.emit(name)

    def _filter(self, text):
        t = text.lower()
        for i in range(self.tree.topLevelItemCount()):
            ci = self.tree.topLevelItem(i)
            vis = False
            for j in range(ci.childCount()):
                it = ci.child(j)
                h = bool(t) and t not in it.text(0).lower()
                it.setHidden(h)
                vis |= not h
            ci.setHidden(not vis)

    def _show(self, cur, prev):
        name = cur.data(0, Qt.UserRole) if cur else None
        self.props.setRowCount(0)
        if not name:
            self.note.setText("")
            return
        cat, vals, _rgb, note = library_entry(name)
        self.note.setText(f"{name} · {note}")
        for k, v in vals.items():
            r = self.props.rowCount()
            self.props.insertRow(r)
            label, _sym, unit, _kw, _g = MATPROPS[k]
            self.props.setItem(r, 0, QTableWidgetItem(label))
            self.props.setItem(r, 1, QTableWidgetItem(v))
            self.props.setItem(r, 2, QTableWidgetItem(pretty_unit(unit)))
        from ..core.optical_library import index_at, lookup, parse_spectral, user_library
        optical = lookup(name) or user_library().get(name)
        if optical:
            raw = parse_spectral(optical.get("n", "1"))
            valid = raw.get("range_nm") if isinstance(raw, dict) else (
                [raw[0][0], raw[-1][0]] if isinstance(raw, list) else None)
            wavelengths = (486.1, 589.3, 656.3) if valid is None else tuple(dict.fromkeys(
                [wl for wl in (486.1, 589.3, 656.3) if valid[0] <= wl <= valid[1]] or valid))
            rows = [(f"Refractive index n at {wl:g} nm", "Unavailable" if v is None else f"{v:.5f}", "1")
                    for wl, v in zip(wavelengths, index_at(optical, wavelengths))]
            if isinstance(raw, dict):
                rows.append(("Index validity range", "–".join(f"{x:g}" for x in raw["range_nm"]), "nm"))
            elif isinstance(raw, list):
                rows.append(("Index table range", f"{raw[0][0]:g}–{raw[-1][0]:g}", "nm"))
            for key, label, unit in (("absorption", "Absorption coefficient", "1/m"),
                                      ("scattering", "Scattering coefficient", "1/m"), ("g", "Anisotropy", "1")):
                prop = parse_spectral(optical.get(key, "0"))
                if isinstance(prop, list):
                    value = f"{len(prop)} samples · {prop[0][0]:g}–{prop[-1][0]:g} nm"
                elif isinstance(prop, dict):
                    lo, hi = prop["range_nm"]
                    value = f"{prop['formula']} · {lo:g} nm" if lo == hi else f"Formula · {lo:g}–{hi:g} nm"
                else:
                    value = str(prop)
                rows.append((label, value, unit))
            for label, value, unit in rows:
                r = self.props.rowCount()
                self.props.insertRow(r)
                self.props.setItem(r, 0, QTableWidgetItem(label))
                self.props.setItem(r, 1, QTableWidgetItem(value))
                self.props.setItem(r, 2, QTableWidgetItem(unit))
            self.note.setText(self.note.text() + f"\nOptical data · {optical.get('provenance', '')}")

    def _add(self):
        it = self.tree.currentItem()
        name = it.data(0, Qt.UserRole) if it else None
        if name:
            self.addRequested.emit(name)
