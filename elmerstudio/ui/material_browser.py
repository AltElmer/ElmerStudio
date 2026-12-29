"""Add Material window: browse the built-in and user material libraries and add materials to the component."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMenu, QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core.materials import (MATPROPS, all_materials, delete_user_material, export_user_materials,
                              import_user_materials, library_categories, library_entry, load_user_materials,
                              save_user_material)
from . import icons
from .settings import pretty_unit
from .property_tree import PropertyEntry, PropertyTree, optical_group, property_import_button


class MaterialEditorDialog(QDialog):
    """Create or edit a material entry in the persistent user library."""

    def __init__(self, parent=None, *, name: str = "", category: str = "User",
                 values: dict[str, str] | None = None, note: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Edit Material" if name else "New User Material")
        self.resize(520, 480)
        v = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_name = QLineEdit(name)
        self.ed_name.setPlaceholderText("e.g. Custom Alloy")
        self.ed_cat = QLineEdit(category or "User")
        self.ed_cat.setPlaceholderText("User")
        self.ed_note = QLineEdit(note)
        self.ed_note.setPlaceholderText("Optional description or source reference")
        form.addRow("Name:", self.ed_name)
        form.addRow("Category:", self.ed_cat)
        form.addRow("Note:", self.ed_note)
        v.addLayout(form)

        self.tbl = QTableWidget(len(MATPROPS), 3)
        self.tbl.setHorizontalHeaderLabels(["Property", "Value", "Unit"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        vals = values or {}
        self._keys = list(MATPROPS.keys())
        for r, k in enumerate(self._keys):
            label, _sym, unit, _kw, _g = MATPROPS[k]
            it_label = QTableWidgetItem(label)
            it_label.setFlags(it_label.flags() & ~Qt.ItemIsEditable)
            it_val = QTableWidgetItem(str(vals.get(k, "")))
            it_unit = QTableWidgetItem(pretty_unit(unit))
            it_unit.setFlags(it_unit.flags() & ~Qt.ItemIsEditable)
            self.tbl.setItem(r, 0, it_label)
            self.tbl.setItem(r, 1, it_val)
            self.tbl.setItem(r, 2, it_unit)
        v.addWidget(self.tbl, 1)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _accept(self):
        if not self.ed_name.text().strip():
            QMessageBox.warning(self, "Material", "Enter a material name.")
            return
        self.accept()

    def result_data(self) -> tuple[str, str, dict[str, str], str]:
        vals: dict[str, str] = {}
        for r, k in enumerate(self._keys):
            it = self.tbl.item(r, 1)
            txt = it.text().strip() if it else ""
            if txt:
                vals[k] = txt
        return (self.ed_name.text().strip(), self.ed_cat.text().strip() or "User", vals, self.ed_note.text().strip())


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
        self.tree = PropertyTree() if optical_only else QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.currentItemChanged.connect(self._show)
        self.tree.itemDoubleClicked.connect(lambda it, c: it.data(0, Qt.UserRole) and self.addRequested.emit(it.data(0, Qt.UserRole)))
        if optical_only:
            body = QSplitter()
            v.addWidget(body, 1)
            body.addWidget(self.tree)
            details = QWidget()
            body.addWidget(details)
            body.setStretchFactor(1, 2)
            detail_layout = QVBoxLayout(details)
            detail_layout.setContentsMargins(4, 0, 0, 0)
        else:
            v.addWidget(self.tree, 3)
            detail_layout = v
        self.note = QLabel("Select an optical material to inspect its properties." if optical_only else "")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        detail_layout.addWidget(self.note)
        self.props = QTableWidget(0, 3)
        self.props.setHorizontalHeaderLabels(["Property", "Value", "Unit"])
        self.props.verticalHeader().setVisible(False)
        self.props.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        detail_layout.addWidget(self.props, 2)
        self.props.setHidden(optical_only)
        if not optical_only:            # the engineering materials of the user library
            user_row = QHBoxLayout()
            self.btn_new = QPushButton("New...")
            self.btn_new.setToolTip("Create a new material in your persistent user library")
            self.btn_new.clicked.connect(self._new_material)
            self.btn_edit = QPushButton("Edit...")
            self.btn_edit.setToolTip("Edit the selected material (or save a customized copy into your user library)")
            self.btn_edit.clicked.connect(self._edit_material)
            self.btn_del = QPushButton("Delete")
            self.btn_del.setToolTip("Remove the selected user-defined material from your user library")
            self.btn_del.clicked.connect(self._delete_material)
            self.btn_del.setEnabled(False)
            self.btn_import = QPushButton("Import...")
            self.btn_import.setToolTip("Import materials from a JSON file into your user library")
            self.btn_import.clicked.connect(self._import_materials)
            self.btn_export = QPushButton("Export...")
            self.btn_export.setToolTip("Export your user materials to a JSON file")
            self.btn_export.clicked.connect(self._export_materials)
            for btn in (self.btn_new, self.btn_edit, self.btn_del, self.btn_import, self.btn_export):
                user_row.addWidget(btn)
            v.addLayout(user_row)
        row = QHBoxLayout()
        row.addWidget(property_import_button(self, (("TracePro database…", self._import_database),
                                                     ("Native bulk properties (JSON)…", self._import_native)),
                                             diagnostics=self._browse_catalog))
        for caption, callback in (("Compare…", self._compare),):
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
        for title, action in (("New…", lambda: self._edit_optical()), ("Edit…", lambda: self._edit_optical("edit")),
                              ("Duplicate…", lambda: self._edit_optical("copy")), ("Rename…", self._rename_optical),
                              ("Delete…", self._delete_optical), ("Export selected…", self._export_optical),
                              ("Export catalog…", lambda: self._export_optical(catalog=True)),
                              ("Define from Optical Measurements…", self._define_medium),
                              ("Interpolate Material Family…", self._interpolate_family),
                              ("Interpolate by Reference Transmittance (Water-UV)…", self._interpolate_water)):
            menu.addAction(title, action)
        manage.setMenu(menu)
        row.addWidget(manage)
        b = QPushButton(icons.icon("add"), "Add to Component")
        b.clicked.connect(self._add)
        row.addWidget(b)
        v.addLayout(row)

        self._materials: dict = {}
        self._user_names: set[str] = set()
        self.reload()

    def reload(self, select_name: str | None = None):
        """Reload built-in and user materials from disk."""
        cur = select_name or self._selected_name()
        if self.optical_only:
            from ..core.optical_library import builtin_names, user_library
            from ..core.property_repository import imported_names

            entries = {}
            for name, catalog in imported_names("bulk"):
                catalog = catalog.removeprefix("TracePro / ")
                entries[name] = PropertyEntry(name, name.removeprefix(catalog + " / "),
                                              (optical_group("bulk", name, catalog), catalog))
            for name in builtin_names():
                entries[name] = PropertyEntry(name, name, (optical_group("bulk", name),))
            for name, record in user_library().items():
                catalog = (record.get("catalog") or "").removeprefix("TracePro / ")
                if catalog == "User Optical Library":
                    catalog = ""
                group = optical_group("bulk", name, catalog)
                entries[name] = PropertyEntry(name, name, (group, catalog) if catalog else (group,))
            self.tree.rebuild(entries.values(), self.search.text(), select=select_name)
            return
        self._materials = all_materials()
        self._user_names = set(load_user_materials().keys())
        self.tree.clear()
        select_item = None
        for cat, names in library_categories().items():
            ci = QTreeWidgetItem([cat])
            ci.setIcon(0, icons.icon("materials"))
            for n in names:
                label = f"{n} (User)" if n in self._user_names and cat != "User" else n
                it = QTreeWidgetItem([label])
                it.setIcon(0, icons.icon("material"))
                it.setData(0, Qt.UserRole, n)
                ci.addChild(it)
                if n == cur:
                    select_item = it
            if ci.childCount():
                self.tree.addTopLevelItem(ci)
        self.tree.expandAll()
        if self.search.text():
            self._filter(self.search.text())
        if select_item is not None:
            self.tree.setCurrentItem(select_item)
        else:
            self._show(self.tree.currentItem(), None)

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
            self.reload()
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
        self.reload()

    def _define_medium(self):
        from .optical_medium_editor import OpticalMediumEditor

        editor = OpticalMediumEditor(self)
        if editor.exec():
            self.reload()
            if self.optical_only:
                self.search.clear()
                self.tree.select_key(editor.name.text().strip())

    def _interpolate_family(self):
        from ..core.optical_library import builtin_names, user_library
        from ..core.property_repository import imported_names
        from .optical_medium_editor import interpolate_family

        names = sorted({*builtin_names(), *user_library(), *(n for n, _ in imported_names("bulk"))}, key=str.casefold)
        if name := interpolate_family(self, names):
            self.reload()
            if self.optical_only:
                self.search.clear()
                self.tree.select_key(name)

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
                self.reload()
            except (OSError, TypeError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot derive water model", str(exc))

    def _edit_optical(self, mode="new"):
        from ..core.optical_library import lookup, user_library
        from .optical_material_editor import OpticalMaterialEditor

        name = self._selected_name() if mode != "new" else ""
        values = lookup(name) if name else None
        if mode != "new" and values is None:
            return
        editor = OpticalMaterialEditor(name, values, editing=mode == "edit" and name in user_library(), parent=self)
        if editor.exec():
            self.reload()
            if self.optical_only:
                self.search.clear()
                self.tree.set_view("all")
                self.tree.select_key(editor.name.text().strip())

    def _rename_optical(self):
        from PySide6.QtWidgets import QInputDialog
        from ..core.optical_library import rename_user_material, user_library

        name = self._selected_name()
        if name in user_library():
            value, ok = QInputDialog.getText(self, "Rename optical material", "New name", text=name)
            if ok:
                try:
                    rename_user_material(name, value)
                    self.reload()
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Cannot rename", str(exc))

    def _delete_optical(self):
        from ..core.optical_library import delete_user_material, user_library

        name = self._selected_name()
        if name in user_library() and QMessageBox.question(self, "Delete library property",
                                                           f"Delete {name} from the user library?") == QMessageBox.Yes:
            try:
                delete_user_material(name)
                self.reload()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot delete", str(exc))

    def _export_optical(self, _checked=False, *, catalog=False):
        import json
        from pathlib import Path
        from ..core.optical_library import lookup

        item = self.tree.currentItem()
        if item is None:
            return
        if catalog:
            group = item.parent() or item
            names = []
            pending = [group]
            while pending:
                entry = pending.pop()
                if key := entry.data(0, Qt.UserRole):
                    names.append(key)
                else:
                    pending.extend(entry.child(i) for i in range(entry.childCount() - 1, -1, -1))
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
        from .import_review import import_native_properties

        if names := import_native_properties(self, "bulk"):
            self.search.clear()
            self.reload()
            if self.optical_only:
                self.tree.set_view("all")
                self.tree.select_key(names[0])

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

    def _selected_name(self) -> str | None:
        it = self.tree.currentItem()
        return it.data(0, Qt.UserRole) if it else None

    def _filter(self, text):
        if self.optical_only:
            self.tree.filter(text)
            return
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
        user = name in self._user_names
        if self.optical_only:
            self.props.setVisible(bool(name))
        else:
            self.btn_edit.setEnabled(name in self._materials)
            self.btn_del.setEnabled(user)
        if not name:
            self.note.setText("Select an optical material to inspect its properties." if self.optical_only else "")
            return
        cat, vals, _rgb, note = library_entry(name)
        self.note.setText(f"{name}{' [User library]' if user else ''}" + (f" · {note}" if note else ""))
        for k, v in vals.items():
            if k not in MATPROPS:
                continue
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
        name = self._selected_name()
        if name:
            self.addRequested.emit(name)

    def _new_material(self):
        dlg = MaterialEditorDialog(self)
        if dlg.exec():
            name, cat, vals, note = dlg.result_data()
            save_user_material(name, vals, category=cat, note=note)
            self.reload(select_name=name)

    def _edit_material(self):
        name = self._selected_name()
        if not name or name not in self._materials:
            return
        cat, vals, rgb, note = self._materials[name]
        default_cat = cat if name in self._user_names else "User"
        dlg = MaterialEditorDialog(self, name=name, category=default_cat, values=vals, note=note)
        if dlg.exec():
            new_name, new_cat, new_vals, new_note = dlg.result_data()
            if name in self._user_names and new_name != name:
                delete_user_material(name)
            save_user_material(new_name, new_vals, category=new_cat, color=rgb, note=new_note)
            self.reload(select_name=new_name)

    def _delete_material(self):
        name = self._selected_name()
        if not name or name not in self._user_names:
            return
        delete_user_material(name)
        self.reload()

    def _import_materials(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Import Materials", "", "Material library (*.json);;All files (*)")
        if not fn:
            return
        try:
            names = import_user_materials(fn)
        except Exception as exc:
            QMessageBox.warning(self, "Import Materials", str(exc))
            return
        self.reload(select_name=names[0] if names else None)

    def _export_materials(self):
        user = load_user_materials()
        if not user:
            QMessageBox.information(self, "Export Materials", "There are no user-defined materials to export yet.")
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Export User Materials", "user_materials.json",
                                            "Material library (*.json);;All files (*)")
        if not fn:
            return
        if not fn.endswith(".json"):
            fn += ".json"
        export_user_materials(fn)
