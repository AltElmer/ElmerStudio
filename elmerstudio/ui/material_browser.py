"""Add Material window: browse the built-in and user material libraries and add materials to the component."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core.materials import (MATPROPS, all_materials, delete_user_material, export_user_materials,
                              import_user_materials, library_categories, load_user_materials, save_user_material)
from . import icons
from .settings import pretty_unit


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

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.textChanged.connect(self._filter)
        v.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.currentItemChanged.connect(self._show)
        self.tree.itemDoubleClicked.connect(
            lambda it, c: it.data(0, Qt.UserRole) and self.addRequested.emit(it.data(0, Qt.UserRole))
        )
        v.addWidget(self.tree, 3)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.props = QTableWidget(0, 3)
        self.props.setHorizontalHeaderLabels(["Property", "Value", "Unit"])
        self.props.verticalHeader().setVisible(False)
        self.props.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        v.addWidget(self.props, 2)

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
        row.addStretch(1)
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
            self.tree.addTopLevelItem(ci)
        self.tree.expandAll()
        if self.search.text():
            self._filter(self.search.text())
        if select_item is not None:
            self.tree.setCurrentItem(select_item)
        else:
            self._show(self.tree.currentItem(), None)

    def _selected_name(self) -> str | None:
        it = self.tree.currentItem()
        return it.data(0, Qt.UserRole) if it else None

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
        self.btn_edit.setEnabled(bool(name))
        self.btn_del.setEnabled(bool(name and name in self._user_names))
        if not name or name not in self._materials:
            self.note.setText("")
            return
        cat, vals, _rgb, note = self._materials[name]
        suffix = " [User library]" if name in self._user_names else ""
        self.note.setText(f"<b>{name}</b>{suffix} - {note}" if note else f"<b>{name}</b>{suffix}")
        for k, v in vals.items():
            if k not in MATPROPS:
                continue
            r = self.props.rowCount()
            self.props.insertRow(r)
            label, _sym, unit, _kw, _g = MATPROPS[k]
            self.props.setItem(r, 0, QTableWidgetItem(label))
            self.props.setItem(r, 1, QTableWidgetItem(v))
            self.props.setItem(r, 2, QTableWidgetItem(pretty_unit(unit)))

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
