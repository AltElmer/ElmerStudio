"""Review a validated import before invoking its transactional library writer."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout


def review_import(parent, lines, *, message="Review the properties before saving them to the local library."):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Review Property Import")
    layout = QVBoxLayout(dialog)
    tip = QLabel(message)
    tip.setTextFormat(Qt.PlainText)
    tip.setWordWrap(True)
    layout.addWidget(tip)
    preview = QPlainTextEdit()
    preview.setReadOnly(True)
    preview.setAccessibleName("Validated property import preview")
    preview.setPlainText("\n".join(lines))
    layout.addWidget(preview, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Save).setText("Import")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return dialog.exec() == QDialog.Accepted


def import_native_properties(parent, family):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from ..core.native_property_import import plan_native_import

    path, _ = QFileDialog.getOpenFileName(parent, "Import Optical Properties", "", "Optical catalog (*.json)")
    if not path:
        return None
    try:
        plan = plan_native_import(path, family)
        if not review_import(parent, plan.preview or ["The file contains no properties."],
                             message=f"{len(plan.added)} new · {plan.unchanged} already present"):
            return None
        plan.commit()
        QMessageBox.information(parent, "Import Complete", f"Imported {len(plan.added)} · {plan.unchanged} already present.")
        return plan.added
    except (OSError, ValueError, TypeError, KeyError) as exc:
        QMessageBox.warning(parent, "Import Stopped", str(exc))
        return None
