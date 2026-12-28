"""Edit a photo, video or clip label in the workbench project."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QPlainTextEdit, QVBoxLayout


class AssetAnnotationDialog(QDialog):
    def __init__(self, parent, item, default_name, record):
        super().__init__(parent)
        self.setObjectName("assetAnnotationDialog")
        self.setWindowTitle("编辑名称和备注")
        self.setMinimumWidth(410)
        box = QVBoxLayout(self)
        source = item.get("video_clip_source", item["path"])
        origin = QLabel(Path(source).name, self)
        origin.setTextFormat(Qt.TextFormat.PlainText)
        origin.setProperty("muted", True)
        origin.setToolTip(source)
        origin.setWordWrap(True)
        box.addWidget(origin)
        self.name = QLineEdit(record["name"], self)
        self.name.setObjectName("assetDisplayName")
        self.name.setPlaceholderText(default_name)
        self.note = QPlainTextEdit(record["note"], self)
        self.note.setObjectName("assetNote")
        self.note.setFixedHeight(92)
        form = QFormLayout()
        form.addRow("项目内显示名称", self.name)
        form.addRow("备注", self.note)
        box.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存名称和备注")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.name.setFocus()

    def values(self):
        return {"name": self.name.text(), "note": self.note.toPlainText()}
