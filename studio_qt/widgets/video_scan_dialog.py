"""Modal progress for video scans. Cancellation waits for the worker."""
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout


_INPUT = frozenset({QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride, QEvent.Type.Shortcut,
                    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
                    QEvent.Type.MouseMove, QEvent.Type.Wheel, QEvent.Type.ContextMenu, QEvent.Type.DragEnter,
                    QEvent.Type.DragMove, QEvent.Type.Drop, QEvent.Type.InputMethod,
                    QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate, QEvent.Type.TouchEnd,
                    QEvent.Type.TabletPress, QEvent.Type.TabletMove, QEvent.Type.TabletRelease})


class VideoScanDialog(QDialog):
    cancelRequested = Signal()

    def __init__(self, parent, title, prefix, *, cancel_text="取消", cancelling_text="正在取消，等待扫描停止…"):
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint)
        self.setObjectName(f"{prefix}ScanDialog")
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(390)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        self.message = QLabel(title)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setAccessibleName(title)
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self._cancelling_text = cancelling_text
        self.cancel = QPushButton(cancel_text)
        self.cancel.setObjectName(f"{prefix}ScanCancel")
        self.cancel.clicked.connect(self.reject)
        buttons.addWidget(self.cancel)
        layout.addLayout(buttons)

    def update_progress(self, value, message):
        if self.cancel.isEnabled():
            self.progress.setValue(round(value))
            self.message.setText(message)

    def cancelling(self):
        self.message.setText(self._cancelling_text)
        self.cancel.setEnabled(False)

    def reject(self):
        if self.cancel.isEnabled():
            self.cancelling()
            self.cancelRequested.emit()

    def closeEvent(self, event):
        event.ignore()

    def showEvent(self, event):
        super().showEvent(event)
        QApplication.instance().installEventFilter(self)

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        if event.type() in _INPUT:
            parent = self.parentWidget()
            while watched is not None and watched is not self:
                if watched is parent:
                    return True
                watched = watched.parent()
        return False
