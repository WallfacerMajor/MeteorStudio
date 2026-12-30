"""Indeterminate progress while a project and its initial media open."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class ProjectOpenSpinner(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("projectOpenSpinner")
        self.setAccessibleName("正在加载")
        self.setFixedSize(34, 34)
        self._step = 0
        self._timer = QTimer(self, interval=65)
        self._timer.timeout.connect(self._advance)

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self):
        self._step = (self._step + 1) % 12
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width() / 2, self.height() / 2)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(12):
            dot = QColor("#78b9f5")
            dot.setAlpha(60 + 17 * ((index - self._step) % 12))
            painter.setBrush(dot)
            painter.drawEllipse(-2, -15, 4, 4)
            painter.rotate(30)


class ProjectOpenProgress(QDialog):
    def __init__(self, name, source, parent):
        super().__init__(parent)
        self.setObjectName("projectOpenProgress")
        self.setWindowTitle("打开项目")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(345)
        body = QVBoxLayout(self)
        body.setContentsMargins(17, 15, 17, 13)
        body.setSpacing(12)
        row = QHBoxLayout()
        row.setSpacing(11)
        row.addWidget(ProjectOpenSpinner(self))
        text = QVBoxLayout()
        text.setSpacing(3)
        self.stage = QLabel("正在读取项目…")
        self.stage.setObjectName("projectOpenStage")
        text.addWidget(self.stage)
        title = QLabel(name)
        title.setObjectName("projectOpenName")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setToolTip(str(source))
        text.addWidget(title)
        row.addLayout(text, 1)
        body.addLayout(row)
        cancel = QPushButton("取消")
        cancel.setObjectName("cancelProjectOpen")
        cancel.clicked.connect(self.reject)
        body.addWidget(cancel, alignment=Qt.AlignmentFlag.AlignRight)
