"""Editable same-screen onsets that a user has set by hand."""
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

ONSET_EDIT_LIMIT = 1_000_000_000.


class _OnsetRow(QWidget):
    def __init__(self, index, parent):
        super().__init__(parent)
        self.index = index
        self.frame = 0
        self.fps = 25.
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        controls = QHBoxLayout()
        controls.setSpacing(5)
        self.name = QLabel()
        controls.addWidget(self.name, 1)
        self.time = QDoubleSpinBox()
        self.time.setObjectName(f"liveManualOnsetFrame-{index}")
        self.time.setFixedWidth(112)
        self.time.setDecimals(3)
        self.time.setSuffix(" 秒")
        self.time.setKeyboardTracking(False)
        self.time.valueChanged.connect(self._time_changed)
        self.name.setBuddy(self.time)
        controls.addWidget(self.time)
        self.reset = QToolButton()
        self.reset.setObjectName(f"liveManualOnsetReset-{index}")
        self.reset.setText("恢复随机")
        self.reset.clicked.connect(lambda: parent.resetRequested.emit(index))
        controls.addWidget(self.reset)
        layout.addLayout(controls)
        self.notice = QLabel()
        self.notice.setObjectName(f"liveManualOnsetNotice-{index}")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

    def apply(self, data, fps):
        self.fps = fps
        self.frame = int(data["frame"])
        name = data["label"] or f"#{self.index + 1}"
        native = bool(data.get("native"))
        notice = data.get("message") or ("已在底片内，保留原片出场时间。" if native else "")
        self.name.setText(name)
        self.time.setAccessibleName(f"{name} 成片出场时间")
        self.reset.setAccessibleName(f"{name} 恢复随机出场")
        self.time.setToolTip(notice or "从成片开头起算，负数表示在开头之前出场。")
        with QSignalBlocker(self.time):
            limit = max(ONSET_EDIT_LIMIT, abs(self.frame / fps))
            self.time.setRange(-limit, limit)
            self.time.setSingleStep(1. / fps)
            self.time.setValue(self.frame / fps)
            self.time.setReadOnly(native)
            self.time.setEnabled(not native)
        self.notice.setText(notice)
        self.notice.setStyleSheet("" if native else "color: #f1cb88;")
        self.notice.setVisible(bool(notice))

    def _time_changed(self, seconds):
        frame = round(seconds * self.fps)
        with QSignalBlocker(self.time):
            self.time.setValue(frame / self.fps)
        if frame != self.frame:
            self.frame = frame
            self.parent().frameChanged.emit(self.index, frame)


class ManualOnsetsPanel(QWidget):
    frameChanged = Signal(int, object)
    resetRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("liveManualOnsets")
        self.setAccessibleName("已手动指定的流星出场时间")
        self._rows = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(7)
        self.hide()

    def set_rows(self, rows, fps):
        fps = max(.01, float(fps))
        ordered = {int(data["index"]): data for data in rows}
        for index in tuple(self._rows):
            if index not in ordered:
                row = self._rows.pop(index)
                self._layout.removeWidget(row)
                row.hide()
                row.deleteLater()
        for position, (index, data) in enumerate(ordered.items()):
            if index not in self._rows:
                self._rows[index] = _OnsetRow(index, self)
            row = self._rows[index]
            if self._layout.indexOf(row) != position:
                self._layout.removeWidget(row)
                self._layout.insertWidget(position, row)
            row.apply(data, fps)
        self.setVisible(bool(ordered))
