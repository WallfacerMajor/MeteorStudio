"""Qt event and evidence helpers for the independent M1 acceptance test."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QInputMethodEvent, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QDialogButtonBox, QFileDialog,
    QLineEdit, QListView, QWidget,
)


LEFT = Qt.MouseButton.LeftButton
NO_MODIFIER = Qt.KeyboardModifier.NoModifier
CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier


def wait_for(condition, description: str, seconds: float = 15.0):
    expires = time.monotonic() + seconds
    while time.monotonic() < expires:
        result = condition()
        if result:
            return result
        QApplication.processEvents()
        time.sleep(.02)
    raise AssertionError(f"Timed out: {description}")


def button(window: QWidget, *labels: str, enabled: bool | None = True) -> QAbstractButton:
    def visible(candidate):
        return candidate.isVisibleTo(window) and not candidate.visibleRegion().isEmpty()

    found = [
        candidate for candidate in window.findChildren(QAbstractButton)
        if visible(candidate) and (enabled is None or candidate.isEnabled() == enabled)
        and any(label in (candidate.objectName(), candidate.text().replace("&", "")) for label in labels)
    ]
    if len(found) != 1:
        visible_labels = [
            (candidate.objectName(), candidate.text(), candidate.isEnabled())
            for candidate in window.findChildren(QAbstractButton)
            if visible(candidate)
        ]
        raise AssertionError(f"Expected one {labels!r} button. Found {len(found)}. Visible: {visible_labels}")
    return found[0]


def click(widget, modifiers=NO_MODIFIER, point=None):
    if point is None:
        point = widget.visibleRegion().boundingRect().center()
    if not widget.rect().contains(point):
        raise AssertionError(f"Point {point} is outside widget {widget.objectName()}")
    QTest.mouseClick(widget, LEFT, modifiers, point)
    QTest.qWait(25)


def shortcut(widget: QWidget, key, modifiers=NO_MODIFIER):
    parent = QWidget.window(widget)
    if QApplication.activeWindow() is not parent:
        parent.activateWindow()
        QApplication.processEvents()
    if not widget.hasFocus():
        widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
    QTest.keyClick(widget, key, modifiers)
    QTest.qWait(50)


def drag(widget: QWidget, start: QPoint, end: QPoint, modifiers=NO_MODIFIER,
         mouse_button=LEFT):
    if not all(widget.rect().contains(p) for p in (start, end)):
        raise AssertionError(f"Drag points are outside widget: {start} to {end}")
    QTest.mousePress(widget, mouse_button, modifiers, start)
    delta = end - start
    for i in range(1, 7):
        QTest.mouseMove(widget, start + delta * (i / 6), 12)
    QTest.mouseRelease(widget, mouse_button, modifiers, end)
    QTest.qWait(40)


def wheel(canvas: QWidget, point: QPoint, angle: int = 120):
    event = QWheelEvent(
        QPointF(point), QPointF(canvas.mapToGlobal(point)), QPoint(), QPoint(0, angle),
        Qt.MouseButton.NoButton, NO_MODIFIER, Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(canvas, event)
    QTest.qWait(50)


def hover(widget: QWidget, point: QPoint):
    no_button = Qt.MouseButton.NoButton
    QApplication.sendEvent(widget, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(point), QPointF(widget.mapToGlobal(point)),
        no_button, no_button, NO_MODIFIER,
    ))
    QTest.qWait(20)


def image_position(canvas, normalized) -> QPoint:
    width, height = canvas.image_size
    x, y = normalized
    return canvas.widget_point(QPointF(x * width, y * height)).toPoint()


def choose_combo(combo: QComboBox, label: str):
    index = combo.findText(label)
    if index < 0:
        raise AssertionError(f"Missing {label!r}; choices are {[combo.itemText(i) for i in range(combo.count())]}")
    click(combo)
    wait_for(lambda: combo.view().isVisible(), f"open choices for {label}")
    entry = combo.model().index(index, combo.modelColumn())
    combo.view().scrollTo(entry)
    click(combo.view().viewport(), point=combo.view().visualRect(entry).center())
    if combo.currentText() != label:
        raise AssertionError(f"Expected {label!r}; selected {combo.currentText()!r}")


def select_list_row(view: QListView, row: int, modifiers=NO_MODIFIER):
    index = view.model().index(row, 0)
    if not index.isValid():
        raise AssertionError(f"List has no row {row}")
    view.scrollTo(index)
    click(view.viewport(), modifiers=modifiers, point=view.visualRect(index).center())


def pick_path(trigger, path: Path):
    """Use Qt's visible chooser and press its Open or Save button."""
    state = {"entered": False}

    def select_path():
        try:
            dialog = next(
                widget for widget in QApplication.topLevelWidgets()
                if isinstance(widget, QFileDialog) and widget.isVisible()
            )
        except StopIteration:
            return
        poll.stop()
        filename = dialog.findChild(QLineEdit, "fileNameEdit")
        filename.setFocus()
        QTest.keyClick(filename, Qt.Key.Key_A, CTRL)
        input_event = QInputMethodEvent()
        input_event.setCommitString(str(path))
        QApplication.sendEvent(filename, input_event)
        choices = dialog.findChild(QDialogButtonBox)
        for role in (QDialogButtonBox.StandardButton.Open, QDialogButtonBox.StandardButton.Save):
            option = choices.button(role)
            if option is not None and option.isVisible() and option.isEnabled():
                state["entered"] = True
                QTest.mouseClick(option, LEFT)
                return
        state["entered"] = True
        QTest.keyClick(filename, Qt.Key.Key_Return)

    def escape_dialog():
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QFileDialog) and widget.isVisible():
                widget.reject()

    poll = QTimer()
    poll.setInterval(25)
    poll.timeout.connect(select_path)
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(escape_dialog)
    poll.start()
    watchdog.start(5000)
    try:
        trigger()
        wait_for(lambda: state["entered"], f"file chooser for {path.name}", seconds=5.0)
    finally:
        poll.stop()
        watchdog.stop()


def screenshot(window: QWidget, canvas: QWidget | None, path: Path) -> dict:
    QTest.qWait(90)
    if not window.isVisible():
        raise AssertionError(f"Cannot capture a hidden window: {window.objectName()}")
    if path.exists():
        path.unlink()
    pixmap = window.grab()
    if not pixmap.save(str(path), "PNG"):
        raise OSError(f"Could not save screenshot: {path}")
    output = {
        "file": path.name,
        "QPA": QApplication.platformName(),
        "DPR": pixmap.devicePixelRatio(),
        "screen": window.screen().name(),
        "logical_dpi": window.screen().logicalDotsPerInch(),
        "logical_wh": [window.width(), window.height()],
        "physical_wh": [pixmap.width(), pixmap.height()],
    }
    if canvas is not None:
        viewport = canvas.viewport_rect().toAlignedRect() if hasattr(canvas, "viewport_rect") else canvas.rect()
        origin = canvas.mapTo(window, viewport.topLeft())
        output["canvas_xywh"] = [origin.x(), origin.y(), viewport.width(), viewport.height()]
        output["canvas_height_ratio"] = viewport.height() / window.height()
    return output
