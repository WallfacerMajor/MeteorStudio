"""Project-wide edit timeline for the Qt workbench."""

from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from time import monotonic
from typing import Callable

from PySide6.QtCore import QObject, Signal

from studio_qt.state_snapshot import freeze, thaw


class HistoryGesture:
    """Identity shared by the updates of one pointer gesture."""


@dataclass(frozen=True)
class HistoryDelta:
    """A reversible edit over either a small set of fields or a module version."""

    before: object
    after: object
    restore: Callable[[object], None]

    @classmethod
    def capture(cls, before, after, restore):
        return cls(freeze(before), freeze(after), restore)

    def undo(self):
        self.restore(thaw(self.before))

    def redo(self):
        self.restore(thaw(self.after))


@dataclass
class HistoryEntry:
    module: str
    label: str
    source: str
    target: str
    undo: Callable[[], None]
    redo: Callable[[], None]
    timestamp: str
    merge_key: object = None
    last_edit: float = 0.0


class History(QObject):
    changed = Signal()
    cleared = Signal()

    def __init__(self, parent=None, limit=100):
        super().__init__(parent)
        self.limit = limit
        self.baseline = "初始状态"
        self.entries = []
        self.cursor = 0

    def clear(self, label="当前状态"):
        self.baseline = label
        self.entries.clear()
        self.cursor = 0
        self.cleared.emit()
        self.changed.emit()

    def record(self, module, label, source, target, undo, redo, *, merge_key=None):
        now = monotonic()
        timestamp = datetime.now().strftime("%H:%M:%S")
        if self.cursor == len(self.entries) and self.entries and merge_key is not None:
            previous = self.entries[-1]
            continuous = isinstance(merge_key, HistoryGesture) or now - previous.last_edit < .35
            if previous.module == module and previous.merge_key == merge_key and continuous:
                previous.label = label
                previous.redo = redo
                previous.timestamp = timestamp
                previous.last_edit = now
                self.changed.emit()
                return
        del self.entries[self.cursor:]
        self.entries.append(HistoryEntry(module, label, source, target, undo, redo, timestamp, merge_key, now))
        if len(self.entries) > self.limit:
            del self.entries[0]
            self.baseline = "最早保留状态"
        self.cursor = len(self.entries)
        self.changed.emit()

    def jump(self, index):
        if not 0 <= index <= len(self.entries):
            return
        while self.cursor > index:
            self.entries[self.cursor - 1].undo()
            self.cursor -= 1
        while self.cursor < index:
            self.entries[self.cursor].redo()
            self.cursor += 1
        if self.entries:
            self.entries[-1].merge_key = None
        self.changed.emit()


def history_edit(label, *, merge=None, scope=None, label_from_args=False):
    """Capture a module's structured state around one user action."""
    def decorate(method):
        @wraps(method)
        def edit(module, *args, **kwargs):
            record = getattr(module.window_api, "record_module_edit", None)
            if record is None:
                return method(module, *args, **kwargs)
            caption = label(module, *args, **kwargs) if label_from_args else label
            return record(module, caption, lambda: method(module, *args, **kwargs), scope=scope,
                          merge=merge(module, *args, **kwargs) if merge is not None else None)
        return edit
    return decorate
