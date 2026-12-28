"""Run callable work on Qt pools and deliver replies to the GUI thread."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QRunnable, Signal


class JobSignals(QObject):
    result = Signal(object, object)
    error = Signal(object, str, str)
    progress = Signal(object)


class Job(QRunnable):
    def __init__(self, key, function, signals):
        super().__init__()
        self.key = key
        self.function = function
        self.signals = signals

    def run(self):
        try:
            result = self.function()
        except Exception as error:
            try:
                self.signals.error.emit(self.key, str(error), traceback.format_exc())
            except RuntimeError:
                pass
        else:
            try:
                self.signals.result.emit(self.key, result)
            except RuntimeError:
                pass
