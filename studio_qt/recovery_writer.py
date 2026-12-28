"""Single background writer for revisioned recovery files."""
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread

from studio_qt.project_state import prepare_project, reserve_recovery_path


@dataclass(frozen=True)
class RecoveryRequest:
    generation: int
    revision: int
    base: Path
    state: object

    @property
    def version(self):
        return self.generation, self.revision


class RecoveryWriter:
    def __init__(self, completed):
        self._completed = completed
        self._condition = Condition()
        self._version = (0, 0)
        self._pending = None
        self._path = None
        self._thread = None
        self._closed = False

    def edited(self, version):
        """Supersede stale requests before the debounce timer fires."""
        with self._condition:
            self._version = version
            self._pending = None

    def submit(self, request):
        with self._condition:
            if self._closed or request.version != self._version:
                return
            self._pending = request
            if self._thread is None:
                self._thread = Thread(target=self._run, name="MeteorStudio recovery", daemon=True)
                self._thread.start()
            self._condition.notify()

    def reset(self, version, *, adopted=None):
        """Invalidate in-flight work and return the completed old slot for removal."""
        with self._condition:
            old = self._path
            self._path = adopted
            self._version = version
            self._pending = None
            return old

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
            thread = self._thread
        if thread is not None:
            thread.join()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                request, self._pending = self._pending, None
                path = self._path
            self._write(request, path)

    def _write(self, request, path):
        temporary = reserved = None
        try:
            if path is None:
                path = reserved = reserve_recovery_path(request.base)
            temporary = prepare_project(path, request.state)
            with self._condition:
                if self._closed or request.version != self._version:
                    return
                # The generation fence covers only publishing the completed bytes.
                temporary.replace(path)
                self._path = path
                reserved = None
            self._completed(request.version, path, None)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self._completed(request.version, None, error)
        finally:
            for candidate in (temporary, reserved):
                if candidate is not None:
                    try:
                        candidate.unlink(missing_ok=True)
                    except OSError as error:
                        self._completed(request.version, None, error)
