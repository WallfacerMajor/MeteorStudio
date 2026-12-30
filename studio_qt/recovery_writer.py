"""Revisioned publication of formal projects and recovery drafts."""
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread

from studio_qt.project_state import prepare_project, publish_project, reserve_recovery_path


@dataclass(frozen=True)
class RecoveryRequest:
    generation: int
    revision: int
    base: Path
    state: object
    project: Path | None = None
    draft_only: bool = False

    @property
    def version(self):
        return self.generation, self.revision


@dataclass(frozen=True)
class SaveResult:
    path: Path
    formal: bool
    formal_error: Exception | None = None


class RecoveryWriter:
    def __init__(self, completed):
        self._completed = completed
        self._condition = Condition()
        self._version = (0, 0)
        self._pending = None
        self._path = None
        self._project = None
        self._disk_revision = None
        self._thread = None
        self._closed = False

    @property
    def recovery_path(self):
        with self._condition:
            return self._path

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

    def reset(self, version, *, adopted=None, project=None, disk_revision=None):
        """Invalidate in-flight work and return the completed old slot for removal."""
        with self._condition:
            old = self._path
            self._path = adopted
            self._project = project
            self._disk_revision = disk_revision
            self._version = version
            self._pending = None
            return old

    def save_formal(self, request, temporary, *, use_new_target=False, expected=None):
        """Commit a prepared snapshot, sharing the publication fence with manual save."""
        with self._condition:
            if self._closed or request.version != self._version:
                return None
            if not use_new_target:
                if request.project != self._project or self._disk_revision is None:
                    raise OSError("无法确认正式项目的版本，请另存为项目。")
                expected = self._disk_revision
            revision = publish_project(request.project, temporary, expected)
            self._project = request.project
            self._disk_revision = revision
            draft, self._path = self._path, None
            if draft is not None:
                try:
                    draft.unlink(missing_ok=True)
                except OSError:
                    self._path = draft
            return revision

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
        formal_error = None
        if request.project is not None and not request.draft_only:
            temporary = None
            try:
                temporary = prepare_project(request.project, request.state)
                revision = self.save_formal(request, temporary)
                if revision is not None:
                    self._completed(request.version, SaveResult(request.project, formal=True), None)
                return
            except (OSError, ValueError, TypeError, KeyError) as error:
                formal_error = error
            finally:
                if temporary is not None:
                    self._remove_temporary(temporary)
        self._write_draft(request, path, formal_error)

    def _write_draft(self, request, path, formal_error):
        temporary = reserved = None
        try:
            with self._condition:
                if self._closed or request.version != self._version:
                    return
                revision = self._disk_revision if request.project == self._project else None
            state = {**request.state, "dirty": True, "project_path": str(request.project or "")}
            if revision is not None:
                state["recovery_project_revision"] = revision
            if path is None:
                path = reserved = reserve_recovery_path(request.base)
            temporary = prepare_project(path, state)
            with self._condition:
                if self._closed or request.version != self._version:
                    return
                # The generation fence covers only publishing the completed bytes.
                temporary.replace(path)
                self._path = path
                reserved = None
            self._completed(request.version, SaveResult(path, formal=False, formal_error=formal_error), None)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self._completed(request.version, None, error)
        finally:
            for candidate in (temporary, reserved):
                if candidate is not None:
                    self._remove_temporary(candidate)

    @staticmethod
    def _remove_temporary(path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
