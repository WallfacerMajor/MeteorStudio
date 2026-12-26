"""One bounded SkySeg child for overlapping RAW decode and model inference."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
from concurrent.futures import Future, InvalidStateError


def _skyseg_child(connection) -> None:
    """Keep the child free of GUI imports and user-profile writes."""
    try:
        import cv2
        cv2.setNumThreads(1)
        fake = os.environ.get("METEOR_SKYSEG_PROCESS_TEST_FAKE") == "1"
        if not fake:
            import pretrained_detection as sky
            sky._log_once = lambda *_args: None
            # Keep a single model in this long-lived child. sky_mask chooses
            # CPU or the opt-in Vulkan FP32 backend and handles device loss.
        connection.send(("ready", os.getpid()))
        while True:
            message = connection.recv()
            if message is None:
                return
            job_id, rgb = message
            try:
                delay = os.environ.get("METEOR_SKYSEG_PROCESS_TEST_DELAY")
                if delay:
                    import time
                    time.sleep(float(delay))
                if os.environ.get("METEOR_SKYSEG_PROCESS_TEST_FAIL") == "1":
                    raise RuntimeError("injected SkySeg child failure")
                mask = ((rgb[:, :, 0] > 127).astype("uint8") * 255) if fake else sky.sky_mask(rgb)
                if mask is None:
                    raise RuntimeError("SkySeg unavailable in child")
                status = {"actual": "fake", "strategy": "fake"} if fake else sky.skyseg_runtime_status()
                connection.send(("result", job_id, mask, status))
            except Exception as exc:
                connection.send(("error", job_id, f"{type(exc).__name__}: {exc}"))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send(("startup_error", f"{type(exc).__name__}: {exc}"))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        connection.close()


class SkySegProcessPool:
    """Spawn one child lazily; a supervisor owns all IPC and Future resolution."""

    def __init__(self, max_pending: int = 2, timeout: float = 20.0):
        self._jobs: queue.Queue = queue.Queue(maxsize=max(1, max_pending))
        self._timeout = timeout
        self._closing = threading.Event()
        self._aborting = threading.Event()
        self._lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._process: mp.Process | None = None
        self._connection = None
        self._next_id = 0
        self._started = False
        self._failed: str | None = None
        self._tasks_completed = 0
        self._backend: str | None = None
        self._last_status: dict | None = None

    @property
    def backend(self) -> str | None:
        """Actual SkySeg backend after a completed child inference."""
        return self._backend

    @property
    def last_status(self) -> dict | None:
        """Diagnostics for the last completed result, not a per-job identity."""
        return None if self._last_status is None else dict(self._last_status)

    @property
    def child_pid(self) -> int | None:
        process = self._process
        return process.pid if process is not None else None

    @property
    def started(self) -> bool:
        return self._started

    @property
    def failed(self) -> str | None:
        return self._failed

    @property
    def tasks_completed(self) -> int:
        return self._tasks_completed

    @property
    def child_alive(self) -> bool:
        process = self._process
        return bool(process is not None and process.pid is not None and process.is_alive())

    def start(self) -> None:
        with self._lock:
            if self._thread is not None or self._closing.is_set():
                return
            self._thread = threading.Thread(target=self._run, name="skyseg-child-supervisor", daemon=True)
            self._thread.start()

    def submit(self, rgb) -> Future:
        future = Future()
        if self._closing.is_set() or self._aborting.is_set() or self._failed is not None:
            future.set_exception(RuntimeError(self._failed or "SkySeg process closed"))
            return future
        self.start()
        with self._lock:
            self._next_id += 1
            job_id = self._next_id
        try:
            self._jobs.put_nowait((job_id, rgb, future))
        except queue.Full:
            future.set_exception(RuntimeError("SkySeg process queue full"))
        return future

    @staticmethod
    def _finish(future: Future, result=None, error: Exception | None = None) -> None:
        try:
            if not future.done():
                if error is None:
                    future.set_result(result)
                else:
                    future.set_exception(error)
        except InvalidStateError:
            pass

    def _run(self) -> None:
        active = None
        try:
            context = mp.get_context("spawn")
            parent, child = context.Pipe()
            process = context.Process(target=_skyseg_child, args=(child,), name="MeteorStudio-SkySeg")
            process.daemon = True
            with self._stop_lock:
                if self._aborting.is_set():
                    child.close()
                    parent.close()
                    return
                self._process = process
                self._connection = parent
                try:
                    process.start()
                finally:
                    child.close()
            if not parent.poll(self._timeout):
                raise TimeoutError("SkySeg child startup timed out")
            ready = parent.recv()
            if ready[0] != "ready":
                raise RuntimeError(str(ready[1]))
            self._started = True
            while not self._aborting.is_set():
                try:
                    active = self._jobs.get(timeout=0.1)
                except queue.Empty:
                    if self._closing.is_set():
                        break
                    continue
                job_id, rgb, future = active
                if not future.set_running_or_notify_cancel():
                    active = None
                    continue
                parent.send((job_id, rgb))
                if not parent.poll(self._timeout):
                    raise TimeoutError("SkySeg inference timed out")
                message = parent.recv()
                if message[0] == "error":
                    self._finish(future, error=RuntimeError(message[2]))
                elif message[0] == "result" and message[1] == job_id:
                    status = message[3] if len(message) > 3 else {}
                    self._last_status = dict(status) if isinstance(status, dict) else {"actual": status}
                    self._backend = self._last_status.get("actual")
                    future.skyseg_status = dict(self._last_status)
                    self._finish(future, result=message[2])
                    self._tasks_completed += 1
                else:
                    raise RuntimeError("SkySeg child protocol error")
                active = None
            if not self._aborting.is_set():
                parent.send(None)
        except Exception as exc:
            self._failed = f"{type(exc).__name__}: {exc}"
            if active is not None:
                self._finish(active[2], error=RuntimeError(self._failed))
        finally:
            while True:
                try:
                    _job_id, _rgb, future = self._jobs.get_nowait()
                except queue.Empty:
                    break
                self._finish(future, error=RuntimeError(self._failed or "SkySeg process stopped"))
            self._stop_child(force=self._aborting.is_set() or self._failed is not None)

    def _stop_child(self, *, force: bool) -> None:
        with self._stop_lock:
            process = self._process
            if process is not None and process.pid is not None:
                if force and process.is_alive():
                    process.terminate()
                process.join(timeout=2.0)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2.0)
            connection = self._connection
            self._connection = None
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass

    def abort(self) -> None:
        self._closing.set()
        self._aborting.set()
        self._stop_child(force=True)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def close(self, cancel: bool = False) -> None:
        if cancel:
            self.abort()
            return
        self._closing.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(5.0, 2 * self._timeout))
            if thread.is_alive():
                self.abort()


def run_packaged_smoke(report_path: str, source_path: str) -> int:
    """Exercise the same pool used by screening without opening a GUI."""
    import hashlib
    import json
    from pathlib import Path

    from meteor_screening_core import screening_preview

    image = screening_preview(Path(source_path))
    pool = SkySegProcessPool()
    pool.start()
    future = pool.submit(image)
    result = {"source": source_path, "shape": list(image.shape)}
    try:
        if os.environ.get("METEOR_SKYSEG_PROCESS_SMOKE_ABORT") == "1":
            pool.abort()
            result["aborted"] = True
        else:
            mask = future.result(timeout=30.0)
            result["mask_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
            result["mask_shape"] = list(mask.shape)
            result["tasks_completed"] = pool.tasks_completed
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["child_pid"] = pool.child_pid
        pool.close(cancel=bool(result.get("aborted") or result.get("error")))
        result["child_alive_after_close"] = pool.child_alive
        result["pool_failed"] = pool.failed
    Path(report_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if not result["child_alive_after_close"] else 1
