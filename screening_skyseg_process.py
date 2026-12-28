"""Bounded SkySeg children for overlapping CPU masks and model inference."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import Future, InvalidStateError


def _skyseg_child(connection) -> None:
    """Keep the child free of GUI imports and user-profile writes."""
    try:
        import cv2
        cv2.setNumThreads(1)
        fake = os.environ.get("METEOR_SKYSEG_PROCESS_TEST_FAKE") == "1"
        if not fake:
            import pretrained_detection as sky
            once_seconds = 0.0
            once_count = 0
            original_once = sky._sky_mask_once
            def timed_once(*args, **kwargs):
                nonlocal once_seconds, once_count
                started = time.monotonic()
                try:
                    return original_once(*args, **kwargs)
                finally:
                    once_seconds += time.monotonic() - started
                    once_count += 1
            sky._sky_mask_once = timed_once
            sky._log_once = lambda *_args: None
            # These workers live only for one screening run. Their result
            # masks also travel back to the parent and are persisted when the
            # cache volume permits, so retain only a small recent window here.
            sky._sky_cache_budget = 8 << 20
            # Keep a single model in this long-lived child. sky_mask chooses
            # CPU or the opt-in Vulkan FP32 backend and handles device loss.
        connection.send(("ready", os.getpid()))
        while True:
            message = connection.recv()
            if message is None:
                return
            job_id, rgb, *provided = message
            precomputed_key = provided[0] if provided else None
            try:
                delay = os.environ.get("METEOR_SKYSEG_PROCESS_TEST_DELAY")
                if delay:
                    time.sleep(float(delay))
                if os.environ.get("METEOR_SKYSEG_PROCESS_TEST_FAIL") == "1":
                    raise RuntimeError("injected SkySeg child failure")
                if not fake:
                    once_seconds = 0.0
                    once_count = 0
                call_started = time.monotonic()
                mask = ((rgb[:, :, 0] > 127).astype("uint8") * 255) if fake else sky.sky_mask(
                    rgb, _precomputed_key=precomputed_key)
                if mask is None:
                    raise RuntimeError("SkySeg unavailable in child")
                call_seconds = time.monotonic() - call_started
                status = {"actual": "fake", "strategy": "fake"} if fake else sky.skyseg_runtime_status()
                identity = None if fake else sky.skyseg_last_cpu_identity()
                connection.send(("result", job_id, mask, status, identity, call_seconds,
                                 0.0 if fake else once_seconds, 0 if fake else once_count))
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


def _skyseg_child_scheduled(connection, worker_index: int, worker_count: int) -> None:
    from skyseg_child_env import configure_skyseg_child_openblas
    configure_skyseg_child_openblas()
    # A Windows hybrid CPU may schedule these sustained OpenMP workers on
    # efficiency cores under contention. This hint changes only this child;
    # unavailable APIs, pre-existing restrictions, and homogeneous CPUs keep
    # the operating system's original scheduling policy.
    if os.environ.get("METEOR_SKYSEG_CPUSETS_DISABLE") != "1":
        try:
            from skyseg_cpu_sets import prefer_fast_cores
            prefer_fast_cores(worker_index, worker_count)
        except Exception:
            pass
    _skyseg_child(connection)


class SkySegProcessPool:
    """Spawn one child lazily; a supervisor owns all IPC and Future resolution."""

    def __init__(self, max_pending: int = 2, timeout: float = 20.0,
                 worker_index: int = 0, worker_count: int = 1):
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
        self._worker_index = worker_index
        self._worker_count = worker_count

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
            future.skyseg_submitted_at = time.monotonic()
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
            process = context.Process(target=_skyseg_child_scheduled,
                                      args=(child, self._worker_index, self._worker_count),
                                      name="MeteorStudio-SkySeg")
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
                picked_at = time.monotonic()
                queue_seconds = max(0.0, picked_at - future.skyseg_submitted_at)
                transfer_rgb = rgb
                precomputed_key = None
                if os.environ.get("METEOR_SKYSEG_PROCESS_TEST_FAKE") != "1":
                    try:
                        import numpy as np
                        import pretrained_detection as sky
                        if sky.skyseg_cpu_memory_ready():
                            # The queue's caller can still own a mutable array.
                            # Hash and send the same private snapshot.
                            transfer_rgb = np.array(rgb, copy=True, order="C")
                            precomputed_key, cached = sky.skyseg_cpu_memory_lookup(transfer_rgb)
                            if cached is not None:
                                future.skyseg_timings = {
                                    "dispatch_queue_seconds": queue_seconds,
                                    "parent_preprocess_seconds": time.monotonic() - picked_at,
                                    "ipc_roundtrip_seconds": 0.0,
                                    "child_sky_mask_call_seconds": 0.0,
                                    "parent_ipc_residual_seconds": 0.0,
                                    "child_call_count": 0, "memory_cache_hit_count": 1,
                                    "child_sky_mask_once_seconds": 0.0,
                                    "child_sky_mask_once_count": 0,
                                    "child_memory_cache_hit_count": 0,
                                    "child_disk_cache_hit_count": 0,
                                }
                                self._last_status = {
                                    "requested": "CPU", "actual": "CPU", "strategy": "CPU",
                                    "edge_verified_cpu": False, "adaptive_cpu": False,
                                    "result_source": "memory_cache", "gpu_executed": False,
                                    "device_failure": False, "gpu_unavailable": False,
                                }
                                self._backend = "CPU"
                                future.skyseg_status = dict(self._last_status)
                                self._finish(future, result=cached)
                                active = None
                                continue
                    except Exception:
                        # Cache reuse is optional; child inference remains authoritative.
                        transfer_rgb, precomputed_key = rgb, None
                preprocess_seconds = time.monotonic() - picked_at
                ipc_started = time.monotonic()
                parent.send((job_id, transfer_rgb, precomputed_key))
                if not parent.poll(self._timeout):
                    raise TimeoutError("SkySeg inference timed out")
                message = parent.recv()
                ipc_seconds = time.monotonic() - ipc_started
                child_seconds = (float(message[5]) if message[0] == "result" and len(message) > 5 else 0.0)
                future.skyseg_timings = {
                    "dispatch_queue_seconds": queue_seconds,
                    "parent_preprocess_seconds": preprocess_seconds,
                    "ipc_roundtrip_seconds": ipc_seconds,
                    "child_sky_mask_call_seconds": child_seconds,
                    "parent_ipc_residual_seconds": max(0.0, ipc_seconds - child_seconds),
                    "child_call_count": int(message[0] == "result"),
                    "memory_cache_hit_count": 0,
                    "child_sky_mask_once_seconds": float(message[6]) if len(message) > 6 else 0.0,
                    "child_sky_mask_once_count": int(message[7]) if len(message) > 7 else 0,
                    "child_memory_cache_hit_count": int(
                        message[0] == "result" and isinstance(message[3], dict)
                        and message[3].get("result_source") == "memory_cache"),
                    "child_disk_cache_hit_count": int(
                        message[0] == "result" and isinstance(message[3], dict)
                        and message[3].get("result_source") == "disk_cache"),
                }
                if message[0] == "error":
                    self._finish(future, error=RuntimeError(message[2]))
                elif message[0] == "result" and message[1] == job_id:
                    status = message[3] if len(message) > 3 else {}
                    self._last_status = dict(status) if isinstance(status, dict) else {"actual": status}
                    self._backend = self._last_status.get("actual")
                    future.skyseg_status = dict(self._last_status)
                    if (len(message) > 4 and message[4] is not None
                            and getattr(message[2], "shape", None) == tuple(rgb.shape[:2])):
                        try:
                            import pretrained_detection as sky
                            sky.skyseg_adopt_child_cpu_mask(message[2], self._last_status,
                                                            message[4])
                        except Exception:
                            pass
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


class SkySegProcessGroup:
    """A bounded FIFO shared by children; each child holds one active frame."""

    _finish = staticmethod(SkySegProcessPool._finish)

    def __init__(self, workers: int, max_pending_per_worker: int = 2):
        count = max(1, min(3, int(workers)))
        self.pools = [SkySegProcessPool(max_pending=1)
                      for _ in range(count)]
        for index, pool in enumerate(self.pools):
            if isinstance(pool, SkySegProcessPool):
                pool._worker_index = index
                pool._worker_count = count
        self.worker_count = len(self.pools)
        self._capacity = count * max(1, int(max_pending_per_worker))
        self._slots = threading.BoundedSemaphore(self._capacity)
        self._jobs: queue.Queue = queue.Queue(maxsize=self._capacity)
        self._threads: list[threading.Thread] = []
        self._started = False
        self._threads_ready = threading.Event()
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._aborting = threading.Event()

    @property
    def tasks_completed(self) -> int:
        return sum(pool.tasks_completed for pool in self.pools)

    @property
    def child_pids(self) -> list[int]:
        return [pool.child_pid for pool in self.pools if pool.child_pid is not None]

    def start(self) -> None:
        # A stage may be entirely cached; defer even supervisor threads.
        pass

    def _start_workers(self) -> None:
        with self._lock:
            if self._started or self._closing.is_set():
                return
            self._started = True
            self._threads_ready.clear()
            for index in range(self.worker_count):
                thread = threading.Thread(target=self._run_worker, args=(index,),
                                          name=f"skyseg-group-{index}", daemon=True)
                self._threads.append(thread)
        try:
            for thread in self._threads:
                thread.start()
        finally:
            self._threads_ready.set()

    def submit(self, rgb) -> Future:
        future = Future()
        if not self._slots.acquire(blocking=False):
            future.set_exception(RuntimeError("SkySeg process queue full"))
            return future
        self._start_workers()
        closed = False
        unavailable = False
        with self._lock:
            if self._closing.is_set():
                self._slots.release()
                closed = True
            elif all(pool.failed is not None for pool in self.pools):
                self._slots.release()
                unavailable = True
            else:
                self._jobs.put_nowait((rgb, future, time.monotonic()))
        if closed:
            future.set_exception(RuntimeError("SkySeg process group closed"))
        elif unavailable:
            future.set_exception(RuntimeError("SkySeg process group unavailable"))
        return future

    def _run_worker(self, index: int) -> None:
        pool = self.pools[index]
        while not self._aborting.is_set():
            if pool.failed is not None:
                break
            try:
                rgb, future, submitted_at = self._jobs.get(timeout=0.05)
            except queue.Empty:
                if self._closing.is_set():
                    break
                continue
            if future.cancelled():
                self._slots.release()
                del rgb
                continue
            requeued = False
            try:
                if not future.running() and not future.set_running_or_notify_cancel():
                    continue
                picked_at = time.monotonic()
                inner = pool.submit(rgb)
                mask = inner.result()
                timing = dict(getattr(inner, "skyseg_timings", {}))
                timing["dispatch_queue_seconds"] = (
                    timing.get("dispatch_queue_seconds", 0.0)
                    + max(0.0, picked_at - submitted_at))
                future.skyseg_timings = timing
                future.skyseg_status = getattr(inner, "skyseg_status", None)
                self._finish(future, result=mask)
            except Exception as exc:
                with self._lock:
                    if (pool.failed is not None and not self._closing.is_set()
                            and any(other.failed is None for j, other in enumerate(self.pools)
                                    if j != index)):
                        # A crashed child owns no queued frames. A healthy
                        # child receives the same Future through the FIFO.
                        self._jobs.put_nowait((rgb, future, submitted_at))
                        requeued = True
                if requeued:
                    break
                self._finish(future, error=exc)
            finally:
                if not requeued and (future.done() or future.cancelled()):
                    self._slots.release()
                del rgb
        if not any(pool.failed is None for pool in self.pools):
            self._drain(RuntimeError("SkySeg process group unavailable"))

    def _drain(self, error: Exception) -> None:
        while True:
            try:
                _rgb, future, _submitted = self._jobs.get_nowait()
            except queue.Empty:
                break
            self._slots.release()
            self._finish(future, error=error)

    def abort(self) -> None:
        with self._lock:
            self._closing.set()
            self._aborting.set()
        self._drain(RuntimeError("SkySeg process group closed"))
        if self._started:
            self._threads_ready.wait()
        for pool in self.pools:
            pool.abort()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=3.0)

    def close(self, cancel: bool = False) -> None:
        if cancel:
            self.abort()
            return
        with self._lock:
            self._closing.set()
        if self._started:
            self._threads_ready.wait()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=30.0)
        for pool in self.pools:
            pool.close()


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
