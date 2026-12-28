"""Scheduling, provenance and recovery regressions; no detector algorithm changes."""
import queue
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from background_tasks import CancellationToken
from meteor_screening_core import (
    _screening_decode_pipeline_task, inspect_screening_checkpoint, load_screening_checkpoint,
    run_screening_analysis, screening_decode_task, screening_model_signature,
    screening_raw_refinement_decode_limit, write_screening_checkpoint,
)


class RefinementPipelineTests(unittest.TestCase):
    def test_raw_decode_policy_leaves_single_sky_and_small_batches_unchanged(self):
        self.assertEqual(screening_raw_refinement_decode_limit(8, 48, 1), 8)
        self.assertEqual(screening_raw_refinement_decode_limit(8, 15, 2), 8)
        self.assertEqual(screening_raw_refinement_decode_limit(
            8, 48, 2, available_memory=12 << 30, available_commit=16 << 30), 8)
        self.assertEqual(screening_raw_refinement_decode_limit(
            8, 48, 2, available_memory=12 << 30, available_commit=16 << 30,
            job_memory_limit=int(3.7 * (1 << 30))), 4)
        self.assertEqual(screening_raw_refinement_decode_limit(
            8, 48, 2, available_memory=4 << 30, available_commit=None), 4)
        self.assertEqual(screening_raw_refinement_decode_limit(
            8, 48, 2, available_memory=3 << 30, available_commit=None), 3)
        self.assertEqual(screening_raw_refinement_decode_limit(
            2, 48, 2, available_memory=3 << 30), 2)
        self.assertEqual(screening_raw_refinement_decode_limit(
            4, 48, 2, available_memory=3 << 30), 3)
        self.assertEqual(screening_raw_refinement_decode_limit(
            8, 48, 2, available_memory=0, available_commit=16 << 30), 3)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="refinement-pipeline-")
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name)
        self.checkpoint = self.source / "checkpoint.json"
        self.calls = {"fast": [], "precise": [], "analysis": [], "neighbors": []}

    def inputs(self, suffixes):
        for index, suffix in enumerate(suffixes):
            (self.source / f"frame_{index:02}{suffix}").touch()

    def run_batch(self, *, same=False, decode_hook=None, analysis_hook=None,
                  save_hook=None, token=None, model=None, tracks=False,
                  worker_counts=(2, 1), raw_decode_limit=None):
        token = token or CancellationToken("analysis", 1)
        output = queue.Queue()
        def image(path, precise=False):
            index = int(path.stem.split("_")[1])
            self.calls["precise" if precise else "fast"].append(index)
            if precise and decode_hook:
                decode_hook(index)
            marker = index + (100 if precise and not same and path.suffix == ".arw" else 0)
            # Keep synthetic pixels in the valid-image region (>1), while
            # retaining the marker used by the scheduling assertions.
            frame = np.full((24, 36, 3), 12, np.uint8)
            frame[0, 0] = marker
            return frame
        def reference(current, neighbors):
            marker = int(current[0, 0, 0])
            self.calls["neighbors"].append((marker, sorted(int(frame[0, 0, 0]) for frame in neighbors)))
            return current, 0.0
        def analyze(current, _reference, **kwargs):
            marker = int(current[0, 0, 0])
            self.calls["analysis"].append(marker)
            if analysis_hook:
                analysis_hook(marker)
            if tracks:
                index = marker % 100
                return [((2 + index * 3, 10), (10 + index * 3, 10), 40)], 1
            return [], 1  # Every frame qualifies for precise review, without geometry fixtures.
        def save(path, payload):
            write_screening_checkpoint(path, payload)
            if save_hook:
                save_hook(payload, token)
        with ExitStack() as stack:
            stack.enter_context(patch("meteor_screening_core.capture_sort_key", side_effect=lambda p: ("", p.name)))
            stack.enter_context(patch("meteor_screening_core.screening_worker_counts", return_value=worker_counts))
            if raw_decode_limit is not None:
                stack.enter_context(patch("meteor_screening_core.screening_raw_refinement_decode_limit",
                                          return_value=raw_decode_limit))
            stack.enter_context(patch("meteor_screening_core.ScreeningInferencePool",
                                      return_value=SimpleNamespace(detect=lambda *_: None)))
            stack.enter_context(patch("meteor_screening_core.screening_fast_preview", side_effect=lambda p, **kw: image(p)))
            stack.enter_context(patch("meteor_screening_core.screening_preview", side_effect=lambda p: image(p, True)))
            stack.enter_context(patch("meteor_composer_core.load_meteor_ranker", return_value=model))
            stack.enter_context(patch("meteor_composer_core.detect_trails", side_effect=analyze))
            stack.enter_context(patch("meteor_screening_core.temporal_reference", side_effect=reference))
            stack.enter_context(patch("pretrained_detection.detection_sky_mask", side_effect=lambda c: np.ones(c.shape[:2], np.uint8)))
            stack.enter_context(patch("meteor_screening_core.source_ridge_proposals", return_value=[]))
            stack.enter_context(patch("meteor_screening_core.write_screening_checkpoint", side_effect=save))
            if tracks:
                stack.enter_context(patch("meteor_screening_core.screening_ridge_shape", return_value={"reject": False}))
                stack.enter_context(patch("meteor_screening_core.merge_screening_proposals", side_effect=lambda trails, *args: trails))
                stack.enter_context(patch("meteor_screening_core.prepare_ml_maps", return_value={}))
                stack.enter_context(patch("meteor_screening_core.classify_screening_proposal", return_value=(40, np.zeros(32), None, None)))
            run_screening_analysis(
                self.source, 1, str(self.source), token, "标准两阶段",
                self.checkpoint, output.put, 1024,
            )
        messages = list(output.queue)
        self.assertFalse([message for message in messages if message[0] == "analysis_error"])
        return messages, load_screening_checkpoint(self.checkpoint)

    def test_decode_and_analysis_overlap_with_complete_temporal_snapshots(self):
        self.inputs([".arw"] * 12)
        first_analysis = threading.Event()
        blocked_decode = []
        def decode(index):
            if index == 5:
                blocked_decode.append(first_analysis.wait(2.0))
        def analyze(marker):
            if marker == 100:
                first_analysis.set()
        messages, saved = self.run_batch(decode_hook=decode, analysis_hook=analyze)
        self.assertEqual(blocked_decode, [True])
        self.assertEqual(len(saved["refined_paths"]), 12)
        self.assertEqual(sorted(self.calls["precise"]), list(range(12)))
        for marker, neighbors in self.calls["neighbors"]:
            index = marker % 100
            offset = 100 if marker >= 100 else 0
            self.assertEqual(neighbors, [other + offset for other in range(max(0, index - 3), min(12, index + 4)) if other != index])
        progress = [message for message in messages if message[0] == "analysis_progress"]
        self.assertTrue(any("首轮总进度" in message[4] for message in progress))
        self.assertTrue(any("精查总进度" in message[4] and "本轮" in message[4] for message in progress))
        self.assertTrue(all(0 <= message[3] <= 100 for message in progress))

    def test_decode_queue_is_bounded_independently_of_sequence_length(self):
        self.inputs([".arw"] * 60)
        counts = {"pending": 0, "peak": 0}
        lock = threading.Lock()
        class MeasuredExecutor(ThreadPoolExecutor):
            def submit(self, function, *args, **kwargs):
                if function.__name__ not in {"_screening_decode_pipeline_task", "timed_decode"}:
                    return super().submit(function, *args, **kwargs)
                with lock:
                    counts["pending"] += 1
                    counts["peak"] = max(counts["peak"], counts["pending"])
                future = super().submit(function, *args, **kwargs)
                def done(_future):
                    with lock:
                        counts["pending"] -= 1
                future.add_done_callback(done)
                return future
        with patch("meteor_screening_core.ThreadPoolExecutor", MeasuredExecutor):
            _, saved = self.run_batch(decode_hook=lambda index: time.sleep(0.002))
        self.assertGreater(counts["peak"], 1)
        self.assertLessEqual(counts["peak"], 7 * (2 + 1))
        self.assertEqual(counts["pending"], 0)
        self.assertEqual(len(saved["refined_paths"]), 60)

    def test_large_raw_refinement_bounds_native_buffers_without_stalling_analysis(self):
        self.inputs([".arw"] * 24)
        lock = threading.Lock()
        state = {"active": 0, "peak": 0, "analysis_while_decoding": False}
        def decode(_index):
            # Stand in for a large LibRaw sensor/postprocess allocation.
            temporary = bytearray(16 << 20)
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.025)
                self.assertEqual(len(temporary), 16 << 20)
            finally:
                with lock:
                    state["active"] -= 1
        def analyze(marker):
            if marker >= 100:
                with lock:
                    state["analysis_while_decoding"] |= state["active"] > 0
        _, saved = self.run_batch(
            decode_hook=decode, analysis_hook=analyze, worker_counts=(6, 6),
            raw_decode_limit=3,
        )
        self.assertEqual(state["peak"], 3)
        self.assertEqual(state["active"], 0)
        self.assertTrue(state["analysis_while_decoding"])
        self.assertEqual(sorted(self.calls["precise"]), list(range(24)))
        self.assertEqual(len(saved["refined_paths"]), 24)

    def test_large_raw_decode_failure_releases_slot_and_resumes(self):
        self.inputs([".arw"] * 24)
        def fail(index):
            if index == 4:
                raise OSError("synthetic native read failure")
        _, saved = self.run_batch(decode_hook=fail, worker_counts=(6, 6), raw_decode_limit=3)
        self.assertEqual(saved["stage"], "refine")
        self.assertEqual(sorted(self.calls["precise"]), list(range(24)))
        self.assertLess(len(saved["refined_paths"]), 24)
        _, saved = self.run_batch(worker_counts=(6, 6), raw_decode_limit=3)
        self.assertEqual(saved["stage"], "completed")
        self.assertEqual(len(saved["refined_paths"]), 24)

    def test_large_raw_cancellation_does_not_drain_waiting_decodes(self):
        self.inputs([".arw"] * 24)
        token = CancellationToken("analysis", 1)
        def decode(_index):
            time.sleep(0.03)
        def analyze(marker):
            if marker >= 100:
                token.cancel()
        messages, saved = self.run_batch(
            decode_hook=decode, analysis_hook=analyze,
            token=token, worker_counts=(6, 6), raw_decode_limit=3,
        )
        self.assertFalse(any(message[0] == "analysis_finished" for message in messages))
        self.assertLess(len(self.calls["precise"]), 24)
        self.assertNotEqual(saved["stage"], "completed")

    def test_original_jpg_and_tiff_skip_duplicate_decode_and_analysis(self):
        self.inputs([".jpg", ".tif", ".jpg", ".tif", ".jpg", ".tif", ".jpg"])
        _, saved = self.run_batch()
        self.assertEqual(self.calls["precise"], [])
        self.assertEqual(len(self.calls["analysis"]), 7)
        self.assertEqual(len(saved["refined_paths"]), 7)

    def test_raw_identical_pixels_are_reused_only_after_all_neighbors_verified(self):
        self.inputs([".arw"] * 7)
        _, saved = self.run_batch(same=True)
        self.assertEqual(sorted(self.calls["precise"]), list(range(7)))
        self.assertEqual(len(self.calls["analysis"]), 7)
        self.assertEqual(len(saved["refined_paths"]), 7)

    def test_mixed_format_neighbor_prevents_unsafe_original_shortcut(self):
        self.inputs([".jpg", ".tif", ".arw", ".jpg", ".tif", ".jpg", ".tif"])
        _, saved = self.run_batch()
        self.assertEqual(len(self.calls["analysis"]), 13)
        self.assertEqual(len(saved["refined_paths"]), 7)

    def test_failed_decode_does_not_mark_affected_targets_refined_and_can_resume(self):
        self.inputs([".arw"] * 7)
        def fail(index):
            if index == 2:
                raise OSError("synthetic raw read failure")
        _, saved = self.run_batch(decode_hook=fail)
        self.assertEqual(saved["stage"], "refine")
        self.assertEqual(saved["refined_paths"], [str(self.source / "frame_06.arw")])
        self.assertEqual(len(saved["results"]), 7)
        self.calls["analysis"].clear()
        _, saved = self.run_batch()
        self.assertEqual(saved["stage"], "completed")
        self.assertEqual(saved["refine_errors"], [])
        self.assertEqual(len(saved["refined_paths"]), 7)
        self.assertEqual(len(self.calls["analysis"]), 6)

    def test_failed_analysis_keeps_first_result_and_resumes_failed_target(self):
        self.inputs([".arw"] * 7)
        def fail(marker):
            if marker == 102:
                raise RuntimeError("synthetic native failure")
        _, saved = self.run_batch(analysis_hook=fail)
        failed = str(self.source / "frame_02.arw")
        self.assertNotIn(failed, saved["refined_paths"])
        self.assertEqual(len(saved["results"]), 7)
        self.assertEqual(self.calls["analysis"].count(102), 2)
        self.calls["analysis"].clear()
        _, saved = self.run_batch()
        self.assertEqual(self.calls["analysis"], [102])
        self.assertEqual(saved["stage"], "completed")

    def test_cancel_refinement_keeps_successes_and_resumes_remaining(self):
        self.inputs([".arw"] * 8)
        def cancel(payload, token):
            if payload["stage"] == "refine" and len(payload["refined_paths"]) == 2:
                token.cancel()
        messages, saved = self.run_batch(save_hook=cancel)
        self.assertFalse(any(message[0] == "analysis_finished" for message in messages))
        self.assertEqual(len(saved["refined_paths"]), 2)
        self.calls["analysis"].clear()
        _, saved = self.run_batch()
        self.assertEqual(len(self.calls["analysis"]), 6)
        self.assertEqual(saved["stage"], "completed")

    def test_model_change_invalidates_explicit_resume(self):
        self.inputs([".arw"] * 4)
        self.run_batch()
        self.calls["analysis"].clear()
        _, saved = self.run_batch(model={"test_model_revision": 2})
        self.assertEqual(len(self.calls["analysis"]), 8)
        self.assertEqual(saved["model_signature"], screening_model_signature({"test_model_revision": 2}))

    def test_unsigned_checkpoint_is_retained_without_automatic_resume(self):
        self.inputs([".arw"] * 4)
        _, saved = self.run_batch()
        saved.pop("model_signature")
        write_screening_checkpoint(self.checkpoint, saved)
        before = self.checkpoint.read_bytes()
        with patch("meteor_composer_core.load_meteor_ranker", return_value=None):
            self.assertIsNone(inspect_screening_checkpoint(self.checkpoint, self.source, "标准两阶段"))
        self.assertEqual(self.checkpoint.read_bytes(), before)

    def test_failure_resume_preserves_temporal_aircraft_evidence(self):
        self.inputs([".arw"] * 3)
        # Keep all three passes on the checkpoint path; a warm raw-result cache
        # would skip the injected precise failure entirely.
        with patch("persistent_cache.get_cache", return_value=None):
            messages, baseline = self.run_batch(tracks=True)
            expected = [result.candidates for result in next(m for m in messages if m[0] == "analysis_finished")[3]]
            self.assertEqual(expected, [[], [], []])
            self.checkpoint.unlink()
            def fail(marker):
                if marker == 101:
                    raise RuntimeError("one precise frame needs retry")
            messages, saved = self.run_batch(tracks=True, analysis_hook=fail)
            self.assertEqual(saved["stage"], "refine")
            self.assertEqual([len(result["candidates"]) for result in saved["results"]], [1, 1, 1])
            self.assertEqual([result.candidates for result in next(m for m in messages if m[0] == "analysis_finished")[3]], expected)
            messages, saved = self.run_batch(tracks=True)
            actual = [result.candidates for result in next(m for m in messages if m[0] == "analysis_finished")[3]]
            self.assertEqual(actual, expected)
            self.assertEqual(saved["stage"], "completed")
            # The checkpoint intentionally retains unsuppressed frame proposals so
            # a changed sequence can recompute temporal rejection from raw evidence.
            self.assertEqual([len(result["candidates"]) for result in saved["results"]], [1, 1, 1])

    def test_actual_decoder_openmp_limit_is_one_and_restored(self):
        def omp_limits():
            return {item["filepath"]: item["num_threads"] for item in threadpool_info() if item["user_api"] == "openmp"}
        def worker():
            before = omp_limits()
            during = screening_decode_task(omp_limits)
            return before, during, omp_limits()
        original = omp_limits()
        if not original:
            self.skipTest("This platform has no loaded OpenMP runtime")
        with threadpool_limits(limits=1, user_api="openmp"), ThreadPoolExecutor(max_workers=2) as executor:
            samples = [future.result() for future in [executor.submit(worker), executor.submit(worker)]]
        self.assertEqual(omp_limits(), original)
        for before, during, after in samples:
            self.assertTrue(before)
            self.assertTrue(all(value == 1 for value in during.values()))
            self.assertEqual(before, after)

    def test_pipeline_decoder_reuses_thread_limit_and_batch_restores_it(self):
        def omp_limits():
            return {item["filepath"]: item["num_threads"] for item in
                    threadpool_info() if item["user_api"] == "openmp"}
        original = omp_limits()
        if not original:
            self.skipTest("This platform has no loaded OpenMP runtime")
        with threadpool_limits(limits=1, user_api="openmp"), ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(_screening_decode_pipeline_task, omp_limits).result()
            second = executor.submit(_screening_decode_pipeline_task, omp_limits).result()
            self.assertEqual(first, second)
            self.assertTrue(all(value == 1 for value in first.values()))
        self.assertEqual(omp_limits(), original)

    def test_windows_module_enumeration_error_does_not_mark_source_unreadable(self):
        with patch("meteor_screening_core.threadpool_limits", side_effect=OSError("GetModuleFileNameEx failed")):
            with ThreadPoolExecutor(max_workers=1) as executor:
                image = executor.submit(_screening_decode_pipeline_task,
                                        lambda: np.full((4, 5, 3), 19, np.uint8)).result()
        self.assertEqual(image.shape, (4, 5, 3))
        self.assertEqual(int(image[0, 0, 0]), 19)


if __name__ == "__main__":
    unittest.main()
