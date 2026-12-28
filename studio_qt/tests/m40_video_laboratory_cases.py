"""Focused M4.0 video and laboratory equivalence tests."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import tifffile

from background_tasks import CancellationToken
from laboratory import run_experiment
from video_clip_export import export_ranges
from video_encoding import h264_arguments
from video_keyframes import plan_keyframe_cuts, probe_json, supports_sequential_refinement
from video_meteor_core import (analyze_video, ffmpeg_executable, ffmpeg_subprocess_flags,
                               ffprobe_executable, line_metrics, probe_video, read_video_frame, render_video)


def full_frame_metrics(temporal, spatial, allowed, raw):
    x1, y1, x2, y2 = map(float, raw)
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 8.:
        return -1., length
    core = np.zeros_like(temporal, dtype=np.uint8)
    wide = np.zeros_like(core)
    points = (round(x1), round(y1)), (round(x2), round(y2))
    cv2.line(core, *points, 255, 3, cv2.LINE_AA)
    cv2.line(wide, *points, 255, 11, cv2.LINE_AA)
    inside = core > 32
    if not inside.any() or float(np.mean(allowed[inside])) < .92:
        return -1., length
    sides = (wide > 32) & ~inside & (allowed > 0)
    core_t = float(np.mean(temporal[inside]))
    side_t = float(np.mean(temporal[sides])) if sides.any() else 0.
    core_s = float(np.mean(spatial[inside]))
    side_s = float(np.mean(spatial[sides])) if sides.any() else 0.
    contrast_t = max(0., core_t - .40 * side_t)
    contrast_s = max(0., core_s - .55 * side_s)
    diffuse = side_t > .75 * core_t and side_s > .8 * core_s
    if core_t < 4. or contrast_t < contrast_s * .25 or diffuse:
        return -1., length
    return (contrast_t + contrast_s * .30) * math.sqrt(length), length


class VideoROICases(unittest.TestCase):
    def test_diffuse_glow_is_rejected_and_a_narrow_line_survives(self):
        shape = (119, 209)
        allowed = np.full(shape, 255, dtype=np.uint8)
        line = (18., 25., 115., 95.)
        diffuse = np.full(shape, 25., dtype=np.float32)
        self.assertEqual(line_metrics(diffuse, diffuse, allowed, line)[0], -1.)
        narrow = np.zeros(shape, dtype=np.float32)
        cv2.line(narrow, (18, 25), (115, 95), 25., 3)
        self.assertGreater(line_metrics(narrow, narrow, allowed, line)[0], 25.)
        self.assertEqual(line_metrics(narrow, narrow, allowed, line),
                         full_frame_metrics(narrow, narrow, allowed, line))

    def test_lines_exactly_match_full_frame_and_order(self):
        rng = np.random.default_rng(504)
        h, w = 119, 209
        spatial = rng.uniform(0, 8, size=(h, w)).astype(np.float32)
        allowed = np.full((h, w), 255, dtype=np.uint8)
        allowed[101:, :] = 0
        allowed[:15, 14:18] = 0
        lines = [(-20, 0, w + 10, 0), (w - 1, -15, w - 1, h + 8), (31, 45, 42, 53),
                 (-8, 1, w + 1, h - 1), (3, 100, 99, 104), (0, 0, 0, 7.99)]
        lines.extend(rng.uniform((-24, -24, -24, -24), (w+24, h+24, w+24, h+24), size=(1000, 4)))
        for brightness in (3.9999, 4.0001, 25.0):
            temporal = rng.uniform(brightness - .00001, brightness + .00001, size=(h, w)).astype(np.float32)
            expected = [full_frame_metrics(temporal, spatial, allowed, line) for line in lines]
            actual = [line_metrics(temporal, spatial, allowed, line) for line in lines]
            self.assertEqual(expected, actual)
            self.assertEqual(sorted(range(len(expected)), key=expected.__getitem__),
                             sorted(range(len(actual)), key=actual.__getitem__))

    def test_both_scans_keep_event_scores_and_eliminate_second_decoder(self):
        if ffprobe_executable() is None:
            self.skipTest("FFprobe 不可用，保留原有逐帧定位路径")
        with TemporaryDirectory() as folder:
            source = Path(folder) / "meteors.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
            self.assertTrue(writer.isOpened())
            for frame in range(38):
                pixels = np.full((240, 320, 3), 15, np.uint8)
                if frame in {0, 10, 20, 29}:
                    cv2.line(pixels, (22, 34 + frame), (113, 84 + frame), (241, 233, 255), 2, cv2.LINE_AA)
                writer.write(pixels)
            writer.release()
            import video_meteor_core as core
            old_refine = core.refine_event_frames_with_pretrained
            def no_cache(source, clean, candidates, ignore, _proxies, **options):
                return old_refine(source, clean, candidates, ignore, **options)
            with patch("pretrained_detection.detection_sky_mask", return_value=None), patch(
                    "pretrained_detection.detect_pretrained",
                    return_value=[((22, 34), (113, 84), 90.)]):
                with patch.object(core, "line_metrics", full_frame_metrics), patch.object(
                        core, "refine_event_frames_with_pretrained", side_effect=no_cache), patch.object(
                        cv2, "VideoCapture", wraps=cv2.VideoCapture) as baseline:
                    expected = analyze_video(source, None, 0, lambda *_: None, use_gpu=False)[1]
                with patch.object(cv2, "VideoCapture", wraps=cv2.VideoCapture) as optimized:
                    actual = analyze_video(source, None, 0, lambda *_: None, use_gpu=False)[1]
            self.assertTrue(expected)
            self.assertEqual(expected, actual)
            self.assertEqual(baseline.call_count, 3)
            self.assertEqual(optimized.call_count, 2)


class VideoExportCases(unittest.TestCase):
    def setUp(self):
        self.ffmpeg, self.ffprobe = ffmpeg_executable(), ffprobe_executable()
        if not self.ffmpeg or not self.ffprobe:
            self.skipTest("FFmpeg 和 FFprobe 不可用")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "video.mov"
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=25",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "5", "-c:v", "libx264",
                        "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-c:a", "pcm_s16le",
                        str(self.source)], check=True, creationflags=ffmpeg_subprocess_flags())
        self.info = probe_video(self.source)

    def test_keyframe_copy_matches_preview_and_original_pixels(self):
        cuts, audio = plan_keyframe_cuts(self.ffprobe, self.source, [(29, 59)], self.info.fps)
        self.assertEqual([(cut.start, cut.end, cut.packets) for cut in cuts], [(1., 3., 50)])
        self.assertEqual(audio, ("pcm_s16le",))
        paths = export_ranges(self.source, self.folder / "copy", self.info, [], lambda *_: None,
                              before_seconds=0, after_seconds=0, source_ranges=[(29, 59)],
                              keyframe_copy=True, expected_cuts=cuts)
        target = paths[0]
        streams = probe_json(self.ffprobe, target, "-show_streams")["streams"]
        self.assertEqual([item["codec_name"] for item in streams], ["h264", "aac"])
        self.assertEqual(probe_video(target).frames, 50)
        for offset in (0, 49):
            np.testing.assert_array_equal(read_video_frame(self.source, 25 + offset), read_video_frame(target, offset))

    def test_discontinuous_timeline_uses_existing_refinement_reads(self):
        source = self.folder / "variable.mp4"
        constant = self.folder / "variable_input.avi"
        writer = cv2.VideoWriter(str(constant), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
        self.assertTrue(writer.isOpened())
        for frame in range(45):
            image = np.full((240, 320, 3), 18, dtype=np.uint8)
            if frame == 21:
                cv2.line(image, (54, 63), (105, 89), (242, 220, 230), 2, cv2.LINE_AA)
            writer.write(image)
        writer.release()
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(constant),
                        "-vf", "setpts=PTS+gte(N\\,16)", "-fps_mode", "vfr", "-c:v", "libx264",
                        str(source)], check=True, creationflags=ffmpeg_subprocess_flags())
        self.assertFalse(supports_sequential_refinement(self.ffprobe, source, probe_video(source)))
        import video_meteor_core as core
        seen = []
        def refine(_source, _clean, candidates, _ignore, proxies, **_options):
            seen.append(proxies)
            return candidates
        with patch("pretrained_detection.detection_sky_mask", return_value=None), patch.object(
                core, "refine_event_frames_with_pretrained", side_effect=refine):
            _, events = analyze_video(source, None, 0., lambda *_: None, use_gpu=False)
        self.assertIn(21, [event.frame for event in events])
        self.assertEqual(seen, [{}])

    def test_nvenc_failure_reuses_render_inputs_and_cancellation_stops_retry(self):
        calls = []
        def arguments(quality, bitrate, nvenc, **kwargs):
            calls.append(nvenc)
            return ["-c:v", "invalid_test_encoder"] if nvenc else h264_arguments(quality, bitrate, nvenc, **kwargs)
        with patch("video_encoding.supports_nvenc", return_value=True), patch(
                "video_encoding.h264_arguments", side_effect=arguments):
            destination = self.folder / "retry.mp4"
            output = render_video(self.source, destination, self.info, [], 1., False, lambda *_: None, use_nvenc=True)
            self.assertEqual(output, destination)
            self.assertEqual(probe_video(output).frames, self.info.frames)
            self.assertEqual(calls, [True, False])
            cancel = Event()
            cancel.set()
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "任务已取消"):
                render_video(self.source, self.folder / "cancel.mp4", self.info, [], 1., False,
                             lambda *_: None, use_nvenc=True, cancel_event=cancel)
            self.assertNotIn(False, calls)
            self.assertFalse((self.folder / "cancel.mp4").exists())


class LaboratoryCases(unittest.TestCase):
    def test_parallel_stack_preserves_order_and_16_bit_values(self):
        rng = np.random.default_rng(87)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            original = []
            for index, channels in enumerate((3, 3, 4, 3, 4, 3)):
                pixels = rng.integers(0, 65536, size=(96, 130, channels), dtype=np.uint16)
                path = root / f"{index}.tif"
                tifffile.imwrite(path, pixels, photometric="rgb",
                                 extrasamples=["unassalpha"] if channels == 4 else None)
                paths.append(path)
                original.append(pixels if channels == 4 else np.pad(
                    pixels, ((0, 0), (0, 0), (0, 1)), constant_values=65535))
            running = original[0].astype(np.float32)
            for index, pixels in enumerate(original[1:], 2):
                running += (pixels.astype(np.float32) - running) / index
            for mode, expected in (("mean", np.rint(running).astype(np.uint16)),
                                   ("trails", np.maximum.reduce(original))):
                output = run_experiment(paths, root / "output", mode, CancellationToken("m40-lab", 1),
                                        allow_alpha=True, max_workers=3)
                np.testing.assert_array_equal(tifffile.imread(output / "result.tif"), expected)

    def test_quick_and_exact_reports_keep_precision_separate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = Image.fromarray(np.full((1900, 2700, 3), 175, dtype=np.uint8))
            source = root / "wide.jpg"
            image.save(source)
            for precision in ("quick", "exact"):
                output = run_experiment([source], root / "output", "quality",
                                        CancellationToken("m40-lab", 1), quality_precision=precision)
                with (output / "quality.csv").open(encoding="utf-8-sig", newline="") as stream:
                    row, = csv.DictReader(stream)
                self.assertEqual(row["precision"], precision)
                self.assertEqual(row["pixel_source"], "jpeg_reduced" if precision == "quick" else "original")
                self.assertEqual(int(row["width"]), 1350 if precision == "quick" else 2700)


if __name__ == "__main__":
    unittest.main()
