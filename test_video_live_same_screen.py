"""Focused regression for reviewed live-footage same-screen extraction."""
import tempfile
import unittest
import copy
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np

from video_live_same_screen import (list_selected_tracks, prepare_live_same_screen,
                                    live_same_screen_timing, live_same_screen_offsets,
                                    onset_range_frames, SameScreenBackgroundTooShort,
                                    candidate_is_retained, manual_candidate_spans, retained_candidate_span,
                                    render_selected_same_screen, snap_live_background_bounds,
                                    _corridor, _layer, _margin_frame_count, ONSET_DENSITY_PRESETS)
from video_playback_plan import build_playback_plan
from video_meteor_core import EventSettings, VideoInfo, same_clip_frame


class LiveSameScreenTest(unittest.TestCase):
    @staticmethod
    def _background_case():
        from studio_qt.live_video_review import intervals_for_export
        from studio_qt.video_project import initial_live_video

        info = VideoInfo(192, 108, 25., 160, 6.4)
        state = initial_live_video()
        state["merge_nearby"] = False
        state["buffer_seconds"] = .12
        tracks = [(10, 20), (40, 50), (60, 70), (67, 78), (130, 144), (95, 110)]
        state["scan"]["candidates"] = [{"frame": first, "last_frame": end - 1, "accepted": index != 5,
                                         "decision": "exclude" if index == 5 else "meteor",
                                         "lines": [[.1, .25 + .07 * index, .6, .25 + .07 * index]]}
                                        for index, (first, end) in enumerate(tracks)]
        return state["scan"], info, intervals_for_export(state, info)

    def test_background_majority_snaps_to_real_track_buffers_with_symmetric_ties(self):
        project, info, buffers = self._background_case()

        def snap(start, end):
            result = snap_live_background_bounds(project, 1, info, (start, end), buffer_intervals=buffers)
            self.assertEqual(snap_live_background_bounds(project, 1, info, result["source_bounds"],
                                                        buffer_intervals=buffers), result)
            return result["source_bounds"], result["native_indices"]

        self.assertEqual(snap(16, 64), ((23, 57), ()))
        self.assertEqual(snap(15, 65), ((23, 57), ()))
        self.assertEqual(snap(14, 66), ((7, 81), (0, 2, 3)))
        self.assertEqual(snap(45, 45), ((40, 50), ()))
        self.assertEqual(snap(20, 119), ((23, 119), (2, 3)))  # Excluded #6 never becomes native.

    def test_manual_onset_is_independent_of_random_window_and_native_takes_precedence(self):
        project, info, buffers = self._background_case()
        snapped = snap_live_background_bounds(project, 1, info, (15, 85), buffer_intervals=buffers)
        kwargs = dict(background_bounds=snapped["source_bounds"], native_indices=snapped["native_indices"],
                      onset_min_seconds=.0, onset_max_seconds=.2, onset_density="early")
        plan = live_same_screen_timing(project, [1, 2, 4], 1, info,
                                      manual_onsets={2: 44., 4: 1.5}, **kwargs)
        self.assertEqual(plan["native_indices"], (2, 3))
        self.assertEqual(plan["overlay_indices"], (4,))
        self.assertEqual(plan["manual_onsets"], {4: 38})
        self.assertEqual(plan["manual_outside_random"], (4,))
        self.assertEqual(plan["overlay_offsets"][1] + plan["onset"], 38)
        late = live_same_screen_timing(project, [1, 2, 4], 1, info, manual_onsets={4: 2.}, **kwargs)
        self.assertEqual(late["output_frames"], plan["output_frames"])
        self.assertEqual(late["rendered_overlay_indices"], (4,))
        self.assertEqual(late["manual_onset_warnings"][4]["after_seconds"], .08)
        self.assertEqual(late["manual_onset_warnings"][4]["outside_random_after_seconds"], 1.8)
        all_native = live_same_screen_timing(project, [1], 1, info, manual_onsets={2: 44.}, **kwargs)
        self.assertEqual(all_native["overlay_offsets"], {})

    def test_outside_manual_tracks_keep_timing_and_only_intersecting_frames_render(self):
        width, height, fps = 160, 96, 10
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "manual-boundaries.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            self.assertTrue(writer.isOpened())
            spans = [(8, 12, 15), (30, 34, 38), (43, 47, 57), (55, 59, 76)]
            try:
                for frame in range(66):
                    picture = np.full((height, width, 3), 23, np.uint8)
                    for begin, end, y in spans:
                        if begin <= frame < end:
                            cv2.line(picture, (20 + 18 * (frame - begin), y),
                                     (37 + 18 * (frame - begin), y), (220, 230, 245), 2)
                    writer.write(picture)
            finally:
                writer.release()
            project = {"video_path": str(source), "candidates": [
                {"frame": start, "last_frame": end - 1, "accepted": True,
                 "lines": [[20 / (width - 1), y / (height - 1), 91 / (width - 1), y / (height - 1)]]}
                for start, end, y in spans]}
            info = VideoInfo(width, height, fps, 66, 6.6)
            options = dict(background_bounds=(4, 24), onset_min_seconds=.2, onset_max_seconds=.7,
                           manual_onsets={1: -10., 2: -.2, 3: 1.8})
            numbers = [0, 1, 2, 3]
            timing = live_same_screen_timing(project, numbers, 0, info, **options)
            self.assertEqual(timing["overlay_indices"], (1, 2, 3))
            self.assertEqual(timing["manual_onsets"], {1: -100, 2: -2, 3: 18})
            self.assertEqual(timing["rendered_overlay_indices"], (2, 3))
            self.assertEqual(timing["output_frames"], 20)
            self.assertEqual(timing["manual_onset_warnings"][2]["before_seconds"], .2)
            self.assertEqual(timing["manual_onset_warnings"][3]["after_seconds"], .2)
            self.assertFalse(timing["manual_onset_warnings"][1]["visible"])

            batches = []
            info, clips, _, suppressed = prepare_live_same_screen(project, numbers, 0, **options,
                preview_batch=lambda info, clips, _, plan, ready, total: batches.append((clips, plan)))
            self.assertEqual([clip.track_index for clip in clips], [0, 2, 3])
            self.assertTrue(any(len(partial) > 1 for partial, _ in batches))
            for partial, plan in batches + [(clips, timing)]:
                for position, clip in enumerate(partial[1:], 1):
                    self.assertEqual(plan["render_overlay_offsets"][position] + timing["onset"],
                                     timing["manual_onsets"][clip.track_index])
            output = Path(folder) / "manual-boundaries-out.mp4"
            render_selected_same_screen(project, numbers, 0, output, **options)
            rendered = cv2.VideoCapture(str(output))
            lit = {38: [], 57: [], 76: []}
            try:
                for frame in range(20):
                    ok, pixels = rendered.read()
                    self.assertTrue(ok)
                    for row, indexes in lit.items():
                        if np.max(pixels[row, 15:100]) > 100:
                            indexes.append(frame)
                self.assertFalse(rendered.read()[0])
            finally:
                rendered.release()
            self.assertEqual(lit, {38: [], 57: [0, 1], 76: [18, 19]})
            automatic = {key: value for key, value in options.items() if key != "background_bounds"}
            auto_end = live_same_screen_timing(project, [0, 1], 0, info, **automatic)["source_end"]
            self.assertLess(auto_end, 30)

            # A native event is painted from the original footage. Its measured
            # hit evidence must not enter either the overlay or suppression schedule.
            source_only = dict(background_bounds=(4, 34), native_indices=(1,))
            _, original, _, suppressed = prepare_live_same_screen(project, [0, 1], 0, **source_only)
            self.assertEqual(original[0].preview_native_tracks, ())
            self.assertFalse(suppressed)
            _, interactive, _, suppressed = prepare_live_same_screen(project, [0, 1], 0,
                                                                       preview_track_hits=True, **source_only)
            self.assertEqual(len(interactive), 1)
            self.assertFalse(suppressed)
            native, = interactive[0].preview_native_tracks
            self.assertEqual(native.track_index, 1)
            self.assertEqual([layer.frame for layer in native.layers], [30, 31, 32, 33])
            self.assertTrue(all(np.max(layer.residual) > 100 for layer in native.layers))

    def test_native_only_export_keeps_camera_pixels_and_manual_onset_returns_when_clipped_out(self):
        width, height = 192, 108
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "native.mp4"
            output = Path(folder) / "combined.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (width, height))
            self.assertTrue(writer.isOpened())
            for frame in range(56):
                picture = np.full((height, width, 3), 24, np.uint8)
                if 20 <= frame < 24:
                    cv2.line(picture, (35, 50), (90, 50), (210, 220, 230), 3)
                if 32 <= frame < 36:
                    cv2.line(picture, (45, 62), (100, 62), (130, 155, 180), 3)
                writer.write(picture)
            writer.release()
            rows = [{"frame": start, "last_frame": start + 3, "accepted": True,
                     "lines": [[.18, y / (height - 1), .53, y / (height - 1)]]}
                    for start, y in ((20, 50), (32, 62))]
            project = {"video_path": str(source), "candidates": rows}
            info = VideoInfo(width, height, 25., 56, 56 / 25)
            cache = {}
            chosen = snap_live_background_bounds(project, 0, info, (10, 35))
            shorter = snap_live_background_bounds(project, 0, info, (10, 34))
            self.assertEqual(chosen["source_bounds"], (10, 36))
            self.assertEqual(shorter["source_bounds"], (10, 32))
            render_selected_same_screen(project, [0, 1], 0, output, layer_cache=cache,
                                        background_bounds=chosen["source_bounds"], native_indices=chosen["native_indices"],
                                        manual_onsets={1: .16})
            self.assertNotIn(1, cache.get("selected", {}))
            reader = cv2.VideoCapture(str(output))
            try:
                self.assertEqual(int(reader.get(cv2.CAP_PROP_FRAME_COUNT)), 26)
                peaks = []
                for _ in range(26):
                    ok, picture = reader.read()
                    self.assertTrue(ok)
                    peaks.append(int(picture[62, 70].min()))
                self.assertEqual([index for index, value in enumerate(peaks) if value > 90], [22, 23, 24, 25])
            finally:
                reader.release()
            options = dict(background_bounds=shorter["source_bounds"], native_indices=shorter["native_indices"],
                           manual_onsets={1: .16})
            info, clips, _, suppressed = prepare_live_same_screen(project, [0, 1], 0, layer_cache=cache, **options)
            timing = live_same_screen_timing(project, [0, 1], 0, info, **options)
            plan = build_playback_plan(info, clips, clips[0].start_frame, suppressed,
                                       base_source_bounds=shorter["source_bounds"], overlay_offsets=timing["overlay_offsets"])
            self.assertEqual(timing["manual_onsets"], {1: 4})
            self.assertEqual(sorted(plan.overlay_schedule), [age - plan.onset for age in range(4, 8)])
            self.assertIn(1, cache["selected"])

            density = ((0., 0.), (.10, 0.), (.14, 1.), (.22, 0.), (1., 0.))
            random_options = dict(background_bounds=shorter["source_bounds"], onset_min_seconds=0.,
                                  onset_max_seconds=.5, onset_density=density)
            timing = live_same_screen_timing(project, [0, 1], 0, info, **random_options)
            onset = timing["onset"] + timing["overlay_offsets"][1]
            self.assertEqual(onset, 1)
            planned = build_playback_plan(info, clips, clips[0].start_frame, suppressed,
                                          overlay_offsets=timing["overlay_offsets"],
                                          base_source_bounds=shorter["source_bounds"])
            self.assertEqual(sorted(planned.overlay_schedule), [age - planned.onset for age in range(1, 5)])
            custom_output = Path(folder) / "custom-density.mp4"
            render_selected_same_screen(project, [0, 1], 0, custom_output, layer_cache=cache, **random_options)
            reader = cv2.VideoCapture(str(custom_output))
            try:
                visible = []
                for frame in range(timing["output_frames"]):
                    ok, picture = reader.read()
                    self.assertTrue(ok)
                    if int(picture[62, 70].min()) > 90:
                        visible.append(frame)
                self.assertEqual(visible, [1, 2, 3, 4])
            finally:
                reader.release()

    def test_incremental_extraction_reuses_unchanged_tracks_and_invalidates_real_dependencies(self):
        width, height = 192, 108
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "tracks.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (width, height))
            self.assertTrue(writer.isOpened())
            trajectories = ((12, 28), (41, 51), (82, 76))
            for frame in range(125):
                picture = np.full((height, width, 3), 23, np.uint8)
                for first, y in trajectories:
                    if first <= frame < first + 6:
                        x = 28 + 7 * (frame - first)
                        cv2.line(picture, (x, y), (x + 16, y), (175, 190, 215), 3)
                writer.write(picture)
            writer.release()
            rows = [{"frame": first, "last_frame": first + 5, "accepted": True,
                     "lines": [[.145, y / (height - 1), .42, y / (height - 1)]]}
                    for first, y in trajectories]
            project = {"video_path": str(source), "candidates": rows}
            cache = {}
            bounds = (5, 36)

            def prepare(indices, source_project=project, layers=cache, **keep):
                return prepare_live_same_screen(source_project, indices, 0, layer_cache=layers,
                                                background_bounds=bounds, **keep)

            def assert_layers_match(warm, cold):
                for warm_clip, cold_clip in zip(warm, cold, strict=True):
                    for field in ("layers", "margin_layers", "native_removal_layers"):
                        for first, second in zip(getattr(warm_clip, field) or (), getattr(cold_clip, field) or (),
                                                 strict=True):
                            self.assertEqual((first.frame, first.x0, first.y0, first.x1, first.y1),
                                             (second.frame, second.x0, second.y0, second.x1, second.y1))
                            np.testing.assert_array_equal(first.residual, second.residual)

            prepare([0, 1])
            self.assertEqual(cache["stats"]["extracted_tracks"], 2)
            first_layers = dict(cache["selected"])
            with patch("video_live_same_screen._layer", wraps=_layer) as layer:
                _, warm, _, _ = prepare([0, 1, 2])
            self.assertTrue(layer.call_args_list)
            self.assertTrue(all(call.args[0] >= 76 for call in layer.call_args_list))
            self.assertEqual((cache["stats"]["reused_tracks"], cache["stats"]["extracted_tracks"]), (2, 1))
            self.assertIs(warm[0], first_layers[0])
            self.assertIs(warm[1].layers, first_layers[1].layers)
            _, cold, _, _ = prepare([0, 1, 2], layers={})
            assert_layers_match(warm, cold)
            prepare([0, 1])
            with patch("video_live_same_screen._CachedFrameReader", side_effect=AssertionError("decoded cache")):
                prepare([0, 1, 2])
            self.assertEqual((cache["stats"]["reused_tracks"], cache["stats"]["decoded_frames"]), (3, 0))

            changed = copy.deepcopy(project)
            changed["candidates"].append({"frame": 105, "last_frame": 106, "accepted": False,
                                          "lines": [[.18, .1, .5, .1]]})
            prepare([0, 1, 2], changed)
            self.assertEqual(cache["stats"]["extracted_tracks"], 0)
            changed["candidates"][-1].update(frame=47, last_frame=47)
            _, warm, _, _ = prepare([0, 1, 2], changed)
            self.assertEqual((cache["stats"]["reused_tracks"], cache["stats"]["extracted_tracks"]), (2, 1))
            _, cold, _, _ = prepare([0, 1, 2], changed, layers={})
            assert_layers_match(warm, cold)

            answers = dict(cache)
            needs_extraction = copy.deepcopy(changed)
            needs_extraction["candidates"][2]["lines"][0][0] += .01
            cancel = Event()
            with self.assertRaisesRegex(RuntimeError, "已取消"):
                prepare([0, 1, 2], needs_extraction, cancel_event=cancel,
                        progress=lambda percent, _text: cancel.set() if percent > 0 else None)
            self.assertTrue(all(cache[key] is value for key, value in answers.items()))

    def test_uneven_density_integrates_time_width_and_keeps_legacy_arrivals(self):
        from video_live_same_screen import _density_integral, normalize_onset_density, onset_density_points

        curve = [[0, 0], [.12, 0], [.2, 1], [.3, 0], [1, 0]]
        weight = _density_integral(normalize_onset_density(curve))
        self.assertAlmostEqual(weight(.16), .01)
        self.assertAlmostEqual(weight(.25), .0775)
        self.assertAlmostEqual(weight(1.), .09)
        rows = [{"frame": 100 + 6 * index, "last_frame": 103 + 6 * index, "accepted": True,
                 "lines": [[.15, .2, .35, .4]]} for index in range(41)]
        project = {"candidates": rows}
        info = VideoInfo(1920, 1080, 25., 800, 32.)
        options = dict(background_bounds=(80, 230), onset_min_seconds=.4, onset_max_seconds=4.8)

        def timing(value):
            return live_same_screen_timing(project, list(range(41)), 0, info, onset_density=value, **options)

        result = timing(curve)
        onsets = [offset + result["onset"] for offset in result["overlay_offsets"].values()]
        self.assertGreaterEqual(min(onsets), 23)
        self.assertLessEqual(max(onsets), 43)
        self.assertEqual(result, timing(json.loads(json.dumps(curve))))
        for preset in ONSET_DENSITY_PRESETS:
            self.assertEqual(timing(preset), timing(onset_density_points(preset)))
        for invalid in ([[0, 0], [1, 0]], [[.1, .1], [1, 1]], [[0, 1], [.43, .5], [.42, .7], [1, 1]],
                        [[0, 0], [1, float('inf')]], [[0, True], [1, .2]]):
            with self.assertRaises(ValueError):
                timing(invalid)

    def test_density_presets_stratify_and_reproduce_by_track_identity(self):
        rows = [{"frame": 100 + 5 * index, "last_frame": 102 + 5 * index,
                 "accepted": True, "lines": [[.2, .4, .6, .4]]} for index in range(501)]
        project = {"candidates": rows}
        info = VideoInfo(160, 96, 25.0, 10000, 400.0)
        selected = list(range(len(rows)))

        def onsets(density, selection=selected, minimum=0, maximum=4):
            timing = live_same_screen_timing(project, selection, 0, info, background_bounds=(0, 230),
                                             onset_min_seconds=minimum, onset_max_seconds=maximum,
                                             onset_density=density)
            return {index: timing["onset"] + timing["overlay_offsets"][position]
                    for position, index in enumerate(selection[1:], start=1)}

        modes = {mode: np.array(list(onsets(mode).values())) for mode in ONSET_DENSITY_PRESETS}
        counts = np.bincount(modes["even"], minlength=101)
        self.assertLessEqual(counts.max() - counts.min(), 1)
        self.assertLess(modes["early"].mean(), 38)
        self.assertGreater(modes["late"].mean(), 62)
        self.assertAlmostEqual(modes["early"].mean() + modes["late"].mean(), 100)
        self.assertGreater(np.count_nonzero((modes["middle"] >= 25) & (modes["middle"] <= 75)), 365)
        wave = modes["waves"]
        self.assertGreater(np.count_nonzero((wave >= 15) & (wave < 35)), np.count_nonzero((wave >= 40) & (wave < 60)))
        self.assertGreater(np.count_nonzero((wave >= 65) & (wave < 85)), np.count_nonzero((wave >= 40) & (wave < 60)))
        self.assertEqual(onsets("waves"), onsets(list(ONSET_DENSITY_PRESETS["waves"]), [0, *reversed(selected[1:])]))
        self.assertLess(onsets("early", [0, 1])[1], onsets("late", [0, 1])[1])
        self.assertEqual(set(onsets("waves", [0, 1, 2], 1.2, 1.2).values()), {30})

    def test_late_density_can_fall_back_with_fixed_background_and_validates_points(self):
        rows = [{"frame": frame, "last_frame": end - 1,
                 "accepted": True, "lines": [[.2, .4, .6, .4]]} for frame, end in [(50, 55), (150, 254), (270, 274)]]
        project = {"candidates": rows}
        info = VideoInfo(160, 96, 25.0, 300, 12.0)
        settings = dict(background_bounds=(38, 154), onset_min_seconds=0, onset_max_seconds=4)
        timing = live_same_screen_timing(project, [0, 1, 2], 0, info, **settings, onset_density=[0, 0, 0, 0, 1])
        long_onset = timing["onset"] + timing["overlay_offsets"][1]
        short_onset = timing["onset"] + timing["overlay_offsets"][2]
        self.assertTrue(0 <= long_onset <= 12)
        self.assertTrue(75 <= short_onset <= 100)
        self.assertEqual(timing["output_frames"], 116)
        for invalid in ("missing", [0, 0, 0, 0, 0], [0, 1], [2, 0, 0, 0, 0],
                        [-1, 1, 0, 0, 0], [True, 1, 0, 0, 0], [float("nan"), 1, 0, 0, 0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                live_same_screen_timing(project, [0, 1, 2], 0, info, **settings, onset_density=invalid)

    def test_source_margins_keep_core_timing_and_reuse_cached_layers(self):
        width, height = 240, 144
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "margins.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (width, height))
            self.assertTrue(writer.isOpened())
            for frame in range(120):
                image = np.full((height, width, 3), 18, np.uint8)
                if 10 <= frame < 13:
                    cv2.line(image, (35, 23), (65, 23), (220,) * 3, 3)
                if 54 <= frame <= 70:
                    x = 98 + (frame - 54)
                    cv2.line(image, (x, 65), (x + 25, 65), (160,) * 3, 3)
                if 65 <= frame < 69:
                    cv2.line(image, (95, 82), (135, 82), (225,) * 3, 3)
                writer.write(image)
            writer.release()

            def row(first, end, x0, x1, y, accepted=True):
                return {"frame": first, "last_frame": end - 1, "accepted": accepted,
                        "lines": [[x0 / (width - 1), y / (height - 1),
                                   x1 / (width - 1), y / (height - 1)]]}

            project = {"video_path": str(path), "candidates": [row(10, 13, 35, 65, 23),
                       row(60, 65, 102, 143, 65), row(65, 69, 95, 135, 82, False)]}
            cache = {}

            def plan(bounds, start, limit=None, density=None):
                options = dict(background_bounds=bounds, onset_min_seconds=start,
                               onset_max_seconds=start if limit is None else limit, onset_density=density)
                info, clips, _, suppressed = prepare_live_same_screen(project, [0, 1], 0, layer_cache=cache, **options)
                timing = live_same_screen_timing(project, [0, 1], 0, info, **options)
                playback = build_playback_plan(info, clips, 10, suppressed, overlay_offsets=timing["overlay_offsets"],
                                               base_source_bounds=(timing["source_start"], timing["source_end"]))
                frames = {age + playback.onset: [layer.frame for layer in layers]
                          for age, layers in playback.overlay_schedule.items()}
                return clips[1], timing, playback, frames

            clip, timing, _, at_start = plan((5, 25), 0)
            self.assertEqual(_margin_frame_count(25), 6)
            self.assertEqual(_margin_frame_count(24), 5)
            self.assertEqual([layer.frame for layer in clip.layers], list(range(60, 65)))
            self.assertEqual([layer.frame for layer in clip.margin_layers], [*range(54, 60), *range(65, 71)])
            self.assertEqual([layer.source_offset for layer in clip.margin_layers], [*range(-6, 0), *range(5, 11)])
            self.assertNotIn(59, [frame for frames in at_start.values() for frame in frames])
            self.assertEqual([at_start[i] for i in range(5)], [[60], [61], [62], [63], [64]])
            for layer in clip.margin_layers:
                self.assertLessEqual(layer.y1, 82)

            with patch("video_live_same_screen._CachedFrameReader", side_effect=AssertionError("redecoded cache")):
                same, short_timing, _, short = plan((5, 25), .56)
                _, no_tail_timing, _, no_tail = plan((5, 24), .56)
                _, automatic, _, auto = plan(None, 1.20)
                early, early_timing, _, _ = plan((5, 25), .1, .56, "early")
                late, late_timing, _, _ = plan((5, 25), .1, .56, "late")
            self.assertIs(same.margin_layers, clip.margin_layers)
            self.assertIs(early.layers, late.layers)
            self.assertLess(early_timing["overlay_offsets"][1], late_timing["overlay_offsets"][1])
            self.assertEqual(short_timing["required_source_end"], no_tail_timing["required_source_end"])
            self.assertEqual(short[14], no_tail[14])
            self.assertEqual(short[19], [65])
            self.assertNotIn(19, no_tail)
            self.assertEqual(automatic["source_end"], 41)
            self.assertEqual(auto[30], [60])
            self.assertEqual(auto[40], [70])

            _, _, native, native_overlay = plan((5, 71), .56)
            self.assertEqual(sorted(frame for layers in native_overlay.values() for frame in layers), list(range(60, 65)))
            self.assertTrue(all(frame not in native.natural_removal for frame in (54, 59, 69, 70)))

    def test_short_source_without_margin_references_still_keeps_reviewed_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 72))
            self.assertTrue(writer.isOpened())
            for frame in range(9):
                image = np.full((72, 96, 3), 18, np.uint8)
                if frame == 1:
                    cv2.line(image, (13, 20), (37, 20), (180,) * 3, 3)
                if 4 <= frame < 6:
                    cv2.line(image, (45, 40), (70, 40), (180,) * 3, 3)
                writer.write(image)
            writer.release()
            rows = [{"frame": 1, "last_frame": 1, "accepted": True, "lines": [[.14, .28, .39, .28]]},
                    {"frame": 4, "last_frame": 5, "accepted": True, "lines": [[.47, .56, .74, .56]]}]
            info, clips, _, _ = prepare_live_same_screen({"video_path": str(path), "candidates": rows}, [0, 1], 0)
            self.assertEqual(info.frames, 9)
            self.assertEqual([layer.frame for layer in clips[1].layers], [4, 5])
            self.assertEqual(clips[1].margin_layers, [])

    def test_preview_batches_keep_full_output_timing_and_exact_final_layers(self):
        width, height = 160, 96
        info = VideoInfo(width, height, 25., 180, 7.2)
        spans = [(10, 13, 16), (21, 25, 35), (90, 100, 52), (130, 132, 72), (31, 33, 85)]
        pictures = [np.full((height, width, 3), 15, np.uint8) for _ in range(info.frames)]
        rows = []
        for index, (start, end, y) in enumerate(spans):
            rows.append({"frame": start, "last_frame": end - 1, "accepted": index < 4,
                         "lines": [[.2, y / (height - 1), .62, y / (height - 1)]]})
            for frame in range(start, end):
                cv2.line(pictures[frame], (32, y), (99, y), (195,) * 3, 3)
        reads = []

        class Reader:
            def __init__(self, *args, **kwargs):
                pass

            def read(self, index):
                reads.append(index)
                return pictures[index]

            def close(self):
                pass

        order = [2, 0, 1, 3]
        expected_order = [0, 2, 1, 3]
        opts = dict(background_bounds=(5, 57), onset_min_seconds=.2, onset_max_seconds=.32,
                    onset_density="late")
        batches = []
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.mp4"
            path.touch()
            project = {"video_path": str(path), "candidates": rows}
            timing = live_same_screen_timing(project, order, 0, info, **opts)
            expected_offsets = {spans[identity][0]: timing["overlay_offsets"][position]
                                for position, identity in enumerate(expected_order) if position}

            def batch(video_info, clips, suppressed, partial_timing, ready, total):
                batches.append((ready, len(reads)))
                self.assertIs(video_info, info)
                self.assertEqual(total, 3)
                self.assertEqual(len(clips), ready + 1)
                self.assertEqual(partial_timing["output_frames"], timing["output_frames"])
                actual_offsets = {clip.start_frame: partial_timing["overlay_offsets"][position]
                                  for position, clip in enumerate(clips) if position}
                self.assertEqual(actual_offsets, {start: expected_offsets[start] for start in actual_offsets})
                plan = build_playback_plan(info, clips, clips[0].start_frame, suppressed,
                    overlay_offsets=partial_timing["overlay_offsets"], base_source_bounds=opts["background_bounds"])
                self.assertEqual((plan.base_start, plan.base_end, plan.onset), (5, 57, 5))
                if not ready:
                    self.assertEqual(reads, [])
                    self.assertEqual(plan.overlay_schedule, {})
                if ready == 1:
                    self.assertEqual(clips[1].start_frame, spans[3][0])
                    self.assertEqual(partial_timing["overlay_offsets"], {1: timing["overlay_offsets"][3]})

            with patch("video_live_same_screen.probe_video", return_value=info), \
                 patch("video_live_same_screen._CachedFrameReader", Reader):
                cache = {}
                _, applied, _, applied_suppressed = prepare_live_same_screen(
                    project, order, 0, preview_batch=batch, layer_cache=cache, **opts)
                self.assertEqual([entry[0] for entry in batches], [0, 1])
                self.assertGreater(batches[1][1], 0)
                self.assertGreater(len(reads), batches[1][1])
                read_count = len(reads)
                _, reused, _, _ = prepare_live_same_screen(project, order, 0, layer_cache=cache, **opts)
                self.assertEqual(len(reads), read_count)
                self.assertIs(applied[1].layers, reused[1].layers)
                _, direct, _, direct_suppressed = prepare_live_same_screen(project, order, 0, **opts)
                cancel = Event()
                cancelled_cache = {}

                def cancel_on_first_overlay(_, __, ___, ____, ready, total):
                    if ready:
                        cancel.set()

                with self.assertRaisesRegex(RuntimeError, "取消"):
                    prepare_live_same_screen(project, order, 0, preview_batch=cancel_on_first_overlay,
                                             layer_cache=cancelled_cache, cancel_event=cancel, **opts)
                self.assertEqual(cancelled_cache, {})

        self.assertEqual([clip.start_frame for clip in applied], [spans[i][0] for i in expected_order])
        self.assertEqual(len(applied_suppressed), len(direct_suppressed))
        for actual_clip, direct_clip in zip(applied + applied_suppressed, direct + direct_suppressed):
            for key in ("layers", "margin_layers", "native_removal_layers"):
                actual_layers = getattr(actual_clip, key) or []
                original_layers = getattr(direct_clip, key) or []
                self.assertEqual(len(actual_layers), len(original_layers))
                for actual, original in zip(actual_layers, original_layers):
                    self.assertEqual((actual.frame, actual.x0, actual.y0, actual.x1, actual.y1),
                                     (original.frame, original.x0, original.y0, original.x1, original.y1))
                    np.testing.assert_array_equal(actual.residual, original.residual)

    def test_linked_flare_follows_connected_head_and_faint_tail_only(self):
        width, height = 256, 160
        clean = np.full((height, width, 3), 20, np.uint8)
        cv2.circle(clean, (124, 53), 3, (220,) * 3, -1)
        source = clean.copy()
        cv2.line(source, (27, 80), (74, 80), (31,) * 3, 3)
        cv2.line(source, (49, 80), (161, 80), (180,) * 3, 4)
        cv2.ellipse(source, (151, 88), (16, 12), 0, 0, 360, (170,) * 3, -1)
        cv2.ellipse(source, (151, 88), (19, 15), 0, 30, 117, (34,) * 3, 2)
        cv2.line(source, (123, 58), (143, 58), (230,) * 3, 3)
        cv2.circle(source, (174, 97), 3, (230,) * 3, -1)
        guide = _corridor({"lines": [[60 / 255, 79 / 159, 144 / 255, 79 / 159]]}, width, height)
        settings = EventSettings("延长并淡出", 100, 0, 0, 1, 16, 3, "匀速", 1, 1, 1)

        def rendered(follow_signal):
            layer = _layer(18, source, clean, guide, settings, 18, follow_signal=follow_signal)
            self.assertIsNotNone(layer)
            image = np.zeros_like(source, dtype=np.float32)
            image[layer.y0:layer.y1, layer.x0:layer.x1] = layer.residual
            return image

        old, new = rendered(False), rendered(True)
        for x, y in ((31, 80), (160, 93), (151, 102)):
            self.assertEqual(old[y, x].max(), 0)
            self.assertGreater(new[y, x].min(), 9)
        for x, y in ((134, 58), (174, 97), (124, 53)):
            self.assertEqual(new[y, x].max(), 0)

    def test_weak_axis_and_recent_evidence_use_only_current_source_light(self):
        width, height = 256, 160
        clean = np.full((height, width, 3), 20, np.uint8)
        guide = _corridor({"lines": [[60 / 255, 80 / 159, 144 / 255, 80 / 159]]}, width, height)
        settings = EventSettings("延长并淡出", 100, 0, 0, 1, 16, 3, "匀速", 1, 1, 1)

        def render(source, frame, previous=None):
            layer = _layer(frame, source, clean, guide, settings, 17, follow_signal=True, previous=previous)
            self.assertIsNotNone(layer)
            output = np.zeros_like(source, dtype=np.float32)
            output[layer.y0:layer.y1, layer.x0:layer.x1] = layer.residual
            return layer, output

        previous_source = clean.copy()
        cv2.line(previous_source, (36, 80), (89, 80), (160,) * 3, 5)
        previous, _ = render(previous_source, 17)
        source = clean.copy()
        cv2.line(source, (36, 80), (50, 80), (28,) * 3, 1)
        cv2.line(source, (63, 83), (85, 83), (27,) * 3, 1)
        cv2.line(source, (98, 80), (130, 80), (29,) * 3, 1)
        cv2.line(source, (98, 85), (130, 85), (29,) * 3, 1)
        _, own_frame = render(source, 18)
        _, with_history = render(source, 18, previous)
        self.assertGreaterEqual(own_frame[80, 42].min(), 7)
        self.assertEqual(own_frame[83, 75].max(), 0)
        self.assertGreaterEqual(with_history[83, 75].min(), 6)
        self.assertEqual(with_history[80, 75].max(), 0)  # The old head is gone in this source frame.
        self.assertEqual(with_history[85, 110].max(), 0)  # Detached parallel streak.

    def test_brightening_reference_point_is_not_carried_with_a_connected_halo(self):
        width, height = 640, 360
        clean = np.full((height, width, 3), 18, np.uint8)
        cv2.circle(clean, (192, 130), 2, (125,) * 3, -1)
        source = clean.copy()
        cv2.circle(source, (192, 130), 2, (147,) * 3, -1)
        cv2.line(source, (147, 144), (254, 144), (41, 45, 49), 19, cv2.LINE_AA)
        cv2.line(source, (148, 144), (194, 144), (78, 86, 95), 4, cv2.LINE_AA)
        cv2.line(source, (173, 144), (255, 144), (225, 234, 252), 5, cv2.LINE_AA)
        guide = _corridor({"lines": [[172 / 639, 144 / 359, 234 / 639, 144 / 359]]}, width, height)
        settings = EventSettings("延长并淡出", 100, 0, 0, 1, 16, 3, "匀速", 1, 1, 1)
        layer = _layer(50, source, clean, guide, settings, 48, follow_signal=True)
        self.assertIsNotNone(layer)
        output = np.zeros_like(source, dtype=np.float32)
        output[layer.y0:layer.y1, layer.x0:layer.x1] = layer.residual
        self.assertLess(output[130, 192].max(), 2)
        self.assertGreater(output[138, 195].max(), 20)
        self.assertGreater(output[144, 153].max(), 60)

    def _measured_meteor(self):
        width, height = 320, 216
        clean = np.full((height, width, 3), (22, 26, 33), np.uint8)
        donor_sky = np.full_like(clean, (38, 45, 53))
        signal = np.zeros_like(clean)
        cv2.line(signal, (60, 112), (116, 112), (4, 5, 6), 3)
        cv2.line(signal, (98, 112), (244, 112), (28, 38, 47), 19)
        cv2.line(signal, (128, 112), (220, 112), (95, 118, 150), 6)
        cv2.ellipse(signal, (172, 112), (12, 9), 0, 0, 360, (131, 178, 202), -1)
        donor = cv2.add(donor_sky, signal)
        guide = _corridor({"lines": [[70 / 319, 112 / 215, 225 / 319, 112 / 215]]}, width, height)
        settings = EventSettings("延长并淡出", 100, 0, 0, 1, 16, 3, "匀速", 1, 1, 1)
        return clean, donor_sky, donor, guide, settings

    def test_live_photometry_uses_target_frame_without_replacing_sky_or_measured_light(self):
        clean, donor_sky, donor, guide, settings = self._measured_meteor()
        self.assertIsNone(_layer(10, donor_sky, clean, guide, settings, 10, follow_signal=True))
        layer = _layer(10, donor, clean, guide, settings, 10, follow_signal=True)
        self.assertEqual(layer.live_background, (38, 45, 53))
        schedule = {0: [layer]}
        same = same_clip_frame(donor_sky, 0, 0, 0, None, [], schedule, {})
        for y, x in ((112, 75), (106, 210), (112, 172)):
            np.testing.assert_array_equal(same[y, x], donor[y, x])

        dark = np.full_like(donor, (21, 24, 27))
        bright = np.full_like(donor, (67, 70, 89))
        warm = np.full_like(donor, (32, 55, 82))
        cool = np.full_like(donor, (75, 65, 50))

        def contrast(base):
            composed = same_clip_frame(base, 0, 0, 0, None, [], schedule, {})
            np.testing.assert_array_equal(composed[:70], base[:70])
            return composed.astype(np.int16) - base

        dark_delta, bright_delta, warm_delta, cool_delta = map(contrast, (dark, bright, warm, cool))
        self.assertGreater(dark_delta[106, 210].sum(), bright_delta[106, 210].sum() + 25)
        self.assertGreater(warm_delta[106, 210, 0], cool_delta[106, 210, 0])
        self.assertGreater(cool_delta[106, 210, 2], warm_delta[106, 210, 2])
        self.assertGreaterEqual(bright_delta[112, 75].min(), 3)
        self.assertGreaterEqual(bright_delta[112, 172, 2] + int(bright[112, 172, 2]), 245)
        np.testing.assert_array_equal(same_clip_frame(donor_sky, 0, 0, 0, None, [], schedule, {}), same)
        self.assertIsNone(_layer(11, donor_sky, clean, guide, settings, 10,
                                  follow_signal=True, previous=layer))

    def test_displaced_reference_star_is_suppressed_inside_measured_glow(self):
        clean, donor_sky, donor, guide, settings = self._measured_meteor()
        y, x = np.ogrid[:clean.shape[0], :clean.shape[1]]

        def add_star(image, star_x, star_y):
            gaussian = 145 * np.exp(-((x - star_x) ** 2 + (y - star_y) ** 2) / (2 * 1.7 ** 2))
            return np.minimum(image.astype(np.float32) + gaussian[..., None], 255).astype(np.uint8)

        shifted = add_star(donor, 162, 101)
        reference = add_star(clean, 159, 102)
        layer = _layer(10, shifted, reference, guide, settings, 10, follow_signal=True)
        result = same_clip_frame(donor_sky, 0, 0, 0, None, [], {0: [layer]}, {})
        measured_peak = int(np.max(result[100:103, 161:164]))
        self.assertLess(measured_peak, int(shifted[101, 162].max()) - 80)
        np.testing.assert_array_equal(result[112, 172], donor[112, 172])
        np.testing.assert_array_equal(result[106, 210], donor[106, 210])

    def test_retained_candidate_status_matches_same_screen_members_and_keeps_saved_flags(self):
        edited = {"frame": 8, "last_frame": 13, "lines": [[.1, .3, .3, .3]],
                  "accepted": False, "decision": "edited", "trajectory_group_id": "group-a"}
        active_spans = [[8, 15], [8, 15], [28, 27], None]
        rows = [edited, {**edited, "frame": 17, "last_frame": 18, "decision": "auto", "accepted": True},
                {**edited, "frame": 40, "last_frame": 42}, {**edited, "lines": []},
                {**edited, "decision": "exclude", "accepted": True}]
        snapshot = copy.deepcopy(rows)
        spans = manual_candidate_spans(active_spans)
        self.assertEqual(spans, [(8, 15, 0)])
        self.assertEqual([candidate_is_retained(row, spans) for row in rows],
                         [True, True, False, False, False])
        self.assertEqual([retained_candidate_span(row, spans) for row in rows],
                         [(8, 15), (17, 19), None, None, None])
        tracks = list_selected_tracks({"manual_ranges": active_spans, "candidates": rows})
        self.assertEqual([track["members"] for track in tracks], [(0, 1)])
        self.assertEqual(rows, snapshot)

    def test_onsets_are_independent_reproducible_frame_draws(self):
        info = VideoInfo(160, 96, 25.0, 1000, 40.0)
        project = {"candidates": [
            {"frame": 50 + index * 3, "last_frame": 52 + index * 3,
             "lines": [[.1, .2, .2, .2]], "accepted": True} for index in range(65)]}
        window = {"onset_min_seconds": .24, "onset_max_seconds": 1.5}

        def onsets(selected, **options):
            timing = live_same_screen_timing(project, [0, *selected], 0, info, **options)
            return {index: timing["onset"] + timing["overlay_offsets"][position]
                    for position, index in enumerate(selected, start=1)}

        selected = list(range(1, 65))
        scheduled = onsets(selected, **window)
        self.assertEqual(scheduled, onsets(list(reversed(selected)), **window))
        self.assertEqual(scheduled, {index: onsets([index], **window)[index] for index in selected})
        self.assertTrue(all(6 <= frame <= 37 for frame in scheduled.values()))
        self.assertGreater(len(set(scheduled.values())), 12)
        interior = [index for index, frame in scheduled.items() if 6 < frame < 37]
        self.assertGreater(len(interior), 2)
        self.assertEqual(onsets(interior[:2], **window), {index: scheduled[index] for index in interior[:2]})
        self.assertEqual(scheduled, onsets(selected, first_onset_seconds=.24, last_onset_seconds=1.5))
        self.assertEqual(scheduled, onsets(selected, background_bounds=(25, 150), **window))
        self.assertEqual(set(onsets(selected, onset_min_seconds=.4, onset_max_seconds=.4).values()), {10})

    def test_onset_quantization(self):
        self.assertEqual(onset_range_frames(.04, 1.5, 25), (1, 37))
        self.assertEqual(onset_range_frames(.042, .049, 25), (1, 1))
        self.assertEqual(onset_range_frames(1.5, 1.5, 25), (38, 38))
        for minimum, maximum in ((1, 0), (-1, 0), (0, float("nan")), (None, 1)):
            with self.subTest(minimum=minimum, maximum=maximum), self.assertRaises(ValueError):
                onset_range_frames(minimum, maximum, 25)

    def test_fixed_background_each_overlay_can_finish_without_rerolling_earlier(self):
        project = {"candidates": [
            {"frame": start, "last_frame": end - 1, "lines": [[.1, .2, .2, .2]], "accepted": True}
            for start, end in [(120, 125), (20, 80), (90, 95)]]}
        info = VideoInfo(160, 96, 25.0, 224, 8.96)
        options = {"onset_min_seconds": .50, "background_bounds": (108, 224)}

        def onsets(plan):
            return [plan["onset"] + plan["overlay_offsets"][index] for index in (1, 2)]

        shorter = live_same_screen_timing(project, [0, 1, 2], 0, info, onset_max_seconds=3.0, **options)
        wider = live_same_screen_timing(project, [0, 1, 2], 0, info, onset_max_seconds=3.5, **options)
        self.assertEqual((wider["source_start"], wider["source_end"], wider["output_frames"]), (108, 224, 116))
        self.assertEqual(shorter["source_end"], wider["source_end"])
        self.assertTrue(all(earlier <= later for earlier, later in zip(onsets(shorter), onsets(wider))))
        long_onset, short_onset = onsets(wider)
        self.assertTrue(13 <= long_onset <= 56)
        self.assertTrue(13 <= short_onset <= 87)
        self.assertEqual(onsets(wider), onsets(live_same_screen_timing(
            project, [0, 1, 2], 0, info, background_seconds=4.64,
            onset_min_seconds=.50, onset_max_seconds=3.5)))
        self.assertEqual(onsets(wider), onsets(live_same_screen_timing(
            project, [0, 1, 2], 0, info, onset_min_seconds=.50, onset_max_seconds=3.5)))

        fit = live_same_screen_timing(project, [0, 1, 2], 0, info, background_bounds=(108, 224),
                                     onset_min_seconds=2.24, onset_max_seconds=3.5)
        self.assertEqual(onsets(fit)[0], 56)
        self.assertEqual(fit["required_source_end"], 224)
        for bounds in ({"background_bounds": (108, 224)}, {"background_seconds": 4.64}, {}):
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(SameScreenBackgroundTooShort, r"4\.64.*2\.40.*4\.68") as error:
                    live_same_screen_timing(project, [0, 1, 2], 0, info, **bounds,
                                             onset_min_seconds=2.28, onset_max_seconds=3.5)
                self.assertEqual(error.exception.required_source_end, 225)

    def test_confirmed_group_extracts_source_pixels_across_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuous_gap.avi"
            width, height = 320, 180
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (width, height))
            self.assertTrue(writer.isOpened())
            try:
                for frame in range(40):
                    image = np.full((height, width, 3), 18, np.uint8)
                    if 8 <= frame <= 17:
                        x, y = 60 + 12 * (frame - 8), 35 + 9 * (frame - 8)
                        level = 75 if frame in (12, 13) else 220
                        cv2.line(image, (x, y), (x + 15, y + 11), (level,) * 3, 3)
                    if 24 <= frame <= 27:
                        x = 220 + 8 * (frame - 24)
                        cv2.line(image, (x, 53), (x + 20, 63), (230,) * 3, 3)
                    writer.write(image)
            finally:
                writer.release()

            def candidate(first, last, start, end, decision, group=None):
                x0, y0 = start
                x1, y1 = end
                return {"frame": first, "last_frame": last, "score": 90,
                        "lines": [[x0 / (width - 1), y0 / (height - 1),
                                   x1 / (width - 1), y1 / (height - 1)]],
                        "accepted": decision == "meteor", "decision": decision,
                        "trajectory_group_id": group, "category": "meteor" if group else "ground"}

            project = {
                "video_path": str(path), "manual_ranges": [[14, 18]],
                "candidates": [candidate(8, 11, (60, 35), (111, 73), "meteor", "main"),
                               candidate(12, 13, (108, 71), (135, 91), "auto"),
                               candidate(14, 17, (132, 89), (183, 127), "edited", "main"),
                               candidate(24, 27, (220, 53), (264, 63), "meteor", "other")],
            }
            tracks = list_selected_tracks(project)
            self.assertEqual(tracks[0]["members"], (0, 2))
            with patch("video_scan.scan_video", side_effect=AssertionError("rescanned")):
                info, clips, _, suppressed = prepare_live_same_screen(project, [0, 3], 0,
                                                                       stagger_seconds=1.2)
            self.assertEqual(info.frames, 40)
            self.assertEqual([layer.frame for layer in clips[0].layers], list(range(8, 18)))
            for frame in (12, 13):
                layer = clips[0].layers[frame - 8]
                x, y = 60 + 12 * (frame - 8) + 8, 35 + 9 * (frame - 8) + 6
                self.assertGreater(float(layer.residual[y - layer.y0, x - layer.x0].max()), 20)
            self.assertFalse(suppressed)

    def test_stagger_is_deterministic_balanced_and_extends_source(self):
        rows = [{"frame": 10 + index * 2, "last_frame": 12 + index * 2,
                 "lines": [[.1, .2, .2, .2]], "accepted": True}
                for index in range(321)]
        project = {"candidates": rows}
        info = VideoInfo(160, 96, 25.0, 1000, 40.0)
        selected = list(range(321))
        offsets = live_same_screen_offsets(project, selected, 0, 1.2, info)
        self.assertEqual(offsets, live_same_screen_offsets(project, selected, 0, 1.2, info))
        self.assertEqual(len(offsets), 320)
        self.assertGreaterEqual(min(offsets.values()), 1)
        self.assertLessEqual(max(offsets.values()), 30)
        loads = [list(offsets.values()).count(index) for index in range(1, 31)]
        self.assertLessEqual(max(loads) - min(loads), 1)
        swapped = [0, *reversed(selected[1:])]
        other = live_same_screen_offsets(project, swapped, 0, 1.2, info)
        self.assertEqual({selected[pos]: delay for pos, delay in offsets.items()},
                         {swapped[pos]: delay for pos, delay in other.items()})
        small = {"candidates": [rows[0], {**rows[1], "last_frame": 39}]}
        timing = live_same_screen_timing(small, [0, 1], 0, info, 1.2)
        self.assertGreater(timing["source_end"], live_same_screen_timing(small, [0, 1], 0, info)["source_end"])
        with self.assertRaisesRegex(ValueError, "视频结尾"):
            live_same_screen_timing(small, [0, 1], 0,
                                    VideoInfo(160, 96, 25.0, 40, 1.6), 1.2)

    def test_manual_edited_track_requires_active_link_and_preserves_boundary(self):
        edited = {"frame": 8, "last_frame": 11, "lines": [[.1, .3, .3, .3]],
                  "accepted": False, "decision": "edited", "category": "meteor"}
        project = {"manual_ranges": [[8, 17], [8, 17], [30, 40]],
                   "candidates": [edited, {"frame": 20, "last_frame": 22,
                                            "lines": [[.4, .4, .6, .4]],
                                            "accepted": True, "decision": "meteor"}]}
        found = list_selected_tracks(project)
        self.assertEqual((found[0]["index"], found[0]["start"], found[0]["end"]), (0, 8, 17))
        self.assertIn("已调边界", found[0]["label"])
        base_only = next(item for item in found if item["base_only"])
        self.assertEqual((base_only["start"], base_only["end"]), (30, 40))
        self.assertFalse(base_only["overlay_eligible"])
        removed = copy.deepcopy(project)
        removed["manual_ranges"] = [[30, 40]]
        self.assertNotIn(0, [item["index"] for item in list_selected_tracks(removed)])
        excluded = copy.deepcopy(project)
        excluded["candidates"][0]["decision"] = "exclude"
        self.assertNotIn(0, [item["index"] for item in list_selected_tracks(excluded)])
        self.assertNotIn((8, 17), [(item["start"], item["end"])
                                     for item in list_selected_tracks(excluded)])
        unrelated = copy.deepcopy(project)
        unrelated["candidates"].append({"frame": 18, "last_frame": 20,
                                         "lines": [[.2, .2, .4, .2]],
                                         "accepted": False, "decision": "edited"})
        self.assertNotIn(2, [item["index"] for item in list_selected_tracks(unrelated)])

    def test_c0105_edited_fireballs_and_manual_only_interval(self):
        path = Path(__file__).parent / "review-artifacts/video-r39/C0105_R39_全片_精修交付_G盘续作.json"
        if not path.is_file():
            self.skipTest("C0105 local review artifact unavailable")
        project = json.loads(path.read_text(encoding="utf-8"))
        found = {item["index"]: item for item in list_selected_tracks(project)}
        self.assertEqual((found[2876]["start"], found[2876]["end"]), (52669, 52731))
        self.assertEqual((found[3702]["start"], found[3702]["end"]), (77444, 77477))
        self.assertTrue(found[2876]["overlay_eligible"])
        self.assertEqual((found[-1]["start"], found[-1]["end"]), (367, 392))
        self.assertTrue(found[-1]["base_only"])

    def test_selected_native_frames_without_rescan_or_excluded_track(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 96))
            self.assertTrue(writer.isOpened())
            original = []
            for index in range(32):
                frame = np.full((96, 160, 3), 16, np.uint8)
                if 4 <= index <= 6:
                    cv2.line(frame, (15 + (index - 4) * 8, 30),
                             (24 + (index - 4) * 8, 30), (235, 235, 235), 3)
                if 12 <= index <= 14:
                    cv2.line(frame, (100, 15 + (index - 12) * 8),
                             (100, 24 + (index - 12) * 8), (235, 235, 235), 3)
                if 20 <= index <= 22:
                    cv2.line(frame, (100, 72), (120, 72), (235, 235, 235), 3)
                writer.write(frame)
            writer.release()
            original.extend(path.read_bytes())
            def row(first, last, line, accepted):
                return {"frame": first, "last_frame": last, "lines": [line],
                        "accepted": accepted, "decision": "meteor" if accepted else "exclude"}
            project = {"workflow": "meteor_intervals", "video_path": str(path),
                       "candidates": [row(4, 6, [.09, .31, .27, .31], True),
                                      row(12, 14, [.63, .13, .63, .45], True),
                                      row(20, 22, [.62, .75, .77, .75], False)]}
            self.assertEqual([item["index"] for item in list_selected_tracks(project)], [0, 1])
            cache = {}
            with patch("video_scan.scan_video", side_effect=AssertionError("rescanned")), \
                 patch("video_meteor_core.analyze_video", side_effect=AssertionError("rescanned")):
                info, clips, background, suppressed = prepare_live_same_screen(project, [0, 1], 0,
                                                                              layer_cache=cache)
            self.assertIsNone(background)
            self.assertEqual([len(clip.layers) for clip in clips], [3, 3])
            self.assertEqual([layer.frame for layer in clips[0].layers], [4, 5, 6])
            plan = build_playback_plan(info, clips, clips[0].start_frame, suppressed)
            self.assertEqual(plan.onset, 4)
            self.assertEqual([layer.frame for layer in clips[1].native_removal_layers], [12, 13, 14])
            self.assertIs(plan.natural_removal[12][0], clips[1].native_removal_layers[0])
            self.assertIsNot(plan.natural_removal[12][0], clips[1].layers[0])
            _, shorter, _, _ = prepare_live_same_screen(project, [0, 1], 0, layer_cache=cache,
                                                          background_bounds=(0, 10))
            self.assertIs(shorter[1].layers, clips[1].layers)
            self.assertEqual(shorter[1].native_removal_layers, [])
            self.assertEqual(live_same_screen_timing(project, [0, 1], 0)["output_frames"], plan.output_frames)
            capture = cv2.VideoCapture(str(path))
            positions = []
            for age in range(3):
                source_index = plan.base_start + plan.onset + age
                capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                ok, source = capture.read()
                self.assertTrue(ok)
                image = same_clip_frame(source, source_index, plan.onset + age,
                                        plan.onset, plan.base_clip, clips,
                                        plan.overlay_schedule, plan.natural_removal)
                band = image[25:35, 12:51].astype(np.int16) - 16
                positions.append(int(np.argmax(band.mean(axis=(0, 2)))))
            self.assertEqual(len(set(positions)), 3)
            capture.release()
            self.assertEqual(path.read_bytes(), bytes(original))
            delayed = live_same_screen_offsets(project, [0, 1], 0, 1.2, info)
            delayed_plan = build_playback_plan(info, clips, clips[0].start_frame,
                                               suppressed, overlay_offsets=delayed)
            offset = delayed[1]
            self.assertEqual(set(delayed_plan.overlay_schedule),
                             {offset, offset + 1, offset + 2})
            self.assertEqual(delayed_plan.output_frames, max(20, offset + 3) + 4)

    def test_close_simultaneous_tracks_remain_distinct_in_native_and_relocated_output(self):
        width, height, fps = 192, 108, 25
        clean = np.full((height, width, 3), 22, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "close-tracks.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            self.assertTrue(writer.isOpened())
            for frame in range(55):
                image = clean.copy()
                if 8 <= frame < 13:
                    x = (frame - 8) * 9 + 40
                    cv2.line(image, (x, 55), (x + 15, 55), (210, 205, 190), 3)
                    cv2.line(image, (x, 62), (x + 15, 62), (105, 130, 155), 3)
                if 32 <= frame < 37:
                    cv2.line(image, (120, 83), (153, 83), (110, 135, 160), 3)
                writer.write(image)
            writer.release()

            def row(first, y, x0, x1):
                return {"frame": first, "last_frame": first + 4, "accepted": True,
                        "lines": [[x0 / (width - 1), y / (height - 1), x1 / (width - 1), y / (height - 1)]]}

            rows = [{**row(8, 55, 40, 91), "trajectory_group_id": "r39:0"},
                    {**row(8, 62, 40, 91), "trajectory_group_id": "r39:0"},
                    row(32, 83, 119, 155)]
            project = {"video_path": str(path), "candidates": rows,
                       "info": {"width": width, "height": height}}
            self.assertEqual([track["members"] for track in list_selected_tracks(project)], [(0,), (1,), (2,)])
            def original(frame):
                capture = cv2.VideoCapture(str(path))
                try:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, pixels = capture.read()
                finally:
                    capture.release()
                self.assertTrue(ok)
                return pixels

            def prepare(selection, base, bounds, onset):
                info, clips, _, suppressed = prepare_live_same_screen(
                    project, selection, base, background_bounds=bounds,
                    onset_min_seconds=onset, onset_max_seconds=onset)
                timing = live_same_screen_timing(project, selection, base, info, background_bounds=bounds,
                                                 onset_min_seconds=onset, onset_max_seconds=onset)
                return clips, build_playback_plan(info, clips, clips[0].start_frame, suppressed,
                                                  overlay_offsets=timing["overlay_offsets"],
                                                  base_source_bounds=bounds)

            def image_at(clips, plan, frame):
                return same_clip_frame(original(frame), frame, frame - plan.base_start, plan.onset,
                                       plan.base_clip, clips, plan.overlay_schedule, plan.natural_removal)

            native, native_plan = prepare([0, 1], 0, (0, 21), 8 / fps)
            np.testing.assert_array_equal(image_at(native, native_plan, 10), original(10))
            self.assertEqual(len(native_plan.persistent_order), 2)

            shifted, shifted_plan = prepare([0, 1], 0, (0, 21), 15 / fps)
            source, moved = original(10), image_at(shifted, shifted_plan, 10)
            np.testing.assert_array_equal(moved[54:57, 59:71], source[54:57, 59:71])
            self.assertLess(int(moved[62, 63].max()), 48)
            self.assertGreater(int(image_at(shifted, shifted_plan, 17)[62, 63].min()), 90)

            both, both_plan = prepare([2, 0, 1], 2, (24, 47), 8 / fps)
            self.assertEqual(len(both_plan.overlay_schedule[2]), 2)
            combined = image_at(both, both_plan, 34)
            self.assertGreater(int(combined[55, 63].min()), 170)
            self.assertGreater(int(combined[62, 63].min()), 85)
            self.assertLess(int(combined[62, 63].max()), 170)


if __name__ == "__main__":
    unittest.main()
