"""Tests for portable video settings and incompatible preset formats."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from studio_qt.video_project import initial_live_video
from studio_qt.live_video_review import intervals_for_export, set_interval_parameters
from video_intervals import VideoInterval
from video_meteor_core import VideoInfo
from video_workflow_presets import (load_video_preset, preset_state_updates,
                                    preset_interval_parameters, preset_suffix, save_video_preset)


class VideoWorkflowPresetsTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.directory = Path(directory)
        self.state = initial_live_video()
        self.info = VideoInfo(320, 240, 24., 10000, 10000 / 24)

    def test_uniform_selected_speed_is_portable_without_absolute_coordinates(self):
        self.state.update(background_speed=14., buffer_seconds=1.7, transition=23,
                          transition_curve="linear", merge_gap=.42, merge_nearby=False)
        self.state["scan"] = {"video_path": "private-source.mp4", "manual_ranges": [(8473, 8511), (9120, 9240)]}
        self.state["interval_speeds"] = [{"start": 8473, "end": 8511, "peak": .66, "kind": "meteor"}]
        picked = [VideoInterval(8473, 8511, "meteor", .66),
                  VideoInterval(9120, 9240, "meteor", .66)]
        path = save_video_preset(self.directory / "selected", "retime", self.state, selected=picked, info=self.info)
        self.assertEqual(path.suffix, ".meteorretime")
        preset = load_video_preset(path, "retime")
        params = preset_interval_parameters(preset)
        self.assertEqual(params["kind"], "meteor")
        self.assertEqual(params["peak"], .66)
        self.assertEqual(params["buffer_before"], 1.7)
        self.assertEqual(params["buffer_after"], 1.7)
        self.assertNotIn("8473", path.read_text(encoding="utf-8"))
        self.assertNotIn("private-source", path.read_text(encoding="utf-8"))

        target = initial_live_video()
        target["scan"] = {"video_path": "another-source.mp4", "manual_ranges": [(18, 30), (60, 75)]}
        target["interval_speeds"] = [{"start": 18, "end": 30, "peak": .4, "kind": "meteor"}]
        original = deepcopy(target)
        self.assertEqual(preset_state_updates(preset, target), {})
        meteors = [item for item in intervals_for_export(target, self.info) if item.kind == "meteor"]
        set_interval_parameters(target, self.info, [meteors[0]], **{key: value for key, value in params.items()
                                                                  if key != "kind"})
        self.assertEqual([item.peak for item in intervals_for_export(target, self.info) if item.kind == "meteor"],
                         [.66, 1.])
        self.assertEqual(target["background_speed"], original["background_speed"])
        self.assertEqual(target["transition"], original["transition"])
        self.assertEqual(target["scan"], original["scan"])
        self.assertEqual(target["interval_speeds"], original["interval_speeds"])

    def test_mixed_selection_cannot_silently_pick_one_value(self):
        path = self.directory / "protection.meteorretime"
        same = [VideoInterval(12, 60, "buffer", .8), VideoInterval(91, 139, "buffer", .8)]
        save_video_preset(path, "retime", self.state, selected=same, fps=24.)
        first = path.read_bytes()
        self.assertEqual(preset_interval_parameters(load_video_preset(path, "retime")),
                         {"kind": "buffer", "peak": .8, "buffer_seconds": 2.})
        for mixed in ((VideoInterval(91, 139, "buffer", .9)),
                      (VideoInterval(91, 141, "buffer", .8)),
                      (VideoInterval(91, 139, "meteor", .8))):
            with self.assertRaises(ValueError):
                save_video_preset(path, "retime", self.state, selected=[same[0], mixed], fps=24.)
            self.assertEqual(path.read_bytes(), first)

    def test_same_screen_settings_keep_the_target_base_and_selected_overlays(self):
        self.state["live"].update(onset_min=.4, onset_max=3., density_preset="custom",
                                  density=[.01, .2, 1., .3, .08], base_index=27, overlay_indices=[5, 18],
                                  source_bounds=[687, 1077])
        path = save_video_preset(self.directory / "arrangement.meteorsame", "live_same", self.state)
        preset = load_video_preset(path, "live_same")
        target = initial_live_video()
        target["live"].update(base_index=41, overlay_indices=[8], source_bounds=[3, 44])
        before = deepcopy(target["live"])
        actual = preset_state_updates(preset, target)["live"]
        self.assertEqual(preset["settings"]["onset_min"], .4)
        self.assertEqual(actual["onset_max"], 3.)
        self.assertEqual(actual["density"], [.01, .2, 1., .3, .08])
        for key in ("base_index", "overlay_indices", "source_bounds", "fingerprints"):
            self.assertEqual(actual[key], before[key])
        self.assertEqual(target["live"], before)

    def test_nonuniform_same_screen_curve_roundtrip_keeps_existing_selection_and_timing(self):
        points = [[0., .05], [.08, .8], [.39, .2], [.44, .96], [.91, 0.], [1., .1]]
        self.state["live"].update(density=points, density_preset="custom", onset_min=.3, onset_max=3.)
        target = initial_live_video()
        target["live"].update(base_index=9, overlay_indices=[12], onset_min=.7, onset_max=2.)
        for kind in ("live_same", "live_same_curve"):
            path = save_video_preset(self.directory / kind, kind, self.state)
            loaded = load_video_preset(path, kind)
            self.assertEqual(loaded["version"], 2)
            self.assertEqual(loaded["settings"]["density"], points)
            applied = preset_state_updates(loaded, target)["live"]
            self.assertEqual((applied["base_index"], applied["overlay_indices"], applied["density"]), (9, [12], points))
            self.assertEqual((applied["onset_min"], applied["onset_max"]), (.3, 3.) if kind == "live_same" else (.7, 2.))
            renamed = self.directory / (kind + ".meteorretimecurve")
            renamed.write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                load_video_preset(renamed, "retime_curve")
            loaded["version"] = 1
            path.write_text(json.dumps(loaded), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_video_preset(path, kind)

    def test_four_typed_formats_cannot_be_loaded_by_renaming_the_file(self):
        item = VideoInterval(15, 100, "nonmeteor", 6.)
        paths = {kind: save_video_preset(self.directory / ("settings" + preset_suffix(kind)), kind, self.state,
                                        selected=[item], info=self.info)
                 for kind in ("retime", "retime_curve", "live_same", "live_same_curve")}
        for kind, path in paths.items():
            self.assertEqual(load_video_preset(path, kind)["version"], 2 if kind.startswith("retime") else 1)
            for other in set(paths) - {kind}:
                with self.assertRaises(ValueError):
                    load_video_preset(path, other)
                renamed = self.directory / ("renamed" + preset_suffix(other))
                renamed.write_bytes(path.read_bytes())
                with self.assertRaises(ValueError):
                    load_video_preset(renamed, other)
        retime_curve = load_video_preset(paths["retime_curve"], "retime_curve")
        self.assertEqual(set(preset_interval_parameters(retime_curve)), {"kind", "curve"})
        self.assertEqual(preset_state_updates(retime_curve, self.state), {})
        same_curve = load_video_preset(paths["live_same_curve"], "live_same_curve")
        self.assertNotIn("onset_min", same_curve["settings"])

    def test_bad_types_duplicate_fields_and_versions_are_rejected(self):
        item = VideoInterval(0, 240, "nonmeteor", 8.)
        path = save_video_preset(self.directory / "retime.meteorretime", "retime", self.state,
                                 selected=[item], info=self.info)
        original = json.loads(path.read_text(encoding="utf-8"))
        for change in ({"curve": [[0, True], [1, 1]]}, {"curve": [[0, 65], [1, 1]]},
                       {"curve": [[0, 1], [.3, 8], [.2, 2], [1, 1]]},
                       {"curve": [[0, 1], [1, float("nan")]]}, {"source_bounds": [0, 12]}):
            damaged = {**original, "settings": {**original["settings"], **change}}
            path.write_text(json.dumps(damaged), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_video_preset(path, "retime")
        for contents in (json.dumps({**original, "version": 3}),
                         json.dumps(original).replace('"version": 2', '"version": 2, "version": 2')):
            path.write_text(contents, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_video_preset(path, "retime")

    def test_selected_curve_applies_to_different_gap_length_and_no_other_segment(self):
        self.state["background_speed"] = 8  # An explicitly saved older project.
        self.state["scan"]["manual_ranges"] = [(100, 110), (400, 410)]
        first, _, last = [item for item in intervals_for_export(self.state, self.info) if item.kind == "nonmeteor"]
        chosen = ((0., 1.), (.061, 2.), (.329, 10.), (.59, 4.), (.85, 17.), (.93, 15.), (1., 1.))
        self.assertTrue(set_interval_parameters(self.state, self.info, [first], curve=chosen))
        first = next(item for item in intervals_for_export(self.state, self.info) if item.kind == "nonmeteor")
        path = save_video_preset(self.directory / "pace", "retime_curve", self.state, selected=[first], info=self.info)
        parameters = preset_interval_parameters(load_video_preset(path, "retime_curve"))
        self.assertEqual(parameters["curve"], chosen)
        self.assertEqual(self.state["background_speed"], 8)
        self.assertTrue(set_interval_parameters(self.state, self.info, [last], curve=parameters["curve"]))
        results = [item for item in intervals_for_export(self.state, self.info) if item.kind == "nonmeteor"]
        self.assertEqual([item.speed_curve for item in results], [chosen, None, chosen])


if __name__ == "__main__":
    unittest.main()
