"""Scoped screen-space annotation and review-navigation regressions."""
import hashlib
import json
import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import meteor_screening as ms


class ScreeningOverlaySelectionTests(unittest.TestCase):
    def test_canvas_guides_keep_pixel_width_offset_and_font_at_all_lengths(self):
        for zoom in (1, 2, 4):
            canvas = MagicMock()
            ms.MeteorScreeningWindow._draw_candidate_marker(
                canvas, np.asarray((30, 60)), np.asarray((30 + 180 * zoom, 60)),
                88, "#b9a16c", True,
            )
            for call in canvas.create_line.call_args_list:
                self.assertEqual(call.kwargs['width'], 1.5)
                self.assertEqual(abs(call.args[1] - 60), 8)
            text = canvas.create_text.call_args
            self.assertEqual(text.args[1], 98)
            self.assertEqual(text.kwargs['font'], ('TkDefaultFont', -11))
            self.assertEqual(text.kwargs['text'], '待判断 · 88')

    def test_real_tk_overlay_hit_review_filter_and_delayed_full_frame(self):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

        personal = Path(os.environ.get('APPDATA', str(Path.home()))) / 'MeteorComposer'
        protected = [personal / name for name in (
            'screening_autosave.json', 'screening_analysis_checkpoint.json',
            'models/meteor_ranker_user.json', 'models/screening_candidate_feedback.json')]
        before = {str(p): digest(p) for p in protected}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'APPDATA': folder}):
            profile = Path(folder) / 'MeteorComposer'
            profile.mkdir()
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                self.skipTest(f'Tk display unavailable: {exc}')
            root.withdraw()
            window = None
            events, states = [], []
            def pump(seconds=.06):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    root.update()
                    time.sleep(.008)

            def click(widget, x=None, y=None):
                x = widget.winfo_width() // 2 if x is None else round(x)
                y = widget.winfo_height() // 2 if y is None else round(y)
                self.assertTrue(widget.winfo_ismapped())
                events.append({'widget': str(widget), 'x': x, 'y': y})
                widget.event_generate('<ButtonPress-1>', x=x, y=y)
                widget.event_generate('<ButtonRelease-1>', x=x, y=y)
                pump()

            def select_row(index):
                window.tree.see(str(index))
                pump()
                x, y, w, h = window.tree.bbox(str(index))
                click(window.tree, x + 40, y + h // 2)
                self.assertEqual(window.tree.selection(), (str(index),))

            def candidate_click(index):
                result = window._selected_result()
                a, b = window._candidate_canvas_points(result.candidates[index], result,
                                                       window._view_geometry())
                point = (a + b) * .5
                click(window.canvas, *point)

            def view():
                scale, left, top, cw, ch = window._view_geometry()
                h, w = window.preview_render_rgb.shape[:2]
                return np.asarray((left / (w * scale), top / (h * scale),
                                   cw / (w * scale), ch / (h * scale)))

            def descendants(widget):
                for child in widget.winfo_children():
                    yield child
                    yield from descendants(child)

            try:
                with patch.object(ms, 'screening_autosave_file_path',
                                  return_value=profile / 'screening_autosave.json'):
                    window = ms.MeteorScreeningWindow(root)
                window.title('筛选标记/选择专项 — 隔离 profile')
                window.geometry('1280x850+80+80')
                window.autosave_path = profile / 'screening_autosave.json'
                window.background_tasks.submit = MagicMock()
                window.source_dir.set(str(Path(folder) / 'inputs'))
                window.results = [ms.ScreeningResult(
                    str(Path(folder) / 'inputs' / f'frame_{i}.arw'),
                    [ms.ScreeningCandidate((640, 450), (760, 450), 88),
                     ms.ScreeningCandidate((670, 535), (780, 535), 81)],
                    88, analysis_width=1400, analysis_height=934) for i in range(5)]
                window.files = [Path(r.path) for r in window.results]
                pixels = np.full((933, 1400, 3), 37, np.uint8)
                for result in window.results:
                    window.preview_cache[result.path] = np.full((934, 1400, 3), 125, np.uint8)
                    window.display_preview_cache[result.path] = pixels
                window._apply_filters(False)
                pump(.25)
                select_row(2)
                path = window.results[2].path
                source_sha = hashlib.sha256(pixels.tobytes()).hexdigest()
                controls = list(descendants(window))
                meteor_button = next(w for w in controls if w.winfo_class() == 'TButton'
                                     and w.cget('text') == '是流星 1')
                reject_button = next(w for w in controls if w.winfo_class() == 'TButton'
                                     and w.cget('text') == '不是流星 2')
                multi_button = next(w for w in controls if w.winfo_class() == 'TCheckbutton'
                                    and w.cget('text') == '多选')
                # The visible score remains clickable even outside the image.
                edge = ms.ScreeningCandidate((640, 932), (760, 932), 73)
                window.results[2].candidates.append(edge)
                window.active_candidates[path] = 2
                window.selected_candidates[path] = set()
                window._rebuild_preview_overlay()
                label_item = next(i for i in window.canvas.find_withtag('candidate:2')
                                  if window.canvas.type(i) == 'text')
                label_x, label_y = window.canvas.coords(label_item)
                self.assertIsNone(window._canvas_to_image(label_x, label_y))
                click(window.canvas, label_x, label_y)
                self.assertEqual(window.selected_candidates[path], {2})
                self.assertEqual(window.active_candidates[path], 2)
                window.results[2].candidates.pop()
                window.active_candidates[path] = 0
                window.selected_candidates[path] = set()
                window._rebuild_preview_overlay()
                # At fit two nearby cores can be separated by only 30px.
                # Keep the active score on the free side, and let core clicks
                # win over an intentionally overlapping annotation item.
                original_endpoints = (window.results[2].candidates[1].start,
                                      window.results[2].candidates[1].end)
                first = window.results[2].candidates[0]
                fit_scale = window._view_geometry()[0]
                gap = round(30 / (fit_scale * pixels.shape[0] / 934))
                window.results[2].candidates[1].start = (640, 450 + gap)
                window.results[2].candidates[1].end = (760, 450 + gap)
                window._rebuild_preview_overlay()
                label_item = next(i for i in window.canvas.find_withtag('candidate:0')
                                  if window.canvas.type(i) == 'text')
                first_a, _b = window._candidate_canvas_points(first, window.results[2],
                                                              window._view_geometry())
                self.assertLess(window.canvas.coords(label_item)[1], first_a[1])
                window.results[2].candidates.append(ms.ScreeningCandidate(
                    (640, 450 - gap), (760, 450 - gap), 74))
                window._rebuild_preview_overlay()
                self.assertFalse(any(window.canvas.type(i) == 'text'
                                     for i in window.canvas.find_withtag('candidate:0')))
                window.results[2].candidates.pop()
                window._rebuild_preview_overlay()
                click(multi_button)
                candidate_click(0)
                candidate_click(1)
                self.assertEqual(window.selected_candidates[path], {0, 1})
                second_a, second_b = window._candidate_canvas_points(window.results[2].candidates[1],
                                                                   window.results[2], window._view_geometry())
                overlap = window.canvas.create_text(*((second_a + second_b) * .5), text='88%',
                                                     tags=('candidate-overlay', 'candidate:0'))
                candidate_click(1)
                self.assertEqual(window.selected_candidates[path], {0})
                self.assertEqual(window.active_candidates[path], 1)
                window.canvas.delete(overlap)
                click(multi_button)
                window.results[2].candidates[1].start, window.results[2].candidates[1].end = original_endpoints
                window.active_candidates[path] = 0
                window.selected_candidates[path] = set()
                window._rebuild_preview_overlay()
                def check_marks():
                    items = window.canvas.find_withtag('candidate-overlay')
                    lines = [i for i in items if window.canvas.type(i) == 'line']
                    texts = [i for i in items if window.canvas.type(i) == 'text']
                    self.assertEqual(len(lines), 6)
                    self.assertEqual(len(texts), 1)
                    self.assertEqual(window.canvas.itemcget(texts[0], 'font'), 'TkDefaultFont -11')
                    self.assertTrue(all(float(window.canvas.itemcget(i, 'width')) in (1, 1.5, 2.2)
                                        for i in lines))
                    a, _b = window._candidate_canvas_points(window.results[2].candidates[0],
                                                            window.results[2], window._view_geometry())
                    for line in lines[:2]:
                        self.assertAlmostEqual(abs(window.canvas.coords(line)[1] - a[1]), 8)
                    self.assertIs(window.preview_render_rgb, pixels)
                    states.append({'zoom': window.preview_zoom, 'font': 'TkDefaultFont -11',
                                   'widths': [float(window.canvas.itemcget(i, 'width')) for i in lines]})
                check_marks()
                for _stage in range(2):
                    for _ in range(4):
                        window.canvas.event_generate('<MouseWheel>', x=window.canvas.winfo_width()//2,
                                                     y=window.canvas.winfo_height()//2, delta=120)
                        pump(.015)
                    check_marks()
                x, y = window.canvas.winfo_width()//2, window.canvas.winfo_height()//2
                window.canvas.event_generate('<ButtonPress-1>', x=x, y=y)
                window.canvas.event_generate('<B1-Motion>', x=x-35, y=y+25)
                window.canvas.event_generate('<ButtonRelease-1>', x=x-35, y=y+25)
                pump()
                candidate_click(0)
                prior_view = view()
                prior_photo = window.preview_photo
                click(meteor_button)
                self.assertEqual(window.preview_path, path)
                np.testing.assert_array_equal(view(), prior_view)
                self.assertIs(window.preview_photo, prior_photo)
                self.assertEqual(window.active_candidates[path], 0)
                self.assertEqual(window.selected_candidates[path], {0})
                click(reject_button)
                self.assertEqual(window.preview_path, path)
                np.testing.assert_array_equal(view(), prior_view)
                self.assertIs(window.preview_photo, prior_photo)
                window.canvas.focus_force()
                window.canvas.event_generate('<KeyPress-h>')
                pump()
                self.assertFalse(window.canvas.find_withtag('candidate-overlay'))
                self.assertIs(window.preview_photo, prior_photo)
                window.canvas.event_generate('<KeyRelease-h>')
                pump()
                self.assertTrue(window.canvas.find_withtag('candidate-overlay'))
                click(multi_button)
                candidate_click(1)
                self.assertEqual(window.selected_candidates[path], {0, 1})
                self.assertEqual(window.active_candidates[path], 1)
                window.use_original_preview.set(True)
                full = np.full((1866, 2800, 3), 37, np.uint8)
                before_full = view()
                window.after(120, lambda: window.work_queue.put((
                    'full_preview', window.analysis_generation,
                    str(Path(window.source_dir.get()).expanduser()), path, full)))
                pump(1.55)
                self.assertIs(window.preview_render_rgb, full)
                np.testing.assert_allclose(view(), before_full, atol=1e-10)
                candidate_click(0)
                self.assertEqual(window.active_candidates[path], 0)
                self.assertEqual(hashlib.sha256(pixels.tobytes()).hexdigest(), source_sha)
                self.assertTrue(np.all(window.preview_cache[path] == 125))
                click(meteor_button)
                # A real readonly-combo event applies the automatic-status filter.
                window.filter_status_combo.set('自动保留')
                window.filter_status_combo.event_generate('<<ComboboxSelected>>')
                pump(.22)
                self.assertEqual(window.tree.selection(), ('3',))
                self.assertEqual(window.preview_path, window.results[3].path)
                select_row(4)
                candidate_click(0)
                click(meteor_button)
                self.assertEqual(window.tree.selection(), ('4',))
                self.assertEqual(window.preview_path, window.results[4].path)
                select_row(1)
                candidate_click(0)
                click(meteor_button)
                self.assertEqual(window.tree.selection(), ('1',))
                self.assertEqual(window.preview_path, window.results[1].path)
                prior_rows = window.tree.get_children()
                prior_photo = window.preview_photo
                click(reject_button)
                self.assertEqual(window.results[1].candidates[0].label, 'not_meteor')
                self.assertEqual(window.tree.get_children(), prior_rows)
                self.assertEqual(window.tree.selection(), ('1',))
                self.assertIs(window.preview_photo, prior_photo)
                self.assertIs(window.focus_get(), window.tree)
                window.tree.event_generate('<KeyPress-Up>')
                pump()
                self.assertEqual(window.tree.selection(), ('0',))
                select_row(1)
                self.assertIn('已保留原行', window.filter_snapshot_hint.get())
                window.tree.focus_force()
                window.tree.event_generate('<KeyPress-x>')
                window.tree.event_generate('<KeyRelease-x>')
                pump()
                self.assertEqual(window.tree.selection(), ('1',))
                self.assertEqual(window._decision_label(window.results[1]), '人工排除')
                self.assertEqual(window.tree.get_children(), prior_rows)
                pump(1.35)
                self.assertEqual(window.tree.selection(), ('1',))
                self.assertEqual(window.preview_path, window.results[1].path)
                after = {str(p): digest(p) for p in protected}
                self.assertEqual(before, after)
                artifact = Path(__file__).parent / 'review-artifacts/screening-overlay-selection-20260928'
                artifact.mkdir(parents=True, exist_ok=True)
                (artifact / 'implementation-tk.json').write_text(json.dumps({
                    'passed': True, 'source_sha256': digest(Path(ms.__file__)), 'events': events,
                    'states': states, 'full_wait_seconds': 1.55, 'final_wait_seconds': 1.35,
                    'same_photo_view_and_image_object_retained': True,
                    'filter_hidden_next_and_previous_passed': True,
                    'source_and_analysis_pixels_unchanged': True,
                    'protected_before': before, 'protected_after': after,
                    'method': 'Mapped real Tk tree/canvas/button/checkbox/combobox events; '
                              'synthetic immutable frames and queued full-preview delivery, no detection.'
                }, ensure_ascii=False, indent=2), encoding='utf-8')
            finally:
                if window is not None:
                    window.background_tasks.shutdown(wait=False)
                    window.destroy()
                root.destroy()


if __name__ == '__main__':
    unittest.main()
