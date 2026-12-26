"""Isolated packaged Tk smoke for the video interval entry and export."""

from __future__ import annotations

import os
import tempfile
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np

from video_meteor import probe_video
from video_intervals import VideoInterval, interval_output_frames, source_positions
from video_candidate_filmstrip import CandidateFilmstrip


def _click(window, button) -> None:
    window.update()
    x, y = max(1, button.winfo_width() // 2), max(1, button.winfo_height() // 2)
    button.event_generate("<ButtonPress-1>", x=x, y=y)
    button.event_generate("<ButtonRelease-1>", x=x, y=y)
    window.update()


def _wait(window, condition, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        window.update()
        if condition():
            return
        time.sleep(.03)
    raise TimeoutError("视频剪辑操作超时")


def _check_export_ui_r36(window, base: Path, result: dict) -> None:
    """Exercise only the export page, with export workers replaced at their boundary."""
    import video_interval_workspace as workspace

    window.state("normal")
    window.geometry("1050x670+35+35")
    window.intervals = [VideoInterval(0, 30, "nonmeteor", 8.0),
                        VideoInterval(30, 34, "meteor", 1.0),
                        VideoInterval(34, window.info.frames, "nonmeteor", 8.0)]
    window.manual_ranges = [(30, 34)]
    window._refresh_playback_mapping()
    window._refresh_actions()
    window.side_tabs.select(2)
    window.update()
    controls = (window.output_dir_entry, window.export_button, window.before_entry,
                window.after_entry, window.clips_button, window.collection_button)
    right = window.winfo_rootx() + window.winfo_width()
    bottom = window.winfo_rooty() + window.winfo_height()
    def visible(widget):
        return (widget.winfo_width() > 35 and widget.winfo_height() > 15 and
                widget.winfo_rootx() >= window.winfo_rootx() and
                widget.winfo_rootx() + widget.winfo_width() <= right and
                widget.winfo_rooty() >= window.export_scroll.winfo_rooty() and
                widget.winfo_rooty() + widget.winfo_height() <= min(
                    bottom, window.export_scroll.winfo_rooty() + window.export_scroll.winfo_height()))
    reachable = True
    for widget in controls:
        can_reach = False
        for position in (0, .25, .5, .75, 1):
            window.export_scroll.yview_moveto(position)
            window.update()
            if visible(widget):
                can_reach = True
                break
        reachable = reachable and can_reach
    result["export_small_controls"] = ("passed" if reachable else
        "failed: " + repr([(widget.cget("text") if "text" in widget.keys() else widget.winfo_class(),
                            widget.winfo_rootx() - window.winfo_rootx(),
                            widget.winfo_rooty() - window.winfo_rooty(),
                            widget.winfo_width(), widget.winfo_height()) for widget in controls]))
    result["export_sections"] = ("passed" if
        window.export_section.winfo_rooty() < window.clips_section.winfo_rooty() and
        window.export_button.master == window.export_section and
        window.before_entry.winfo_rooty() > window.export_button.winfo_rooty() else "failed")
    initial_frames = len(window.rendered_positions)
    window.before_entry.delete(0, "end")
    window.before_entry.insert(0, "0.5")
    window.after_entry.delete(0, "end")
    window.after_entry.insert(0, "1.25")
    window.update()
    result["padding_is_clips_only"] = ("passed" if len(window.rendered_positions) == initial_frames and
        window.before_seconds.get() == "0.5" and window.after_seconds.get() == "1.25" else "failed")
    window.merge_checkbox.invoke()
    window.update()
    off = "关闭" in window.export_merge_hint.get() and "合集始终去重" in window.export_merge_effect.get()
    window.merge_gap_entry.delete(0, "end")
    window.merge_gap_entry.insert(0, "0.5")
    window.merge_gap_entry.event_generate("<Return>")
    window.merge_checkbox.invoke()
    window.update()
    on = "开启" in window.export_merge_hint.get() and "< 0.5 秒" in window.export_merge_hint.get()
    result["merge_read_only_sync"] = "passed" if off and on else "failed"
    screenshot = os.environ.get("METEOR_VIDEO_EXPORT_UI_SCREENSHOT")
    if screenshot:
        window.update()
        if os.name == "nt":
            # Print only this test window; a desktop crop may include an
            # unrelated application if another window overlaps it.
            import ctypes
            from ctypes import wintypes
            from PIL import Image
            user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
            for function in (user32.GetParent, user32.GetWindowDC,
                             gdi32.CreateCompatibleDC, gdi32.CreateCompatibleBitmap,
                             gdi32.SelectObject):
                function.restype = ctypes.c_void_p
            hwnd = user32.GetParent(ctypes.c_void_p(window.winfo_id())) or window.winfo_id()
            rect = wintypes.RECT()
            if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
                raise RuntimeError("无法获取测试窗口边界")
            width, height = rect.right - rect.left, rect.bottom - rect.top
            dc = user32.GetWindowDC(ctypes.c_void_p(hwnd))
            memory = gdi32.CreateCompatibleDC(ctypes.c_void_p(dc))
            bitmap = gdi32.CreateCompatibleBitmap(ctypes.c_void_p(dc), width, height)
            old = gdi32.SelectObject(ctypes.c_void_p(memory), ctypes.c_void_p(bitmap))
            try:
                if not user32.PrintWindow(ctypes.c_void_p(hwnd), ctypes.c_void_p(memory), 2):
                    raise RuntimeError("无法捕获测试窗口")
                gdi32.SelectObject(ctypes.c_void_p(memory), ctypes.c_void_p(old))
                old = None
                header = ctypes.create_string_buffer(40)
                import struct
                struct.pack_into("<IiiHHIIiiII", header, 0, 40, width, -height, 1, 32,
                                 0, width * height * 4, 0, 0, 0, 0)
                pixels = ctypes.create_string_buffer(width * height * 4)
                if not gdi32.GetDIBits(ctypes.c_void_p(dc), ctypes.c_void_p(bitmap), 0,
                                       height, pixels, header, 0):
                    raise RuntimeError("无法读取测试窗口像素")
                Image.frombuffer("RGB", (width, height), pixels, "raw", "BGRX", 0, 1).save(screenshot)
            finally:
                if old is not None:
                    gdi32.SelectObject(ctypes.c_void_p(memory), ctypes.c_void_p(old))
                gdi32.DeleteObject(ctypes.c_void_p(bitmap))
                gdi32.DeleteDC(ctypes.c_void_p(memory))
                user32.ReleaseDC(ctypes.c_void_p(hwnd), ctypes.c_void_p(dc))
        else:
            from PIL import ImageGrab
            ImageGrab.grab(bbox=(window.winfo_rootx(), window.winfo_rooty(), right, bottom)).save(screenshot)

    calls = []
    original_render, original_ranges = workspace.render_video, workspace.export_ranges
    def record_render(*args, **kwargs):
        calls.append(("curved", args))
        return base / "curved.mp4"
    def record_ranges(*args, **kwargs):
        calls.append(("collection" if args[8] else "clips", args))
        return [base / "segment.mp4"]
    workspace.render_video, workspace.export_ranges = record_render, record_ranges
    try:
        for button in (window.export_button, window.clips_button, window.collection_button):
            _click(window, button)
            _wait(window, lambda: not window.busy, 5)
        curved = calls[0][1] if len(calls) == 3 else ()
        clip = calls[1][1] if len(calls) == 3 else ()
        collection = calls[2][1] if len(calls) == 3 else ()
        result["export_button_dispatch"] = ("passed" if
            [kind for kind, _args in calls] == ["curved", "clips", "collection"] and
            curved[8] == window.effective_intervals and
            clip[6:9] == (0.5, 1.25, False) and collection[6:9] == (0.5, 1.25, True)
            else "failed")
    finally:
        workspace.render_video, workspace.export_ranges = original_render, original_ranges


def _check_export_speed_r37(window, base: Path, result: dict) -> None:
    """Use the bundled FFmpeg to export a real short retimed video through the UI."""
    import json
    import subprocess
    import video_meteor
    from video_intervals import source_positions

    r38 = bool(os.environ.get("METEOR_VIDEO_EXPORT_SPEED_R38"))
    if r38:
        window.info.frames = min(window.info.frames, 625)
        window.info.duration = window.info.frames / window.info.fps
        window.intervals = [VideoInterval(0, window.info.frames, "nonmeteor", 40.0)]
        window.manual_ranges = []
    else:
        window.intervals = [VideoInterval(0, 25, "nonmeteor", 8.0),
                            VideoInterval(25, 40, "meteor", 1.0),
                            VideoInterval(40, window.info.frames, "nonmeteor", 4.0)]
        window.manual_ranges = [(25, 40)]
    window.transition_seconds.set("0.5")
    window._commit_transition()
    window.output_dir.set(str(base / "exported"))
    window._refresh_playback_mapping()
    window._refresh_actions()
    expected_frames = len(source_positions(window.effective_intervals, window.info.frames,
                                           window.info.fps, 0.5))
    progress_values = []
    original_progress = window._progress_callback

    def track_progress(value, message):
        progress_values.append(float(value))
        return original_progress(value, message)

    window._progress_callback = track_progress
    creation_flags = []
    original_popen = subprocess.Popen
    prefetch_calls = []
    original_prefetch = getattr(video_meteor, "RetimePrefetchCapture", None)

    def track_popen(*args, **kwargs):
        command = args[0] if args else kwargs.get("args", [])
        executable = command[0] if isinstance(command, (list, tuple)) else command
        if Path(str(executable)).stem.lower() == "ffmpeg":
            creation_flags.append(int(kwargs.get("creationflags", 0)))
        return original_popen(*args, **kwargs)

    video_meteor.subprocess.Popen = track_popen
    if r38 and original_prefetch is not None:
        def track_prefetch(*args, **kwargs):
            prefetch_calls.append(True)
            return original_prefetch(*args, **kwargs)
        video_meteor.RetimePrefetchCapture = track_prefetch
    window.side_tabs.select(2)
    window.export_scroll.yview_moveto(.5)
    window.update()
    try:
        _click(window, window.export_button)
        result["export_started"] = "passed" if window.busy else "failed"
        _wait(window, lambda: not window.busy, 45)
    finally:
        video_meteor.subprocess.Popen = original_popen
        if r38 and original_prefetch is not None:
            video_meteor.RetimePrefetchCapture = original_prefetch
    output = window.last_output
    result["export_result"] = "passed" if output and output.is_file() and output.stat().st_size > 0 else "failed"
    capture = cv2.VideoCapture(str(output)) if output else None
    decoded = 0
    width = height = 0
    if capture and capture.isOpened():
        while True:
            ok, image = capture.read()
            if not ok:
                break
            decoded += 1
            height, width = image.shape[:2]
        capture.release()
    result["retimed_frames"] = "passed" if decoded == expected_frames and (width, height) == (
        window.info.width, window.info.height) else "failed"
    result["progress_from_zero"] = "passed" if progress_values and progress_values[0] <= 0.01 else "failed"
    result["progress_complete"] = "passed" if progress_values and progress_values[-1] == 100.0 and (
        all(a <= b for a, b in zip(progress_values, progress_values[1:]))) else "failed"
    result["ffmpeg_hidden"] = ("passed" if os.name != "nt" or creation_flags and
                               all(flag & subprocess.CREATE_NO_WINDOW for flag in creation_flags) else "failed")
    if r38:
        result["prefetch_path"] = "passed" if prefetch_calls else "failed"
    diagnostic = (os.environ.get("METEOR_VIDEO_EXPORT_R38_DIAGNOSTICS") or
                  os.environ.get("METEOR_VIDEO_EXPORT_R37_DIAGNOSTICS"))
    if diagnostic:
        Path(diagnostic).write_text(json.dumps({"expected_frames": expected_frames,
                                                "decoded_frames": decoded,
                                                "progress": progress_values,
                                                "ffmpeg_creationflags": creation_flags,
                                                "prefetch_calls": len(prefetch_calls),
                                                "output_bytes": output.stat().st_size if output and output.exists() else 0},
                                               ensure_ascii=False, indent=2), encoding="utf-8")


def _check_timing_r39(window, result: dict) -> None:
    """Exercise the packaged background timing action with a short local video."""
    import copy
    import video_interval_workspace as workspace
    from video_intervals import partition_intervals
    from video_timing_refine import TIMING_VERSION

    window.geometry("1050x670+35+35")
    window.candidates = [{"frame": 35, "last_frame": 35, "thumbnail_frame": 35,
                          "lines": [[.15, .25, .65, .35]], "score": 90,
                          "category": "meteor", "reason": "合成短线", "decision": "auto",
                          "accepted": True, "auto_eligible": True}]
    window.intervals = partition_intervals([(35, 36)], window.info.frames, window.info.fps)
    window.manual_ranges = []
    window._refresh_playback_mapping()
    window._refresh_actions()
    window.side_tabs.select(1)
    window.update()
    result["refine_button"] = ("passed" if str(window.refine_timing_button["state"]) == "normal"
                               else "failed")
    _click(window, window.refine_timing_button)
    result["refine_started"] = "passed" if window.busy else "failed"
    _wait(window, lambda: not window.busy, 30)
    result["refine_completed"] = ("passed" if window.timing_refine_version == TIMING_VERSION and
                                   "精修完成" in window.status.get() else "failed")
    result["source_and_judgment_preserved"] = ("passed" if len(window.candidates) == 1 and
                                                window.candidates[0]["decision"] == "auto" and
                                                window.candidates[0]["accepted"] and
                                                not window.manual_ranges else "failed")
    result["r39_autosave"] = ("passed" if window._autosave_path().name ==
                             "video_intervals_autosave_r39.json" else "failed")
    result["scan_refine_default"] = "passed" if window.refine_after_scan.get() else "failed"
    before = copy.deepcopy(window.candidates)
    original_refine = workspace.refine_project_video_timing

    def wait_for_cancel(project, _source, _progress, cancel_event):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not cancel_event.is_set():
            time.sleep(.01)
        changed = copy.deepcopy(project)
        changed["candidates"][0]["accepted"] = False
        return changed, {}

    workspace.refine_project_video_timing = wait_for_cancel
    try:
        _click(window, window.refine_timing_button)
        _click(window, window.cancel_button)
        _wait(window, lambda: not window.busy, 5)
    finally:
        workspace.refine_project_video_timing = original_refine
    result["refine_cancel_keeps_results"] = ("passed" if window.candidates == before and
                                            "取消" in window.status.get() else "failed")


def run(application) -> dict:
    result = {}
    with tempfile.TemporaryDirectory(prefix="meteor_video_package_") as folder:
        base = Path(folder)
        external_source = os.environ.get('METEOR_VIDEO_INTERVAL_SMOKE_SOURCE')
        source = Path(external_source) if external_source else base / "video.avi"
        if not external_source:
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
            for frame in range(75):
                image = np.zeros((180, 320, 3), np.uint8)
                if frame == 35:
                    cv2.line(image, (50, 45), (200, 65), (100, 100, 100), 2, cv2.LINE_AA)
                writer.write(image)
            writer.release()
        application.open_video_interval_workspace()
        window = application.video_interval_window
        window.autosave_file = base / "autosave.json"
        result["window"] = "passed" if window.winfo_exists() else "failed"
        result["workspace_tabs"] = ("passed" if [window.side_tabs.tab(i, "text") for i in range(3)] ==
                                    ["区间", "识别", "导出"] else "failed")
        window.video_path.set(str(source))
        open_button = next(child for child in window.path_entry.master.winfo_children()
                           if child.winfo_class() == "TButton" and child.cget("text") == "打开路径")
        _click(window, open_button)
        result["source_open"] = "passed" if window.info and window.info.frames > 0 else "failed"
        if os.environ.get("METEOR_VIDEO_TIMING_R39"):
            _check_timing_r39(window, result)
            window._request_close()
            if any(value != "passed" for value in result.values()):
                raise AssertionError(result)
            return result
        if (os.environ.get("METEOR_VIDEO_EXPORT_SPEED_R37") or
                os.environ.get("METEOR_VIDEO_EXPORT_SPEED_R38")):
            _check_export_speed_r37(window, base, result)
            window._request_close()
            if any(value != "passed" for value in result.values()):
                raise AssertionError(result)
            return result
        if os.environ.get("METEOR_VIDEO_EXPORT_UI_R36"):
            _check_export_ui_r36(window, base, result)
            window._request_close()
            if any(value != "passed" for value in result.values()):
                raise AssertionError(result)
            return result
        r35 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R35"))
        r34 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R34") or r35)
        r33 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R33") or r34)
        r32 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R32") or r33)
        r31 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R31") or r32)
        r30 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R30") or r31)
        r28 = bool(os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R28") or
                   os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R29") or r30)
        if r28:
            source_total = window._timecode(window.info.frames / window.info.fps)
            rendered_total = window._timecode(len(source_positions(
                window.intervals, window.info.frames, window.info.fps,
                float(window.transition_seconds.get()))) / window.info.fps)
            result["time_totals"] = ("passed" if
                window.source_time_label.get() == f"原片 已播 00:00:00.00 / 总 {source_total}" and
                window.rendered_time_label.get() == f"成片 已播 00:00:00.00 / 总 {rendered_total}"
                else "failed")
            window.seek(50)
            result["time_seek"] = ("passed" if
                window.source_time_label.get().startswith("原片 已播 00:00:02.00 / 总 ") else "failed")
        if os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R29") or r30:
            result["timeline_hit_entry"] = ("passed" if
                callable(getattr(window, "_timeline_hit", None)) and
                callable(getattr(window, "_start_bounded_playback", None)) and
                callable(getattr(window, "_stop_after_meteor_interval", None))
                else "failed")
        if os.environ.get("METEOR_VIDEO_INTERVAL_SMOKE_R27") or r28:
            window.seek(2)
            _click(window, window.play_button)
            _wait(window, lambda: window.current_frame >= 6 or not window.playing, 8)
            result["source_playback"] = "passed" if window.preview_array is not None else "failed"
            positions = source_positions(window.intervals, window.info.frames,
                                         window.info.fps, float(window.transition_seconds.get()))
            observed = []
            starts = []
            original_poll = window.playback.poll
            original_play = window.playback.play
            def observe_play(mode, source_frame, *args, **kwargs):
                starts.append((mode, source_frame))
                return original_play(mode, source_frame, *args, **kwargs)
            def observe_playback():
                events = original_poll()
                observed.extend((generation, payload["source_frame"], payload["output_index"])
                                for kind, payload, generation in events if kind == "frame")
                return events
            window.playback.poll = observe_playback
            window.playback.play = observe_play
            mode_row = window.play_button.master
            rendered = next(child for child in mode_row.winfo_children()
                            if child.winfo_class() == "TRadiobutton" and child.cget("value") == "rendered")
            _click(window, rendered)
            switched_generation = window.playback.generation
            _wait(window, lambda: any(item[0] == switched_generation for item in observed), 8)
            first_rendered = next(item for item in observed if item[0] == switched_generation)
            switched_from = next(source_frame for mode, source_frame in reversed(starts) if mode == "rendered")
            expected_index = int(np.searchsorted(positions, switched_from, side="left"))
            expected_source = int(np.floor(positions[expected_index]))
            result["rendered_mode"] = ("passed" if window.play_mode.get() == "rendered" and
                                       window.playback.mode == "rendered" and
                                       first_rendered[1:] == (expected_source, expected_index)
                                       else "failed")
            if result["rendered_mode"] != "passed":
                raise AssertionError({"switched_from": switched_from,
                                      "expected": (expected_source, expected_index),
                                      "first_rendered": first_rendered,
                                      "mode": window.play_mode.get(),
                                      "backend_mode": window.playback.mode})
            if r28:
                result["rendered_time_progress"] = ("passed" if
                    window.rendered_time_label.get().startswith(
                        f"成片 已播 {window._timecode(window.rendered_output_index / window.info.fps)} / 总 ") and
                    window.rendered_time_widget.cget("style") == "Section.TLabel" else "failed")
            if window.playing:
                _click(window, window.play_button)
            window.toggle_side_panel()
            _click(window, window.speed_button)
            result["speed_entry"] = ("passed" if window.side_shell.winfo_manager() and
                                     window.side_tabs.select() == str(window.interval_tab) else "failed")
            playhead = window.current_frame
            window.timeline.event_generate("<MouseWheel>", x=window.timeline.winfo_width() // 2,
                                           y=22, delta=120)
            window.update()
            result["timeline_zoom"] = ("passed" if window.view and window.current_frame == playhead
                                       else "failed")
            window.full_timeline()
        mode = os.environ.get('METEOR_VIDEO_INTERVAL_SMOKE_MODE')
        progress_messages = []
        if mode:
            window.side_tabs.select(1)
            window.update()
            def descendants(widget):
                for child in widget.winfo_children():
                    yield child
                    yield from descendants(child)
            choice = next(child for child in descendants(window.detect_settings)
                          if child.winfo_class() == 'TRadiobutton' and child.cget('value') == mode)
            _click(window, choice)
            result['decode_choice'] = 'passed' if window.decode_mode.get() == mode else 'failed'
            original_progress = window._progress_callback
            def record_progress(value, message):
                progress_messages.append(message)
                original_progress(value, message)
            window._progress_callback = record_progress
        _click(window, window.scan_button)
        _wait(window, lambda: not window.busy, 30)
        result["scan"] = "passed" if window.progress["value"] == 100 else "failed"
        if os.environ.get('METEOR_VIDEO_INTERVAL_SMOKE_METRICS'):
            result['metrics'] = ('passed' if window.candidates and
                                 all(item.get('duration_s') is not None and
                                     item.get('detected_brightness') is not None and
                                     item.get('length_px') is not None and
                                     item.get('review_priority') is not None
                                     for item in window.candidates) else 'failed')
            children = window.visible_candidate_indices
            priorities = [window.candidates[index]['review_priority'] for index in children]
            result['recommend_sort'] = ('passed' if window.candidate_sort_key == 'recommend' and
                                        priorities == sorted(priorities, reverse=True) else 'failed')
        if mode in ('nvidia', 'hybrid'):
            result['hardware_decode'] = ('passed' if any('显卡解码' in message for message in progress_messages)
                                         and not any('已切 CPU' in message for message in progress_messages)
                                         else 'failed')
        if os.environ.get('METEOR_VIDEO_INTERVAL_SMOKE_SCAN_ONLY'):
            window._request_close()
            if any(value != "passed" for value in result.values()):
                raise AssertionError(result)
            return result
        if not any(item.kind == "meteor" for item in window.intervals):
            window.seek(35)
            _click(window, window.add_button)
        meteor = next(i for i, item in enumerate(window.intervals) if item.kind == "meteor")
        window._select_interval(meteor)
        window.meteor_speed.set("0.5")
        window.apply_meteor_speed()
        target = window.intervals[meteor]
        result["meteor_slow_setting"] = ("passed" if target.peak == 0.5 and
                                         interval_output_frames(target, window.info.fps, 2) ==
                                         round((target.end - target.start) / 0.5) else "failed")
        if r31:
            gaps = [item for item in window.intervals if item.kind == "nonmeteor"]
            if len(gaps) >= 2:
                gaps[0].peak = 20
            window._sync_global_peak()
            result["global_mixed"] = ("passed" if len(gaps) >= 2 and
                                       window.global_peak.get() == "混合" and
                                       window.global_peak_entry.winfo_width() >= 35 and
                                       window.global_transition_entry.winfo_width() >= 35 else "failed")
            window.global_transition_entry.focus_set()
            window.global_transition_entry.delete(0, "end")
            window.global_transition_entry.insert(0, "0.5")
            window.global_transition_entry.event_generate("<Return>")
            window.update()
            result["transition_keeps_mixed"] = ("passed" if
                window._transition_value() == .5 and window.global_peak.get() == "混合" and
                [item.peak for item in gaps] == [20, 8] else "failed")
            window.global_peak_entry.focus_set()
            window.global_peak_entry.delete(0, "end")
            window.global_peak_entry.insert(0, "12")
            window.global_peak_entry.event_generate("<Return>")
            window.update()
            result["global_speed_commit"] = ("passed" if
                all(item.peak == 12 for item in gaps) and target.peak == .5 and
                window._project_data()["transition_seconds"] == "0.5" and
                window.global_peak.get() == "12" else "failed")
        if r28:
            if r35:
                window.merge_nearby.set(False)
                window._merge_settings_changed()
            positions = source_positions(window.intervals, window.info.frames,
                                         window.info.fps, float(window.transition_seconds.get()))
            result["retimed_total"] = ("passed" if window.rendered_time_label.get().endswith(
                window._timecode(len(positions) / window.info.fps)) else "failed")
            candidate_index = len(window.candidates)
            window.candidates.append({"frame": target.start, "last_frame": target.end - 1,
                                      "thumbnail_frame": target.start, "score": 80,
                                      "category": "meteor", "accepted": True,
                                      "decision": "auto", "auto_eligible": True,
                                      "lines": [[.2, .2, .6, .3]] if r32 else []})
            window.candidate_filter.set("全部")
            window._show_candidates()
            strip = window.candidate_filmstrip
            strip.scroll_to(candidate_index)
            window.update()
            card = strip._positions[candidate_index]
            x = round(card * strip.CARD_STEP - strip.canvas.canvasx(0) + 18)
            assert 0 <= x < strip.canvas.winfo_width()
            strip.canvas.event_generate("<ButtonPress-1>", x=x, y=35)
            strip.canvas.event_generate("<ButtonRelease-1>", x=x, y=35)
            window.update()
            if r33:
                card_center = (card * strip.CARD_STEP + strip.CARD_WIDTH / 2 -
                               strip.canvas.canvasx(0))
                result["filmstrip_center"] = ("passed" if
                    abs(card_center - strip.canvas.winfo_width() / 2) <= 18 else "failed")
            bounded_generation = window.playback.generation
            stop_frame = window._candidate_stop_frame(candidate_index, window.intervals)
            preview_start = (window._before_meteor_transition(window.intervals, meteor)
                             if r30 else target.start)
            expected_first = int(np.searchsorted(positions, preview_start, side="left"))
            expected_end = int(np.searchsorted(positions, stop_frame, side="left"))
            _wait(window, lambda: not window.playing, 8)
            bounded = [item for item in observed if item[0] == bounded_generation]
            result["filmstrip_bounded"] = ("passed" if bounded and
                bounded[0][2] == expected_first and bounded[-1][2] == expected_end - 1 and
                bounded[-1][1] == int(np.floor(positions[expected_end - 1])) and
                window.current_frame == bounded[-1][1] and
                not strip.canvas.bind("<Double-Button-1>") else "failed")
            if r30:
                result["filmstrip_before_transition"] = ("passed" if
                    preview_start < target.start and bounded and
                    bounded[0][1] <= target.start and
                    window.preview_stop_source_frame == stop_frame else "failed")
            if r32:
                window._draw_locator()
                result["locator_corners"] = ("passed" if
                    len(window.canvas.find_withtag("meteor_locator")) == 16 else "failed")
                window.canvas.focus_set()
                window.canvas.event_generate("<KeyPress-h>")
                window.canvas.event_generate("<KeyRelease-h>")
                window.update()
                result["locator_hotkey"] = ("passed" if
                    not window.locator_visible and not window.canvas.find_withtag("meteor_locator")
                    else "failed")
                window.canvas.event_generate("<KeyPress-p>")
                window.canvas.event_generate("<KeyRelease-p>")
                window.update()
                window.canvas.event_generate("<KeyPress-x>")
                window.canvas.event_generate("<KeyRelease-x>")
                window.update()
                excluded_notice = window.status.get().startswith("已排除候选")
                excluded_in_place = (window.candidates[candidate_index]["decision"] == "exclude" and
                                     window.candidate_filmstrip.has_index(candidate_index) and
                                     window.candidate_filmstrip.get_selection() == candidate_index)
                time.sleep(.06)
                window.update()
                window.canvas.event_generate("<KeyPress-x>")
                window.canvas.event_generate("<KeyRelease-x>")
                window.update()
                result["decision_shortcuts"] = ("passed" if excluded_in_place and
                    window.candidates[candidate_index]["decision"] == "meteor" and
                    window.candidates[candidate_index]["accepted"] else "failed")
                if r33:
                    result["decision_visible_feedback"] = "passed" if excluded_notice else "failed"
        window.output_dir.set(str(base / "results"))
        window.before_seconds.set("0")
        window.after_seconds.set("0")
        window.side_tabs.select(2)
        window.update()
        _click(window, window.clips_button)
        _wait(window, lambda: not window.busy, 40)
        clips = list((base / "results").rglob("*.mp4"))
        result["export"] = "passed" if clips and probe_video(clips[0]).duration > 0 else "failed"
        if r35:
            original = {"frame": 5, "last_frame": 5, "score": 48, "category": "suspected",
                        "accepted": False, "decision": "auto", "reason": "原待核"}
            excluded = {"frame": 7, "last_frame": 7, "score": 38, "category": "suspected",
                        "accepted": False, "decision": "exclude", "reason": "原排除",
                        "excluded_restore": {"decision": "auto", "accepted": False}}
            window.candidates = [dict(original), dict(excluded)]
            window.intervals = [VideoInterval(0, window.info.frames, "nonmeteor", 8.0)]
            window.manual_ranges = []
            window.merge_nearby.set(True)
            window._merge_settings_changed()
            window.candidate_filter.set("全部")
            window._show_candidates()
            joined = len(window.candidate_groups) == 1 and next(iter(window.candidate_groups.values()))["members"] == (0, 1)
            window.candidate_filmstrip.set_selection(0)
            window._decide_candidate(False)
            excluded_group = all(item["decision"] == "exclude" for item in window.candidates)
            window._decide_candidate(False)
            restored = window.candidates[0] == original and window.candidates[1] == excluded
            result["group_review_restore"] = "passed" if joined and excluded_group and restored else "failed"
            window.intervals = [VideoInterval(0, 10, "nonmeteor", 8.0),
                                VideoInterval(10, 12, "meteor", 1.0),
                                VideoInterval(12, 14, "nonmeteor", 30.0),
                                VideoInterval(14, 16, "meteor", 1.0),
                                VideoInterval(16, window.info.frames, "nonmeteor", 8.0)]
            window._refresh_playback_mapping()
            merged = window.effective_intervals
            result["accepted_gap_retimming"] = ("passed" if
                any(item.kind == "meteor" and item.start == 10 and item.end == 16 for item in merged) and
                window.intervals[2].kind == "nonmeteor" and window.intervals[2].peak == 30.0 else "failed")
            window.view = None
            window._draw_timeline()
            hit, _, _ = window._timeline_hit(window._timeline_x(13))
            result["merged_timeline_hit"] = ("passed" if hit is not None and
                window.intervals[hit].kind == "meteor" else "failed")
            window.candidates = [
                {"frame": 5, "last_frame": 5, "score": 95, "category": "suspected",
                 "accepted": True, "decision": "auto", "auto_eligible": True,
                 "ground_review_risk": "recurrent_ground_light", "reason": "复核样本"},
                {"frame": 7, "last_frame": 7, "score": 95, "category": "meteor",
                 "accepted": True, "decision": "meteor", "auto_eligible": True,
                 "reason": "人工确认"}]
            window.intervals = [VideoInterval(0, window.info.frames, "nonmeteor", 8.0)]
            window.manual_ranges = []
            window._rebuild_from_candidates(5)
            window._refresh_actions()
            _click(window, window.ground_reject_button)
            _wait(window, lambda: not window.busy, 10)
            protected = (not window.candidates[0]["accepted"] and
                         window.candidates[1]["accepted"] and
                         bool(window.candidates[0].get("ground_auto_removed_restore")))
            _click(window, window.ground_undo_button)
            _wait(window, lambda: not window.busy, 10)
            restored_ground = (window.candidates[0]["accepted"] and
                               window.candidates[1]["accepted"] and
                               "ground_auto_removed_restore" not in window.candidates[0])
            result["ground_remove_undo"] = "passed" if protected and restored_ground else "failed"
        if r34:
            top = tk.Toplevel(application)
            top.geometry("640x180+90+90")
            strip = CandidateFilmstrip(top, lambda _index: None, lambda: None)
            strip.pack(fill="both", expand=True)
            top.update()
            rows = [{"index": i, "time": str(i), "status": "待复核", "score": "50"}
                    for i in range(30)]
            strip.set_items(rows, selected_index=10)
            top.update()
            start = strip.canvas.canvasx(0)
            strip.set_selection(11, notify=True)
            top.update()
            still = abs(strip.canvas.canvasx(0) - start) <= 1
            strip.set_selection(12, notify=True)
            top.update()
            center = (12 * strip.CARD_STEP + strip.CARD_WIDTH / 2 - strip.canvas.canvasx(0))
            edge_centered = abs(center - strip.canvas.winfo_width() / 2) <= 1
            result["filmstrip_middle_static"] = "passed" if still else "failed"
            result["filmstrip_edge_center"] = "passed" if edge_centered else "failed"
            top.destroy()
        window._request_close()
    if any(value != "passed" for value in result.values()):
        raise AssertionError(result)
    return result
