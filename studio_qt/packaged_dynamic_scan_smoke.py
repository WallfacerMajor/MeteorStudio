"""Native Qt acceptance for explicit CPU and NVIDIA decode on a short clip."""

from copy import deepcopy
import subprocess
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QToolButton

from studio_qt.tests.acceptance_fixtures import snapshots
from video_meteor_core import ffmpeg_executable, ffmpeg_subprocess_options


def ground_mask_dialog(wait):
    def visible_dialog():
        dialog = QApplication.activeModalWidget()
        return dialog if dialog is not None and dialog.objectName() == "liveGroundMaskDialog" else None

    wait(visible_dialog, "ground mask confirmation after decoding the first frame")
    return visible_dialog()


def choose_ground_mask(click, wait, *, keep=False):
    dialog = ground_mask_dialog(wait)
    name = "liveGroundMaskConfirm" if keep else "liveGroundMaskSkip"
    button = dialog.findChild(QPushButton, name)
    wait(button.isEnabled, "ground mask decision becomes available")
    click(button)
    wait(lambda: QApplication.activeModalWidget() is not dialog, "ground mask decision closes the dialog")


def _test_clip(root):
    source = root / "hybrid-short.mp4"
    width, height, count = 260, 140, 650
    ffmpeg = ffmpeg_executable()
    assert ffmpeg is not None
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pixel_format", "gray", "-video_size", f"{width}x{height}", "-framerate", "25",
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
               "-threads", "2", "-pix_fmt", "yuv420p", "-g", "50", "-bf", "2", str(source)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, **ffmpeg_subprocess_options(ffmpeg)) as encoder:
        with encoder.stdin:
            for index in range(count):
                frame = np.full((height, width), 12, np.uint8)
                for start, y in ((65, 38), (390, 75), (540, 100)):
                    if start <= index <= start + 25:
                        position = index - start
                        cv2.circle(frame, (30 + position * 4, y + position // 3), 2, 230, -1)
                encoder.stdin.write(frame.tobytes())
        assert encoder.wait() == 0
    return source, count


def check(workbench, root, report, record, *, click, wait, native_dpi):
    import video_scan

    workbench.resize(1280, 800)
    source, frame_count = _test_clip(root)
    original = snapshots([source])
    click(workbench.home_page.home.findChild(QPushButton, "workflow_live_video"))
    project = workbench.current_project
    module = project.modules["live_video"]
    with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(source)], "")):
        click(module.canvas._empty.findChild(QPushButton))
    wait(module.source_ready, "the H.264 source frame was decoded")
    assert not module.scan_button.isEnabled(), "new media must wait for a ground mask decision"
    choose_ground_mask(click, wait)
    assert module.info.frames == frame_count
    if not module.decode_mode.isVisible():
        recognition = next(button for button in module.inspector.findChildren(QToolButton) if button.text() == "识别")
        module.inspector.ensureWidgetVisible(recognition)
        click(recognition)
    module.inspector.ensureWidgetVisible(module.auto_refine)
    if module.auto_refine.isChecked():
        click(module.auto_refine)
    assert not module.data["refine_after_scan"]

    scanner = video_scan.scan_video
    diagnostics = {}
    proof = report.with_name(f"{report.stem}-hybrid.png")

    def observing_scan(path, ignore, progress, *args, **kwargs):
        info, rows = scanner(path, ignore, progress, *args, **kwargs)
        diagnostics[kwargs["decode_mode"]] = deepcopy(getattr(info, "_hybrid_scan", {}))
        return info, rows

    def scan(mode):
        selector = module.decode_mode
        module.inspector.ensureWidgetVisible(selector)
        selector.showPopup()
        popup = selector.view()
        index = popup.model().index(selector.findData(mode), 0)
        popup.scrollTo(index)
        click(popup.viewport(), popup.visualRect(index).center())
        assert module.data["decode_mode"] == mode
        module.inspector.ensureWidgetVisible(module.scan_button)
        click(module.scan_button)
        if mode == "hybrid" and (modal := QApplication.activeModalWidget()) is not None:
            assert modal.grab().save(str(proof))
        wait(lambda: mode in diagnostics and not module.has_modal_scan(), f"{mode} scan completed", 75)
        assert mode == module.data["scan"]["decode_mode"], project._status_text.text()
        return deepcopy(module.data["scan"]["candidates"])

    with patch.object(video_scan, "scan_video", side_effect=observing_scan):
        software = scan("cpu")
        hybrid = scan("hybrid")

    hybrid_report = diagnostics["hybrid"]
    segments = sorted(hybrid_report["segments"], key=lambda row: row["start"])
    assert all(row["start"] < row["end"] for row in segments)
    assert segments[0]["start"] == 0 and segments[-1]["end"] == frame_count
    assert all(a["end"] == b["start"] for a, b in zip(segments, segments[1:]))
    loads = {mode: sum(item["end"] - item["start"] for item in segments if item["mode"] == mode)
             for mode in ("cpu", "nvidia")}
    assert sum(loads.values()) == frame_count and min(loads.values()) > 0, hybrid_report
    assert hybrid_report.get("fallback") is None, hybrid_report
    assert hybrid_report["ground_samples"] == frame_count, hybrid_report

    def detections(rows):
        return [(row["frame"], row["last_frame"], row["lines"], row["score"], row["category"], row["accepted"])
                for row in rows]

    all_frames = detections(software)
    split = hybrid_report["initial_split"]
    assert any(start < split < end for start, end, *_ in all_frames), (split, all_frames)
    assert detections(hybrid) == all_frames
    assert snapshots([source]) == original
    record["native"] = native_dpi(workbench)
    record["hybrid_scan"] = {"frames": frame_count, "cpu_owned": loads["cpu"], "nvidia_owned": loads["nvidia"],
                             "fallback": hybrid_report.get("fallback"), "handoff": hybrid_report.get("handoff"),
                             "crossed_initial_split": split, "candidate_count": len(all_frames),
                             "same_time_geometry_scores_and_decisions_as_cpu": True, "unchanged_source": True}
    if proof.is_file():
        record["hybrid_scan"]["screenshot"] = str(proof)
