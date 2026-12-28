"""Focused M3.3 alignment, control-point geometry and canvas regressions."""
from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

import ptgui_pipeline
from starpoint_bridge import bridge
from starpoint_bridge.test_bridge import synthetic
from studio_qt.app import MainWindow
from studio_qt.modules import workflow_widgets
from studio_qt.tests.acceptance_driver import click, wait_for
from studio_qt.tests.acceptance_fixtures import isolate_environment, snapshots
from studio_qt.tests.acceptance_m32_photos import reveal
from studio_qt.widgets.photo_canvas import PhotoCanvas


def _check_raw_proxy(root):
    width, height = 4800, 120
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    stars = [(1442.2, 56.6), (2451.4, 62.6), (3333.7, 78.5)]
    pixels = sum(np.exp(-((x - cx)**2 + (y - cy)**2) / 18) for cx, cy in stars)
    full = np.repeat(np.uint16(60000 * pixels)[..., None], 3, axis=2)
    calls = []

    class FakeRaw:
        sizes = SimpleNamespace(width=width, height=height, flip=6)

        def postprocess(self, **options):
            calls.append(options)
            return (cv2.resize(full, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
                    if options["half_size"] else full)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def centroids(path, geometry):
        proxy = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        points = []
        for cx, cy in stars:
            left, top = (int(cx / 2) - 8, int(cy / 2) - 8)
            crop = proxy[top:top + 16, left:left + 16]
            moments = cv2.moments(crop)
            points.append((moments["m10"] / moments["m00"] + left,
                           moments["m01"] / moments["m00"] + top))
        return bridge.full_coordinates(points, geometry)

    path = root / "camera.NEF"
    half, whole = root / "half.png", root / "whole.png"
    with patch.object(bridge.rawpy, "imread", return_value=FakeRaw()), patch(
            "pretrained_detection.write_alignment_sky_sidecar"):
        half_geometry = bridge.make_proxy(path, half)
        full_geometry = bridge.make_proxy(path, whole, allow_half_size=False)
    assert all(call["user_flip"] == 0 for call in calls)
    assert [call["half_size"] for call in calls] == [True, False]
    assert [half_geometry["width"], half_geometry["height"]] == [width, height]
    assert all(ext in bridge.SUFFIXES for ext in (".cr3", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"))
    confidence = np.max(np.linalg.norm(centroids(half, half_geometry) - centroids(whole, full_geometry), axis=1))
    assert confidence < .5
    detected = {0: (half, [], half_geometry)}
    with np.testing.assert_raises_regex(ValueError, "尺寸.*不一致"):
        bridge.validate_raw_geometry({"project": {"imagegroups": [{"size": [120, 4800]}]}}, [path], detected)
    bridge.validate_raw_geometry({"project": {"imagegroups": [{"size": [4800, 120]}]}}, [path], detected)
    return float(confidence)


def _check_mipmap():
    canvas = PhotoCanvas()
    canvas.resize(650, 390)
    canvas.show()
    rng = np.random.default_rng(92)
    source = rng.integers(0, 128, (1507, 3081, 3), dtype=np.uint8)
    compare = np.zeros_like(source)
    canvas.set_image(source, original=compare)
    wait_for(lambda: canvas.zoom * canvas.devicePixelRatioF() < .5, "low physical zoom")
    proxy = canvas._image_for_scale()
    reference = canvas._image_for_scale(comparison=True)
    assert max(proxy.width(), proxy.height()) == 2048
    assert max(reference.width(), reference.height()) == 2048
    assert reference.pixelColor(300, 300) == QColor("black")
    before = canvas.display_rect()
    image_box = (201, 131, 277, 198)
    tile = np.full((67, 76, 3), 240, dtype=np.uint8)
    canvas.patch_image(image_box, tile)
    source[131:198, 201:277] = tile
    expected = PhotoCanvas()
    expected.resize(650, 390)
    expected.set_image(source)
    assert proxy == expected._image_for_scale()
    assert before == canvas.display_rect()
    canvas.actual_size()
    assert canvas._image_for_scale().width() == 3081
    assert canvas._image_for_scale().pixelColor(220, 150) == QColor(240, 240, 240)
    point = (1423, 721)
    result = canvas.image_point(canvas.widget_point(point))
    assert abs(result.x() - point[0]) < 1e-6 and abs(result.y() - point[1]) < 1e-6
    canvas.close()
    return {"width": proxy.width(), "roi": list(image_box)}


def _check_pair_template(root):
    paths = [root / name for name in ("pair-base.tif", "pair-old.tif", "pair-new.tif", "pair-sky.jpg")]
    for path, size in zip(paths, [(940, 620), (760, 540), (820, 560), (940, 620)]):
        Image.new("RGB", size).save(path)
    def group(path, size):
        pos = {"params": {"yaw": 3, "pitch": 2, "roll": 1}}
        return {"size": size, "images": [{"filename": str(path), "metadata": {"iso": 100},
                                          "photometric": {"whitepoint": 7}}],
                "position": pos, "linkable": {"position": pos}}

    skeleton = {"project": {"imagegroups": [group(paths[0], [940, 620]), group(paths[1], [760, 540])],
                            "controlpoints": [{"outdated": True}], "hasbeenoptimized": True}, "assets": []}
    ready, sky = root / "cloned-ready.pts", root / "cloned-sky.pts"
    ptgui_pipeline._materialize_pair_template(skeleton, (paths[0], paths[2]), ((940, 620), (820, 560)), ready)
    ptgui_pipeline._materialize_pair_template(skeleton, (paths[3], paths[2]), ((940, 620), (820, 560)), sky)
    a, b = [json.loads(path.read_text(encoding="utf-8"))["project"] for path in (ready, sky)]
    assert [g["images"][0]["filename"] for g in a["imagegroups"]] == list(map(str, (paths[0], paths[2])))
    assert a["imagegroups"][0]["images"][0]["metadata"]["iso"] == 100
    assert b["imagegroups"][0]["images"][0]["metadata"]["pixelformat"] == {"datatype": "u8", "channels": 3}
    assert a["imagegroups"][1]["size"] == [820, 560] and a["controlpoints"] == []
    assert skeleton["project"]["imagegroups"][1]["size"] == [760, 540]
    return True


def run_alignment_checks(root, evidence=None, capture=None):
    """Drive two Qt alignment modes with isolated files and external software."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    isolate_environment(root / "profile")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(autosave_path=root / "isolated.meteorqt", restore_autosave=False)
    window.show()
    window.set_module("alignment")
    module = window.alignment
    photos = root / "input"
    photos.mkdir()
    paths = [photos / name for name in ("meteor-a.png", "meteor-b.png", "reference.png")]
    for path, color in zip(paths, ("#164084", "#1f3885", "#51211f")):
        image = Image.new("RGB", (900, 600), color)
        draw = ImageDraw.Draw(image)
        for x, y, strength in np.random.default_rng(76).integers((10, 10, 115), (890, 590, 254), (280, 3)):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(strength, strength, strength))
        image.save(path)
    before = snapshots(paths)
    items = [{"path": str(path), "width": 900, "height": 600, "tracks": [[14, 18, 44, 48]]}
             for path in paths[:2]]

    release = threading.Event()
    finish = threading.Event()
    captures = {}
    capture = capture or (lambda workbench, canvases, folder, caption:
                          _capture(workbench, canvases[0], folder, caption))

    def click_row(tree, index, modifiers=Qt.KeyboardModifier.NoModifier):
        row = tree.topLevelItem(index)
        click(tree.viewport(), modifiers, point=QPoint(24, tree.visualItemRect(row).center().y()))

    try:
        with patch.object(workflow_widgets, "read_photo", wraps=workflow_widgets.read_photo) as loads:
            module.import_screening(items)
            wait_for(lambda: module._shown_path == str(paths[0]), "alignment source A")
            click(reveal(module.mid_reference))
            assert module.reference == str(paths[1])
            for row in (1, 0, 1, 0):
                click_row(module.align_list, row)
                wait_for(lambda: module._shown_path == str(paths[row]), "cached alignment photo")
            assert loads.call_count == 2
        module.import_screening(items, str(paths[2]), (900, 600))
        wait_for(lambda: not module._reference_pending, "reference metadata")
        module.reference_focal.setValue(20)
        module.focal.setValue(20)

        def fake_run(base, sources, target, *_executables, progress, item_progress, cancel_check, **_):
            first = ptgui_pipeline.AlignmentItem(str(sources[0]), "可对齐", 18, 1.2,
                                                 source_size=(900, 600))
            item_progress(0, first)
            progress(48, "星点分析 1/2")
            assert release.wait(15), "waiting for live UI check"
            cancel_check()
            aligned = target / "aligned.tif"
            with Image.open(base) as image:
                ImageDraw.Draw(image).line(((180, 224), (325, 296)), fill="#eeece1", width=2)
                image.save(aligned)
            first.status = "已导出"
            first.output_size = (900, 600)
            first.output_layer = str(aligned)
            first.aligned_tracks = [{"track_index": 0, "aligned_start_normalized": [.1, .1],
                                     "aligned_end_normalized": [.2, .2]}]
            second = ptgui_pipeline.AlignmentItem(str(sources[1]), "需处理", source_size=(900, 600))
            progress(88, "已输出对齐图 1/2")
            item_progress(0, first)
            assert finish.wait(15), "waiting for comparison check"
            result = {"items": [asdict(first), asdict(second)], "base_layer": str(base), "base_size": [900, 600]}
            (target / "alignment_manifest.json").write_text(json.dumps(result), encoding="utf-8")
            return SimpleNamespace(project_dir=str(target))

        with patch.object(ptgui_pipeline, "run_alignment_pipeline", fake_run), patch.object(
                module, "_software", return_value=(Path("siril-fixture"), Path("ptgui-fixture"))):
            click(module.align_button)
            wait_for(lambda: module.align_list.topLevelItem(0).text(1) == "已匹配星点", "live individual star row")
            assert module.align_list.topLevelItem(0).text(2) == "1.20 px"
            assert window.filmstrip.model.items[0]["badge"] == "已匹配星点"
            assert window._progress_cancel.isVisible()
            assert not any(dialog.isVisible() for dialog in window.findChildren(QDialog))
            release.set()
            wait_for(lambda: module.align_list.topLevelItem(0).text(1) == "已对齐", "live rendered row")
            wait_for(lambda: module.canvas.image_for_thumbnail().pixelColor(220, 244).red() > 120,
                     "viewing aligned image before batch finishes")
            if evidence:
                click(reveal(module.split), point=QPoint(8, module.split.height() // 2))
                captures["alignment"] = capture(window, (module.canvas,), evidence, "对齐_直跑进度与参考图对比")
                click(reveal(module.split), point=QPoint(8, module.split.height() // 2))
            finish.set()
            wait_for(module.handoff_button.isEnabled, "completed alignment handoff")
        wait_for(lambda: module.canvas._compare is not None and
                 module.canvas._compare.pixelColor(0, 0) == QColor("#51211f"), "reference comparison decoded")
        origin = module.canvas.display_rect()
        module.canvas.setFocus()
        QTest.keyPress(module.canvas, Qt.Key.Key_Backslash)
        assert module.canvas._comparison and module.canvas.display_rect() == origin
        QTest.keyRelease(module.canvas, Qt.Key.Key_Backslash)
        assert not module.canvas._comparison
        click(reveal(module.split), point=QPoint(8, module.split.height() // 2))
        assert module.canvas._split and module.canvas.display_rect() == origin
        with patch.object(window, "import_composite") as handoff:
            click(module.handoff_button)
            wait_for(lambda: handoff.called, "dimension-preserving alignment handoff")
            args, kwargs = handoff.call_args
            assert kwargs["base_size"] == [900, 600]
            assert (args[0][0]["aligned_width"], args[0][0]["aligned_height"]) == (900, 600)
        for row in (0, 1):
            reveal(module.align_list)
            click_row(module.align_list, row, Qt.KeyboardModifier.ControlModifier if row else Qt.KeyboardModifier.NoModifier)
        QTest.keyClick(module.align_list, Qt.Key.Key_Delete)
        assert module.align_list.topLevelItemCount() == 0
        QTest.keyClick(module.align_list, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        wait_for(lambda: module.align_list.topLevelItemCount() == 2, "global undo restores deleted alignment rows")
        assert module.align_list.topLevelItem(0).text(1) == "已对齐"
        QTest.keyClick(module.align_list, Qt.Key.Key_Z,
                       Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        wait_for(lambda: module.align_list.topLevelItemCount() == 0, "global redo removes the same rows")
        assert snapshots(paths) == before

        click(module._modes.button(1))
        bridge_photos, *_ = synthetic(photos)
        isolated = photos / "clouds.png"
        Image.new("L", (1200, 800), 10).save(isolated)
        bridge_photos = [*bridge_photos, isolated]
        project = photos / "group.pts"
        data = {"project": {"imagegroups": [{"size": [1200, 800], "images": [{"filename": str(path)}]}
                                            for path in bridge_photos], "controlpoints": []}}
        project.write_text(json.dumps(data), encoding="utf-8")
        group_originals = snapshots([*bridge_photos, project])
        module.import_paths([str(project)])
        reveal(module.group_list)
        click_row(module.group_list, 0)
        QTest.keyClick(module.group_list, Qt.Key.Key_Delete)
        assert module.group_list.topLevelItemCount() == 3 and not module.clear_group.isEnabled()
        siril = window.registry.resolve("siril")
        native_group = None
        if siril:
            click(module.group_button)
            wait_for(lambda: module._operation is None, "Siril group control points", 45)
            native_group = module.group_result
            assert "inputs_unchanged" in native_group, (
                native_group.get("error", window._module_status),
                [(image.get("stars"), image.get("error")) for image in native_group.get("images", [])],
            )
            assert native_group["inputs_unchanged"] and native_group["added_points"] > 0
            assert native_group["isolated_images"] == [3] and "input_sha256" not in native_group
            assert int(module.group_list.topLevelItem(0).text(1)) > 20
            bad = module.group_list.topLevelItem(2)
            assert "未连接" in bad.text(2) and bad.text(3)
            assert module.open_ptgui_result.isEnabled()
            if window.registry.resolve("ptgui"):
                with patch("studio_qt.modules.alignment_module.subprocess.Popen") as open_project:
                    click(module.open_ptgui_result)
                    assert open_project.call_args.args[0][1] == native_group["output_project"]
            if evidence:
                reveal(module.group_list)
                captures["group"] = capture(window, (module.canvas,), evidence, "对齐_整组控制点诊断表")
        assert snapshots([*bridge_photos, project]) == group_originals
        return {
            "half_size_centroid_error_px": _check_raw_proxy(root),
            "mipmap": _check_mipmap(),
            "pair_template_clone": _check_pair_template(root),
            "alignment_delete_roundtrip": True,
            "alignment_table": "Qt clicks and keyboard, fixture PTGui backend",
            "alignment_lru_reads": loads.call_count,
            "captures": captures,
            "native_group": None if native_group is None else {
                "stars": [image.get("stars") for image in native_group["images"]],
                "isolated": native_group["isolated_images"], "points": native_group["added_points"]},
        }
    finally:
        release.set()
        finish.set()
        window.dirty = False
        window.close()
        app.processEvents()


def _capture(window, canvas, evidence, caption):
    from studio_qt.packaged_smoke import _native_dpi
    from studio_qt.tests.m33_screen_checks import resize_physical_client

    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    result = {}
    for width, height in ((1280, 800), (1050, 670)):
        resize_physical_client(window, width, height)
        dpi = _native_dpi(window)
        assert dpi == {"platform": "windows", "dpr": 1.5, "GetDpiForWindow": 144}, dpi
        ratio = canvas.viewport_rect().height() / window.height()
        assert ratio >= .55, (width, height, ratio)
        frame = window.screen().grabWindow(int(window.winId()))
        assert (frame.width(), frame.height()) == (width, height)
        assert frame.save(str(evidence / f"{caption}_{width}x{height}.png"))
        result[f"{width}x{height}"] = {"canvas_height_ratio": ratio, **dpi}
    return result
