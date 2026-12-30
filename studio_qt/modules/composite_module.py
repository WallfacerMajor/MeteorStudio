"""Layer-based meteor editor for the Qt workbench."""
from __future__ import annotations

import math
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import gettempdir
from threading import Event

import numpy as np
import cv2
from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from meteor_composer_core import (
    alignment_tracks_to_strokes, analyze_meteor_blend_parameters, apply_auto_blend_parameters,
    detection_preview, drop_fixed_position_candidate_strokes, image_info,
)
from panorama_composite import panorama_track_weight
from studio_qt.modules.composite_engine import (
    BLEND, BLEND_MODES, IMAGE_SUFFIXES, RAW_SUFFIXES, CompositePreview, FrameCache, MeteorLayer,
    add_to_layer, annotations, changed_regions, detect_source, export_layers, intersection,
    layer_box, layer_crop, layer_frame, paint_layer, pair_paths, transformed_layer,
)
from studio_qt.modules.home_module import ElidedLabel
from studio_qt.modules.panorama_editor import (
    PanoramaPreview, anchor_detail, auto_align_panorama, eraser_polygons, export_panorama,
    fit_anchors, measure_anchors, panorama_info, panorama_tracks, project_eraser_points,
    snap_star, source_dimensions, track_in_canvas,
)
from studio_qt.modules.workflow_widgets import InspectorFooter
from studio_qt.photo_workflow_inputs import developed_base
from studio_qt.shortcuts import shortcut_text
from studio_qt.widgets.photo_canvas import PhotoCanvas, photo_image
from studio_qt.widgets.parameter_slider import ParameterSlider


_FILTER = "照片 (" + " ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES)) + ")"
_LEFT = Qt.MouseButton.LeftButton
_RIGHT = Qt.MouseButton.RightButton
_ALT = Qt.KeyboardModifier.AltModifier
_CTRL = Qt.KeyboardModifier.ControlModifier
_META = Qt.KeyboardModifier.MetaModifier
_SHIFT = Qt.KeyboardModifier.ShiftModifier
_DEFAULT_BATCH_SCORE = 80
_MODES = ("combined", "separate", "panorama")
_MODE_LABELS = ("合到同一底图", "同名分别输出", "银拱全景合成")
_TOOLS = {
    "move": ("移动与变换", "V", "V"),
    "paint": ("画笔标记流星", "B", "B"),
    "erase": ("橡皮擦", "E", "E"),
    "remove": ("框选删除流星", "R", "R"),
    "hand": ("手型平移", "P / G 或按住空格", "G"),
    "compare": ("按住对比原图", "\\", "Backslash"),
}


def _icon(name):
    screen = QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen is not None else 1.
    size = int(math.ceil(22 * ratio))
    image = QPixmap(size, size)
    image.setDevicePixelRatio(ratio)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#dbe6ef"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    def lines(*points):
        for a, b in zip(points, points[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
    if name == "move":
        lines((11, 3), (11, 19))
        lines((3, 11), (19, 11))
        lines((8, 6), (11, 3), (14, 6))
        lines((8, 16), (11, 19), (14, 16))
        lines((6, 8), (3, 11), (6, 14))
        lines((16, 8), (19, 11), (16, 14))
    elif name == "paint":
        lines((8, 13), (15, 4), (18, 4), (18, 7), (11, 15), (8, 13))
        lines((8, 13), (5, 14), (4, 18), (8, 18), (11, 15))
    elif name == "erase":
        lines((5, 14), (13, 5), (19, 10), (12, 18), (9, 18), (5, 14))
        lines((8, 11), (14, 16))
        lines((12, 18), (19, 18))
    elif name == "remove":
        p.setPen(QPen(QColor("#dbe6ef"), 1.5, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(4, 4, 14, 14))
    elif name == "hand":
        lines((7, 12), (7, 6), (9, 5), (10, 6), (10, 10), (10, 4), (12, 3),
              (13, 5), (13, 10), (14, 6), (16, 6), (16, 11), (18, 9), (19, 11),
              (17, 17), (14, 19), (10, 19), (6, 15), (4, 12), (5, 11), (7, 12))
    elif name == "compare":
        p.drawRect(QRectF(4, 5, 14, 12))
        lines((11, 3), (11, 19))
        lines((5, 15), (9, 11), (10, 12))
    elif name in ("visible", "hidden"):
        lines((3, 11), (6, 8), (11, 6), (16, 8), (19, 11), (16, 14), (11, 16), (6, 14), (3, 11))
        p.drawEllipse(QPointF(11, 11), 2.5, 2.5)
        if name == "hidden":
            lines((4, 18), (18, 4))
    elif name in ("locked", "unlocked"):
        p.drawRoundedRect(QRectF(4, 10, 14, 9), 1.2, 1.2)
        if name == "locked":
            p.drawArc(QRectF(7, 3, 8, 12), 0, 180 * 16)
        else:
            p.drawArc(QRectF(8, 2, 8, 10), 0, 200 * 16)
    p.end()
    return QIcon(image)


def _push(text, name, callback=None):
    button = QPushButton(text)
    button.setObjectName(name)
    if callback:
        button.clicked.connect(callback)
    return button


def _row_layout(widget, vertical=False, margins=(0, 0, 0, 0), spacing=5):
    layout = QVBoxLayout(widget) if vertical else QHBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return layout


def _initialize_preview(identity, layers, build_blend, cancelled, panorama=None, exposure=0.):
    """Create an isolated full-resolution backing frame outside the UI thread."""
    base, sources, originals, *_ = identity
    if panorama is not None:
        preview = PanoramaPreview(base, panorama, FrameCache(), cancelled=cancelled)
        if cancelled.is_set() or not build_blend:
            return preview, None
        frame = photo_image(preview.base_rgb)
        for box in changed_regions(preview.bounds().values()):
            if cancelled.is_set():
                return None
            composed = preview.compose(box)
            if composed is not None:
                coords, pixels = composed
                painter = QPainter(frame)
                painter.drawImage(QPointF(*coords[:2]), photo_image(pixels))
                painter.end()
        preview.flush_patches()
        return preview, frame
    preview = CompositePreview(base, sources, dict(originals), FrameCache(), exposure)
    if cancelled.is_set() or not build_blend:
        return preview, None
    frame = photo_image(preview.base_rgb)
    preview.prime(layers)
    for box in changed_regions(list(preview.bounds(layers).values())):
        if cancelled.is_set():
            return None
        patch = preview.compose(layers, box, cancelled=cancelled)
        if patch is None:
            return None
        painter = QPainter(frame)
        painter.drawImage(QPointF(box[0], box[1]), photo_image(patch))
        painter.end()
    preview.flush_patches()
    return preview, frame


def _detect_photos(pairs, cancelled, progress):
    """Decode each base once and keep at most two source frames in flight."""
    found, errors = {}, []
    if not pairs:
        return found, errors, 0
    groups = {}
    for path, base in pairs.items():
        groups.setdefault(base, []).append(path)

    def detect(path, shape, clean):
        if cancelled.is_set():
            return []
        source = FrameCache(budget=0).frame(path, shape)
        return [] if cancelled.is_set() else detect_source(source, clean)

    with ThreadPoolExecutor(max_workers=min(2, len(pairs)), thread_name_prefix="qt-detect-photo") as pool:
        for base, paths in groups.items():
            if cancelled.is_set():
                break
            try:
                rgb = FrameCache(budget=0).frame(base)
                shape = rgb.shape[:2]
                clean, _ = detection_preview(rgb)
                del rgb
                clean.setflags(write=False)
            except (OSError, ValueError, RuntimeError) as error:
                errors.extend((path, str(error)) for path in paths)
                progress(len(found) + len(errors), len(pairs))
                continue
            pending = {}
            iterator = iter(paths)

            def submit_next():
                path = next(iterator, None)
                if path is not None and not cancelled.is_set():
                    pending[pool.submit(detect, path, shape, clean)] = path

            submit_next()
            submit_next()
            while pending and not cancelled.is_set():
                done, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                for job in done:
                    path = pending.pop(job)
                    try:
                        found[path] = job.result()
                    except Exception as error:
                        errors.append((path, str(error)))
                    if not cancelled.is_set():
                        progress(len(found) + len(errors), len(pairs))
                        submit_next()
    removed = 0
    if len(pairs) > 1 and not cancelled.is_set():
        removed = drop_fixed_position_candidate_strokes(found, [Path(path) for path in pairs])
    failed = {path for path, _ in errors}
    return {path: found.get(path, []) for path in pairs if path not in failed}, errors, removed


class _Section(QWidget):
    def __init__(self, name, expanded=False):
        super().__init__()
        layout = _row_layout(self, True, spacing=3)
        self.header = QToolButton()
        self.header.setText(name)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setObjectName("inspectorSection")
        self.header.setProperty("section", True)
        self.content = QWidget()
        self.form = QGridLayout(self.content)
        self.form.setContentsMargins(5, 2, 5, 5)
        self.form.setHorizontalSpacing(8)
        self.form.setVerticalSpacing(5)
        self.form.setColumnStretch(1, 1)
        layout.addWidget(self.header)
        layout.addWidget(self.content)
        self.header.toggled.connect(self._show)
        self._show(expanded)

    def _show(self, expanded):
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.content.setVisible(expanded)

    def add(self, title, control):
        row = self.form.rowCount()
        if title:
            label = QLabel(title)
            label.setBuddy(control)
            self.form.addWidget(label, row, 0)
            self.form.addWidget(control, row, 1)
        else:
            self.form.addWidget(control, row, 0, 1, 2)
        return label if title else None


class CompositeModule(QWidget):
    roiUpdated = Signal(object)
    detectionFinished = Signal(object)
    detectionProgress = Signal(object)
    initialPreviewFinished = Signal(object)
    anchorDetailFinished = Signal(object)
    replacementFinished = Signal(object)
    panoramaJobFinished = Signal(object)
    panoramaJobProgress = Signal(object)

    def __init__(self, window=None):
        super().__init__(window)
        self.window_api = window
        self.sources = []
        self.base_paths = []
        self.originals = {}
        self.layers = []
        self.current_path = ""
        self.mode = "combined"
        self.panorama_pts = ""
        self.panorama_pairs = {}
        self.panorama_placements = {}
        self.panorama_automatic = {}
        self.panorama_replacements = {}
        self.panorama_verified_visible = set()
        self.panorama_global_ev = 0.
        self.panorama_assume_srgb = False
        self._replacement_job = None
        self._panorama_job = None
        self._pending_star = None
        self._anchor_detail = None
        self._anchor_detail_request = None
        self._anchor_images = {}
        self._anchor_hover = {}
        self.view = "blend"
        self.tool = "move"
        self.show_masks = False
        self.base_exposure = 0.
        self._handoff_sizes = {}
        self._handoff_preview = False
        self.brush_width = 24
        self.eraser_width = 28
        self.feather = 5
        self.threshold = 0
        self.batch_threshold = _DEFAULT_BATCH_SCORE
        self.proposals = {}
        self.cache = FrameCache()
        self.preview = None
        self._preview_identity = None
        self._preview_frame = None
        self._exposure_frame = None
        self._compare_key = None
        self._canvas_identity = None
        self._retain_view_after_load = False
        self._mask_cache = {}
        self._history = []
        self._future = []
        self._selected = set()
        self._hover_layer = None
        self._gesture = None
        self._anchor = None
        self._slider_before = None
        self._slider_layers = {}
        self._editing_slider = None
        self._syncing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qt-composite")
        self._preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qt-composite-preview")
        self._initial_request = None
        self._closed = False
        self._detect_job = None
        self._detect_stop = None
        self.detectionFinished.connect(self._detection_ready)
        self.detectionProgress.connect(self._detection_progress)
        # A completed Future can invoke its callback inline on the GUI thread.
        # Apply its preview after the caller has finished showing the loading state.
        self.initialPreviewFinished.connect(self._initial_preview_ready, Qt.ConnectionType.QueuedConnection)
        self.anchorDetailFinished.connect(self._anchor_detail_ready)
        self.replacementFinished.connect(self._replacement_ready)
        self.panoramaJobFinished.connect(self._panorama_job_ready)
        self.panoramaJobProgress.connect(self._panorama_job_progress)
        self._anchor_detail_timer = QTimer(self)
        self._anchor_detail_timer.setSingleShot(True)
        self._anchor_detail_timer.setInterval(90)
        self._anchor_detail_timer.timeout.connect(self._request_anchor_detail)
        self._patch_flush_timer = QTimer(self)
        self._patch_flush_timer.setSingleShot(True)
        self._patch_flush_timer.setInterval(160)
        self._patch_flush_timer.timeout.connect(self._flush_preview_patches)
        self._build()
        self._refresh()
        app = QApplication.instance()
        app.installEventFilter(self)
        self.destroyed.connect(lambda *_: self.shutdown())

    def _build(self):
        root = _row_layout(self, spacing=0)
        self.toolbar = QFrame()
        self.toolbar.setFixedWidth(44)
        self.toolbar.setObjectName("canvasToolbar")
        tools = _row_layout(self.toolbar, True, (5, 7, 5, 5), 5)
        self.tool_buttons = {}
        group = QButtonGroup(self)
        for key, (title, hint, _shortcut) in _TOOLS.items():
            button = QToolButton()
            button.setObjectName(f"compositeTool{key.title()}")
            button.setIcon(_icon(key))
            button.setIconSize(QSize(21, 21))
            button.setFixedSize(34, 34)
            button.setStyleSheet("QToolButton { padding: 2px; min-height: 0px; }")
            button.setToolTip(f"{title} ({hint})")
            button.setAccessibleName(title)
            if key == "compare":
                button.pressed.connect(lambda: self.canvas.set_comparison(True))
                button.released.connect(lambda: self.canvas.set_comparison(False))
            else:
                button.setCheckable(True)
                group.addButton(button)
                button.clicked.connect(lambda _checked=False, kind=key: self.set_tool(kind))
            self.tool_buttons[key] = button
            tools.addWidget(button)
        self.anchor_tool = _push("点选\n锚星", "compositeToolAnchor", lambda: self.set_tool("anchor"))
        self.anchor_tool.setToolTip("点选锚星：在原片和银拱底图中配对同一颗星")
        self.anchor_tool.setAccessibleName("点选锚星")
        self.anchor_tool.setCheckable(True)
        self.anchor_tool.setStyleSheet("QPushButton { padding: 2px 0; min-height: 0; }")
        group.addButton(self.anchor_tool)
        self.tool_buttons["anchor"] = self.anchor_tool
        tools.addWidget(self.anchor_tool)
        self.split_button = _push("分割\n对比", "compositeSplitWipe")
        self.split_button.setAccessibleName("分割对比")
        self.split_button.setCheckable(True)
        self.split_button.setStyleSheet("QPushButton { padding: 2px 0; min-height: 0; }")
        self.split_button.setToolTip("拖动分割线，左侧显示干净底图，右侧显示融合结果。\\ 可临时查看整张底图。")
        self.split_button.toggled.connect(self._sync_split)
        tools.addWidget(self.split_button)
        tools.addStretch()
        root.addWidget(self.toolbar)
        middle = QWidget()
        center = _row_layout(middle, True, spacing=0)
        options = self.canvas_options = QFrame()
        options.setObjectName("compositeOptions")
        options.setFixedHeight(40)
        row = _row_layout(options, margins=(7, 4, 7, 4), spacing=4)
        self.detect_button = _push("找当前图流星", "compositeDetect", self.start_detection)
        row.addWidget(self.detect_button)
        self.detect_all = _push("自动找全部", "compositeDetectAll", lambda: self.start_detection(all_photos=True))
        row.addWidget(self.detect_all)
        self.cancel_detection_button = _push("取消检测", "compositeCancelDetection", self.cancel_detection)
        self.cancel_detection_button.hide()
        row.addWidget(self.cancel_detection_button)
        self.detect_more = _push("找流星", "compositeDetectMenu")
        detect_menu = QMenu(self.detect_more)
        detect_menu.addAction("找当前图流星", self.start_detection)
        detect_menu.addAction("自动找全部", lambda: self.start_detection(all_photos=True))
        detect_menu.addAction("取消检测", self.cancel_detection)
        self.detect_more.setMenu(detect_menu)
        row.addWidget(self.detect_more)
        row.addStretch(1)
        self.tool_options = QStackedWidget()
        self.tool_options.setFixedHeight(34)
        brush_options = QWidget()
        brush_row = _row_layout(brush_options, spacing=4)
        self.width_slider = self._slider(1, 240, self.brush_width, "compositeBrushWidth")
        self.width_slider.setToolTip("画笔或橡皮擦直径，单位为原图像素。按住 Alt 临时切换。")
        self.width_slider.setAccessibleName("画笔或橡皮擦宽度")
        self.width_slider.valueChanged.connect(self._width_changed)
        self.width_value = self.width_slider.readout
        self.feather_slider = self._slider(0, 64, self.feather, "compositeBrushFeather")
        self.feather_slider.setToolTip("新笔画羽化，单位为原图像素")
        self.feather_slider.setAccessibleName("新笔画羽化")
        self.feather_slider.valueChanged.connect(self._feather_changed)
        self.feather_value = self.feather_slider.readout
        width_title = QLabel("宽度")
        feather_title = QLabel("羽化")
        self.width_slider.set_reset_label(width_title)
        self.feather_slider.set_reset_label(feather_title)
        self.width_slider.setFixedWidth(74)
        self.feather_slider.setFixedWidth(60)
        alt_hint = self.brush_alt_hint = QLabel("Option 切换" if sys.platform == "darwin" else "Alt 切换")
        alt_hint.setProperty("muted", True)
        for control in (width_title, self.width_slider, self.width_value, feather_title,
                        self.feather_slider, self.feather_value, alt_hint):
            brush_row.addWidget(control)
        brush_row.addSpacing(10)
        self.brush_hint = QLabel()
        self.brush_hint.setProperty("muted", True)
        brush_row.addWidget(self.brush_hint)
        self.paint_new = _push("切到素材画新流星", "compositePaintNew", lambda: self.set_view("material"))
        brush_row.addWidget(self.paint_new)
        brush_row.addStretch(1)
        brush_row.setContentsMargins(7, 0, 7, 1)
        brush_options.setToolTip("按住 Alt 临时切换画笔和橡皮擦")
        self.tool_options.addWidget(brush_options)
        move_options = QWidget()
        move_row = _row_layout(move_options)
        move_row.setContentsMargins(7, 0, 7, 1)
        self.source_toggle = _push("切换来源", "compositeSourceMode", self._toggle_source)
        self.restore_button = _push("恢复原位", "compositeRestore", self._restore_geometry)
        self.delete_button = _push("删除流星", "compositeDelete", self._delete_selected)
        for control in (self.source_toggle, self.restore_button, self.delete_button):
            move_row.addWidget(control)
        move_row.addStretch()
        self.tool_options.addWidget(move_options)
        self.tool_options.addWidget(QWidget())
        anchor_options = QWidget()
        anchor_row = _row_layout(anchor_options, margins=(7, 0, 7, 1))
        self.anchor_status = QLabel()
        self.anchor_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        anchor_row.addWidget(self.anchor_status, 1)
        self.anchor_undo = _push("撤销锚星", "compositeUndoAnchor", self._undo_anchor)
        self.anchor_apply = _push("应用锚星", "compositeApplyAnchors", self._apply_anchors)
        anchor_row.addWidget(self.anchor_undo)
        anchor_row.addWidget(self.anchor_apply)
        self.tool_options.addWidget(anchor_options)
        self.view_buttons = {}
        views = QButtonGroup(self)
        for key, title in (("material", "素材"), ("base", "底图"), ("blend", "融合"), ("sources", "来源")):
            button = _push(title, f"compositeView{key.title()}")
            button.setFixedWidth(43)
            button.setCheckable(True)
            button.setToolTip({"blend": "显示融合", "sources": "显示来源"}.get(key, title))
            views.addButton(button)
            button.clicked.connect(lambda _checked=False, view=key: self.set_view(view))
            row.addWidget(button)
            self.view_buttons[key] = button
        fit = self.fit_button = _push("适合", "compositeFit", lambda: self.canvas.fit())
        fit.setToolTip(shortcut_text("适合窗口（F / Ctrl+0）"))
        actual = self.actual_button = _push("1:1", "compositeActualSize", lambda: self.canvas.actual_size())
        actual.setToolTip("按原图像素查看")
        fit.setFixedWidth(43)
        actual.setFixedWidth(38)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(48)
        for control in (fit, actual, self.zoom_label):
            row.addWidget(control)
        self.canvas_more = _push("画布", "compositeCanvasMenu")
        self.canvas_more.setToolTip("调整画布视图、画笔和所选流星")
        view_menu = QMenu(self.canvas_more)
        view_menu.addAction("适合窗口 (F)", self.canvas_fit)
        view_menu.addAction("查看原始像素 (1:1)", self.canvas_actual_size)
        self.compact_mask_action = view_menu.addAction("显示蒙版 (M)")
        self.compact_mask_action.setCheckable(True)
        self.compact_mask_action.toggled.connect(self._show_masks_changed)
        view_menu.addSeparator()
        self.compact_material_action = view_menu.addAction("切到素材画新流星", lambda: self.set_view("material"))
        self.compact_source_action = view_menu.addAction("切换流星来源", self._toggle_source)
        self.compact_reset_action = view_menu.addAction("恢复流星原位", self._restore_geometry)
        self.compact_delete_action = view_menu.addAction("删除流星", self._delete_selected)
        for title, callback, high in (("笔刷宽度", self._width_changed, 240), ("羽化", self._feather_changed, 64)):
            action = QWidgetAction(view_menu)
            widget = QWidget()
            controls = _row_layout(widget, margins=(9, 1, 9, 1))
            controls.addWidget(QLabel(title), 1)
            spin = QSpinBox()
            spin.setRange(1 if high == 240 else 0, high)
            spin.setSuffix(" px")
            spin.valueChanged.connect(callback)
            controls.addWidget(spin)
            action.setDefaultWidget(widget)
            view_menu.addAction(action)
            if high == 240:
                self.compact_width_spin = spin
            else:
                self.compact_feather_spin = spin
        view_menu.aboutToShow.connect(self._refresh_canvas_menu)
        self.canvas_more.setMenu(view_menu)
        row.addWidget(self.canvas_more)
        center.addWidget(options)
        self.tool_row = QWidget()
        tool_row = _row_layout(self.tool_row, spacing=4)
        tool_row.addWidget(self.tool_options, 1)
        self.mask_toggle = QCheckBox("显示蒙版 (M)")
        self.mask_toggle.setObjectName("compositeShowMasks")
        self.mask_toggle.toggled.connect(self._show_masks_changed)
        tool_row.addWidget(self.mask_toggle)
        tool_row.addSpacing(6)
        center.addWidget(self.tool_row)
        self.canvas = PhotoCanvas()
        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self.canvas)
        self.anchor_panel = QWidget()
        anchors = _row_layout(self.anchor_panel, spacing=4)
        self.anchor_source_canvas, self.anchor_base_canvas = PhotoCanvas(), PhotoCanvas()
        self.anchor_canvases = {"source": self.anchor_source_canvas, "base": self.anchor_base_canvas}
        self.anchor_headings = {}
        self.anchor_captions = {}
        for side, heading in (("source", "1. 原片 · 点选亮星"), ("base", "2. 银拱底图 · 点选同一颗星")):
            panel = QWidget()
            layout = _row_layout(panel, vertical=True, spacing=0)
            label = QLabel(heading)
            label.setContentsMargins(6, 2, 0, 2)
            layout.addWidget(label)
            canvas = self.anchor_canvases[side]
            canvas.setObjectName(f"panoramaAnchor{side.title()}")
            canvas.setAccessibleName(heading)
            canvas.set_tool("remove")
            caption = QLabel(heading, canvas)
            caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            caption.setStyleSheet("background: rgba(24, 26, 29, 210); color: #eef0f3; padding: 2px 5px;")
            caption.move(5, 4)
            caption.adjustSize()
            caption.hide()
            self.anchor_headings[side] = label
            self.anchor_captions[side] = caption
            canvas.installEventFilter(self)
            canvas.imagePressed.connect(partial(self._anchor_pressed, side))
            layout.addWidget(canvas, 1)
            anchors.addWidget(panel, 1)
        self.canvas_stack.addWidget(self.anchor_panel)
        center.addWidget(self.canvas_stack, 1)
        self.anchor_base_canvas.zoomChanged.connect(self._defer_anchor_detail)
        self.anchor_base_canvas.horizontal_bar.valueChanged.connect(self._defer_anchor_detail)
        self.anchor_base_canvas.vertical_bar.valueChanged.connect(self._defer_anchor_detail)
        self.canvas.zoomChanged.connect(self._zoom_changed)
        self.canvas.imagePressed.connect(self._canvas_press)
        self.canvas.imageDragged.connect(self._canvas_drag)
        self.canvas.imageReleased.connect(self._canvas_release)
        self.canvas.candidateAccepted.connect(self._accept_candidate)
        self.canvas.gestureCancelled.connect(self._cancel_gesture)
        empty = QWidget()
        empty.setObjectName("compositeEmpty")
        empty_layout = _row_layout(empty, True, (28, 16, 28, 16), 10)
        empty_layout.addStretch()
        empty_content = QWidget()
        empty_content.setMaximumWidth(480)
        content = _row_layout(empty_content, True, spacing=9)
        self.empty_heading = QLabel("合成流星")
        self.empty_heading.setProperty("title", True)
        content.addWidget(self.empty_heading, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.empty_choices = QWidget()
        steps = _row_layout(self.empty_choices, spacing=10)
        self.empty_sources = _push("1. 选择流星照片…", "compositeChooseSources", self._choose_sources)
        self.empty_base = _push("2. 选择干净底图…", "compositeChooseBase", self._choose_bases)
        self.empty_sources.setMinimumHeight(60)
        self.empty_base.setMinimumHeight(60)
        steps.addWidget(self.empty_sources, 1)
        steps.addWidget(self.empty_base, 1)
        content.addWidget(self.empty_choices)
        self.empty_mode = QComboBox()
        self.empty_mode.setObjectName("compositeEmptyMode")
        self.empty_mode.addItems(_MODE_LABELS)
        self.empty_mode.currentIndexChanged.connect(self._mode_changed)
        content.addWidget(self.empty_mode, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addWidget(empty_content, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()
        self.canvas.set_empty_widget(empty)
        root.addWidget(middle, 1)

        self.inspector = QFrame()
        self.inspector.setFixedWidth(300)
        self.inspector.setObjectName("compositeInspector")
        side = _row_layout(self.inspector, True, (8, 7, 8, 6), 5)
        accordion = QScrollArea()
        accordion.setObjectName("compositeAccordion")
        accordion.setWidgetResizable(True)
        accordion.setFrameShape(QFrame.Shape.NoFrame)
        accordion.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        pane = QWidget()
        sections = _row_layout(pane, True, spacing=5)
        self.output_mode = QComboBox()
        self.output_mode.setObjectName("compositeOutputMode")
        self.output_mode.addItems(_MODE_LABELS)
        self.output_mode.setAccessibleName("输出模式")
        self.output_mode.currentIndexChanged.connect(self._mode_changed)
        sections.addWidget(self.output_mode)
        heading_row = QWidget()
        heading_layout = _row_layout(heading_row)
        heading_layout.addWidget(QLabel("流星图层"))
        heading_layout.addStretch()
        self.select_all = _push("全选", "compositeSelectAll", lambda: self.layer_list.selectAll())
        heading_layout.addWidget(self.select_all)
        sections.addWidget(heading_row)
        self.selection_text = QLabel("未选中流星")
        self.selection_text.setObjectName("compositeSelection")
        sections.addWidget(self.selection_text)
        self.unlock_row = QWidget()
        lock_notice = _row_layout(self.unlock_row)
        self.lock_notice = QLabel("已锁定位置与参数")
        lock_notice.addWidget(self.lock_notice, 1)
        self.unlock_button = _push("解锁编辑", "compositeUnlock", self._unlock_selected)
        lock_notice.addWidget(self.unlock_button)
        self.unlock_row.hide()
        sections.addWidget(self.unlock_row)
        self.layer_list = QListWidget()
        self.layer_list.setObjectName("compositeLayers")
        self.layer_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.layer_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.layer_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.layer_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.layer_list.setMinimumHeight(88)
        self.layer_list.setMaximumHeight(166)
        self.layer_list.itemSelectionChanged.connect(self._layer_selection_changed)
        self.layer_list.viewport().setMouseTracking(True)
        self.layer_list.viewport().installEventFilter(self)
        sections.addWidget(self.layer_list)
        self.candidate_section = _Section("候选流星")
        self.candidate_section.hide()
        self.threshold_slider = self._slider(0, 100, 0, "compositeCandidateThreshold",
                                             suffix=" 分")
        self.threshold_slider.setInvertedAppearance(True)
        self.threshold_slider.setInvertedControls(True)
        self.threshold_slider.setToolTip("向左只显示分数更高的候选。")
        self.threshold_slider.setAccessibleName("可见候选分数")
        self.threshold_slider.valueChanged.connect(self._threshold_changed)
        self.threshold_slider.editStarted.connect(self._slider_begin)
        self.threshold_slider.editFinished.connect(self._slider_finish)
        sensitivity = QWidget()
        sensitivity_layout = _row_layout(sensitivity)
        sensitivity_layout.addWidget(QLabel("候选更少"))
        sensitivity_layout.addWidget(self.threshold_slider, 1)
        sensitivity_layout.addWidget(self.threshold_slider.readout)
        sensitivity_layout.addWidget(QLabel("候选更多"))
        self.candidate_section.add("", sensitivity)
        self.candidate_list = QListWidget()
        self.candidate_list.setObjectName("compositeCandidates")
        self.candidate_list.setMaximumHeight(92)
        self.candidate_list.currentRowChanged.connect(self._refresh_candidates)
        self.candidate_section.add("", self.candidate_list)
        batch_score = QWidget()
        batch_score_row = _row_layout(batch_score)
        self.batch_threshold_slider = self._slider(0, 100, _DEFAULT_BATCH_SCORE, "compositeBatchThreshold", suffix=" 分")
        self.batch_threshold_slider.setAccessibleName("批量添加分数")
        self.batch_threshold_slider.setToolTip("添加全部时使用该分数，可手动添加低于该分数的候选。")
        self.batch_threshold_slider.valueChanged.connect(self._batch_threshold_changed)
        self.batch_threshold_slider.editStarted.connect(self._slider_begin)
        self.batch_threshold_slider.editFinished.connect(self._slider_finish)
        batch_score_row.addWidget(self.batch_threshold_slider, 1)
        batch_score_row.addWidget(self.batch_threshold_slider.readout)
        self.batch_threshold_slider.set_reset_label(self.candidate_section.add("批量添加分数", batch_score))
        self.accept_button = _push("添加所选", "compositeAcceptCandidate",
                                   lambda: self._accept_candidate(self.candidate_list.currentRow()))
        self.accept_all = _push("添加全部达标候选", "compositeAcceptAll", self._accept_all_candidates)
        candidates_actions = QWidget()
        candidates_actions_row = _row_layout(candidates_actions)
        candidates_actions_row.addWidget(self.accept_button)
        candidates_actions_row.addWidget(self.accept_all)
        self.candidate_section.add("", candidates_actions)
        sections.addWidget(self.candidate_section)
        self.basic = _Section("基础融合", True)
        self.advanced = _Section("精细清理")
        self.output = _Section("原片与底图")
        self.panorama_settings = _Section("锚星与银拱底图", True)
        self.fields = {}
        self.field_labels = {}
        self._field_slider(self.basic, "亮度", "brightness_override", 0, 260, 100, "%")
        self._field_slider(self.basic, "背景净化", "background_cleanup_override", 0, 100, 70, "%")
        blend = QComboBox()
        blend.setObjectName("compositeBlendMode")
        blend.addItems(BLEND_MODES)
        blend.currentTextChanged.connect(lambda value: self._change_field("blend_mode_override", value))
        self.basic.add("混合模式", blend)
        self.fields["blend_mode_override"] = (blend, BLEND, None, "")
        self._field_slider(self.basic, "羽化", "feather", 0, 128, self.feather, " px")
        self._field_slider(self.basic, "蒙版宽度", "width", 1, 240, 24, " px")
        self._field_slider(self.basic, "流星曝光", "panorama_exposure_ev", -40, 40, 0, " EV",
                           scale=10, decimals=1, signed=True)
        self.fields["panorama_exposure_ev"][0].setToolTip("增加或减少所选流星的曝光，每格 0.1 EV。")
        self.optimize_button = _push("自动优化所选", "compositeOptimize", self._auto_optimize)
        self.basic.add("", self.optimize_button)
        self.sync_button = _push("同步参数到其余流星", "compositeSyncParameters", self._sync_selected_parameters)
        self.basic.add("", self.sync_button)
        self._field_slider(self.advanced, "饱和度", "saturation_override", 0, 220, 100, "%")
        self._field_slider(self.advanced, "蒙版内去星", "star_removal", 0, 100, 0, "%")
        self.fields["star_removal"][0].setToolTip("与流星轨迹重叠的星点可能保留。")
        self._field_slider(self.advanced, "蒙版收缩", "mask_choke", 0, 80, 0, "%")
        self.fields["mask_choke"][0].setToolTip("过度收缩可能切掉弱尾迹。")
        self._field_slider(self.advanced, "黑场", "black_point_override", 0, 20, 0, "")
        keep = QCheckBox("保持亮部")
        keep.toggled.connect(lambda value: self._change_field("preserve_brightness_override", value))
        self.fields["preserve_brightness_override"] = (keep, True, None, "")
        self.advanced.add("", keep)
        match = QCheckBox("匹配曝光")
        match.toggled.connect(lambda value: self._change_field("match_exposure_override", value))
        self.fields["match_exposure_override"] = (match, True, None, "")
        self.advanced.add("", match)
        self.base_name = QLabel()
        self.base_name.setWordWrap(True)
        self.output.add("", self.base_name)
        self.replace_base_button = _push("更换底图…", "compositeReplaceBase", self._choose_bases)
        self.output.add("", self.replace_base_button)
        self.base_folder_button = _push("选择同名底图文件夹…", "compositeBaseFolder", self._choose_base_folder)
        self.output.add("", self.base_folder_button)
        self.output.add("", _push("添加流星照片…", "compositeAddSources", self._add_sources))
        self.choose_original_button = _push("选择原始素材…", "compositeChooseOriginal", self._choose_original)
        self.output.add("", self.choose_original_button)
        self.choose_panorama_button = _push("选择银拱底图…", "compositeChoosePanorama", self._choose_bases)
        self.panorama_settings.add("", self.choose_panorama_button)
        self.panorama_pts_button = _push("关联 PTGui 工程…", "compositeChoosePts", self._choose_pts)
        self.panorama_settings.add("", self.panorama_pts_button)
        self.generate_panorama_button = _push("从 PTGui 工程生成底图…", "panoramaGenerateBase", self._generate_panorama_base)
        self.panorama_settings.add("", self.generate_panorama_button)
        self.auto_panorama_button = _push("自动星点对齐", "panoramaAutoAlign", self._auto_align_panorama)
        self.auto_panorama_button.setToolTip("选中图层时重新对齐所选流星。取消选择可自动定位其余待处理流星。")
        self.panorama_settings.add("", self.auto_panorama_button)
        self.start_anchors_button = _push("开始星点配对", "compositeStartAnchors", lambda: self.set_tool("anchor"))
        self.start_anchors_button.setToolTip("交替在原片和底图点选同一颗亮星。至少配对四颗，尽量分散并靠近轨迹。")
        self.panorama_settings.add("", self.start_anchors_button)
        self.panorama_readiness = QLabel()
        self.panorama_readiness.setWordWrap(True)
        self.panorama_readiness.setProperty("muted", True)
        self.panorama_settings.add("", self.panorama_readiness)
        self.confirm_target = _push("已核对目标可见", "panoramaConfirmVisible", self._confirm_target_visible)
        self.panorama_settings.add("", self.confirm_target)
        self.panorama_advanced = _Section("银拱高级设置")
        self.panorama_ev_slider = self._slider(-80, 80, 0, "panoramaGlobalExposure", suffix=" EV",
                                              scale=10, decimals=1, signed=True)
        self.panorama_ev_slider.setAccessibleName("全部流星曝光")
        self.panorama_ev_slider.editStarted.connect(self._slider_begin)
        self.panorama_ev_slider.editFinished.connect(self._slider_finish)
        self.panorama_ev_slider.valueChanged.connect(self._panorama_ev_changed)
        ev = QWidget()
        ev_row = _row_layout(ev)
        ev_row.addWidget(self.panorama_ev_slider, 1)
        ev_row.addWidget(self.panorama_ev_slider.readout)
        self.panorama_ev_slider.set_reset_label(self.panorama_advanced.add("全部流星曝光", ev))
        self.assume_srgb = QCheckBox("无 ICC 的外调 TIFF 按 sRGB 处理")
        self.assume_srgb.toggled.connect(self._assume_srgb_changed)
        self.panorama_advanced.add("", self.assume_srgb)
        self.replace_source = _push("替换外调素材…", "panoramaReplaceSources", self._choose_replacements)
        self.restore_source = _push("恢复流星原片", "panoramaRestoreSources", self._restore_replacements)
        self.panorama_advanced.add("", self.replace_source)
        self.panorama_advanced.add("", self.restore_source)
        self.exposure_slider = self._slider(-30, 30, 0, "compositeBaseExposure", suffix=" EV",
                                            scale=10, decimals=1, signed=True)
        self.exposure_slider.setAccessibleName("底图曝光（EV）")
        self.exposure_slider.setToolTip("仅调整底图曝光，最大 3 EV")
        self.exposure_slider.editStarted.connect(self._slider_begin)
        self.exposure_slider.editFinished.connect(self._slider_finish)
        self.exposure_slider.valueChanged.connect(self._exposure_changed)
        exposure = QWidget()
        exposure_row = _row_layout(exposure)
        exposure_row.addWidget(self.exposure_slider, 1)
        exposure_row.addWidget(self.exposure_slider.readout)
        self.exposure_label = self.output.add("底图曝光", exposure)
        self.exposure_slider.set_reset_label(self.exposure_label)
        for section in (self.panorama_settings, self.basic, self.advanced, self.panorama_advanced, self.output):
            sections.addWidget(section)
        sections.addStretch(1)
        accordion.setWidget(pane)
        side.addWidget(accordion, 1)
        footer = InspectorFooter()
        self.workflow_align_button = _push("开始对齐", "workflowPanoramaStartAlignment", self._auto_align_panorama)
        self.workflow_align_button.setToolTip(self.auto_panorama_button.toolTip())
        footer.add_button(self.workflow_align_button, primary=True)
        self.export_button = _push("导出合成", "compositeExport", self._open_export)
        footer.add_button(self.export_button, primary=True)
        side.addWidget(footer)
        root.addWidget(self.inspector)

    @staticmethod
    def _slider(low, high, value, name, **options):
        slider = ParameterSlider(low, high, value, **options)
        slider.setObjectName(name)
        return slider

    def _field_slider(self, section, title, name, low, high, value, suffix, **options):
        box = QWidget()
        row = _row_layout(box)
        slider = self._slider(low, high, value, f"compositeField_{name}", suffix=suffix, **options)
        slider.setAccessibleName(title)
        label = slider.readout
        row.addWidget(slider, 1)
        row.addWidget(label)
        slider.editStarted.connect(self._slider_begin)
        slider.editFinished.connect(self._slider_finish)
        slider.valueChanged.connect(lambda updated, field=name: self._change_field(field, updated))
        self.fields[name] = (slider, value, label, suffix)
        self.field_labels[name] = section.add(title, box)
        slider.set_reset_label(self.field_labels[name])

    def _status(self, text):
        if hasattr(self.window_api, "show_status"):
            self.window_api.show_status(text, module=self)

    def _changed(self):
        if hasattr(self.window_api, "changed"):
            self.window_api.changed()

    def _render_error(self, exc):
        if hasattr(self.window_api, "show_error"):
            self.window_api.show_error(str(exc), module=self)
        else:
            self._status(str(exc))

    def _choose_sources(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择流星照片", "", _FILTER)
        if paths:
            self.set_sources(paths)

    def _add_sources(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "添加流星照片", "", _FILTER)
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths):
        photos = []
        for path in map(Path, paths):
            if path.is_dir():
                photos.extend(sorted(item for item in path.iterdir() if item.is_file()))
            elif path.is_file():
                photos.append(path)
        photos = self._paths(photos)
        if not photos:
            raise ValueError("请选择流星照片或包含照片的文件夹。")
        self.set_sources([*self.sources, *photos])

    def filmstrip_menu(self, path, position):
        if path not in self.sources:
            return
        menu = QMenu(self)
        menu.addAction("查看此素材", lambda: self._view_material(path))
        search = menu.addAction("在此图找流星", lambda: self.start_detection(path=path))
        search.setEnabled(path in self._pairs() and self._detect_job is None)
        menu.addAction("从项目移除此素材", lambda: self.set_sources([item for item in self.sources if item != path]))
        annotations = getattr(self.window_api, "add_filmstrip_annotations", None)
        if callable(annotations):
            annotations(menu, path)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(position)

    def _view_material(self, path):
        self.select_photo(path)
        self.set_view("material")

    def _choose_bases(self):
        if self._workflow_uses_developed_base():
            self._status("请在「底片 · 暗房精修」更换工作流底片。")
            return
        if self.mode != "separate":
            panorama = self.mode == "panorama"
            title = "选择银拱底图" if panorama else "选择干净底图"
            file_filter = "TIFF 照片 (*.tif *.tiff)" if panorama else _FILTER
            path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self, "选择同名底图（可多选）", "", _FILTER)
        if paths:
            try:
                self.set_base_paths(paths)
            except (OSError, ValueError) as exc:
                self._render_error(exc)

    def _choose_pts(self):
        path, _ = QFileDialog.getOpenFileName(self, "关联 PTGui 工程", self.panorama_pts,
                                               "PTGui 工程 (*.pts)")
        if path:
            before = self._edit_snapshot()
            self.panorama_pts = str(Path(path).resolve())
            self._record(before, label='关联 PTGui 工程')
            self._refresh(rebuild_image=False)

    def _panorama_work_path(self):
        if hasattr(self.window_api, "work_cache"):
            return self.window_api.work_cache() / "panorama"
        return Path(gettempdir()) / "MeteorStudio" / "panorama"

    def _generate_panorama_base(self):
        if self._panorama_job or not self.panorama_pts:
            return
        from panorama_pts_canvas import generate_base_from_pts

        try:
            require = getattr(self.window_api, "require_component_paths", None)
            executable = None
            if require is not None:
                executable, = require(("ptgui",), task="从全景工程生成底图", alternative="也可导入已有的拼接底图。")
        except ValueError as error:
            self._status(str(error))
            return
        pts, destination = self.panorama_pts, self._panorama_work_path()

        def work(cancel, _progress):
            def check():
                if cancel.is_set():
                    raise InterruptedError("已取消生成银拱底图")

            check()
            return generate_base_from_pts(pts, destination, ptgui_exe=executable, check_cancelled=check)

        self._start_panorama_job("生成银拱底图", work)

    def _auto_targets(self):
        if self._selected:
            return [layer for layer in self.layers if layer.id in self._selected]
        return [layer for layer in self.layers if layer.visible
                and layer.id not in self.panorama_verified_visible
                and layer.source not in self.panorama_placements
                and self.panorama_automatic.get(layer.id, {}).get("geometry_status") != "verified"]

    def _auto_align_panorama(self):
        if self._panorama_job or self.mode != "panorama" or not self._base_path():
            return
        tasks = {}
        for layer in self._auto_targets():
            tasks.setdefault(self.originals.get(layer.source, layer.source), []).append(layer)
        if not tasks:
            return
        base, pts, destination = self._base_path(), self.panorama_pts, self._panorama_work_path()
        targets = {layer.id: layer for layers in tasks.values() for layer in layers}
        placements = {key: self.panorama_placements.get(layer.source) for key, layer in targets.items()}

        def work(cancel, progress):
            return auto_align_panorama(base, pts, tasks, destination, cancel, progress)

        self._start_panorama_job("自动星点对齐", work, (targets, placements))

    def _start_panorama_job(self, phase, work, arguments=None):
        cancelled = Event()
        identity = (self._base_path(), self.panorama_pts)

        def progress(done, total, message):
            try:
                self.panoramaJobProgress.emit((cancelled, done, total, message))
            except RuntimeError:
                pass

        future = self._executor.submit(work, cancelled, progress)
        self._panorama_job = cancelled, future, phase, identity, arguments
        self._panorama_job_progress((cancelled, 0, len(arguments[0]) if arguments else 0, phase + "…"))
        self._refresh_panorama_tools()

        def finished(job):
            try:
                value = job.result()
            except Exception as error:
                value = error
            try:
                self.panoramaJobFinished.emit((cancelled, value))
            except RuntimeError:
                pass

        future.add_done_callback(finished)

    def _panorama_job_progress(self, value):
        cancelled, done, total, message = value
        job = self._panorama_job
        if job is None or job[0] is not cancelled or cancelled.is_set():
            return
        if hasattr(self.window_api, "show_progress"):
            self.window_api.show_progress(message, done, total, module=self, phase=job[2],
                                          cancel=self.cancel_panorama_job)

    def cancel_panorama_job(self):
        job = self._panorama_job
        if job is None:
            return
        cancelled, future, phase, _, _ = job
        cancelled.set()
        if hasattr(self.window_api, "show_progress"):
            self.window_api.show_progress(f"正在取消{phase}…", 0, 0, module=self, phase=phase,
                                          cancel=self.cancel_panorama_job)
        future.cancel()

    def _panorama_job_ready(self, result):
        cancelled, value = result
        if self._closed or self._panorama_job is None or self._panorama_job[0] is not cancelled:
            return
        _, _, phase, identity, arguments = self._panorama_job
        self._panorama_job = None
        if hasattr(self.window_api, "finish_progress"):
            self.window_api.finish_progress("", module=self, phase=phase)
        self._refresh_panorama_tools()
        if cancelled.is_set():
            self._status(f"已取消{phase}")
        elif self.mode != "panorama" or identity != (self._base_path(), self.panorama_pts):
            self._status("底图或 PTGui 工程已更换，保留当前设置。")
        elif isinstance(value, Exception):
            self._render_error(value)
        elif arguments is None:
            width, height = value["base_size"]
            if self._workflow_uses_developed_base():
                self._status(f"已生成 16 位银拱 TIFF · {width} × {height} · {value['base_path']}")
            else:
                self.set_base_paths(value["base_path"])
                self._status(f"已设为 16 位银拱底图 · {width} × {height}")
        else:
            targets, placements = arguments
            by_id = {layer.id: layer for layer in self.layers}
            applicable = {}
            for key, record in value.items():
                current = by_id.get(key)
                previous = targets[key]
                if (current and current.source == previous.source
                        and current.original_points == previous.original_points
                        and current.primary.points == previous.primary.points
                        and self.originals.get(current.source, current.source) == record["source"]
                        and self.panorama_placements.get(current.source) == placements[key]):
                    applicable[key] = record
            before = self._edit_snapshot()
            self.panorama_automatic.update(applicable)
            self.panorama_verified_visible.difference_update(applicable)
            self._apply_panorama_pixels()
            self._record(before, label='应用银拱星点对齐')
            self._refresh(rebuild_image=False)
            placed = sum(item.get("geometry_status") == "verified" for item in applicable.values())
            self._status(f"已定位 {placed} 颗，请核对遮挡 · {len(applicable)-placed} 颗待配对")

    def _choose_base_folder(self):
        path = QFileDialog.getExistingDirectory(self, "选择同名底图文件夹")
        if path:
            self.set_base_paths(path)

    def _choose_original(self):
        if not self.current_path:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择当前照片的原始素材", "", _FILTER)
        if path:
            before = self._edit_snapshot()
            self.originals = {**self.originals, self.current_path: str(Path(path).resolve())}
            self._record(before, label='更换流星原片')
            self._reset_preview()
            self._refresh()

    @staticmethod
    def _paths(paths):
        return list(dict.fromkeys(str(Path(path).expanduser().resolve()) for path in paths
                                  if Path(path).suffix.lower() in IMAGE_SUFFIXES))

    def set_sources(self, paths, confirmed=None, originals=None, *, before=None):
        if before is None:
            before = self._edit_snapshot()
        self.sources = self._paths(paths)
        self.layers = [layer for layer in self.layers if layer.source in self.sources]
        layer_ids = {layer.id for layer in self.layers}
        self.panorama_automatic = {key: value for key, value in self.panorama_automatic.items() if key in layer_ids}
        self.panorama_verified_visible.intersection_update(layer_ids)
        self.proposals = {path: marks for path, marks in self.proposals.items() if path in self.sources}
        self.originals = {path: original for path, original in self.originals.items() if path in self.sources}
        self.panorama_pairs = {path: value for path, value in self.panorama_pairs.items() if path in self.sources}
        self.panorama_placements = {path: value for path, value in self.panorama_placements.items()
                                    if path in self.sources}
        self.panorama_replacements = {path: value for path, value in self.panorama_replacements.items()
                                      if path in self.sources}
        self.cache.discard_except([*self.sources, *self.base_paths, *self.originals.values()])
        if originals:
            self.originals.update({str(Path(key).resolve()): str(Path(value).resolve())
                                   for key, value in originals.items() if value})
        if self.current_path not in self.sources:
            self.current_path = self.sources[0] if self.sources else ""
        for path, tracks in (confirmed or {}).items():
            path = str(Path(path).resolve())
            if path in self.sources and tracks:
                try:
                    self._import_tracks(path, tracks, self._handoff_sizes.get(path))
                except (OSError, ValueError) as exc:
                    self._render_error(exc)
        self._record(before, label='导入流星照片')
        self._reset_preview()
        self._refresh()

    def import_screening(self, items, base_path=None, base_size=None):
        before = self._edit_snapshot()
        self._remember_handoff_sizes(items, base_path, base_size)
        if base_path:
            self.mode = "combined"
            self.base_paths = self._paths([base_path])
            self._clear_panorama_geometry()
        self.view = "blend"
        self.set_sources([*self.sources, *(item["path"] for item in items)],
                         {item["path"]: item.get("tracks", []) for item in items},
                         {item["path"]: item.get("original_path") for item in items}, before=before)
        confirmed = next((layer.source for layer in self.layers if layer.primary.auto_score is not None), "")
        if confirmed and not any(layer.source == self.current_path for layer in self.layers):
            self.select_photo(confirmed)

    def import_workflow_panorama(self, items, base):
        path, size = developed_base(base, "panorama")
        panorama_info(path)
        before = self._edit_snapshot()
        self._remember_handoff_sizes(items, path, size)
        self.cancel_detection(notify=False)
        if self.mode != "panorama" or self.base_paths != [path]:
            self.cancel_panorama_job()
            self._clear_panorama_geometry()
            self.panorama_replacements = {}
            self.panorama_pts = ""
            self.layers = []
            self.originals = {}
            self.proposals = {}
            self._selected = set()
        if base.get("pts_path"):
            pts = Path(base["pts_path"]).resolve()
            if pts.suffix.lower() == ".pts" and pts.is_file():
                self.panorama_pts = str(pts)
        self.mode = "panorama"
        self.base_paths = [path]
        self.view = "blend"
        tracks = {item["path"]: item.get("tracks", []) for item in items}
        confirmed = {}
        for original, segments in tracks.items():
            source = str(Path(original).resolve())
            if segments:
                dimensions = self._handoff_sizes.get(source) or image_info(Path(source))[:2]
                confirmed[source] = {self._normalized_points(track, *dimensions) for track in segments}
        self.layers = [layer for layer in self.layers if tuple(map(tuple, layer.primary.points))
                       in confirmed.get(layer.source, ())]
        self._selected.intersection_update(layer.id for layer in self.layers)
        self.set_sources(tracks, tracks, before=before)
        self._status(f"已带入 {len(self.layers)} 颗银拱流星，可自动对齐星点或配对锚星。")
    def _remember_handoff_sizes(self, items, base_path, base_size):
        self._handoff_preview = bool(base_size or any(item.get("width") for item in items))
        for item in items:
            for path, prefix in ((item["path"], ""), (item.get("aligned_path"), "aligned_")):
                w, h = item.get(prefix + "width"), item.get(prefix + "height")
                if path and w and h:
                    self._handoff_sizes[str(Path(path).resolve())] = (w, h)
        if base_path and base_size and all(base_size):
            self._handoff_sizes[str(Path(base_path).resolve())] = tuple(base_size)

    def import_workflow_aligned(self, items, base):
        path, size = developed_base(base, "single")
        return self.import_alignment(items, path, size, workflow=True)

    def import_alignment(self, items, base_path=None, base_size=None, *, workflow=False):
        before = self._edit_snapshot()
        self._remember_handoff_sizes(items, base_path, base_size)
        sources, originals, incoming = [], {}, []
        for item in items:
            original = str(Path(item["path"]).resolve())
            aligned = item.get("aligned_path")
            if workflow and (item.get("aligned_offset_xy") is not None or
                             (item.get("aligned_width"), item.get("aligned_height")) != base_size):
                aligned = None
            path = str(Path(aligned).resolve()) if aligned else original
            if path not in self._paths([path]):
                continue
            sources.append(path)
            if aligned:
                originals[path] = original
            raw_segments = item.get("segments", item.get("tracks", ()))
            aligned_segments = item.get("aligned_segments", ())
            if not raw_segments:
                continue
            raw_size = self._handoff_sizes.get(original) or image_info(Path(original))[:2]
            aligned_size = (self._handoff_sizes.get(path) or image_info(Path(path))[:2]) if aligned else raw_size
            for index, segment in enumerate(raw_segments):
                raw_points = self._normalized_points(segment, *raw_size)
                projected = aligned_segments[index] if aligned and index < len(aligned_segments) else None
                if workflow and projected is not None:
                    start, end = (tuple(round(max(-100000000, min(100000000, value))) for value in point)
                                  for point in (projected[:2], projected[2:]))
                    if start == end or not cv2.clipLine((0, 0, *aligned_size), start, end)[0]:
                        projected = None
                aligned_points = self._normalized_points(projected, *aligned_size) if projected is not None else ()
                points = aligned_points or raw_points
                mode = "aligned" if aligned_points else "original"
                record = {"start_normalized": points[0], "end_normalized": points[1]}
                width, height = aligned_size if aligned_points else raw_size
                stroke, = alignment_tracks_to_strokes([record], width, height, mode)
                layer = MeteorLayer.create(path, replace(stroke, locked=False))
                pending = not aligned_points or (workflow and item.get("alignment_status") != "已对齐")
                incoming.append(replace(layer, original_points=raw_points, aligned_points=aligned_points,
                                        alignment_pending=bool(pending), visible=not (workflow and pending)))
        self.cancel_detection(notify=False)
        if workflow:
            self.cancel_panorama_job()
            self._clear_panorama_geometry()
            self.panorama_replacements = {}
            self.panorama_pts = ""
            self.mode = "combined"
            self.sources, self.originals, self.layers, self.proposals = [], {}, [], {}
            self.current_path = ""
        self.sources = list(dict.fromkeys([*self.sources, *sources]))
        self.originals.update(originals)
        known = {(layer.source, layer.original_points or tuple(map(tuple, layer.primary.points))) for layer in self.layers}
        imported = []
        for layer in incoming:
            key = layer.source, layer.original_points
            if key not in known:
                imported.append(layer)
                known.add(key)
        self.layers.extend(imported)
        if base_path:
            if self.mode != "panorama":
                self.mode = "combined"
                self.base_paths = self._paths([base_path])
        if sources:
            self.current_path = imported[0].source if imported else sources[0]
        self._selected = {imported[0].id} if imported else set()
        self.view = "blend"
        self._record(before, label='带入对齐结果')
        self._reset_preview()
        self._refresh()
        pending = sum(layer.alignment_pending for layer in imported)
        review = f"{pending} 颗待处理，暂未参与合成" if workflow else f"{pending} 颗使用待复核原片"
        self._status(f"已带入 {len(sources)} 张素材、{len(imported)} 颗流星 · {review}")

    @staticmethod
    def _normalized_points(track, width, height):
        if len(track) == 2:
            track = [*track[0], *track[1]]
        return ((float(track[0]) / max(width - 1, 1), float(track[1]) / max(height - 1, 1)),
                (float(track[2]) / max(width - 1, 1), float(track[3]) / max(height - 1, 1)))

    def _import_tracks(self, path, tracks, size=None):
        w, h = size or image_info(Path(path))[:2]
        normalized = []
        for track in tracks:
            if isinstance(track, dict):
                if "points" in track:
                    track = track["points"]
                else:
                    normalized.append(track)
                    continue
            start, end = self._normalized_points(track, w, h)
            normalized.append({
                "start_normalized": start,
                "end_normalized": end,
            })
        known = {tuple(map(tuple, layer.primary.points)) for layer in self.layers if layer.source == path}
        self.layers.extend(MeteorLayer.create(path, replace(stroke, locked=False))
                           for stroke in alignment_tracks_to_strokes(normalized, w, h)
                           if tuple(map(tuple, stroke.points)) not in known)

    def set_base_paths(self, paths):
        before = self._edit_snapshot()
        if isinstance(paths, (str, Path)):
            paths = [paths]
        files = []
        for path in paths:
            candidate = Path(path)
            if candidate.is_dir():
                files.extend(sorted(item for item in candidate.iterdir() if item.is_file()))
            else:
                files.append(candidate)
        paths = self._paths(files)
        if self.mode == "panorama" and paths:
            panorama_info(paths[0])
        if self.base_paths[:1] != paths[:1]:
            self._clear_panorama_geometry()
        self.base_paths = paths if self.mode == "separate" else paths[:1]
        self.cache.discard_except([*self.sources, *self.base_paths, *self.originals.values()])
        self.view = "blend"
        self._record(before, label='更换合成底图')
        self._reset_preview()
        self._refresh()

    def set_clean_base(self, path):
        before = self._edit_snapshot()
        resolved, = self._paths([path])
        if self.mode == "panorama":
            panorama_info(resolved)
        else:
            self.mode = "combined"
        if self.base_paths != [resolved]:
            self._clear_panorama_geometry()
        self.base_paths = [resolved]
        self.view = "blend"
        self._reset_preview()
        self._record(before, label='设置干净底图')
        self._refresh()

    def _clear_panorama_geometry(self):
        self.panorama_pairs = {}
        self.panorama_placements = {}
        self.panorama_automatic = {}
        self.panorama_verified_visible = set()
        self._pending_star = None
        self._anchor_images.clear()
        if self.tool == "anchor":
            self.tool = "move"

    def set_mode(self, mode):
        self.output_mode.setCurrentIndex(_MODES.index(mode))

    def _workflow_uses_developed_base(self):
        workflow = getattr(self.window_api, "photo_workflow", None)
        path = (workflow or {}).get("base", {}).get("developed_path")
        return bool(path and len(self.base_paths) == 1 and Path(self.base_paths[0]) == Path(path))

    def _mode_changed(self, index):
        if index < 0 or self._syncing:
            return
        if self._workflow_uses_developed_base():
            self._refresh(rebuild_image=False)
            return
        mode = _MODES[index]
        if self.mode == mode:
            return
        before = self._edit_snapshot()
        if mode == "panorama":
            if self.base_paths:
                try:
                    panorama_info(self.base_paths[0])
                except (OSError, ValueError):
                    self.base_paths = []
                    self._clear_panorama_geometry()
        elif self.tool == "anchor":
            self.tool = "move"
            self._pending_star = None
        self.mode = mode
        if mode != "separate":
            self.base_paths = self.base_paths[:1]
        self._record(before, label='切换合成输出方式')
        self._reset_preview()
        self._refresh()

    def _edit_snapshot(self):
        return (tuple(self.sources), tuple(self.base_paths), self.originals.copy(), tuple(self.layers),
                self.mode, self.base_exposure, self.current_path, self._selected.copy(),
                self.panorama_pts, self.panorama_pairs.copy(), self.panorama_placements.copy(),
                self.panorama_replacements.copy(), self.panorama_verified_visible.copy(),
                self.panorama_global_ev, self.panorama_assume_srgb, self.panorama_automatic.copy(),
                self.threshold, self.batch_threshold, self.proposals.copy(), self._pending_star, self.tool, self.view)

    def _record(self, before, *, label="编辑流星图层", merge=None):
        after = self._edit_snapshot()
        if before != after:
            self._history.append(before)
            self._history = self._history[-100:]
            self._future.clear()
            recorder = getattr(self.window_api, "record_history", None)
            if recorder:
                recorder(self, label, before, after, self._restore, merge=merge)
            self._changed()

    def _capture_layer_delta(self, keys):
        return {layer.id: layer for layer in self.layers if layer.id in keys}

    def _record_layer_delta(self, before, after, label):
        before = {key: layer for key, layer in before.items() if layer != after.get(key)}
        if not before:
            return
        after = {key: after[key] for key in before}
        self._history.append(before)
        del self._history[:-100]
        self._future.clear()
        record = getattr(self.window_api, "record_history", None)
        if record:
            record(self, label, before, after, self._restore_layer_delta)
        self._changed()

    def _restore_layer_delta(self, layers):
        old = self.layers
        self.layers = [layers.get(layer.id, layer) for layer in old]
        self._apply_layer_pixels(old)
        self._refresh(rebuild_image=self.view == "material")

    def _restore(self, state):
        self._slider_before = None
        (sources, bases, originals, layers, mode, exposure, current, selected, pts, pairs, placements,
         replacements, verified_visible, global_ev, assume_srgb, automatic, threshold, batch_threshold,
         proposals, pending_star, tool, view) = state
        layout_changed = (list(sources), list(bases), originals, mode, current) != (
            self.sources, self.base_paths, self.originals, self.mode, self.current_path)
        view_changed = (tool, view) != (self.tool, self.view)
        self.cancel_panorama_job()
        self.cancel_detection(notify=False)
        self._replacement_job = None
        old = self.layers
        self.sources, self.base_paths, self.originals = list(sources), list(bases), originals.copy()
        self.layers, self.mode, self.base_exposure = list(layers), mode, exposure
        self.panorama_pts, self.panorama_pairs, self.panorama_placements = pts, pairs.copy(), placements.copy()
        self.panorama_replacements = replacements.copy()
        self.panorama_automatic = automatic.copy()
        self.panorama_verified_visible = verified_visible.copy()
        self.panorama_global_ev, self.panorama_assume_srgb = global_ev, assume_srgb
        self.proposals = proposals.copy()
        self.threshold, self.batch_threshold = threshold, batch_threshold
        self._pending_star, self.tool, self.view = pending_star, tool, view
        self.current_path, self._selected = current, selected.copy()
        if layout_changed:
            self._reset_preview()
            self._refresh()
        else:
            if isinstance(self.preview, CompositePreview) and self.preview.exposure != exposure:
                self._update_base_exposure()
            else:
                self._apply_layer_pixels(old)
            self._refresh(rebuild_image=view_changed)
        self._changed()

    def undo(self):
        self._cancel_gesture()
        if self._history:
            state = self._history.pop()
            if isinstance(state, dict):
                self._future.append(self._capture_layer_delta(state))
                self._restore_layer_delta(state)
            else:
                self._future.append(self._edit_snapshot())
                self._restore(state)
            return True
        return False

    def can_undo(self):
        return bool(self._history)

    def redo(self):
        self._cancel_gesture()
        if self._future:
            state = self._future.pop()
            if isinstance(state, dict):
                self._history.append(self._capture_layer_delta(state))
                self._restore_layer_delta(state)
            else:
                self._history.append(self._edit_snapshot())
                self._restore(state)
            return True
        return False

    def can_redo(self):
        return bool(self._future)

    def dump_state(self):
        return {
            "sources": self.sources.copy(), "base_paths": self.base_paths.copy(), "originals": self.originals.copy(),
            "layers": [layer.record() for layer in self.layers], "mode": self.mode,
            "base_exposure": self.base_exposure, "current_photo": self.current_path, "view": self.view,
            "threshold": self.threshold, "batch_threshold": self.batch_threshold,
            "proposals": {name: [asdict(stroke) for stroke in strokes] for name, strokes in self.proposals.items()},
            "selected": sorted(self._selected),
            "brush_width": self.brush_width, "eraser_width": self.eraser_width, "feather": self.feather,
            "panorama_pts": self.panorama_pts, "panorama_pairs": self.panorama_pairs.copy(),
            "panorama_placements": self.panorama_placements.copy(),
            "panorama_automatic": self.panorama_automatic.copy(),
            "panorama_replacements": self.panorama_replacements.copy(),
            "panorama_verified_visible": sorted(self.panorama_verified_visible),
            "panorama_global_ev": self.panorama_global_ev,
            "panorama_assume_srgb": self.panorama_assume_srgb,
        }

    def load_state(self, state):
        from meteor_composer_core import Stroke
        self._cancel_gesture()
        self.cancel_panorama_job()
        self.cancel_detection(notify=False)
        self.sources = state.get("sources", []).copy()
        self.base_paths = state.get("base_paths", []).copy()
        self.originals = state.get("originals", {}).copy()
        self.layers = [MeteorLayer.from_record(layer) for layer in state.get("layers", [])]
        self.proposals = {key: [Stroke(**record) for record in items]
                          for key, items in state.get("proposals", {}).items()}
        self.mode = state.get("mode", "combined")
        self.panorama_pts = state.get("panorama_pts", "")
        self.panorama_pairs = state.get("panorama_pairs", {}).copy()
        self.panorama_placements = state.get("panorama_placements", {}).copy()
        self.panorama_automatic = state.get("panorama_automatic", {}).copy()
        self.panorama_replacements = state.get("panorama_replacements", {}).copy()
        self.panorama_verified_visible = set(state.get("panorama_verified_visible", ()))
        self.panorama_global_ev = state.get("panorama_global_ev", 0.)
        self.panorama_assume_srgb = state.get("panorama_assume_srgb", False)
        self._replacement_job = None
        self._pending_star = None
        self._anchor_images.clear()
        if self.tool == "anchor":
            self.tool = "move"
        self.view = state.get("view", "blend")
        self.base_exposure = state.get("base_exposure", 0.)
        self.current_path = state.get("current_photo", self.sources[0] if self.sources else "")
        self.threshold = int(state.get("threshold", 0))
        self.batch_threshold = int(state.get("batch_threshold", _DEFAULT_BATCH_SCORE))
        self._selected = set(state.get("selected", ()))
        self.brush_width = state.get("brush_width", 24)
        self.eraser_width = state.get("eraser_width", 28)
        self.feather = state.get("feather", 5)
        self._history.clear()
        self._future.clear()
        self._reset_preview()
        self.cache.discard_except([*self.sources, *self.base_paths, *self.originals.values()])
        self._refresh()

    def export_snapshot(self):
        state = self.dump_state()
        state["inputs"] = list(dict.fromkeys([*self.sources, *self.base_paths, *self.originals.values()]))
        pairs = self._pairs()
        state["count"] = sum(layer.visible and layer.source in pairs for layer in self.layers)
        if self.mode == "panorama":
            state["inputs"].extend(item["replacement"] for item in self.panorama_replacements.values())
            state["panorama_shape"] = panorama_info(self._base_path())
            state["panorama_tracks"] = self._panorama_tracks()
            state["count"] = sum(track["enabled"] for track in state["panorama_tracks"].values())
            if self.panorama_pts:
                state["inputs"].append(self.panorama_pts)
        return state

    @staticmethod
    def export(snapshot, directory, options, progress=None, cancel_event=None):
        if snapshot["mode"] == "panorama":
            return export_panorama(snapshot, directory, options, progress, cancel_event)
        return export_layers(snapshot, directory, options, progress, cancel_event)

    def export_outputs(self):
        if self.mode == "panorama":
            return (("tiff", "16 位 TIFF 成片", True, True), ("meteor_layer", "16 位黑底流星层", False),
                    ("photoshop_layers", "Photoshop 可编辑图层（16 位 PSB）", False))
        return (("jpg", "JPG 成片", True), ("annotated", "JPG 来源标注", True), ("tiff", "16 位 TIFF", False))

    def export_description(self):
        if self.mode == "panorama":
            count = sum(track["enabled"] for track in self._panorama_tracks().values())
            pending = sum(layer.visible for layer in self.layers) - count
            return (f"将导出 {count} 颗已定位流星。" +
                    (f"另有 {pending} 颗待配对或落在画面外。" if pending else "") +
                    "保留银拱底图的尺寸、颜色配置和透明通道。")
        return f"导出包含 {self.export_snapshot()['count']} 颗可见流星的合成结果。"

    def _open_export(self):
        if hasattr(self.window_api, "open_export"):
            self.window_api.open_export()

    def can_export(self):
        visible = [layer for layer in self.layers if layer.visible]
        pairs = self._pairs()
        if self.mode == "panorama":
            tracks = self._panorama_tracks()
            return bool(self._base_path() and any(item["enabled"] for item in tracks.values()))
        return bool(visible and all(item.source in pairs for item in visible))

    def select_photo(self, path):
        if isinstance(path, int) and 0 <= path < len(self.sources):
            path = self.sources[path]
        elif isinstance(path, (str, Path)) and path not in self.sources:
            path = str(Path(path).resolve())
        if path not in self.sources or path == self.current_path:
            return
        self._cancel_gesture()
        self._pending_star = None
        self.current_path = path
        self._anchor = None
        if self.view == "material" or self.mode == "separate":
            self._selected = set()
        self._refresh()
        self._changed()

    def refresh_filmstrip(self):
        counts = Counter(layer.source for layer in self.layers)
        if hasattr(self.window_api, "set_filmstrip"):
            panorama = self.mode == "panorama"
            cached_only = panorama or (len(self.layers) >= 6 and self.view != "material")
            generation = int(self._preview_frame is not None) + len(self.panorama_placements)
            self.window_api.set_filmstrip(self, [
                {"path": path, "state": "keep" if counts[path] else "",
                 "badge": str(counts[path]) if counts[path] else "", "cached_thumbnail_only": cached_only,
                 "thumbnail_generation": generation, "thumbnail_fallback_on_miss": panorama,
                 "proxy": self.originals.get(path) if panorama else None,
                 "annotation_source": self.originals.get(path) if panorama else None}
                for path in self.sources], self.current_path)

    def _pairs(self):
        return pair_paths(self.sources, self.base_paths, self.mode)

    def _base_path(self):
        return self._pairs().get(self.current_path, self.base_paths[0] if self.mode != "separate"
                                 and self.base_paths else "")

    def _active_layers(self, layers=None):
        items = self.layers if layers is None else layers
        return [layer for layer in items if self.mode != "separate" or layer.source == self.current_path]

    def _panorama_tracks(self, layers=None):
        if not self._base_path() or not (self.panorama_placements or self.panorama_automatic):
            return {}
        shape = panorama_info(self._base_path())
        tracks = panorama_tracks(self.layers if layers is None else layers, self.panorama_placements,
                                 self.originals, self._effective, replacements=self.panorama_replacements,
                                 verified_visible=self.panorama_verified_visible,
                                 global_ev=self.panorama_global_ev, automatic=self.panorama_automatic)
        return {key: track for key, track in tracks.items() if track_in_canvas(track, shape)}

    def _refresh_anchor_controls(self):
        if self.mode != "panorama":
            return
        count = len(self.panorama_pairs.get(self.current_path, ()))
        target = "在底图点同一颗星" if self._pending_star is not None else "在原片点选亮星"
        note = f"已配 {count} 对 · {target}"
        valid = False
        warning = False
        if self.tool == "anchor" and count >= 4 and self._pending_star is None:
            size = self.anchor_source_canvas.image_size
            if all(size):
                try:
                    _, residual = measure_anchors(self.panorama_pairs[self.current_path], size)
                    index = int(np.argmax(residual))
                    warning = residual[index] > 8
                    valid = not warning
                    note = f"已配 {count} 对 · 最大偏差 {residual[index]:.1f} px"
                    note += f" · 核对第 {index + 1} 对" if warning else " · 可应用"
                except ValueError as error:
                    note = str(error)
                    warning = True
        self.anchor_status.setText(note)
        self.anchor_status.setStyleSheet("color: #eac778;" if warning else "")
        self.anchor_status.setToolTip(note + "。请选择分布较开、靠近流星轨迹的亮星；可缩放画面检查对应位置。")
        self.anchor_undo.setEnabled(bool(count or self._pending_star))
        self.anchor_apply.setEnabled(valid)
        placed = sum(track["enabled"] for track in self._panorama_tracks().values())
        pending = sum(layer.visible for layer in self.layers) - placed
        self.panorama_readiness.setText(f"{placed} 颗可导出 · {pending} 颗待处理" if self.layers else
                                        "从筛片带入确认轨迹，或在素材上画出流星。")
        self._refresh_panorama_tools()

    def _refresh_panorama_tools(self):
        targets = self._panorama_tracks() if self.mode == "panorama" else {}
        self.confirm_target.setEnabled(bool(self._selected & targets.keys()))
        sources = self._replacement_sources()
        self.replace_source.setEnabled(bool(sources) and self._replacement_job is None)
        self.restore_source.setEnabled(bool(sources & self.panorama_replacements.keys())
                                       and self._replacement_job is None)
        self.generate_panorama_button.setEnabled(bool(self.panorama_pts) and self._panorama_job is None)
        can_align = self.mode == "panorama" and self._panorama_job is None and bool(
            self._base_path() and self._auto_targets())
        for action in (self.auto_panorama_button, self.workflow_align_button):
            action.setEnabled(can_align)

    def _confirm_target_visible(self):
        visible = self._selected & self._panorama_tracks().keys()
        if not visible:
            return
        before = self._edit_snapshot()
        self.panorama_verified_visible.update(visible)
        self._commit_layers([replace(item, visible=True) if item.id in visible else item for item in self.layers],
                            before=before, label='核对并显示流星')
        self._status(f"已核对并启用 {len(visible)} 颗流星")

    def _panorama_ev_changed(self, value):
        if not self._syncing:
            before = self._edit_snapshot()
            self.panorama_global_ev = value / 10.
            self._apply_panorama_pixels()
            if self._slider_before is None:
                self._record(before, label='调整银拱全局曝光')

    def _assume_srgb_changed(self, checked):
        if not self._syncing:
            before = self._edit_snapshot()
            self.panorama_assume_srgb = checked
            self._record(before, label='切换银拱色彩解释')

    def _replacement_sources(self):
        selected = {item.source for item in self.layers if item.id in self._selected}
        return selected or set(self.sources)

    def _choose_replacements(self):
        if self._replacement_job is not None:
            return
        paths = sorted(self._replacement_sources())
        if not paths:
            return
        if len(paths) == 1:
            name, _ = QFileDialog.getOpenFileName(self, "选择外调 16 位 TIFF", "", "TIFF (*.tif *.tiff)")
            if not name:
                return
            choices = {paths[0]: Path(name)}
        else:
            folder = QFileDialog.getExistingDirectory(self, "选择同名外调 TIFF 文件夹")
            if not folder:
                return
            by_stem = {}
            for path in sorted(Path(folder).iterdir()):
                if path.is_file() and path.suffix.casefold() in {".tif", ".tiff"}:
                    by_stem.setdefault(path.stem.casefold(), []).append(path)
            choices = {path: by_stem.get(Path(self.originals.get(path, path)).stem.casefold(), [])
                       for path in paths}
            missing = [Path(path).name for path, matches in choices.items() if len(matches) != 1]
            if missing:
                self._status("请为每张原片提供一张同名 TIFF：" + "、".join(missing))
                return
            choices = {path: matches[0] for path, matches in choices.items()}
        source_paths = {path: self.originals.get(path, path) for path in choices}
        assumption = "srgb" if self.panorama_assume_srgb else ""
        tag = self._replacement_job = object()
        self._refresh_panorama_tools()
        self._status("正在核对外调 TIFF 星点与色彩")

        def validate():
            from panorama_replacement import validate_replacement
            try:
                replacements = {}
                for path, chosen in choices.items():
                    original = source_paths[path]
                    replacement = str(chosen.resolve())
                    geometry = validate_replacement(original, replacement, assumption)
                    replacements[path] = {**geometry, "original": original, "replacement": replacement}
                self.replacementFinished.emit((tag, replacements, None))
            except Exception as error:
                self.replacementFinished.emit((tag, {}, error))

        self._executor.submit(validate)

    def _replacement_ready(self, result):
        tag, replacements, error = result
        if tag is not self._replacement_job:
            return
        self._replacement_job = None
        self._refresh_panorama_tools()
        if self._closed:
            return
        if error is not None:
            self._render_error(error)
            return
        replacements = {path: item for path, item in replacements.items()
                        if path in self.sources and item["original"] == self.originals.get(path, path)}
        if replacements:
            before = self._edit_snapshot()
            self.panorama_replacements.update(replacements)
            self._apply_panorama_pixels()
            self._record(before, label='应用外调原片')
            self._refresh(rebuild_image=False)
            self._status(f"已使用 {len(replacements)} 张外调 TIFF")

    def _restore_replacements(self):
        before = self._edit_snapshot()
        for path in self._replacement_sources():
            self.panorama_replacements.pop(path, None)
        self._apply_panorama_pixels()
        self._record(before, label='恢复外调前素材')
        self._refresh(rebuild_image=False)
        self._status("已恢复所选范围的流星原片")

    def _refresh_export_button(self):
        ready = self.can_export()
        self.export_button.setEnabled(ready and hasattr(self.window_api, "open_export"))
        self.export_button.setToolTip("选择导出目录和文件格式。" if ready else
                                     "请先选择银拱底图并为至少一颗可见流星应用锚星。"
                                     if self.mode == "panorama" else "请先选择底图并标记流星。")

    def _sync_split(self, *_):
        ready = bool(self.view in ("blend", "sources") and self.preview is not None
                     and self.canvas._compare is not None)
        self.split_button.setEnabled(ready)
        self.canvas.set_split_view(ready and self.split_button.isChecked())

    def _anchor_pressed(self, side, point, button, _modifiers):
        if button == _LEFT:
            try:
                self._anchor_click((point.x(), point.y()), side)
            except (OSError, ValueError) as exc:
                self._render_error(exc)

    def _snap_anchor(self, side, point):
        canvas = self.anchor_canvases[side]
        radius = min(22, max(2, math.ceil(5 / canvas.zoom)))
        if side == "source":
            source = self.originals.get(self.current_path, self.current_path)
            rgb = self._anchor_images.get("source_rgb")
            if rgb is None:
                rgb = self.cache.frame(source)
            return snap_star(rgb, point, radius)
        if self._anchor_detail is not None:
            (x0, y0, x1, y1), pixels = self._anchor_detail
            if x0 <= point[0] < x1 and y0 <= point[1] < y1:
                local = snap_star(pixels, (point[0] - x0, point[1] - y0), radius)
                return local[0] + x0, local[1] + y0
        if isinstance(self.preview, PanoramaPreview):
            w, h = self.preview.native_size
            pw, ph = self.preview.proxy_size
            local = snap_star(self.preview.base_rgb, (point[0] * pw / w, point[1] * ph / h),
                              max(2, round(radius * pw / w)))
            return local[0] * w / pw, local[1] * h / ph
        return point

    def _anchor_click(self, point, side="source"):
        if self.tool != "anchor" or not self.current_path or not self._base_path():
            return
        if side == "base" and self._pending_star is None:
            self._status("先在左侧原片点一颗亮星。")
            return
        path = self.current_path
        pairs = self.panorama_pairs.get(path, ())
        point = self._snap_anchor(side, point)
        index = 0 if side == "source" else 1
        if any(math.dist(point, pair[index]) < 4 for pair in pairs):
            self._status("这颗星已配对，请选择另一颗星。")
            return
        before = self._edit_snapshot()
        if side == "source":
            self._pending_star = point
            self._record(before, label="点选原片锚星")
        else:
            self.panorama_pairs = {**self.panorama_pairs, path: [*pairs, [self._pending_star, point]]}
            self._pending_star = None
            self._record(before, label='配对锚星')
        self._anchor_hover.clear()
        self._refresh_anchor_marks()
        self._refresh_anchor_controls()

    def _refresh_anchor_marks(self):
        pairs = self.panorama_pairs.get(self.current_path, ())
        for side, canvas in self.anchor_canvases.items():
            index = 0 if side == "source" else 1
            points = [(pair[index], str(i)) for i, pair in enumerate(pairs, 1)]
            if side == "source" and self._pending_star is not None:
                points.append((self._pending_star, f"{len(pairs) + 1}?"))
            if side in self._anchor_hover:
                points.append((self._anchor_hover[side], ""))
            canvas.set_anchor_points(points)

    def _load_anchor_canvases(self):
        source = self.originals.get(self.current_path, self.current_path)
        base = self._base_path()
        if self._anchor_images.get("source") != source:
            rgb = self.cache.frame(source)
            self.anchor_source_canvas.set_image(rgb)
            self._anchor_images.update(source=source, source_rgb=rgb)
        identity = self._base_identity()
        if self._preview_identity != identity:
            self._schedule_initial_preview(identity, False)
            return
        if self._anchor_images.get("base") != base:
            self.anchor_base_canvas.set_image(self.preview.base_rgb, native_size=self.preview.native_size)
            self._anchor_images["base"] = base
            self._anchor_detail = self._anchor_detail_request = None
            self.anchor_base_canvas.set_mask_tiles([])
            self._defer_anchor_detail()
        self._refresh_anchor_marks()
        self._refresh_anchor_controls()

    def _undo_anchor(self):
        if self._pending_star is not None:
            before = self._edit_snapshot()
            self._pending_star = None
            self._record(before, label="取消原片锚星")
        else:
            path = self.current_path
            pairs = self.panorama_pairs.get(path, ())
            if not pairs:
                return
            before = self._edit_snapshot()
            self.panorama_pairs = {**self.panorama_pairs, path: pairs[:-1]}
            if self.panorama_placements.get(path, {}).get("pairs") == pairs:
                self.panorama_placements = {name: value for name, value in self.panorama_placements.items()
                                            if name != path}
                self._apply_panorama_pixels()
            self._record(before, label='撤销一对锚星')
        self._refresh_anchor_marks()
        self._refresh_anchor_controls()

    def _apply_anchors(self):
        path = self.current_path
        if not self._base_path():
            return
        source = self.originals.get(path, path)
        pairs = self.panorama_pairs.get(path, ())
        try:
            size = list(self.anchor_source_canvas.image_size) if self.tool == "anchor" else source_dimensions(source)
            matrix = fit_anchors(pairs, size)
        except (OSError, ValueError) as exc:
            self._render_error(exc)
            return
        before = self._edit_snapshot()
        self.panorama_placements = {**self.panorama_placements, path: {
            "source": source, "source_size": size, "matrix": matrix, "pairs": pairs,
        }}
        ids = {layer.id for layer in self.layers if layer.source == path}
        self.panorama_automatic = {key: value for key, value in self.panorama_automatic.items() if key not in ids}
        self.panorama_verified_visible.difference_update(ids)
        self._pending_star = None
        self.tool = "move"
        self.view = "blend"
        self._apply_panorama_pixels()
        self._record(before, label='应用锚星定位')
        self._refresh()
        self._status(f"已使用 {len(pairs)} 对锚星定位 {Path(source).name}。")

    def _defer_anchor_detail(self, *_):
        if self.tool == "anchor":
            self._anchor_detail_timer.start()

    def _request_anchor_detail(self):
        if self._closed:
            return
        canvas = self.anchor_base_canvas
        if self.tool != "anchor" or canvas.zoom < .35:
            self._anchor_detail = None
            self._anchor_detail_request = None
            canvas.set_mask_tiles([])
            return
        w, h = canvas.image_size
        viewport = canvas.viewport_rect()
        a, b = (canvas.image_point(p) for p in (viewport.topLeft(), viewport.bottomRight()))
        box = (max(0, math.floor(a.x())), max(0, math.floor(a.y())),
               min(w, math.ceil(b.x())), min(h, math.ceil(b.y())))
        if box[0] >= box[2] or box[1] >= box[3]:
            return
        key = self._base_path(), box
        if self._anchor_detail_request == key:
            return
        self._anchor_detail_request = key
        future = self._preview_executor.submit(anchor_detail, *key)

        def finished(job):
            try:
                self.anchorDetailFinished.emit((key, job.result()))
            except (RuntimeError, OSError, ValueError):
                pass

        future.add_done_callback(finished)

    def _anchor_detail_ready(self, value):
        key, pixels = value
        if key == self._anchor_detail_request and self.tool == "anchor":
            self._anchor_detail = key[1], pixels
            self.anchor_base_canvas.set_mask_tiles([(key[1], photo_image(pixels))])

    def _reset_preview(self):
        self._cancel_initial_preview()
        self._preview_identity = self._canvas_identity = None
        self._preview_frame = self.preview = None
        self._exposure_frame = None
        self._mask_cache.clear()

    def _defer_preview_patches(self):
        self._patch_flush_timer.start()

    def _flush_preview_patches(self):
        if self._slider_before is not None or self._gesture is not None:
            self._defer_preview_patches()
        elif self.preview is not None:
            self.preview.flush_patches()

    def _prepare_preview(self):
        path = self._base_path()
        if not path:
            return None
        identity = self._base_identity()
        if identity != self._preview_identity:
            self.preview = CompositePreview(path, self.sources, self.originals, self.cache, self.base_exposure)
            self._preview_identity = identity
            self._preview_frame = None
            self._mask_cache.clear()
        return self.preview

    def _base_identity(self):
        return self._base_path(), tuple(self.sources), tuple(self.originals.items()), self.mode

    def _requires_background_preview(self, identity):
        base = identity[0]
        if self._handoff_preview:
            return True
        width, height = self._handoff_sizes.get(base) or image_info(Path(base))[:2]
        sources = {layer.source for layer in self._active_layers() if layer.visible}
        return (width * height >= 12_000_000 or len(sources) >= 6
                or any(Path(path).suffix.lower() in RAW_SUFFIXES for path in {base, *sources}))

    def _schedule_initial_preview(self, identity, build_blend):
        layers = tuple(self._active_layers()) if build_blend else ()
        panorama = self._panorama_tracks() if self.mode == "panorama" else None
        signature = identity, layers, build_blend, panorama
        if self._initial_request is not None and signature == self._initial_request[0]:
            return
        self._cancel_initial_preview()
        cancelled = Event()
        arguments = (identity, layers, build_blend, cancelled)
        keywords = {}
        if panorama is not None:
            keywords["panorama"] = panorama
        elif self.base_exposure:
            keywords["exposure"] = self.base_exposure
        future = self._preview_executor.submit(_initialize_preview, *arguments, **keywords)
        self._initial_request = signature, cancelled, future
        self._status("正在读取底图和融合流星…" if build_blend else "正在读取底图…")

        def finished(job):
            if cancelled.is_set():
                return
            try:
                value = job.result()
            except Exception as exc:
                value = exc
            try:
                self.initialPreviewFinished.emit((cancelled, value))
            except RuntimeError:
                pass

        future.add_done_callback(finished)

    def _cancel_initial_preview(self):
        if self._initial_request is not None:
            _, cancelled, future = self._initial_request
            cancelled.set()
            future.cancel()
            self._initial_request = None

    def _initial_preview_ready(self, result):
        cancelled, value = result
        if self._initial_request is None or self._initial_request[1] is not cancelled or self._closed:
            return
        (identity, layers, build_blend, panorama), *_ = self._initial_request
        self._initial_request = None
        if (identity != self._base_identity() or (build_blend and layers != tuple(self._active_layers()))
                or (panorama is not None and panorama != self._panorama_tracks())):
            if self.view in ("blend", "sources", "base"):
                self._refresh()
            return
        if isinstance(value, Exception):
            self._set_loading(False)
            self._render_error(value)
            return
        if value is not None:
            self.preview, self._preview_frame = value
            self._preview_identity = identity
            if isinstance(self.preview, CompositePreview) and self.preview.exposure != self.base_exposure:
                self._update_base_exposure()
            self._refresh()
            self._status("已显示融合" if build_blend else "已显示底图")

    def _set_loading(self, loading):
        self.empty_heading.setText("正在读取照片…" if loading else "合成流星")
        self.empty_choices.setVisible(not loading)
        self.empty_mode.setVisible(not loading)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._anchor_detail_timer.stop()
        self.cancel_panorama_job()
        self._patch_flush_timer.stop()
        self._cancel_initial_preview()
        self.cancel_detection(notify=False)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._preview_executor.shutdown(wait=False, cancel_futures=True)
        self.preview = None
        self._anchor_images.clear()
        self._anchor_detail = self._anchor_detail_request = None
        self.cache.discard_except([])

    def _material_mode(self):
        if self.mode == "panorama":
            return "original"
        for layer in self.layers:
            if layer.id in self._selected and layer.source == self.current_path:
                return layer.primary.source_mode
        return "aligned"

    def _update_image(self):
        if self.tool == "anchor":
            self._load_anchor_canvases()
            return
        if self.mode == "panorama":
            self._update_panorama_image()
            return
        identity = self._base_identity()
        if self.view in ("base", "blend", "sources") and identity[0] and not self._closed:
            build_blend = self.view != "base" and bool(self.sources)
            pending_frame = build_blend and self._preview_frame is None
            if ((identity != self._preview_identity or pending_frame)
                    and self._requires_background_preview(identity)):
                self._schedule_initial_preview(identity, build_blend)
                self._set_loading(True)
                self._retain_view_after_load |= self.canvas.image_size != (0, 0)
                self._canvas_identity = None
                self.canvas.set_image(None, preserve_view=True)
                return
        self._set_loading(False)
        preserve_view = self._canvas_identity is not None or self._retain_view_after_load
        self._retain_view_after_load = False
        preview = (self.preview if self.view == "material" and identity == self._preview_identity
                   else self._prepare_preview() if self.view != "material" else None)
        if self.view in ("blend", "sources") and preview and self.sources:
            identity = ("composite", self._preview_identity)
            if self._preview_frame is None:
                self._preview_frame = photo_image(preview.base_rgb)
                active = self._active_layers()
                preview.prime(active)
                boxes = preview.bounds(active)
                self.canvas.set_image(self._preview_frame, preserve_view=True)
                for box in changed_regions(list(boxes.values())):
                    self._write_roi(active, box)
            if self._canvas_identity != identity:
                self.canvas.set_image(self._preview_frame, preserve_view=preserve_view)
                self._compare_key = None
            compare_key = ("base", self._preview_identity)
            if self._compare_key != compare_key:
                self.canvas.set_compare_image(preview.base_rgb)
                self._compare_key = compare_key
        elif self.view == "material" and self.current_path:
            mode = self._material_mode()
            filename = self.originals.get(self.current_path, self.current_path) if mode == "original" else self.current_path
            identity = ("material", filename, self._preview_identity)
            if self._canvas_identity != identity:
                raw = preview.source(self.current_path, mode) if preview else self.cache.frame(filename)
                self.canvas.set_image(raw, preserve_view=preserve_view)
        elif self.view == "base" and preview:
            identity = ("base", self._preview_identity)
            if self._canvas_identity != identity:
                self.canvas.set_image(preview.base_rgb, preserve_view=preserve_view)
        else:
            identity = None
            if self._canvas_identity is not None or self.canvas._image is not None:
                self.canvas.set_image(None)
        self._canvas_identity = identity
        if hasattr(self.window_api, "set_image_info"):
            w, h = self.canvas.image_size
            filename = filename if identity and identity[0] == "material" else self._base_path()
            if w and h and filename:
                if filename in self._handoff_sizes:
                    depth = 16 if Path(filename).suffix.lower() in RAW_SUFFIXES or preview is not None else None
                else:
                    _, _, dtype, _ = image_info(Path(filename))
                    depth = 16 if "16" in dtype else 8
                self.window_api.set_image_info(self, w, h, depth)
            else:
                self.window_api.set_image_info(self, 0, 0, None)

    def _update_panorama_image(self):
        identity = self._base_identity()
        native = None
        filename = self._base_path()
        if self.view == "material" and self.current_path:
            filename = self.originals.get(self.current_path, self.current_path)
            canvas_identity = "panorama-source", filename
            image = self.cache.frame(filename, save_thumbnail=True) if self._canvas_identity != canvas_identity else None
        elif self.view != "material" and filename:
            if self._preview_identity != identity:
                self._schedule_initial_preview(identity, self.view in ("blend", "sources"))
                self._set_loading(True)
                if self.canvas._image is not None:
                    self.canvas.set_image(None, preserve_view=True)
                self._canvas_identity = None
                return
            preview = self.preview
            native = preview.native_size
            if self.view == "base":
                canvas_identity = "panorama-base", identity
                image = preview.base_rgb
            else:
                canvas_identity = "panorama-composite", identity
                if self._preview_frame is None:
                    self._preview_frame = photo_image(preview.base_rgb)
                    preview.tracks = self._panorama_tracks()
                    for box in changed_regions(preview.bounds().values()):
                        self._write_panorama_roi(box)
                image = self._preview_frame
        else:
            canvas_identity, image = None, None
        self._set_loading(False)
        if canvas_identity != self._canvas_identity:
            same_base = (canvas_identity is not None and self._canvas_identity is not None
                         and native is not None and self.canvas.image_size == native)
            original = self.preview.base_rgb if native and self.view in ("blend", "sources") else None
            self.canvas.set_image(image, preserve_view=same_base, original=original, native_size=native)
            self._canvas_identity = canvas_identity
        if hasattr(self.window_api, "set_image_info"):
            w, h = self.canvas.image_size
            self.window_api.set_image_info(self, w, h, 16 if w else None)

    def _write_panorama_roi(self, box):
        data = self.preview.compose(box)
        self._defer_preview_patches()
        if data is None:
            return
        proxy_box, pixels = data
        if self.canvas._image is self._preview_frame:
            self.canvas.patch_image(proxy_box, pixels, native_box=box)
        else:
            painter = QPainter(self._preview_frame)
            painter.drawImage(QPointF(*proxy_box[:2]), photo_image(pixels))
            painter.end()
        self.roiUpdated.emit(box)

    def _apply_panorama_pixels(self):
        preview = self.preview
        if not isinstance(preview, PanoramaPreview):
            return
        previous, current = preview.tracks, self._panorama_tracks()
        changed = {key for key in previous.keys() | current.keys() if previous.get(key) != current.get(key)}
        old_bounds = preview.bounds()
        preview.tracks = current
        if self._preview_frame is None:
            return
        new_bounds = preview.bounds()
        for box in changed_regions([bounds.get(key) for key in changed for bounds in (old_bounds, new_bounds)]):
            self._write_panorama_roi(box)

    def _write_roi(self, active, box):
        patch = self.preview.compose(active, box)
        self._defer_preview_patches()
        current = self.canvas._image is self._preview_frame
        if current:
            self.canvas.patch_image(box, patch)
        else:
            painter = QPainter(self._preview_frame)
            painter.drawImage(QPointF(box[0], box[1]), photo_image(patch))
            painter.end()
        self.roiUpdated.emit(box)

    def _apply_layer_pixels(self, old):
        if self.mode == "panorama":
            self._apply_panorama_pixels()
            return
        if self._preview_frame is None or self.preview is None:
            return
        previous, current = self._active_layers(old), self._active_layers()
        elements = {layer.id: layer for layer in previous}
        updated = {layer.id: layer for layer in current}
        changed = {key for key in elements.keys() | updated.keys()
                   if elements.get(key) is not updated.get(key) and (
                       key not in elements or key not in updated or
                       (elements[key].strokes, elements[key].visible) != (updated[key].strokes, updated[key].visible)
                   )}
        if not changed:
            return
        # Reuse immutable geometry already indexed by the last preview.
        before = self.preview.bounds(previous)
        after = self.preview.bounds(current)
        regions = changed_regions([box for key in changed for box in (before.get(key), after.get(key))])
        for box in regions:
            self._write_roi(current, box)

    def _zoom_changed(self, ratio):
        self.zoom_label.setText(f"{ratio * 100:.0f}%" if self.canvas.image_size != (0, 0) else "—")
        self._refresh_transform()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "detect_more"):
            self._refresh_compact_controls()

    def _refresh_compact_controls(self):
        compact = 0 < self.width() < 930
        single_row = 0 < self.width() < 780 or (self.width() < 930 and self.height() < 360)
        panorama = self.mode == "panorama"
        anchoring = self.tool == "anchor"
        self.canvas_options.layout().setContentsMargins(7, 2 if compact else 4, 7, 2 if compact else 4)
        self.canvas_options.setFixedHeight(34 if single_row else 36 if compact else 40)
        self.tool_row.setVisible(anchoring or not single_row)
        self.canvas_more.setVisible(single_row)
        self.fit_button.setVisible(not single_row)
        self.actual_button.setVisible(not single_row)
        for side in self.anchor_canvases:
            self.anchor_headings[side].setVisible(not single_row)
            self.anchor_captions[side].setVisible(single_row)
            self.anchor_captions[side].raise_()
        self.detect_button.setVisible(not panorama and not compact)
        self.detect_all.setVisible(not panorama and not compact)
        self.detect_more.setVisible(not panorama and compact)
        self.cancel_detection_button.setVisible(not panorama and not compact and self._detect_job is not None)
        self.zoom_label.setVisible(not compact)
        self.brush_alt_hint.setVisible(not compact)
        self.brush_hint.setVisible(not compact)

    def canvas_fit(self):
        self.canvas.fit()

    def canvas_actual_size(self):
        self.canvas.actual_size()

    def _refresh_canvas_menu(self):
        with QSignalBlocker(self.compact_width_spin), QSignalBlocker(self.compact_feather_spin):
            self.compact_width_spin.setValue(self.eraser_width if self.tool == "erase" else self.brush_width)
            self.compact_feather_spin.setValue(self.feather)
        self.compact_material_action.setEnabled(bool(self.current_path) and self.view != "material")
        self.compact_source_action.setVisible(self.mode != "panorama")
        self.compact_reset_action.setVisible(self.mode != "panorama")
        self.compact_source_action.setEnabled(self.source_toggle.isEnabled())
        self.compact_reset_action.setEnabled(self.restore_button.isEnabled())
        self.compact_delete_action.setEnabled(self.delete_button.isEnabled())

    def _refresh(self, *, rebuild_image=True):
        self._syncing = True
        try:
            self.empty_sources.setText(f"1. 已选 {len(self.sources)} 张流星照片" if self.sources else "1. 选择流星照片…")
            matching = bool(self._base_path())
            self.empty_base.setText(f"2. 已选 {len(self.base_paths)} 张底图" if matching else "2. 选择干净底图…")
            for control, primary in ((self.empty_sources, not self.sources),
                                     (self.empty_base, bool(self.sources) and not matching)):
                if control.property("primary") != primary:
                    control.setProperty("primary", primary)
                    control.style().unpolish(control)
                    control.style().polish(control)
            if not self.canvas.image_size[0]:
                self.zoom_label.setText("—")
            workflow_base = self._workflow_uses_developed_base()
            for control in (self.empty_mode, self.output_mode):
                control.setCurrentIndex(_MODES.index(self.mode))
                control.setEnabled(not workflow_base)
            panorama = self.mode == "panorama"
            self.auto_panorama_button.setVisible(not workflow_base)
            self.workflow_align_button.setVisible(panorama and workflow_base)
            self.replace_base_button.setVisible(not workflow_base)
            self.choose_panorama_button.setVisible(not workflow_base)
            anchoring = self.tool == "anchor"
            self.canvas_stack.setCurrentIndex(int(anchoring))
            self.canvas_options.setVisible(not anchoring)
            self.mask_toggle.setVisible(not anchoring)
            self.anchor_tool.setVisible(panorama)
            self.anchor_tool.setEnabled(panorama and bool(self.current_path and matching))
            self.start_anchors_button.setEnabled(self.anchor_tool.isEnabled())
            self.panorama_settings.setVisible(panorama)
            self.panorama_advanced.setVisible(panorama)
            self.panorama_ev_slider.setValue(round(self.panorama_global_ev * 10))
            self.panorama_ev_slider.refresh_readout()
            self.assume_srgb.setChecked(self.panorama_assume_srgb)
            self.panorama_pts_button.setText("关联 PTGui 工程…" if not self.panorama_pts else
                                             "更换关联工程…")
            self.panorama_pts_button.setToolTip(self.panorama_pts or "可选，保存关联工程的路径。")
            base = self._base_path()
            paired = len(self._pairs())
            if self.mode == "separate":
                self.base_name.setText(f"已配对 {paired} / {len(self.sources)} 张同名底图" +
                                       (f"\n当前底图 · {Path(base).name}" if base else "\n当前原片未配对"))
            else:
                self.base_name.setText(f"当前底图 · {Path(base).name}" if base else "请选择干净底图")
            self.base_name.setToolTip(base)
            self.empty_base.setText("2. 选择银拱底图…" if panorama and not matching else self.empty_base.text())
            self._refresh_compact_controls()
            self.tool_buttons["remove"].setVisible(not panorama)
            self.source_toggle.setVisible(not panorama)
            self.restore_button.setVisible(not panorama)
            self.optimize_button.setVisible(not panorama)
            self.choose_original_button.setVisible(not panorama)
            self.exposure_label.setVisible(not panorama)
            self.exposure_slider.parentWidget().setVisible(not panorama)
            self._refresh_anchor_controls()
            self.base_folder_button.setVisible(self.mode == "separate")
            self.exposure_slider.setValue(round(self.base_exposure * 10))
            self.exposure_slider.refresh_readout()
            self.view_buttons[self.view].setChecked(True)
            self._refresh_detection_controls()
            self.tool_buttons[self.tool].setChecked(True)
            self.tool_options.setCurrentIndex(3 if anchoring else 0 if self.tool in ("paint", "erase")
                                              else 1 if self.tool == "move" else 2)
            self._sync_width()
            self._rebuild_layer_list()
            self._rebuild_candidates()
            if rebuild_image:
                self._update_image()
            self._refresh_overlays()
            self._refresh_fields()
            self._sync_split()
            self._refresh_export_button()
        except Exception as exc:
            self._render_error(exc)
        finally:
            self._syncing = False
        self.refresh_filmstrip()

    def _rebuild_layer_list(self):
        scroll_position = self.layer_list.verticalScrollBar().value()
        layers = self._active_layers()
        self._selected.intersection_update(item.id for item in layers)
        self.layer_list.clear()
        self._hover_layer = None
        self.layer_list.setFixedHeight(min(166, max(67, 31 * len(layers) + 4)))
        self.select_all.setEnabled(bool(layers))
        for number, layer in enumerate(layers, 1):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, layer.id)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, f"流星 {number} · {Path(layer.source).name}")
            item.setSizeHint(QSize(0, 31))
            widget = QWidget()
            widget.setProperty("compositeHoverLayer", layer.id)
            widget.setMouseTracking(True)
            widget.installEventFilter(self)
            row = _row_layout(widget, margins=(2, 1, 2, 1), spacing=3)
            for field, icon, tip in (
                    ("visible", "visible" if layer.visible else "hidden", "隐藏图层" if layer.visible else "显示图层"),
                    ("locked", "locked" if layer.locked else "unlocked", "解锁图层" if layer.locked else "锁定图层")):
                button = QToolButton()
                button.setObjectName(f"compositeLayer_{field}")
                button.setIcon(_icon(icon))
                button.setIconSize(QSize(22, 22))
                button.setFixedSize(26, 26)
                button.setStyleSheet("QToolButton { padding: 1px; min-height: 0px; }")
                button.setToolTip(tip)
                button.setAccessibleName(tip)
                button.setProperty("compositeHoverLayer", layer.id)
                button.setMouseTracking(True)
                button.installEventFilter(self)
                button.clicked.connect(lambda checked=False, key=layer.id, attr=field: self._toggle_layer(key, attr))
                row.addWidget(button)
            name = Path(layer.source).stem
            source = "原始" if layer.primary.source_mode == "original" else "素材"
            if layer.alignment_pending:
                source = "对齐待复查" if layer.aligned_points else "待复查原片"
            if self.mode == "panorama":
                placement = self.panorama_placements.get(layer.source)
                auto = self.panorama_automatic.get(layer.id, {})
                if layer.id in self.panorama_verified_visible or auto.get("visibility_status") == "sky_verified":
                    source = "已核对可见"
                elif auto.get("geometry_status") == "verified":
                    source = "待核对可见"
                elif placement:
                    source = "已定位"
                else:
                    source = "待配对"
                if layer.source in self.panorama_replacements:
                    source += " · 外调"
            title = ElidedLabel(f"{number} · {source} · {name}")
            widget.setToolTip(f"流星 {number} · {source} · {Path(self.originals.get(layer.source, layer.source)).name}")
            if self.mode == "panorama" and auto:
                reason = auto.get("reason", "")
                residual = auto.get("residual_px")
                if residual is not None:
                    reason += f" · 星点偏差 {residual:.1f} px"
                if reason:
                    widget.setToolTip(widget.toolTip() + "\n" + reason)
            title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            row.addWidget(title, 1)
            find = _push("定位流星", "compositeLocate", lambda _checked=False, key=layer.id: self._locate(key))
            find.setStyleSheet("QPushButton { min-height:0; padding:1px 4px; }")
            find.setFixedSize(65, 25)
            find.setProperty("compositeHoverLayer", layer.id)
            find.setMouseTracking(True)
            find.installEventFilter(self)
            row.addWidget(find)
            self.layer_list.addItem(item)
            self.layer_list.setItemWidget(item, widget)
            widget.setMaximumWidth(self.layer_list.viewport().width())
            item.setSelected(layer.id in self._selected)
        self.layer_list.verticalScrollBar().setValue(scroll_position)

    def _layer_selection_changed(self):
        if self._syncing:
            return
        self._selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.layer_list.selectedItems()}
        self._anchor = None
        if self.view == "material":
            self._update_image()
        self._refresh_fields()
        self._refresh_overlays()

    def _select(self, ids):
        self._selected = set(ids)
        with QSignalBlocker(self.layer_list):
            for pos in range(self.layer_list.count()):
                item = self.layer_list.item(pos)
                item.setSelected(item.data(Qt.ItemDataRole.UserRole) in self._selected)
        self._refresh_fields()
        self._refresh_overlays()

    def _get(self, key):
        return next((item for item in self.layers if item.id == key), None)

    def _editable(self):
        return [item for item in self.layers if item.id in self._selected and not item.locked]

    def _refresh_fields(self):
        if self.mode == "panorama":
            self._refresh_panorama_tools()
        chosen = [item for item in self.layers if item.id in self._selected]
        count = len(chosen)
        self.selection_text.setText("未选中流星" if count == 0 else
                                    "已选 1 颗" if count == 1 else f"批量编辑：已选 {count} 颗")
        editable = [item for item in chosen if not item.locked]
        selected = [item.primary for item in editable]
        if chosen and not selected:
            self.selection_text.setText(self.selection_text.text() + " · 已锁定")
        locked = [item for item in chosen if item.locked]
        self.unlock_row.setVisible(bool(locked))
        self.lock_notice.setText("已锁定位置与参数" if len(locked) == count else f"{len(locked)} 颗位置与参数已锁定")
        in_fusion = self.view in ("blend", "sources")
        repair = count == 1 and len(selected) == 1 and chosen[0].visible
        self.brush_hint.setText("修补所选流星" if repair and in_fusion else
                                "先选一颗流星修补" if in_fusion else "在素材上画流星" if self.view == "material" else "底图仅用于查看")
        self.paint_new.setVisible(self.view != "material" and self.width() >= 930)
        self.paint_new.setEnabled(bool(self.current_path))
        for name, (control, default, label, unit) in self.fields.items():
            if name in self.field_labels:
                panorama_only = name in ("width", "panorama_exposure_ev")
                applies_panorama = panorama_only or name in ("feather", "star_removal")
                show = applies_panorama if self.mode == "panorama" else not panorama_only
                control.parentWidget().setVisible(show)
                self.field_labels[name].setVisible(show)
            elif isinstance(control, QCheckBox):
                control.setVisible(self.mode != "panorama")
            values = ([item.panorama_exposure_ev * 10 for item in editable]
                      if name == "panorama_exposure_ev" else
                      [self._effective(item, name, default) for item in selected])
            equal = values and all(value == values[0] for value in values)
            value = values[0] if values else default
            with QSignalBlocker(control):
                control.setEnabled(bool(selected))
                if isinstance(control, QComboBox):
                    control.setCurrentIndex(control.findText(value) if equal else -1)
                elif isinstance(control, QCheckBox):
                    control.setTristate(bool(values and not equal))
                    control.setCheckState(Qt.CheckState.PartiallyChecked if values and not equal else
                                          Qt.CheckState.Checked if value else Qt.CheckState.Unchecked)
                elif not control.isSliderDown():
                    displayed = round(value)
                    control.setValue(displayed)
                    control.refresh_readout()
                    if not equal:
                        label.setText("不同" if values else "—")
                else:
                    control.refresh_readout()
        for action in (self.delete_button, self.restore_button, self.source_toggle, self.optimize_button):
            action.setEnabled(bool(selected))
        self.sync_button.setEnabled(len(chosen) == 1 and any(
            not item.locked and item.id not in self._selected for item in self.layers))
        if selected:
            modes = {item.source_mode for item in selected}
            self.source_toggle.setText("使用素材" if modes == {"original"} else "使用原片")
            self.source_toggle.setToolTip("切换所选流星的像素来源。原片在「底图与输出模式」选择。")
        if selected and all(item.alignment_pending for item in chosen if not item.locked):
            self.source_toggle.setEnabled(False)
            self.source_toggle.setToolTip("待复查流星可显示图层后，在融合画面中手动调整位置。")

    @staticmethod
    def _effective(stroke, name, default):
        value = getattr(stroke, name)
        automatic = {"brightness_override": "auto_brightness", "background_cleanup_override": "auto_cleanup",
                     "black_point_override": "auto_black_point"}.get(name)
        if name == "feather" and not stroke.feather_manual and stroke.auto_feather is not None:
            return stroke.auto_feather
        if value is None and automatic and stroke.auto_blend_enabled:
            value = getattr(stroke, automatic)
        return default if value is None else value

    def _slider_begin(self):
        slider = self.sender()
        if self._editing_slider is not None and self._editing_slider is not slider:
            self._editing_slider.finish_edit()
        self._editing_slider = slider
        if self._slider_before is None:
            if any(slider is config[0] for config in self.fields.values()):
                self._slider_before = {layer.id: layer for layer in self._editable()}
            else:
                self._slider_before = self._edit_snapshot()
            self._refresh_overlays()

    def _slider_finish(self):
        before, self._slider_before = self._slider_before, None
        layers, self._slider_layers = self._slider_layers, {}
        slider, self._editing_slider = self._editing_slider, None
        if before is not None:
            if self._exposure_frame is not None:
                self._update_base_exposure()
            title = {self.exposure_slider: "底图曝光", self.panorama_ev_slider: "银拱全局曝光",
                     self.threshold_slider: "候选分数门槛", self.batch_threshold_slider: "批量添加分数门槛"}.get(
                         slider, slider.accessibleName() if slider is not None else "融合参数")
            value = f"（{slider.readout.text()}）" if slider is not None else ""
            label = f"调整{title}{value}"
            if isinstance(before, dict):
                if layers:
                    self._record_layer_delta(before, layers, label)
            else:
                self._record(before, label=label)
            self._refresh_overlays()
            self._defer_preview_patches()

    def _exposure_changed(self, value):
        if self._syncing:
            return
        before = self._edit_snapshot()
        self.base_exposure = value / 10
        self.exposure_slider.setToolTip(f"底图曝光 {self.base_exposure:+.1f} EV")
        self._update_base_exposure()
        if self._slider_before is None:
            self._record(before, label='调整底图曝光')

    def _update_base_exposure(self):
        preview = self.preview
        if not isinstance(preview, CompositePreview):
            return
        if (self._slider_before is not None and self.canvas.zoom * self.canvas.devicePixelRatioF() < .5
                and self.view in ("base", "blend", "sources") and max(preview.width, preview.height) > 2560):
            self._show_exposure_overview(preview)
            return
        if self._exposure_frame is not None:
            is_overview = self.canvas._image is self._exposure_frame
            self._exposure_frame = None
        else:
            is_overview = False
        preview.update_exposure(self.base_exposure)
        if self._preview_frame is not None:
            was_displayed = is_overview or self.canvas._image is self._preview_frame
            self._preview_frame = photo_image(preview.base_rgb)
            if was_displayed:
                self.canvas.set_image(self._preview_frame, preserve_view=True, original=preview.base_rgb)
            active = self._active_layers()
            for box in changed_regions(preview.bounds(active).values()):
                self._write_roi(active, box)
        if self.view == "base":
            self.canvas.set_image(preview.base_rgb, preserve_view=True)
            self._canvas_identity = ("base", self._preview_identity)

    def _show_exposure_overview(self, preview):
        base = photo_image(preview.update_exposure(self.base_exposure, overview=True))
        frame = base.copy() if self.view != "base" and self._preview_frame is not None else base
        if frame is not base:
            active = self._active_layers()
            fx, fy = frame.width() / preview.width, frame.height() / preview.height
            painter = QPainter(frame)
            for box in changed_regions(preview.bounds(active).values()):
                a, b, c, d = (round(box[0] * fx), round(box[1] * fy),
                              round(box[2] * fx), round(box[3] * fy))
                if c > a and d > b:
                    patch = preview.compose(active, box)
                    pixels = cv2.resize(patch, (c-a, d-b), interpolation=cv2.INTER_AREA)
                    painter.drawImage(QPointF(a, b), photo_image(pixels))
            painter.end()
            self._defer_preview_patches()
        self._exposure_frame = frame
        self.canvas.set_image(frame, preserve_view=True, original=base, native_size=(preview.width, preview.height))

    def _change_field(self, field, value):
        if self._syncing or value == "":
            return
        updates = {field: value}
        if field == "feather":
            updates["feather_manual"] = True
        editable = self._editable()
        old = self.layers
        if field == "panorama_exposure_ev":
            changed = {item.id: replace(item, panorama_exposure_ev=value / 10) for item in editable}
        else:
            changed = {item.id: item.changed(**updates) for item in editable}
        self.layers = [changed.get(item.id, item) for item in old]
        self._apply_layer_pixels(old)
        self._refresh_overlays()
        self._refresh_fields()
        if self._slider_before is None:
            title = self.field_labels[field].text() if field in self.field_labels else "融合参数"
            self._record_layer_delta({layer.id: layer for layer in editable}, changed, f"调整{title}")
        elif isinstance(self._slider_before, dict):
            for layer in editable:
                self._slider_before.setdefault(layer.id, layer)
            self._slider_layers.update(changed)

    def _sync_selected_parameters(self):
        if len(self._selected) != 1:
            return
        source = self._get(next(iter(self._selected)))
        if source is None:
            return
        names = ("width", "feather", "star_removal") if self.mode == "panorama" else (
            "brightness_override", "background_cleanup_override", "blend_mode_override", "feather",
            "saturation_override", "star_removal", "mask_choke", "black_point_override",
            "preserve_brightness_override", "match_exposure_override")
        updates = {name: self._effective(source.primary, name, self.fields[name][1]) for name in names}
        updates["feather_manual"] = True
        layers = []
        count = 0
        for layer in self.layers:
            if layer.id != source.id and not layer.locked:
                layer = layer.changed(**updates)
                if self.mode == "panorama":
                    layer = replace(layer, panorama_exposure_ev=source.panorama_exposure_ev)
                count += 1
            layers.append(layer)
        if count:
            self._commit_layers(layers, label='同步参数到其余流星')
            self._status(f"已同步融合参数到 {count} 颗流星")

    def _commit_layers(self, layers, selected=None, before=None, *, label="编辑流星图层"):
        if self._editing_slider is not None:
            self._editing_slider.finish_edit()
        if before is None:
            before = self._edit_snapshot()
        old = self.layers
        self.layers = layers
        if selected is not None:
            self._selected = set(selected)
        self._apply_layer_pixels(old)
        self._refresh(rebuild_image=self.view == "material")
        self._record(before, label=label)

    def _toggle_layer(self, key, attr):
        self._commit_layers([replace(item, **{attr: not getattr(item, attr)}) if item.id == key else item
                             for item in self.layers], label=("锁定或解锁流星" if attr == "locked" else "显示或隐藏流星"))

    def _unlock_selected(self):
        self._commit_layers([replace(item, locked=False) if item.id in self._selected and item.locked else item
                             for item in self.layers], label='解锁所选流星')
        self._status("已解锁所选流星")

    def _delete_selected(self):
        selected = {layer.id for layer in self._editable()}
        if selected:
            self._commit_layers([item for item in self.layers if item.id not in selected],
                                self._selected - selected, label='删除流星图层')

    def _restore_geometry(self):
        selected = {layer.id for layer in self._editable()}
        self._commit_layers([item.restored() if item.id in selected else item for item in self.layers], label='恢复流星位置和形状')

    def _toggle_source(self):
        selected = [layer for layer in self._editable() if not layer.alignment_pending]
        if not selected:
            return
        mode = "aligned" if all(layer.primary.source_mode == "original" for layer in selected) else "original"
        if mode == "original" and all(item.source not in self.originals for item in selected):
            self._choose_original()
            if all(item.source not in self.originals for item in selected):
                return
        ids = {layer.id for layer in selected if mode == "aligned" or layer.source in self.originals}
        self._commit_layers([item.switched_source(mode) if item.id in ids else item for item in self.layers], label='切换流星像素来源')

    def _auto_optimize(self):
        preview = self._prepare_preview()
        if not preview:
            self._status("请先选择底图。")
            return
        replacements = {}
        for layer in self._editable():
            if self._pairs().get(layer.source) != self._base_path():
                continue
            source = preview.source(layer.source, layer.primary.source_mode)
            values = analyze_meteor_blend_parameters(source, preview.clean, layer.primary,
                                                    group_strokes=list(layer.strokes))
            strokes = tuple(replace(item) for item in layer.strokes)
            for item in strokes:
                if not item.erase:
                    apply_auto_blend_parameters(item, values, values["feather"])
            replacements[layer.id] = replace(layer, strokes=strokes)
        self._commit_layers([replacements.get(item.id, item) for item in self.layers], label='优化所选流星融合')

    def _locate(self, key):
        layer = self._get(key)
        if layer is None:
            return
        if self.current_path != layer.source:
            self.select_photo(layer.source)
        if self.mode == "panorama":
            if self._panorama_box(layer):
                self.set_view("blend")
                self._select({key})
                box = self._panorama_box(layer)
                self.canvas.center_on(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            elif self._base_path():
                self.set_tool("anchor")
            return
        if self.view in ("base", "sources"):
            self.set_view("blend")
        self._select({key})
        w, h = self.canvas.image_size
        if w and h:
            box = layer_box(replace(layer, visible=True), w, h, self.view != "material")
            if box:
                self.canvas.center_on(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            else:
                self._status("这颗流星在画面外，可恢复原位。")

    def set_view(self, view):
        if view not in self.view_buttons:
            return
        self._cancel_gesture()
        if self.tool == "anchor":
            self.tool = "move"
            self._pending_star = None
        self.view = view
        self._anchor = None
        self._refresh()

    def set_tool(self, tool):
        if tool not in self.tool_buttons or tool == "compare":
            return
        self._cancel_gesture()
        if tool == "anchor":
            if self.mode != "panorama" or not self.current_path or not self._base_path():
                return
            self.tool = tool
            self._pending_star = None
            self._anchor_hover.clear()
            self._refresh()
            return
        if self.mode == "panorama" and tool == "remove":
            return
        was_anchor = self.tool == "anchor"
        if was_anchor:
            self._pending_star = None
        self.tool = tool
        self._anchor = None
        if self.mode == "panorama" and tool == "paint" and (was_anchor or not self._selected):
            self.view = "material"
        self._refresh()

    def _sync_width(self):
        width = self.eraser_width if self.tool == "erase" else self.brush_width
        with QSignalBlocker(self.width_slider), QSignalBlocker(self.feather_slider):
            self.width_slider.setValue(width)
            self.feather_slider.setValue(self.feather)
        self.width_slider.default = 28 if self.tool == "erase" else 24
        self.width_slider.refresh_readout()
        self.feather_slider.refresh_readout()
        self.canvas.set_tool(self.tool, self.brush_width, self.eraser_width)

    def _width_changed(self, value):
        if self.tool == "erase":
            self.eraser_width = value
        else:
            self.brush_width = value
        self.canvas.set_tool(self.tool, self.brush_width, self.eraser_width)
        if hasattr(self.window_api, "remember_view"):
            self.window_api.remember_view()

    def _feather_changed(self, value):
        self.feather = value
        self.feather_slider.setToolTip(f"新笔画羽化 {value} px")
        if hasattr(self.window_api, "remember_view"):
            self.window_api.remember_view()

    def _refresh_overlays(self):
        self._refresh_layer_hover()
        if self.mode == "panorama":
            self._refresh_panorama_overlays()
            return
        self.canvas.set_anchor_points([])
        w, h = self.canvas.image_size
        if not w or not h:
            self.canvas.set_mask_tiles([])
            self.canvas.set_annotations([])
            self.canvas.set_candidates([])
            return
        material = self.view == "material"
        active = ([item for item in self.layers if item.source == self.current_path
                   and item.primary.source_mode == self._material_mode()] if material
                  else self._active_layers())
        cache = {}
        if material or self.view in ("blend", "sources"):
            for layer in active:
                if self._shows_layer_mask(layer):
                    key = (layer.id, w, h, material)
                    entry = self._mask_cache.get(key)
                    if entry is not None and entry[0] is layer:
                        cache[key] = entry
                        continue
                    result = layer_crop(layer, w, h, transformed=not material)
                    if result is not None:
                        _, alpha, _, box = result
                        color = np.empty((*alpha.shape, 4), dtype=np.uint8)
                        color[..., :3] = [255, 51, 64]
                        color[..., 3] = np.rint(alpha * (95 if material else 64)).astype(np.uint8)
                        cache[key] = layer, box, photo_image(color)
        old = self._mask_cache
        self._mask_cache = cache
        dirty = [entry[1] for key in old.keys() | cache.keys() for entry in (old.get(key), cache.get(key))
                 if entry is not None and (old.get(key) is not cache.get(key))]
        tiles = [(box, image) for _, box, image in cache.values()]
        if dirty:
            self.canvas.set_mask_tiles(tiles, dirty[0])
        for box in dirty[1:]:
            self.canvas.update_image_box(box)
        self.canvas.set_annotations(annotations(active, w, h) if self.view == "sources" else [])
        self._refresh_candidates()
        self._refresh_transform()

    def _show_masks_changed(self, checked):
        self.show_masks = checked
        with QSignalBlocker(self.mask_toggle), QSignalBlocker(self.compact_mask_action):
            self.mask_toggle.setChecked(checked)
            self.compact_mask_action.setChecked(checked)
        self._refresh_overlays()
        if hasattr(self.window_api, "remember_view"):
            self.window_api.remember_view()

    def _shows_layer_mask(self, layer):
        if not layer.visible or self.view == "base" or self._slider_before is not None:
            return False
        if self.show_masks:
            return True
        return self.tool in ("paint", "erase") and (
            layer.source == self.current_path if self.view == "material" else layer.id in self._selected)

    def _panorama_box(self, layer):
        track = self._panorama_tracks([layer]).get(layer.id)
        if not track:
            return None
        points = np.asarray(track["target_polyline_xy"])
        padding = max(5, track["mask_width_px"] / 2 + track["feather_px"])
        left, top = points.min(axis=0) - padding
        right, bottom = points.max(axis=0) + padding
        w, h = self.canvas.image_size
        return max(0., left), max(0., top), min(w, right), min(h, bottom)

    def _refresh_panorama_overlays(self):
        self.canvas.set_candidates([])
        self.canvas.set_transform_frame({})
        self.canvas.set_anchor_points([])
        if self.tool == "anchor":
            self._refresh_anchor_marks()
            return
        tiles = []
        tracks = self._panorama_tracks() if self.view != "material" else {}
        w, h = self.canvas.image_size
        for layer in self.layers:
            if not w or not h or not self._shows_layer_mask(layer):
                continue
            if self.view == "material":
                if layer.source != self.current_path:
                    continue
                scale = np.asarray([w-1, h-1])
                points = np.asarray(layer.original_points or layer.primary.points) * scale
                track = {"id": layer.id, "target_polyline_xy": points.tolist(),
                         "mask_width_px": layer.primary.width,
                         "feather_px": self._effective(layer.primary, "feather", layer.primary.feather),
                         "target_erasures": [(np.asarray(poly) * scale).tolist() for poly in layer.panorama_erasures]}
                from panorama_composite import projected_track_box
                box = projected_track_box(track, (h, w))
            else:
                track = tracks.get(layer.id)
                box = self._panorama_box(layer) if track else None
                if box:
                    box = tuple(map(round, box))
            if box and box[2] > box[0] and box[3] > box[1]:
                alpha = panorama_track_weight(track, box)
                red = np.empty((*alpha.shape, 4), dtype=np.uint8)
                red[..., :3] = [255, 51, 64]
                red[..., 3] = np.rint(alpha * 85).astype(np.uint8)
                tiles.append((box, photo_image(red)))
        self.canvas.set_mask_tiles(tiles)
        notes = []
        if self.view == "sources":
            for layer in self.layers:
                box = self._panorama_box(layer) if layer.visible else None
                if box:
                    notes.append({"source": Path(layer.source).stem, "boxes": [box],
                                  "original_boxes": [], "transformed": True, "original_state": False})
        self.canvas.set_annotations(notes)
        self._mask_cache.clear()

    def _refresh_layer_hover(self):
        layer = self._get(self._hover_layer)
        box = None
        w, h = self.canvas.image_size
        if (self._slider_before is None and layer and layer.visible and w and h
                and self.view in ("blend", "sources")):
            box = self._panorama_box(layer) if self.mode == "panorama" else layer_box(layer, w, h)
        self.canvas.set_hover_boxes([box] if box else [])

    def _refresh_transform(self):
        w, h = self.canvas.image_size
        chosen = [item for item in self._active_layers() if item.id in self._selected and item.visible]
        if (self._slider_before is None and self.mode != "panorama" and w and h
                and len(chosen) == 1 and self.tool == "move"
                and self.view in ("blend", "sources")):
            self.canvas.set_transform_frame({} if chosen[0].locked else layer_frame(chosen[0], w, h, self.canvas.zoom))
        else:
            self.canvas.set_transform_frame({})

    def _refresh_detection_controls(self):
        pairs = self._pairs()
        running = self._detect_job is not None
        current_ready = self.current_path in pairs
        self.detect_button.setEnabled(current_ready and not running)
        self.detect_all.setEnabled(bool(pairs) and not running)
        self._refresh_compact_controls()
        for index, enabled in enumerate((current_ready and not running, bool(pairs) and not running, running)):
            self.detect_more.menu().actions()[index].setEnabled(enabled)
        self.detect_more.setEnabled(bool(pairs))
        self.detect_button.setToolTip("查找当前素材的候选轨迹" if current_ready else "请先选择流星照片及对应底图。")
        self.detect_all.setToolTip(f"检测有对应底图的 {len(pairs)} 张素材" if pairs else "请先选择流星照片及对应底图。")

    def start_detection(self, _checked=False, *, all_photos=False, path=None):
        if self._detect_job is not None or self._closed or self.mode == "panorama":
            return
        pairs = self._pairs()
        path = path or self.current_path
        if not all_photos:
            pairs = {path: pairs[path]} if path in pairs else {}
        if not pairs:
            return
        stop = self._detect_stop = Event()
        progress_signal, finished_signal = self.detectionProgress, self.detectionFinished

        def progress(done, total):
            try:
                progress_signal.emit((stop, done, total))
            except RuntimeError:
                pass

        def finished(future):
            if stop.is_set():
                return
            try:
                value = future.result()
            except Exception as error:
                value = error
            try:
                finished_signal.emit((stop, pairs, all_photos, value))
            except RuntimeError:
                pass

        self._detect_job = self._executor.submit(_detect_photos, pairs, stop, progress)
        self._refresh_detection_controls()
        self._detection_progress((stop, 0, len(pairs)))
        self._detect_job.add_done_callback(finished)

    def _detection_progress(self, progress):
        stop, done, total = progress
        if stop is self._detect_stop and hasattr(self.window_api, "show_progress"):
            self.window_api.show_progress(f"正在检测流星 · {done}/{total} 张", done, total, module=self)

    def cancel_detection(self, _checked=False, *, notify=True):
        if self._detect_stop is None:
            return
        self._detect_stop.set()
        self._detect_stop = None
        self._detect_job.cancel()
        self._detect_job = None
        if notify:
            self._refresh_detection_controls()
            self._status("已取消流星检测")

    def _detection_ready(self, result):
        stop, pairs, all_photos, value = result
        if self._closed or stop is not self._detect_stop:
            return
        self._detect_job = self._detect_stop = None
        self._refresh_detection_controls()
        if isinstance(value, Exception):
            self._render_error(value)
            return
        found, errors, removed = value
        current_pairs = self._pairs()
        valid = {name: marks for name, marks in found.items() if current_pairs.get(name) == pairs[name]}
        before = self._edit_snapshot()
        self.proposals.update(valid)
        total = sum(len(marks) for marks in valid.values())
        if valid and not all_photos and total:
            self._view_material(next(iter(valid)))
        if total:
            self.candidate_section.header.setChecked(True)
        self._rebuild_candidates()
        self._refresh_candidates()
        fixed = f" · 已排除 {removed} 条固定轨迹" if removed else ""
        summary = f"检测完成 · {len(valid)} 张照片找到 {total} 条候选{fixed}"
        if errors:
            details = "\n".join(f"{name}：{error}" for name, error in errors)
            if hasattr(self.window_api, "show_error"):
                self.window_api.show_error(f"{summary} · {len(errors)} 张检测失败", details, module=self)
        else:
            self._status(summary)
        if valid:
            self._record(before, label="生成流星候选")

    def _candidate_items(self, path=None, *, threshold=None):
        path = path or self.current_path
        threshold = self.threshold if threshold is None else threshold
        used = {tuple(map(tuple, layer.aligned_points or layer.primary.points))
                for layer in self.layers if layer.source == path}
        return [stroke for stroke in self.proposals.get(path, ())
                if (stroke.auto_score or 0) >= threshold and tuple(map(tuple, stroke.points)) not in used]

    def _rebuild_candidates(self):
        candidates = self._candidate_items()
        self.candidate_section.setVisible(self.mode != "panorama" and any(self.proposals.values()))
        previous = self.candidate_list.currentRow()
        with QSignalBlocker(self.candidate_list), QSignalBlocker(self.threshold_slider), QSignalBlocker(self.batch_threshold_slider):
            self.threshold_slider.setValue(self.threshold)
            self.threshold_slider.refresh_readout()
            self.batch_threshold_slider.setValue(self.batch_threshold)
            self.batch_threshold_slider.refresh_readout()
            self.candidate_list.clear()
            for index, stroke in enumerate(candidates, 1):
                self.candidate_list.addItem(f"候选 {index} · {stroke.auto_score or 0} 分")
            if candidates:
                self.candidate_list.setCurrentRow(max(0, min(previous, len(candidates) - 1)))
        self.accept_button.setEnabled(bool(candidates))
        self.accept_all.setEnabled(any(self._candidate_items(path, threshold=self.batch_threshold) for path in self.sources))
        self.accept_all.setToolTip(f"一次添加全部素材中 {self.batch_threshold} 分及以上的候选")

    def _refresh_candidates(self, _row=None):
        w, h = self.canvas.image_size
        if not w or not h or self.view != "material" or self._material_mode() != "aligned":
            self.canvas.set_candidates([])
            return
        tracks = [[coordinate for x, y in (item.points[0], item.points[-1])
                   for coordinate in (x * (w - 1), y * (h - 1))]
                  for item in self._candidate_items()]
        self.canvas.set_candidates(tracks, self.candidate_list.currentRow(), offer=True)

    def _threshold_changed(self, value):
        before = self._edit_snapshot()
        self.threshold = value
        self._rebuild_candidates()
        self._refresh_candidates()
        if self._slider_before is None:
            self._record(before, label=f"调整候选分数门槛（{value}）")

    def _batch_threshold_changed(self, value):
        before = self._edit_snapshot()
        self.batch_threshold = value
        self._rebuild_candidates()
        if self._slider_before is None:
            self._record(before, label=f"调整批量添加分数门槛（{value}）")

    def _accept_candidate(self, index):
        items = self._candidate_items()
        if 0 <= index < len(items):
            layer = MeteorLayer.create(self.current_path, replace(items[index], locked=False))
            self._commit_layers([*self.layers, layer], {layer.id}, label='添加候选流星')
            self._status("已添加流星，可调整蒙版与参数")

    def _accept_all_candidates(self):
        pending = [MeteorLayer.create(path, replace(stroke, locked=False)) for path in self.sources
                   for stroke in self._candidate_items(path, threshold=self.batch_threshold)]
        if pending:
            self._commit_layers([*self.layers, *pending], {layer.id for layer in pending}, label='批量添加候选流星')
            self._status(f"已添加 {len(pending)} 颗达到 {self.batch_threshold} 分的流星")

    def _canvas_press(self, point, button, modifiers):
        w, h = self.canvas.image_size
        if not w or not h:
            return
        point = (point.x(), point.y())
        if self.tool == "anchor":
            return
        if (self.mode == "panorama" and self.view in ("blend", "sources")
                and self.tool not in ("paint", "erase")):
            for layer in reversed(self.layers):
                box = self._panorama_box(layer) if layer.visible else None
                if box and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]:
                    if button == _LEFT:
                        self._select({layer.id})
                    return
            if button == _LEFT and self.tool == "move":
                self._select(set())
            return
        if self.tool in ("paint", "erase"):
            keys = _ALT | _META if sys.platform == "darwin" else _ALT
            # Cocoa converts a physical Control+left click to a right-click event.
            buttons = (_LEFT, _RIGHT) if sys.platform == "darwin" else (_RIGHT,)
            if button in buttons and modifiers & keys == keys:
                width = self.eraser_width if self.tool == "erase" else self.brush_width
                self._gesture = {"kind": "diameter", "start": self.canvas.widget_point(point),
                                 "width": width, "keys": keys}
                self.canvas.set_fixed_cursor(self._gesture["start"])
                return
        if button == _RIGHT and not modifiers & _ALT:
            self._show_layer_menu(point)
            return
        if self.tool in ("paint", "erase"):
            if button != _LEFT:
                return
            if self.view == "base":
                self._status("请切到素材画新流星，或切到融合修补蒙版。")
                return
            chosen = [item for item in self._editable() if item.visible]
            layer = chosen[0] if len(chosen) == 1 and len(self._selected) == 1 else None
            if layer is not None and self.view == "material" and layer.source != self.current_path:
                layer = None
            erase = (self.tool == "erase") ^ bool(modifiers & _ALT)
            if self.mode == "panorama" and not erase and self.view != "material":
                self._status("请切到素材画出新流星，或用橡皮擦清理当前图层。")
                return
            if erase and layer is None and self.view == "material":
                layer = self._hit_layer(point, unlocked=True)
                if layer is not None:
                    self._select({layer.id})
            if layer is None and (self.view != "material" or erase):
                self._status("先选一颗可编辑的流星修补，或切到素材画新流星。")
                return
            if self._selected and not chosen and self._hit_layer(point) is not None:
                self._status("先解锁图层再修改蒙版。")
                return
            width = self.eraser_width if erase else self.brush_width
            context = (self.current_path, self.view, erase)
            connected = bool(modifiers & _SHIFT and self._anchor and self._anchor[0] == context)
            points = [self._anchor[1], point] if connected else [point]
            self._gesture = {"kind": "paint", "points": points, "erase": erase, "layer": layer,
                             "width": width, "context": context, "connected": connected}
            if erase and self.mode == "panorama":
                track = self._panorama_tracks([layer]).get(layer.id) if self.view != "material" else None
                if self.view != "material" and track is None:
                    self._gesture = None
                    return
                self._gesture.update(panorama_erase=True, track=track, before=self._edit_snapshot())
                self._preview_panorama_erase(self._gesture)
            else:
                self.canvas.set_ink(points, width, erase)
        elif button == _LEFT and self.tool == "remove" and self.view != "base":
            self._gesture = {"kind": "remove", "start": QPointF(*point)}
            self.canvas.set_selection_rect(QRectF(QPointF(*point), QPointF(*point)))
        elif button == _LEFT and self.tool == "move" and self.view != "base":
            layer, kind = self._hit_transform(point)
            if layer is None:
                self._select(set())
                return
            selected = set(self._selected)
            if modifiers & _CTRL:
                selected.symmetric_difference_update({layer.id})
                self._select(selected)
                return
            self._select({layer.id})
            if self.view in ("blend", "sources") and not layer.locked:
                self._gesture = {"kind": "transform", "start": point, "original": layer,
                                 "transform": kind, "before": self._edit_snapshot(), "moved": False}

    def _show_layer_menu(self, point):
        if self.view == "base":
            return
        layer = self._hit_layer(point)
        if layer is None:
            return
        self._select({layer.id})
        menu = QMenu(self.canvas)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        lock_action = menu.addAction("解锁图层" if layer.locked else "锁定图层")
        lock_action.triggered.connect(lambda: self._toggle_layer(layer.id, "locked"))
        move_action = menu.addAction("变换流星")
        move_action.setEnabled(not layer.locked)

        def move():
            self.set_view("blend")
            self.set_tool("move")

        move_action.triggered.connect(move)
        remove_action = menu.addAction("删除流星")
        remove_action.setEnabled(not layer.locked)
        remove_action.triggered.connect(self._delete_selected)
        menu.popup(self.canvas.mapToGlobal(self.canvas.widget_point(point).toPoint()))

    def _hit_layer(self, point, *, unlocked=False):
        w, h = self.canvas.image_size
        material = self.view == "material"
        for item in reversed(self._active_layers()):
            if not item.visible or (unlocked and item.locked) or (material and item.source != self.current_path):
                continue
            if self.mode == "panorama" and material:
                if item.original_points:
                    item = item.changed(points=item.original_points)
            box = layer_box(item, w, h, not material)
            if box is None or not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]):
                continue
            result = layer_crop(item, w, h, transformed=not material)
            if result is None:
                continue
            _, alpha, _, bounds = result
            x, y = math.floor(point[0] - bounds[0]), math.floor(point[1] - bounds[1])
            if 0 <= x < alpha.shape[1] and 0 <= y < alpha.shape[0] and alpha[y, x] > .018:
                return item
        return None

    def _hit_transform(self, point):
        w, h = self.canvas.image_size
        if self.view in ("blend", "sources") and len(self._selected) == 1:
            layer = self._get(next(iter(self._selected)))
            if layer and layer.visible and not layer.locked:
                frame = layer_frame(layer, w, h, self.canvas.zoom)
                handles = ("rotate", "left", "right", "top", "bottom")
                distance, key = min(
                    (math.hypot(point[0] - frame[key][0], point[1] - frame[key][1]) * self.canvas.zoom, key)
                    for key in handles)
                if distance <= 6:
                    return layer, key
                corners = [np.array(frame[key]) for key in ("tl", "tr", "br", "bl")]
                signed = [float(np.linalg.det([b - a, np.array(point) - a]))
                          for a, b in zip(corners, corners[1:] + corners[:1])]
                if min(signed) >= 0 or max(signed) <= 0:
                    return layer, "move"
        return self._hit_layer(point), "move"

    def _canvas_drag(self, point, _button, modifiers):
        gesture = self._gesture
        if gesture is None:
            return
        xy = (point.x(), point.y())
        kind = gesture["kind"]
        w, h = self.canvas.image_size
        if kind == "diameter":
            if modifiers & gesture["keys"] != gesture["keys"]:
                self._cancel_gesture()
                return
            delta = self.canvas.widget_point(point).x() - gesture["start"].x()
            self.width_slider.setValue(round(gesture["width"] + delta / max(.25, self.canvas.zoom)))
        elif kind == "paint" and not gesture["connected"]:
            path = gesture["points"]
            if math.hypot(path[-1][0] - xy[0], path[-1][1] - xy[1]) >= max(.5, .7 / self.canvas.zoom):
                path.append(xy)
                if gesture.get("panorama_erase"):
                    self._preview_panorama_erase(gesture)
                else:
                    self.canvas.set_ink(path, gesture["width"], gesture["erase"])
        elif kind == "remove":
            self.canvas.set_selection_rect(QRectF(gesture["start"], point).normalized())
        elif kind == "transform":
            initial = gesture["start"]
            if not gesture["moved"] and math.hypot(xy[0] - initial[0], xy[1] - initial[1]) * self.canvas.zoom < 2:
                return
            gesture["moved"] = True
            original = gesture["original"]
            moving = transformed_layer(original, w, h, gesture["transform"], initial, xy)
            old = self.layers
            self.layers = [moving if layer.id == original.id else layer for layer in old]
            self._apply_layer_pixels(old)
            self._refresh_overlays()

    def _preview_panorama_erase(self, gesture):
        layer, track = gesture["layer"], gesture["track"]
        polygons = eraser_polygons(gesture["points"], gesture["width"])
        w, h = self.canvas.image_size
        if track is not None:
            if not (track.get("original_homography") or track.get("alignment_homography")
                    or track.get("alignment_solution")):
                return
            points = np.asarray(polygons)
            polygons = project_eraser_points(track, points, inverse=True).reshape(points.shape)
            w, h = track["source_size"]
        scale = [max(w - 1, 1), max(h - 1, 1)]
        erasures = tuple(tuple(map(tuple, poly / scale)) for poly in polygons if np.isfinite(poly).all())
        old = self.layers
        updated = replace(layer, panorama_erasures=layer.panorama_erasures + erasures)
        self.layers = [updated if item.id == layer.id else item for item in old]
        self._apply_panorama_pixels()
        self._refresh_overlays()

    def _canvas_release(self, point, button, modifiers):
        gesture = self._gesture
        if gesture is None:
            return
        kind = gesture["kind"]
        if kind == "diameter":
            self._gesture = None
            self.canvas.set_fixed_cursor()
            return
        self._canvas_drag(point, button, modifiers)
        self._gesture = None
        self.canvas.set_ink([])
        self.canvas.set_selection_rect(None)
        w, h = self.canvas.image_size
        if kind == "paint":
            points, erase = gesture["points"], gesture["erase"]
            layer = gesture["layer"]
            if gesture.get("panorama_erase"):
                self._record(gesture["before"], label='擦除银拱流星蒙版')
                self._defer_preview_patches()
            elif layer is None or (self.view == "material" and not erase):
                layers, key = paint_layer(self.layers, self.current_path, points, gesture["width"],
                                          self.feather, w, h, self._material_mode())
                self._commit_layers(layers, {key}, label="画出流星蒙版")
                self._anchor = (gesture["context"], points[-1])
            else:
                updated = add_to_layer(layer, points, gesture["width"], self.feather, w, h,
                                       erase=erase, transformed=self.view != "material")
                if updated is not layer:
                    self._commit_layers([updated if item.id == layer.id else item for item in self.layers], label="擦除流星蒙版" if erase else "补画流星蒙版")
                    self._anchor = (gesture["context"], points[-1])
                elif not erase:
                    self._status("补画请从这颗流星原有蒙版处开始。")
        elif kind == "remove":
            area = QRectF(gesture["start"], point).normalized()
            box = area.left(), area.top(), area.right(), area.bottom()
            removed = {item.id for item in self._active_layers()
                       if not item.locked and (self.view != "material" or item.source == self.current_path)
                       and intersection(layer_box(item, w, h, self.view != "material"), box)}
            if removed:
                self._commit_layers([item for item in self.layers if item.id not in removed],
                                    self._selected - removed, label="删除流星图层")
                self._status(f"已删除 {len(removed)} 颗流星")
        elif kind == "transform" and gesture["moved"]:
            self._record(gesture["before"], label={"rotate": "旋转流星", "move": "移动流星"}.get(gesture["transform"], "拉伸流星"))
            self._defer_preview_patches()

    def _cancel_gesture(self):
        if self._editing_slider is not None:
            self._editing_slider.finish_edit()
        self._slider_finish()
        gesture = self._gesture
        self._gesture = None
        if gesture is None:
            return
        if gesture["kind"] == "diameter":
            self.width_slider.setValue(gesture["width"])
            self.canvas.set_fixed_cursor()
        elif gesture["kind"] == "transform" and gesture["moved"]:
            old = self.layers
            moving = gesture["original"]
            self.layers = [moving if layer.id == moving.id else layer for layer in old]
            self._apply_layer_pixels(old)
            self._refresh_overlays()
        elif gesture.get("panorama_erase"):
            layer = gesture["layer"]
            self.layers = [layer if item.id == layer.id else item for item in self.layers]
            self._apply_panorama_pixels()
            self._refresh_overlays()
        self.canvas.set_ink([])
        self.canvas.set_selection_rect(None)

    def handle_key(self, event):
        key = event.key()
        modifiers = event.modifiers()
        key_type = Qt.Key
        if self.tool == "anchor" and key == key_type.Key_Escape:
            self.set_tool("move")
            return True
        if modifiers == _CTRL and key in (key_type.Key_A, key_type.Key_D):
            if key == key_type.Key_A:
                self.layer_list.selectAll()
            else:
                self._select(set())
            return True
        if modifiers == _CTRL and key_type.Key_1 <= key <= key_type.Key_4:
            self.set_canvas_view_number(key - key_type.Key_1 + 1)
            return True
        if modifiers in (Qt.KeyboardModifier.NoModifier, _SHIFT, Qt.KeyboardModifier.KeypadModifier):
            if key == key_type.Key_F and modifiers != _SHIFT:
                if self.tool == "anchor":
                    for canvas in self.anchor_canvases.values():
                        canvas.fit()
                else:
                    self.canvas.fit()
                return True
            if key in (key_type.Key_Plus, key_type.Key_Equal, key_type.Key_Minus):
                self.canvas.set_zoom(self.canvas.zoom * (1 / 1.25 if key == key_type.Key_Minus else 1.25))
                return True
        if modifiers not in (Qt.KeyboardModifier.NoModifier, _SHIFT, Qt.KeyboardModifier.KeypadModifier):
            return False
        if self.tool == "anchor" and key in (key_type.Key_Left, key_type.Key_Right):
            self._status("正在配对锚星 · 请在画面中点选对应星点，或按 Esc 结束")
            return True
        arrows = {key_type.Key_Left: (-1, 0), key_type.Key_Right: (1, 0),
                  key_type.Key_Up: (0, -1), key_type.Key_Down: (0, 1)}
        if (self.mode != "panorama" and key in arrows and self.tool == "move"
                and self.view in ("blend", "sources")):
            ids = {item.id for item in self._editable() if item.visible}
            if ids:
                x, y = arrows[key]
                step = 10 if modifiers == _SHIFT else 1
                before = self._edit_snapshot()
                old = self.layers
                self.layers = [item.changed(offset_x=item.primary.offset_x + x * step,
                                            offset_y=item.primary.offset_y + y * step)
                               if item.id in ids else item for item in old]
                self._apply_layer_pixels(old)
                self._refresh_overlays()
                self._record(before, label="微移流星", merge=("nudge", frozenset(ids)))
                return True
        smaller = key in (key_type.Key_BracketLeft, key_type.Key_BraceLeft)
        if ((smaller or key in (key_type.Key_BracketRight, key_type.Key_BraceRight))
                and self.tool in ("paint", "erase")):
            slider = self.feather_slider if modifiers == _SHIFT else self.width_slider
            slider.setValue(slider.value() + (-1 if smaller else 1))
            return True
        if event.isAutoRepeat() or modifiers == _SHIFT:
            return False
        if key == key_type.Key_M and self.tool != "anchor":
            self.mask_toggle.toggle()
            return True
        if key in (key_type.Key_Delete, key_type.Key_Backspace):
            if self.tool == "anchor":
                self._undo_anchor()
            else:
                self._delete_selected()
            return True
        tools = {key_type.Key_V: "move", key_type.Key_B: "paint", key_type.Key_E: "erase",
                 key_type.Key_R: "remove", key_type.Key_G: "hand", key_type.Key_P: "hand"}
        if key in tools:
            self.set_tool(tools[key])
            return True
        if key_type.Key_1 <= key <= key_type.Key_4:
            self.set_canvas_view_number(key - key_type.Key_1 + 1)
            return True
        return False

    def set_canvas_view_number(self, number):
        self.set_view(("material", "base", "blend", "sources")[number - 1])

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.Resize and watched is self.layer_list.viewport():
            width = event.size().width()
            for index in range(self.layer_list.count()):
                row = self.layer_list.itemWidget(self.layer_list.item(index))
                if row is not None and row.maximumWidth() != width:
                    row.setMaximumWidth(width)
        if self.tool == "anchor" and watched in self.anchor_canvases.values():
            side = "source" if watched is self.anchor_source_canvas else "base"
            if kind == QEvent.Type.MouseMove and event.buttons() == Qt.MouseButton.NoButton:
                pos = event.position()
                if watched.display_rect().contains(pos) and watched.viewport_rect().contains(pos):
                    point = watched.image_point(pos)
                    self._anchor_hover[side] = self._snap_anchor(side, (point.x(), point.y()))
                else:
                    self._anchor_hover.pop(side, None)
                self._refresh_anchor_marks()
            elif kind == QEvent.Type.Leave:
                self._anchor_hover.pop(side, None)
                self._refresh_anchor_marks()
            elif kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_Space:
                watched.handle_key(event, kind == QEvent.Type.KeyPress)
                return True
        if isinstance(watched, QWidget) and kind in (QEvent.Type.Enter, QEvent.Type.Leave, QEvent.Type.MouseMove):
            layer_id = watched.property("compositeHoverLayer")
            if watched is self.layer_list.viewport() and kind != QEvent.Type.Leave:
                if hasattr(event, "position"):
                    item = self.layer_list.itemAt(event.position().toPoint())
                    layer_id = item.data(Qt.ItemDataRole.UserRole) if item else None
            if watched is self.layer_list.viewport() or layer_id:
                hovered = layer_id if kind != QEvent.Type.Leave else None
                if hovered != self._hover_layer:
                    self._hover_layer = hovered
                self._refresh_layer_hover()
        if self.window_api is not None or not self.isVisible():
            return False
        if event.type() == QEvent.Type.WindowDeactivate and watched is self:
            self.canvas.cancel_gesture()
            self.canvas.set_overlay_hidden(False)
            self.canvas.set_comparison(False)
        if (event.type() == QEvent.Type.KeyPress and isinstance(watched, QWidget)
                and not isinstance(watched, QLineEdit) and (watched is self or self.isAncestorOf(watched))):
            return self.handle_key(event)
        return False
