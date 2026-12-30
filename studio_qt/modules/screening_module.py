"""Photo screening, keyboard review and handoff in the unified workbench."""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from math import hypot
from pathlib import Path
from time import monotonic

import numpy as np
from studio_qt.history import history_edit
from studio_qt.shortcuts import is_delete_key
from studio_qt.state_snapshot import FrozenList, SnapshotDict, freeze

from PySide6.QtCore import QItemSelectionModel, QPointF, QRectF, QThreadPool, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPen
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QFileDialog,
                               QGridLayout, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMenu, QProgressBar, QPushButton, QScrollArea,
                               QSpinBox, QStackedLayout, QStackedWidget, QStyle, QToolButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from background_tasks import CancellationToken
from meteor_screening_core import (IMAGE_SUFFIXES, SCREENING_ALGORITHM_VERSION, ScreeningCandidate,
                                   ScreeningResult, ScreeningSource, discover_screening_sources,
                                   read_screening_display_image, run_screening_analysis,
                                   save_screening_diagnostic_event, screening_diagnostics_file_path,
                                   screening_sources_from_paths)
from meteor_raw_io import RAW_SUFFIXES
from screening_export import export_selected_originals
from screening_selection import (decision_label, keeps_photo, score_cutoff,
                                 sync_photo_decision_from_candidates)
from studio_qt.jobs import Job, JobSignals
from studio_qt.modules.screening_proxy import ScreeningProxyCache
from studio_qt.modules.screening_review import PhotoReview, TrackDecision, TrackGeometry, apply_review
from studio_qt.modules.workflow_widgets import InspectorFooter, section, show_folder
from studio_qt.theme import STATE_COLORS
from studio_qt.widgets.filmstrip import rgb_image
from studio_qt.widgets.parameter_slider import ParameterSlider
from studio_qt.widgets.photo_canvas import PhotoCanvas


MODES = ("标准两阶段", "快速预筛", "标准＋弱迹复核", "最高精度")
FILTERS = ("全部", "待复核", "已保留", "已排除", "飞机/卫星")
STATUSES = ("全部状态", "自动保留", "自动排除", "人工保留", "人工排除", "候选保留", "候选排除")
TAGS = ("全部标签", "有候选", "无候选", "未确认候选", "优先复核", "弱迹待核", "已确认流星",
        "已确认误选", "需人工复核", "飞机/卫星")
STAGES = {"first_pass": 1, "refine": 2, "temporal": 3, "weak_review": 4}
STAGE_LABELS = {1: "初筛完成，等待后续分析", 2: "精查完成，等待时序判断",
                3: "时序判断完成", 4: "弱迹复核完成"}


def _label(text, *, muted=False, wrap=False):
    label = QLabel(text)
    label.setProperty("muted", muted)
    label.setWordWrap(wrap)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def _button(text, action, name="", primary=False):
    button = QPushButton(text)
    button.setObjectName(name)
    button.setProperty("primary", primary)
    button.clicked.connect(action)
    return button


def _section(layout, title):
    header = QToolButton()
    header.setText(title)
    header.setProperty("section", True)
    header.setCheckable(True)
    header.setChecked(True)
    header.setArrowType(Qt.ArrowType.DownArrow)
    header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    from PySide6.QtWidgets import QSizePolicy
    header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    layout.addWidget(header)
    content = QWidget()
    group = QVBoxLayout(content)
    group.setContentsMargins(1, 0, 1, 6)
    group.setSpacing(5)
    layout.addWidget(content)

    def toggle(visible):
        content.setVisible(visible)
        header.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)

    header.toggled.connect(toggle)
    return group


@dataclass
class Preview:
    image: object
    width: int
    height: int
    depth: int | None
    full: bool


class PhotoBrowserTable(QTreeWidget):
    """Keep file names readable as the photo browser is narrowed."""

    def __init__(self):
        super().__init__()
        self.detail_widths = []

    def resizeEvent(self, event):
        super().resizeEvent(event)
        remaining = self.viewport().width() - 110
        for column, width in enumerate(self.detail_widths, 1):
            hidden = remaining < width
            self.setColumnHidden(column, hidden)
            if not hidden:
                remaining -= width


class ScreeningCanvas(PhotoCanvas):
    """Draw the proposed manual track in the same coordinates as its endpoints."""

    manualStartCancelled = Signal()

    def __init__(self):
        super().__init__()
        self.manual_start = None
        self.manual_end = None
        self._highres_boxes = ()

    def set_highres_boxes(self, boxes):
        if boxes != self._highres_boxes:
            self._highres_boxes = boxes
            self.update()

    def set_manual_start(self, point):
        self.manual_start = point
        self.manual_end = point
        self.update()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.manual_start is not None:
            area = self.display_rect().intersected(self.viewport_rect())
            self.manual_end = self.image_point(event.position()) if area.contains(event.position()) else None
            self.update()

    def mousePressEvent(self, event):
        if self.manual_start is not None and event.button() == Qt.MouseButton.RightButton:
            self.manualStartCancelled.emit()
            event.accept()
        else:
            super().mousePressEvent(event)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        if self.manual_start is not None:
            self.manual_end = None
            self.update()

    def _paint_overlays(self, painter, dirty):
        super()._paint_overlays(painter, dirty)
        if self._highres_boxes:
            painter.save()
            painter.setClipRect(self.display_rect(), Qt.ClipOperation.IntersectClip)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffd15c"), 1.5))
            for x0, y0, x1, y1 in self._highres_boxes:
                area = QRectF(self.widget_point((x0, y0)), self.widget_point((x1, y1))).normalized()
                if area.intersects(dirty):
                    painter.drawRect(area.adjusted(-1., -1., 1., 1.))
            painter.restore()
        if self.manual_start is None:
            return
        start = self.widget_point(self.manual_start)
        end = self.widget_point(self.manual_end) if self.manual_end is not None else None
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in (("#17222d", 3.5), ("#86cfff", 1.5)):
            pen = QPen(QColor(color), width)
            painter.setPen(pen)
            painter.drawEllipse(start, 5, 5)
            if end is not None and (end - start).manhattanLength() > 5:
                pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(start, end)
        painter.restore()


def _preview_info(source):
    from meteor_composer_core import image_info
    if source.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        # image_info's EXIF transpose loads the raster. Only read the JPEG/PNG header here.
        from PIL import Image
        with Image.open(source) as image:
            width, height = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            depth = 16 if image.mode.startswith("I;16") else 8
        return width, height, depth
    width, height, dtype, _ = image_info(source)
    return width, height, np.dtype(dtype).itemsize * 8


def _read_preview(path, proxy, full, reference, proxy_cache):
    source = Path(path)
    try:
        width, height, depth = _preview_info(source)
    except (OSError, TypeError, ValueError):
        width, height, depth = 0, 0, None
    if not full:
        pixels = proxy_cache.display(source, proxy)
        width, height = width or pixels.shape[1], height or pixels.shape[0]
        native = (source.suffix.lower() not in RAW_SUFFIXES and not proxy
                  and (width, height) == (pixels.shape[1], pixels.shape[0]))
        return Preview(rgb_image(np.ascontiguousarray(pixels)), width, height, depth, native)
    reference_pixels = None
    if reference is not None and source.suffix.lower() in RAW_SUFFIXES:
        image = reference.image
        reference_pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), -1)
        reference_pixels = reference_pixels[:, :image.width() * 3].reshape(image.height(), image.width(), 3)
    pixels = np.ascontiguousarray(read_screening_display_image(source, reference_pixels))
    return Preview(rgb_image(pixels), width or pixels.shape[1], height or pixels.shape[0], depth, True)


class ScreeningModule(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window_api = window
        self.setObjectName("screeningModule")
        self.setAcceptDrops(True)
        self.folder = ""
        self.results: list[ScreeningResult] = []
        self.by_path: dict[str, ScreeningResult] = {}
        self._order: list[str] = []
        self._settled = {}
        self._stages: dict[str, dict[int, bytes]] = {}
        self._reviews = SnapshotDict(encode=lambda review: freeze(asdict(review)))
        self._project_results = None
        self._track_ids: dict[str, list[str | None]] = {}
        self._selection_geometry = None
        self._selection_identity = None
        self._dirty_paths: set[str] = set()
        self.proxies: dict[str, str] = {}
        self._selected_files = False
        self.decisions: dict[str, str] = {}
        self.decision_sources: dict[str, str] = {}
        self.current_path = ""
        self.clean_base = ""
        self._selection_source = ""
        self.active_candidate = -1
        self._candidate_order = []
        self._photo_review_ranker = None
        self._highres_model_path = os.environ.get("METEOR_HIRES_MODEL", "")
        self._highres_token = None
        self._highres_result = None
        self._highres_finding = -1
        self._temporal_model_path = os.environ.get("METEOR_TEMPORAL_MODEL", "")
        self._temporal_output = os.environ.get("METEOR_TEMPORAL_REPORTS", "")
        self._temporal_token = None
        self.analyzed = False
        self.analysis_running = False
        self.analysis_token = None
        self._analysis_started = 0.0
        self._analysis_phase = ""
        self._paused = False
        self._busy_import = False
        self._handoff_running = False
        self._handoff_token = None
        self._generation = 0
        self._visible: list[ScreeningResult] = []
        self._sort_column = -1
        self._sort_descending = False
        self._photo_rows = {}
        self._photo_table_data = ()
        self._kept: list[ScreeningResult] = []
        self._history = deque(maxlen=100)
        self._redo = deque(maxlen=100)
        self._labeling = False
        self._start_point = None
        self._preview_cache = OrderedDict()
        self._preview_pending: set[tuple[str, bool]] = set()
        self._preview_errors: set[tuple[str, bool]] = set()
        self._preview_epoch = 0
        self._proxy_cache = ScreeningProxyCache()
        self._workers = QThreadPool(self)
        self._workers.setMaxThreadCount(2)
        self._analysis_workers = QThreadPool(self)
        self._analysis_workers.setMaxThreadCount(1)
        self._previews = QThreadPool(self)
        self._previews.setMaxThreadCount(1)
        self._full_previews = QThreadPool(self)
        self._full_previews.setMaxThreadCount(1)
        self._updates = QTimer(self)
        self._updates.setInterval(55)
        self._updates.setSingleShot(True)
        self._updates.timeout.connect(self._apply_stream_updates)
        self._analysis_clock = QTimer(self, interval=1000)
        self._analysis_clock.timeout.connect(self._update_analysis_caption)
        self._signals = JobSignals(self)
        self._signals.result.connect(self._job_result, Qt.ConnectionType.QueuedConnection)
        self._signals.error.connect(self._job_error, Qt.ConnectionType.QueuedConnection)
        self._signals.progress.connect(self._on_analysis_event, Qt.ConnectionType.QueuedConnection)
        self._build_ui()
        self._refresh()

    @property
    def checkpoint_path(self):
        path = self.window_api.autosave_path
        return path.with_name(f"{path.stem}-analysis-checkpoint.json")

    @property
    def cutoff(self):
        return score_cutoff(self.sensitivity.value())

    def _build_ui(self):
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        self.left_panel = QWidget()
        self.left_panel.setFixedWidth(274)
        self.left_panel.setProperty("panel", True)
        self.left_panel.setStyleSheet("QWidget#screeningLeft { border-right:1px solid #2b333f; }")
        self.left_panel.setObjectName("screeningLeft")
        navigation = QVBoxLayout(self.left_panel)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.setSpacing(0)
        filter_scroll = QScrollArea()
        filter_scroll.setWidgetResizable(True)
        filter_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        browser = QWidget()
        filter_scroll.setWidget(browser)
        navigation.addWidget(filter_scroll, 1)
        left = QVBoxLayout(browser)
        left.setContentsMargins(10, 8, 10, 5)
        left.setSpacing(7)
        title = _label("照片筛选")
        self._navigation_title = title
        title.setProperty("heading", True)
        left.addWidget(title)
        self.filters = QButtonGroup(self)
        self.quick_filter = QComboBox()
        self.quick_filter.addItems(FILTERS)
        self.quick_filter.setAccessibleName("照片快速筛选")
        self.quick_filter.currentIndexChanged.connect(self._quick_filter_changed)
        for index, label in enumerate(FILTERS):
            choice = _button(label, self._filters_changed)
            choice.setParent(self.left_panel)
            choice.hide()
            choice.setCheckable(True)
            self.filters.addButton(choice, index)
        self.filters.button(0).setChecked(True)
        left.addWidget(self.quick_filter)
        self.search = QLineEdit()
        self.search.setObjectName("photoSearch")
        self.search.setPlaceholderText("搜索文件名")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filters_changed)
        left.addWidget(self.search)
        self.sort = QComboBox()
        self.sort.addItems(["照片顺序", "文件名排序", "候选分数从高到低"])
        self.sort.currentIndexChanged.connect(self._sort_changed)
        self.sort.hide()
        _, filters = section(left, "详细筛选")
        self.status_filter = QComboBox()
        self.status_filter.addItems(STATUSES)
        self.status_filter.currentIndexChanged.connect(self._filters_changed)
        filters.addWidget(self.status_filter)
        self.tag_filter = QComboBox()
        self.tag_filter.addItems(TAGS)
        self.tag_filter.currentIndexChanged.connect(self._filters_changed)
        filters.addWidget(self.tag_filter)
        self.unconfirmed = QCheckBox("只看未确认候选")
        self.unconfirmed.toggled.connect(self._filters_changed)
        filters.addWidget(self.unconfirmed)
        scores = QHBoxLayout()
        scores.addWidget(_label("评分区间"))
        self.minimum_score, self.maximum_score = QSpinBox(), QSpinBox()
        self.minimum_score.setAccessibleName("最低评分")
        self.maximum_score.setAccessibleName("最高评分")
        for field in (self.minimum_score, self.maximum_score):
            field.setRange(0, 100)
            scores.addWidget(field, 1)
        self.maximum_score.setValue(100)
        self.minimum_score.valueChanged.connect(self._filters_changed)
        self.maximum_score.valueChanged.connect(self._filters_changed)
        filters.addLayout(scores)
        filters.addWidget(_button("清除筛选", self._clear_filters))
        self.photo_table = PhotoBrowserTable()
        self.photo_table.setObjectName("screeningPhotoTable")
        self.photo_table.setHeaderLabels(("照片", "状态", "分", "候选"))
        self.photo_table.setRootIsDecorated(False)
        self.photo_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.photo_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.photo_table.customContextMenuRequested.connect(self._table_menu)
        self.photo_table.itemSelectionChanged.connect(self._table_selection_changed)
        self.photo_table.setUniformRowHeights(True)
        self.photo_table.setMinimumHeight(76)
        self.photo_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        header = self.photo_table.header()
        header.setStretchLastSection(False)
        header.setSectionsClickable(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(24)
        style = header.style()
        mark = style.pixelMetric(QStyle.PixelMetric.PM_HeaderMarkSize, None, header)
        margins = 2 * style.pixelMetric(QStyle.PixelMetric.PM_HeaderMargin, None, header) + 4
        for column, caption, longest_cell in (
                (1, "状态", "尚未分析"), (2, "分", "100"), (3, "候选", "1000")):
            header_width = header.fontMetrics().horizontalAdvance(caption) + mark + margins
            row_width = self.photo_table.fontMetrics().horizontalAdvance(longest_cell) + margins
            detail_width = max(header_width - (6 if column == 2 else 0), row_width)
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(column, detail_width)
            self.photo_table.detail_widths.append(detail_width)
        header.sectionClicked.connect(self._sort_header)
        header.setToolTip("点击表头排序，右击可从全部排序项中选择")
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._photo_sort_menu)
        self.photo_table.currentItemChanged.connect(self._choose_table_row)
        left.addWidget(self.photo_table, 1)
        self.counts = _label("", muted=True)
        left.addWidget(self.counts)
        actions = QWidget()
        left = QVBoxLayout(actions)
        left.setContentsMargins(10, 4, 10, 8)
        left.setSpacing(4)
        navigation.addWidget(actions)
        self.folder_label = _label("", muted=True)
        left.addWidget(self.folder_label)
        imports = QHBoxLayout()
        imports.setSpacing(5)
        self.change_folder = _button("导入目录…", self.choose_folder, "changeScreeningFolder")
        imports.addWidget(self.change_folder)
        self.change_files = _button("导入照片…", self.choose_files, "changeScreeningFiles")
        imports.addWidget(self.change_files)
        left.addLayout(imports)
        self.analysis_mode = QComboBox()
        self.analysis_mode.setObjectName("analysisMode")
        self.analysis_mode.addItems(MODES)
        self.analysis_mode.setAccessibleName("分析方式")
        self.analysis_mode.setToolTip("快速预筛便于先浏览；标准两阶段复查明显轨迹；弱迹复核额外提示较淡的轨迹；"
                                      "最高精度从原片分析全部照片，适合复核难辨的短轨迹，耗时更长。")
        self.analysis_mode.setItemData(len(MODES) - 1, "从原片分析全部照片，适合短弱轨迹，耗时更长。",
                                       Qt.ItemDataRole.ToolTipRole)
        self.analysis_mode.currentIndexChanged.connect(self._preference_changed)
        left.addWidget(self.analysis_mode)
        self.start_button = _button("开始分析", self.start_analysis, "startAnalysis", True)
        left.addWidget(self.start_button)
        self.temporal_button = _button("时序复核整组", self._start_temporal_review, "temporalPhotoReview")
        self.temporal_button.setToolTip("读取整组已有候选和连续原片，生成独立的前中后帧复核报告。")
        left.addWidget(self.temporal_button)
        analysis_controls = QHBoxLayout()
        analysis_controls.setSpacing(5)
        self.pause_button = _button("暂停分析", self.pause_analysis, "pauseAnalysis")
        self.cancel_button = _button("取消分析", self.cancel_analysis, "cancelAnalysis")
        analysis_controls.addWidget(self.pause_button)
        analysis_controls.addWidget(self.cancel_button)
        left.addLayout(analysis_controls)
        self.progress = QProgressBar()
        self.progress.setObjectName("analysisProgress")
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        left.addWidget(self.progress)
        self.progress_label = _label("", muted=True, wrap=True)
        left.addWidget(self.progress_label)
        row.addWidget(self.left_panel)

        self.surface = QStackedWidget()
        self.surface.setProperty("canvasSurface", True)
        self.surface.layout().setStackingMode(QStackedLayout.StackingMode.StackAll)
        row.addWidget(self.surface, 1)
        self.empty = QWidget()
        self.empty.setProperty("canvasSurface", True)
        empty_layout = QVBoxLayout(self.empty)
        empty_layout.setContentsMargins(20, 20, 20, 20)
        empty_layout.setSpacing(10)
        empty_layout.addStretch()
        self.empty_title = _label("筛选连续照片")
        self.empty_title.setProperty("title", True)
        empty_layout.addWidget(self.empty_title, 0, Qt.AlignmentFlag.AlignHCenter)
        self.import_button = _button("导入连续照片文件夹…", self.choose_folder, "importButton", True)
        self.import_button.setMinimumSize(204, 38)
        empty_layout.addWidget(self.import_button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.import_files = _button("导入照片文件…", self.choose_files, "importScreeningFiles")
        empty_layout.addWidget(self.import_files, 0, Qt.AlignmentFlag.AlignHCenter)
        self.empty_hint = _label("也可拖入文件夹或多张照片", muted=True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setMinimumHeight(23)
        empty_layout.addWidget(self.empty_hint, 0, Qt.AlignmentFlag.AlignHCenter)
        self.clear_filters = _button("清除照片筛选", self._clear_filters)
        empty_layout.addWidget(self.clear_filters, 0, Qt.AlignmentFlag.AlignHCenter)
        self.retry_empty = _button("重试预览", self._retry_preview)
        self.retry_empty.hide()
        empty_layout.addWidget(self.retry_empty, 0, Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()
        self.canvas = ScreeningCanvas()
        self.canvas.setObjectName("screeningCanvas")
        self.canvas.canvasClicked.connect(self._canvas_clicked)
        self.canvas.manualStartCancelled.connect(self._cancel_manual_start)
        self.canvas.zoomChanged.connect(self._request_detail)
        self.surface.addWidget(self.empty)
        self.surface.addWidget(self.canvas)

        self.right_panel = QWidget()
        self.right_panel.setFixedWidth(280)
        inspector_layout = QVBoxLayout(self.right_panel)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector = QWidget()
        self._inspector_content = inspector
        inspector.setProperty("panel", True)
        scroll.setWidget(inspector)
        inspector_layout.addWidget(scroll, 1)
        right = QVBoxLayout(inspector)
        right.setContentsMargins(11, 7, 11, 7)
        right.setSpacing(3)

        decision = _section(right, "照片决定")
        self.photo_state = _label("", muted=True, wrap=True)
        decision.addWidget(self.photo_state)
        self.analysis_scope = _label("", muted=True, wrap=True)
        decision.addWidget(self.analysis_scope)
        photo_grid = QGridLayout()
        photo_grid.setSpacing(4)
        self.photo_actions = []
        for index, (text, action, name, key) in enumerate((
            ("保留", lambda: self._decide("accept"), "keepPhoto", "P"),
            ("排除", lambda: self._decide("reject"), "rejectPhoto", "X"),
            ("恢复自动", lambda: self._decide(""), "automaticPhoto", "U"),
            ("下一张", self.next_review, "nextReview", "N"),
        )):
            button = _button(text, action, name)
            button.setToolTip(f"{text} ({key})")
            self.photo_actions.append(button)
            photo_grid.addWidget(button, index // 2, index % 2)
        decision.addLayout(photo_grid)
        self.mark_base = _button("设为合成干净底图", lambda: self._toggle_clean_base(self.current_path),
                                 "markScreeningBase")
        decision.addWidget(self.mark_base)
        self.auto_next = QCheckBox("判断后自动下一张")
        self.auto_next.setObjectName("screeningAutoNext")
        self.auto_next.toggled.connect(self._preference_changed)
        decision.addWidget(self.auto_next)

        tracks = _section(right, "候选轨迹")
        self.focus_candidate = QCheckBox("聚焦放大候选 (Z)")
        self.focus_candidate.setObjectName("screeningFocusCandidate")
        self.focus_candidate.setToolTip("跟随选中的候选轨迹放大，按 F 恢复适合窗口。")
        self.focus_candidate.toggled.connect(self._focus_toggled)
        tracks.addWidget(self.focus_candidate)
        self.candidate_list = QListWidget()
        self.candidate_list.setObjectName("candidateList")
        self.candidate_list.setFixedHeight(105)
        self.candidate_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.candidate_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.candidate_list.currentRowChanged.connect(self._set_candidate_row)
        self.candidate_list.itemDoubleClicked.connect(self._focus_from_double_click)
        self.candidate_list.itemSelectionChanged.connect(self._update_track_actions)
        tracks.addWidget(self.candidate_list)
        track_actions = QHBoxLayout()
        track_actions.setSpacing(4)
        self.candidate_actions = []
        for text, label, name, key in (("是流星", "meteor", "confirmMeteor", 1),
                                      ("非流星", "not_meteor", "rejectMeteor", 2),
                                      ("清除判断", "", "clearMeteor", 0)):
            button = _button(text, lambda _checked=False, label=label: self._label_candidate(label), name)
            button.setToolTip(f"{text} ({key})")
            self.candidate_actions.append(button)
            track_actions.addWidget(button)
        tracks.addLayout(track_actions)
        self.manual_button = _button("手动补标轨迹", self._toggle_manual, "markMeteor")
        self.manual_button.setToolTip("在照片上依次点击轨迹起点和终点。")
        self.manual_button.setCheckable(True)
        tracks.addWidget(self.manual_button)
        _, track_tools = section(tracks, "候选管理")
        self.select_all_tracks = _button("全选候选", self.candidate_list.selectAll)
        self.remove_tracks = _button("清除选中候选", self._remove_candidates)
        self.remove_all_tracks = _button("清除全部候选", lambda: self._remove_candidates(all_tracks=True))
        for action in (self.select_all_tracks, self.remove_tracks, self.remove_all_tracks):
            track_tools.addWidget(action)

        sensitivity = _section(right, "筛选灵敏度")
        self.sensitivity = ParameterSlider(5, 95, 45)
        self._history_sensitivity = self.sensitivity.value()
        self._sensitivity_editing = False
        self.sensitivity.editStarted.connect(self._begin_sensitivity_history)
        self.sensitivity.editFinished.connect(self._end_sensitivity_history)
        self.sensitivity.setObjectName("screeningSensitivity")
        self.sensitivity.setAccessibleName("筛选灵敏度")
        self.sensitivity.valueChanged.connect(self._sensitivity_changed)
        amount = QHBoxLayout()
        amount.addWidget(self.sensitivity, 1)
        amount.addWidget(self.sensitivity.readout)
        sensitivity.addLayout(amount)
        scale = QHBoxLayout()
        scale.addWidget(_label("候选更少", muted=True))
        scale.addStretch()
        scale.addWidget(_label("候选更多", muted=True))
        sensitivity.addLayout(scale)

        _, advanced = section(right, "高级")
        self.show_markers = QCheckBox("显示候选标记")
        self.show_markers.setChecked(True)
        self.show_markers.toggled.connect(self._preview_option_changed)
        advanced.addWidget(self.show_markers)
        self.full_detail = QCheckBox("原图精细预览")
        self.full_detail.toggled.connect(self._preview_option_changed)
        advanced.addWidget(self.full_detail)
        advanced.addWidget(_button("重试预览", self._retry_preview))
        advanced.addWidget(_button("查看误判记录", self._open_diagnostic_folder))
        advanced.addWidget(_button("加载个人模型…", self._load_photo_review_model, "loadPhotoReviewModel"))
        self.personal_review = QCheckBox("按个人模型复核")
        self.personal_review.setObjectName("personalPhotoReview")
        self.personal_review.setToolTip("按个人模型分数排列本张照片的候选，保留原始分数和筛选结果。")
        self.personal_review.setEnabled(False)
        self.personal_review.toggled.connect(self._update_details)
        advanced.addWidget(self.personal_review)
        model_is_ready = bool(self._highres_model_path)
        review_header, highres = section(right if model_is_ready else advanced, "原片流星补查", opened=True)
        if model_is_ready:
            review_body = highres.parentWidget()
            right.removeWidget(review_header)
            right.removeWidget(review_body)
            right.insertWidget(0, review_header)
            right.insertWidget(1, review_body)
        self.highres_scan = _button("补查本张原片", self._start_highres_review, "highResPhotoReview")
        self.highres_scan.setToolTip("逐区检查本张原片。黄色框是待核对位置。")
        highres.addWidget(self.highres_scan)
        self.highres_model = _button("选择补查模型…", self._choose_highres_model, "chooseHighResModel")
        highres.addWidget(self.highres_model)
        self.highres_gpu = QCheckBox("补查优先用显卡")
        self.highres_gpu.setChecked(True)
        self.highres_gpu.setToolTip("显卡无法运行时继续使用 CPU。")
        highres.addWidget(self.highres_gpu)
        self.highres_next = _button("定位下一个补查框", self._focus_highres_finding, "focusHighResFinding")
        self.highres_next.setVisible(False)
        highres.addWidget(self.highres_next)
        self.highres_info = _label("", muted=True, wrap=True)
        highres.addWidget(self.highres_info)
        self.directml = QCheckBox("GPU 加速筛片")
        self.directml.setToolTip("通过 DirectML 使用 GPU 加速筛片")
        self.directml.setObjectName("screeningDirectML")
        settings = getattr(self.window_api, "settings", None)
        if settings is not None:
            self.directml.setChecked(settings.value("screeningDirectML", False, type=bool))
        self.directml.toggled.connect(self._provider_changed)
        advanced.addWidget(self.directml)
        advanced.addWidget(_label("默认使用 CPU。切换后，下次分析的候选和分数可能不同。",
                                  muted=True, wrap=True))
        self.kept_label = _label("", muted=True)
        right.addWidget(self.kept_label)
        self.handoff_button = _button("直接带入「合成」 →", lambda: self.handoff(), "handoffButton", True)
        self.align_button = _button("带入「对齐」工作台 →", lambda: self.handoff("alignment"), "screeningAlignment")
        self.export_button = _button("复制导出已选原片…", self.window_api.open_export, "screeningExport")
        footer = InspectorFooter()
        footer.add_button(self.align_button)
        footer.add_button(self.handoff_button, primary=True, row=1)
        footer.add_button(self.export_button, row=2)
        inspector_layout.addWidget(footer)
        right.addStretch()
        row.addWidget(self.right_panel)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "导入连续照片文件夹", self.folder)
        if folder:
            self.import_folder(folder)

    def import_folder(self, folder):
        self.import_paths([folder])

    def choose_files(self):
        formats = " ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))
        paths, _ = QFileDialog.getOpenFileNames(self, "导入连续照片", self.folder, f"照片 ({formats})")
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths):
        if self._busy_import or self._handoff_running or not paths:
            return
        self._cancel_highres_review()
        self._cancel_temporal_review()
        paths = tuple(dict.fromkeys(Path(path).expanduser().resolve() for path in paths))
        if self.analysis_token is not None:
            self.analysis_token.pause_requested = False
            self.analysis_token.cancel()
            self.analysis_token = None
            self.analysis_running = False
            self._drop_provisional()
        self._generation += 1
        self._busy_import = True
        self.window_api.show_status("正在读取照片…")
        self._refresh_controls()

        def discover():
            from_folder = len(paths) == 1 and paths[0].is_dir()
            if from_folder:
                folder = paths[0]
                items = discover_screening_sources(folder)
            else:
                folder = paths[0].parent
                files = (photo for path in paths for photo in (path.iterdir() if path.is_dir() else (path,)))
                items = screening_sources_from_paths(dict.fromkeys(files))
            if not items:
                raise ValueError("所选位置没有可用照片。")
            def sort_name(item):
                return ([int(value) if value.isdigit() else value.casefold()
                         for value in re.split(r"(\d+)", item.path.name)], str(item.path))
            return str(folder), not from_folder, sorted(items, key=sort_name)

        self._workers.start(Job(("import", self._generation), discover, self._signals))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if urls and all(url.isLocalFile() for url in urls):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and all(url.isLocalFile() for url in urls):
            self.import_paths([url.toLocalFile() for url in urls])
            event.acceptProposedAction()

    def start_analysis(self):
        if (self.analysis_running or self._busy_import or self._handoff_running
                or self._highres_token is not None or self._temporal_token is not None or len(self.results) < 3):
            return
        self._generation += 1
        generation = self._generation
        mode = self.analysis_mode.currentText()
        use_directml = self.directml.isChecked()
        source = Path(self.folder)
        checkpoint = self.checkpoint_path
        chosen = tuple(ScreeningSource(Path(path), Path(self.proxies.get(path, path))) for path in self._order)
        proxy_cache = self._proxy_cache
        proxy_cache.start_analysis(generation)
        token = self.analysis_token = CancellationToken("qt-screening", generation)
        self.analysis_running = True
        self._drop_provisional()
        self._paused = False
        self.progress.setValue(0)
        self._analysis_started = monotonic()
        self._analysis_phase = "正在准备 GPU 分析" if use_directml else "正在准备分析"
        self._analysis_clock.start()
        self._update_analysis_caption()
        self._show_analysis_progress(self._analysis_phase, 0)
        self._refresh_controls()

        def run():
            terminal = None

            def accept(event):
                nonlocal terminal
                if event[0] in {"analysis_progress", "analysis_sequence", "analysis_snapshot"}:
                    self._signals.progress.emit(event)
                elif event[0] == "analysis_finished":
                    terminal = event[3], event[5], event[6]
                elif event[0] == "analysis_error":
                    terminal = event

            from runtime_log import append_runtime_log
            run_screening_analysis(source, generation, str(source), token, mode,
                                   checkpoint, accept, 32 << 20, append_runtime_log,
                                   selected_sources=chosen, stream=True,
                                   review_focus=lambda: self.current_path,
                                   proxy_reader=lambda path, proxy: proxy_cache.analyze(path, proxy, generation),
                                   parallel_models=use_directml, force_cpu=not use_directml)
            return token, terminal

        self._analysis_workers.start(Job(("analysis", generation), run, self._signals))

    def pause_analysis(self):
        if self.analysis_running and self.analysis_token is not None:
            self.analysis_token.pause_requested = True
            self.analysis_token.cancel()
            self.progress_label.setText("正在暂停并保存进度…")
            self._show_analysis_progress("正在暂停分析…", self.progress.value())
            self._refresh_controls()

    def cancel_analysis(self):
        if self.analysis_running and self.analysis_token is not None:
            self.analysis_token.pause_requested = False
            self.analysis_token.cancel()
            self.progress_label.setText("正在取消分析…")
            self._show_analysis_progress("正在取消分析…", self.progress.value())
            self._refresh_controls()
        elif self._paused:
            self._discard_checkpoint()
            self._paused = False
            self._drop_provisional()
            self.progress_label.setText("已取消分析")
            self.window_api.show_status("已取消分析")
            self._refresh_controls()

    def _discard_checkpoint(self):
        try:
            self.checkpoint_path.unlink(missing_ok=True)
        except OSError as error:
            self.window_api.show_error("无法清除分析进度", str(error))

    def _on_analysis_event(self, event):
        kind, generation, signature, *values = event
        if kind == "temporal_progress":
            if signature is self._temporal_token and not signature.cancelled:
                count, total, name = values
                self.window_api.show_progress(f"正在时序复核 · {name}",count,total,module=self,
                                              phase="时序复核",cancel=self._cancel_temporal_review)
            return
        if kind == "highres_progress":
            if signature is self._highres_token and not signature.cancelled:
                count, total, backend = values
                self.window_api.show_progress(f"正在补查原片 · {backend}", count, total, module=self,
                                              phase="原片补查", cancel=self._cancel_highres_review)
            return
        if (generation != self._generation or signature != str(Path(self.folder))
                or not self.analysis_running or self.analysis_token.cancelled):
            return
        if kind == "analysis_progress":
            percent, message = values
            self.progress.setValue(int(percent))
            self._analysis_phase = message.split("：", 1)[0]
            self._update_analysis_caption()
            self._show_analysis_progress(message, percent)
        elif kind == "analysis_sequence":
            order = list(values[0])
            if set(order) == set(self._order):
                self._order = order
                if not self._updates.isActive():
                    self._updates.start()
        elif kind == "analysis_snapshot":
            stage, payloads = values
            rank = STAGES[stage]
            for payload in payloads:
                path = json.loads(payload)["path"]
                if path not in self._settled:
                    continue
                snapshots = self._stages.setdefault(path, {})
                if rank not in snapshots:
                    snapshots[rank] = payload
                    if rank == max(snapshots):
                        self._dirty_paths.add(path)
            if self._dirty_paths and not self._updates.isActive():
                self._updates.start()

    def _apply_stream_updates(self):
        self._updates.stop()
        for path in self._dirty_paths:
            self._materialize(path)
        self._dirty_paths.clear()
        self._refresh(keep_current=True, preserve_scroll=True)

    def _drop_provisional(self):
        self._updates.stop()
        dirty = tuple(self._stages)
        self._stages.clear()
        self._dirty_paths.clear()
        for path in dirty:
            self._materialize(path)
        self._refresh(keep_current=True, preserve_scroll=True)

    def _job_result(self, key, data):
        kind, generation, *extra = key
        if kind == "preview":
            if generation != self._preview_epoch:
                return
            path, full = extra
            self._preview_pending.discard((path, full))
            previous = self._preview_cache.get(path)
            if previous is None or not previous.full or data.full:
                self._preview_cache[path] = data
            self._preview_cache.move_to_end(path)
            while (len(self._preview_cache) > 5 or sum(item.image.sizeInBytes() for item in self._preview_cache.values()) > 192 << 20):
                oldest = next((name for name in self._preview_cache if name != self.current_path), None)
                if oldest is None:
                    break
                self._preview_cache.pop(oldest)
            if path == self.current_path:
                if not full or self._wants_detail():
                    self._display_preview(path, self._preview_cache[path])
                self._request_detail()
            self._schedule_preview()
            return
        if generation != self._generation:
            return
        if kind == "temporal":
            token, = extra
            if token is self._temporal_token:
                self._temporal_token = None
                count = data["counts"]
                message = f"时序复核完成 · {count['reviewed']} 张画面 · {count['independent']} 个新弱迹待看"
                self.window_api.finish_progress(message, module=self, phase="时序复核")
                self._refresh_controls()
                if not token.cancelled and data["gallery"]:
                    QDesktopServices.openUrl(QUrl.fromLocalFile(data["gallery"]))
        elif kind == "highres":
            token, path = extra
            if token is self._highres_token:
                self._highres_token = None
                if not token.cancelled:
                    self._highres_finding = -1
                    self._highres_result = data
                count = len(data["unmatched_boxes"])
                caption = f"{Path(path).name} · {count} 处待核对"
                self.window_api.finish_progress(caption, module=self, phase="原片补查")
                if path == self.current_path:
                    self._update_details()
                self._refresh_controls()
        elif kind == "import":
            self._install_import(data)
        elif kind == "analysis":
            self._analysis_completed(*data)
        elif kind == "handoff":
            if self._handoff_token is not extra[1]:
                return
            self._handoff_token = None
            self._handoff_running = False
            self._refresh_controls()
            if extra[0] == "darkroom":
                self.window_api.import_darkroom_stack(data)
            elif extra[0] == "photo_workflow":
                self.window_api.import_workflow_screening(*data)
            else:
                importer = (self.window_api.import_alignment if extra[0] == "alignment"
                            else self.window_api.import_screening)
                importer(*data)

    @history_edit("导入连续照片")
    def _install_import(self, data):
        self._busy_import = False
        folder, selected_files, items = data
        paths = {str(item.path): str(item.proxy_path) for item in items}
        previous_paths = {path: self.proxies.get(path, path) for path in self._order}
        if folder != self.folder or paths != previous_paths:
            self._discard_checkpoint()
            self._replace_photo_set(folder, selected_files, items)
        else:
            self._selected_files = selected_files
            self._clear_previews(keep_path=True)
            self._refresh()
            self.select_photo(self.current_path)
        self.window_api.show_status(f"已导入 {len(items)} 张连续照片", module=self)
        self.window_api.changed()

    def _job_error(self, key, message, details):
        kind, generation, *extra = key
        if kind == "preview":
            if generation != self._preview_epoch:
                return
            path, full = extra
            self._preview_pending.discard((path, full))
            self._preview_errors.add((path, full))
            if path == self.current_path:
                if not full or path not in self._preview_cache:
                    self._show_preview_error(path)
                self.window_api.show_error(f"无法打开照片 {Path(path).name}：{message}", details, module=self)
            self._schedule_preview()
            self._request_detail()
            return
        if generation != self._generation:
            return
        if kind == "temporal":
            if extra[0] is self._temporal_token:
                self._temporal_token = None
                self.window_api.finish_progress("时序复核未完成", module=self, phase="时序复核")
                self._refresh_controls()
                self.window_api.show_error(f"无法时序复核：{message}",details,module=self)
            return
        if kind == "highres":
            if extra[0] is self._highres_token:
                self._highres_token = None
                self.window_api.finish_progress("原片补查未完成", module=self, phase="原片补查")
                self._refresh_controls()
                self.window_api.show_error(f"原片补查失败：{message}", details, module=self)
            return
        if kind == "import":
            self._busy_import = False
            if getattr(self.window_api, "_initial_history_import", None) == "screening":
                self.window_api._initial_history_import = None
        elif kind == "analysis":
            self.analysis_running = False
            self.analysis_token = None
            self._analysis_clock.stop()
            self._drop_provisional()
            self.progress_label.setText("分析未完成")
            self._finish_analysis_progress("分析未完成")
        elif kind == "handoff":
            if self._handoff_token is not extra[1]:
                return
            self._handoff_token = None
            self._handoff_running = False
        self._refresh_controls()
        names = {"import": "导入照片失败", "analysis": "分析未完成", "handoff": "无法带入照片"}
        self.window_api.show_error(f"{names[kind]}：{message}", details, module=self)

    def _replace_photo_set(self, folder, selected_files, sources):
        self.folder = folder
        self._selected_files = selected_files
        self.clean_base = self._selection_source = ""
        self._order = [str(item.path) for item in sources]
        self._settled = {path: asdict(ScreeningResult(path, [], 0)) for path in self._order}
        self._stages.clear()
        self._dirty_paths.clear()
        self._reviews.clear()
        self._highres_result = None
        self.by_path.clear()
        self._track_ids.clear()
        self.proxies = {str(item.path): str(item.proxy_path) for item in sources
                        if item.path != item.proxy_path}
        self.decisions.clear()
        self.decision_sources.clear()
        for path in self._order:
            self._materialize(path)
        self.analyzed = False
        self._paused = False
        self.progress.reset()
        self.progress_label.clear()
        self._history.clear()
        self._redo.clear()
        self._clear_previews()
        self._clear_filters()

    @history_edit("应用筛片分析结果")
    def _analysis_completed(self, token, terminal):
        self.analysis_running = False
        self.analysis_token = None
        self._analysis_clock.stop()
        if token.cancelled:
            self._paused = bool(getattr(token, "pause_requested", False))
            if self._paused:
                saved = getattr(token, "pause_checkpoint_saved", False) or self.checkpoint_path.is_file()
                message = "已暂停分析，继续时接着处理" if saved else "已暂停分析，尚未处理首张照片"
            else:
                self._discard_checkpoint()
                self._drop_provisional()
                message = "已取消分析"
            self.progress_label.setText(message)
            self._finish_analysis_progress(message)
            self._refresh_controls()
            self.window_api.remember_view()
            return
        if not terminal:
            self._job_error(("analysis", self._generation), "分析未返回结果。", "")
            return
        if terminal[0] == "analysis_error":
            self._job_error(("analysis", self._generation), terminal[3], terminal[4])
            return
        results, decode_errors, stats = terminal
        # Commit one official batch without discarding its independent review decisions.
        self._updates.stop()
        self._dirty_paths.clear()
        self._stages.clear()
        final = {item.path: asdict(item) for item in results}
        self._settled = {path: final.get(path, asdict(ScreeningResult(path, [], 0, note="读取失败，待复核")))
                         for path in self._order}
        for path in self._order:
            self._materialize(path)
        self.analyzed = True
        if not stats.get("refine_errors"):
            self._discard_checkpoint()
        errors = list(decode_errors) + list(stats.get("analysis_errors", [])) + list(stats.get("refine_errors", []))
        message = f"分析完成，共 {len(results)} 张照片"
        if self.directml.isChecked():
            caption = {"DmlExecutionProvider": "GPU（DirectML）", "CPUExecutionProvider": "GPU 未启用，已使用 CPU"}
            message += f" · {caption.get(stats.get('meteor_backend'), 'GPU 未启用')}"
        if errors:
            message += f"，{len(errors)} 项需要复核"
            from runtime_log import append_runtime_log
            append_runtime_log(message, "\n".join(str(item) for item in errors))
        self.progress.setValue(100)
        self.progress_label.setText(message)
        self._refresh(keep_current=True, preserve_scroll=True)
        self._finish_analysis_progress(message)
        self.window_api.changed()

    def _show_analysis_progress(self, message, percent):
        extra = {}
        if hasattr(self.window_api, "finish_progress"):
            extra = {"phase": "分析照片", "cancel": self.cancel_analysis}
        self.window_api.show_progress(message, round(max(0, percent) * 10), 1000, module=self, **extra)

    def _finish_analysis_progress(self, message):
        finish = getattr(self.window_api, "finish_progress", None)
        if finish is not None:
            finish(message, module=self, phase="分析照片")
        else:
            self.window_api.show_status(message, module=self)

    def _update_analysis_caption(self):
        if self.analysis_running and self.analysis_token and not self.analysis_token.cancelled:
            minutes, seconds = divmod(int(monotonic() - self._analysis_started), 60)
            self.progress_label.setText(
                f"{self._analysis_phase}\n{max(0, self.progress.value())}% · 已用 {minutes:02}:{seconds:02}")

    def _clear_previews(self, *, keep_path=False):
        self._preview_epoch += 1
        self._previews.clear()
        self._full_previews.clear()
        self._preview_pending.clear()
        self._preview_errors.clear()
        self._preview_cache.clear()
        self._proxy_cache = ScreeningProxyCache()
        if not keep_path:
            self.current_path = ""
            self._selection_geometry = self._selection_identity = None
        self._displayed_path = ""
        self._displayed_full = False
        self.canvas.set_image(None)

    def _request_preview(self, path, *, full=False):
        if not path or any(detail == full for _, detail in self._preview_pending):
            return
        reference = self._preview_cache.get(path)
        pending = (path, full)
        if pending not in self._preview_errors and (reference is None or full and not reference.full):
            self._preview_pending.add(pending)
            proxy = self.proxies.get(path)
            proxy_cache = self._proxy_cache
            pool = self._full_previews if full else self._previews
            pool.start(Job(("preview", self._preview_epoch, path, full),
                           lambda: _read_preview(path, proxy, full, reference, proxy_cache), self._signals))

    def _schedule_preview(self):
        path = self.current_path
        if not path:
            return
        if path not in self._preview_cache:
            self._request_preview(path)
            return
        index = next((i for i, item in enumerate(self._visible) if item.path == path), -1)
        if index < 0:
            return
        for neighbor in self._visible[max(0, index - 1):index + 2]:
            if neighbor.path not in self._preview_cache and (neighbor.path, False) not in self._preview_errors:
                self._request_preview(neighbor.path)
                return

    def _wants_detail(self):
        return (getattr(self, "_displayed_path", "") == self.current_path
                and (self.full_detail.isChecked()
                     or self.focus_candidate.isChecked() and self.active_candidate >= 0
                     or self.canvas.zoom * self.canvas.devicePixelRatioF() >= .85))

    def _request_detail(self, *_):
        cached = self._preview_cache.get(self.current_path)
        if not self._wants_detail() or cached is None:
            return
        if cached.full and not self._displayed_full:
            self._display_preview(self.current_path, cached)
        elif not cached.full:
            self._request_preview(self.current_path, full=True)

    def _display_preview(self, path, data):
        previous = getattr(self, "_displayed_path", "")
        self._displayed_path = path
        self._displayed_full = data.full
        self.canvas.set_image(data.image, preserve_view=bool(previous), native_size=(data.width, data.height))
        self.surface.setCurrentWidget(self.canvas)
        self._update_guides()
        if path != previous and self.focus_candidate.isChecked():
            self._focus_track()
        self.window_api.set_image_info(self, data.width, data.height, data.depth)
        self._refresh_controls()

    def _show_preview_error(self, path):
        self.empty_title.setText("无法预览这张照片")
        self.empty_hint.setText(Path(path).name)
        self.empty_hint.show()
        self.import_button.hide()
        self.import_files.hide()
        self.clear_filters.hide()
        self.retry_empty.show()
        self.surface.setCurrentWidget(self.empty)

    def _preview_option_changed(self, *_):
        self._update_guides()
        self._request_detail()
        self.window_api.remember_view()

    def _retry_preview(self):
        path = self.current_path
        if not path or any(pending_path == path for pending_path, _ in self._preview_pending):
            return
        self._preview_errors.difference_update({(path, False), (path, True)})
        cached = self._preview_cache.get(path)
        if cached and not cached.full:
            self._request_preview(path, full=True)
        else:
            self._preview_cache.pop(path, None)
            self.select_photo(path)

    def _update_guides(self):
        item = self.by_path.get(self.current_path)
        cached = self._preview_cache.get(self.current_path)
        if (not self.show_markers.isChecked() or item is None or cached is None
                or getattr(self, "_displayed_path", "") != self.current_path):
            self.canvas.set_candidates([])
            self.canvas.set_highres_boxes(())
            return
        review = self._current_highres_result()
        normalized = (row["box_xyxy"] for row in review["unmatched_boxes"]) if review else ()
        self.canvas.set_highres_boxes(tuple(tuple(number * size for number, size in
                                                zip(bounds, (cached.width, cached.height) * 2))
                                            for bounds in normalized))
        scale_x = (cached.width - 1) / max(1, item.analysis_width - 1)
        scale_y = (cached.height - 1) / max(1, item.analysis_height - 1)
        guides = [{"points": [(point[0] * scale_x, point[1] * scale_y)
                              for point in (track.start, track.end)],
                   "state": {"meteor": "keep", "not_meteor": "rejected"}.get(track.label, "review")}
                  for track in item.candidates]
        self.canvas.set_candidates(guides, active=self.active_candidate)

    @staticmethod
    def _aircraft(item):
        return "飞机/卫星" in item.note or any(
            not track.label and (track.model_label == "PLANE/SATELLITE" or
                                 track.temporal_status in {"possible_motion", "continuous_motion"})
            for track in item.candidates)

    def _keep(self, item):
        return keeps_photo(item, self.decisions, self.cutoff)

    def _review(self, item):
        if self.decision_sources.get(item.path) == "manual":
            return False
        if any(not track.label for track in item.candidates):
            return True
        return item.path not in self.decisions and ("复核" in item.note or "失败" in item.note)

    def _state(self, item):
        if item.path == self.clean_base:
            return "selected"
        if item.path in self.decisions:
            return "keep" if self._keep(item) else "reject"
        if self._review(item):
            return "review"
        return ("neutral" if not self.analyzed and item.path not in self._stages
                else "keep" if self._keep(item) else "reject")

    def _filters_changed(self, *_):
        self.quick_filter.setCurrentIndex(max(0, self.filters.checkedId()))
        self._refresh()
        self.window_api.remember_view()

    def _quick_filter_changed(self, index):
        if self.filters.checkedId() != index:
            self.filters.button(index).setChecked(True)
            self._filters_changed()

    def _clear_filters(self):
        self.filters.button(0).setChecked(True)
        for control, method, value in (
                (self.search, self.search.setText, ""), (self.status_filter, self.status_filter.setCurrentIndex, 0),
                (self.tag_filter, self.tag_filter.setCurrentIndex, 0), (self.unconfirmed, self.unconfirmed.setChecked, False),
                (self.minimum_score, self.minimum_score.setValue, 0), (self.maximum_score, self.maximum_score.setValue, 100)):
            control.blockSignals(True)
            method(value)
            control.blockSignals(False)
        self._filters_changed()

    def _matches_filters(self, item, status, tag, bounds):
        if status and self._decision_text(item).split(" · ", 1)[0] != STATUSES[status]:
            return False
        if not bounds[0] <= item.score <= bounds[1]:
            return False
        unconfirmed = [track for track in item.candidates if not track.label]
        if self.unconfirmed.isChecked() and not unconfirmed:
            return False
        if tag == 0:
            return True
        return {
            1: lambda: bool(item.candidates),
            2: lambda: not item.candidates,
            3: lambda: bool(unconfirmed),
            4: lambda: any(track.score >= self.cutoff for track in unconfirmed),
            5: lambda: any(track.temporal_status == "weak_review" for track in unconfirmed),
            6: lambda: any(track.label == "meteor" for track in item.candidates),
            7: lambda: any(track.label == "not_meteor" for track in item.candidates),
            8: lambda: ("复核" in item.note or "失败" in item.note
                        or any(track.model_label == "PLANE/SATELLITE" for track in unconfirmed)),
            9: lambda: self._aircraft(item) or any(track.temporal_status in {"possible_motion", "continuous_motion"}
                                                for track in item.candidates),
        }[tag]()

    def _sort_changed(self, index):
        self._sort_column, self._sort_descending = ((-1, False), (0, False), (2, True))[index]
        self._filters_changed()

    def _sort_header(self, index):
        self._sort_descending = not self._sort_descending if self._sort_column == index else index >= 2
        self._sort_column = index
        self._filters_changed()

    def _photo_sort_menu(self, position):
        header = self.photo_table.header()
        menu = QMenu(header)
        for column, caption in enumerate(("按文件名排序", "按照片状态排序", "按候选分数排序", "按候选数量排序")):
            menu.addAction(caption, lambda checked=False, column=column: self._sort_header(column))
        menu.exec(header.mapToGlobal(position))

    def _choose_table_row(self, item, _previous):
        if item:
            self.select_photo(item.data(0, Qt.ItemDataRole.UserRole), selection_source="table")

    def _table_selection_changed(self):
        if self.photo_table.hasFocus():
            self._selection_source = "table"

    def _table_selected_paths(self):
        return tuple(row.data(0, Qt.ItemDataRole.UserRole) for row in self.photo_table.selectedItems())

    def _selected_paths(self):
        selected = (self.window_api.filmstrip.selected_paths() if self._selection_source == "filmstrip"
                    else self._table_selected_paths())
        return tuple(path for path in selected if path in self.by_path) or (
            (self.current_path,) if self.current_path in self.by_path else ())

    def _refresh_photo_table(self):
        rows = tuple((item.path, self._decision_text(item), item.score, len(item.candidates), self._state(item))
                     for item in self._visible)
        table = self.photo_table
        selected = set(self._table_selected_paths()) if self._selection_source == "table" else set()
        table.blockSignals(True)
        if rows != self._photo_table_data:
            table.clear()
            self._photo_rows.clear()
            for path, status, score, count, state in rows:
                row = QTreeWidgetItem((Path(path).stem, status.split(" · ", 1)[0], str(score), str(count)))
                row.setData(0, Qt.ItemDataRole.UserRole, path)
                row.setToolTip(0, f"{path}\n{status} · {score} 分 · {count} 条候选")
                row.setToolTip(1, status)
                color = QColor(STATE_COLORS[state])
                row.setForeground(0, color)
                row.setForeground(1, color)
                table.addTopLevelItem(row)
                self._photo_rows[path] = row
                row.setSelected(path in selected)
            self._photo_table_data = rows
        header = table.header()
        header.setSortIndicatorShown(self._sort_column >= 0)
        if self._sort_column >= 0:
            order = Qt.SortOrder.DescendingOrder if self._sort_descending else Qt.SortOrder.AscendingOrder
            header.setSortIndicator(self._sort_column, order)
        row = self._photo_rows.get(self.current_path)
        if not selected or self._selection_source != "table":
            if table.currentItem() is not row or len(table.selectedItems()) != bool(row):
                table.setCurrentItem(row, 0, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        elif table.currentItem() is not row:
            table.setCurrentItem(row, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        table.blockSignals(False)

    def _materialize(self, path):
        stages = self._stages.get(path)
        raw = json.loads(stages[max(stages)]) if stages else self._settled[path]
        review = self._reviews.get(path, PhotoReview())
        item, identities = apply_review(raw, review)
        self.by_path[path] = item
        self._track_ids[path] = identities
        if review.decision:
            self.decisions[path] = review.decision
            self.decision_sources[path] = "manual"
        else:
            self.decisions.pop(path, None)
            self.decision_sources.pop(path, None)
            sync_photo_decision_from_candidates(item, self.decisions, self.decision_sources)

    def _refresh(self, *, keep_current=False, preserve_scroll=False):
        self.results = [self.by_path[path] for path in self._order]
        filter_id = self.filters.checkedId()
        query = self.search.text().strip().casefold()
        predicates = [lambda item: True, self._review, self._keep,
                      lambda item: (self.analyzed or item.path in self._stages or item.path in self.decisions)
                      and not self._keep(item),
                      self._aircraft]
        self._kept = [item for item in self.results if self._keep(item)]
        low, high = sorted((self.minimum_score.value(), self.maximum_score.value()))
        status, tag = self.status_filter.currentIndex(), self.tag_filter.currentIndex()
        self._visible = [item for item in self.results
                         if predicates[max(0, filter_id)](item) and query in Path(item.path).name.casefold()
                         and self._matches_filters(item, status, tag, (low, high))]
        self._filtered_count = len(self._visible)
        if keep_current and self.current_path in self.by_path and all(
                item.path != self.current_path for item in self._visible):
            pinned_index = next(index for index, item in enumerate(self.results) if item.path == self.current_path)
            present = {item.path for item in self._visible}
            insert_at = sum(item.path in present for item in self.results[:pinned_index])
            self._visible.insert(insert_at, self.by_path[self.current_path])
        keys = (lambda item: Path(item.path).name.casefold(), self._decision_text,
                lambda item: item.score, lambda item: len(item.candidates))
        if self._sort_column >= 0:
            self._visible.sort(key=keys[self._sort_column], reverse=self._sort_descending)
        paths = {item.path for item in self._visible}
        target = self.current_path if self.current_path in paths else self._visible[0].path if self._visible else ""
        if keep_current and self.current_path in self.by_path:
            target = self.current_path
        if target != self.current_path or not target:
            self.select_photo(target)
        else:
            self._update_details()
            self.refresh_filmstrip(preserve_scroll=preserve_scroll)
        self._refresh_photo_table()
        self._refresh_controls()

    def select_photo(self, path, *, selection_source=""):
        if isinstance(path, int):
            if not 0 <= path < len(self._visible):
                return
            path = self._visible[path].path
        if path and path not in self.by_path:
            return
        changed = path != self.current_path
        self._selection_source = selection_source
        self.current_path = path
        if changed:
            self.active_candidate = 0
            self._selection_geometry = self._selection_identity = None
            self._stop_manual()
        cached = self._preview_cache.get(path)
        if cached:
            self._preview_cache.move_to_end(path)
            if changed or self.surface.currentWidget() is not self.canvas:
                self._display_preview(path, cached)
            self._request_detail()
        else:
            self.window_api.set_image_info(self, 0, 0, None)
            self.surface.setCurrentWidget(self.empty)
            no_matches = bool(self.results and not path)
            self.empty_title.setText("正在打开照片…" if path else "没有符合筛选条件的照片" if no_matches else "筛选连续照片")
            self.empty_hint.setText(Path(path).name if path else "也可拖入文件夹或多张照片")
            self.empty_hint.setVisible(not no_matches)
            self.import_button.setVisible(not path and not no_matches)
            self.import_files.setVisible(not path and not no_matches)
            self.clear_filters.setVisible(no_matches)
            self.retry_empty.hide()
            if (path, False) in self._preview_errors:
                self._show_preview_error(path)
        self._schedule_preview()
        self._update_details()
        self.refresh_filmstrip()
        self._refresh_photo_table()
        if changed:
            if path and not self.analysis_running:
                self.window_api.show_status(f"{Path(path).name} · {self._decision_text(self.by_path[path])}")
            self.window_api.remember_view()

    def refresh_filmstrip(self, *, preserve_scroll=False):
        items = [{"path": item.path, "state": self._state(item), "proxy": self.proxies.get(item.path),
                  "screening_proxy_cache": self._proxy_cache,
                  "badge": "底图" if item.path == self.clean_base else str(item.score) if item.candidates else "",
                  "tooltip": f"{Path(item.path).name} · {self._decision_text(item)}"}
                 for item in self._visible]
        self.window_api.set_filmstrip(self, items, self.current_path, preserve_scroll=preserve_scroll)

    def _decision_text(self, item):
        if item.path == self.clean_base:
            return "底图"
        if not self.analyzed and item.path not in self.decisions and item.path not in self._stages:
            return "尚未分析"
        decision = decision_label(item, self.decisions, self.decision_sources, self.cutoff)
        phase = max(self._stages.get(item.path, {}), default=0)
        return f"{decision} · {STAGE_LABELS[phase]}" if phase else decision

    def _load_photo_review_model(self):
        from photo_personal_review import load_photo_review_ranker

        filename, _ = QFileDialog.getOpenFileName(self, "加载照片个人模型", self.folder, "个人模型 (*.json)")
        if not filename:
            return
        try:
            ranker = load_photo_review_ranker(Path(filename))
        except (OSError, ValueError) as exc:
            self.window_api.show_status(f"无法加载个人模型。{exc}")
            return
        self._photo_review_ranker = ranker
        self.personal_review.setEnabled(True)
        self.personal_review.setChecked(True)
        self._update_details()
        self.window_api.show_status(f"已加载个人模型 {ranker.name}")

    def _start_temporal_review(self):
        if (not self.analyzed or len(self._order)<3 or self.analysis_running or self._busy_import
                or self._handoff_running or self._temporal_token is not None or self._highres_token is not None):
            return
        if not Path(self._temporal_model_path).is_file():
            path, _ = QFileDialog.getOpenFileName(
                self,"选择照片时序复核模型",self._temporal_model_path,"时序模型 (*.onnx)")
            if not path:
                return
            self._temporal_model_path = path
        if not self._temporal_output:
            output = QFileDialog.getExistingDirectory(self,"选择独立时序复核结果目录")
            if not output:
                return
            self._temporal_output = output

        from meteor_cli_photo_flight import add_track_reports
        from meteor_cli_temporal_review import review

        snapshot=[]
        for path in self._order:
            item=self.by_path.get(path)
            if item is None:
                continue
            tracks=[{"start":list(c.start),"end":list(c.end),"score":c.score,
                     "detection_score":getattr(c,"detection_score",None),
                     "temporal_status":getattr(c,"temporal_status",None),
                     "model_label":c.model_label,"label":c.label} for c in item.candidates]
            snapshot.append({"path":str(path),"analysis_width":item.analysis_width,
                             "analysis_height":item.analysis_height,"sequence_index":len(snapshot),
                             "candidates":tracks})
        generation=self._generation
        token=CancellationToken("photo-temporal",generation)
        self._temporal_token=token
        self._refresh_controls()
        self.window_api.show_progress("正在核对连续原片",0,len(snapshot),module=self,phase="时序复核",
                                      cancel=self._cancel_temporal_review)
        output=Path(self._temporal_output)
        cache_path=os.environ.get("METEOR_TEMPORAL_CACHE") or str(output/"像素缓存")
        payload={"model_path":self._temporal_model_path,"output_dir":str(output),
                 "cache_dir":cache_path,"checkpoint_dir":str(Path(cache_path)/"复核断点"),
                 "workers":3,"use_gpu":True,"preview_limit":-1}

        def run():
            result=review(payload,archive_snapshot=snapshot,stopped=lambda:token.cancelled,
                          on_photo=lambda count,total,row:self._signals.progress.emit(
                              ("temporal_progress",generation,token,count,total,Path(row["path"]).name)))
            if token.cancelled:
                return result
            self._signals.progress.emit(("temporal_progress",generation,token,len(snapshot),len(snapshot),
                                         "整理前后对照与轨迹形态"))
            return add_track_reports(result,cache_path,stopped=lambda:token.cancelled)

        self._analysis_workers.start(Job(("temporal",generation,token),run,self._signals))

    def _cancel_temporal_review(self):
        if self._temporal_token is not None:
            self._temporal_token.cancel()
            self._temporal_token=None
            self.window_api.finish_progress("已取消时序复核",module=self,phase="时序复核")
            self._refresh_controls()

    def _choose_highres_model(self):
        selected, _ = QFileDialog.getOpenFileName(self, "选择高分辨率流星补查模型",
                                                    self._highres_model_path, "高分模型 (*.onnx)")
        if selected:
            self._highres_model_path = selected
            self.highres_model.setToolTip(Path(selected).name)
        return bool(selected)

    def _current_highres_result(self):
        report = self._highres_result
        return report if report and report["path"] == self.current_path else None

    def _start_highres_review(self):
        item = self.by_path.get(self.current_path)
        if item is None or self.analysis_running or self._busy_import or self._handoff_running or self._highres_token:
            return
        if not Path(self._highres_model_path).is_file() and not self._choose_highres_model():
            return

        from hires_meteor_detector import HighResolutionDetector, review_full_photo

        path = item.path
        record = deepcopy(item)
        model_path = Path(self._highres_model_path)
        use_gpu = self.highres_gpu.isChecked()
        generation = self._generation
        token = CancellationToken("highres", generation)
        self._highres_token = token
        self._refresh_controls()
        self.window_api.show_progress("正在读原片", 0, 1, module=self, phase="原片补查",
                                      cancel=self._cancel_highres_review)

        def run():
            model = HighResolutionDetector(model_path, gpu=use_gpu)

            def progress(count, total, backend):
                self._signals.progress.emit(("highres_progress", generation, token, count, total, backend))

            report, _ = review_full_photo(model, Path(path), record, progress=progress,
                                          stopped=lambda: token.cancelled)
            report["path"] = path
            report["model"] = model_path.name
            return report

        self._workers.start(Job(("highres", generation, token, path), run, self._signals))

    def _cancel_highres_review(self):
        if self._highres_token is not None:
            self._highres_token.cancel()
            self._highres_token = None
            self.window_api.finish_progress("已取消原片补查", module=self, phase="原片补查")
            self._refresh_controls()

    def _focus_highres_finding(self):
        report = self._current_highres_result()
        cached = self._preview_cache.get(self.current_path)
        if not report or not report["unmatched_boxes"] or cached is None:
            return
        hits = report["unmatched_boxes"]
        self._highres_finding = (self._highres_finding + 1) % len(hits)
        x0, y0, x1, y1 = hits[self._highres_finding]["box_xyxy"]
        width, height = cached.width, cached.height
        area = self.canvas.viewport_rect()
        zoom = min(.6 * area.width() / max(24., (x1 - x0) * width),
                   .6 * area.height() / max(24., (y1 - y0) * height),
                   3. / self.canvas.devicePixelRatioF())
        self.canvas.center_on(((x0 + x1) * width / 2., (y0 + y1) * height / 2.), zoom=max(.005, zoom))
        self._request_detail()
        self.window_api.show_status(f"补查框 {self._highres_finding + 1}/{len(hits)}", module=self)

    def _update_details(self, *_):
        item = self.by_path.get(self.current_path)
        review = self._current_highres_result()
        hits = review["unmatched_boxes"] if review else ()
        self.highres_next.setVisible(bool(hits))
        self.highres_info.setText(f"{review['model']} · {len(hits)} 处待核对" if review else "")
        model_matches = {row["candidate_index"]: row for row in review["candidates"]} if review else {}
        self.photo_state.setText(f"{Path(item.path).name}\n{self._decision_text(item)}" if item else "尚未选择照片")
        scope = item.note.split("；", 1)[0] if item else ""
        self.analysis_scope.setText(scope)
        self.analysis_scope.setVisible("未限定天空" in scope or "检测有效整图" in scope)
        if item and item.note:
            self.photo_state.setToolTip(item.note)
        else:
            self.photo_state.setToolTip("")
        self.candidate_list.blockSignals(True)
        self.candidate_list.clear()
        self.candidate_list.setToolTip("")
        self._candidate_order = []
        if item:
            ranker = self._photo_review_ranker if self.personal_review.isChecked() else None
            ranked = (ranker.rank(track.features for track in item.candidates) if ranker is not None else
                      [(index, None) for index in range(len(item.candidates))])
            self._candidate_order = [index for index, _score in ranked]
            if ranker is not None and ranked and all(score is None for _, score in ranked):
                self.candidate_list.setToolTip("这些候选未保存个人模型所需的轨迹特征。")
            for index, review_score in ranked:
                track = item.candidates[index]
                label = {"meteor": "已确认", "not_meteor": "已排除"}.get(track.label)
                if track.temporal_status == "human_review_unmatched":
                    label = f"{label}，位置待复核"
                if not label:
                    if track.temporal_status == "weak_review":
                        label = "弱迹待复核"
                    elif track.model_label == "PLANE/SATELLITE":
                        label = "疑似飞机/卫星"
                    else:
                        label = "待复核"
                caption = f"轨迹 {index + 1}  ·  {label}  ·  {track.score}"
                detail = f"{label} · 候选分数 {track.score}"
                if review_score is not None:
                    caption += f"  ·  个人 {review_score:.0f}"
                    detail += f" · 个人复核分 {review_score:.1f}"
                model_match = model_matches.get(index)
                if (model_match and model_match["vision_match"] and tuple(model_match["start"]) == tuple(track.start)
                        and tuple(model_match["end"]) == tuple(track.end)):
                    support = model_match["vision_match"]["support"]
                    caption += f" · 高分 {100. * support:.0f}"
                    detail += f" · 原片复核分 {100. * support:.1f}"
                row = QListWidgetItem(caption)
                row.setToolTip(detail)
                row.setData(Qt.ItemDataRole.UserRole, index)
                if track.label:
                    row.setForeground(QColor(STATE_COLORS["keep" if track.label == "meteor" else "reject"]))
                self.candidate_list.addItem(row)
        active = self._review_row(item)
        self._select_candidate_index(active)
        self.candidate_list.blockSignals(False)
        self._set_candidate(active, remember=(
            self._selection_identity is None and self._selection_geometry is None))
        self._refresh_controls()

    def _review_row(self, item):
        if not item or not item.candidates:
            return -1
        identities = self._track_ids[item.path]
        if self._selection_identity in identities and self._selection_identity is not None:
            return identities.index(self._selection_identity)
        if self._selection_geometry is not None:
            rows = [index for index, candidate in enumerate(item.candidates) if
                    self._selection_geometry.matches(TrackGeometry.from_candidate(
                        candidate, item.analysis_width, item.analysis_height))]
            return rows[0] if len(rows) == 1 else -1
        return next((index for index in self._candidate_order if not item.candidates[index].label), 0)

    def _set_candidate_row(self, row):
        index = self._candidate_order[row] if 0 <= row < len(self._candidate_order) else -1
        self._set_candidate(index)

    def _select_candidate_index(self, index):
        row = self._candidate_order.index(index) if index in self._candidate_order else -1
        self.candidate_list.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _selected_candidate_indices(self):
        return sorted(row.data(Qt.ItemDataRole.UserRole) for row in self.candidate_list.selectedItems())

    def _set_candidate(self, row, *, remember=True):
        changed = row != self.active_candidate
        self.active_candidate = row
        item = self.by_path.get(self.current_path)
        if remember and item and 0 <= row < len(item.candidates):
            self._selection_identity = self._track_ids[item.path][row]
            self._selection_geometry = TrackGeometry.from_candidate(item.candidates[row], item.analysis_width,
                                                                    item.analysis_height)
        self._update_track_actions()
        self._update_guides()
        if changed and self.focus_candidate.isChecked():
            self._focus_track()

    def _focus_from_double_click(self, _item):
        if self.focus_candidate.isChecked():
            self._focus_track()
        else:
            self.focus_candidate.setChecked(True)

    def _focus_toggled(self, enabled):
        if enabled:
            self._focus_track()
        else:
            self.canvas.fit()
        self.window_api.changed()

    def _focus_track(self):
        item = self.by_path.get(self.current_path)
        cached = self._preview_cache.get(self.current_path)
        if item is None or cached is None or self._displayed_path != item.path:
            return
        if not 0 <= self.active_candidate < len(item.candidates):
            self.canvas.fit()
            return
        track = item.candidates[self.active_candidate]
        scale_x = (cached.width - 1) / max(1, item.analysis_width - 1)
        scale_y = (cached.height - 1) / max(1, item.analysis_height - 1)
        start = track.start[0] * scale_x, track.start[1] * scale_y
        end = track.end[0] * scale_x, track.end[1] * scale_y
        area = self.canvas.viewport_rect()
        zoom = min(area.width() * .72 / max(24, abs(end[0] - start[0])),
                   area.height() * .72 / max(24, abs(end[1] - start[1])),
                   3 / self.canvas.devicePixelRatioF())
        center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        self.canvas.center_on(center, zoom=max(.005, zoom))
        self._request_detail()

    def _update_track_actions(self):
        has_selection = bool(self.candidate_list.selectedItems())
        has_candidates = self.candidate_list.count() > 0
        for button in self.candidate_actions:
            button.setEnabled(has_selection)
        self.select_all_tracks.setEnabled(has_candidates)
        self.remove_tracks.setEnabled(has_selection)
        self.remove_all_tracks.setEnabled(has_candidates)

    def _refresh_controls(self):
        selected = self.current_path in self.by_path
        busy = self.analysis_running or self._busy_import or self._handoff_running
        highres_running = self._highres_token is not None
        temporal_running = self._temporal_token is not None
        self.directml.setEnabled(not busy and not highres_running and not temporal_running)
        self.highres_scan.setEnabled(selected and not busy and not highres_running and not temporal_running)
        self.temporal_button.setVisible(self.analyzed or temporal_running)
        self.temporal_button.setEnabled(self.analyzed and len(self.results)>=3 and
                                        not (busy or highres_running or temporal_running))
        self.highres_model.setEnabled(not highres_running)
        self.highres_gpu.setEnabled(not highres_running)
        stopping = bool(self.analysis_token and self.analysis_token.cancelled)
        self.counts.setText(f"显示 {self._filtered_count} / {len(self.results)} 张")
        self.folder_label.setVisible(bool(self.folder) and self.height() >= 340)
        caption = ("已选照片文件" if self._selected_files else
                   f"当前目录：{Path(self.folder).name}") if self.folder else ""
        self.folder_label.setText(self.folder_label.fontMetrics().elidedText(
            caption, Qt.TextElideMode.ElideRight, 196))
        self.folder_label.setToolTip(self.folder)
        self.change_folder.setVisible(bool(self.folder))
        self.change_files.setVisible(bool(self.folder))
        for button in (self.change_folder, self.change_files, self.import_button, self.import_files):
            button.setEnabled(not self._busy_import and not self._handoff_running)
        self.start_button.setVisible(not self.analysis_running)
        self.start_button.setEnabled(not busy and not highres_running and not temporal_running and len(self.results) >= 3)
        self.start_button.setText("继续分析" if self._paused else "重新分析" if self.analyzed else "开始分析")
        primary_analysis = not self.analyzed or self._paused
        if self.start_button.property("primary") != primary_analysis:
            self.start_button.setProperty("primary", primary_analysis)
            self.start_button.style().unpolish(self.start_button)
            self.start_button.style().polish(self.start_button)
        self.start_button.setToolTip("至少需要导入 3 张连续照片。" if len(self.results) < 3 else "分析整组照片。")
        self.analysis_mode.setEnabled(not busy and not self._paused)
        self.pause_button.setVisible(self.analysis_running)
        self.pause_button.setEnabled(self.analysis_running and not stopping)
        self.cancel_button.setVisible(self.analysis_running or self._paused)
        self.cancel_button.setEnabled(not stopping)
        self.progress.setVisible(self.analysis_running or self._paused)
        self.progress_label.setVisible(bool(self.progress_label.text()) and bool(self.folder))
        for button in self.photo_actions:
            button.setEnabled(selected)
        photo_workflow = getattr(self.window_api, "photo_workflow", None) is not None
        self.mark_base.setVisible(not photo_workflow)
        self.mark_base.setEnabled(selected and not self._handoff_running)
        self.mark_base.setText("取消干净底图" if selected and self.current_path == self.clean_base else "设为合成干净底图")
        self.manual_button.setEnabled(selected and self.current_path in self._preview_cache)
        self.sensitivity.setEnabled(self.analyzed or bool(self._stages))
        self.sensitivity.refresh_readout()
        waiting = self.analysis_running or self._paused
        count = sum(item.path != self.clean_base for item in self._kept)
        reason = ("分析结束后可带入或导出" if waiting else
                  f"将带入 {count} 张保留原片及干净底图" if count and self.clean_base else
                  f"将带入全部 {count} 张保留原片" if count else "先保留流星照片")
        if photo_workflow:
            reason = f"已保留 {len(self._kept)} 张流星照片" if self._kept else "先保留流星照片"
        self.kept_label.setText(reason)
        self.kept_label.setToolTip(reason)
        for button in (self.handoff_button, self.align_button):
            button.setVisible(not photo_workflow)
            button.setEnabled(bool(count) and not busy and not self._paused)
            button.setToolTip(reason)
        self.export_button.setEnabled(self.can_export() and not self._handoff_running)
        self.export_button.setToolTip(f"复制全部 {len(self._kept)} 张保留原片")
        self.window_api.update_export_action()

    def _record_review(self, path, after, caption="补画流星轨迹"):
        self._record_reviews({path: after}, caption)

    def _record_reviews(self, reviews, caption="修改照片判断"):
        before = {path: self._reviews.get(path, PhotoReview()) for path in reviews}
        if before == reviews:
            return False
        self._history.append((before, reviews))
        self._redo.clear()
        self._restore_reviews(reviews)
        record = getattr(self.window_api, "record_history", None)
        if record:
            record(self, caption, before, reviews, self._restore_reviews)
        return True

    def _restore_reviews(self, reviews):
        if getattr(self.window_api, "_history_replaying", False):
            self._handoff_token = None
            self._handoff_running = False
        for path, review in reviews.items():
            if path not in self.by_path:
                continue
            if review == PhotoReview():
                self._reviews.pop(path, None)
            else:
                self._reviews[path] = review
            self._materialize(path)
        self._refresh(keep_current=True, preserve_scroll=True)
        self.window_api.changed()

    def can_undo(self):
        return bool(self._history)

    def can_redo(self):
        return bool(self._redo)

    def undo(self):
        if self._history:
            change = self._history.pop()
            self._redo.append(change)
            self._restore_reviews(change[0])
            self.window_api.show_status("已撤销照片或轨迹判断")

    def redo(self):
        if self._redo:
            change = self._redo.pop()
            self._history.append(change)
            self._restore_reviews(change[1])
            self.window_api.show_status("已重做照片或轨迹判断")

    def _decide(self, decision, *, paths=None, path=None, advance=True):
        paths = paths if paths is not None else (path,) if path is not None else self._selected_paths()
        if not paths:
            return
        caption = {"accept": "保留照片", "reject": "排除照片", "": "恢复自动判断"}[decision]
        if len(paths) > 1:
            caption = f"批量{caption} · {len(paths)} 张"
        self._record_reviews({path: replace(self._reviews.get(path, PhotoReview()), decision=decision)
                              for path in paths}, caption)
        if len(paths) > 1:
            caption = {"accept": "保留", "reject": "排除", "": "恢复自动判断"}[decision]
            self.window_api.show_status(f"已批量{caption} {len(paths)} 张照片")
            return
        path = paths[0]
        self.window_api.show_status(f"{Path(path).name} · {self._decision_text(self.by_path[path])}")
        if advance and decision and path == self.current_path and self.auto_next.isChecked():
            self.next_review()

    def _label_candidate(self, label):
        item = self.by_path.get(self.current_path)
        indices = self._selected_candidate_indices()
        if item is None or not indices:
            return
        pending = any(not item.candidates[index].label for index in indices)
        self._change_candidates(item, indices, label=label)
        caption = {"meteor": "已确认流星", "not_meteor": "已排除轨迹", "": "已清除轨迹判断"}[label]
        self.window_api.show_status(f"{caption} · {len(indices)} 条")
        updated = self.by_path[item.path]
        if (label and pending and self.auto_next.isChecked()
                and not any(not track.label for track in updated.candidates) and not self._review(updated)):
            self.next_review()

    def _remove_candidates(self, _checked=False, *, all_tracks=False):
        item = self.by_path.get(self.current_path)
        if item is None:
            return
        indices = list(range(len(item.candidates))) if all_tracks else self._selected_candidate_indices()
        if indices:
            self._change_candidates(item, indices, remove=True)
            self.window_api.show_status(f"已清除 {len(indices)} 条候选 · {Path(item.path).name}")

    def _change_candidates(self, item, indices, *, label="", remove=False):
        review = self._reviews.get(item.path, PhotoReview())
        records = {entry.identity: entry for entry in review.tracks}
        for index in indices:
            identity = self._track_ids[item.path][index]
            track = item.candidates[index]
            existing = records.pop(identity, None)
            if remove or label or track.manual:
                record = existing or TrackDecision.create(track, item.analysis_width, item.analysis_height)
                records[record.identity] = replace(record, label=label, removed=remove)
                if index == self.active_candidate and not remove:
                    self._selection_identity = record.identity
            if label == "not_meteor" and track.label != label:
                self._record_diagnostic(item, index, "false_positive_candidate", label)
        if remove:
            self._selection_geometry = self._selection_identity = None
        caption = ("清除候选轨迹" if remove else {"meteor": "确认流星轨迹", "not_meteor": "排除候选轨迹",
                                                  "": "清除轨迹判断"}[label])
        self._record_review(item.path, replace(review, tracks=tuple(records.values())), caption)

    def _record_diagnostic(self, item, index, error_type, label):
        event = {"recorded_at": datetime.now().isoformat(timespec="seconds"), "error_type": error_type,
                 "source_path": item.path, "source_files_are_read_only_references": True,
                 "algorithm_version": SCREENING_ALGORITHM_VERSION, "analysis_mode": self.analysis_mode.currentText(),
                 "sensitivity": self.sensitivity.value(), "score_cutoff": self.cutoff,
                 "result_snapshot": {"score": item.score, "note": item.note},
                 "reviewed_candidate": {**asdict(item.candidates[index]), "candidate_index": index, "user_label": label},
                 "all_candidates": [asdict(candidate) for candidate in item.candidates]}
        try:
            save_screening_diagnostic_event(event, self._diagnostic_path())
        except OSError as error:
            self.window_api.show_error("无法保存误判记录", str(error), module=self)

    def _open_diagnostic_folder(self):
        path = self._diagnostic_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            show_folder(path.parent)
        except OSError as error:
            self.window_api.show_error("无法打开误判记录", str(error), module=self)

    def _diagnostic_path(self):
        return self.window_api.autosave_path.parent / "误判记录" / screening_diagnostics_file_path().name

    def _toggle_manual(self):
        if not self.manual_button.isChecked():
            self._stop_manual()
            return
        self._labeling = True
        self._start_point = None
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.window_api.show_status("在照片上点击轨迹起点，再点击终点")

    def _stop_manual(self):
        self._labeling = False
        self._start_point = None
        self.canvas.set_manual_start(None)
        self.manual_button.setChecked(False)
        self.canvas.unsetCursor()

    def _cancel_manual_start(self):
        self._start_point = None
        self.canvas.set_manual_start(None)
        self.window_api.show_status("已取消起点，请重新点击起点")

    def _canvas_clicked(self, point: QPointF):
        item = self.by_path.get(self.current_path)
        cached = self._preview_cache.get(self.current_path)
        if item is None or cached is None:
            return
        if not (0 <= point.x() < cached.width and 0 <= point.y() < cached.height):
            return
        if not self._labeling:
            if self.show_markers.isChecked():
                self._pick_guide(point, item, cached)
            return
        if self._start_point is None:
            self._start_point = point
            self.canvas.set_manual_start(point)
            self.window_api.show_status("点击这条轨迹的终点")
            return
        start = (round(self._start_point.x()), round(self._start_point.y()))
        end = (round(point.x()), round(point.y()))
        if start == end:
            self.window_api.show_status("两个点距离太近，请重新点击终点")
            return
        record = TrackDecision.create(ScreeningCandidate(start, end, 100, label="meteor", manual=True),
                                      cached.width, cached.height)
        self._selection_identity = record.identity
        self._selection_geometry = record.geometry
        self._stop_manual()
        review = self._reviews.get(item.path, PhotoReview())
        self._record_review(item.path, replace(review, tracks=review.tracks + (record,)))
        updated = self.by_path[item.path]
        index = self._track_ids[item.path].index(record.identity)
        self._record_diagnostic(updated, index, "false_negative_manual_mark", "meteor")
        self.window_api.show_status("已补标流星轨迹")

    def _pick_guide(self, point, item, preview):
        scale_x = (preview.width - 1) / max(1, item.analysis_width - 1)
        scale_y = (preview.height - 1) / max(1, item.analysis_height - 1)
        nearest = None
        threshold = 8 / max(.001, self.canvas.zoom)
        for index, track in enumerate(item.candidates):
            x, y = track.start[0] * scale_x, track.start[1] * scale_y
            dx, dy = track.end[0] * scale_x - x, track.end[1] * scale_y - y
            squared_length = dx * dx + dy * dy
            if not squared_length:
                continue
            offset = ((point.x() - x) * dx + (point.y() - y) * dy) / squared_length
            offset = max(0, min(1, offset))
            distance = hypot(point.x() - x - offset * dx, point.y() - y - offset * dy)
            if distance < threshold:
                threshold, nearest = distance, index
        if nearest is not None:
            self._select_candidate_index(nearest)

    def _table_menu(self, position):
        row = self.photo_table.itemAt(position)
        if row is not None:
            self._photo_menu(row.data(0, Qt.ItemDataRole.UserRole), self._table_selected_paths(),
                             self.photo_table.viewport().mapToGlobal(position))

    def filmstrip_menu(self, path, global_pos):
        self._photo_menu(path, self.window_api.filmstrip.selected_paths(), global_pos, annotations=True)

    def _photo_menu(self, path, selected, global_pos, *, annotations=False):
        if path not in self.by_path:
            return
        paths = selected if path in selected else (path,)
        multi = len(paths) > 1
        busy = self.analysis_running or self._paused or self._busy_import or self._handoff_running
        menu = QMenu(self)
        for text, decision in ((("保留选中照片" if multi else "保留这张照片"), "accept"),
                               (("排除选中照片" if multi else "排除这张照片"), "reject"),
                               ("恢复自动判断", "")):
            action = menu.addAction(text)
            action.triggered.connect(lambda checked=False, label=decision: self._decide(
                label, paths=paths, advance=False))
        menu.addSeparator()
        if getattr(self.window_api, "photo_workflow", None) is None:
            base = menu.addAction("取消干净底图" if path == self.clean_base else "设为合成干净底图")
            base.setEnabled(not multi and not self._handoff_running)
            base.triggered.connect(lambda: self._toggle_clean_base(path))
            if multi:
                stack = menu.addAction("送入「暗房」堆栈降噪 →")
                stack.setEnabled(not busy)
                stack.triggered.connect(lambda: self._handoff_stack(paths))
        remove = menu.addAction("从列表移除选中照片")
        remove.setEnabled(not busy)
        remove.triggered.connect(lambda: self._remove_photos(paths))
        menu.addSeparator()
        reveal = menu.addAction("在文件管理器中显示")
        reveal.triggered.connect(lambda: self._reveal(path))
        if annotations:
            self.window_api.add_filmstrip_annotations(menu, path)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(global_pos)

    def _base_conflict(self, path):
        return (self.decisions.get(path) == "accept"
                or any(track.manual or track.label == "meteor" for track in self.by_path[path].candidates))

    @history_edit(lambda module, before, after: "设为干净底图" if after["clean_base"] else "取消干净底图",
                  scope="clean_base")
    def _toggle_clean_base(self, path):
        if path not in self.by_path or self._handoff_running:
            return
        if path == self.clean_base:
            self.clean_base = ""
            message = "已取消干净底图"
        elif self._base_conflict(path):
            self.window_api.show_status("这张照片已保留或含确认流星，请选择一张干净底图")
            return
        else:
            if self._keep(self.by_path[path]):
                message = f"已设为底图 · {Path(path).name} · 自动保留的原片将仅用作底图"
            else:
                message = f"已设为干净底图 · {Path(path).name}"
            self.clean_base = path
        self._refresh(keep_current=True, preserve_scroll=True)
        self.window_api.show_status(message)
        self.window_api.changed()

    @history_edit("移除列表照片")
    def _remove_photos(self, paths):
        if self.analysis_running or self._paused or self._busy_import or self._handoff_running:
            return
        removed = set(paths).intersection(self.by_path)
        if not removed:
            return
        self._order = [path for path in self._order if path not in removed]
        for path in removed:
            for records in (self._settled, self._stages, self._reviews, self.by_path, self._track_ids,
                            self.proxies, self.decisions, self.decision_sources):
                records.pop(path, None)
        self._dirty_paths.difference_update(removed)
        if self.clean_base in removed:
            self.clean_base = ""
        self._selected_files = True
        self._discard_checkpoint()
        self._refresh(preserve_scroll=True)
        self.window_api.show_status(f"已从列表移除 {len(removed)} 张照片")
        self.window_api.changed()

    def _handoff_stack(self, paths):
        if self.analysis_running or self._paused or self._busy_import or self._handoff_running:
            return
        if (len(paths) < 2 or any(self._base_conflict(path) or any(
                track.label != "not_meteor" for track in self.by_path[path].candidates)
                for path in paths)):
            self.window_api.show_status("请选择至少两张无流星的照片，先复核选中照片的候选轨迹")
            return
        self._handoff_running = True
        self._refresh_controls()

        def prepare():
            items = [path for path in paths if Path(path).is_file()]
            if len(items) != len(paths):
                raise ValueError("部分照片已移除或无法读取，请重新导入")
            return items

        self._handoff_token = object()
        self._workers.start(Job(("handoff", self._generation, "darkroom", self._handoff_token), prepare, self._signals))

    @staticmethod
    def _reveal(path):
        import subprocess
        import sys
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", f"/select,{path}"])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def next_review(self):
        if self._visible:
            position = next((i for i, item in enumerate(self._visible) if item.path == self.current_path), -1)
            order = self._visible[position + 1:] + self._visible[:max(0, position)]
            for item in order:
                if self._review(item):
                    self.select_photo(item.path)
                    return
        self.window_api.show_status("当前筛选没有下一张待复核照片")

    def handle_key(self, event):
        key = event.key()
        if is_delete_key(key):
            key = Qt.Key.Key_Delete
        if key == Qt.Key.Key_Escape and self._labeling:
            if self._start_point is not None:
                self._cancel_manual_start()
            else:
                self._stop_manual()
                self.window_api.show_status("已取消补标")
            return True
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and key == Qt.Key.Key_A:
            if self.candidate_list.hasFocus():
                self.candidate_list.selectAll()
                return True
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        if key == Qt.Key.Key_Delete and (self.photo_table.hasFocus() or
                getattr(getattr(self.window_api, "filmstrip", None), "view", None) is
                self.window().focusWidget() and self._selection_source == "filmstrip"):
            self._remove_photos(self._selected_paths())
            return True
        actions = {Qt.Key.Key_P: lambda: self._decide("accept"),
                   Qt.Key.Key_X: lambda: self._decide("reject"),
                   Qt.Key.Key_U: lambda: self._decide(""),
                   Qt.Key.Key_N: self.next_review,
                   Qt.Key.Key_1: lambda: self._label_candidate("meteor"),
                   Qt.Key.Key_2: lambda: self._label_candidate("not_meteor"),
                   Qt.Key.Key_0: lambda: self._label_candidate(""),
                   Qt.Key.Key_Z: self.focus_candidate.toggle,
                   Qt.Key.Key_F: self._fit_from_key,
                   Qt.Key.Key_Delete: self._remove_candidates}
        if key not in actions:
            return False
        if not event.isAutoRepeat():
            actions[key]()
        return True

    def _fit_from_key(self):
        if self.focus_candidate.isChecked():
            self.focus_candidate.setChecked(False)
        else:
            self.canvas.fit()

    def resizeEvent(self, event):
        window_size = self.window().size()
        window_changed = window_size != getattr(self, "_layout_window_size", None)
        self._layout_window_size = window_size
        compact = event.size().width() < 920
        short = event.size().height() < 340
        self._navigation_title.setVisible(not short)
        self.folder_label.setVisible(bool(self.folder) and not short)
        self.export_button.setVisible(not compact)
        self._inspector_content.setStyleSheet(
            'QToolButton[section="true"] { padding:3px; } QPushButton { min-height:18px; padding:0 4px; }'
            if compact else "")
        inset = 6 if compact else 11
        self._inspector_content.layout().setContentsMargins(inset, 7, inset, 7)
        self.candidate_list.setFixedHeight(64 if event.size().height() < 440 else 105)
        super().resizeEvent(event)
        if window_changed and self.focus_candidate.isChecked():
            QTimer.singleShot(0, self._focus_after_resize)

    def _focus_after_resize(self):
        if self.focus_candidate.isChecked():
            self._focus_track()

    def _preference_changed(self, *_):
        self.window_api.changed()

    def _provider_changed(self, checked):
        settings = getattr(self.window_api, "settings", None)
        if settings is not None:
            settings.setValue("screeningDirectML", checked)
            settings.sync()
        destination = "GPU（DirectML）" if checked else "CPU"
        self.window_api.show_status(f"下次筛片将使用{destination}", module=self)

    def _sensitivity_changed(self, *_):
        self._refresh(keep_current=True, preserve_scroll=True)
        if not self._sensitivity_editing:
            self._end_sensitivity_history()
        self.window_api.changed()

    def _begin_sensitivity_history(self):
        self._sensitivity_editing = True

    def _end_sensitivity_history(self):
        self._sensitivity_editing = False
        before, after = self._history_sensitivity, self.sensitivity.value()
        self._history_sensitivity = after
        record = getattr(self.window_api, "record_history", None)
        if record:
            record(self, f"调整筛选灵敏度（{after}）", before, after, self.sensitivity.setValue)

    def can_workflow_handoff(self, base):
        return self.can_export() and any(item.path != base.get("source_path") for item in self._kept)

    def handoff(self, target="composition", *, workflow_base=None):
        if not self.can_export() or self._handoff_running:
            return
        base = workflow_base.get("source_path") if workflow_base is not None else self.clean_base
        if workflow_base is None and base and self._base_conflict(base):
            self.window_api.show_status("当前底图已保留或含确认流星，请更换或取消干净底图")
            return
        selected = [item for item in self._kept if item.path != base]
        if not selected:
            return
        self._handoff_running = True
        self._refresh_controls()
        self.window_api.show_status(f"正在带入 {len(selected)} 张照片…")
        snapshot = [asdict(item) for item in selected]
        sizes = {path: (preview.width, preview.height) for path, preview in self._preview_cache.items()
                 if preview.depth is not None}

        def prepare():
            from screening_selection import confirmed_track_item

            def dimensions(path):
                return sizes.get(path) or _preview_info(Path(path))[:2]

            items = []
            for record in snapshot:
                path = Path(record["path"])
                width, height = dimensions(str(path))
                tracks = []
                confirmed = confirmed_track_item(path, path.name, record)
                if confirmed:
                    for track in confirmed["tracks"]:
                        start, end = track["start_normalized"], track["end_normalized"]
                        tracks.append([start[0] * (width - 1), start[1] * (height - 1),
                                       end[0] * (width - 1), end[1] * (height - 1)])
                items.append({"path": str(path), "tracks": tracks, "width": width, "height": height})
            if workflow_base is not None:
                return items, workflow_base
            return (items, base, dimensions(base)) if base else (items,)

        self._handoff_token = object()
        self._workers.start(Job(("handoff", self._generation, target, self._handoff_token), prepare, self._signals))

    def can_export(self):
        return bool(self._kept) and not (self.analysis_running or self._paused or self._busy_import)

    def export_snapshot(self):
        from screening_selection import confirmed_track_item

        if not self.can_export():
            raise ValueError("分析完成后才能导出已保留的照片。")
        selected = [(Path(item.path), asdict(item), "accept",
                     self.decision_sources.get(item.path, "automatic")) for item in self._kept]
        tracks = [confirmed_track_item(path, path.name, item) for path, item, *_ in selected]
        return {"selected": selected, "inputs": [item[0] for item in selected],
                "report": {"source_dir": self.folder, "analysis_mode": self.analysis_mode.currentText(),
                           "sensitivity": self.sensitivity.value(), "score_cutoff": self.cutoff,
                           "photo_count": len(self.results), "selected_count": len(selected),
                           "confirmed_meteor_track_count": sum(len(entry["tracks"]) for entry in tracks if entry)}}

    @staticmethod
    def export(snapshot, directory, options, progress=None, cancel_event=None):
        progress = progress or (lambda *_: None)
        return export_selected_originals(directory, snapshot["selected"], snapshot["report"],
                                         algorithm_version=SCREENING_ALGORITHM_VERSION,
                                         progress=lambda percent, text: progress(percent, 100, text),
                                         cancelled=cancel_event.is_set if cancel_event is not None else None)

    def capture_clean_base_history(self):
        return {"clean_base": self.clean_base}

    def restore_clean_base_history(self, state):
        self.clean_base = state["clean_base"]
        self._refresh(keep_current=True, preserve_scroll=True)

    def _project_view_state(self):
        return {"folder": self.folder, "selected_files": self._selected_files,
                "clean_base": self.clean_base, "focus_candidate": self.focus_candidate.isChecked(),
                "analyzed": self.analyzed, "auto_next": self.auto_next.isChecked(),
                "analysis_paused": self._paused, "analysis_mode": self.analysis_mode.currentText(),
                "sensitivity": self.sensitivity.value(), "current_path": self.current_path,
                "active_identity": self._selection_identity,
                "active_geometry": asdict(self._selection_geometry) if self._selection_geometry else None,
                "filter": self.filters.checkedId(),
                "status_filter": self.status_filter.currentIndex(), "tag_filter": self.tag_filter.currentIndex(),
                "only_unconfirmed": self.unconfirmed.isChecked(),
                "minimum_score": self.minimum_score.value(), "maximum_score": self.maximum_score.value(),
                "sort_column": self._sort_column, "sort_descending": self._sort_descending,
                "show_markers": self.show_markers.isChecked(), "full_detail": self.full_detail.isChecked(),
                "search": self.search.text(), "sort": self.sort.currentIndex()}

    def dump_state(self):
        return {**self._project_view_state(), "results": [self._settled[path] for path in self._order],
                "proxies": dict(self.proxies), "reviews": {path: asdict(review) for path, review in self._reviews.items()}}

    @property
    def _settled(self):
        return self._settled_records

    @_settled.setter
    def _settled(self, records):
        self._settled_records = SnapshotDict(records)

    def project_snapshot(self):
        cached = self._project_results
        settled = self._settled.version
        if cached is None or cached[0] is not self._order or cached[1] is not settled:
            results = FrozenList(settled[path] for path in self._order)
            cached = self._project_results = self._order, settled, results, freeze(self.proxies)
        return {**self._project_view_state(), "results": cached[2], "proxies": cached[3],
                "reviews": self._reviews.version}

    def load_state(self, data):
        self._cancel_highres_review()
        self._cancel_temporal_review()
        self._highres_result = None
        if self.analysis_token is not None:
            self.analysis_token.pause_requested = False
            self.analysis_token.cancel()
        self._generation += 1
        self.analysis_token = None
        self.analysis_running = self._busy_import = self._handoff_running = False
        self._handoff_token = None
        self._analysis_clock.stop()
        self._paused = bool(data.get("analysis_paused")) and self.checkpoint_path.is_file()
        self.progress.reset()
        self.progress_label.setText("已暂停分析" if self._paused else "")
        self._history.clear()
        self._redo.clear()
        self._updates.stop()
        self._dirty_paths.clear()
        self._stages.clear()
        self._clear_previews()
        self.folder = str(data.get("folder", ""))
        self._selected_files = bool(data.get("selected_files", False))
        self.proxies = dict(data.get("proxies", {}))
        self._settled = {item["path"]: item for item in data.get("results", [])}
        self._order = list(self._settled)
        clean_base = data.get("clean_base")
        self.clean_base = clean_base if clean_base in self._settled else ""
        self._selection_source = ""
        self._reviews = SnapshotDict({
            path: PhotoReview(value.get("decision", ""),
                              tuple(TrackDecision.from_json(track) for track in value.get("tracks", ())))
            for path, value in data.get("reviews", {}).items() if path in self._settled
        }, encode=lambda review: freeze(asdict(review)))
        if "reviews" not in data:
            from meteor_screening_core import screening_candidate_from_json

            for path, item in self._settled.items():
                width, height = item.get("analysis_width", 0), item.get("analysis_height", 0)
                candidates = item.get("candidates", ())
                tracks = tuple(TrackDecision.create(screening_candidate_from_json(track), width, height)
                               for track in candidates if track.get("label") or track.get("manual"))
                decision = (data.get("decisions", {}).get(path, "")
                            if data.get("decision_sources", {}).get(path, "manual") == "manual" else "")
                if decision or tracks:
                    self._reviews[path] = PhotoReview(decision, tracks)
                cleaned = [dict(track, label="") for track in candidates if not track.get("manual")]
                self._settled[path] = dict(item, candidates=cleaned)
        self.by_path.clear()
        self._track_ids.clear()
        self.decisions.clear()
        self.decision_sources.clear()
        for path in self._order:
            self._materialize(path)
        self.analyzed = bool(data.get("analyzed", False))
        settings = ((self.analysis_mode, lambda: self.analysis_mode.setCurrentText(data.get("analysis_mode", MODES[0]))),
                    (self.sensitivity, lambda: self.sensitivity.setValue(data.get("sensitivity", 45))),
                    (self.search, lambda: self.search.setText(data.get("search", ""))),
                    (self.sort, lambda: self.sort.setCurrentIndex(data.get("sort", 0))),
                    (self.status_filter, lambda: self.status_filter.setCurrentIndex(data.get("status_filter", 0))),
                    (self.tag_filter, lambda: self.tag_filter.setCurrentIndex(data.get("tag_filter", 0))),
                    (self.unconfirmed, lambda: self.unconfirmed.setChecked(data.get("only_unconfirmed", False))),
                    (self.minimum_score, lambda: self.minimum_score.setValue(data.get("minimum_score", 0))),
                    (self.maximum_score, lambda: self.maximum_score.setValue(data.get("maximum_score", 100))),
                    (self.show_markers, lambda: self.show_markers.setChecked(data.get("show_markers", True))),
                    (self.full_detail, lambda: self.full_detail.setChecked(data.get("full_detail", False))),
                    (self.focus_candidate, lambda: self.focus_candidate.setChecked(data.get("focus_candidate", False))),
                    (self.auto_next, lambda: self.auto_next.setChecked(data.get("auto_next", False))))
        for widget, restore in settings:
            widget.blockSignals(True)
            try:
                restore()
            finally:
                widget.blockSignals(False)
        self._history_sensitivity = self.sensitivity.value()
        self._sensitivity_editing = False
        self._sort_column = data.get("sort_column", (-1, 0, 2)[self.sort.currentIndex()])
        self._sort_descending = data.get("sort_descending", self.sort.currentIndex() == 2)
        (self.filters.button(data.get("filter", 0)) or self.filters.button(0)).setChecked(True)
        self.quick_filter.setCurrentIndex(self.filters.checkedId())
        path = data.get("current_path", "")
        if path in self.by_path:
            self.current_path = path
            geometry = data.get("active_geometry")
            self._selection_geometry = (TrackGeometry(tuple(geometry["start"]), tuple(geometry["end"]),
                                                      geometry["aspect"]) if geometry else None)
            self._selection_identity = data.get("active_identity")
        self._refresh(keep_current=True)
        if self.current_path:
            self.select_photo(self.current_path)
            if "active_candidate" in data:
                self._select_candidate_index(data["active_candidate"])

    def shutdown(self):
        if self._temporal_token is not None:
            self._temporal_token.cancel()
        if self._highres_token is not None:
            self._highres_token.cancel()
        if self.analysis_token is not None:
            self.analysis_token.cancel()
        self._previews.clear()
        self._full_previews.clear()
        self._analysis_workers.clear()
        self._workers.clear()
