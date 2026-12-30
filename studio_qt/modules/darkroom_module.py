"""Photo adjustments and batch processing in a shared darkroom viewport."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from studio_qt.history import history_edit
from studio_qt.state_snapshot import SnapshotDict

from PySide6.QtCore import QSignalBlocker, QRectF, QThreadPool, QTimer, Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QLineEdit, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem)

from background_tasks import CancellationToken
from output_paths import new_output_dir, output_parent
from meteor_raw_io import RAW_SUFFIXES
from studio_qt.jobs import Job
from studio_qt.modules.alignment_module import PHOTOS
from studio_qt.modules.darkroom_color import (area_preview, color_info, is_non_srgb, neutral_sample,
                                             recommend_neutral_samples,
                                             read_color, signature as _signature, transform_srgb,
                                             write_color_tiff)
from studio_qt.modules.darkroom_winter import WINTER_MODE, WinterPanel
from studio_qt.modules.workflow_widgets import (PhotoPreview, WorkflowModule, button, discover_paths,
                                                filter_for, label, read_photo, section, show_folder)
from studio_qt.photo_workflow import workflow_signature
from studio_qt.widgets.parameter_slider import ParameterSlider
from studio_qt.widgets.photo_canvas import photo_image


TOOLS = ("白平衡与改机校准", "光污染渐变校正", "缩星", "堆栈 · 星轨与均值降噪", "批量画质体检", "快速出图")
PHOTO_FORMATS = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg"})
LAB_FORMATS = PHOTO_FORMATS | RAW_SUFFIXES
POLLUTION_DEFAULTS = {"direction": "bottom", "start": .1, "falloff": 1.25, "strength": .75, "protected": []}
DIRECTIONS = ("bottom", "top", "left", "right")
STARLESS_FORMATS = PHOTO_FORMATS | {".fit", ".fits", ".fts"}
EQUIPMENT_FIELDS = (("camera", "机身"), ("modification", "改机方式"), ("filter", "滤镜"), ("reference", "参考光源"))
NEUTRAL_PHASE = "推荐中性灰取样点"
BATCH_REPORT = "整组导出结果.txt"


@lru_cache(maxsize=1)
def _color_source(signature, baseline):
    return read_color(signature[0], baseline, reuse_decode=True)


@lru_cache(maxsize=3)
def _pollution_model(signature, direction, start, falloff, protected):
    from light_pollution import estimate_prepared

    token = CancellationToken("qt-darkroom-estimate", 1)
    settings = {"direction": direction, "start": start, "falloff": falloff,
                "strength": 1, "protected": protected}
    return estimate_prepared(_pollution_inputs(signature).get(token), settings, token)


class _PollutionInputs:
    def __init__(self, stamp):
        self.stamp = stamp
        self.lock = Lock()
        self.prepared = None

    def get(self, token):
        from light_pollution import prepare_estimate

        while not self.lock.acquire(timeout=.1):
            token.raise_if_cancelled()
        try:
            token.raise_if_cancelled()
            if self.prepared is None:
                source = self.stamp[0]
                info = color_info(source)
                pixels = (area_preview(source, info, 900, token) if info.shape is not None else
                          _color_source(self.stamp, "camera"))
                self.prepared = prepare_estimate(pixels, token)
            return self.prepared
        finally:
            self.lock.release()


@lru_cache(maxsize=3)
def _pollution_inputs(stamp):
    return _PollutionInputs(stamp)


def _small(pixels, longest):
    import cv2

    height, width = pixels.shape[:2]
    if max(height, width) <= longest:
        return pixels
    factor = longest / max(height, width)
    return cv2.resize(pixels, (max(1, round(width * factor)), max(1, round(height * factor))),
                      interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=2)
def _panorama_proxy(stamp):
    path = stamp[0]
    info = color_info(path)
    if info.shape is None or info.shape[0] * info.shape[1] < 45_000_000:
        return None
    return area_preview(path, info, 2400), info.shape[1::-1], info.profile


@lru_cache(maxsize=3)
def _color_buffers(signature, baseline):
    proxy = _panorama_proxy(signature)
    if proxy is not None:
        detail, size, profile = proxy
        return _small(detail, 960), detail, size, profile
    source = _color_source(signature, baseline)
    height, width = source.shape[:2]
    return _small(source, 960), _small(source, 2400), (width, height), color_info(signature[0]).profile


@lru_cache(maxsize=3)
def _star_anchors(source, starless, method):
    from meteor_cli_star import star_preview

    return star_preview(source[0], starless[0], method, protect_ground=True)


def _render_color(pixels, mode, settings, model=None):
    if mode == 0:
        from white_balance import apply_lut, make_lut

        rgb = apply_lut(pixels[..., :3], make_lut(settings))
    else:
        from light_pollution import correct

        rgb = correct(pixels[..., :3], settings, model)
    return _with_alpha(rgb, pixels)


def _with_alpha(rgb, pixels):
    if pixels.shape[2] == 3:
        return rgb
    import numpy as np

    alpha = pixels[..., 3:] >> 8 if rgb.dtype == np.uint8 else pixels[..., 3:]
    return np.concatenate((rgb, alpha.astype(rgb.dtype, copy=False)), axis=2)


@dataclass(frozen=True)
class LivePreview:
    key: tuple
    original: object
    pixels: object
    size: tuple
    strength_buffer: tuple | None = None


def _run_reduction(path, starless, method, amount, destination, *, token=None, exact_directory=False, progress=None):
    from meteor_cli_star import reduce_local

    return reduce_local({"original_path": str(path), "starless_path": str(starless),
                         "method": method, "amount": amount, "output_dir": str(destination)},
                        token=token, exact_directory=exact_directory, protect_ground=True, progress=progress)


class DarkroomModule(WorkflowModule):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("darkroomModule")
        self.paths = []
        self.current = ""
        self.mode = 0
        self._loading = False
        self._headers = [None] * len(TOOLS)
        self._sliders = {}
        self.photo_settings = {}
        self.starless = {}
        self.star = {"amount": .55, "method": "local"}
        self.stack = "trails"
        self.quality_precision = "exact"
        self.results = {}
        self.quality = {}
        self._quality_rows = None
        self._material_rows = None
        self.carry_white = False
        self._neutral_points = []
        self._neutral_pending = None
        self._neutral_token = None
        self._neutral_previous_compare = False
        self._gesture_mode = None
        self._protect_start = None
        self._history = deque(maxlen=60)
        self._redo = deque(maxlen=60)
        self._slider_previous = None
        self._editing_slider = None
        self._live = None
        self._queued_preview = QTimer(self)
        self._queued_preview.setSingleShot(True)
        self._queued_preview.timeout.connect(self._preview)
        self._operations = QThreadPool(self)
        self._operations.setMaxThreadCount(1)
        self._separating = set()
        self._converting = set()
        self._handoff_running = False
        self.import_images_button = button("导入照片", self._choose_images)
        self.import_folder_button = button("导入文件夹", self._choose_folder)
        self.toolbar.setContentsMargins(9, 4, 9, 4)
        self.toolbar.addWidget(self.import_images_button)
        self.toolbar.addWidget(self.import_folder_button)
        self.toolbar.addStretch()
        self.compare = button("对比原片", lambda checked: self.canvas.set_comparison(checked))
        self.compare.setCheckable(True)
        self.compare.setToolTip("也可以按住反斜杠（\\）临时查看原片")
        self.toolbar.addWidget(self.compare)
        self.split = button("分割对比", self._set_split)
        self.split.setCheckable(True)
        self.split.setToolTip("拖动画面中的分割线，左侧查看原片，右侧查看处理结果")
        self.toolbar.addWidget(self.split)
        self.set_empty_action("导入照片", self._choose_images, "可以拖入多张照片或文件夹")
        self.scope = label("", wrap=True)
        self.panel.addWidget(self.scope)
        self.icc_warning = label("此照片使用其他色彩空间。请先转换 sRGB 副本再调整颜色。", wrap=True)
        self.icc_warning.setStyleSheet("color: #f0bc78;")
        self.panel.addWidget(self.icc_warning)
        self.convert_srgb = button("转为 sRGB 16 位副本并载入", self._convert_srgb, primary=True)
        self.convert_srgb.setObjectName("convertDarkroomSrgb")
        self.panel.addWidget(self.convert_srgb)
        self.sync_button = button("同步设置到全部照片", self._sync_all)
        self.sync_button.setToolTip("将当前照片的白平衡和光污染设置应用到已导入的全部照片，可撤销")
        self.panel.addWidget(self.sync_button)
        self._build_controls()
        self._build_materials()
        self.panel.addStretch()
        self.export_button = button("导出照片", window.open_export, primary=True)
        self.footer.add_button(self.winter.run, primary=True)
        self.footer.add_button(self.export_button, primary=True)
        self.results_button = button("打开结果文件夹", self._open_results)
        self.footer.add_button(self.results_button)
        self.handoff_button = button("设为「合成」干净底图 →", self._send_base)
        self.handoff_button.setObjectName("sendCleanBase")
        self.footer.add_button(self.winter.open_file)
        self.footer.add_button(self.handoff_button, row=1)
        self.footer.show()
        self.canvas.canvasClicked.connect(self._sample)
        self.canvas.imagePressed.connect(self._press_canvas)
        self.canvas.imageDragged.connect(self._drag_canvas)
        self.canvas.imageReleased.connect(self._release_canvas)
        self.canvas.gestureCancelled.connect(self._cancel_gesture)
        self._refresh()

    def _photo_values(self):
        if not self.current:
            return {"white": {}, "pollution": deepcopy(POLLUTION_DEFAULTS)}
        return self.photo_settings.setdefault(self.current, {"white": {}, "pollution": deepcopy(POLLUTION_DEFAULTS)})

    @property
    def photo_settings(self):
        return self._photo_settings

    @photo_settings.setter
    def photo_settings(self, values):
        self._photo_settings = SnapshotDict(values)

    def _publish_photo_values(self, path):
        if path in self.photo_settings:
            # The live controls edit a photo's settings in place. Publish a copy
            # of that one record before its version can be used by the writer.
            self.photo_settings[path] = self.photo_settings[path]

    @property
    def white(self):
        return self._photo_values()["white"]

    @white.setter
    def white(self, value):
        self._photo_values()["white"] = value
        self._publish_photo_values(self.current)

    @property
    def pollution(self):
        return self._photo_values()["pollution"]

    def _set_split(self, enabled):
        if enabled:
            self.compare.setChecked(False)
            self.canvas.set_comparison(False)
        self.canvas.set_split_view(enabled)

    def _group(self, mode):
        header, layout = section(self.panel, TOOLS[mode], opened=mode == self.mode)
        self._headers[mode] = header
        header.toggled.connect(lambda opened, i=mode: self._select_tool(i) if opened else None)
        return layout

    def _add_slider(self, layout, key, caption, low, high, default, *, scale=1, decimals=0, suffix="", signed=False):
        title = label(caption)
        slider = ParameterSlider(low, high, default, scale=scale, decimals=decimals, suffix=suffix, signed=signed)
        slider.setAccessibleName(caption)
        slider.set_reset_label(title)
        layout.addWidget(title)
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(slider.readout)
        layout.addLayout(row)
        self._sliders[key] = (slider, scale)
        slider.valueChanged.connect(lambda value: self._set_number(key, value / scale))
        slider.editStarted.connect(self._begin_slider_edit)
        slider.editFinished.connect(self._end_slider_edit)

    def _begin_slider_edit(self):
        slider = self.sender()
        if self._editing_slider is not None and self._editing_slider is not slider:
            self._editing_slider.finish_edit()
        if self.current and self._slider_previous is None:
            self._editing_slider = slider
            self._slider_previous = self.capture_photo_history()
            self._queued_preview.stop()

    def _end_slider_edit(self):
        slider, self._editing_slider = self._editing_slider, None
        previous, self._slider_previous = self._slider_previous, None
        if slider is not None:
            slider.finish_edit()
        if previous is not None and previous != self.capture_photo_history(previous["path"]):
            self._checkpoint(previous)
            title = slider.accessibleName() if slider is not None else "暗房参数"
            value = f"（{slider.readout.text()}）" if slider is not None else ""
            self._record_settings(f"调整{title}{value}", previous)
            self._preview()
            self.window_api.changed()

    def _settings_state(self):
        return deepcopy((dict(self.photo_settings), self.starless, self.star, self.stack, self.quality_precision, None))

    def capture_photo_history(self, path=None):
        path = self.current if path is None else path
        self._publish_photo_values(path)
        return {"path": path, "values": deepcopy(self.photo_settings.get(path)), "star": deepcopy(self.star)}

    def restore_photo_history(self, settings):
        self._cancel_history_jobs()
        self._apply_photo_history(settings)

    def _apply_photo_history(self, settings):
        path, values = settings["path"], settings["values"]
        if values is None:
            self.photo_settings.pop(path, None)
        elif path:
            self.photo_settings[path] = values
        self.star = settings["star"]
        self._clear_neutral()
        self._sync_controls()
        self._refresh()
        self._preview()
        self.window_api.changed()

    def _checkpoint(self, settings=None):
        if not self._loading and self._slider_previous is None:
            self._history.append(self._settings_state() if settings is None else settings)
            self._redo.clear()

    def _record_settings(self, caption, before):
        record = getattr(self.window_api, "record_history", None)
        if record:
            record(self, caption, before, self.capture_photo_history(before["path"]), self.restore_photo_history)

    def _cancel_history_jobs(self):
        self.winter.stop()
        self._generation += 1
        self._queued_preview.stop()
        self._operations.clear()
        self._converting.clear()
        self._separating.clear()
        self._handoff_running = False

    def can_undo(self):
        return bool(self._history)

    def can_redo(self):
        return bool(self._redo)

    def _restore_settings(self, previous, future):
        if previous:
            state = previous.pop()
            if isinstance(state, dict):
                future.append(self.capture_photo_history(state["path"]))
                self._apply_photo_history(state)
                return
            photo_settings, starless, star, stack, precision, materials = state
            future.append(self._settings_state()[:-1] + ((list(self.paths), self.current) if materials else None,))
            self.photo_settings, self.starless, self.star, self.stack = photo_settings, starless, star, stack
            self.quality_precision = precision
            if materials:
                self.paths, self.current = materials
            self._clear_neutral()
            self._sync_controls()
            self._refresh()
            self._preview()
            self.window_api.changed()

    def undo(self):
        self._end_slider_edit()
        self._restore_settings(self._history, self._redo)

    def redo(self):
        self._end_slider_edit()
        self._restore_settings(self._redo, self._history)

    @history_edit("同步设置到全部照片")
    def _sync_all(self):
        if not self.current or len(self.paths) < 2:
            return
        self._end_slider_edit()
        settings = self._photo_values()
        self._checkpoint()
        for path in self.paths:
            if path != self.current:
                self.photo_settings[path] = deepcopy(settings)
        self.window_api.show_status(f"已同步白平衡与光污染设置 · {len(self.paths)} 张照片", module=self)
        self.window_api.changed()

    def _build_controls(self):
        winter = self._group(WINTER_MODE)
        self._headers[WINTER_MODE].setObjectName("winterTool")
        self.winter = WinterPanel(self)
        winter.addWidget(self.winter)

        white = self._group(0)
        self._add_slider(white, "warmth", "冷暖", -100, 100, 0, signed=True)
        self._add_slider(white, "tint", "色调", -100, 100, 0, signed=True)
        self._add_slider(white, "mix_strength", "白平衡强度", 0, 100, 100, suffix="%")
        self.sample = button("取样中性灰", lambda: self._start_gesture("sample"))
        self.sample.setToolTip("用画面中应为灰色或白色的区域校正偏色")
        white.addWidget(self.sample)
        self.suggest = button("推荐取样点", self._suggest_neutral)
        white.addWidget(self.suggest)
        self.neutral_choice = QComboBox()
        self.neutral_choice.setAccessibleName("选择中性灰参考点预览")
        self.neutral_choice.currentIndexChanged.connect(self._preview_neutral)
        white.addWidget(self.neutral_choice)
        reference_actions = QHBoxLayout()
        self.apply_neutral = button("应用取样", self._apply_neutral)
        self.cancel_neutral = button("取消预览", self._cancel_neutral)
        reference_actions.addWidget(self.apply_neutral, 1)
        reference_actions.addWidget(self.cancel_neutral, 1)
        white.addLayout(reference_actions)
        _, advanced = section(white, "高级 · 改机校准")
        self.baseline = QComboBox()
        self.baseline.addItems(("相机白平衡", "日光白平衡"))
        self.baseline.currentIndexChanged.connect(lambda index: self._set_option(
            self.white, "raw_baseline", ("camera", "daylight")[index]))
        advanced.addWidget(self.baseline)
        self._add_slider(advanced, "neutral_strength", "校准强度", 0, 100, 100, suffix="%")
        _, equipment = section(advanced, "设备预设")
        self.equipment = {}
        for key, caption in EQUIPMENT_FIELDS:
            equipment.addWidget(label(caption))
            if key == "modification":
                field = QComboBox()
                field.setEditable(True)
                field.addItems(("", "Hα 增强", "全光谱", "未改机"))
                field.lineEdit().setMaxLength(300)
                field.lineEdit().editingFinished.connect(lambda name=key, control=field:
                                                         self._set_equipment(name, control.currentText()))
                field.activated.connect(lambda _index, name=key, control=field:
                                        self._set_equipment(name, control.currentText()))
            else:
                field = QLineEdit()
                field.setMaxLength(300)
                field.editingFinished.connect(lambda name=key, control=field: self._set_equipment(name, control.text()))
            field.setAccessibleName(caption)
            equipment.addWidget(field)
            self.equipment[key] = field
        self.carry_calibration = QCheckBox("下一张沿用当前校准")
        self.carry_calibration.setToolTip("切换到另一张照片时，复制当前白平衡和设备预设一次")
        self.carry_calibration.toggled.connect(self._set_white_carry)
        advanced.addWidget(self.carry_calibration)
        advanced.addWidget(button("载入校准预设", self._load_preset))
        advanced.addWidget(button("保存校准预设", self._save_preset))
        advanced.addWidget(button("重置校准", self._reset_white))

        pollution = self._group(1)
        self.direction = QComboBox()
        self.direction.addItems(("光源在下方", "光源在上方", "光源在左侧", "光源在右侧"))
        self.direction.currentIndexChanged.connect(lambda index: self._set_option(
            self.pollution, "direction", DIRECTIONS[index]))
        pollution.addWidget(self.direction)
        self._add_slider(pollution, "strength", "校正强度", 0, 150, 75, suffix="%", scale=1)
        _, advanced = section(pollution, "高级 · 校正范围")
        self._add_slider(advanced, "start", "渐变起点", 0, 80, 10, suffix="%")
        self._add_slider(advanced, "falloff", "渐变过渡", 50, 300, 125, scale=100, decimals=2)
        self.protect_button = button("框选保护区域", lambda: self._start_gesture("protect"))
        advanced.addWidget(self.protect_button)
        self.clear_protection = button("清除保护区域", self._clear_protection)
        advanced.addWidget(self.clear_protection)

        star = self._group(2)
        self.auto_starless = button("自动分离星点", self._make_starless)
        self.auto_starless.setObjectName("autoSeparateStarless")
        self.auto_starless.setToolTip("优先使用已获许可的 StarNet2，也可使用内置去星。")
        star.addWidget(self.auto_starless)
        self.starless_button = button("选择对应无星图", self._choose_starless)
        star.addWidget(self.starless_button)
        self.starless_name = label("", muted=True, wrap=True)
        star.addWidget(self.starless_name)
        self._add_slider(star, "amount", "缩星强度", 0, 100, 55, suffix="%")
        _, advanced = section(star, "高级 · 缩星方式")
        self.star_method = QComboBox()
        self.star_method.addItems(("保守缩星", "加强缩星"))
        self.star_method.currentIndexChanged.connect(lambda index: self._set_option(
            self.star, "method", ("local", "strong")[index]))
        advanced.addWidget(self.star_method)

        stacking = self._group(3)
        self.stack_choice = QComboBox()
        self.stack_choice.addItems(("星轨 · 保留每张的亮部", "均值降噪 · 使用已对齐照片"))
        self.stack_choice.currentIndexChanged.connect(self._set_stack)
        stacking.addWidget(self.stack_choice)
        self.stack_hint = label("", muted=True, wrap=True)
        stacking.addWidget(self.stack_hint)

        quality = self._group(4)
        self.quality_precision_choice = QComboBox()
        self.quality_precision_choice.setObjectName("laboratoryQualityPrecision")
        self.quality_precision_choice.setAccessibleName("体检精度")
        self.quality_precision_choice.addItem("原图精确体检", "exact")
        self.quality_precision_choice.addItem("快速预览体检", "quick")
        self.quality_precision_choice.currentIndexChanged.connect(self._set_quality_precision)
        quality.addWidget(self.quality_precision_choice)
        self.quality_precision_hint = label("", muted=True, wrap=True)
        quality.addWidget(self.quality_precision_hint)
        self.quality_status = label("", muted=True, wrap=True)
        quality.addWidget(self.quality_status)
        self.quality_table = QTreeWidget()
        self.quality_table.setHeaderLabels(("照片", "清晰度", "背景", "过曝"))
        self.quality_table.setRootIsDecorated(False)
        self.quality_table.setFixedHeight(133)
        self.quality_table.setAccessibleName("整组照片画质体检结果")
        self.quality_table.header().setStretchLastSection(False)
        self.quality_table.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for index in range(1, 4):
            self.quality_table.header().setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        self.quality_table.itemActivated.connect(lambda item, _column:
                                                 self.select_photo(item.data(0, Qt.ItemDataRole.UserRole)))
        quality.addWidget(self.quality_table)

    def _build_materials(self):
        self.materials_header, materials = section(self.panel, "整组素材")
        self.materials_count = label("", muted=True)
        materials.addWidget(self.materials_count)
        self.materials = QListWidget()
        self.materials.setFixedHeight(130)
        self.materials.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.materials.setAccessibleName("暗房整组素材")
        self.materials.itemSelectionChanged.connect(self._refresh_material_actions)
        self.materials.itemActivated.connect(lambda item: self.select_photo(item.data(Qt.ItemDataRole.UserRole)))
        materials.addWidget(self.materials)
        actions = QHBoxLayout()
        actions.addWidget(button("添加照片", self._choose_images), 1)
        self.remove_materials = button("移除选中", self._remove_materials)
        actions.addWidget(self.remove_materials, 1)
        materials.addLayout(actions)
        self.export_batch = button("导出整组 TIFF", self._open_batch_export)
        materials.addWidget(self.export_batch)
        self.batch_status = label("", muted=True, wrap=True)
        self.batch_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        materials.addWidget(self.batch_status)

    def _select_tool(self, mode):
        if self._loading:
            return
        self._end_slider_edit()
        was_winter = self.mode == WINTER_MODE
        self.mode = mode
        if (mode == WINTER_MODE) != was_winter:
            self._sync_empty_action()
        for index, header in enumerate(self._headers):
            if index != mode:
                header.setChecked(False)
        self._cancel_gesture()
        if mode != 0:
            self._clear_neutral()
        self._refresh()
        self._preview()
        self._show_workflow_status()
        self.window_api.changed()

    def _set_number(self, key, value):
        if key in {"amount", "strength", "start"}:
            value /= 100
        target = (self.white if key in {"warmth", "tint", "neutral_strength", "mix_strength"} else
                  self.star if key == "amount" else self.pollution)
        self._set_option(target, key, value)

    def _set_option(self, settings, key, value):
        if self._loading or not self.current or self._color_blocked() or settings.get(key) == value:
            return
        before = self.capture_photo_history() if self._slider_previous is None else None
        self._checkpoint(before)
        if key == "raw_baseline":
            self._clear_neutral()
        settings[key] = value
        self._update_guides()
        if key in {"warmth", "tint", "neutral_strength", "mix_strength", "strength", "amount"}:
            self._paint_live()
        if self._slider_previous is None:
            slider = self._sliders.get(key)
            title = slider[0].accessibleName() if slider else {
                "raw_baseline": "RAW 白平衡来源", "direction": "渐变方向", "method": "缩星方式"
            }.get(key, "暗房参数")
            self._record_settings(f"调整{title}", before)
            self._queued_preview.start(0)
            self.window_api.changed()

    @history_edit("切换堆栈方式")
    def _set_stack(self, index):
        if not self._loading:
            self._checkpoint()
            self.stack = ("trails", "mean")[index]
            self._refresh()
            self._preview()
            self.window_api.changed()

    @history_edit("切换画质体检精度")
    def _set_quality_precision(self, _index):
        if not self._loading:
            self._checkpoint()
            self.quality_precision = self.quality_precision_choice.currentData()
            self._refresh()
            self.window_api.changed()

    def _sync_controls(self):
        self._loading = True
        try:
            for key, (slider, scale) in self._sliders.items():
                default = {"warmth": 0, "tint": 0, "mix_strength": 100, "neutral_strength": 100}
                values = {**default, **self.white, **self.pollution, **self.star}
                multiplier = 100 if key in {"amount", "strength", "start"} else 1
                slider.setValue(round(values[key] * scale * multiplier))
            self.baseline.setCurrentIndex(1 if self.white.get("raw_baseline") == "daylight" else 0)
            for key, control in self.equipment.items():
                value = self.white.get("equipment", {}).get(key, "")
                if isinstance(control, QComboBox):
                    control.setCurrentText(value)
                else:
                    control.setText(value)
            self.carry_calibration.setChecked(self.carry_white)
            self.direction.setCurrentIndex(DIRECTIONS.index(self.pollution["direction"]))
            self.star_method.setCurrentIndex(1 if self.star["method"] == "strong" else 0)
            self.stack_choice.setCurrentIndex(1 if self.stack == "mean" else 0)
            for index, header in enumerate(self._headers):
                header.setChecked(index == self.mode)
        finally:
            self._loading = False

    def open_winter(self):
        self._headers[WINTER_MODE].setChecked(True)
        self.inspector.verticalScrollBar().setValue(0)

    def _sync_empty_action(self):
        if self.mode == WINTER_MODE:
            self.set_empty_action("选择素材", self.winter._choose_sources)
        else:
            self.set_empty_action("导入照片", self._choose_images, "可以拖入多张照片或文件夹")
        self.compare.setChecked(False)
        self._set_split(False)
        self.split.setChecked(False)
        self.canvas.set_comparison(False)

    def _refresh(self):
        is_winter = self.mode == WINTER_MODE
        self.scope.setVisible(not is_winter)
        self.import_images_button.setVisible(not is_winter)
        self.import_folder_button.setVisible(not is_winter)
        self.materials_header.setVisible(not is_winter)
        if is_winter:
            self.materials_header.setChecked(False)
        self.winter.run.setVisible(is_winter)
        self.winter.refresh()
        independent = getattr(self.window_api, "photo_workflow", None) is None
        self.export_button.setVisible(independent and not is_winter)
        self.handoff_button.setVisible(independent)
        if is_winter:
            self.icc_warning.hide()
            self.convert_srgb.hide()
            self.sync_button.hide()
            self.compare.setEnabled(bool(self.winter.selected))
            self.split.setEnabled(bool(self.winter.selected))
            self.handoff_button.setEnabled(self.winter.ready() and self.winter.token is None and
                                           not self._handoff_running)
            self.handoff_button.setText("正在生成合成底图…" if self._handoff_running else "设为「合成」干净底图 →")
            self.handoff_button.setToolTip("将当前增强后的全画幅 16 位底图送入「合成」作为干净底图")
            result = self.winter.result.get("directory")
            self.results_button.setVisible(bool(result and Path(result).is_dir()))
            self.refresh_filmstrip()
            return
        filename = Path(self.current).name if self.current else "等待导入照片"
        self.scope.setText(f"当前照片 · {filename}" if self.mode < 3 and self.current else
                           f"{len(self.paths)} 张照片" if self.paths else filename)
        self.scope.setToolTip(self.current)
        pair = self.starless.get(self.current, "")
        self.starless_name.setText(Path(pair).name if pair else "缩星需要原图和同尺寸的无星图")
        self.starless_name.setToolTip(pair)
        separating = self.current in self._separating
        self.auto_starless.setText("正在分离星点…" if separating else "自动分离星点")
        self.auto_starless.setEnabled(bool(self.current and not separating))
        self.starless_button.setEnabled(bool(self.current and not separating))
        self._sliders["amount"][0].setEnabled(bool(self.current and pair))
        self.compare.setEnabled(bool(self.current))
        self.split.setEnabled(bool(self.current))
        blocked = self._color_blocked()
        color_ready = bool(self.current) and not blocked
        self.icc_warning.setVisible(blocked)
        self.convert_srgb.setVisible(blocked)
        converting = self.current in self._converting
        self.convert_srgb.setText("正在生成 sRGB 副本…" if converting else "转为 sRGB 16 位副本并载入")
        self.convert_srgb.setEnabled(blocked and not converting)
        for key, (slider, _) in self._sliders.items():
            if key != "amount":
                slider.setEnabled(color_ready)
                slider.refresh_readout()
        for control in (self.sample, self.protect_button, self.direction, self.baseline):
            control.setEnabled(color_ready)
        self._refresh_neutral(color_ready)
        self.clear_protection.setEnabled(color_ready and bool(self.pollution["protected"]))
        self.sync_button.setVisible(self.mode < 2)
        self.sync_button.setEnabled(color_ready and len(self.paths) > 1)
        self.stack_hint.setText("适合固定机位连续拍摄的照片。" if self.stack == "trails" else
                                "请导入已经对齐且尺寸一致的照片。")
        with QSignalBlocker(self.quality_precision_choice):
            self.quality_precision_choice.setCurrentIndex(
                self.quality_precision_choice.findData(self.quality_precision))
        self.quality_precision_hint.setText(
            "用相机内嵌预览或降采样照片快速排查糊片、比较曝光。"
            if self.quality_precision == "quick" else "从原图解码，按原始像素统计过曝比例。")
        report = self.quality.get(self.current)
        if report:
            report_mode = "快速预览体检" if report.get("precision") == "quick" else "原图精确体检"
            self.quality_status.setText(
                f"{report_mode} · {report['width']} × {report['height']}\n清晰度 {float(report['sharpness']):.5g} · "
                f"过曝 {float(report['clipped_fraction']):.1%} · 背景 {float(report['background']):.1%}")
        else:
            self.quality_status.setText("检查全部照片的清晰度、背景亮度和高光溢出。")
        action = ("导出白平衡照片", "导出校正照片", "导出缩星照片", "导出堆栈照片", "导出体检报告")[self.mode]
        self.export_button.setText(action)
        self.export_button.setEnabled(self.can_export())
        self.export_button.setToolTip("请先转换为 sRGB 16 位副本" if blocked else
                                      "" if self.can_export() else self._missing_input())
        self.handoff_button.setEnabled(self.mode != 4 and self.can_export() and not blocked and not self._handoff_running)
        self.handoff_button.setText("正在生成合成底图…" if self._handoff_running else "设为「合成」干净底图 →")
        self.handoff_button.setToolTip("将当前处理结果保存为独立的 16 位 TIFF" if self.mode != 4 else
                                       "画质体检导出报告，请切换到照片调整工具")
        self.results_button.setVisible(bool(self._result_entry()))
        self._refresh_materials()
        self._refresh_quality_table()
        self.refresh_filmstrip()

    def _refresh_materials(self):
        if self._material_rows != tuple(self.paths):
            self._material_rows = tuple(self.paths)
            selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.materials.selectedItems()}
            with QSignalBlocker(self.materials):
                self.materials.clear()
                for path in self.paths:
                    item = QListWidgetItem(Path(path).name)
                    item.setData(Qt.ItemDataRole.UserRole, path)
                    item.setToolTip(path)
                    self.materials.addItem(item)
                    item.setSelected(path in selected)
        self.materials_count.setText(f"{len(self.paths)} 张照片")
        last = (self._result_entry() or {}).get("batch_summary", "")
        self.batch_status.setText(last)
        self.batch_status.setVisible(bool(last))
        self._refresh_material_actions()

    def _refresh_material_actions(self):
        self.remove_materials.setEnabled(bool(self.materials.selectedItems()))
        self.export_batch.setVisible(self.mode < 2)
        self.export_batch.setEnabled(self.mode < 2 and self.can_export())

    @history_edit("移除暗房照片")
    def _remove_materials(self):
        removed = {item.data(Qt.ItemDataRole.UserRole) for item in self.materials.selectedItems()}
        if not removed:
            return
        self._end_slider_edit()
        self._checkpoint(self._settings_state()[:-1] + ((list(self.paths), self.current),))
        current_index = self.paths.index(self.current) if self.current in self.paths else 0
        self.paths = [path for path in self.paths if path not in removed]
        if self.current in removed:
            self.current = self.paths[min(current_index, len(self.paths) - 1)] if self.paths else ""
            self._clear_neutral()
            self._cancel_gesture()
        self._sync_controls()
        self._refresh()
        self._preview()
        self.window_api.show_status(f"已从整组移除 {len(removed)} 张照片", module=self)
        self.window_api.changed()

    def _open_batch_export(self):
        if self.mode >= 2 or not self.paths or self._neutral_pending is not None:
            return
        dialog = self.window_api.open_export()
        if dialog is not None and not dialog.running and "batch" in dialog.output_checks:
            dialog.output_checks["batch"].setChecked(True)

    def _refresh_quality_table(self):
        rows = tuple((path, self.quality[path]) for path in self.paths if path in self.quality)
        if rows != self._quality_rows:
            self._quality_rows = rows
            self.quality_table.clear()
            for path, report in rows:
                item = QTreeWidgetItem((Path(path).name, f"{float(report['sharpness']):.4g}",
                                        f"{float(report['background']):.1%}", f"{float(report['clipped_fraction']):.1%}"))
                item.setData(0, Qt.ItemDataRole.UserRole, path)
                item.setToolTip(0, path)
                self.quality_table.addTopLevelItem(item)
        self.quality_table.setVisible(bool(rows))

    def _result_entry(self):
        if self.mode == WINTER_MODE:
            return self.winter.result
        key = self.stack if self.mode == 3 else str(self.mode)
        return self.results.get(key)

    def _open_results(self):
        result = self._result_entry()
        if result:
            show_folder(Path(result["directory"]))

    def _missing_input(self):
        if self.mode == 3:
            return "请导入至少两张 TIFF、JPG 或 PNG 照片"
        if self.mode == 4:
            return "请导入 TIFF、JPG 或 PNG 照片"
        if self.mode == 2:
            return "先导入原图并选择对应无星图"
        return "请先导入照片"

    def _choose_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入照片", "",
                                                filter_for(LAB_FORMATS if self.mode in (3, 4) else PHOTOS))
        if paths:
            self.import_paths(paths)

    def _choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "导入照片文件夹")
        if path:
            self.import_paths([path])

    def import_paths(self, paths):
        if self.mode == WINTER_MODE:
            return self.winter.import_paths(paths)
        return self._import_darkroom_paths(paths)

    @history_edit("导入暗房照片")
    def _import_darkroom_paths(self, paths):
        try:
            selected = discover_paths(paths, LAB_FORMATS if self.mode in (3, 4) else PHOTOS)
            if not selected:
                raise ValueError(self._missing_input())
        except (OSError, ValueError) as exc:
            self.window_api.show_error(f"无法导入照片：{exc}")
            return
        self.paths = list(dict.fromkeys([*self.paths, *selected]))
        self.current = self.current or selected[0]
        self._sync_controls()
        self._refresh()
        self._preview()
        self._show_workflow_status()
        self.window_api.changed()

    def import_finished(self, paths):
        selected = discover_paths(paths, PHOTO_FORMATS)
        if not selected:
            raise ValueError("找不到刚导出的成片")
        self._end_slider_edit()
        self.paths = list(dict.fromkeys([*self.paths, *selected]))
        self.current = selected[0]
        was_winter = self.mode == WINTER_MODE
        self.mode = 0
        if was_winter:
            self._sync_empty_action()
        self._clear_neutral()
        self._cancel_gesture()
        self._sync_controls()
        self._refresh()
        self._preview()
        return self.current

    def import_stack(self, paths):
        self._end_slider_edit()
        self.paths = list(paths)
        self.current = self.paths[0]
        was_winter = self.mode == WINTER_MODE
        self.mode, self.stack = 3, "mean"
        if was_winter:
            self._sync_empty_action()
        self._clear_neutral()
        self._cancel_gesture()
        self._sync_controls()
        self._refresh()
        self._preview()

    def status_message(self):
        if self.mode == WINTER_MODE:
            return self.winter.status_message()
        return (f"已导入 {len(self.paths)} 张照片 · {TOOLS[self.mode]}" if self.paths else
                "导入照片后，在右侧选择暗房工具")

    def select_photo(self, path):
        if self.mode == WINTER_MODE:
            return self.winter.select_photo(path)
        if path in self.paths and path != self.current:
            self._end_slider_edit()
            calibration = deepcopy(self.white) if self.mode == 0 and self.carry_white and self.current else None
            if calibration is not None:
                self._checkpoint()
            self.current = path
            self._cancel_gesture()
            self._clear_neutral()
            if calibration is not None:
                self.white = calibration
                self.carry_white = False
            self._sync_controls()
            self._refresh()
            self._preview()
            if calibration is not None:
                self.window_api.show_status("已沿用上一张照片的白平衡校准", module=self)
                self.window_api.changed()
            else:
                self.window_api.remember_view()

    def refresh_filmstrip(self):
        paths, current = ((self.winter.sources, self.winter.selected) if self.mode == WINTER_MODE else
                          (self.paths, self.current))
        self.window_api.set_filmstrip(self, [{"path": path} for path in paths], current, preserve_scroll=True)

    def _live_key(self):
        if self.mode == 0:
            return self.current, 0, self.white.get("raw_baseline", "camera")
        if self.mode == 1:
            settings = self.pollution
            return (self.current, 1, settings["direction"], settings["start"], settings["falloff"],
                    tuple(map(tuple, settings["protected"])))
        return self.current, 2, self.starless.get(self.current), self.star["method"]

    def _paint_live(self):
        live = self._live
        if live is None or self._live_key() != live.key or self._shown_path != self.current:
            return
        if self.mode == 2:
            import cv2

            frame = self.star["amount"] * (len(live.pixels) - 1)
            left = int(frame)
            right = min(left + 1, len(live.pixels) - 1)
            weight = frame - left
            changed = cv2.addWeighted(live.pixels[left], 1 - weight, live.pixels[right], weight, 0)
        elif self.mode == 1:
            from light_pollution import render_strength_preview

            changed = _with_alpha(render_strength_preview(live.strength_buffer, self.pollution["strength"]),
                                  live.pixels)
        else:
            changed = _render_color(live.pixels, self.mode, self._preview_white())
        self.canvas.set_image(photo_image(changed), True, original=live.original, native_size=live.size)

    def _update_guides(self):
        self.winter.update_gradient_handles()
        width, height = self.canvas.image_size
        if (self.mode != 1 or not self.current or self._color_blocked() or
                self._shown_path != self.current or not width or not height):
            self.canvas.set_gradient_guides()
            return
        direction, start = self.pollution["direction"], self.pollution["start"]
        if direction in ("bottom", "top"):
            y = height * (start if direction == "bottom" else 1 - start)
            line = ((0, y), (width, y))
        else:
            x = width * (start if direction == "right" else 1 - start)
            line = ((x, 0), (x, height))
        boxes = [(x0 * width, y0 * height, x1 * width, y1 * height)
                 for x0, y0, x1, y1 in self.pollution["protected"]]
        self.canvas.set_gradient_guides(line, boxes)

    def _preview(self):
        self._queued_preview.stop()
        source = self.current
        self._update_guides()
        if self.mode == WINTER_MODE:
            self._live = None
            self.winter.preview()
            return
        if not source:
            self._live = None
            self._show_photo("")
            return
        if self.mode < 2:
            self._preview_color(source)
            return
        if self.mode == 2 and self.starless.get(source):
            self._preview_star(source)
            return
        self._live = None
        result = self._result_entry() or {}
        rendered = result.get("image")
        usable = self.mode == 3 and result.get("inputs") == self.paths
        self._show_photo(source, rendered if usable and rendered and Path(rendered).is_file() else "")

    def _preview_color(self, source):
        mode, key = self.mode, self._live_key()
        prior = self._live if self._live is not None and self._live.key == key else None
        settings = deepcopy(self._preview_white() if mode == 0 else self.pollution)

        def work():
            try:
                signature = _signature(source)
                baseline = settings.get("raw_baseline", "camera") if mode == 0 else "camera"
                fast, detail, size, profile = _color_buffers(signature, baseline)
                original = PhotoPreview(photo_image(detail), *size, 16)
                if is_non_srgb(profile):
                    from studio_qt.modules.darkroom_color import profile_space, srgb_space

                    space = profile_space(profile)
                    if space.isValid():
                        original.image.setColorSpace(space)
                        original.image.convertToColorSpace(srgb_space())
                    return original, original, None, None
                model = (_pollution_model(signature, settings["direction"], settings["start"], settings["falloff"],
                                          tuple(map(tuple, settings["protected"]))) if mode == 1 else None)
                if mode == 1 and prior is None:
                    from light_pollution import prepare_strength_preview

                    strength_buffer = prepare_strength_preview(fast[..., :3], settings, model)
                else:
                    strength_buffer = None
                live = prior or LivePreview(key, photo_image(fast), fast, size, strength_buffer)
                changed = _render_color(detail, mode, settings, model)
                preview = PhotoPreview(photo_image(changed), *size, 16)
                return preview, original, live, None
            except (OSError, ValueError) as error:
                if "detail" in locals():
                    original = PhotoPreview(photo_image(detail), *size, 16)
                else:
                    original = read_photo(source)
                return original, original, None, str(error)

        self._show_photo(source, work=work)

    @history_edit("选择去星参考图")
    def _choose_starless(self):
        if not self.current:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择对应无星图", "", filter_for(STARLESS_FORMATS, "无星图"))
        if path and Path(path).resolve() == Path(self.current):
            self.window_api.show_error("请选择同一张照片对应的无星图")
            return
        if path:
            self._checkpoint()
            self.starless[self.current] = str(Path(path).resolve())
            self._refresh()
            self._preview()
            self.window_api.changed()

    def _start_operation(self, kind, work):
        self._operations.start(Job((self._generation, kind), work, self._signals))

    @history_edit("切换设备校准预设")
    def _set_equipment(self, key, value):
        if self._loading or not self.current or self._neutral_pending is not None:
            return
        equipment = self.white.get("equipment", {})
        if equipment.get(key, "") != value:
            self._checkpoint()
            self.white["equipment"] = {**equipment, key: value}
            self.window_api.changed()

    @history_edit("切换沿用白平衡")
    def _set_white_carry(self, enabled):
        if not self._loading and self.carry_white != enabled:
            self.carry_white = enabled
            self.window_api.changed()

    def _refresh_neutral(self, color_ready):
        pending = self._neutral_pending is not None
        self.suggest.setEnabled(color_ready and self._neutral_token is None)
        self.neutral_choice.setVisible(bool(self._neutral_points))
        self.apply_neutral.setVisible(pending)
        self.cancel_neutral.setVisible(pending)
        if pending:
            for key in ("warmth", "tint", "mix_strength", "neutral_strength"):
                self._sliders[key][0].setEnabled(False)
            for control in (self.sample, self.baseline):
                control.setEnabled(False)
        for control in self.equipment.values():
            control.setEnabled(color_ready and not pending)
        self.carry_calibration.setEnabled(color_ready and not pending)

    def _suggest_neutral(self):
        if self.mode != 0 or not self.current or self._color_blocked() or self._neutral_token is not None:
            return
        self._clear_neutral()
        self._cancel_gesture()
        source = self.current
        baseline = self.white.get("raw_baseline", "camera")
        token = self._neutral_token = CancellationToken("qt-neutral-suggestions", self._generation)
        self.window_api.show_progress("正在寻找平滑的中性灰参考区域", 0, 0, module=self,
                                      phase=NEUTRAL_PHASE, cancel=self._cancel_neutral_search)
        self._refresh()
        self._preview()
        self._start_operation(("neutral", token), lambda: recommend_neutral_samples(source, baseline, token))

    def _cancel_neutral_search(self):
        if self._neutral_token is not None:
            self._neutral_token.cancel()
            self._neutral_token = None
            self.window_api.finish_progress("已取消推荐取样", module=self, phase=NEUTRAL_PHASE)
            self._refresh()

    def _preview_white(self):
        if self._neutral_pending is None:
            return self.white
        from white_balance import calibration_for_reference

        return calibration_for_reference(self.white, self._neutral_points[self._neutral_pending]["gains"])

    def _show_neutral_points(self):
        points = [(point["x"], point["y"], "✓" if index == self._neutral_pending else str(index + 1))
                  for index, point in enumerate(self._neutral_points)]
        self.canvas.set_anchor_points([((x, y), name) for x, y, name in points])

    def _preview_neutral(self, index):
        if index == 0:
            self._cancel_neutral()
            return
        if self.mode != 0 or not 0 <= index - 1 < len(self._neutral_points):
            return
        if self._neutral_pending is None:
            self._neutral_previous_compare = self.compare.isChecked()
        self._neutral_pending = index - 1
        self.compare.setChecked(False)
        self.canvas.set_comparison(False)
        self._show_neutral_points()
        self._refresh()
        self._preview()
        self.window_api.show_status(f"预览取样点 {index} · 可应用或取消", module=self)

    def _cancel_neutral(self):
        if self._neutral_pending is None:
            return
        self._neutral_pending = None
        self.compare.setChecked(self._neutral_previous_compare)
        self.canvas.set_comparison(self._neutral_previous_compare)
        with QSignalBlocker(self.neutral_choice):
            self.neutral_choice.setCurrentIndex(0)
        self._show_neutral_points()
        self._refresh()
        self._preview()
        self.window_api.show_status("已取消取样预览", module=self)

    def _clear_neutral(self):
        if self._neutral_token is not None:
            self._neutral_token.cancel()
            self._neutral_token = None
            self.window_api.finish_progress("已取消推荐取样", module=self, phase=NEUTRAL_PHASE)
        if self._neutral_pending is not None:
            self.compare.setChecked(self._neutral_previous_compare)
            self.canvas.set_comparison(self._neutral_previous_compare)
        self._neutral_pending = None
        self._neutral_points = []
        with QSignalBlocker(self.neutral_choice):
            self.neutral_choice.clear()
        self.canvas.set_anchor_points([])

    @history_edit("应用中性灰取样", scope="photo")
    def _apply_neutral(self):
        if self._neutral_pending is None:
            return
        self._checkpoint(self.capture_photo_history())
        self.white = self._preview_white()
        self._neutral_pending = None
        with QSignalBlocker(self.neutral_choice):
            self.neutral_choice.setCurrentIndex(0)
        self._show_neutral_points()
        self._sync_controls()
        self._refresh()
        self._preview()
        self.window_api.show_status("已应用中性灰取样", module=self)
        self.window_api.changed()

    def _color_blocked(self):
        if self.mode >= 2 or not self.current:
            return False
        try:
            return is_non_srgb(color_info(self.current).profile)
        except (OSError, ValueError):
            return False

    def _convert_srgb(self):
        source = self.current
        if not self._color_blocked() or source in self._converting:
            return
        parent = self.window_api.work_cache() / "srgb"
        self._converting.add(source)
        self._refresh()
        generation = self._generation

        def work():
            import uuid

            info = color_info(source)
            parent.mkdir(parents=True, exist_ok=True)
            target = parent / f"{Path(source).stem[:80]}_sRGB_{uuid.uuid4().hex[:12]}.tif"
            token = CancellationToken("qt-darkroom-srgb", 1)

            def progress(done, message):
                self._signals.progress.emit((generation, done, 100, message))

            return write_color_tiff(source, target, lambda rgb, *_: transform_srgb(rgb, info.profile),
                                    token, progress, info=info)

        self.window_api.show_progress("正在转换为 sRGB 16 位副本…", 0, 0, module=self)
        self._start_operation(("srgb", source), work)

    def _make_starless(self):
        from star_reduction import separate_stars_atomic

        source = self.current
        if not source or source in self._separating:
            return
        registry = self.window_api.registry
        siril = registry.resolve("siril")
        starnet = registry.resolve("starnet")
        # Use the shared license dialog. Closing it still allows the built-in
        # method and never records consent for the separately installed tool.
        method = "auto" if starnet is not None and self.winter._preflight(starnet) else "math"
        self._separating.add(source)
        self._refresh()
        destination = self.window_api.work_cache()
        generation = self._generation

        def progress(done, message):
            self._signals.progress.emit((generation, done, 100, message))

        self.window_api.show_progress(f"正在分离星点 · {Path(source).name}", 0, 0, module=self)
        self._start_operation(("separate", source), lambda: separate_stars_atomic(
            source, destination, siril=siril, starnet=starnet, method=method, progress=progress))

    def _send_base(self):
        if self.mode == 4 or self._color_blocked() or not self.can_export() or self._handoff_running:
            return
        if self.mode == WINTER_MODE and self.winter._matches_result():
            existing = self.winter.result.get("image")
            if existing and Path(existing).is_file():
                self.window_api.show_status(f"已设为合成底图 · {Path(existing).name}", module=self)
                self.window_api.set_composite_base(Path(existing))
                return
        snapshot = self.export_snapshot()
        destination = self.window_api.work_cache()
        generation = self._generation
        self._handoff_running = True
        self._refresh()

        def update(done, total, message):
            self._signals.progress.emit((generation, done, total, message))

        def work():
            exported = self.export(snapshot, destination, {"tiff": True}, update)
            directory = exported["directory"] if isinstance(exported, dict) else exported
            path = self._exported_photo(directory, snapshot["mode"])
            if not path.is_file():
                raise ValueError(f"找不到处理后的 16 位 TIFF：{directory}")
            return path

        self.window_api.show_progress("正在生成合成底图…", 0, 0, module=self)
        self._start_operation("handoff", work)

    def can_workflow_base(self):
        return (self.mode != 4 and self.can_export() and
                (self.mode >= 3 or bool(self.current and Path(self.current).is_file()
                                        and not self._color_blocked())))

    @staticmethod
    def _workflow_base_recipe(snapshot, kind):
        mode = snapshot["mode"]
        if mode in (0, 1):
            paths = [snapshot["source"]]
            settings = snapshot["white" if mode == 0 else "pollution"]
        else:
            paths = snapshot["inputs"]
            settings = {2: snapshot.get("star"), 3: snapshot.get("stack"),
                        WINTER_MODE: snapshot.get("state")}[mode]
        return workflow_signature(kind, mode, settings, [_signature(path) for path in paths])

    def send_workflow_base(self, kind, existing):
        if self._handoff_running or not self.can_workflow_base():
            return
        try:
            snapshot = self.export_snapshot()
            recipe = self._workflow_base_recipe(snapshot, kind)
        except (OSError, ValueError) as error:
            self.window_api.show_error(f"无法准备精修底片：{error}", module=self)
            return
        if existing and existing.get("recipe") == recipe:
            self.window_api.accept_photo_workflow_base(existing)
            return
        if snapshot["mode"] in (0, 1):
            snapshot["inputs"] = [snapshot["source"]]
        destination = self.window_api.photo_workflow_asset_directory()
        generation = self._generation
        self._handoff_running = True
        self._refresh()
        self.window_api.update_export_action()

        def update(done, total, message):
            self._signals.progress.emit((generation, done, total, message))

        def work():
            import tifffile
            from meteor_composer_core import image_info

            exported = self.export(snapshot, destination, {"tiff": True}, update)
            directory = exported["directory"] if isinstance(exported, dict) else exported
            path = self._exported_photo(directory, snapshot["mode"])
            with tifffile.TiffFile(path) as tiff:
                page = tiff.pages[0]
                if page.dtype.name != "uint16":
                    raise ValueError("精修底片必须是 16 位 TIFF。")
                width, height = page.imagewidth, page.imagelength
            original = snapshot.get("source") or next(iter(snapshot["inputs"]), "")
            direct = kind == "single" and snapshot["mode"] in (0, 1, 2) and bool(original)
            if direct:
                try:
                    direct = tuple(image_info(Path(original))[:2]) == (width, height)
                except (OSError, ValueError):
                    direct = False
            return {"kind": kind, "developed_path": str(path), "source_path": str(original), "width": width,
                    "height": height, "developed_direct": direct, "recipe": recipe}

        self.window_api.show_progress("正在生成 16 位精修底片…", 0, 0, module=self)
        self._start_operation("workflow_base", work)

    def _preview_star(self, source):
        from meteor_cli_star import star_preview

        pair = self.starless[source]
        method, amount = self.star["method"], self.star["amount"]
        key = self._live_key()
        prior = self._live if self._live is not None and self._live.key == key else None
        if prior is None:
            self.window_api.show_progress("正在生成缩星预览…", 0, 0, module=self)

        def work():
            try:
                if prior is None:
                    frames, original, size = _star_anchors(_signature(source), _signature(pair), method)
                    live = LivePreview(key, photo_image(original), frames, size)
                else:
                    live = prior
                frame, original, size = star_preview(source, pair, method, amount, protect_ground=True)
                return (PhotoPreview(photo_image(frame[0]), *size, 16),
                        PhotoPreview(photo_image(original), *size, 16), live, None)
            except (OSError, ValueError, RuntimeError) as error:
                original = read_photo(source)
                return original, original, None, str(error)

        self._show_photo(source, work=work)

    @history_edit("重置白平衡", scope="photo")
    def _reset_white(self):
        from white_balance import reset_calibration

        self._checkpoint(self.capture_photo_history())
        self.white = reset_calibration(self.white)
        self._sync_controls()
        self._preview()
        self.window_api.changed()

    @history_edit("载入白平衡预设", scope="photo")
    def _load_preset(self):
        from white_balance import load_calibration_preset

        path, _ = QFileDialog.getOpenFileName(self, "载入校准预设", "", "校准预设 (*.json)")
        if path:
            try:
                settings = load_calibration_preset(path)
            except (OSError, ValueError) as exc:
                self.window_api.show_error(f"无法载入校准预设：{exc}")
                return
            self._checkpoint(self.capture_photo_history())
            self.white = settings
            self._sync_controls()
            self._preview()
            self.window_api.changed()

    def _save_preset(self):
        from white_balance import save_calibration_preset

        path, _ = QFileDialog.getSaveFileName(self, "保存校准预设", "", "校准预设 (*.json)")
        if path:
            try:
                save_calibration_preset(path, self.white, self.current or None)
            except (OSError, ValueError) as exc:
                self.window_api.show_error(f"无法保存校准预设：{exc}")

    def _start_gesture(self, mode):
        if self.current and not self._color_blocked() and self._shown_path == self.current and self.canvas.image_size[0]:
            self._gesture_mode = mode
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
            self.window_api.show_status("点击画面中的中性灰" if mode == "sample" else "在画面上拖动框选保护区域")

    def _cancel_gesture(self):
        self._gesture_mode = None
        self._protect_start = None
        self.canvas.unsetCursor()
        self.canvas.set_selection_rect(None)

    def _sample(self, point):
        if self._gesture_mode != "sample":
            if self.mode == 0:
                clicked = self.canvas.widget_point(point)
                for index, candidate in enumerate(self._neutral_points, 1):
                    center = self.canvas.widget_point((candidate["x"], candidate["y"]))
                    if (center - clicked).manhattanLength() <= 12:
                        self.neutral_choice.setCurrentIndex(index)
                        break
            return
        self._cancel_gesture()
        source = self.current
        settings = deepcopy(self.white)
        point_x, point_y = int(point.x()), int(point.y())
        def work():
            from white_balance import calibration_for_reference

            gains = neutral_sample(source, (point_x, point_y), settings.get("raw_baseline", "camera"))
            return source, settings, calibration_for_reference(settings, gains)

        self._run("sample", work)

    def _press_canvas(self, point, mouse_button, _modifiers):
        if self._gesture_mode == "protect" and mouse_button == Qt.MouseButton.LeftButton:
            self._protect_start = point

    def _drag_canvas(self, point, _button, _modifiers):
        if self._protect_start is not None:
            self.canvas.set_selection_rect(QRectF(self._protect_start, point).normalized())

    @history_edit("添加光污染保护区域", scope="photo")
    def _release_canvas(self, point, _button, _modifiers):
        if self._protect_start is None:
            return
        box = QRectF(self._protect_start, point).normalized()
        self._cancel_gesture()
        width, height = self.canvas.image_size
        if min(box.width(), box.height()) < 2 or min(width, height) < 2:
            return
        coordinates = [max(0., min(1., value)) for value in
                       (box.left() / width, box.top() / height, box.right() / width, box.bottom() / height)]
        regions = self.pollution["protected"]
        if len(regions) >= 100:
            self.window_api.show_status("最多可设置 100 个保护区域")
            return
        if coordinates[2] > coordinates[0] and coordinates[3] > coordinates[1]:
            self._checkpoint(self.capture_photo_history())
            regions.append(coordinates)
            self._refresh()
            self._preview()
            self.window_api.show_status(f"已添加保护区域 · 共 {len(regions)} 处", module=self)
            self.window_api.changed()

    @history_edit("清除保护区域", scope="photo")
    def _clear_protection(self):
        self._checkpoint(self.capture_photo_history())
        self.pollution["protected"] = []
        self._refresh()
        self._preview()
        self.window_api.changed()

    def handle_key(self, event):
        if self._neutral_pending is not None and event.key() == Qt.Key.Key_Escape:
            self._cancel_neutral()
            return True
        if self._gesture_mode and event.key() == Qt.Key.Key_Escape:
            self._cancel_gesture()
            return True
        return False

    def _job_progress(self, data):
        if data[0] == "winter":
            _, token, message, fraction = data
            if token is self.winter.token:
                self.winter.report_progress(message, fraction)
            return
        super()._job_progress(data)

    def _job_result(self, key, result):
        if key[0] != self._generation:
            return
        kind = key[1]
        if isinstance(kind, tuple) and kind[0] == "winter":
            self.winter.finished(kind[1], payload=result)
            return
        if isinstance(kind, tuple) and kind[0] == "winter_detail":
            self.winter.finish_detail(*kind[1:], image=result)
            return
        if isinstance(kind, tuple) and kind[0] == "neutral":
            if kind[1] is self._neutral_token:
                self._neutral_token = None
                self._neutral_points = result
                with QSignalBlocker(self.neutral_choice):
                    self.neutral_choice.clear()
                    self.neutral_choice.addItem("选择取样点预览")
                    self.neutral_choice.addItems([f"取样点 {i + 1}" for i in range(len(result))])
                self._show_neutral_points()
                message = (f"找到 {len(result)} 个取样点 · 请确认所选区域应为中性灰"
                           if result else "未找到合适参考点，可以手动取样")
                self.window_api.finish_progress(message, module=self, phase=NEUTRAL_PHASE)
                self._refresh()
            return
        if kind == "handoff":
            self._handoff_running = False
            self._refresh()
            self.window_api.show_status(f"已生成底图 · {Path(result).name}", module=self)
            self.window_api.set_composite_base(result)
            return
        if kind == "workflow_base":
            self._handoff_running = False
            self._refresh()
            self.window_api.update_export_action()
            try:
                snapshot = (self.winter.export_snapshot(background_only=True) if self.mode == WINTER_MODE
                            else self.export_snapshot())
                current = self._workflow_base_recipe(snapshot, result["kind"]) == result["recipe"]
            except (OSError, ValueError, KeyError):
                current = False
            if current:
                self.window_api.show_status("已生成 16 位精修底片", module=self)
                self.window_api.accept_photo_workflow_base(result)
            else:
                self.window_api.show_status("暗房素材或设置已变化。请重新使用精修底片。", module=self)
            return
        if isinstance(kind, tuple) and kind[0] == "srgb":
            self._install_converted_photo(kind[1], result)
            return
        if isinstance(kind, tuple) and kind[0] == "separate":
            self._install_starless_photo(kind[1], result)
            return
        if kind == ("preview", self._preview_token):
            token, source, previews = result
            if len(previews) == 4:
                preview, original, live, error = previews
                self._live = live
                super()._job_result(key, (token, source, (preview, original)))
                if self._slider_previous is not None:
                    self._paint_live()
                if error:
                    self.window_api.show_error(f"无法生成调整预览：{error}", module=self)
                elif self.mode == 2 and not self._separating:
                    self.window_api.show_status(f"缩星预览已就绪 · {Path(source).name}", module=self)
            else:
                super()._job_result(key, result)
            self._update_guides()
            return
        if key == (self._generation, "sample"):
            source, previous, settings = result
            if self.mode == 0 and self.current == source and self.white == previous:
                before = self.capture_photo_history()
                self._checkpoint(before)
                self.white = settings
                self._record_settings("应用中性灰取样", before)
                self._sync_controls()
                self._preview()
                self.window_api.show_status("已使用所选中性灰校准白平衡", module=self)
                self.window_api.changed()
            return
        super()._job_result(key, result)

    @history_edit("使用 sRGB 副本")
    def _install_converted_photo(self, source, result):
        target = str(result)
        self._converting.discard(source)
        if source in self.paths:
            self._end_slider_edit()
            self._checkpoint(self._settings_state()[:-1] + ((list(self.paths), self.current),))
            self.paths = [target if path == source else path for path in self.paths]
            self.photo_settings[target] = self.photo_settings.pop(source, {"white": {}, "pollution":
                                                                         deepcopy(POLLUTION_DEFAULTS)})
            if self.current == source:
                self.current = target
                self._clear_neutral()
                self._cancel_gesture()
                self._sync_controls()
                self._preview()
            self.window_api.show_status(f"已载入 sRGB 16 位副本 · {Path(target).name}", module=self)
            self.window_api.changed()
        self._refresh()

    @history_edit("应用去星参考图")
    def _install_starless_photo(self, source, result):
        self._separating.discard(source)
        if source in self.paths:
            self._end_slider_edit()
            self._checkpoint()
            self.starless[source] = str(result)
            self._refresh()
            if self.mode == 2 and self.current == source:
                self._preview()
            else:
                self.window_api.show_status(f"已生成无星图 · {Path(source).name}", module=self)
            self.window_api.changed()

    def _job_error(self, key, error, details):
        if key[0] != self._generation:
            return
        kind = key[1]
        if isinstance(kind, tuple) and kind[0] == "winter":
            self.winter.finished(kind[1], error=error, details=details)
            return
        if isinstance(kind, tuple) and kind[0] == "winter_detail":
            self.winter.finish_detail(*kind[1:], error=error, details=details)
            return
        if isinstance(kind, tuple) and kind[0] == "neutral":
            if kind[1] is self._neutral_token:
                self._neutral_token = None
                self.window_api.finish_progress("取样推荐未完成", module=self, phase=NEUTRAL_PHASE)
                self.window_api.show_error(f"无法推荐取样点：{error}", details, module=self)
                self._refresh()
            return
        if kind in ("handoff", "workflow_base"):
            self._handoff_running = False
            self._refresh()
            self.window_api.update_export_action()
            self.window_api.show_error(f"无法生成合成底图：{error}", details, module=self)
            return
        if isinstance(kind, tuple) and kind[0] == "srgb":
            self._converting.discard(kind[1])
            self._refresh()
            self.window_api.show_error(f"无法生成 sRGB 副本：{error}", details, module=self)
            return
        if isinstance(kind, tuple) and kind[0] == "separate":
            self._separating.discard(kind[1])
            self._refresh()
            self.window_api.show_error(f"自动分离星点未完成。可选择已有的无星图。\n{error}",
                                       details, module=self)
            return
        if key == (self._generation, "sample"):
            self.window_api.show_error(f"无法取样中性灰：{error}", details, module=self)
            return
        if self.mode == WINTER_MODE and kind == ("preview", self._preview_token):
            self.winter.preview_failed()
        super()._job_error(key, error, details)

    def can_export(self):
        if self.mode == WINTER_MODE:
            return (self.winter.ready() and self.winter.token is None and
                    (not self.winter.linear or self.winter.prepared_current))
        if self.mode < 2:
            return self._neutral_pending is None and (
                len(self.paths) > 1 or bool(self.current and Path(self.current).is_file() and not self._color_blocked()))
        if self.mode >= 3:
            return (len(self.paths) >= (2 if self.mode == 3 else 1) and
                    all(Path(path).suffix.lower() in LAB_FORMATS for path in self.paths))
        return bool(self.current and (self.mode != 2 or (self.current not in self._separating and
                    self.starless.get(self.current) and Path(self.starless[self.current]).is_file())))

    def export_description(self):
        if self.mode == WINTER_MODE:
            if self.winter.linear:
                return "按当前自然光害回融强度导出全尺寸 16 位 TIFF。"
            return "使用当前冬季银河参数导出全尺寸 16 位 TIFF，可加导 Photoshop 分层。"
        return ("每张照片使用各自的白平衡设置。",
                "根据天空背景估计指定方向的光污染，使用原始分辨率输出。",
                "用配对的原图和无星图生成缩星照片。",
                "按当前选定的堆栈方式处理全部已导入照片。",
                "生成含清晰度、背景和过曝指标的 CSV 报告。")[self.mode]

    def export_outputs(self):
        if self.mode == WINTER_MODE:
            if self.winter.linear:
                return [("tiff", "16 位 TIFF", True, True)]
            return [("tiff", "16 位 TIFF", True, True),
                    ("photoshop_layers", "Photoshop 分层 PSD/PSB", self.winter.state["photoshop"])]
        if self.mode in {0, 1}:
            single = not self._color_blocked() and Path(self.current).is_file()
            choices = [("tiff", "仅导出当前照片 · 16 位 TIFF", True)] if single else []
            return [*choices, ("batch", f"导出整组 {len(self.paths)} 张照片 · 16 位 TIFF", not single)]
        return [("report", "画质体检 CSV", True)] if self.mode == 4 else [("tiff", "16 位 TIFF", True)]

    def export_snapshot(self):
        if self.mode == WINTER_MODE:
            return self.winter.export_snapshot()
        source = self.current
        starless = self.starless.get(source)
        if self.mode in {0, 1, 3, 4}:
            inputs = self.paths
        elif self.mode == 2:
            inputs = [source, starless]
        else:
            inputs = [source]
        return {"mode": self.mode, "inputs": list(inputs), "source": source,
                "starless": starless, "white": deepcopy(self.white),
                 "pollution": deepcopy(self.pollution), "photo_settings": deepcopy(dict(self.photo_settings)),
                "star": dict(self.star), "stack": self.stack,
                "quality_precision": self.quality_precision,
                "image_size": list(self.canvas.image_size)}

    def export(self, snapshot, directory, options, progress=None, cancel_event=None):
        mode = snapshot["mode"]
        if mode == WINTER_MODE:
            return self.winter.export(snapshot, directory, options, progress, cancel_event)
        source = snapshot["source"]
        paths = snapshot["inputs"]
        destination = output_parent(str(directory), paths)
        token = (CancellationToken("qt-darkroom-export", 1, cancel_event) if cancel_event is not None else
                 CancellationToken("qt-darkroom-export", 1))
        token.raise_if_cancelled()
        exact_directory = bool(options.get("exact_directory"))
        progress = progress or (lambda *_: None)

        def update(done, message):
            progress(done, 100, message)

        if mode < 2:
            batch = bool(options.get("batch"))
            prefix = "暗房批量" if batch else ("白平衡" if mode == 0 else "光污染校正")
            folder = destination if exact_directory else new_output_dir(str(destination), paths, prefix)
            if not batch:
                info = color_info(source)
                if is_non_srgb(info.profile):
                    raise ValueError(f"请先将照片转换为 sRGB 副本：{Path(source).name}")
                self._export_color(source, folder / "result.tif", mode, snapshot, token, update, info)
                return folder
            written, failures = [], []
            for position, path in enumerate(paths):
                token.raise_if_cancelled()
                settings = snapshot["photo_settings"].get(path, {"white": {}, "pollution": POLLUTION_DEFAULTS})

                def one_update(done, message):
                    progress(position * 100 + done, len(paths) * 100, f"{Path(path).name} · {message}")

                target = folder / f"{position + 1:03d}_{Path(path).stem}.tif"
                try:
                    info = color_info(path)
                    if is_non_srgb(info.profile):
                        raise ValueError("请先转换为 sRGB 16 位副本")
                    self._export_color(path, target, mode, settings, token, one_update, info)
                except Exception as error:
                    token.raise_if_cancelled()
                    failures.append(f"{path} · {error}")
                    one_update(100, "跳过失败照片")
                else:
                    written.append(target.name)
            token.raise_if_cancelled()
            message = f"整组 TIFF · 成功 {len(written)} 张 · 失败 {len(failures)} 张"
            report = folder / BATCH_REPORT
            lines = [message, "", "成功文件", *written, "", "失败照片", *failures]
            report.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
            return {"directory": folder, "completion_message": message}
        if mode == 2:
            progress(0, 0, "正在处理缩星照片…")
            result = _run_reduction(source, snapshot["starless"], snapshot["star"]["method"],
                                    snapshot["star"]["amount"], destination, token=token,
                                    exact_directory=exact_directory,
                                    progress=lambda done, message: progress(done, 100, message))
            return Path(result["output_dir"])

        from laboratory import run_experiment

        return run_experiment(paths, destination, snapshot["stack"] if mode == 3 else "quality", token,
                              lambda done, message: progress(done, len(paths), message), allow_alpha=True,
                              exact_directory=exact_directory,
                              quality_precision=snapshot.get("quality_precision", "exact"))

    @staticmethod
    def _export_color(source, destination, mode, fields, token, update, info):
        if mode == 0:
            from white_balance import apply_lut, make_lut

            lut = make_lut(fields["white"])
            write_color_tiff(source, destination, lambda rgb, *_: apply_lut(rgb, lut), token, update,
                             baseline=fields["white"].get("raw_baseline", "camera"), info=info)
        else:
            from light_pollution import correct, estimate_prepared

            settings = fields["pollution"]
            update(0, "正在估计天空背景…")
            model = estimate_prepared(_pollution_inputs(_signature(source)).get(token), settings, token)
            write_color_tiff(source, destination, lambda rgb, shape, y: correct(rgb, settings, model, shape, (0, y)),
                             token, update, info=info)
        update(100, "已写入 16 位 TIFF")

    @staticmethod
    def _exported_photo(directory, mode):
        folder = Path(directory)
        return next(folder.glob("*_reduced_*.tif"), folder / "result.tif") if mode == 2 else folder / "result.tif"

    def export_completed(self, directory, snapshot=None):
        import csv

        if snapshot is None:
            snapshot = self.export_snapshot()
        directory = Path(directory)
        mode = snapshot["mode"]
        if mode == WINTER_MODE:
            self.winter.export_completed(directory, snapshot)
            if self.mode == WINTER_MODE:
                self._refresh()
                self._preview()
            return
        entry = {"directory": str(directory), "source": snapshot["source"], "inputs": snapshot["inputs"],
                 "settings": snapshot["star"], "starless": snapshot["starless"]}
        report = directory / BATCH_REPORT
        if report.is_file():
            with report.open(encoding="utf-8-sig") as stream:
                entry["batch_summary"] = stream.readline().strip()
        image = self._exported_photo(directory, mode)
        if image.is_file():
            entry["image"] = str(image)
        if mode == 4 and (directory / "quality.csv").is_file():
            with (directory / "quality.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.quality = {row["file"]: row for row in csv.DictReader(stream)}
        self.results[snapshot["stack"] if mode == 3 else str(mode)] = entry
        self._refresh()
        if mode in {2, 3} and self.mode == mode:
            self._preview()
        self.window_api.changed()

    def dump_state(self):
        return {"paths": self.paths, "current": self.current, "mode": self.mode,
                "photo_settings": self.photo_settings, "starless": self.starless,
                "star": self.star, "stack": self.stack, "results": self.results, "quality": self.quality,
                "quality_precision": self.quality_precision,
                "carry_white": self.carry_white, "winter": self.winter.dump_state()}

    def project_snapshot(self):
        self._publish_photo_values(self.current)
        return {**self.dump_state(), "photo_settings": self.photo_settings.version}

    def load_state(self, state):
        self._generation += 1
        slider, self._editing_slider = self._editing_slider, None
        self._slider_previous = None
        if slider is not None:
            slider.finish_edit()
        self._cancel_gesture()
        self._clear_neutral()
        self._history.clear()
        self._redo.clear()
        self._slider_previous = None
        self._live = None
        self._handoff_running = False
        self._separating.clear()
        self._converting.clear()
        self._operations.clear()
        for key, default in {"paths": [], "current": "", "mode": 0, "photo_settings": {}, "starless": {},
                             "star": {"amount": .55, "method": "local"}, "stack": "trails",
                             "results": {}, "quality": {}, "quality_precision": "exact", "carry_white": False}.items():
            setattr(self, key, deepcopy(state.get(key, default)))
        if "photo_settings" not in state and ("white" in state or "pollution" in state):
            values = {"white": state.get("white", {}),
                      "pollution": {**POLLUTION_DEFAULTS, **state.get("pollution", {})}}
            self.photo_settings = {path: deepcopy(values) for path in self.paths}
        self.winter.load_state(state.get("winter", {}))
        self._sync_empty_action()
        self._sync_controls()
        self._refresh()
        self._preview()

    def shutdown(self):
        self.winter.stop()
        if self._neutral_token is not None:
            self._neutral_token.cancel()
        self._queued_preview.stop()
        self._operations.clear()
        super().shutdown()
