"""Winter Milky Way development inside the darkroom inspector."""
from __future__ import annotations

import json
from copy import deepcopy
from math import ceil, floor
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QHBoxLayout, QSizePolicy, QTextBrowser, QVBoxLayout, QWidget)

import winter_one_click as winter
from background_tasks import CancellationToken
from output_paths import validate_output_parent
from studio_qt.modules.workflow_widgets import (PhotoPreview, button, discover_paths, filter_for, label, section,
                                                show_folder)
from studio_qt.widgets.parameter_slider import ParameterSlider
from studio_qt.widgets.photo_canvas import photo_image


WINTER_MODE = 5
WINTER_PHASE = "快速出图"
DETAIL_MARGIN = 64
DEVELOPED = winter.DEVELOPED_SUFFIXES
TIFF = frozenset({".tif", ".tiff"})
RAW = winter.RAW_SUFFIXES
STYLES = (("natural", "自然（默认）"), ("clear", "清透暗夜（突出流星）"), ("winter", "冬季银河"), ("depth", "立体"),
          ("nebula", "星云"), ("dynamic", "高动态"), (winter.LINEAR_STYLE, "冬季星空 · 线性堆栈"),
          ("loaded", "已载入参数"))
RENDER_CONTROLS = (
    ("strength", "整体强度", 70), ("sky_exposure", "自动夜空曝光", 80), ("sky_balance", "光害柔衡", 32),
    ("glow", "亮星柔焦", 14), ("galaxy", "银河强度", 58),
    ("galaxy_broad", "银河大结构", 50), ("galaxy_detail", "银河细节", 50),
    ("galaxy_hue", "银河色相", 50), ("galaxy_saturation", "银河饱和度", 50),
    ("galaxy_transition", "银河过渡", 50), ("emission", "星云强度", 35),
    ("emission_reach", "星云范围", 35), ("emission_hue", "星云色相", 50),
    ("emission_saturation", "星云饱和度", 50), ("emission_transition", "星云过渡", 50),
    ("stars", "星点强度", 50), ("ground_blend", "交界平滑过渡", 0),
)
PREP_CONTROLS = (("transition", "枝缝天空过渡", 100), ("ground_denoise", "地景降噪", 80))
GRADIENT_CONTROLS = (
    ("exposure", "压暗曝光", -200, 50, -60, 100, 2, " EV", True),
    ("temp", "色温中和", -50, 50, 0, 1, 0, "", True),
    ("feather", "渐变羽化", 0, 100, 65, 1, 0, "%", False),
)
LEGACY_CONTROLS = frozenset({"sky_balance", "galaxy_hue", "galaxy_saturation"})


def _defaults():
    return dict(sources=[], selected="", output="", starless="", ground_mask="", style=winter.DEFAULT_STYLE, settings=None,
                parameters="", overrides={}, transition=100, ground_denoise=80, photoshop=False, result={},
                stack_project="", lcp="", linear_recipe="")


def _named(widget, name):
    widget.setObjectName(name)
    return widget


def _summary_label():
    summary = label("", muted=True)
    summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return summary


def _summary(summary, text, tooltip=""):
    summary.setText(summary.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, 225))
    summary.setToolTip(tooltip or text)


def _settings(state, source=None):
    if _linear(state):
        return winter.linear_settings(state["overrides"])
    values = state["settings"]
    if state["style"] == "loaded" and values is not None:
        if source and state["parameters"] and any(values.get(key) for key in ("masks", "points")):
            values = winter.load_settings(state["parameters"], source)
    else:
        values = winter.preset_settings(state["style"])
    return winter.render_settings(values, state["overrides"])


def _prepare_key(state):
    if _linear(state):
        return (winter.LINEAR_STYLE, tuple(state["sources"]), state["stack_project"],
                state["lcp"], state["linear_recipe"])
    return (tuple(state["sources"]), state["starless"], state.get("ground_mask", ""),
            state["transition"] if not state["starless"] else None,
            state["ground_denoise"] if not state["starless"] else None)


def _linear(state):
    return bool(state.get("stack_project") or state["style"] == winter.LINEAR_STYLE)


def _file_caption(path, missing):
    return Path(path).name if path else missing


class WinterPanel(QWidget):
    exposureReady = Signal(int, object)
    gradientReady = Signal(int, object, object)

    def __init__(self, darkroom):
        super().__init__(darkroom)
        self.darkroom = darkroom
        self.window = darkroom.window_api
        self.state = _defaults()
        self.session = winter.WinterSession()
        self.prepared = None
        self.prepared_key = None
        self.token = None
        self._quick_request = None
        self._gradient_analysis = None
        self._gradient_auto_request = None
        self._slider_before = {}
        self._syncing = False
        self._preview_revision = 0
        self.exposureReady.connect(self._show_exposure, Qt.ConnectionType.QueuedConnection)
        self.gradientReady.connect(self._receive_gradient, Qt.ConnectionType.QueuedConnection)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.timeout.connect(self._refresh_detail)
        self._build()
        canvas = self.darkroom.canvas
        canvas.gradientMoved.connect(self._move_gradient)
        canvas.zoomChanged.connect(self._queue_linear_detail)
        canvas.horizontal_bar.valueChanged.connect(self._queue_linear_detail)
        canvas.vertical_bar.valueChanged.connect(self._queue_linear_detail)

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.choose_sources = _named(button("选择素材…", self._choose_sources), "winterChooseSources")
        self.sources_label = _summary_label()
        layout.addWidget(self.choose_sources)
        layout.addWidget(self.sources_label)
        self.choose_output = _named(button("选择输出位置…", self._choose_output), "winterChooseOutput")
        self.output_label = _summary_label()
        layout.addWidget(self.choose_output)
        layout.addWidget(self.output_label)
        self.style = _named(QComboBox(), "winterStyle")
        self.style.setAccessibleName("成片风格")
        for key, title in STYLES:
            self.style.addItem(title, key)
        self.style.currentIndexChanged.connect(self._set_style)
        style_row = QHBoxLayout()
        self.style_caption = label("成片风格")
        style_row.addWidget(self.style_caption)
        style_row.addWidget(self.style, 1)
        layout.addLayout(style_row)
        self.run_status = label("", muted=True, wrap=True)
        self.run_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.run_status)
        self.sliders = {}
        self._slider_rows = {}
        linear_tooltips = {
            "lp_reblend": "数值越低，越压低大范围的地平线光晕。",
            "nebula_strength": "加强银河和弥散星云的细节，0% 关闭该增强。",
            "star_reduction": "收敛中弱星点，保护明亮星点的星核和色彩。0% 关闭缩星。",
        }
        for key, (default, caption) in winter.LINEAR_ADJUSTMENTS.items():
            slider = ParameterSlider(0, 100, default, suffix="%")
            slider.setToolTip(linear_tooltips[key])
            self._add_slider(layout, key, caption, slider)
        self.lens_header, lens = section(layout, "镜头校正")
        self.choose_lcp = _named(button("选择镜头配置…", self._choose_lcp), "winterChooseLcp")
        self.clear_lcp = _named(button("恢复自动匹配", lambda: self._set_lcp("")), "winterClearLcp")
        lens.addWidget(self.choose_lcp)
        lens.addWidget(self.clear_lcp)
        self.lcp_label = _summary_label()
        lens.addWidget(self.lcp_label)
        self.choose_recipe = _named(button("载入镜头参数…", self._choose_linear_recipe), "winterChooseRecipe")
        self.clear_recipe = _named(button("清除镜头参数", lambda: self._set_linear_recipe("")), "winterClearRecipe")
        lens.addWidget(self.choose_recipe)
        lens.addWidget(self.clear_recipe)
        self.recipe_label = _summary_label()
        lens.addWidget(self.recipe_label)
        self.gradient_header, gradient = section(layout, "光害渐变滤镜")
        self.gradient_header.setObjectName("winterGradient")
        self.gradient_header.toggled.connect(self.update_gradient_handles)
        self.gradient_enabled = _named(QCheckBox("启用滤镜"), "winterGradientEnabled")
        self.gradient_enabled.toggled.connect(self._set_gradient_enabled)
        gradient.addWidget(self.gradient_enabled)
        self.gradient_auto = _named(button("自动定位光害", self._locate_gradient), "winterGradientAuto")
        self.gradient_auto.setToolTip("在开阔夜空内寻找光害较亮的位置并放置渐变")
        gradient.addWidget(self.gradient_auto)
        self.gradient_drag = _named(button("画布拖拽渐变", self.update_gradient_handles), "winterGradientDrag")
        self.gradient_drag.setCheckable(True)
        self.gradient_drag.setToolTip("拖动实心起点或空心终点，可调渐变方向和覆盖范围")
        gradient.addWidget(self.gradient_drag)
        for key, caption, low, high, default, scale, decimals, suffix, signed in GRADIENT_CONTROLS:
            slider = ParameterSlider(low, high, default, scale=scale, decimals=decimals,
                                     suffix=suffix, signed=signed)
            self._add_slider(gradient, f"lp_gradient.{key}", caption, slider)
        self.advanced, controls = section(layout, "精细调整")
        self.advanced.setObjectName("winterAdvanced")
        self.load_parameters = _named(button("载入 R10 参数…", self._load_parameters), "winterLoadParameters")
        self.parameters_label = _summary_label()
        controls.addWidget(self.load_parameters)
        controls.addWidget(self.parameters_label)
        self.choose_starless = _named(button("配对去星图…", self._choose_starless), "winterChooseStarless")
        self.clear_starless = _named(button("取消配对", lambda: self._set_pair("")), "winterClearStarless")
        pair = QHBoxLayout()
        pair.addWidget(self.choose_starless, 1)
        pair.addWidget(self.clear_starless)
        controls.addLayout(pair)
        self.pair_label = _summary_label()
        controls.addWidget(self.pair_label)
        self.choose_ground = _named(button("配对地景保护图…", self._choose_ground), "winterChooseGround")
        self.choose_ground.setToolTip("选择与底图同尺寸的灰度 TIFF，白色指示需保护的地景。")
        self.clear_ground = _named(button("清除保护图", lambda: self._set_ground("")), "winterClearGround")
        ground = QHBoxLayout()
        ground.addWidget(self.choose_ground, 1)
        ground.addWidget(self.clear_ground)
        controls.addLayout(ground)
        self.ground_label = _summary_label()
        controls.addWidget(self.ground_label)
        self.scope = _named(QComboBox(), "winterScope")
        self.scope.addItem("自动识别天空", "auto")
        self.scope.addItem("整图（包含地景）", "full")
        self.scope.currentIndexChanged.connect(self._set_scope)
        controls.addWidget(label("增强范围"))
        controls.addWidget(self.scope)
        self.photoshop = _named(QCheckBox("同时导出 Photoshop 分层"), "winterPhotoshop")
        self.photoshop.toggled.connect(lambda enabled: self._edit("Photoshop 分层输出", photoshop=enabled)
                                      if not self._syncing else None)
        controls.addWidget(self.photoshop)
        self.prep_header, prep = section(controls, "RAW 地景融合")
        for key, caption, default in RENDER_CONTROLS + PREP_CONTROLS:
            parent = prep if key in {"transition", "ground_denoise"} else controls
            high = 50 if key == "stars" else 100
            slider = ParameterSlider(0, high, default, suffix="%")
            self._add_slider(parent, key, caption, slider)
            if key == "sky_balance":
                slider.setToolTip("减淡天空泛光和偏色，轻提有暗角迹象的天空角落。")
            if key == "sky_exposure":
                slider.setToolTip("根据开阔天空的亮度自动压暗或提亮，保护地景和亮部。设为 0 可关闭。")
            if key == "glow":
                slider.setToolTip("为原图中的亮星增加柔和星晕。设为 0 可关闭。")
            if key == "ground_blend":
                slider.setToolTip("平滑天空和地景交界的明暗过渡。设为 0 可关闭。")
            if key == "sky_exposure":
                self.exposure_status = _summary_label()
                self.exposure_status.setObjectName("winterExposureStatus")
                self.exposure_status.hide()
                parent.addWidget(self.exposure_status)
        self.run = _named(button("快速出图", self.start, primary=True), "winterRun")
        self.open_file = _named(button("打开成片", self._open_file), "winterOpenFile")

    def _add_slider(self, layout, key, caption, slider):
        _named(slider, "winter_" + key.replace(".", "_"))
        slider.setAccessibleName(caption)
        row = QWidget()
        body = QVBoxLayout(row)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        caption_label = label(caption)
        slider.set_reset_label(caption_label)
        body.addWidget(caption_label)
        controls = QHBoxLayout()
        controls.addWidget(slider, 1)
        controls.addWidget(slider.readout)
        body.addLayout(controls)
        layout.addWidget(row)
        slider.valueChanged.connect(lambda value: self._slider_value(key, value))
        slider.editStarted.connect(lambda: self._slider_before.setdefault(key, self.dump_state()))
        slider.editFinished.connect(lambda: self._finish_slider(key))
        self.sliders[key] = slider
        self._slider_rows[key] = row

    @property
    def active(self):
        return self.darkroom.mode == WINTER_MODE

    @property
    def sources(self):
        return self.state["sources"]

    @property
    def selected(self):
        return self.state["selected"]

    @property
    def raw(self):
        return bool(self.sources and Path(self.sources[0]).suffix.lower() in RAW)

    @property
    def stacked_raw(self):
        return self.raw and len(self.sources) >= 3

    @property
    def linear(self):
        return _linear(self.state)

    @property
    def prepared_current(self):
        return self.prepared is not None and self.prepared_key == _prepare_key(self.state)

    @property
    def result(self):
        return self.state["result"]

    def dump_state(self):
        return deepcopy(self.state)

    def load_state(self, state):
        self.stop()
        self._slider_before.clear()
        sources = self.sources
        self.state = {**_defaults(), **deepcopy(state)}
        if self.sources != sources:
            self.session = winter.WinterSession()
        if self.selected not in self.sources or (self.selected and not Path(self.selected).is_file()):
            self.state["selected"] = next((path for path in self.sources if Path(path).is_file()), "")
        if _prepare_key(self.state) != self.prepared_key:
            self.prepared = self.prepared_key = None
        self.refresh()

    def stop(self):
        self._preview_timer.stop()
        self._detail_timer.stop()
        self._preview_revision += 1
        self._cancel_quick_preview()
        self._gradient_auto_request = None
        self.darkroom.canvas.set_gradient_handles()
        token, self.token = self.token, None
        if token:
            token.cancel()
            self.window.finish_progress(module=self.darkroom, phase=WINTER_PHASE)

    def ready(self):
        return bool(self.sources and all(Path(path).is_file() for path in self._inputs(self.state))
                    and (not self.linear or all(Path(self.state[key]).is_file()
                                               for key in ("lcp", "linear_recipe") if self.state[key]))
                    and (not self.raw or len(self.sources) == 1 or len(self.sources) >= 3))

    def status_message(self):
        if self.token:
            return self.run_status.text()
        if self.sources and not self.ready():
            return "请检查素材文件是否存在"
        if not self.sources:
            return "请选择一张照片、至少 3 张同机位 RAW，或已有的 Siril 冬季堆栈。"
        if self.linear and not self.prepared_current:
            return "点击处理线性堆栈，完成后可调整光害、银河星云和星点。"
        if not self.state["output"]:
            return self._preview_status("请选择输出位置。")
        if self.result and self._matches_result() and Path(self.result["image"]).is_file():
            warnings = self.result.get("warnings", ())
            return "成片已保存 · 16 位 TIFF" + ("\n" + "\n".join(warnings) if warnings else "")
        if self.result:
            return "参数已更改 · 可再次出图"
        if self.linear:
            return "预览已就绪 · 可调整画面或导出 16 位 TIFF"
        return self._preview_status("已就绪 · 点击快速出图")

    def _preview_status(self, message):
        if not self.linear and not self.prepared_current and not self.state["starless"]:
            return f"快速预览 · {message}"
        return message

    def _matches_result(self, state=None):
        state = self.state if state is None else state
        saved = state["result"].get("configuration", {})
        return {"ground_mask": "", "stack_project": "", "lcp": "", "linear_recipe": "", **saved} == self._configuration(state)

    @staticmethod
    def _configuration(state):
        configuration = {**{key: state[key] for key in ("sources", "starless", "style", "settings", "overrides",
                                                        "transition", "ground_denoise")},
                         **{key: state.get(key, "") for key in ("ground_mask", "stack_project", "lcp", "linear_recipe")}}
        if _linear(state):
            configuration["linear_adjustments"] = _settings(state)
        return configuration

    def refresh(self):
        state, busy = self.state, self.token is not None
        linear = self.linear
        self._syncing = True
        try:
            self.style.setCurrentIndex(self.style.findData(state["style"]))
            loaded = self.style.model().item(self.style.findData("loaded"))
            loaded.setEnabled(state["settings"] is not None)
            self.style.model().item(self.style.findData(winter.LINEAR_STYLE)).setEnabled(self.stacked_raw)
            self.style.setVisible(not state["stack_project"])
            self.style_caption.setVisible(not state["stack_project"])
            self.style.setEnabled(not busy)
            self.photoshop.setChecked(state["photoshop"])
            self.photoshop.setEnabled(not busy)
            values = winter.preset_settings() if linear else _settings(state)
            linear_values = _settings(state) if linear else {}
            self.scope.setCurrentIndex(self.scope.findData(values["scope"]))
            self.scope.setEnabled(not busy)
            gradient = values["lp_gradient"]
            self.gradient_enabled.setChecked(gradient["enabled"])
            modern = values.get("processing_version", 1) >= 2
            for key, slider in self.sliders.items():
                linear_slider = key in winter.LINEAR_ADJUSTMENTS
                self._slider_rows[key].setVisible(linear if linear_slider else
                                                  not linear and (not modern or key not in LEGACY_CONTROLS))
                if linear_slider:
                    slider.setEnabled(not busy and self.prepared_current)
                    default = linear_values.get(key, slider.default)
                elif key.startswith("lp_gradient."):
                    slider.setEnabled(not busy and gradient["enabled"])
                    default = gradient[key.split(".")[1]] * slider.scale
                else:
                    slider.setEnabled(not busy)
                    default = state.get(key, values.get(key, slider.default))
                if key == "stars":
                    slider.setMaximum(50 if modern else 100)
                if key == "glow" and not values["glow_enabled"]:
                    default = 0
                with QSignalBlocker(slider):
                    slider.setValue(round(default))
                slider.refresh_readout()
        finally:
            self._syncing = False
        self.choose_sources.setEnabled(not busy)
        self.choose_output.setEnabled(not busy)
        for header, visible in ((self.gradient_header, not linear), (self.advanced, not linear),
                                (self.lens_header, linear)):
            header.setVisible(visible)
            if not visible:
                header.setChecked(False)
        self.choose_lcp.setEnabled(not busy)
        self.clear_lcp.setVisible(bool(state["lcp"]))
        self.clear_lcp.setEnabled(not busy)
        if linear and self.prepared_current:
            flat = self.prepared.diagnostics.get("flat", {})
            profile_path = flat.get("path", "")
            _summary(self.lcp_label, _file_caption(profile_path, "已按画面估算镜头暗角"), profile_path)
        else:
            _summary(self.lcp_label, _file_caption(state["lcp"], "按照片的镜头信息匹配"), state["lcp"])
        self.choose_recipe.setVisible(bool(state["stack_project"]))
        self.choose_recipe.setEnabled(not busy)
        self.clear_recipe.setVisible(bool(state["linear_recipe"]))
        self.clear_recipe.setEnabled(not busy)
        self.recipe_label.setVisible(bool(state["linear_recipe"]))
        _summary(self.recipe_label, _file_caption(state["linear_recipe"], ""), state["linear_recipe"])
        self.load_parameters.setEnabled(not busy)
        can_pair = bool(self.selected and Path(self.selected).is_file() and not self.raw and not busy)
        self.choose_starless.setEnabled(can_pair)
        self.clear_starless.setVisible(bool(state["starless"]))
        self.clear_starless.setEnabled(not busy)
        self.choose_ground.setVisible(not self.raw)
        self.choose_ground.setEnabled(can_pair)
        self.clear_ground.setVisible(not self.raw and bool(state["ground_mask"]))
        self.clear_ground.setEnabled(not busy)
        self.ground_label.setVisible(not self.raw and bool(state["ground_mask"]))
        self.prep_header.setVisible(self.stacked_raw)
        if not self.stacked_raw:
            self.prep_header.setChecked(False)
        prepare_only = linear and not self.prepared_current
        self.run.setEnabled(self.ready() and (prepare_only or bool(state["output"])) and not busy)
        self.run.setText("正在处理…" if busy else "处理线性堆栈" if prepare_only else
                         "导出 16 位 TIFF" if linear else "快速出图")
        result = state["result"].get("image")
        self.open_file.setVisible(self.active and bool(result and Path(result).is_file()))
        warnings = state["result"].get("warnings", ()) if self._matches_result() else ()
        self.run_status.setVisible(busy or bool(warnings))
        if not busy:
            self.run_status.setText("\n".join(warnings))
        _summary(self.sources_label,
                  ("Siril 冬季堆栈" if state["stack_project"] else
                   f"{len(self.sources)} 张同机位 RAW" if self.stacked_raw else _file_caption(self.selected, "")),
                  state["stack_project"] or "\n".join(self.sources))
        self.sources_label.setVisible(bool(self.selected))
        _summary(self.output_label, state["output"])
        self.output_label.setVisible(bool(state["output"]))
        _summary(self.parameters_label, _file_caption(state["parameters"], "可载入独立版参数"))
        _summary(self.pair_label, _file_caption(state["starless"], "自动去星（优先 StarNet2，未安装则用内置数学去星）"), state["starless"])
        _summary(self.ground_label, _file_caption(state["ground_mask"], ""), state["ground_mask"])
        self.choose_output.setToolTip(state["output"])
        self.run.setToolTip("" if self.run.isEnabled() else self.status_message())
        self._refresh_gradient_buttons()
        self.update_gradient_handles()

    def _edit(self, caption, *, preview=False, **changes):
        if self.token:
            return
        before = self.dump_state()
        self.state.update(changes)
        if before == self.state:
            return
        self.darkroom._refresh()
        self._record(caption, before)
        if preview:
            self.preview()

    def _record(self, caption, before):
        self.window.record_history(self.darkroom, caption, before, self.dump_state(), self._restore)
        self.window.changed()
        if self.active and self.token is None:
            self.darkroom._show_workflow_status()

    def _restore(self, state):
        self.load_state(state)
        self.darkroom._sync_controls()
        self.darkroom._refresh()
        if self.active:
            self.preview()

    def _choose_sources(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择星空底图素材", self.selected,
                                                filter_for(DEVELOPED | RAW | {".json"}, "照片或 Siril 冬季堆栈") +
                                                ";;Siril 冬季堆栈 (*.json)")
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths):
        if self.token:
            return
        try:
            if len(paths) == 1:
                project = winter.stack_project_path(paths[0])
                if project.suffix.lower() == ".json" and project.is_file():
                    source = str(winter.stack_preview_path(project) or project)
                    if str(project) != self.state["stack_project"]:
                        self.prepared = self.prepared_key = None
                        self.session = winter.WinterSession()
                        self._edit("导入 Siril 冬季堆栈", stack_project=str(project), sources=[source],
                                   selected=source, starless="", ground_mask="", lcp="", linear_recipe="", result={},
                                   style=winter.LINEAR_STYLE, settings=None, parameters="", overrides={},
                                   preview=True)
                    return
            sources = discover_paths(paths, DEVELOPED | RAW)
            suffixes = {Path(path).suffix.lower() for path in sources}
            if not (len(sources) == 1 and suffixes <= (DEVELOPED | RAW) or
                    len(sources) >= 3 and suffixes <= RAW):
                raise ValueError("请选择一张照片（RAW / TIFF / JPG / PNG），或至少 3 张同机位 RAW。")
        except (OSError, ValueError) as error:
            self.window.show_error(str(error), module=self.darkroom)
            return
        if sources != self.sources or self.state["stack_project"]:
            self.prepared = self.prepared_key = None
            self.session = winter.WinterSession()
            self._edit("导入快速出图素材", sources=sources, selected=sources[0], starless="", ground_mask="", result={},
                       stack_project="", lcp="", linear_recipe="", style=winter.DEFAULT_STYLE, settings=None, parameters="",
                       overrides={}, preview=True)

    def _choose_lcp(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 Adobe 镜头校正配置", self.state["lcp"],
                                             "Adobe 镜头校正配置 (*.lcp)")
        if path:
            self._set_lcp(path)

    def _set_lcp(self, path):
        self._edit("设置冬季星空镜头校正", lcp=str(Path(path).resolve()) if path else "", preview=True)

    def _choose_linear_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入冬季堆栈镜头参数", self.state["linear_recipe"],
                                             "镜头参数 (*.json)")
        if path:
            self._set_linear_recipe(path)

    def _set_linear_recipe(self, path):
        try:
            if path:
                winter.load_linear_recipe(path, Path(self.state["stack_project"]))
        except (OSError, TypeError, ValueError) as error:
            self.window.show_error(str(error), module=self.darkroom)
            return
        self._edit("设置冬季堆栈镜头参数", linear_recipe=str(Path(path).resolve()) if path else "", preview=True)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "选择出图位置", self.state["output"])
        if path:
            self.set_output(path)

    def set_output(self, path):
        try:
            validate = winter.linear_output_parent if self.linear else validate_output_parent
            output = validate(str(path), self._inputs(self.state))
        except (OSError, ValueError) as error:
            self.window.show_error(str(error), module=self.darkroom)
            return
        self._edit("选择快速出图位置", output=str(output))

    @staticmethod
    def _inputs(state):
        if _linear(state):
            project = state["stack_project"]
            sources = state["sources"]
            return [*sources, project] if project and project not in sources else sources
        return [*state["sources"], *(state[key] for key in ("starless", "ground_mask") if state.get(key))]

    def select_photo(self, path):
        if path in self.sources and path != self.selected:
            self.state["selected"] = path
            self.darkroom.refresh_filmstrip()
            self.preview()
            self.window.remember_view()

    def _set_style(self, index):
        if self._syncing or index < 0:
            return
        self._edit("切换冬季银河风格", style=self.style.itemData(index), overrides={}, preview=True)

    def _set_scope(self, index):
        if self._syncing or index < 0:
            return
        self._edit("修改冬季银河增强范围", overrides={**self.state["overrides"], "scope": self.scope.itemData(index)},
                   preview=True)

    def _choose_starless(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择同一底图的去星图", self.selected,
                                             filter_for(TIFF, "去星 TIFF"))
        if path:
            self._set_pair(path)

    def _set_pair(self, path):
        pair = str(Path(path).resolve()) if path else ""
        if pair and (pair == self.selected or self.raw):
            self.window.show_error("请选择与当前底图相配的去星 TIFF。", module=self.darkroom)
            return
        self._edit("设置冬季银河去星图", starless=pair, preview=True)

    def _choose_ground(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择灰度地景保护图", self.state["ground_mask"] or self.selected,
                                             filter_for(TIFF, "地景保护 TIFF"))
        if path:
            self._set_ground(path)

    def _set_ground(self, path):
        mask = str(Path(path).resolve()) if path else ""
        if mask and (self.raw or mask in self._inputs(self.state) and mask != self.state["ground_mask"]):
            self.window.show_error("请选择独立的地景保护 TIFF，尺寸应与已显影底图一致。", module=self.darkroom)
            return
        self._edit("设置冬季银河地景保护图" if mask else "清除冬季银河地景保护图", ground_mask=mask, preview=True)

    def _gradient_key(self):
        prepare_key = _prepare_key(self.state)
        prepared = self.prepared if self.prepared_key == prepare_key else None
        return (prepare_key, self.selected, id(prepared) if prepared is not None else None)

    def _refresh_gradient_buttons(self):
        ready = not self.linear and self.ready() and self.token is None
        self.gradient_enabled.setEnabled(ready)
        self.gradient_auto.setEnabled(ready and self._gradient_auto_request is None)
        self.gradient_drag.setEnabled(ready and self.gradient_enabled.isChecked())

    def _edit_gradient(self, caption, **changes):
        overrides = {**self.state["overrides"], "processing_version": 2}
        overrides["lp_gradient"] = {**overrides.get("lp_gradient", {}), **changes}
        self._edit(caption, overrides=overrides, preview=True)

    def _set_gradient_enabled(self, enabled):
        if not self._syncing:
            self._edit_gradient("启用光害渐变" if enabled else "关闭光害渐变", enabled=enabled)

    def update_gradient_handles(self):
        endpoints = None
        if (self.active and self.gradient_header.isChecked() and self.gradient_drag.isChecked()
                and self.gradient_drag.isEnabled() and self.darkroom._shown_path == self.selected):
            gradient = _settings(self.state)["lp_gradient"]
            endpoints = (gradient["start_xy"], gradient["end_xy"])
            if gradient["auto"] and self._gradient_analysis and self._gradient_analysis[0] == self._gradient_key():
                endpoints = self._gradient_analysis[1] or endpoints
        self.darkroom.canvas.set_gradient_handles(endpoints)

    def _move_gradient(self, endpoints):
        if self.active and self.gradient_drag.isEnabled() and self.gradient_drag.isChecked():
            self._gradient_auto_request = None
            self._edit_gradient("移动光害渐变", auto=False, start_xy=list(endpoints[0]), end_xy=list(endpoints[1]))

    def _locate_gradient(self):
        key = self._gradient_key()
        if self._gradient_analysis and self._gradient_analysis[0] == key:
            self._apply_detected_gradient(self._gradient_analysis[1])
        else:
            self._gradient_auto_request = key
            self._refresh_gradient_buttons()
            self.preview(use_result=False)

    def _apply_detected_gradient(self, endpoints):
        if endpoints is None:
            self.window.show_status("未定位到明显的光害方向，可在画布上手动调整渐变。", module=self.darkroom)
            if self.gradient_enabled.isChecked():
                self.gradient_drag.setChecked(True)
                self.update_gradient_handles()
            return
        start, end = endpoints
        self.gradient_drag.setChecked(True)
        self._edit_gradient("自动定位光害", enabled=True, auto=True, start_xy=list(start), end_xy=list(end))
        self.update_gradient_handles()
        self.window.show_status("已定位光害 · 可拖动起点和终点微调", module=self.darkroom)

    def _receive_gradient(self, revision, key, endpoints):
        if revision != self._preview_revision or not self.active or key != self._gradient_key():
            return
        self._gradient_analysis = key, endpoints
        if self._gradient_auto_request == key:
            self._gradient_auto_request = None
            self._refresh_gradient_buttons()
            # Let the preview install its image before editing the view/settings again.
            QTimer.singleShot(0, self, lambda: self._apply_detected_gradient(endpoints)
                              if revision == self._preview_revision and self.active and not self.token else None)
        self.update_gradient_handles()

    def preview_failed(self):
        self._gradient_auto_request = None
        self._refresh_gradient_buttons()

    def _load_parameters(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入 R10 参数", self.state["parameters"], "R10 参数 (*.json)")
        if not path:
            return
        source = self.prepared.source if self.prepared and self.prepared_key == _prepare_key(self.state) else (
            self.selected if not self.raw else None)
        try:
            settings = winter.load_settings(path)
            checked = winter.load_settings(path, source) if source else settings
        except (OSError, TypeError, ValueError) as error:
            self.window.show_error(f"无法载入 R10 参数：{error}", module=self.darkroom)
            return
        self._edit("载入冬季银河 R10 参数", style="loaded", settings=checked,
                   parameters=str(Path(path).resolve()), overrides={}, preview=True)
        if (settings["masks"], settings["points"]) != (checked["masks"], checked["points"]):
            self.window.show_status("已载入全局参数。局部蒙版和中心线仅用于匹配的底图。", module=self.darkroom)

    def _slider_value(self, key, value):
        if self._syncing or self.token:
            return
        before = self.dump_state() if key not in self._slider_before else None
        if key in {"transition", "ground_denoise"}:
            self.state[key] = value
        elif key.startswith("lp_gradient."):
            slider = self.sliders[key]
            overrides = self.state["overrides"]
            overrides["lp_gradient"] = {**overrides.get("lp_gradient", {}),
                                        key.split(".")[1]: value / slider.scale}
            overrides["processing_version"] = 2
            self._preview_timer.start(150)
        else:
            self.state["overrides"][key] = value
            if key in winter.LINEAR_ADJUSTMENTS:
                if not self._preview_timer.isActive():
                    self._preview_timer.start(35)
            else:
                self._preview_timer.start(150)
        if key == "ground_blend":
            self.state["overrides"]["processing_version"] = 2
            self.refresh()
        if before is not None:
            self._record(f"调整{self.sliders[key].accessibleName()}", before)

    def _finish_slider(self, key):
        before = self._slider_before.pop(key, None)
        if before is not None:
            self._record(f"调整{self.sliders[key].accessibleName()}", before)

    def _refresh_preview(self):
        if self.active and not self.token:
            if self.linear and self.darkroom._jobs.activeThreadCount():
                self._preview_timer.start(35)
            else:
                self.preview()

    def _detail_region(self, margin=0):
        canvas = self.darkroom.canvas
        width, height = canvas.image_size
        if (self.darkroom._shown_path != self.selected or not canvas.isVisible() or
                max(width, height) <= winter.LINEAR_PREVIEW_SIDE or
                canvas.zoom * canvas.devicePixelRatioF() < 1 - 1e-6):
            return None
        visible = canvas.viewport_rect().intersected(canvas.display_rect())
        if visible.isEmpty():
            return None
        top_left = canvas.image_point(visible.topLeft())
        bottom_right = canvas.image_point(visible.bottomRight())
        x0 = max(0, floor(top_left.x()) - margin)
        y0 = max(0, floor(top_left.y()) - margin)
        x1 = min(width, ceil(bottom_right.x()) + margin)
        y1 = min(height, ceil(bottom_right.y()) + margin)
        return x0, y0, x1 - x0, y1 - y0

    def _queue_linear_detail(self):
        if self.active and self.linear and not self.token:
            region = self._detail_region()
            if region is None:
                self._detail_timer.stop()
                return
            current = self.darkroom.canvas.native_detail_rect
            if current:
                x, y, w, h = current
                a, b, width, height = region
                if x <= a and y <= b and x + w >= a + width and y + h >= b + height:
                    self._detail_timer.stop()
                    return
            if not self._detail_timer.isActive():
                self._detail_timer.start(35)

    def _refresh_detail(self):
        if not self.active or not self.linear or self.token:
            return
        region = self._detail_region(DETAIL_MARGIN)
        if region is None:
            return
        if self._preview_timer.isActive() or self.darkroom._jobs.activeThreadCount():
            self._detail_timer.start(35)
            return
        session = self.session
        if self.prepared_current:
            prepared, values = self.prepared, _settings(self.state)

            def work():
                return photo_image(session.preview_linear_detail(prepared, region, **values))
        else:
            exported = self.result.get("image")
            if not (exported and self._matches_result() and Path(exported).is_file()):
                return

            def work():
                return photo_image(session.preview_saved_linear_detail(exported, region))

        self.darkroom._run(("winter_detail", self._preview_revision, region), work)

    def finish_detail(self, revision, region, image=None, error=None, details=None):
        if (revision != self._preview_revision or not self.active or not self.linear or
                self._detail_region() is None):
            return
        if error is not None:
            self.window.show_error(f"无法显示原像素预览：{error}", details, module=self.darkroom)
            return
        self.darkroom.canvas.set_native_detail(region, image)
        self._queue_linear_detail()

    def _cancel_quick_preview(self):
        if self._quick_request is not None:
            self._quick_request[1].cancel()
            self._quick_request = None

    def _show_exposure(self, revision, report):
        if revision != self._preview_revision or not self.active:
            return
        self.exposure_status.setVisible(report is not None)
        if report is None:
            return
        p40 = report["sky_p40"]
        ev = round(report["applied_ev"], 2) or 0.
        message = "未测出开阔天空" if p40 is None else f"夜空亮度 {p40:.0%} · {ev:+.2f} EV"
        _summary(self.exposure_status, message)

    def preview(self, *, use_result=True):
        self._preview_timer.stop()
        self._detail_timer.stop()
        self._preview_revision += 1
        revision = self._preview_revision
        gradient_key = self._gradient_key()
        if self._gradient_auto_request != gradient_key:
            self._gradient_auto_request = None
        self._refresh_gradient_buttons()
        self.update_gradient_handles()
        state = self.dump_state()
        selected = self.selected
        if not selected or not Path(selected).is_file():
            self._cancel_quick_preview()
            self._show_exposure(revision, None)
            self.darkroom._show_photo("")
            return
        result = self.result
        before, after = result.get("before"), result.get("image")
        if self.linear:
            self._cancel_quick_preview()
            self._show_exposure(revision, None)
            project = state["stack_project"]
            original = selected if project and Path(selected).suffix.lower() in DEVELOPED else None
            if self.prepared_current:
                # Keep the same native canvas geometry for all mixes of the cached layers.
                prepared = self.prepared
                values = _settings(state)
                session = self.session
                region = (self._detail_region(DETAIL_MARGIN)
                          if self.darkroom.canvas.image_size == prepared.shape[::-1] else None)

                def render_linear():
                    height, width = prepared.shape
                    changed, source = session.preview_linear(prepared, **values, original=original)
                    detail = ((region, photo_image(session.preview_linear_detail(prepared, region, **values)))
                              if region else None)
                    return (PhotoPreview(photo_image(changed), width, height, 16, native_detail=detail),
                            PhotoPreview(photo_image(source), width, height, 16))

                self.darkroom._show_photo(selected, work=render_linear)
            elif use_result and self._matches_result(state) and after and Path(after).is_file():
                comparison = before if before and Path(before).is_file() else original
                self.darkroom._show_photo(selected, after, comparison=comparison)
            else:
                self.darkroom._show_photo(original or (selected if self.raw else ""))
            return
        if use_result and self._matches_result(state) and after and Path(after).is_file():
            self._cancel_quick_preview()
            self._show_exposure(revision, result.get("sky_exposure"))
            if "detected_lp_endpoints" in result:
                self._receive_gradient(revision, gradient_key, result["detected_lp_endpoints"])
            comparison = before if before and Path(before).is_file() else selected
            self.darkroom._show_photo(selected, after, comparison=comparison)
            return
        prepared = self.prepared
        if prepared is not None and self.prepared_key == _prepare_key(state):
            self._cancel_quick_preview()
            def work():
                height, width = prepared.image.model.shape
                values = _settings(state, prepared.source)
                changed = self.session.preview(prepared, values)
                original = self.session.preview(prepared, None, original=True)
                self.exposureReady.emit(revision, winter.engine.sky_exposure_report(prepared.image.model, values))
                self.gradientReady.emit(revision, gradient_key, prepared.image.model.lp_endpoints)
                return (PhotoPreview(photo_image(changed), width, height, 16),
                        PhotoPreview(photo_image(original), width, height, 16))
        else:
            pair = state["starless"] or None
            ground_mask = state["ground_mask"] or None
            source_for_settings = None if self.raw else selected
            settings = _settings(state, source_for_settings)
            session = self.session
            request = (session, selected, pair, ground_mask)
            if self._quick_request is None or self._quick_request[0] != request:
                self._cancel_quick_preview()
                self._quick_request = (request, CancellationToken("冬季银河预览", self.darkroom._generation))
            token = self._quick_request[1]

            def work():
                changed, original, width, height = session.preview_quick(
                    selected, starless=pair, ground_mask=ground_mask, settings=settings, token=token,
                    report_exposure=lambda report: self.exposureReady.emit(revision, report),
                    report_gradient=lambda endpoints: self.gradientReady.emit(revision, gradient_key, endpoints))
                return (PhotoPreview(photo_image(changed), width, height, 16),
                        PhotoPreview(photo_image(original), width, height, 16))

        self.darkroom._show_photo(selected, work=work)

    def _preflight(self, starnet):
        if starnet is None:
            return True
        try:
            license_info, accepted = winter.check_starnet(starnet)
        except (OSError, RuntimeError, ValueError) as error:
            message = "请检查 StarNet2 命令行版及其许可文件。"
            self.window.show_error(message, str(error), module=self.darkroom)
            self.window.open_settings(components=("starnet",), message=message)
            return False
        if accepted:
            return True
        dialog = QDialog(self)
        dialog.setWindowTitle("StarNet2 使用许可")
        dialog.resize(640, 450)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label("自动去星将使用本机 StarNet2。请阅读其许可。", wrap=True))
        license_text = QTextBrowser()
        license_text.setPlainText(license_info.text)
        layout.addWidget(license_text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton("同意并继续", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            winter.approve_starnet(license_info)
        except (OSError, RuntimeError, ValueError) as error:
            self.window.show_error(f"无法保存 StarNet2 许可记录：{error}", module=self.darkroom)
            return False
        return True

    def export_snapshot(self):
        state = self.dump_state()
        require = self.window.require_component_paths
        siril = starnet = None
        if self.stacked_raw and not (self.linear and self.prepared_current):
            siril, = require(("siril",), task="叠加多张 RAW", alternative="也可改用单张 RAW 或已显影照片。")
        if self.linear and not self.prepared_current:
            starnet, = require(("starnet",), task="处理线性堆栈")
        elif not self.linear and not state["starless"]:
            resolved = self.window.registry.resolve("starnet")
            starnet = resolved if resolved and Path(resolved).is_file() else None
        inputs = self._inputs(state)
        state.pop("result")
        state.pop("selected")
        state.pop("output")
        return {"mode": WINTER_MODE, "inputs": inputs, "image_size": list(self.darkroom.canvas.image_size),
                "state": state, "cache": str(self.window.work_cache() / "winter"),
                "siril": siril, "starnet": starnet}

    @staticmethod
    def _prepare_linear(snapshot, session, token, progress):
        state = snapshot["state"]
        return session.prepare_linear(state["sources"], project=state["stack_project"] or None,
                                      work_root=snapshot["cache"], lcp=state["lcp"] or None,
                                      recipe=state["linear_recipe"] or None,
                                      siril=snapshot["siril"], starnet=snapshot["starnet"],
                                      token=token, progress=progress)

    def _produce(self, snapshot, output, photoshop, token, progress, *, session=None, prepared=None):
        state = snapshot["state"]
        session = session or winter.WinterSession()
        if _linear(state):
            if prepared is None:
                prepared = self._prepare_linear(
                    snapshot, session, token, lambda message, fraction: progress(
                        message, None if fraction is None else fraction * .7))
            result = session.export_linear(
                prepared, output, **_settings(state), project=state["stack_project"] or None,
                token=token, progress=lambda message, fraction: progress(
                    message, None if fraction is None else .7 + .3 * fraction))
            return prepared, result
        prepared = session.prepare(state["sources"], work_root=snapshot["cache"],
                                   starless=state["starless"] or None, ground_mask=state.get("ground_mask") or None,
                                   transition=state["transition"],
                                   ground_denoise=state["ground_denoise"], siril=snapshot["siril"],
                                   starnet=snapshot["starnet"], token=token,
                                   progress=lambda message, fraction: progress(message, None if fraction is None
                                                                              else fraction * .7))
        values = _settings(state, prepared.source)
        result = session.export(prepared, output, values, photoshop=photoshop, token=token,
                                progress=lambda message, fraction: progress(message, None if fraction is None
                                                                           else .7 + .3 * fraction))
        return prepared, result

    def start(self):
        if not self.run.isEnabled():
            return
        dialog = self.window._export_dialog
        if dialog is not None and dialog.running:
            self.window.open_export()
            return
        state = self.state
        prepare_only = self.linear and not self.prepared_current
        try:
            validate = winter.linear_output_parent if self.linear else validate_output_parent
            output = None if prepare_only else validate(state["output"], self._inputs(state))
            snapshot = self.export_snapshot()
        except (OSError, ValueError) as error:
            self.window.show_error(str(error), module=self.darkroom)
            return
        if not self.prepared_current and not self._preflight(snapshot["starnet"]):
            return
        token = self.token = CancellationToken(WINTER_PHASE, self.darkroom._generation)
        self.report_progress("正在准备冬季银河素材…", None)
        self.darkroom._refresh()
        self.window.update_export_action()
        session = self.session
        prepared = self.prepared if self.linear and self.prepared_current else None

        def progress(message, fraction):
            self.darkroom._signals.progress.emit(("winter", token, message, fraction))

        def work():
            if prepare_only:
                configuration = snapshot["state"]
                prepared_linear = self._prepare_linear(
                    snapshot, session, token, lambda message, fraction: progress(
                        message, None if fraction is None else fraction * .9))
                progress("正在生成全画幅预览…", .9)
                source = configuration["sources"][0]
                original = source if configuration["stack_project"] and Path(source).suffix.lower() in DEVELOPED else None
                session.preview_linear(prepared_linear, **_settings(configuration), original=original)
                token.raise_if_cancelled()
                return snapshot, (prepared_linear, None)
            return snapshot, self._produce(snapshot, output, snapshot["state"]["photoshop"], token, progress,
                                           session=session, prepared=prepared)

        self.darkroom._start_operation(("winter", token), work)

    def report_progress(self, message, fraction):
        if self.token and self.token.cancelled:
            return
        self.run_status.setText(message)
        self.window.show_progress(message, round(fraction * 100) if fraction is not None else 0,
                                  100 if fraction is not None else 0, module=self.darkroom,
                                  phase=WINTER_PHASE, cancel=self.cancel)

    def cancel(self):
        if self.token and not self.token.cancelled:
            self.report_progress("正在取消快速出图…", None)
            self.token.cancel()

    def finished(self, token, payload=None, error=None, details=None):
        if token is not self.token:
            return
        self.token = None
        if payload is not None:
            snapshot, (prepared, result) = payload
            self.prepared = prepared
            self.prepared_key = _prepare_key(snapshot["state"])
            if result is None:
                self.window.finish_progress("线性堆栈已处理，可调整画面", module=self.darkroom, phase=WINTER_PHASE)
            else:
                self.install_result(result.folder, snapshot, before=prepared.source, warnings=result.warnings,
                                    sky_exposure=result.sky_exposure, detected_lp_endpoints=result.gradient_endpoints)
                self.window.finish_progress("成片已保存 · 16 位 TIFF", module=self.darkroom, phase=WINTER_PHASE)
        elif token.cancelled:
            self.window.finish_progress("已取消快速出图", module=self.darkroom, phase=WINTER_PHASE)
        else:
            self.window.finish_progress("快速出图未完成", module=self.darkroom, phase=WINTER_PHASE)
            self.window.show_error(f"快速出图失败：{error}", details, module=self.darkroom)
        self.darkroom._refresh()
        self.window.update_export_action()
        if self.active and payload is not None:
            self.preview()

    def install_result(self, directory, snapshot, *, before=None, warnings=(), sky_exposure=None,
                       detected_lp_endpoints=None):
        state = snapshot["state"]
        image = Path(directory) / "result.tif"
        if not image.is_file() or _prepare_key(self.state) != _prepare_key(state):
            return
        previous = self.dump_state()
        self.state["result"] = {
            "directory": str(directory), "image": str(image), "before": str(before or state["sources"][0]),
            "configuration": self._configuration(state), "warnings": list(warnings), "sky_exposure": sky_exposure,
            "detected_lp_endpoints": detected_lp_endpoints,
        }
        if warnings:
            self.window.show_status(" · ".join(warnings), module=self.darkroom)
        self._record("生成冬季银河成片", previous)

    def export(self, snapshot, directory, options, progress, cancel_event):
        token = (CancellationToken(WINTER_PHASE, 1, cancel_event) if cancel_event is not None else
                 CancellationToken(WINTER_PHASE, 1))
        progress = progress or (lambda *_: None)

        def report(message, fraction):
            progress(round(fraction * 100) if fraction is not None else 0,
                     100 if fraction is not None else 0, message)

        prepared = self.prepared if (_linear(snapshot["state"]) and
                                     self.prepared_key == _prepare_key(snapshot["state"])) else None
        _, result = self._produce(snapshot, directory, bool(options.get("photoshop_layers")), token, report,
                                 prepared=prepared)
        return {"directory": result.folder, "completion_message": "快速出图完成 · 16 位 TIFF"}

    def export_completed(self, directory, snapshot):
        parameters = Path(directory) / "winter_milky_way.json"
        record = json.loads(parameters.read_text(encoding="utf-8"))
        self.install_result(directory, snapshot, before=record.get("source"), sky_exposure=record.get("sky_exposure"),
                            detected_lp_endpoints=record.get("detected_lp_endpoints"))

    def _open_file(self):
        path = self.result.get("image")
        if path and Path(path).is_file():
            show_folder(path)
