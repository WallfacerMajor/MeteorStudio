"""Navigation and persisted state for the meteor photo workflow."""
import hashlib
import json

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QButtonGroup, QComboBox, QHBoxLayout, QLabel, QPushButton, QToolButton, QWidget


PHOTO_WORKFLOW = "meteor_photo_composite"
BASE_STEP, SCREENING_STEP, COMPOSE_STEP = range(3)
BASE_TYPES = (("普通底片", "single"), ("银拱全景", "panorama"))


def photo_workflow_state(data):
    if not isinstance(data, dict) or data.get("kind") != PHOTO_WORKFLOW:
        return None
    step = data.get("step", BASE_STEP)
    kind = data.get("base_kind", "single")
    raw_base = data.get("base")
    base = {}
    if isinstance(raw_base, dict):
        base = {key: raw_base[key] for key in ("kind", "developed_path", "source_path", "recipe")
                if isinstance(raw_base.get(key), str)}
        base.update({key: raw_base[key] for key in ("width", "height")
                     if type(raw_base.get(key)) is int and raw_base[key] > 0})
        base["developed_direct"] = raw_base.get("developed_direct") is True
    return {"kind": PHOTO_WORKFLOW, "step": step if type(step) is int and step in range(3) else BASE_STEP,
            "base_kind": kind if kind in ("single", "panorama") else "single",
            "base": base,
            "compose_module": "composite" if data.get("compose_module") == "composite" else "alignment",
            "linked_base_path": str(data.get("linked_base_path") or ""),
            "screening_signature": str(data.get("screening_signature") or "")}


def workflow_signature(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


class PhotoWorkflowBar(QWidget):
    stepRequested = Signal(int)
    baseKindChanged = Signal(str)
    advanceRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("photoWorkflowBar")
        self.setAccessibleName("流星照片合成工作流")
        self.setProperty("panel", True)
        self.setFixedHeight(34)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 2, 8, 2)
        row.setSpacing(6)
        title = QLabel("流星照片合成")
        title.setProperty("heading", True)
        row.addWidget(title)
        self.steps = QButtonGroup(self)
        for index, caption, name in (
                (BASE_STEP, "底片 · 暗房精修", "workflowStepBase"),
                (SCREENING_STEP, "流星筛选", "workflowStepScreening"),
                (COMPOSE_STEP, "对齐合成", "workflowStepCompose")):
            button = QToolButton()
            button.setObjectName(name)
            button.setText(caption)
            button.setCheckable(True)
            self.steps.addButton(button, index)
            row.addWidget(button)
        self.steps.idClicked.connect(self.stepRequested)
        row.addStretch(1)
        self.base_type = QComboBox()
        self.base_type.setObjectName("workflowBaseKind")
        self.base_type.setAccessibleName("底片类型")
        for caption, key in BASE_TYPES:
            self.base_type.addItem(caption, key)
        self.base_type.currentIndexChanged.connect(self._base_kind_changed)
        row.addWidget(self.base_type)
        self.advance = QPushButton()
        self.advance.setObjectName("workflowAdvance")
        self.advance.setProperty("primary", True)
        self.advance.clicked.connect(self.advanceRequested)
        row.addWidget(self.advance)
        self.hide()

    def _base_kind_changed(self):
        self.baseKindChanged.emit(self.base_type.currentData())

    def apply(self, state, *, base_ready=False, compose_ready=False, can_advance=False, busy=False):
        if state is None:
            self.hide()
            return
        step = state["step"]
        self.steps.button(step).setChecked(True)
        self.steps.button(BASE_STEP).setEnabled(not busy)
        self.steps.button(SCREENING_STEP).setEnabled(base_ready and not busy)
        self.steps.button(COMPOSE_STEP).setEnabled(compose_ready and not busy)
        with QSignalBlocker(self.base_type):
            self.base_type.setCurrentIndex(self.base_type.findData(state["base_kind"]))
        self.base_type.setVisible(step == BASE_STEP)
        self.base_type.setEnabled(not busy)
        self.base_type.setToolTip("选择已拼好的银拱照片可直接使用；PTGui 工程可在银拱全景工具中关联。")
        self.advance.setVisible(step != COMPOSE_STEP)
        self.advance.setEnabled(can_advance and not busy)
        if step == BASE_STEP:
            caption = "使用精修底片"
            hint = "处理好底片后继续到流星筛选。"
        else:
            caption = "带入对齐合成"
            hint = "保留要参与合成的流星原片后继续。"
        self.advance.setText(caption)
        self.advance.setToolTip(hint)
        self.show()
