"""Help for the Qt workbench and its current key bindings."""
from PySide6.QtWidgets import QComboBox, QDialog, QPlainTextEdit, QPushButton, QVBoxLayout

from studio_qt.shortcuts import home_shortcut, shortcut_text

WORKSPACES = {
    "home": ("通用操作",
             "在主页直接选择工作流或独立工具，再在工具里导入照片或视频。已有项目可从最近项目打开，也可把项目文件拖到主页。"
             "打开“功能与组件”可查看安装状态和兼容性检查结果。"
             "\n\nCtrl+O 打开项目，Ctrl+S 保存项目，Ctrl+Shift+S 另存项目，Ctrl+W 关闭项目。"
             "\n在工具内按 Ctrl+I 可导入素材。首次保存时输入项目名称并选择保存位置。"
             "\nCtrl+H 返回主页，Ctrl+Shift+E 打开导出。"
             "\nCtrl+0 适合窗口，Ctrl+1 按原始像素查看；合成中的 Ctrl+1 用于切换视图。"),
    "screening": ("筛片",
                  "导入连续照片后开始分析。详细筛选和点击列表表头只改变照片浏览顺序与显示范围。"
                  "\n\n在预览区按 P 保留照片，X 排除照片，U 恢复自动判断，N 下一张待复核。"
                  "\n在预览区按 1 确认选中轨迹，2 排除选中轨迹，0 清除判断。按住 Ctrl 或 Shift 可选多条候选。"
                  "\nDelete 清除选中的候选。可在高级中隐藏候选标记或查看原图精细预览。"),
    "alignment": ("对齐",
                  "逐张对齐用于流星合成。选择对齐参考图和流星原片；缺少参考图 EXIF 时填写实际焦距。"
                  "完成后可检查待复查照片，保留原片作创意放置，或丢弃该项。"
                  "\n\n整组 PTGui 控制点用于接片。载入一组照片或已有工程，无需指定参考图。查看分组和未连接照片，"
                  "再在 PTGui 打开输出工程。移除原有控制点只影响输出副本。"),
    "composite": ("合成",
                  "选择底图和流星照片，再检查蒙版、移动流星并导出。"
                  "\n\nV 移动和变换，B 画笔，E 橡皮擦，R 框选区域清理，P 或 G 手型平移。"
                  "\nCtrl+1 素材，Ctrl+2 干净底图，Ctrl+3 融合，Ctrl+4 来源。"
                  "\nF 适合窗口，+ / - 缩放。移动工具下按方向键微移所选流星，Shift 加大步长，Delete 删除。"
                  "\n\n银拱合成可交替在原片与底图点选四对或更多对应亮星。定位后检查流星落点，"
                  "可导出 16 位 TIFF、黑底流星层和 Photoshop 可编辑图层。"),
    "darkroom": ("暗房",
                 "先打开照片，再选择白平衡、光污染或其他暗房工具。"
                 "\n\n白平衡可从中性灰推荐点开始，在预览中确认颜色后再应用。"
                 "跨照片重用校准时，可保存设备预设或为下一张沿用。整组材料可一起导出 TIFF。"
                 "\n\n快速出图可载入单张已显影照片或至少 3 张同机位 Sony ARW。选好输出位置后，点击“快速出图”自动增强冬季银河并导出 16 位 TIFF。"),
    "live_video": ("实拍视频",
                   "导入实拍录像后识别或手动添加流星。使用候选筛选与排序复核，"
                   "在原片与成片预览间切换，设置流星与非流星段的速度，再导出片段、合集或变速成片。"
                   "\n\n按 E 入选流星片段，Q 排除或恢复片段，N 跳到下一条待复核候选。"
                   "\nH 切换定位框，空格播放或暂停；← / → 优先切换候选，无可切换时可在暂停状态逐帧移动。"
                   "\n输入框、下拉框和时间轴会优先处理自身按键。"),
    "timelapse_video": ("延时视频",
                  "导入延时录像后选择流星事件，对流星层手绘或擦除蒙版，再预览和导出。"
                  "\n\n在预览画布上按 B 选画笔，E 选橡皮擦。拖动时按住 Alt 临时切换画笔与橡皮擦。"
                  "\n按住 H 临时隐藏蒙版，[ / ] 缩小或放大当前工具，Delete 删除选中流星的整个蒙版。"
                  "\nCtrl+Z 撤销，Ctrl+Shift+Z 或 Ctrl+Y 重做。1 原视频帧，2 流星层，3 融合效果。"
                  "\n输入框和下拉框会优先处理自身按键。"),
}

PANEL_HELP = (
    "\n\n胶片带标注"
    "\n胶片带聚焦时，P 设选用旗标、X 设拒绝旗标、U 清除旗标，0 清除星级、1–5 设置星级。"
    "\n6 红、7 黄、8 绿、9 蓝，再按同键清除。右键可设紫色或清除颜色。单选时加 Shift 标注后前进。"
    "\n点击卡片下方的标签文字编辑，按 Enter 或点到其他位置提交，按 Esc 取消。"
    "\n\n工作区布局"
    "\nCtrl+B / F7 切换左栏，Ctrl+Alt+B / F8 切换右栏，Ctrl+J / F6 切换胶片带。"
    "\n点击左侧工具栏的「日志」或 Ctrl+L 打开与收起运行日志，拖动右侧分隔线调整宽度。"
    "\nTab 收起或恢复两侧面板，Shift+Tab 收起或恢复左、右和底部面板。"
    "\n点击边缘三角展开或收起。拖动侧栏分隔线调整宽度，继续向外拖可收起，"
    "上下拖动胶片带顶部分隔线调整缩略图大小。双击分隔线恢复默认尺寸。"
    "\n在「视图」菜单可重置当前工作区布局。"
    "\n\n操作历史"
    "\nCtrl+Z 撤销上一步，Ctrl+Shift+Z 或 Ctrl+Y 重做。跨工作区的操作会切到相应工作区。"
    "\nCtrl+Alt+H 或「视图 → 操作历史」打开或收起当前工作区的浮窗。拖动标题栏移动浮窗。"
    "点击能单独恢复的步骤跳转。遇到其他工作区的操作，请用全局撤销或重做逐步返回。"
)


class WorkspaceHelpDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("workspaceHelpDialog")
        self.setWindowTitle("工作区帮助与快捷键")
        self.resize(580, 395)
        layout = QVBoxLayout(self)
        self.workspace = QComboBox()
        self.workspace.setAccessibleName("帮助工作区")
        for key, (title, _) in WORKSPACES.items():
            self.workspace.addItem(title, key)
        layout.addWidget(self.workspace)
        self.guide = QPlainTextEdit()
        self.guide.setReadOnly(True)
        layout.addWidget(self.guide, 1)
        close = QPushButton("关闭帮助")
        close.clicked.connect(self.hide)
        layout.addWidget(close)
        self.workspace.currentIndexChanged.connect(self._display)
        self._display()

    def choose_workspace(self, name):
        self.workspace.setCurrentIndex(max(0, self.workspace.findData(name)))

    def _display(self, *_):
        text = WORKSPACES[self.workspace.currentData()][1] + PANEL_HELP
        self.guide.setPlainText(shortcut_text(text.replace("Ctrl+H 返回主页", f"{home_shortcut()} 返回主页")))
