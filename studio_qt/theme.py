"""The shared darkroom surfaces and typography for all Qt modules."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette


CANVAS = "#101318"
PANEL = "#181c22"
SURFACE = "#212730"
LINE = "#2b333f"
TEXT = "#e6ecf2"
MUTED = "#96a3b0"
ACCENT = "#3d7ec2"
STATE_COLORS = {"keep": "#4caf7d", "reject": "#d65c5c", "review": "#dfb05c",
                "selected": "#5aa9f0", "neutral": "#495360"}


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    family = ("Microsoft YaHei UI" if sys.platform == "win32" else
              "PingFang SC" if sys.platform == "darwin" else "Noto Sans CJK SC")
    app.setFont(QFont(family, 9))
    palette = QPalette()
    for role, color in {"Window": PANEL, "WindowText": TEXT, "Base": CANVAS,
                        "AlternateBase": SURFACE, "Text": TEXT, "Button": SURFACE,
                        "ButtonText": TEXT, "PlaceholderText": MUTED,
                        "Highlight": ACCENT, "HighlightedText": "#ffffff",
                        "ToolTipBase": SURFACE, "ToolTipText": TEXT}.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#687581"))
    app.setPalette(palette)
    icons = Path(__file__).parent / "widgets"
    stylesheet = STYLESHEET.replace("__COMBO_ARROW__", (icons / "chevron-down.svg").as_posix())
    app.setStyleSheet(stylesheet.replace("__CHECKMARK__", (icons / "checkmark.svg").as_posix()))


STYLESHEET = """
QWidget { color:#e6ecf2; }
QFrame#workbenchTop { background:#181c22; border-bottom:1px solid #2b333f; }
QLabel#workbenchBrand { font-size:15px; font-weight:700; }
QToolButton#homeButton:checked { background:#293b50; border-color:#4f9cf9; }
QToolButton#fileMenuButton, QToolButton#viewMenuButton { padding-right:14px; }
QToolButton#fileMenuButton::menu-indicator, QToolButton#viewMenuButton::menu-indicator {
  width:8px; subcontrol-position:right center;
}
QFrame#moduleBar { background:#101318; border:1px solid #2b333f; border-radius:5px; }
QToolButton[moduleTab="true"] { background:transparent; border:0; border-radius:3px; padding:4px 4px; color:#96a3b0; }
QToolButton[moduleTab="true"]:hover { background:#2a323e; color:#e6ecf2; }
QToolButton[moduleTab="true"]:checked { background:#2a323e; color:#ffffff; }
QWidget[panel="true"] { background:#181c22; }
QWidget[canvasSurface="true"] { background:#101318; }
QLabel[muted="true"] { color:#96a3b0; }
QLabel[heading="true"] { font-weight:700; }
QLabel[title="true"] { font-size:24px; font-weight:700; }
QLabel[warning="true"] { color:#edb578; }
QFrame[componentRow="true"] { border-bottom:1px solid #2b333f; }
QWidget#homeContent { background:#101318; }
QFrame#homeRail { background:#181c22; border-right:1px solid #2b333f; }
QFrame#recoveryBanner { background:#1d2734; border:1px solid #395473; border-radius:6px; }
QFrame#photoWorkflowCard, QFrame[workflowCard="true"] { background:#181c22; border:1px solid #35404d; border-radius:6px; }
QLabel#homeBrand { font-size:26px; font-weight:700; }
QLabel#homeSectionTitle { font-size:17px; font-weight:700; }
QLabel#workflowTitle, QLabel#recoveryHeading { font-weight:700; }
QPushButton[videoWorkflowAction="true"] { background:transparent; border-color:transparent; text-align:left; padding:0; font-weight:700; }
QPushButton[videoWorkflowAction="true"]:hover, QPushButton[videoWorkflowAction="true"]:focus { color:#8fbcfb; border-color:#536f8d; }
QFrame#recentProjectCard:hover { background:#212730; border-color:#536f8d; }
QFrame#recentProjectCard { background:#181c22; border:1px solid #303a47; border-radius:6px; }
QPushButton#recentOpenProject { background:transparent; border-color:transparent; text-align:left; padding-left:0; font-weight:700; }
QPushButton#recentOpenProject:hover, QPushButton#recentOpenProject:focus { color:#8fbcfb; border-color:#536f8d; }
QPushButton#pinProject { padding:0 5px; min-height:19px; }
QLabel#recentEmpty { background:#181c22; border:1px dashed #35404d; border-radius:6px; padding:17px; }
QPushButton, QToolButton, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
  color:#e6ecf2; background:#212730; border:1px solid #35404d; border-radius:4px; min-height:23px; padding:2px 7px;
}
QFrame#workbenchTop QPushButton { padding-left:4px; padding-right:4px; }
QFrame#workbenchTop QPushButton#saveProjectButton, QFrame#workbenchTop QPushButton#undoButton,
QFrame#workbenchTop QPushButton#redoButton { padding-left:2px; padding-right:2px; }
QPushButton:hover, QToolButton:hover, QComboBox:hover { background:#2a323e; border-color:#465362; }
QPushButton:pressed, QToolButton:pressed, QToolButton:checked, QPushButton:checked { background:#293b50; border-color:#5286bb; }
QPushButton[primary="true"] { background:#346fae; border-color:#4887c8; color:white; font-weight:600; }
QPushButton[primary="true"]:hover { background:#3e7fbd; }
QPushButton:disabled, QPushButton[primary="true"]:disabled, QToolButton:disabled, QComboBox:disabled { color:#74808d; background:#1d2229; border-color:#2b333f; }
QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus, QListView:focus { border-color:#5aa9f0; }
QToolButton[section="true"] { border:0; border-top:1px solid #2b333f; border-radius:0; padding:6px 3px; background:transparent; font-weight:700; }
QToolButton[section="true"]:hover { background:#212730; }
QToolButton[layoutButton="true"] { min-height:0; padding:0; background:transparent; border-color:transparent; }
QToolButton[layoutButton="true"]:checked { background:#223346; border-color:#385573; }
QToolButton[layoutButton="true"]:hover, QToolButton[layoutButton="true"]:focus { border-color:#5795cc; }
QToolButton[panelGutter="true"] { padding:0; border:0; border-radius:0; background:#1e242c; color:#b5c3d1; }
QToolButton[panelGutter="true"]:hover, QToolButton[panelGutter="true"]:focus { background:#34465a; color:#eff5fc; }
QFrame#bottomPanelHeader, QFrame#bottomPanelCollapsedBar { background:#181c22; border-top:1px solid #2b333f; }
QTabBar#bottomPanelTabs::tab {
  background:transparent; color:#a5b0bd; padding:3px 8px; border-bottom:2px solid transparent;
}
QTabBar#bottomPanelTabs::tab:selected { color:#ffffff; border-bottom-color:#5aa9f0; }
QTabBar#bottomPanelTabs::tab:hover { background:#2a323e; color:#ffffff; }
QTabBar#bottomPanelTabs::tab:disabled { color:#687581; }
QToolButton#bottomPanelCollapseButton, QToolButton#bottomPanelExpandButton, QToolButton#bottomPanelLogButton,
QPushButton#copyRuntimeLogButton, QPushButton#clearOperationHistory { min-height:16px; padding:0 4px; border:0; }
QComboBox#operationHistoryScope { min-height:18px; padding-top:0; padding-bottom:0; }
QTreeWidget#operationHistoryList::item { min-height:18px; }
QComboBox { padding-right:25px; }
QComboBox::drop-down { border:none; width:22px; }
QComboBox::down-arrow { image:url("__COMBO_ARROW__"); width:11px; height:7px; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #758394; border-radius:3px; background:#212730; }
QCheckBox::indicator:hover { border-color:#a8b6c5; }
QCheckBox::indicator:checked { image:url("__CHECKMARK__"); background:#346fae; border-color:#5894ce; }
QCheckBox::indicator:disabled { border-color:#465362; }
QCheckBox::indicator:checked:disabled { background:#30475f; }
QComboBox QAbstractItemView, QMenu { background:#212730; border:1px solid #35404d; padding:3px; }
QMenu::item { padding:5px 23px 5px 10px; }
QMenu::item:selected { background:#2d4a67; }
QToolTip { background:#28323d; color:#e6ecf2; border:1px solid #465362; padding:4px; }
QListView, QPlainTextEdit { background:#101318; border:1px solid #2b333f; border-radius:3px; }
QListView::item { min-height:23px; }
QListView::item:selected { background:#293f56; color:#ffffff; }
QScrollArea { border:none; }
QScrollBar:vertical { width:10px; background:#161a20; }
QScrollBar:horizontal { height:8px; background:#161a20; }
QScrollBar::handle { background:#3d4651; border-radius:3px; min-height:22px; min-width:22px; }
QScrollBar::handle:disabled { background:transparent; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background:transparent; height:0; width:0; }
QProgressBar { border:0; background:#2b333f; border-radius:3px; min-height:6px; }
QProgressBar::chunk { background:#5aa9f0; border-radius:3px; }
QStatusBar { background:#181c22; border-top:1px solid #2b333f; }
QStatusBar::item { border:none; }
QDockWidget::title { background:#212730; padding:4px 8px; }
"""
