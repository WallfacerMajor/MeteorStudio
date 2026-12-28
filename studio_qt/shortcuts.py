"""Display Qt's portable shortcuts with their physical macOS key names."""
import sys

from PySide6.QtCore import Qt


def home_shortcut() -> str:
    # Command+H belongs to the macOS Hide action.
    return "Ctrl+Shift+H" if sys.platform == "darwin" else "Ctrl+H"


def shortcut_text(text: str) -> str:
    if sys.platform == "darwin":
        return text.replace("Ctrl", "Command").replace("Alt", "Option")
    return text


def is_delete_key(key: int) -> bool:
    return key == Qt.Key.Key_Delete or (sys.platform == "darwin" and key == Qt.Key.Key_Backspace)
