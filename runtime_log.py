"""Shared runtime log storage and overlay panel for all workspaces and companions.

SPDX-License-Identifier: MIT

Copyright (c) 2026 MeteorStudio contributors
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

import threading
import os
import sys
from collections import deque
from datetime import datetime
from pathlib import Path


_LOG_ENTRIES: deque[str] = deque(maxlen=500)
_LOG_LOCK = threading.Lock()


def _runtime_log_path() -> Path:
    if os.environ.get("METEOR_RUNTIME_LOG"):
        return Path(os.environ["METEOR_RUNTIME_LOG"])
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", str(Path.home())))
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return root / "MeteorComposer" / "runtime.log"


def append_runtime_log(message: object, details: object | None = None) -> None:
    """Retain useful terminal-style diagnostics inside the GUI process."""
    entry = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    detail_text = "" if details is None else str(details).strip()
    if detail_text:
        entry += "\n" + detail_text
    with _LOG_LOCK:
        _LOG_ENTRIES.append(entry)
        try:
            path = _runtime_log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(entry + "\n\n")
            # Never truncate a shared file while the companion may append.
        except OSError:
            pass


def runtime_log_text() -> str:
    with _LOG_LOCK:
        try:
            path = _runtime_log_path()
            if path.is_file():
                with path.open('rb') as handle:
                    handle.seek(max(0,path.stat().st_size-(2 << 20)))
                    value=handle.read().decode('utf-8',errors='replace').strip()
                return value or "当前还没有错误或诊断信息。"
        except OSError:
            pass
        values = list(_LOG_ENTRIES)
        return "\n\n".join(values) if values else "当前还没有错误或诊断信息。"



def show_runtime_log(parent, title='运行日志'):
    from runtime_log_ui import show_runtime_log as show
    return show(parent, title)

def toggle_runtime_log(parent):
    from runtime_log_ui import toggle_runtime_log as toggle
    return toggle(parent)

def install_log_access(owner, toolbar):
    from runtime_log_ui import install_log_access as install
    return install(owner, toolbar)

def __getattr__(name):
    if name == 'LogPanel':
        from runtime_log_ui import LogPanel
        return LogPanel
    raise AttributeError(name)
