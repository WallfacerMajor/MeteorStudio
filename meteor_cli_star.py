"""Headless bridge to the separately licensed star-reduction companion.

The main process never imports the GPL image engine. The child executable or
source script is chosen by the installed launcher from trusted application paths.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def reduce_local(payload: dict) -> dict:
    from meteor_cli_common import new_output_dir
    from star_reduction_launcher import command

    if not isinstance(payload, dict):
        raise ValueError("缩星参数必须是对象")
    paths = []
    for key in ("original_path", "starless_path"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 需要文件路径")
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"找不到输入文件：{path}")
        paths.append(path)
    if paths[0] == paths[1]:
        raise ValueError("原图与无星图必须是不同文件")
    amount = payload.get("amount", .55)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("amount 必须是 0–1 之间的缩星强度")
    method = payload.get("method", "local")
    if method not in {"local", "strong"}:
        raise ValueError("method 必须是 local 或 strong")
    folder = new_output_dir(payload.get("output_dir"), paths, "star_reduction")
    target = folder / f"{paths[0].stem}_reduced_{method}.tif"
    job = {"original_path": str(paths[0]), "starless_path": str(paths[1]),
           "output_path": str(target), "amount": float(amount), "method": method}
    with tempfile.TemporaryDirectory(prefix="job_", dir=folder) as temporary:
        job_file = Path(temporary) / "job.json"
        job_file.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        child_command = [*command()[:-1], "--reduce-local-job", str(job_file)]
        try:
            process = subprocess.run(child_command, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     timeout=3600, check=False,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"独立缩星组件启动或执行失败：{exc}") from exc
    if process.returncode != 0 or not target.is_file():
        detail = process.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(detail[-1200:] or f"独立缩星组件退出，代码 {process.returncode}")
    return {"output_dir": str(folder), "image_path": str(target),
            "original_path": str(paths[0]), "starless_path": str(paths[1]),
            "amount": float(amount), "method": method, "bit_depth": 16}


COMMANDS = {
    "laboratory.star_reduction": {
        "summary": "用已配对原图与无星图输出本地方案 16 位缩星 TIFF",
        "schema": {"type": "object", "properties": {
            "original_path": {"type": "string", "minLength": 1},
            "starless_path": {"type": "string", "minLength": 1},
            "output_dir": {"type": "string", "minLength": 1},
            "amount": {"type": "number", "minimum": 0, "maximum": 1},
            "method": {"type": "string", "enum": ["local", "strong"]}},
            "required": ["original_path", "starless_path", "output_dir"],
            "additionalProperties": False},
        "run": reduce_local,
    },
}
