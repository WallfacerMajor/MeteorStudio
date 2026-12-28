"""Noninteractive local star-reduction job for the separately licensed companion."""
from __future__ import annotations

import json
import math
from pathlib import Path

from engine import (Comparison, read_rgb, reduce_local, reduce_strong_preview,
                    render_reduced_viewport, write_reduced_tiff)


def run_local_job(job_file: Path) -> Path:
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    if not isinstance(job, dict) or set(job) not in (
            {"original_path", "starless_path", "output_path", "amount"},
            {"original_path", "starless_path", "output_path", "amount", "method"}):
        raise ValueError("缩星任务字段无效")
    original = Path(job["original_path"]).expanduser().resolve()
    starless = Path(job["starless_path"]).expanduser().resolve()
    target = Path(job["output_path"]).expanduser().resolve()
    amount = job["amount"]
    method = job.get("method", "local")
    if method not in {"local", "strong"}:
        raise ValueError("缩星方法必须是 local 或 strong")
    if original == starless or not original.is_file() or not starless.is_file():
        raise ValueError("请提供两张不同且存在的原图、无星图")
    if target.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("缩星结果必须为 16 位 TIFF")
    if target.exists() or not target.parent.is_dir():
        raise ValueError("输出文件必须位于已建立的独立目录，且不能覆盖已有文件")
    if any(target.parent == source.parent for source in (original, starless)):
        raise ValueError("输出目录必须与输入目录分开")
    if isinstance(amount, bool) or not isinstance(amount, (float, int)) or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("缩星强度必须为 0–1")
    original_pixels, profile = read_rgb(original)
    starless_pixels, _ = read_rgb(starless)
    try:
        write_reduced_tiff(target, original_pixels, starless_pixels, float(amount), method, profile)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def run_separation_job(job_file: Path):
    job = json.loads(job_file.read_text(encoding="utf-8"))
    source = Path(job["original_path"]).resolve(strict=True)
    directory = Path(job["work_directory"])
    # The companion copies this configuration before Siril opens it. Never
    # let a batch separation write into the photographer's live preferences.
    config = directory / "starnet-settings.ini"
    executable = Path(job["starnet_path"]).resolve(strict=True).as_posix()
    config.write_text(f"[core]\nstarnet_exe={executable}\n", encoding="utf-8")
    engine = Comparison(source, directory, job["siril_path"], config)
    try:
        engine.prepare()
    except Exception as error:
        log = directory / "separate.log"
        details = log.read_text(encoding="utf-8")[-2400:] if log.is_file() else ""
        raise RuntimeError(f"{error}\n{details}".strip()) from error


def run_preview_job(job_file: Path):
    import cv2
    import numpy as np

    job = json.loads(job_file.read_text(encoding="utf-8"))
    transform = {"local": reduce_local, "strong": reduce_strong_preview}[job["method"]]
    original, _ = read_rgb(job["original_path"])
    starless, _ = read_rgb(job["starless_path"])
    if original.shape != starless.shape:
        raise ValueError("原图与无星图的尺寸不一致")
    height, width = original.shape[:2]
    limit = 960 if "amount" not in job else 2400
    ratio = min(1, limit / max(width, height))
    size = max(1, round(width * ratio)), max(1, round(height * ratio))
    def encoded(pixels):
        return np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)

    if "amount" in job:
        preview = render_reduced_viewport(original, starless, job["amount"], job["method"], size)
        images = preview[None, ...]
        original = cv2.resize(original, size, interpolation=cv2.INTER_AREA) if size != (width, height) else original
    else:
        if size != (width, height):
            original = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
            starless = cv2.resize(starless, size, interpolation=cv2.INTER_AREA)
        images = np.stack([encoded(transform(original, starless, amount)) for amount in np.linspace(0, 1, 11)])
    np.savez(job_file.parent / "preview.npz", frames=images, original=encoded(original), size=(width, height))
