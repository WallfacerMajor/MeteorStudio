"""Headless adapters for the shared star reduction engine."""
from __future__ import annotations

import math
from pathlib import Path


def separate_stars(source, destination, siril=None, starnet=None, *, token=None, progress=None):
    from star_reduction import separate_stars_atomic

    return separate_stars_atomic(source, destination, siril=siril, starnet=starnet,
                                 token=token, progress=progress)


def star_preview(source, starless, method, amount=None, *, protect_ground=False):
    from star_reduction import star_preview_atomic

    return star_preview_atomic(source, starless, method, amount, protect_ground=protect_ground)


def reduce_local(payload: dict, *, token=None, exact_directory=False, protect_ground=False, progress=None) -> dict:
    from meteor_cli_common import new_output_dir
    from output_paths import output_parent
    from star_reduction import reduce_stars_file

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
    if token is not None:
        token.raise_if_cancelled()
    folder = (output_parent(payload.get("output_dir"), paths) if exact_directory else
              new_output_dir(payload.get("output_dir"), paths, "star_reduction"))
    target = folder / f"{paths[0].stem}_reduced_{method}.tif"
    reduce_stars_file(*paths, target, amount=amount, method=method, token=token,
                      protect_ground=protect_ground, progress=progress)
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
