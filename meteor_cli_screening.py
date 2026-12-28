"""Headless access to the desktop screening worker and its resumable checkpoint."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def analyze(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from meteor_cli_common import new_output_dir
    from meteor_screening_core import (discover_screening_sources, sort_screening_sources,
                                  screening_sequence_signature, screening_model_signature,
                                  load_screening_checkpoint, run_screening_analysis,
                                  SCREENING_ALGORITHM_VERSION, WEAK_REVIEW_REVISION,
                                  screening_json_default)

    source = Path(payload["source_dir"]).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"照片文件夹不存在：{source}")
    mode = payload.get("analysis_mode", "标准两阶段")
    if mode not in {"快速预筛", "标准两阶段", "标准＋弱迹复核", "最高精度"}:
        raise ValueError("analysis_mode 无效")
    sources = discover_screening_sources(source)
    if len(sources) < 3:
        raise ValueError("至少需要 3 张连续照片")
    checkpoint = payload.get("checkpoint_path")
    resume = None
    if checkpoint is not None:
        from meteor_composer_core import load_meteor_ranker
        resume = Path(checkpoint).expanduser().resolve()
        saved = load_screening_checkpoint(resume)
        ordered = sort_screening_sources(sources)
        if not saved or any((
            saved.get("source_dir") != os.path.normcase(os.path.abspath(source)),
            saved.get("analysis_mode") != mode,
            saved.get("algorithm_version") != SCREENING_ALGORITHM_VERSION,
            mode == "标准＋弱迹复核" and saved.get("weak_review_revision") != WEAK_REVIEW_REVISION,
            saved.get("sequence_signature") != screening_sequence_signature(ordered),
            saved.get("model_signature") != screening_model_signature(load_meteor_ranker()),
        )):
            raise ValueError("checkpoint_path 与当前素材、模式、算法或模型不兼容；原断点未修改")
    folder = new_output_dir(payload["output_dir"], [item.path for item in sources], "照片分析")
    checkpoint_path = folder / "analysis_checkpoint.json"
    if resume is not None:
        shutil.copy2(resume, checkpoint_path)
    terminal = None
    def capture_terminal(event: tuple) -> None:
        nonlocal terminal
        if event[0] == "analysis_finished":
            terminal = (*event[:4], None, *event[5:])
        elif event[0] == "analysis_error":
            terminal = event
    run_screening_analysis(source, 1, str(source), CancellationToken("cli-analysis", 1),
                           mode, checkpoint_path, capture_terminal, 128 << 20)
    if terminal is not None and terminal[0] == "analysis_error":
        raise ValueError(f"分析失败：{terminal[3]}")
    if terminal is None:
        raise RuntimeError("分析未产生完成结果")
    results, _cache, decode_errors, stats = terminal[3:7]
    result_file = folder / "screening_results.json"
    result_file.write_text(json.dumps({
        "format": "meteor-screening-results-v1",
        "source_dir": str(source), "analysis_mode": mode,
        "algorithm_version": SCREENING_ALGORITHM_VERSION,
        "results": results,
        "decode_errors": decode_errors, "stats": stats,
    }, ensure_ascii=False, indent=2, default=screening_json_default), encoding="utf-8")
    errors = [*decode_errors, *(stats.get("analysis_errors") or []),
              *(stats.get("refine_errors") or [])]
    status = "partial" if errors else "complete"
    if errors and not payload.get("allow_partial", False):
        raise ValueError(f"分析有 {len(errors)} 项读取或精查失败，已停止后续工作流；"
                         f"结果：{result_file}；断点：{checkpoint_path}")
    return {"output_dir": str(folder), "result_path": str(result_file),
            "checkpoint_path": str(checkpoint_path),
            "source_paths": [item.path for item in results],
            "photos": len(results),
            "candidates": sum(len(item.candidates) for item in results),
            "analysis_mode": mode, "status": status, "decode_errors": decode_errors,
            "stats": stats}


_S = {"type": "string", "minLength": 1}
COMMANDS = {
    "photo.analyze": {
        "summary": "运行桌面同款照片筛选两阶段分析并保存独立断点",
        "schema": {"type": "object", "properties": {
            "source_dir": _S, "output_dir": _S, "checkpoint_path": _S,
            "allow_partial": {"type": "boolean"},
            "analysis_mode": {"type": "string", "enum": ["快速预筛", "标准两阶段", "标准＋弱迹复核", "最高精度"]}},
            "required": ["source_dir", "output_dir"], "additionalProperties": False},
        "run": analyze,
    },
}
