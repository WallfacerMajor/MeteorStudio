"""Compare concurrent screening against the sequential model join on real images."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def groups(index, scale_count, scale_dir):
    photos = [Path(row["Path"]) for row in json.loads(index.read_text(encoding="utf-8-sig"))]
    for name in ("DSC08033", "DSC08083", "DSC00226", "DSC01148", "DSC05045"):
        center = next(path for path in photos if path.stem == name and
                      (name != "DSC08083" or path.suffix.lower() == ".arw"))
        prefix, number = name[:3], int(name[3:])
        siblings = {path.stem: path for path in center.parent.glob(f"{prefix}*{center.suffix}")}
        selected = [siblings[f"{prefix}{i:05}"] for i in range(number - 3, number + 4)
                    if f"{prefix}{i:05}" in siblings]
        if len(selected) < 3 or center not in selected:
            raise RuntimeError(f"Missing regression sequence around {center}")
        yield name, selected
    if scale_count:
        if scale_dir:
            images = sorted(path for path in scale_dir.iterdir()
                            if path.suffix.lower() in (".jpg", ".png", ".tif", ".arw"))[:scale_count]
        else:
            scale = ROOT / "review-artifacts/performance-08/scale/input"
            images = sorted(scale.glob("night_*.jpg"))[:max(0, scale_count - 9)] + sorted(scale.glob("night_*.png"))
        if len(images) != scale_count:
            raise RuntimeError(f"Requested {scale_count} scale photos, found {len(images)}")
        yield "scale", images


@contextmanager
def ablation_observers(mode, directory):
    """Record or replay immutable inputs in benchmark subprocesses only."""
    import numpy as np
    import meteor_screening_core as core
    import pretrained_detection as detector

    if not mode:
        yield
        return
    decode = {name: getattr(core, name) for name in ("screening_preview", "screening_fast_preview")}
    segment = detector.sky_mask
    forward = detector.predict_meteor
    arrays = {}
    statuses = {}
    if mode != "record":
        with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        statuses = json.loads((directory / "sky.json").read_text(encoding="utf-8"))

    def timed_decode(name, *args, **kwargs):
        key = "decode-" + digest(repr((name, args, kwargs)).encode())
        if mode == "decode":
            return arrays[key]
        image = decode[name](*args, **kwargs)
        if mode == "record":
            arrays[key] = image.copy()
        return image

    def timed_sky(image, **kwargs):
        key = "sky-" + detector._key(image)
        if mode == "sky":
            detector._sky_thread_status.last = statuses[key]
            return arrays[key]
        mask = segment(image, **kwargs)
        if mode == "record":
            if mask is None:
                raise RuntimeError("SkySeg failed during ablation capture")
            arrays[key] = mask.copy()
            statuses[key] = detector.skyseg_last_call_status()
        return mask

    def timed_forward(image, model, **kwargs):
        image_key = kwargs.get("image_key") or detector._key(image)
        key = "model-" + image_key
        if mode == "model":
            version = kwargs.get("version") or detector._asset_version("manifest.json", "yolov5s_v2.onnx")
            return detector.MeteorPrediction(image_key, model, version,
                                            tuple(zip(arrays[key + "-boxes"], arrays[key + "-scores"])))
        prediction = forward(image, model, **kwargs)
        if mode == "record":
            arrays[key + "-boxes"] = np.asarray([row[0] for row in prediction.proposals])
            arrays[key + "-scores"] = np.asarray([row[1] for row in prediction.proposals])
        return prediction

    with ExitStack() as stack:
        for name in decode:
            stack.enter_context(patch.object(core, name,
                                             lambda *args, _name=name, **kwargs: timed_decode(_name, *args, **kwargs)))
        stack.enter_context(patch.object(detector, "sky_mask", timed_sky))
        stack.enter_context(patch.object(detector, "predict_meteor", timed_forward))
        yield
    if mode == "record":
        np.savez(directory / "inputs.npz", **arrays)
        (directory / "sky.json").write_text(json.dumps(statuses), encoding="utf-8")


def run_case(case_path):
    import cv2
    import onnxruntime
    from background_tasks import CancellationToken
    import meteor_screening_core as core
    from screening_inference_backend import requested_provider
    from valid_pixels import valid_pixel_mask

    info = json.loads(case_path.read_text(encoding="utf-8"))
    if not info.get("cpu") and requested_provider() != "DmlExecutionProvider":
        raise RuntimeError("DirectML unavailable. Set PYTHONPATH to the local DirectML runtime.")
    if info["workers"]:
        core.screening_sky_process_workers = lambda *_args, **_kwargs: info["workers"]
    paths = [Path(path) for path in info["paths"]]
    frames = {}
    lock = threading.Lock()
    terminal = []
    first_candidate = None
    started = None

    def event(payload):
        nonlocal first_candidate
        if payload[0] in ("analysis_finished", "analysis_error"):
            terminal.append(payload)
        if payload[0] == "analysis_snapshot" and first_candidate is None:
            first_candidate = time.perf_counter() - started

    def observe(path, precise, image, region, note, sky_status, predictions):
        fallback = "未限定天空" in note
        row = {"rgb": digest(image.tobytes()), "effective_region": digest(region.tobytes()),
               "note": note, "sky": sky_status, "nonzero": cv2.countNonZero(region),
               "fallback_matches_valid_pixels": not fallback or
                   bool((region == valid_pixel_mask(image)).all()),
               "model": list(predictions) if predictions is not None else None,
               "evidence": sorted((a, b, asdict(proof)) for (a, b), proof in predictions.evidence.items())
                   if predictions is not None else None}
        with lock:
            frames[f"{path.name}:{int(precise)}"] = row

    with ablation_observers(info.get("ablation"), case_path.parent.parent):
        started = time.perf_counter()
        core.run_screening_analysis(paths[0].parent, 0, "benchmark", CancellationToken("screening", 0),
                                    "标准两阶段", case_path.with_name("checkpoint.json"), event,
                                    cache_budget=64 << 20,
                                    selected_sources=tuple(core.screening_sources_from_paths(paths)),
                                    stream=True, parallel_models=info["parallel"], frame_probe=observe)
        elapsed = time.perf_counter() - started
    if not terminal or terminal[-1][0] != "analysis_finished":
        raise RuntimeError(terminal)
    _, _, _, results, _, decode_errors, stats = terminal[-1]
    if decode_errors or stats["analysis_errors"] or stats["refine_errors"]:
        raise RuntimeError((decode_errors, stats))
    if not frames or any(row["model"] is None or not row["fallback_matches_valid_pixels"]
                         for row in frames.values()):
        raise RuntimeError("Missing predictions or invalid sky fallback")
    case_path.with_name("result.json").write_text(json.dumps({
        "elapsed": elapsed, "first_result": first_candidate,
        "runtime_version": onnxruntime.__version__,
        "frames": frames, "results": [asdict(row) for row in results], "stats": stats,
    }, ensure_ascii=False), encoding="utf-8")


def benchmark(args):
    selected = [(name, paths) for name, paths in groups(args.inputs, args.scale_count, args.scale_dir)
                if (not args.scale_only or name == "scale") and (not args.ablation or name == "DSC08083")]
    originals = {path: file_digest(path) for _, paths in selected for path in paths}
    summary = {"originals": {str(path): saved for path, saved in originals.items()}, "runs": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="meteor-screening-m3-") as temp:
            for name, paths in selected:
                choices = [(False, 2, False), (True, 2, False), (True, 3, False)] if name == "scale" else [
                    (False, 0, False), (True, 0, False), (False, 0, True)]
                if args.cpu_runtime_only:
                    choices = [(False, 0, True), (False, -1, True)]
                ablations = [None] * len(choices)
                if args.ablation:
                    choices = [(False, 0, False)] * 5
                    ablations = ["record", None, "sky", "model", "decode"]
                baseline = None
                summary["runs"][name] = []
                for iteration, ((parallel, workers, cpu), ablation) in enumerate(zip(choices, ablations)):
                    root = Path(temp) / f"{name}-{iteration}"
                    root.mkdir()
                    appdata = root / "appdata"
                    appdata.mkdir()
                    env = dict(os.environ, APPDATA=str(appdata), LOCALAPPDATA=str(appdata),
                               METEOR_CACHE_DISABLE="1", METEOR_CACHE_DIR=str(root / "cache"),
                               METEOR_CACHE_CONFIG=str(root / "cache-settings.json"),
                               METEOR_RUNTIME_LOG=str(root / "runtime.log"),
                               METEOR_SKYSEG_MAX_WORKERS="3", METEOR_SKYSEG_VULKAN_FP32="0",
                               METEOR_SCREENING_DISABLE_DML=str(int(cpu)))
                    if workers == -1:
                        env.pop("PYTHONPATH", None)
                    case = root / "case.json"
                    case.write_text(json.dumps({"parallel": parallel, "workers": max(0, workers), "cpu": cpu,
                                                "ablation": ablation,
                                                "paths": [str(path) for path in paths]}), encoding="utf-8")
                    subprocess.run([sys.executable, __file__, "--case", str(case)], cwd=ROOT, env=env, check=True)
                    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
                    if baseline is None:
                        baseline = result
                    differences = sorted(key for key in baseline["frames"].keys() | result["frames"].keys()
                                         if baseline["frames"].get(key) != result["frames"].get(key))
                    record = {"parallel": parallel, "cpu": cpu, "requested_workers": workers,
                              "ablation": ablation,
                              "runtime_version": result["runtime_version"],
                              "elapsed": result["elapsed"], "first_result": result["first_result"],
                              "equal": not differences and baseline["results"] == result["results"],
                              "final_results_equal": baseline["results"] == result["results"],
                              "different_frames": differences, "checked_frames": len(result["frames"]),
                              "target": {key: value for key, value in result["frames"].items()
                                         if key.startswith(name + ".")}, "stats": result["stats"]}
                    summary["runs"][name].append(record)
                    print(name, ablation, parallel, workers, "CPU" if cpu else "DML",
                          round(record["elapsed"], 3), record["equal"], flush=True)
    finally:
        summary["originals_unchanged"] = all(file_digest(path) == saved for path, saved in originals.items())
        args.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if summary["originals_unchanged"] and all(
        run["equal"] for runs in summary["runs"].values() for run in runs
        if args.cpu_runtime_only or not run["cpu"]) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "review-artifacts/qt-studio-m3-20261227/inputs-before.json")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scale-count", type=int, default=0)
    parser.add_argument("--scale-dir", type=Path)
    parser.add_argument("--scale-only", action="store_true")
    parser.add_argument("--cpu-runtime-only", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--case", type=Path)
    args = parser.parse_args()
    if args.case:
        run_case(args.case)
    elif args.report:
        sys.exit(benchmark(args))
    else:
        parser.error("--report is required")
