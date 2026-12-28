"""Measure video scanning stages and save exact candidates for regression checks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from functools import wraps
from hashlib import file_digest
from inspect import signature
import json
import os
from pathlib import Path
import platform
import sys
from threading import RLock, local
from time import perf_counter_ns
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "scan.interval", "scan.dynamic", "decode.ffmpeg", "decode.opencv_read",
    "decode.opencv_seek", "decode.opencv_open", "decode.opencv_grab", "decode.opencv_retrieve",
    "connected_components", "optical_flow",
    "lsd", "review.ground", "review.ground_local", "review.timing", "review.timing_profile",
    "review.ai", "inference.skyseg", "inference.metdetpy",
    "review.ground_sample", "review.ground_decode", "review.timeline_check",
    "review.ground_sample_median", "review.timing_crop_decode",
    "scan.dynamic_regions", "review.ai_frames", "inference.skyseg_result",
    "inference.metdetpy_model",
)


class Timings:
    def __init__(self):
        self.rows = defaultdict(Counter)
        self.backends = defaultdict(Counter)
        self.work = Counter()
        self.lock = RLock()
        self.thread = local()

    @contextmanager
    def measure(self, stage, alias=None):
        stack = getattr(self.thread, "stack", None)
        if stack is None:
            stack = self.thread.stack = []
        entry = [stage, 0]
        stack.append(entry)
        start = perf_counter_ns()
        try:
            yield
        finally:
            elapsed = perf_counter_ns() - start
            stack.pop()
            if stack:
                stack[-1][1] += elapsed
            with self.lock:
                for label in (stage, alias) if alias else (stage,):
                    row = self.rows[label]
                    row["calls"] += 1
                    row["inclusive_ns"] += elapsed
                    row["exclusive_ns"] += elapsed - entry[1]

    def review_scope(self):
        for stage, _ in reversed(getattr(self.thread, "stack", ())):
            if stage == "review.ground_decode":
                return "review.ground"
            if stage in ("inference.skyseg", "review.ground", "review.ground_local",
                         "review.timing", "review.ai"):
                return stage
        return None

    def hit(self, stage, backend):
        with self.lock:
            self.backends[stage][backend] += 1

    def report(self, elapsed):
        return {stage: {
            "calls": self.rows[stage]["calls"],
            "inclusive_seconds": self.rows[stage]["inclusive_ns"] / 1e9,
            "exclusive_seconds": self.rows[stage]["exclusive_ns"] / 1e9,
            "inclusive_percent": self.rows[stage]["inclusive_ns"] * 100 / elapsed,
            "exclusive_percent": self.rows[stage]["exclusive_ns"] * 100 / elapsed,
            "successful_backend_hits": dict(self.backends[stage]),
        } for stage in dict.fromkeys((*STAGES, *sorted(self.rows)))}


def instrument(timings, stage, function, backend=None):
    @wraps(function)
    def wrapper(*args, **kwargs):
        with timings.measure(stage):
            result = function(*args, **kwargs)
        if backend is not None and result is not None:
            timings.hit(stage, backend(args, kwargs))
        return result
    return wrapper


def install_probes(probes, timings):
    import cv2
    import numpy as np
    import video_meteor_core as dynamic
    import video_decode as decode
    import video_ground_review as ground
    import video_scan as scan
    import video_timing_refine as timing
    import metdetpy_inference as model
    import pretrained_detection as inference
    windows = sys.modules.get("video_review_windows")

    def wrap(owner, name, stage, backend=None):
        original = getattr(owner, name)
        probes.enter_context(patch.object(owner, name, instrument(timings, stage, original, backend)))

    def wrap_review_operation(owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            scope = timings.review_scope()
            if scope is None:
                return original(*args, **kwargs)
            with timings.measure(f"{scope}.{name}"):
                return original(*args, **kwargs)

        probes.enter_context(patch.object(owner, name, measured))

    wrap(scan, "scan_video", "scan.interval")
    wrap(dynamic, "analyze_video", "scan.dynamic")
    wrap(dynamic, "refine_event_frames_with_pretrained", "review.ai")
    wrap(ground, "review_ground_candidates", "review.ground")
    wrap(ground, "_sample_sky_consensus", "review.ground_sample")
    if hasattr(ground, "_bright_sky_sample"):
        wrap(ground, "_bright_sky_sample", "review.ground_sample_median")
    if hasattr(ground, "_decode_sky_sample"):
        wrap(ground, "_decode_sky_sample", "review.ground_decode")
    wrap(ground, "_line_transient", "review.ground_local")
    wrap(timing, "refine_project_video_timing", "review.timing")
    wrap(timing, "_profile", "review.timing_profile")
    if hasattr(windows, "supports_sequential_refinement"):
        wrap(windows, "supports_sequential_refinement", "review.timeline_check")
    if hasattr(windows, "verified_sequential_keyframes"):
        wrap(windows, "verified_sequential_keyframes", "review.timeline_check")
    if hasattr(timing, "_decode_crop_group"):
        wrap(timing, "_decode_crop_group", "review.timing_crop_decode")
    wrap(inference, "_sky_mask_once", "inference.skyseg",
         lambda args, kwargs: "VulkanFP32" if kwargs.get("gpu") else "CPU")
    wrap(model.ONNXBackend, "forward", "inference.metdetpy", lambda args, kwargs: args[0].device)
    wrap(model.YOLOModel, "__init__", "inference.metdetpy_model")
    if hasattr(inference, "skyseg_last_call_status"):
        native_sky_mask = inference.sky_mask

        @wraps(native_sky_mask)
        def measured_sky_mask(*args, **kwargs):
            with timings.measure("inference.skyseg_result"):
                mask = native_sky_mask(*args, **kwargs)
            status = inference.skyseg_last_call_status() or {}
            actual = status.get("actual")
            requested = status.get("requested")
            source = status.get("result_source") or "unavailable"
            if mask is not None:
                timings.hit("inference.skyseg_result", f"{actual}:{source}")
            with timings.lock:
                if requested == "VulkanFP32" and actual == "CPU":
                    timings.work["skyseg_cpu_fallback_calls"] += 1
                for flag in ("edge_verified_cpu", "device_failure", "gpu_unavailable", "adaptive_cpu"):
                    if status.get(flag):
                        timings.work[f"skyseg_{flag}_calls"] += 1
                if mask is None:
                    timings.work["skyseg_unavailable_calls"] += 1
            return mask

        probes.enter_context(patch.object(inference, "sky_mask", measured_sky_mask))
    if hasattr(dynamic, "_transient_candidate_regions"):
        original_regions = dynamic._transient_candidate_regions

        @wraps(original_regions)
        def measured_regions(temporal, *args, **kwargs):
            with timings.measure("scan.dynamic_regions"):
                regions = original_regions(temporal, *args, **kwargs)
            frame_area = temporal.size
            region_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in regions)
            threshold = args[0] if args else kwargs.get("floor", 4)
            with timings.lock:
                timings.work["roi_passes"] += 1
                timings.work["roi_weak_passes"] += threshold < 4
                timings.work["roi_full_frame_pixels"] += frame_area
                timings.work["roi_analyzed_pixels"] += region_area
                timings.work["roi_full_frame_count"] += region_area >= frame_area
                timings.work["roi_empty_frame_count"] += not regions
            return regions

        probes.enter_context(patch.object(dynamic, "_transient_candidate_regions", measured_regions))

    def count_review_frames(owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            if timings.review_scope() != "review.ai":
                return original(*args, **kwargs)
            with timings.measure("review.ai_frames"):
                result = original(*args, **kwargs)
            with timings.lock:
                timings.work["ai_attempted_frames"] += 1
                timings.work["ai_completed_frames"] += result is not None
            return result

        probes.enter_context(patch.object(owner, name, measured))

    if "diagnostics" in signature(dynamic.analyze_video).parameters:
        import video_timelapse_detection as timelapse

        count_review_frames(timelapse.TimelapseMeteorModel, "detect")
    else:
        count_review_frames(inference, "detect_pretrained")
    for name in ("connectedComponents", "connectedComponentsWithStats",
                 "connectedComponentsWithAlgorithm", "connectedComponentsWithStatsWithAlgorithm"):
        if hasattr(cv2, name):
            wrap(cv2, name, "connected_components")
    wrap(cv2, "calcOpticalFlowPyrLK", "optical_flow")
    for operation in ("resize", "remap", "cvtColor"):
        wrap_review_operation(cv2, operation)
    for operation in ("median", "percentile", "partition"):
        wrap_review_operation(np, operation)

    native_capture = cv2.VideoCapture
    native_lsd = cv2.createLineSegmentDetector
    native_ffmpeg = decode._ffmpeg_frames

    class Capture:
        def __init__(self, *args, **kwargs):
            with self._measure("decode.opencv_open"):
                self.native = native_capture(*args, **kwargs)
            if self.native.isOpened():
                self.backend = self.native.getBackendName()
                timings.hit("decode.opencv_open", self.backend)
            else:
                self.backend = None

        def __getattr__(self, name):
            return getattr(self.native, name)

        def read(self, *args, **kwargs):
            with self._measure("decode.opencv_read"):
                result = self.native.read(*args, **kwargs)
            if result[0]:
                timings.hit("decode.opencv_read", self.backend)
            return result

        def grab(self, *args, **kwargs):
            with self._measure("decode.opencv_grab"):
                ok = self.native.grab(*args, **kwargs)
            if ok:
                timings.hit("decode.opencv_grab", self.backend)
            return ok

        def retrieve(self, *args, **kwargs):
            with self._measure("decode.opencv_retrieve"):
                result = self.native.retrieve(*args, **kwargs)
            if result[0]:
                timings.hit("decode.opencv_retrieve", self.backend)
            return result

        def set(self, prop, value):
            if prop != cv2.CAP_PROP_POS_FRAMES:
                return self.native.set(prop, value)
            with self._measure("decode.opencv_seek"):
                return self.native.set(prop, value)

        @contextmanager
        def _measure(self, stage):
            scope = timings.review_scope()
            with timings.measure(stage, f"{scope}.{stage}" if scope else None):
                yield

    class Detector:
        def __init__(self, *args, **kwargs):
            self.native = native_lsd(*args, **kwargs)
            self.detect = instrument(timings, "lsd", self.native.detect)

        def __getattr__(self, name):
            return getattr(self.native, name)

    def ffmpeg_frames(command, *args, **kwargs):
        crop = "bgr24" in command and timings.review_scope() == "review.timing"
        backend = "cpu_bgr_crop" if crop else (
            "nvidia" if "-hwaccel" in command and "cuda" in command else "cpu")
        with closing(native_ffmpeg(command, *args, **kwargs)) as frames:
            while True:
                with timings.measure("decode.ffmpeg", "review.timing.decode.ffmpeg" if crop else None):
                    frame = next(frames, None)
                if frame is None:
                    return
                timings.hit("decode.ffmpeg", backend)
                yield frame

    probes.enter_context(patch.object(cv2, "VideoCapture", Capture))
    probes.enter_context(patch.object(cv2, "createLineSegmentDetector", Detector))
    probes.enter_context(patch.object(decode, "_ffmpeg_frames", ffmpeg_frames))


def run(args):
    os.environ["METEOR_CACHE_DISABLE"] = "1"
    os.environ["METEOR_CACHE_CONFIG"] = str(args.output.with_name("isolated-cache-config.json"))
    os.environ["METEOR_QT_SETTINGS"] = str(args.output.with_name("isolated-qt-settings.json"))
    if args.ai == "cpu":
        os.environ.pop("METEOR_SKYSEG_VULKAN_FP32", None)
    sys.path[:0] = [str(args.source_tree), str(ROOT)]

    import cv2
    import numpy as np
    import pretrained_detection as inference
    import video_meteor_core as dynamic
    import video_workflow as workflow
    import video_timing_refine as timing

    analysis_parameters = signature(dynamic.analyze_video).parameters
    if args.profile and args.mode == "dynamic" and args.ai == "auto" and "use_gpu" in analysis_parameters:
        # The probes import MetDetPy before starting the scan. Let the same
        # runtime selector used by the scan run before that native import.
        from inference_runtime import enable_local_directml

        enable_local_directml()

    inference._ASSETS = args.model_assets
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    modules = ("video_meteor_core", "video_scan", "video_decode", "video_timing_refine",
               "video_ground_review", "video_foreground_motion", "video_workflow", "video_review_windows",
               "video_continuous_track", "video_candidate_scoring", "video_keyframes",
               "pretrained_detection", "metdetpy_inference", "video_timelapse_detection")
    source_hash = digest(args.video)
    if args.ground_mask:
        ground_mask = json.loads(args.ground_mask.read_text(encoding="utf-8"))
    else:
        ground_mask = None
    timings = Timings()
    diagnostics = {}
    progress_messages = []

    def progress(value, message):
        if message != (progress_messages[-1] if progress_messages else None):
            progress_messages.append(message)

    with ExitStack() as probes:
        if args.profile:
            install_probes(probes, timings)
        start = perf_counter_ns()
        if args.mode == "interval":
            info, events, risks, ground_report = workflow.scan_review(
                args.video, args.ignore_bottom, args.decode, progress, ground_exclusion=ground_mask)
            project = workflow.initial_interval_project(args.video, info, events, risks,
                                                      args.sensitivity, args.ignore_bottom,
                                                      args.decode, ground_mask)
            refined, timing_report = timing.refine_project_video_timing(project, args.video, progress)
            elapsed = perf_counter_ns() - start
            data = {"ground_report": {k: v for k, v in ground_report.items() if k != "elapsed_seconds"},
                    "timing_report": {k: v for k, v in timing_report.items() if k != "elapsed_seconds"},
                    "scan_project": project, "refined_project": refined}
        else:
            options = {}
            if "diagnostics" in analysis_parameters:
                options["diagnostics"] = diagnostics
            if "use_gpu" in analysis_parameters:
                options["use_gpu"] = args.ai != "cpu"
            info, events = dynamic.analyze_video(args.video, None, args.ignore_bottom, progress, **options)
            elapsed = perf_counter_ns() - start
            data = {}
    data["events"] = [vars(event).copy() for event in events]
    return {"mode": args.mode, "decode_requested": args.decode if args.mode == "interval" else "opencv",
            "source": str(args.video), "source_sha256": source_hash, "info": asdict(info),
            "elapsed_seconds": elapsed / 1e9, "profiled": args.profile,
            "software": {"source_tree": str(args.source_tree), "python": sys.version.split()[0],
                         "platform": platform.platform(), "opencv": cv2.__version__,
                         "opencv_threads": cv2.getNumThreads(), "numpy": np.__version__,
                         "ffmpeg": dynamic.ffmpeg_executable(), "ffprobe": dynamic.ffprobe_executable(),
                         "modules": {n: sys.modules[n].__file__ for n in modules if n in sys.modules},
                         "module_sha256": {n: digest(Path(sys.modules[n].__file__))
                                           for n in modules if n in sys.modules}},
            "settings": {"ignore_bottom": args.ignore_bottom, "sensitivity": args.sensitivity,
                         "ground_mask": ground_mask},
            "inference_cache": inference.screening_inference_cache_stats(),
            "ai_requested": args.ai if args.mode == "dynamic" else None,
            "diagnostics": {**dict(timings.work), **diagnostics},
            "stages": timings.report(elapsed) if args.profile else None,
            "progress": progress_messages, "result": data}


def main():
    if sys.argv[1:2] == ["compare"]:
        compare_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--mode", choices=("interval", "dynamic"), required=True)
    parser.add_argument("--decode", choices=("auto", "cpu", "nvidia", "hybrid"), default="auto")
    parser.add_argument("--source-tree", type=lambda value: Path(value).resolve(strict=True), default=ROOT)
    parser.add_argument("--model-assets", type=lambda value: Path(value).resolve(strict=True), default=ROOT / "model_assets")
    parser.add_argument("--ground-mask", type=Path)
    parser.add_argument("--ignore-bottom", type=float, default=0.)
    parser.add_argument("--sensitivity", type=int, default=50)
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ai", choices=("auto", "cpu"), default="auto",
                        help="select automatic or CPU inference for a dynamic scan")
    parser.add_argument("--require-ai", action="store_true", help="fail if dynamic scan executes no Meteor ONNX inference")
    parser.add_argument("--require-ai-provider", choices=("directml", "cpu"),
                        help="require successful ONNX calls on exactly this provider")
    parser.add_argument("--output", required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if (args.require_ai or args.require_ai_provider) and (not args.profile or args.mode != "dynamic"):
        parser.error("--require-ai and --require-ai-provider require a profiled dynamic scan")
    if args.output == args.video:
        parser.error("--output must differ from the input video")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        result = run(args)
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False, default=encode_value)
        output.write("\n")
    print(f"{args.mode}: {result['elapsed_seconds']:.3f}s, {len(result['result']['events'])} events", flush=True)
    if args.require_ai or args.require_ai_provider:
        providers = result["stages"]["inference.metdetpy"]["successful_backend_hits"]
        if not providers:
            parser.exit(1, "No successful Meteor ONNX inference. See the saved report.\n")
        if args.require_ai_provider:
            expected = {"directml": "DmlExecutionProvider", "cpu": "CPUExecutionProvider"}[args.require_ai_provider]
            if set(providers) != {expected}:
                parser.exit(1, f"Expected only {expected}; used {', '.join(providers)}. See the saved report.\n")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def first_difference(left, right, at="$"):
    if type(left) is not type(right):
        return at
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return f"{at}.{min(left.keys() ^ right.keys())}"
        for key, value in left.items():
            if difference := first_difference(value, right[key], f"{at}.{key}"):
                return difference
    elif isinstance(left, list):
        if len(left) != len(right):
            return f"{at}.length"
        for index, (before, after) in enumerate(zip(left, right)):
            if difference := first_difference(before, after, f"{at}[{index}]"):
                return difference
    elif left != right:
        return at
    return None


def compare_main(argv):
    parser = argparse.ArgumentParser(description="Compare candidate records in two saved video profiles.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    before, after = [json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after)]
    setup = ("mode", "decode_requested", "source_sha256", "info", "settings", "profiled")
    comparable = all(before[key] == after[key] for key in setup) and all(
        before["software"][key] == after["software"][key]
        for key in ("python", "opencv", "opencv_threads", "numpy", "ffmpeg", "ffprobe"))
    if before["mode"] == "dynamic":
        comparable = comparable and before.get("ai_requested", "auto") == after.get("ai_requested", "auto")
    result_difference = first_difference(before["result"], after["result"])
    print(json.dumps({"same_setup": comparable, "same_results": result_difference is None,
                      "first_result_difference": result_difference,
                      "elapsed_seconds_before": before["elapsed_seconds"],
                      "elapsed_seconds_after": after["elapsed_seconds"]}, indent=2))
    if not comparable or result_difference is not None:
        parser.exit(1)


def encode_value(value):
    from dataclasses import asdict, is_dataclass
    import numpy as np

    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
