"""Compare CPU, NVDEC, and experimental scale_cuda on a short local clip.

    python tools/video_cuda_decode_comparison.py --ffmpeg PATH --video CLIP.mp4 --report NEW.json --inject-seam

To check an earlier checkout, add --source-tree BASELINE --scan-only.
The report compares exact grayscale pixels and the full scored candidate rows.
Decode timings cover FFmpeg launch, reading, and exit. Pixel comparison runs
separately and retains only the current frame pair.

On the 200-frame C0105 4K sample, the current NVDEC path matched the CPU
pixels. CUDA bicubic resizing changed about 66.5% of grayscale pixels and
shifted the candidate coordinates and afterglow endpoint. The application's
scan modes retain the current filter order.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np


MAX_FRAMES = 1500


def identity(row):
    return row["frame"], tuple(tuple(line) for line in row["lines"])


def compare_pixels(reference, actual):
    frames = compared_pixels = changed_pixels = delta_sum = max_delta = 0
    digests = [hashlib.sha256(), hashlib.sha256()]
    for before, after in zip_longest(reference, actual):
        if before is None or after is None:
            raise RuntimeError("Decoder frame counts differ during pixel comparison")
        left, right = before.astype(np.int16), after.astype(np.int16)
        delta = np.abs(left - right)
        frames += 1
        compared_pixels += delta.size
        changed_pixels += int(np.count_nonzero(delta))
        delta_sum += int(delta.sum())
        max_delta = max(max_delta, int(delta.max()))
        digests[0].update(before)
        digests[1].update(after)
    if not frames:
        raise RuntimeError("No frames returned for pixel comparison")
    return {"frames": frames, "changed_pixels": changed_pixels, "max_delta": max_delta,
            "changed_fraction": changed_pixels / compared_pixels,
            "mean_delta": delta_sum / compared_pixels,
            "cpu_digest": digests[0].hexdigest(), "comparison_digest": digests[1].hexdigest()}


def main():
    parser = argparse.ArgumentParser(description="Use a short CFR H.264 clip with NVIDIA decoding.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-tree", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--inject-seam", action="store_true")
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args()
    if args.report.exists() or args.report.resolve() == args.video.resolve():
        parser.error("--report must be a new file separate from the source")
    sys.path.insert(0, str(args.source_tree.resolve()))

    import video_decode as decoder
    from video_meteor_core import probe_video
    from video_scan import scan_video
    from video_workflow import candidate_rows

    info = probe_video(args.video)
    if not 1 <= info.frames <= MAX_FRAMES:
        parser.error(f"choose a short clip with 1 to {MAX_FRAMES} frames")
    width = min(960, info.width)
    height = max(2, round(info.height * width / info.width / 2) * 2)
    window = max(2, round(info.fps))
    split = max(window, (round(info.frames * .64) // window) * window)
    ffmpeg = args.ffmpeg.resolve()
    ffprobe = args.ffprobe or ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    command, read = decoder._ffmpeg_command, decoder._ffmpeg_frames
    timings, pixel_comparisons, scans = {}, {}, {}

    def cuda_command(*positional, **kwargs):
        options = command(*positional, **kwargs)
        filters = options.index("-vf") + 1
        options[filters] = f"scale_cuda={width}:{height}:interp_algo=bicubic," + options[filters]
        return options

    def raw_frames(mode, build_command, limit=None):
        options = build_command(str(ffmpeg), args.video, width, height, 0,
                                MAX_FRAMES + 1 if limit is None else limit, info.fps, mode)
        return read(options, width, height, None)

    def record_scan(mode, build_command=command, inject=False):
        updates, calls = [], []

        def observed_read(options, w, h, cancel):
            hardware = "-hwaccel" in options
            start = 0
            if hardware and "-ss" in options:
                start = round(float(options[options.index("-ss") + 1]) * info.fps)
            record = {"mode": "nvidia" if hardware else "cpu", "start": start,
                      "output_count": 0, "closed": False}
            calls.append(record)
            try:
                with closing(read(options, w, h, cancel)) as frames:
                    for index, image in enumerate(frames, start):
                        record["output_count"] += 1
                        if index >= MAX_FRAMES:
                            raise RuntimeError("Fixture exceeded the frame limit")
                        if inject and hardware and index == split - 5:
                            image = image.copy()
                            image[0, 0] ^= 1
                            record["injected_frame"] = index
                        yield image
            finally:
                record["closed"] = True

        start = time.perf_counter()
        with (patch.object(decoder, "_ffmpeg_command", build_command),
              patch.object(decoder, "_ffmpeg_frames", observed_read)):
            source, events = scan_video(args.video, 0, lambda _, message: updates.append(message),
                                        decode_mode=mode)
        seconds = time.perf_counter() - start
        rows = candidate_rows(events, source, 50)
        return {"seconds": seconds, "events": rows, "decode_calls": calls,
                "candidate_digest": hashlib.sha256(
                    json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "notices": list(dict.fromkeys(message for message in updates
                                              if "继续 CPU" in message or "改用 CPU" in message))}

    with (patch.object(decoder, "ffmpeg_executable", return_value=str(ffmpeg)),
          patch.object(decoder, "ffprobe_executable", return_value=str(ffprobe.resolve()))):
        if not args.scan_only:
            paths = {"cpu": ("cpu", command), "nvdec": ("nvidia", command),
                     "scale_cuda": ("nvidia", cuda_command)}
            for label, (mode, build_command) in paths.items():
                with closing(raw_frames(mode, build_command, limit=6)) as frames:
                    sum(1 for _ in frames)
                start = time.perf_counter()
                with closing(raw_frames(mode, build_command)) as frames:
                    count = sum(1 for _ in frames)
                seconds = time.perf_counter() - start
                if not 1 <= count <= MAX_FRAMES:
                    raise RuntimeError(f"Unexpected number of decoded frames from {label}: {count}")
                timings[label] = {"seconds": seconds, "frames": count}
            for label in ("nvdec", "scale_cuda"):
                with (closing(raw_frames(*paths["cpu"])) as reference,
                      closing(raw_frames(*paths[label])) as actual):
                    pixel_comparisons[label] = compare_pixels(reference, actual)

        for mode in ("cpu", "nvidia", "hybrid"):
            scans[mode] = record_scan(mode)
        if not args.scan_only:
            scans["scale_cuda"] = record_scan("nvidia", cuda_command)
        if args.inject_seam:
            scans["injected_hybrid"] = record_scan("hybrid", inject=True)

    reference_keys = {identity(row) for row in scans["cpu"]["events"]}
    for result in scans.values():
        result["exact_cpu_identity_matches"] = sum(identity(row) in reference_keys
                                                   for row in result["events"])
    report = {"video": str(args.video.resolve()), "source_tree": str(args.source_tree.resolve()),
              "frames": info.frames, "fps": info.fps, "size": [width, height], "split": split,
              "decode_timings": timings, "pixel_comparisons": pixel_comparisons, "scans": scans}
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
