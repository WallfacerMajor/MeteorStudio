"""Isolated inputs for the Qt M1 acceptance workflow."""
from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def file_fingerprint(path: Path) -> dict | None:
    if not path.is_file():
        return None
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise RuntimeError(f"File changed while being read: {path}")
    return {"sha256": digest, "bytes": before.st_size, "mtime_ns": before.st_mtime_ns}


def snapshots(files) -> dict:
    return {str(path): file_fingerprint(path) for path in files}


def old_autosave_files() -> tuple[Path, ...]:
    user_data = Path(os.environ.get("APPDATA", Path.home())) / "MeteorComposer"
    return tuple(user_data / name for name in ("autosave.json", "screening_autosave.json"))


def isolate_environment(directory: Path) -> None:
    isolated = {
        "APPDATA": directory / "roaming",
        "LOCALAPPDATA": directory / "local",
        "TMP": directory / "tmp",
        "TEMP": directory / "tmp",
        "XDG_CACHE_HOME": directory / "cache",
        "XDG_DATA_HOME": directory / "roaming",
        "XDG_CONFIG_HOME": directory / "config",
        "METEOR_RUNTIME_LOG": directory / "run.log",
        "METEOR_CACHE_DIR": directory / "cache",
        "METEOR_QT_AUTOSAVE": directory / "project-autosave.json",
        "METEOR_QT_SETTINGS": directory / "settings.ini",
    }
    for name, path in isolated.items():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["METEOR_CACHE_DISABLE"] = "1"


@dataclass(frozen=True)
class NightFixture:
    sources: tuple[Path, ...]
    base: Path
    originals: tuple[Path, ...]
    raw_copies: tuple[Path, ...] = ()
    target_stem: str = "DSC04027"
    meteor_normalized: tuple[tuple[float, float], tuple[float, float]] = (
        (6144.5 / 7028, 2017.7 / 4688),
        (5391.5 / 7028, 1395.4 / 4688),
    )


def real_fixture(destination: Path, source_folder: Path) -> NightFixture:
    import cv2
    import rawpy
    import tifffile

    source_folder = source_folder.resolve(strict=True)
    originals = tuple(source_folder / f"DSC{frame:05}.ARW" for frame in range(4026, 4029))
    if not all(path.is_file() for path in originals):
        raise FileNotFoundError(f"DSC04026.ARW through DSC04028.ARW are needed in {source_folder}")
    copies = destination / "raw-copies"
    frames = destination / "photos"
    background = destination / "background"
    for folder in (copies, frames, background):
        folder.mkdir(parents=True)
    raw_copies = tuple(copies / original.name for original in originals)
    tiffs = []
    for original, copy in zip(originals, raw_copies):
        shutil.copy2(original, copy)
        with copy.open("rb") as stream, rawpy.imread(stream) as raw:
            rgb16 = raw.postprocess(use_camera_wb=True, output_bps=16, half_size=True)
        height, width = rgb16.shape[:2]
        resized = cv2.resize(rgb16, (1800, round(height * 1800 / width)), interpolation=cv2.INTER_AREA)
        output = frames / original.with_suffix(".tif").name
        tifffile.imwrite(output, resized, photometric="rgb")
        tiffs.append(output)
    base = background / "clean-sky.tif"
    shutil.copy2(tiffs[0], base)
    return NightFixture(tuple(tiffs), base, originals, raw_copies)


def synthetic_fixture(destination: Path) -> NightFixture:
    """Deterministic three-frame scene with a tapered transient trail."""
    import cv2
    import numpy as np
    import tifffile

    frames = destination / "photos"
    background = destination / "background"
    for folder in (frames, background):
        folder.mkdir(parents=True)
    width, height = 1440, 960
    rng = np.random.default_rng(20261227)
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]
    glow = 3100 + 5700 * y + 3500 * np.exp(-((x - 0.23) ** 2 + (y - 0.65) ** 2) / 0.06)
    sky = glow[:, :, None] * np.array([0.72, 0.83, 1.0])[None, None, :]
    stars = np.zeros((height, width), dtype=np.float32)
    for x, y in rng.integers([12, 12], [width - 12, height - 12], size=(2100, 2)):
        stars[y, x] = min(130000, rng.lognormal(8.8, 1.3))
    sky += cv2.GaussianBlur(stars, (0, 0), 0.93)[:, :, None]
    base = background / "clean-sky.tif"
    tifffile.imwrite(base, sky.astype(np.uint16), photometric="rgb")
    start = (650, 337)
    end = (1057, 570)
    trail = np.zeros((height, width), dtype=np.float32)
    for position in np.linspace(0, 1, 210):
        center = tuple(round(a + (b - a) * position) for a, b in zip(start, end))
        amplitude = 65000 * (0.15 + 0.85 * np.sin(np.pi * position) ** 1.2)
        cv2.circle(trail, center, 2, float(amplitude), -1)
    trail = cv2.GaussianBlur(trail, (0, 0), 0.85)
    sources = []
    for i in range(3):
        image = sky + rng.normal(0, 24, sky.shape)
        if i == 1:
            image += trail[:, :, None] * np.array([0.74, 1, 0.87])[None, None, :]
        source = frames / f"fixture-{i:02}.tif"
        tifffile.imwrite(source, np.clip(image, 0, 65535).astype(np.uint16), photometric="rgb")
        sources.append(source)
    return NightFixture(
        tuple(sources), base, (), target_stem="fixture-01",
        meteor_normalized=((start[0] / width, start[1] / height), (end[0] / width, end[1] / height)),
    )
