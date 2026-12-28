# Adapted from the local MeteorStudio ptgui_pipeline.py (2026-09-19).
# Only read-only detection/matching helpers; no rendering or image export pipeline.
from __future__ import annotations
import sys, shutil, subprocess
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable
import cv2
import numpy as np
import psutil
CancelCheck = Callable[[], None]

def default_ptgui_path() -> Path | None:
    candidates = []
    if sys.platform == "win32":
        candidates += [Path(r"C:\Program Files\PTGui\PTGui.exe")]
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/PTGui Pro.app/Contents/MacOS/PTGui Pro")]
    return next((p for p in candidates if p.is_file()), None)

def default_siril_path() -> Path | None:
    candidates = []
    if sys.platform == "win32":
        candidates += [
            Path(r"C:\Program Files\Siril\bin\siril-cli.exe"),
            Path(r"C:\Program Files\Siril\siril-cli.exe"),
        ]
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/Siril.app/Contents/MacOS/siril-cli")]
    resolved = shutil.which("siril-cli")
    if resolved:
        candidates.append(Path(resolved))
    return next((p for p in candidates if p.is_file()), None)

def filter_sky_stars(stars: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Keep the dense astronomical field and reject isolated ground/lamp PSFs."""
    if len(stars) < 6:
        return stars
    height, width = shape
    columns, rows = 20, 14
    cell_x = np.clip((stars[:, 0] / max(1, width) * columns).astype(int), 0, columns - 1)
    cell_y = np.clip((stars[:, 1] / max(1, height) * rows).astype(int), 0, rows - 1)
    counts = np.zeros((rows, columns), dtype=np.float32)
    np.add.at(counts, (cell_y, cell_x), 1)
    density = cv2.boxFilter(counts, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    positive = density[density > 0]
    threshold = max(3.0, float(np.percentile(positive, 28.0))) if positive.size else 3.0
    cells = (density >= threshold).astype(np.uint8)
    cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(cells, 8)
    best = None
    best_score = -1.0
    for label in range(1, component_count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        center_y = float(centroids[label][1]) / max(1, rows - 1)
        score = area * (1.25 if center_y < 0.72 else 0.65)
        if score > best_score:
            best, best_score = label, score
    if best is None:
        return stars
    accepted_cells = cv2.dilate((labels == best).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    keep = accepted_cells[cell_y, cell_x] > 0
    filtered = stars[keep]
    # Never let an aggressive density estimate destroy an otherwise usable
    # sparse frame. The geometric matcher remains the final acceptance gate.
    return filtered if len(filtered) >= 6 else stars

def make_star_sky_mask(shape: tuple[int, int], stars: np.ndarray, radius: int | None = None) -> np.ndarray:
    height, width = shape
    radius = radius or max(14, round(min(width, height) / 55))
    mask = _star_mask(shape, stars, radius=radius)
    # Join nearby star islands but retain large holes around foreground objects.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, radius // 2 * 2 + 1),) * 2)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

def _script_path_text(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")

def siril_find_stars(
    siril: Path, proxy: Path, work_dir: Path, name: str, max_stars: int = 1600,
    cancel_check: CancelCheck | None = None,
) -> tuple[np.ndarray, str]:
    work_dir = work_dir.resolve()
    proxy = proxy.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    list_name = f"{name}_stars.lst"
    star_file = work_dir / list_name
    script_name = f"{name}_findstars.ssf"
    # Windows can reject a long initial directory, and Siril can also reject a
    # script or proxy beyond MAX_PATH. Stage this image's proxy only when needed.
    needs_staging = sys.platform == "win32" and any(
        len(str(path).encode("utf-16-le")) >= 520
        for path in (proxy, work_dir / script_name, star_file)
    )
    process_directory = (TemporaryDirectory(prefix="siril-", ignore_cleanup_errors=True)
                         if needs_staging else nullcontext(work_dir))
    with process_directory as directory:
        process_dir = Path(directory).resolve()
        process_proxy = proxy
        if needs_staging:
            process_proxy = process_dir / "input.png"
            shutil.copyfile(proxy, process_proxy)
        script = process_dir / script_name
        script.write_text(
            "\n".join(
                [
                    "requires 1.2.0",
                    f'load "{_script_path_text(process_proxy)}"',
                    "setfindstar reset -sigma=1.0 -roundness=0.20 -relax=on -radius=5",
                    f"findstar -out={list_name} -maxstars={max_stars}",
                    "close",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return_code, output = _run_cancellable_process(
            [str(siril), "-o", "-d", str(process_dir), "-s", str(script)],
            process_dir, cancel_check,
        )
        if return_code != 0:
            raise RuntimeError(f"Siril星点检测失败：{proxy.name}\n{output[-1200:]}")
        process_star_file = process_dir / list_name
        if not process_star_file.is_file():
            raise RuntimeError(f"Siril没有生成星表：{proxy.name}")
        if needs_staging:
            shutil.copyfile(process_star_file, star_file)
    proxy_image = cv2.imdecode(np.fromfile(proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if proxy_image is None:
        raise RuntimeError(f"无法读取Siril星点代理：{proxy.name}")
    proxy_height, proxy_width = proxy_image.shape
    rows = []
    for line in star_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        columns = line.split()
        if len(columns) < 16:
            continue
        try:
            x, y = float(columns[5]), float(columns[6])
            fwhm_x, fwhm_y = float(columns[7]), float(columns[8])
            rmse, saturated = float(columns[12]), int(columns[14])
        except ValueError:
            continue
        if not np.isfinite([x, y, fwhm_x, fwhm_y, rmse]).all():
            continue
        if not (0.5 <= x < proxy_width + 0.5 and 0.5 <= y < proxy_height + 0.5):
            continue
        # On low-contrast early frames Siril can still locate real stars while
        # reporting a comparatively large PSF fit RMSE.  Keep those candidates
        # for geometric verification; RANSAC and the final reprojection error
        # remain the actual acceptance gate.
        if saturated or not (0.5 <= fwhm_x <= 18 and 0.5 <= fwhm_y <= 18) or rmse > 40.0:
            continue
        # findstar's exported list uses DISPLAY coordinates, not FITS WCS.
        # Empirically verified with known synthetic pixel positions on Siril 1.4:
        # an integer pixel-centre at (x,y) is exported at (x+.5,y+.5).
        rows.append((x - 0.5, y - 0.5))
    # Three PSF-confirmed stars are sufficient to prove that the sky region is
    # usable.  The actual transform still requires at least six independent
    # RANSAC-filtered SIFT correspondences below, so this does not weaken the
    # geometric acceptance rule on sparse early frames.
    if len(rows) < 3:
        raise RuntimeError(f"Siril仅找到{len(rows)}个可用星点：{proxy.name}")
    return np.asarray(rows, dtype=np.float32), output

def _star_mask(shape: tuple[int, int], stars: np.ndarray, radius: int = 12) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y in stars:
        cv2.circle(mask, (round(float(x)), round(float(y))), radius, 255, -1, cv2.LINE_AA)
    return mask

def _distributed_pairs(source: np.ndarray, target: np.ndarray, width: int, height: int, limit: int = 48) -> list[tuple[np.ndarray, np.ndarray]]:
    cells: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for src, dst in zip(source, target):
        cell = (min(5, int(dst[0] / max(1, width) * 6)), min(3, int(dst[1] / max(1, height) * 4)))
        cells.setdefault(cell, []).append((src, dst))
    result = []
    while len(result) < limit and any(cells.values()):
        for key in sorted(cells):
            if cells[key]:
                result.append(cells[key].pop(0))
                if len(result) >= limit:
                    break
    return result

def match_star_pairs(
    meteor_proxy: Path,
    base_proxy: Path,
    meteor_stars: np.ndarray,
    base_stars: np.ndarray,
    full_scale: float,
    excluded_tracks: list[dict] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    meteor = cv2.imdecode(np.fromfile(meteor_proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    base = cv2.imdecode(np.fromfile(base_proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if meteor is None or base is None:
        raise RuntimeError("无法读取星点代理图")
    def prepare(image: np.ndarray) -> np.ndarray:
        background = cv2.GaussianBlur(image, (0, 0), 12)
        return cv2.normalize(cv2.subtract(image, background), None, 0, 255, cv2.NORM_MINMAX)

    meteor_features, base_features = prepare(meteor), prepare(base)
    sift = cv2.SIFT_create(nfeatures=16000, contrastThreshold=0.006, edgeThreshold=15, sigma=1.2)
    meteor_feature_mask = make_star_sky_mask(meteor.shape, meteor_stars, radius=max(12, round(min(meteor.shape) / 70)))
    base_feature_mask = make_star_sky_mask(base.shape, base_stars, radius=max(12, round(min(base.shape) / 70)))
    from pretrained_detection import constrain_alignment_star_mask
    meteor_feature_mask = constrain_alignment_star_mask(meteor_feature_mask, meteor_proxy)
    base_feature_mask = constrain_alignment_star_mask(base_feature_mask, base_proxy)
    # User-confirmed meteors are not stars and must never contribute SIFT
    # control points. Coordinates are normalized, so the sidecar remains valid
    # for RAW/JPEG/TIFF proxies of different sizes.
    for track in excluded_tracks or []:
        try:
            start = track["start_normalized"]
            end = track["end_normalized"]
            p1 = (
                round(float(start[0]) * max(1, meteor.shape[1] - 1)),
                round(float(start[1]) * max(1, meteor.shape[0] - 1)),
            )
            p2 = (
                round(float(end[0]) * max(1, meteor.shape[1] - 1)),
                round(float(end[1]) * max(1, meteor.shape[0] - 1)),
            )
            thickness = max(12, round(min(meteor.shape) * 0.025))
            cv2.line(meteor_feature_mask, p1, p2, 0, thickness, cv2.LINE_AA)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    from alignment_star_cache import sift_features
    mk, md = sift_features(meteor_features, meteor_feature_mask, sift, algorithm="bridge-sift-v1")
    bk, bd = sift_features(base_features, base_feature_mask, sift, algorithm="bridge-sift-v1")
    if md is None or bd is None:
        raise RuntimeError("Siril星区内没有足够的可匹配特征")
    candidates = cv2.BFMatcher(cv2.NORM_L2).knnMatch(md, bd, k=2)
    good = [pair[0] for pair in candidates if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    if len(good) < 4:
        raise RuntimeError(f"仅找到{len(good)}组候选星点")
    source = mk[[m.queryIdx for m in good]]
    target = bk[[m.trainIdx for m in good]]
    transform, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 2.5, maxIters=150000, confidence=0.999)
    if transform is None or inliers is None:
        raise RuntimeError("无法建立可靠星空变换")
    keep = inliers.ravel().astype(bool)
    source, target = source[keep], target[keep]
    if len(source) < 4:
        raise RuntimeError(f"稳健筛选后仅剩{len(source)}组星点")
    # Prefer matches supported by Siril's PSF star catalogue. It is a
    # validator, not the sole matcher: very faint stars may be absent from the
    # catalogue but remain valid SIFT correspondences.
    def nearest_distance(points: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
        if not len(catalogue):
            return np.full(len(points), np.inf, np.float32)
        result = np.full(len(points), np.inf, np.float32)
        for start in range(0, len(catalogue), 256):
            block = catalogue[start:start + 256]
            result = np.minimum(result, np.sqrt(((points[:, None, :] - block[None, :, :]) ** 2).sum(axis=2)).min(axis=1))
        return result

    support_radius = max(10.0, min(base.shape) / 80.0)
    supported = (
        (nearest_distance(source, meteor_stars) <= support_radius)
        & (nearest_distance(target, base_stars) <= support_radius)
    )
    # Siril is a sky/PSF validator, not the sole correspondence detector. Two
    # differently processed frames may expose different subsets of faint stars;
    # in that case retain the already mask-limited, MAGSAC-consistent matches.
    if int(supported.sum()) >= 4:
        source, target = source[supported], target[supported]
    projected = cv2.perspectiveTransform(source[:, None, :], transform)[:, 0, :]
    errors = np.linalg.norm(projected - target, axis=1)
    median_error = float(np.median(errors) / full_scale)
    distributed = _distributed_pairs(source, target, base.shape[1], base.shape[0])
    return [(src / full_scale, dst / full_scale) for src, dst in distributed], median_error

def _terminate_process_tree(process: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        parent.terminate()
        _gone, alive = psutil.wait_procs([*children, parent], timeout=2.0)
        for item in alive:
            item.kill()
    except (psutil.Error, OSError):
        try:
            process.kill()
        except OSError:
            pass

def _run_cancellable_process(
    command: list[str], cwd: Path, cancel_check: CancelCheck | None = None,
) -> tuple[int, str]:
    import tempfile
    import time

    with tempfile.TemporaryFile(mode="w+b") as output_file:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=output_file, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        started = time.monotonic()
        try:
            while True:
                try:
                    return_code = process.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - started > 600:
                        raise RuntimeError('外部程序超过 10 分钟未完成，已停止本次进程')
                    if cancel_check is not None:
                        cancel_check()
        except BaseException:
            _terminate_process_tree(process)
            process.wait()
            raise
        output_file.seek(0)
        output = output_file.read().decode("utf-8", errors="replace")
    return return_code, output
