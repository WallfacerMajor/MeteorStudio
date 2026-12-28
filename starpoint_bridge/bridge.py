"""Read-only photographs -> Siril PSF centroids -> a NEW PTGui project."""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import tifffile
import rawpy
from meteor_raw_io import RAW_SUFFIXES
from alignment_star_cache import catalogue, extractor_identity
from starpoint_bridge.meteor_helpers import (siril_find_stars, filter_sky_stars, match_star_pairs,
                            _distributed_pairs, _run_cancellable_process)

SUFFIXES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'} | RAW_SUFFIXES

def digest(path, check=lambda: None):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(4 * 1024 * 1024):
            check()
            h.update(block)
    return h.hexdigest()


def stat_snapshot(path):
    stat = path.stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def make_proxy(path, output, longest=2400, *, allow_half_size=True):
    # Use stored raster coordinates, NEVER rotate the source according to EXIF.
    # A nontrivial EXIF orientation is rejected until its PTGui mapping is verified.
    raw_info = {}
    if path.suffix.lower() in RAW_SUFFIXES:
        try:
            with rawpy.imread(str(path)) as raw:
                sizes = raw.sizes
                width, height = int(sizes.width), int(sizes.height)
                half = allow_half_size and max(width, height) >= 4800
                # PTGui stores control points in unrotated, uncropped LibRaw
                # raster coordinates. Its camera orientation is a lens pose.
                rgb = raw.postprocess(user_flip=0, half_size=half,
                    use_camera_wb=True, no_auto_bright=True, output_bps=16,
                    gamma=(1, 1))
                expected = ((height + 1) // 2, (width + 1) // 2) if half else (height, width)
                if rgb.shape[:2] != expected:
                    raise ValueError('RAW 解码发生了未支持的尺寸变化')
                raw_info = {'decoder': 'LibRaw/rawpy', 'raw_flip': int(sizes.flip),
                            'raw_visible_size': [width, height]}
        except rawpy.LibRawError as e:
            raise ValueError(f'{path.name}: RAW 解码失败：{e}') from e
    else:
        rgb = read_raster(path)
    if rgb.ndim == 3 and rgb.shape[0] in (3, 4) and rgb.shape[-1] not in (3, 4):
        rgb = np.moveaxis(rgb, 0, -1)
    color = rgb[..., :3] if rgb.ndim == 3 else np.repeat(rgb[..., None], 3, axis=2)
    if rgb.ndim == 3:
        rgb = rgb[..., :3].astype(np.float32).mean(axis=2)
    if rgb.ndim != 2:
        raise ValueError(f'{path.name}: 不支持的图像维度')
    h, w = rgb.shape
    width, height = raw_info.get('raw_visible_size', (w, h))
    scale = min(1., longest / max(width, height), w / width, h / height)
    pw, ph = max(1, round(width * scale)), max(1, round(height * scale))
    gray = cv2.resize(rgb.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA)
    finite = gray[np.isfinite(gray)]
    if not finite.size:
        raise ValueError('图像无有效像素')
    lo, hi = float(np.percentile(finite, 1)), float(finite.max())
    gray = np.clip(np.nan_to_num((gray - lo) / max(hi - lo, 1e-6)), 0, 1)
    gray = np.uint8(np.sqrt(gray) * 255)
    color = cv2.resize(color.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA)
    color = np.uint8(np.sqrt(np.clip(np.nan_to_num((color - lo) / max(hi - lo, 1e-6)), 0, 1)) * 255)
    from pretrained_detection import write_alignment_sky_sidecar
    write_alignment_sky_sidecar(color, output)
    ok, encoded = cv2.imencode('.png', gray)
    if not ok:
        raise ValueError('无法创建检测缓存')
    encoded.tofile(output)
    return {'width': width, 'height': height, 'pw': pw, 'ph': ph, **raw_info}


def read_raster(path):
    with Image.open(path) as im:
        if im.getexif().get(274, 1) != 1:
            raise ValueError(f'{path.name}: EXIF 旋转方向不是 1，暂不支持，避免控制点坐标错位')
        if path.suffix.lower() not in {'.tif', '.tiff'}:
            from shared_photo_cache import cached_pillow_rgb
            rgb = cached_pillow_rgb(path)
        else:
            from shared_photo_cache import cached_tiff_array
            rgb = cached_tiff_array(path)
    return rgb


def validate_raw_geometry(data, paths, detected):
    for index, path in enumerate(paths):
        if path.suffix.lower() not in RAW_SUFFIXES:
            continue
        if index in detected:
            _, _, dims = detected[index]
            width, height = dims['width'], dims['height']
        else:
            raw = rawpy.RawPy()
            try:
                raw.open_file(str(path))
                width, height = raw.sizes.width, raw.sizes.height
            except rawpy.LibRawError as e:
                raise ValueError(f'{path.name}: 无法核对 RAW 尺寸：{e}') from e
            finally:
                raw.close()
        size = data['project']['imagegroups'][index].get('size')
        if size != [width, height]:
            raise ValueError(f'{path.name}: PTGui 尺寸 {size} 与 RAW 解码尺寸 '
                             f'{width}×{height} 不一致，停止输出以避免控制点错位')

def full_coordinates(points, dimensions):
    # OpenCV resize maps pixel centres, not the top-left corner of each pixel.
    scale = np.array([dimensions['width']/dimensions['pw'], dimensions['height']/dimensions['ph']])
    return (np.asarray(points) + .5) * scale - .5


def sparse_star_warning(star_file, count):
    if count >= 12:
        return None
    elongated = 0
    if Path(star_file).is_file():
        for line in Path(star_file).read_text(encoding='utf-8',errors='replace').splitlines():
            c = line.split()
            if len(c)<16 or line.startswith('#'):
                continue
            try:
                major,minor = sorted((float(c[7]),float(c[8])),reverse=True)
                if minor>.5 and major>12 and major/minor>3:
                    elongated += 1
            except ValueError:
                continue
    reason = '疑似明显拖线，星心定位不可靠' if elongated>=3 else '可用星心不足'
    return f'{reason}：仅 {count} 颗；若未连接，请排除该帧或人工复查'

def centroid_matches(a_path, b_path, a, b, dimensions):
    from starpoint_bridge.star_geometry import match_geometry
    try:
        source, target, error = match_geometry(a_path,b_path,a,b,dimensions)
        pairs = _distributed_pairs(source,target,dimensions['pw'],dimensions['ph'],limit=60)
        return pairs,error
    except (ValueError, cv2.error):
        return sift_centroid_matches(a_path,b_path,a,b,dimensions)


def sift_centroid_matches(a_path, b_path, a, b, dimensions):
    # SIFT is only a proposal generator. Every exported point is an actual Siril centroid.
    proposals, _ = match_star_pairs(a_path, b_path, a, b, 1.)
    if len(proposals) < 8:
        raise ValueError('星区特征不足 8 组')
    src = np.float32([p[0] for p in proposals])
    dst = np.float32([p[1] for p in proposals])
    transform, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.5)
    from starpoint_bridge.star_geometry import sane_transform
    if not sane_transform(transform,a,b):
        raise ValueError('无法建立星区变换')
    projected = cv2.perspectiveTransform(a[:, None, :], transform)[:, 0]
    distances = np.linalg.norm(projected[:, None] - b[None], axis=2)
    closest = distances.argmin(axis=1)
    reverse = distances.argmin(axis=0)
    candidates = [i for i, j in enumerate(closest)
                  if reverse[j] == i and distances[i, j] <= 3.0]
    if len(candidates) < 8:
        raise ValueError(f'仅 {len(candidates)} 组相互确认的 Siril 星心')
    source = a[candidates]
    target = b[closest[candidates]]
    model, mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 1.5,
                                    maxIters=20000, confidence=.999)
    if model is None or mask is None or not sane_transform(model,a,b):
        raise ValueError('星心几何验证失败')
    keep = mask.ravel().astype(bool)
    source, target = source[keep], target[keep]
    if len(source) < 8 or len(source) / len(candidates) < .5:
        raise ValueError('星心内点不足或匹配歧义过高')
    errors = np.linalg.norm(cv2.perspectiveTransform(source[:, None], model)[:, 0] - target, axis=1)
    if np.median(errors) > 1.0 or np.percentile(errors, 90) > 2.0:
        raise ValueError('星心重投影误差过大')
    area = cv2.contourArea(cv2.convexHull(target))
    if area < dimensions['pw'] * dimensions['ph'] * .005:
        raise ValueError('控制点过于集中或近似共线')
    pairs = _distributed_pairs(source, target, dimensions['pw'], dimensions['ph'], limit=60)
    return pairs, float(np.median(errors))

def project_images(data, directory):
    project = data.get('project', {})
    groups = project.get('imagegroups', [])
    if not groups:
        raise ValueError('仅支持 PTGui 11+ JSON 格式工程')
    paths = []
    for group in groups:
        images = group.get('images', [])
        if len(images) != 1:
            raise ValueError('暂不支持 HDR/多图分组工程，请使用每组一张图的工程')
        filename = images[0].get('filename')
        if not filename:
            raise ValueError('工程缺少图片路径')
        path = Path(filename)
        if not path.is_absolute():
            path = directory / path
        paths.append(path.resolve(strict=True))
    return paths

def append_points(data, paths, additions):
    result = copy.deepcopy(data)
    project = result['project']
    for group, path in zip(project['imagegroups'], paths):
        group['images'][0]['filename'] = str(path.resolve())
    project['pathseparator'] = '\\' if __import__('os').name == 'nt' else '/'
    existing = project.setdefault('controlpoints', [])
    def key(p):
        return (p.get('t'), tuple(p.get('0', [])), tuple(p.get('1', [])))
    seen = {key(p) for p in existing}
    for point in additions:
        point = copy.deepcopy(point)
        # PTGui JSON control-point tuples require integer pixel coordinates.
        # Keep subpixel precision in detection/matching, quantize only at export.
        for side in ('0', '1'):
            values = point[side]
            point[side] = [int(values[0]), int(values[1]),
                           round(float(values[2])), round(float(values[3]))]
        if key(point) not in seen:
            existing.append(point)
            seen.add(key(point))
    project['autocpdone'] = True
    project['hasbeenoptimized'] = False
    return result

def run(images, project_file, output_root, siril, ptgui=None, mode='adjacent',
        notify=lambda s: None, check=lambda: None, *, remove_existing_points=False,
        exact_directory=False, verify_sha256=False, image_progress=None):
    root = Path(output_root).resolve()
    original_data = None
    removed_points = 0
    originals = []
    if project_file:
        project_file = Path(project_file).resolve(strict=True)
        if exact_directory and root == project_file.parent:
            raise ValueError('输出目录请放在原 PTGui 工程目录之外')
        original_data = json.loads(project_file.read_text(encoding='utf-8-sig'))
        paths = project_images(original_data, project_file.parent)
        originals.append(project_file)
        if remove_existing_points:
            removed_points = len(original_data['project'].get('controlpoints', []))
            original_data['project']['controlpoints'] = []
    else:
        paths = [Path(p).resolve(strict=True) for p in images]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('请提供至少两张不同的照片')
    if mode not in {'adjacent', 'reference', 'all'}:
        raise ValueError('未知匹配方式')
    for path in paths:
        if path.suffix.lower() not in SUFFIXES:
            raise ValueError(f'不支持此照片格式：{path.name}')
        if root == path.parent:
            raise ValueError('输出目录请放在照片目录之外')
    from software_registry import software_program_path

    siril = software_program_path("siril", siril).absolute()
    ptgui = software_program_path("ptgui", ptgui).absolute() if ptgui else None
    if not siril.is_file():
        raise ValueError('请选择有效的 Siril CLI 程序')
    if original_data is None and (not ptgui or not Path(ptgui).is_file()):
        raise ValueError('从照片新建工程需要 PTGui 程序')
    root.mkdir(parents=True, exist_ok=True)
    import tempfile
    if exact_directory:
        if any(root.iterdir()):
            raise ValueError('控制点结果文件夹须为空')
        task = root
    else:
        task = Path(tempfile.mkdtemp(prefix=time.strftime('星点控制点_%Y%m%d_%H%M%S_'), dir=root))
    cache = task / 'cache'
    cache.mkdir()
    originals += paths
    notify('记录输入文件大小与修改时间…' if not verify_sha256 else '校验输入文件（SHA-256）…')
    signature = (lambda path: digest(path, check)) if verify_sha256 else stat_snapshot
    signatures = {}
    for path in originals:
        check()
        signatures[str(path)] = signature(path)
    report = {'format': 'starpoint-bridge-v1', 'images': [], 'pairs': [],
              'input_sha256' if verify_sha256 else 'input_stat': signatures,
              'output_project': None,
              'removed_existing_points': removed_points,
              'remove_existing_points': bool(project_file and remove_existing_points)}
    try:
        detected = {}
        decode_lock = threading.Lock()
        extractor = extractor_identity(Path(siril))

        def detect(index, path):
            record = {'index': index, 'path': str(path)}
            try:
                name = f'image_{index:04d}'
                proxy = cache / f'{name}.png'
                work = cache / name
                siril_log = cache / f'siril_{index:04d}.log'
                star_file = work / f'{name}_stars.lst'
                semantic = proxy.with_name(proxy.stem + '_semantic_sky.png')

                def extract():
                    with decode_lock:
                        check()
                        dims = make_proxy(path, proxy)
                    stars, log = siril_find_stars(Path(siril), proxy, work, name, cancel_check=check)
                    siril_log.write_text(log, encoding='utf-8')
                    from pretrained_detection import filter_alignment_stars
                    stars = filter_alignment_stars(filter_sky_stars(stars, (dims['ph'], dims['pw'])), proxy)
                    return stars, dims

                stars, dims, hit = catalogue(path, extractor, ("bridge-v1", 2400, True),
                                              (proxy, semantic, siril_log, star_file), extract, check)
                record.update(dims)
                record['star_cache_hit'] = hit
                np.savetxt(cache / f'centroids_{index:04d}.csv', stars, delimiter=',', header='x,y', comments='')
                record['stars'] = len(stars)
                warning = sparse_star_warning(work / f'{name}_stars.lst', len(stars))
                if warning:
                    record['warning'] = warning
                return record, (proxy, stars, dims)
            except (ValueError, RuntimeError, OSError, cv2.error) as e:
                check()
                record['error'] = str(e)
                return record, None

        if original_data is not None:
            validate_raw_geometry(original_data, paths, {})
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='control-points') as pool:
            inflight = {i: pool.submit(detect, i, paths[i]) for i in range(2)}
            for index, path in enumerate(paths):
                check()
                record, stars = inflight.pop(index).result()
                if (following := index + 2) < len(paths):
                    inflight[following] = pool.submit(detect, following, paths[following])
                report['images'].append(record)
                if stars is not None:
                    detected[index] = stars
                if image_progress is not None:
                    image_progress(index + 1, len(paths), record)
                note = record.get('error') or record.get('warning')
                notify(f'星点检测 {index+1}/{len(paths)}：{path.name}' + (f' · {note}' if note else ''))
        points = []
        edges = []
        if original_data is not None and mode == 'adjacent':
            for cp in original_data['project'].get('controlpoints',[]):
                if cp.get('t')!=0:
                    continue
                try:
                    i,j=cp['0'][0],cp['1'][0]
                    if type(i) is int and type(j) is int and 0<=i<len(paths) and 0<=j<len(paths) and i!=j:
                        edges.append((i,j))
                except (KeyError,IndexError,TypeError):
                    continue
        from starpoint_bridge.pair_schedule import schedule
        phase = None
        report['matching_mode'] = mode
        for i, j, stage in schedule(len(paths),mode,edges):
            check()
            if stage != phase:
                notify('开始' + stage + ('：只搜索尚未连通的分组，不重复尝试照片对' if stage=='全局补配' else ''))
                phase = stage
            notify(f'匹配 {paths[i].name} ↔ {paths[j].name}')
            record = {'a': i, 'b': j, 'points': 0, 'stage':stage}
            try:
                if i not in detected or j not in detected:
                    raise ValueError('该图片星点检测未通过')
                pa, a, da = detected[i]
                pb, b, db = detected[j]
                pairs, error = centroid_matches(pa, pb, a, b, db)
                aa = full_coordinates([p[0] for p in pairs], da)
                bb = full_coordinates([p[1] for p in pairs], db)
                for x, y in zip(aa, bb):
                    points.append({'t': 0, '0': [i, 0, *map(float, x)], '1': [j, 0, *map(float, y)]})
                record.update(points=len(pairs), median_proxy_error=error)
                edges.append((i, j))
            except (ValueError, RuntimeError, cv2.error) as e:
                record['error'] = str(e)
            report['pairs'].append(record)
            notify(f"  {record['points']} 组" + ('；' + record['error'] if 'error' in record else ''))
        # A disconnected graph is explicitly reported; never silently call it aligned.
        components = []
        remaining = set(range(len(paths)))
        while remaining:
            component = {min(remaining)}
            changed = True
            while changed:
                old = len(component)
                for i, j in edges:
                    if i in component or j in component:
                        component.update((i, j))
                changed = len(component) != old
            remaining -= component
            components.append(sorted(component))
        report['matched_components'] = components
        report['connected_images'] = len({i for edge in edges for i in edge})
        report['total_images'] = len(paths)
        report['isolated_images'] = [c[0]+1 for c in components if len(c)==1]
        notify(f"连接覆盖：{report['connected_images']}/{len(paths)} 张；{len(components)} 个分组")
        if report['isolated_images']:
            notify('未连接图片编号：' + ', '.join(map(str, report['isolated_images'])))
        if not points and not edges:
            raise ValueError('没有通过验证的星点对，未生成控制点工程；请查看报告')
        check()
        if original_data is None:
            skeleton = task / 'initial.pts'
            code, log = _run_cancellable_process([str(ptgui), '-createproject',
                *map(str, paths), '-output', str(skeleton)], task, check)
            (task / 'ptgui.log').write_text(log, encoding='utf-8')
            if code or not skeleton.is_file():
                raise RuntimeError('PTGui 新建工程失败，请查看 ptgui.log')
            original_data = json.loads(skeleton.read_text(encoding='utf-8-sig'))
            if project_images(original_data, task) != paths:
                raise ValueError('PTGui 改变了图片分组或顺序，停止写入以避免坐标错配')
        validate_raw_geometry(original_data, paths, detected)
        final = append_points(original_data, paths, points)
        notify('复核原照片与原工程未改变…')
        unchanged = True
        for path in originals:
            check()
            unchanged &= signature(path) == signatures[str(path)]
        report['inputs_unchanged'] = unchanged
        if not unchanged:
            raise RuntimeError('输入文件在运行期间发生变化，已停止输出')
        check()
        destination = task / 'StarPoints.pts'
        with destination.open('x', encoding='utf-8') as f:
            json.dump(final, f, ensure_ascii=False, indent=2, allow_nan=False)
        report['output_project'] = str(destination)
        report['added_points'] = len(points)
        report['needs_review'] = len(components) > 1
        notify(f'完成：{len(points)} 组控制点；{len(components)} 个连通分组。未执行优化或拼接。')
        return destination, report
    except BaseException as e:
        report['error'] = str(e)
        notify(f'停止：{e}；报告目录：{task}')
        raise
    finally:
        (task / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
