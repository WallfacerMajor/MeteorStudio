"""Isolated star-reduction experiment. Inputs and global Siril settings stay read-only."""
from pathlib import Path
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import queue
import shutil
import subprocess
import time
import threading

import numpy as np
import tifffile
from PIL import Image
try:
    import numexpr as _numexpr
    _numexpr.set_num_threads(4)
except ImportError:  # A source checkout without the optional wheel still works.
    _numexpr = None

STREAM_PAIR_PIXELS = 20_000_000


def _preview_source_strips(original, starless, height, rows, cancelled, pipeline_reads):
    """Yield bounded native strips; overlap read I/O with exact fit math.

    One queued strip plus the producer's current strip bounds read-ahead. The
    reader has its own FITS handles and releases them when the request ends.
    Cancellation and errors stop it before another full-image request starts.
    """
    if not pipeline_reads:
        for y in range(0, height, rows):
            if cancelled and cancelled():
                return
            end = min(y + rows, height)
            yield y, end, original[y:end], starless[y:end]
        return

    pending = queue.Queue(maxsize=1)
    stop = threading.Event()
    sentinel = object()

    def offer(item):
        while not stop.is_set():
            try:
                pending.put(item, timeout=.05)
                return True
            except queue.Full:
                pass
        return False

    def read():
        pair = (getattr(original, 'pair', None) or
                getattr(getattr(original, 'source', None), 'pair', None))
        if pair is not None:
            pair.local.background_pool = ThreadPoolExecutor(max_workers=1,
                thread_name_prefix='star-preview-second-fits')
        try:
            for y in range(0, height, rows):
                if stop.is_set() or (cancelled and cancelled()):
                    break
                end = min(y + rows, height)
                item = y, end, original[y:end], starless[y:end]
                if not offer(item):
                    break
        except Exception as error:
            offer(error)
        finally:
            offer(sentinel)
            source = getattr(original, 'source', None)
            pair = getattr(original, 'pair', None) or getattr(source, 'pair', None)
            if pair is not None:
                pair.release_thread()

    reader = threading.Thread(target=read, name='star-preview-fits-reader', daemon=True)
    reader.start()
    try:
        while True:
            if cancelled and cancelled():
                return
            try:
                item = pending.get(timeout=.05)
            except queue.Empty:
                continue
            if item is sentinel:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        # This runs in the preview worker, never on Tk's event loop.
        reader.join()


def _new_npy_stream(path, shape, dtype):
    """Write a standard C-order .npy header before sequential pixel strips."""
    stream = Path(path).open('wb', buffering=8 << 20)
    try:
        np.lib.format.write_array_header_1_0(stream, {
            'descr': np.lib.format.dtype_to_descr(np.dtype(dtype)),
            'fortran_order': False,
            'shape': tuple(shape),
        })
        return stream
    except Exception:
        stream.close()
        raise


def read_rgb(path, *, clip=True):
    path = Path(path)
    if path.suffix.lower() in ('.fit', '.fits', '.fts'):
        from astropy.io import fits
        with fits.open(path, mode='denywrite', memmap=False) as hdus:
            data = next((hdu.data for hdu in hdus if hdu.data is not None), None)
            if data is None:
                raise ValueError('FITS 中没有图像数据')
            pixels = np.asarray(data).squeeze()
            if pixels.ndim == 3 and pixels.shape[0] in (3, 4):
                pixels = pixels[:3].transpose(1, 2, 0)
            elif pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
                pixels = pixels[..., :3]
            elif pixels.ndim == 2:
                pixels = np.repeat(pixels[..., None], 3, axis=2)
            else:
                raise ValueError('仅支持单色或 RGB FITS 图像')
            maximum = np.iinfo(pixels.dtype).max if pixels.dtype.kind in 'ui' else 1
            # FITS stores its first row at the bottom; Siril's TIFF export is top-down.
            normalized = np.flipud(pixels.astype(np.float32) / maximum)
            return (np.clip(normalized, 0, 1) if clip else normalized), None
    if path.suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tf:
            try:
                pixels = tf.asarray()
            except (ValueError, NotImplementedError):
                import cv2
                pixels = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
                if pixels is None:
                    raise ValueError('无法解码此 TIFF')
                if pixels.ndim == 3:
                    pixels = pixels[..., :3][..., ::-1]
            tag = tf.pages[0].tags.get(34675)
            profile = tag.value if tag else None
        if pixels.ndim == 3 and pixels.shape[0] in (3, 4) and pixels.shape[-1] not in (3, 4):
            pixels = pixels.transpose(1, 2, 0)
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        pixels = pixels[..., :3]
        maximum = np.iinfo(pixels.dtype).max if pixels.dtype.kind in 'ui' else 1
        normalized = pixels.astype(np.float32)/maximum
        return (np.clip(normalized, 0, 1) if clip else normalized), profile
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), np.float32)/255, im.info.get('icc_profile')


def write_rgb(path, array, profile=None):
    tags = [(34675, 'B', len(profile), profile, False)] if profile else []
    tifffile.imwrite(path, np.rint(np.clip(array, 0, 1)*65535).astype(np.uint16),
                     photometric='rgb', metadata=None, extratags=tags)


def midtones(x, m):
    return ((1-m)*x)/np.maximum(1e-12, m-(2*m-1)*x)


def reduce_siril_preview(original, starless, amount):
    """Algebraic form of the DSA/Siril transfer below, including its RGB channels.

    Cancel the background complement analytically to avoid 0/0 at white pixels.
    The GPL attribution for the transfer expression also applies to this function.
    """
    amount=float(np.clip(amount,0,1))
    if amount==0:return original.copy()
    m=.5+.45*amount
    if _numexpr is not None and original.size >= 200_000:
        # Fuse the DSA expression without allocating several native-size
        # intermediates. Four threads cap parallelism beside the Tk worker.
        m32=np.float32(m)
        k32=np.float32(2*m32-1)
        reduced=_numexpr.evaluate('1-(1-original)*(m32-k32*starless)/(m32-k32*original)')
        return np.clip(reduced,0,1,out=reduced)
    return np.clip(1-(1-original)*(m-(2*m-1)*starless)/(m-(2*m-1)*original),0,1)


def preview_levels(original, starless):
    import cv2
    if original.shape!=starless.shape:raise ValueError('原图与无星背景的尺寸不一致')
    levels=[(original,starless)]
    while max(levels[-1][0].shape[:2])>1600:
        a,b=levels[-1];size=(max(1,a.shape[1]//2),max(1,a.shape[0]//2))
        levels.append((cv2.resize(a,size,interpolation=cv2.INTER_AREA),cv2.resize(b,size,interpolation=cv2.INTER_AREA)))
    return levels


def reduce_local(original, starless, amount):
    """Screen-residual tone compression with one linked RGB gain per pixel.

    This experimental variant is deliberately distinct from DSA's channel-wise
    original/background transfer. It preserves the hue ratios of the extracted
    screen layer and bounds output between estimated background and original.
    """
    amount = float(np.clip(amount, 0, 1))
    if amount == 0:
        return original.copy()
    buffered = (original.shape == starless.shape and
                original.dtype == np.float32 and starless.dtype == np.float32)
    if buffered:
        # Native FITS strips are float32. Keep the original ufunc order while
        # reusing the large headroom and star buffers across each expression.
        background = np.empty_like(starless)
        np.clip(starless, 0, 1, out=background)
        np.minimum(background, original, out=background)
        headroom = np.subtract(1, background)
        denominator = np.maximum(headroom, 1e-6)
        stars = np.subtract(original, background)
        np.divide(stars, denominator, out=stars)
        del denominator
        np.clip(stars, 0, 1, out=stars)
    else:
        background = np.minimum(np.clip(starless, 0, 1), original)
        stars = np.clip((original-background)/np.maximum(1-background, 1e-6), 0, 1)
    peak = stars.max(axis=2)
    m = .5+.45*amount
    compressed = midtones(peak, m)
    gain = np.divide(compressed, peak, out=np.ones_like(peak), where=peak>1e-8)
    if buffered:
        np.multiply(headroom, stars, out=headroom)
        np.multiply(headroom, gain[..., None], out=headroom)
        np.add(background, headroom, out=headroom)
        return np.clip(headroom, background, original, out=headroom)
    return np.clip(background+(1-background)*stars*gain[..., None], background, original)


def reduce_strong_preview(original, starless, amount):
    """Directly attenuate the positive star signal; distinct from Siril/DSA.

    At 0% preserve the reconstructed original exactly, including any pixels
    below the selected background. At 100% return that background exactly.
    """
    amount = float(np.clip(amount, 0, 1))
    if amount == 0:
        return original.copy()
    if amount == 1:
        return starless.copy()
    return np.clip(starless + np.maximum(original-starless, 0) * (1-amount), 0, 1)


def _encoded_reduced_strip(source_o, source_b, amount, transform):
    reduced = transform(source_o, source_b, amount)
    return np.rint(np.clip(reduced, 0, 1) * 65535).astype(np.uint16).tobytes()


def write_reduced_tiff(path, original, starless, amount, method, profile=None,
                       progress=None, pipeline_reads=False):
    """Write the full resolution result in bounded strips, without another full image buffer."""
    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('原图与无星背景的尺寸或通道数不一致')
    if method not in ('local', 'siril', 'strong'):
        raise ValueError('未知缩星算法')
    transform = {'local': reduce_local, 'siril': reduce_siril_preview,
                 'strong': reduce_strong_preview}[method]
    height, width, _ = original.shape
    rows = max(1, min(256, 262144 // width))
    path = Path(path)
    # Stream complete TIFF strips. A writable full-frame mapping would retain
    # touched output pages in the process working set on large panoramas.
    with closing(_preview_source_strips(original, starless, height, rows, None,
                                        pipeline_reads)) as inputs:
        def strips():
            for y, end, source_o, source_b in inputs:
                yield _encoded_reduced_strip(source_o, source_b, amount, transform)
                if progress and (y == 0 or end == height or y//rows % 32 == 0):
                    progress(end, height)
        with tifffile.TiffWriter(path, bigtiff=height * width * 6 >= 2**32 - 65536) as writer:
            writer.write(strips(), shape=original.shape, dtype=np.uint16,
                         photometric='rgb', metadata=None, iccprofile=profile,
                         rowsperstrip=rows)


def write_reduced_tiff_pair(local_path, siril_path, original, starless, amount,
                            profile=None, progress=None):
    """Write both native tiled methods from one bounded FITS strip read."""
    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('原图与无星背景的尺寸或通道数不一致')
    height, width, _ = original.shape
    rows = max(1, min(256, 262144 // width))
    expected = height * width * 3 * 2
    paths = (Path(local_path), Path(siril_path))
    positions = []
    for path in paths:
        with tifffile.TiffWriter(path, bigtiff=expected >= 2**32 - 65536) as writer:
            position = writer.write(
                None, shape=original.shape, dtype=np.uint16, photometric='rgb',
                metadata=None, iccprofile=profile, rowsperstrip=rows,
                returnoffset=True)
        if (not isinstance(position,tuple) or len(position)!=2 or
                not all(isinstance(value,int) for value in position)):
            raise OSError('TIFF 连续写入偏移无效')
        offset, length = position
        if offset <= 0 or length != expected or path.stat().st_size < offset + length:
            raise OSError('TIFF 连续写入空间不足')
        positions.append(offset)
    with (paths[0].open('r+b', buffering=0) as local_file,
          paths[1].open('r+b', buffering=0) as siril_file,
          closing(_preview_source_strips(original, starless, height, rows,
                                         None, True)) as strips):
        local_file.seek(positions[0])
        siril_file.seek(positions[1])
        for y, end, source_o, source_b in strips:
            for output, transform in ((local_file, reduce_local),
                                      (siril_file, reduce_siril_preview)):
                data = _encoded_reduced_strip(source_o, source_b, amount, transform)
                if output.write(data) != len(data):
                    raise OSError('TIFF 条带写入不完整')
            if progress and (y == 0 or end == height or y // rows % 32 == 0):
                progress(end,height)
        if (local_file.tell() != positions[0] + expected or
                siril_file.tell() != positions[1] + expected):
            raise OSError('TIFF 写入长度不完整')
    source = getattr(original, 'source', original)
    pair = getattr(source, 'pair', None)
    if pair is not None:
        pair.validate()


def _accumulate_preview_strip(result, horizontal, start, span):
    out_height = result.shape[0]
    for local_y, row in enumerate(horizontal):
        source_y = start + local_y
        first = max(0, int(source_y / span))
        last = min(out_height - 1, int(np.nextafter((source_y + 1) / span, -np.inf)))
        for target_y in range(first, last + 1):
            overlap = min(source_y + 1, (target_y + 1) * span) - max(source_y, target_y * span)
            if overlap > 0:
                weight = np.float32(overlap / span)
                result[target_y] += row * weight


def _completed_preview_rows(end, height, span, out_height):
    return (out_height if end == height else
            min(out_height, int(np.floor(np.nextafter(end / span, -np.inf)))))


def render_reduced_viewport_pair(original, starless, amount, size, progress=None,
                                 cancelled=None, pipeline_reads=False,
                                 pipeline_max_rows=None, siril_partial=None,
                                 local_partial=None):
    """Calculate both downscaled views from one bounded native source scan."""
    import cv2

    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('原图与无星背景的尺寸或通道数不一致')
    height, width, _ = original.shape
    out_width, out_height = size
    if out_width < 1 or out_height < 1 or (out_width >= width and out_height >= height):
        raise ValueError('双方案共享预览仅适用于缩小的视口')
    rows = max(8, min(128, 2_000_000 // width))
    if pipeline_reads and pipeline_max_rows is not None:
        rows = min(rows, pipeline_max_rows)
    results = {method: np.zeros((out_height, out_width, 3), np.float32)
               for method in ('local', 'siril')}
    span = height / out_height
    reported = 0
    partial_rows = max(8, (out_height + 24) // 25)
    last_partial = 0.0
    with closing(_preview_source_strips(original, starless, height, rows, cancelled,
                                        pipeline_reads)) as strips:
        for y, end, source_o, source_b in strips:
            if cancelled and cancelled():
                return None
            for method, transform in (('local', reduce_local),
                                      ('siril', reduce_siril_preview)):
                if cancelled and cancelled():
                    return None
                reduced = transform(source_o, source_b, amount)
                horizontal = cv2.resize(reduced, (out_width, end-y),
                                        interpolation=cv2.INTER_AREA)
                _accumulate_preview_strip(results[method], horizontal, y, span)
                del reduced, horizontal
            if siril_partial or local_partial:
                completed = _completed_preview_rows(end, height, span, out_height)
                now = time.monotonic()
                if (completed > reported and
                        (end == height or (completed-reported >= partial_rows and
                                           now-last_partial >= .23))):
                    if cancelled and cancelled():
                        return None
                    if local_partial:
                        local_band = np.rint(
                            np.clip(results['local'][reported:completed], 0, 1) * 255
                        ).astype(np.uint8)
                        local_partial(reported, completed, local_band)
                    if siril_partial:
                        siril_band = np.rint(
                            np.clip(results['siril'][reported:completed], 0, 1) * 255
                        ).astype(np.uint8)
                        siril_partial(reported, completed, siril_band)
                    reported, last_partial = completed, now
            if progress:
                progress(end, height)
    if cancelled and cancelled():
        return None
    return {method: np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)
            for method, result in results.items()}


def render_reduced_viewport(original, starless, amount, method, size, progress=None,
                            cancelled=None, pipeline_reads=False, pipeline_max_rows=None,
                            partial=None, outer_anchors_out=None):
    """Render a viewport in export order: transform native pixels, then resize.

    For a fit-to-window image, only a bounded number of original rows are in
    memory at once. The vertical area average is accumulated on the final grid
    so strips have the same sample coordinates as one whole-image resize.
    ``None`` means a newer viewport or strength superseded this request.
    """
    import cv2

    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('原图与无星背景的尺寸或通道数不一致')
    if method not in ('local', 'siril', 'strong'):
        raise ValueError('未知缩星算法')
    if outer_anchors_out is not None and method != 'siril':
        raise ValueError('强度锚点仅适用于 Siril 预览')
    height, width, _ = original.shape
    out_width, out_height = size
    if out_width < 1 or out_height < 1:
        raise ValueError('预览视口尺寸无效')
    transform = {'local': reduce_local, 'siril': reduce_siril_preview,
                 'strong': reduce_strong_preview}[method]
    rows = max(8, min(128, 2_000_000 // width))
    if pipeline_reads and pipeline_max_rows is not None:
        rows = min(rows, pipeline_max_rows)
    if outer_anchors_out is not None and out_width >= width and out_height >= height:
        raise ValueError('强度锚点仅适用于缩小的视口')
    if out_width >= width and out_height >= height:
        native = np.empty((height, width, 3), np.uint8)
        for y in range(0, height, rows):
            if cancelled and cancelled():
                return None
            end = min(y + rows, height)
            native[y:end] = np.rint(np.clip(transform(original[y:end], starless[y:end], amount), 0, 1) * 255).astype(np.uint8)
            if progress:
                progress(end, height)
        if (out_width, out_height) == (width, height):
            return native
        return cv2.resize(native, size, interpolation=cv2.INTER_LINEAR)

    with_anchors = outer_anchors_out is not None
    result = np.zeros((out_height, out_width, 9 if with_anchors else 3), np.float32)
    span = height / out_height
    reported = 0
    partial_rows = max(8, (out_height + 24) // 25)
    last_partial = 0.0
    with closing(_preview_source_strips(original, starless, height, rows, cancelled, pipeline_reads)) as strips:
        for y, end, source_o, source_b in strips:
            if cancelled and cancelled():
                return None
            reduced = transform(source_o, source_b, amount)
            horizontal = cv2.resize(reduced, (out_width, end-y), interpolation=cv2.INTER_AREA)
            if with_anchors:
                target = (out_width, end-y)
                first = cv2.resize(source_o, target, interpolation=cv2.INTER_AREA)
                last = (horizontal if amount == 1 else
                        cv2.resize(reduce_siril_preview(source_o, source_b, 1), target,
                                   interpolation=cv2.INTER_AREA))
                horizontal = np.concatenate((horizontal, first, last), axis=2)
            _accumulate_preview_strip(result, horizontal, y, span)
            if partial:
                # Only rows whose entire native source interval has been
                # accumulated are publishable. A displayed band is therefore
                # byte-for-byte the corresponding band of the final viewport.
                completed = _completed_preview_rows(end, height, span, out_height)
                now = time.monotonic()
                if (completed > reported and
                        (end == height or (completed-reported >= partial_rows and
                                           now-last_partial >= .23))):
                    if cancelled and cancelled():
                        return None
                    band = np.rint(np.clip(result[reported:completed, :, :3], 0, 1) * 255).astype(np.uint8)
                    partial(reported, completed, band)
                    reported, last_partial = completed, now
            if progress:
                progress(end, height)
    if cancelled and cancelled():
        return None
    image = np.rint(np.clip(result[:, :, :3], 0, 1) * 255).astype(np.uint8)
    if with_anchors:
        outer_anchors_out['zero'] = result[:, :, 3:6]
        outer_anchors_out['full'] = result[:, :, 6:9]
    return image


def render_strong_components(original, starless, size, progress=None, cancelled=None,
                             pipeline_reads=False, pipeline_max_rows=None,
                             include_original=True, partial=None):
    """Area-sample native B and max(O-B, 0) for one strong-mode viewport.

    Positive strengths blend these two small viewport arrays. The exact 0%
    endpoint requires a separate native O pass wherever O<B. The default
    retains O for existing callers; the live positive cache omits it.
    """
    import cv2

    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('原图与无星背景的尺寸或通道数不一致')
    height, width, _ = original.shape
    out_width, out_height = size
    if out_width < 1 or out_height < 1:
        raise ValueError('预览视口尺寸无效')
    if out_width >= width and out_height >= height:
        return None  # A 1:1 viewport uses the bounded native-pixel renderer.
    if partial is not None and include_original:
        raise ValueError('精确分段仅适用于 B/P 视口缓存')
    rows = max(8, min(128, 2_000_000 // width))
    if pipeline_reads and pipeline_max_rows is not None:
        rows = min(rows, pipeline_max_rows)
    result = np.zeros((out_height, out_width, 9 if include_original else 6), np.float32)
    span = height / out_height
    reported = 0
    partial_rows = max(8, (out_height + 24) // 25)
    last_partial = 0.0
    with closing(_preview_source_strips(original, starless, height, rows, cancelled, pipeline_reads)) as strips:
        for y, end, source_o, source_b in strips:
            if cancelled and cancelled():
                return None
            target = (out_width, end-y)
            background = cv2.resize(source_b, target, interpolation=cv2.INTER_AREA)
            positive = cv2.resize(np.maximum(source_o-source_b, 0), target,
                                  interpolation=cv2.INTER_AREA)
            if include_original:
                horizontal = np.concatenate((
                    cv2.resize(source_o, target, interpolation=cv2.INTER_AREA),
                    background, positive), axis=2)
            else:
                horizontal = np.concatenate((background, positive), axis=2)
            for local_y, row in enumerate(horizontal):
                source_y = y + local_y
                first = max(0, int(source_y / span))
                last = min(out_height - 1, int(np.nextafter((source_y + 1) / span, -np.inf)))
                for target_y in range(first, last + 1):
                    overlap = min(source_y + 1, (target_y + 1) * span) - max(source_y, target_y * span)
                    if overlap > 0:
                        result[target_y] += row * np.float32(overlap / span)
            if partial:
                completed = (out_height if end == height else
                             min(out_height, int(np.floor(np.nextafter(end / span, -np.inf)))))
                now = time.monotonic()
                if (completed > reported and
                        (end == height or (completed-reported >= partial_rows and
                                           now-last_partial >= .23))):
                    if cancelled and cancelled():
                        return None
                    partial(reported, completed, result[reported:completed].copy())
                    reported, last_partial = completed, now
            if progress:
                progress(end, height)
    if cancelled and cancelled():
        return None
    if include_original:
        return result[..., :3], result[..., 3:6], result[..., 6:9]
    return None, result[..., :3], result[..., 3:6]


def blend_strong_components(components, amount):
    original, background, positive = components
    amount = float(np.clip(amount, 0, 1))
    if amount == 0:
        if original is None:
            raise ValueError('0% 强去星预览需要原像素原图')
        result = original
    elif amount == 1:
        result = background
    else:
        result = background + positive * (1-amount)
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)


def prepare_siril_preview_curve(zero, middle, full, base):
    """Prepare a bounded display-only strength curve from native-area anchors.

    The curve passes through exact native-area 0%, ``base`` and 100% views.
    A guarded fractional-linear fit follows the Siril transfer's dependence
    on strength. Mixed-sign/cancelled pixels use a bounded quadratic fallback.
    This cache has no role in 16-bit export.
    """
    base = float(base)
    if not .01 < base < .99:
        raise ValueError('快速预览的中间强度必须在 1% 至 99% 之间')
    zero = np.array(zero, dtype=np.float32, copy=True)
    middle = np.asarray(middle, dtype=np.float32)
    full = np.asarray(full, dtype=np.float32)
    if zero.shape != middle.shape or zero.shape != full.shape or zero.ndim != 3 or zero.shape[2] != 3:
        raise ValueError('快速预览锚点尺寸不一致')
    middle_drop = zero - middle
    endpoint_drop = zero - full
    ratio = np.divide(middle_drop, base*endpoint_drop, out=np.zeros_like(middle_drop),
                      where=np.abs(endpoint_drop) > 1e-5)
    ratio_den = ratio*base-1
    curve = np.divide(1-ratio, ratio_den, out=np.zeros_like(ratio),
                      where=np.abs(ratio_den) > 1e-5)
    valid = ((np.abs(endpoint_drop) > 1e-5) & (np.abs(ratio_den) > 1e-5) &
             (middle_drop*endpoint_drop >= 0) & (curve >= -.9) & (curve <= .9))
    curve = np.where(valid, curve, 0).astype(np.float32)
    coefficient = (endpoint_drop*(1+curve)).astype(np.float32)
    # Unchanged pixels already have zero coefficient, so they need no
    # per-strength fallback entries (large black margins can dominate a view).
    unchanged = (middle_drop == 0) & (endpoint_drop == 0)
    indices = np.flatnonzero(~valid & ~unchanged)
    flat_zero = zero.ravel()[indices]
    flat_middle = middle.ravel()[indices]
    flat_full = full.ravel()[indices]
    second = ((flat_middle-flat_zero)/base-(flat_full-flat_zero))/(base-1)
    first = flat_full-flat_zero-second
    return {'zero': zero, 'coefficient': coefficient, 'curve': curve, 'base': base,
            'fallback': (indices, flat_zero, flat_middle, flat_full, first, second)}


def blend_siril_preview_curve(prepared, amount):
    """Render a near-instant approximate RGB viewport; never use for export."""
    zero = prepared['zero']
    coefficient = prepared['coefficient']
    curve = prepared['curve']
    amount = np.float32(np.clip(amount, 0, 1))
    if _numexpr is not None and zero.size >= 200_000:
        quick = _numexpr.evaluate('zero-amount*coefficient/(1+amount*curve)')
    else:
        quick = zero-amount*coefficient/(1+amount*curve)
    indices, flat_zero, flat_middle, flat_full, first, second = prepared['fallback']
    if indices.size:
        values = flat_zero+first*amount+second*amount*amount
        low, high = (flat_zero, flat_middle) if amount <= prepared['base'] else (flat_middle, flat_full)
        quick.ravel()[indices] = np.minimum(np.maximum(values, np.minimum(low, high)), np.maximum(low, high))
    return np.rint(np.clip(quick, 0, 1) * 255).astype(np.uint8)


class BoundedNpyArray:
    """Read only the requested .npy strip, then release its file mapping.

    A persistent file map keeps every scanned page in the process working set
    on Windows. A 23k×16k pair can therefore crowd out physical RAM even when
    private/commit memory stays low. This wrapper leaves the float32 cache on
    disk at full precision and keeps only the requested strip resident.
    """
    def __init__(self, path):
        self.path = Path(path)
        mapping = np.load(self.path, mmap_mode='r')
        try:
            self.shape = mapping.shape
            self.dtype = mapping.dtype
            self.ndim = mapping.ndim
            self.nbytes = mapping.nbytes
            self.offset = mapping.offset
            self.row_bytes = self.shape[1] * self.shape[2] * self.dtype.itemsize if self.ndim == 3 else None
        finally:
            mapping._mmap.close()

    def __getitem__(self, key):
        if isinstance(key, slice):
            key = (key, slice(None))
        if (self.ndim == 3 and isinstance(key, tuple) and len(key) == 2
                and isinstance(key[0], slice) and isinstance(key[1], slice)):
            y0, y1, ys = key[0].indices(self.shape[0])
            x0, x1, xs = key[1].indices(self.shape[1])
            if ys == xs == 1 and x0 == 0 and x1 == self.shape[1]:
                result = np.empty((max(0,y1-y0), self.shape[1], self.shape[2]), self.dtype)
                with self.path.open('rb', buffering=0) as stream:
                    stream.seek(self.offset + y0*self.row_bytes)
                    view = memoryview(result).cast('B')
                    read = stream.readinto(view)
                    if read != len(view):
                        raise OSError('预览缓存读取不完整')
                return result
        mapping = np.load(self.path, mmap_mode='r')
        try:
            return np.array(mapping[key], copy=True)
        finally:
            mapping._mmap.close()


class LazyFitsPair:
    """Reconstruct an RGB Siril mask pair from bounded read-only FITS sections.

    HDU handles are private to each reader thread, so a viewport read on Tk's
    thread cannot wait for a full preview strip in the worker. No full-frame
    normalized cache is written or mapped into private address space.
    """
    VERSION = 1

    def __init__(self, stars_path, background_path, expected=None):
        from astropy.io import fits
        self.paths = (Path(stars_path).resolve(), Path(background_path).resolve())
        self.stamps = tuple(self._stamp(path) for path in self.paths)
        if expected is not None and tuple(expected) != self.stamps:
            raise ValueError('输入 FITS 已变化，请重新导入星点图和无星图')
        self.local = threading.local()
        self.states = []
        self.states_lock = threading.Lock()
        self.closed = False
        with fits.open(self.paths[0], mode='denywrite', memmap=False) as stars, fits.open(self.paths[1], mode='denywrite', memmap=False) as background:
            sh = next((h for h in stars if h.shape), None)
            bh = next((h for h in background if h.shape), None)
            if sh is None or bh is None:
                raise ValueError('FITS 中没有图像数据')
            self.shape, stars_order = self._layout(sh)
            other_shape, background_order = self._layout(bh)
            self.orders = stars_order, background_order
            if self.shape != other_shape:
                raise ValueError('星点图与无星图的尺寸或通道数不一致')
            self.source_shapes = (tuple(sh.shape), tuple(bh.shape))
            self.source_dtypes = (str(sh.section[:1, :1, :1].dtype) if len(sh.shape)==3 else str(sh.section[:1, :1].dtype),
                                  str(bh.section[:1, :1, :1].dtype) if len(bh.shape)==3 else str(bh.section[:1, :1].dtype))
            self.raw_offsets = tuple(
                h.fileinfo()['datLoc'] if order == 'first' and h.header.get('BITPIX') == -32
                and float(h.header.get('BSCALE', 1)) == 1 and float(h.header.get('BZERO', 0)) == 0
                and 'BLANK' not in h.header else None
                for h, order in ((sh, stars_order), (bh, background_order))
            )
        self.original = LazyFitsView(self, 'original')
        self.background = LazyFitsView(self, 'background')

    @staticmethod
    def _stamp(path):
        st = path.stat()
        return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}

    @staticmethod
    def _layout(hdu):
        shape = hdu.shape
        if len(shape) == 3 and shape[0] in (3, 4):
            return (shape[1], shape[2], 3), 'first'
        if len(shape) == 3 and shape[-1] in (3, 4):
            return (shape[0], shape[1], 3), 'last'
        if len(shape) == 2:
            return (shape[0], shape[1], 3), 'mono'
        raise ValueError('仅支持单色或 RGB FITS 图像')

    def validate(self):
        try:
            current = tuple(self._stamp(path) for path in self.paths)
        except OSError:
            current = None
        if self.closed or current != self.stamps:
            raise ValueError('输入 FITS 已变化，请重新导入星点图和无星图；现有画面已保留')

    def _state(self):
        from astropy.io import fits
        state = getattr(self.local, 'state', None)
        if state is None:
            self.validate()
            files = tuple(fits.open(path, mode='denywrite', memmap=False) for path in self.paths)
            raw_files = tuple(path.open('rb', buffering=0) if offset is not None else None
                              for path, offset in zip(self.paths, self.raw_offsets))
            state = {'files': files, 'raw_files': raw_files,
                     'hdus': tuple(next(h for h in f if h.shape) for f in files), 'key': None}
            self.local.state = state
            with self.states_lock:
                self.states.append(state)
        return state

    def _rows(self, hdu, order, raw_file, raw_offset, y0, y1, x0, x1, sample_step=1):
        height = self.shape[0]
        width = self.shape[1]
        start, stop = height-y1, height-y0
        if raw_file is not None:
            # Standard unscaled float32 planar FITS. Read a full-width strip
            # contiguously, or only the requested columns for a zoomed ROI.
            # Both paths use bounded buffers and leave the source read-only.
            # Scaled/integer/BLANK FITS continue through Astropy below.
            raw = np.empty((3, y1-y0, x1-x0), dtype='>f4')
            for channel in range(3):
                if x0 == 0 and x1 == width:
                    raw_file.seek(raw_offset + ((channel*height+start)*width)*4)
                    view = memoryview(raw[channel]).cast('B')
                    if raw_file.readinto(view) != len(view):
                        raise OSError('FITS 条带读取不完整')
                else:
                    for row in range(y1-y0):
                        raw_file.seek(raw_offset + ((channel*height+start+row)*width+x0)*4)
                        view = memoryview(raw[channel, row]).cast('B')
                        if raw_file.readinto(view) != len(view):
                            raise OSError('FITS 局部条带读取不完整')
            view = raw.transpose(1, 2, 0)[::-1]
        elif order == 'first':
            view = hdu.section[:3, start:stop, x0:x1].transpose(1, 2, 0)[::-1]
        elif order == 'last':
            view = hdu.section[start:stop, x0:x1, :3][::-1]
        else:
            view = np.repeat(hdu.section[start:stop, x0:x1][::-1, :, None], 3, axis=2)
        if sample_step != 1:
            view = view[:, ::sample_step]
        maximum = np.iinfo(view.dtype).max if view.dtype.kind in 'ui' else 1
        return view.astype(np.float32) / maximum

    def read(self, kind, y0, y1, x0, x1):
        self.validate()
        state = self._state()
        key = (y0, y1, x0, x1)
        if state['key'] != key:
            pool = getattr(self.local, 'background_pool', None)
            parallel = (pool is not None and all(state['raw_files']))
            if parallel:
                future = pool.submit(self._rows, state['hdus'][1], self.orders[1],
                                     state['raw_files'][1], self.raw_offsets[1], y0, y1, x0, x1)
                try:
                    stars = self._rows(state['hdus'][0], self.orders[0], state['raw_files'][0],
                                       self.raw_offsets[0], y0, y1, x0, x1)
                finally:
                    # The second source owns a distinct read-only descriptor;
                    # finish its strip before reusing or closing either handle.
                    background = future.result()
            else:
                stars = self._rows(state['hdus'][0], self.orders[0], state['raw_files'][0], self.raw_offsets[0], y0, y1, x0, x1)
                background = self._rows(state['hdus'][1], self.orders[1], state['raw_files'][1], self.raw_offsets[1], y0, y1, x0, x1)
            np.clip(background, 0, 1, out=background)
            np.add(stars, background, out=stars)
            np.clip(stars, 0, 1, out=stars)
            state['key'], state['original'], state['background'] = key, stars, background
        return state[kind]

    def sampled_original(self, step=8, progress=None):
        """Fast full-frame source placeholder; exact result still reads native pixels."""
        if step < 1:
            raise ValueError('原图占位采样步长必须为正数')
        self.validate()
        height, width, _ = self.shape
        sampled = np.empty(((height+step-1)//step, (width+step-1)//step, 3), np.float32)
        had_state = getattr(self.local, 'state', None) is not None
        try:
            state = self._state()
            for index, y in enumerate(range(0, height, step)):
                if index and index % 64 == 0:
                    self.validate()
                stars = self._rows(state['hdus'][0], self.orders[0], state['raw_files'][0],
                                   self.raw_offsets[0], y, y+1, 0, width, step)
                background = self._rows(state['hdus'][1], self.orders[1], state['raw_files'][1],
                                        self.raw_offsets[1], y, y+1, 0, width, step)
                np.clip(background, 0, 1, out=background)
                np.add(stars, background, out=stars)
                np.clip(stars, 0, 1, out=stars)
                sampled[index] = stars[0]
                if progress and (index == 0 or index+1 == sampled.shape[0] or index % 250 == 0):
                    progress(index+1, sampled.shape[0])
            self.validate()
        finally:
            if not had_state:
                self.release_thread()
        return sampled

    def release_thread(self):
        """Close a short-lived preview reader's private FITS descriptors."""
        state = getattr(self.local, 'state', None)
        pool = getattr(self.local, 'background_pool', None)
        if pool is not None:
            self.local.background_pool = None
            pool.shutdown(wait=True, cancel_futures=True)
        if state is None:
            return
        self.local.state = None
        with self.states_lock:
            for index, candidate in enumerate(self.states):
                if candidate is state:
                    del self.states[index]
                    break
        for file in state['raw_files']:
            if file is not None:
                file.close()
        for file in state['files']:
            file.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        with self.states_lock:
            states, self.states = self.states, []
        for state in states:
            for file in state['raw_files']:
                if file is not None:file.close()
            for file in state['files']:
                file.close()

    def __del__(self):
        if hasattr(self, 'states'):
            self.close()


class LazyFitsView:
    def __init__(self, pair, kind):
        self.pair, self.kind = pair, kind
        self.shape, self.ndim, self.dtype = pair.shape, 3, np.dtype(np.float32)
        self.nbytes = int(np.prod(self.shape)) * 4

    def __getitem__(self, key):
        if isinstance(key, slice):
            key = (key, slice(None))
        if not isinstance(key, tuple) or len(key) != 2 or not all(isinstance(item, slice) for item in key):
            raise TypeError('FITS 预览仅支持二维连续切片')
        y0, y1, ys = key[0].indices(self.shape[0])
        x0, x1, xs = key[1].indices(self.shape[1])
        if ys != 1 or xs != 1:
            raise ValueError('FITS 预览仅支持连续切片')
        return self.pair.read(self.kind, y0, y1, x0, x1)


class BoundedTiffArray:
    """Read only a selected region of an uncompressed TIFF at a time."""
    def __init__(self, path):
        self.path = Path(path)
        mapping = tifffile.memmap(self.path, mode='r')
        try:
            self.shape = mapping.shape
            self.dtype = mapping.dtype
            self.ndim = mapping.ndim
            self.nbytes = mapping.nbytes
        finally:
            mapping._mmap.close()

    def __getitem__(self, key):
        mapping = tifffile.memmap(self.path, mode='r')
        try:
            return np.array(mapping[key], copy=True)
        finally:
            mapping._mmap.close()


class NormalizedPreviewLevel:
    """Read a preview pyramid level in bounded float32 viewports."""
    def __init__(self, pixels, maximum=65535):
        self.pixels = pixels
        self.maximum = maximum
        if pixels.ndim == 2:
            self.layout = 'mono'
            self.shape = (*pixels.shape, 3)
        elif pixels.ndim == 3 and pixels.shape[0] in (3,4) and pixels.shape[-1] not in (3,4):
            self.layout = 'first'
            self.shape = (pixels.shape[1], pixels.shape[2], 3)
        else:
            self.layout = 'last'
            self.shape = (*pixels.shape[:2], 3)
        self.ndim = 3

    def __getitem__(self, key):
        if self.layout == 'first':
            y,x = key if isinstance(key,tuple) else (key,slice(None))
            view = self.pixels[:3,y,x].transpose(1,2,0)
        elif self.layout == 'mono':
            view = np.repeat(self.pixels[key][...,None],3,axis=2)
        else:
            view = self.pixels[key][...,:3]
        return view.astype(np.float32) / self.maximum


def stream_preview_levels(original, starless, directory, progress=None):
    """Build small on-disk levels; the full-resolution float32 maps stay untouched."""
    import cv2
    levels = [(original, starless)]
    level_number = 0
    while max(levels[-1][0].shape[:2]) > 1600:
        previous = levels[-1]
        height, width = previous[0].shape[:2]
        shape = ((height+1)//2, (width+1)//2, 3)
        generated = []
        for kind, source in (('original', previous[0]),):
            path = Path(directory) / f'preview-{kind}-{level_number+1}.uint16.npy'
            with _new_npy_stream(path, shape, np.uint16) as stream:
                for y in range(0, shape[0], 64):
                    end = min(y+64, shape[0])
                    region = source[y*2:min(end*2,height)]
                    smaller = cv2.resize(region, (shape[1], end-y), interpolation=cv2.INTER_AREA)
                    stream.write(np.rint(np.clip(smaller, 0, 1)*65535).astype(np.uint16).tobytes())
                    if progress and (y == 0 or end == shape[0] or y//64 % 16 == 0):
                        progress(level_number+1, kind, end, shape[0])
            generated.append(NormalizedPreviewLevel(BoundedNpyArray(path)))
        levels.append((generated[0], None))
        level_number += 1
    return levels


def stream_single_levels(original, directory, progress=None):
    """Create one small display pyramid for a large standalone TIFF."""
    import cv2
    levels = [original]
    level_number = 0
    while max(levels[-1].shape[:2]) > 1600:
        source = levels[-1]
        height, width = source.shape[:2]
        shape = ((height+1)//2, (width+1)//2, 3)
        path = Path(directory) / f'preview-single-{level_number+1}.uint16.npy'
        with _new_npy_stream(path, shape, np.uint16) as stream:
            for y in range(0, shape[0], 64):
                end = min(y+64, shape[0])
                region = source[y*2:min(end*2,height)]
                smaller = cv2.resize(region, (shape[1], end-y), interpolation=cv2.INTER_AREA)
                stream.write(np.rint(np.clip(smaller, 0, 1)*65535).astype(np.uint16).tobytes())
                if progress and (y == 0 or end == shape[0] or y//64 % 16 == 0):
                    progress(level_number+1, end, shape[0])
        levels.append(NormalizedPreviewLevel(BoundedNpyArray(path)))
        level_number += 1
    return [(image, None) for image in levels]


class Comparison:
    def __init__(self, source, directory, siril=None, config=None, starless_source=None):
        self.source = Path(source).resolve()
        self.starless_source = Path(starless_source).resolve() if starless_source else None
        self.directory = Path(directory).resolve()
        if self.directory == self.source.parent or (
            self.starless_source is not None and self.directory == self.starless_source.parent
        ):
            raise ValueError('请选择独立输出目录')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.siril = Path(siril or r'C:\Program Files\Siril\bin\siril-cli.exe')
        default_config = Path(os.environ.get('LOCALAPPDATA', ''))/'siril/config.1.4.ini'
        self.config = Path(config or default_config)
        self.cancelled = False
        self.process = None
        self.streamed = False

    def run_siril(self, name, commands, progress=lambda value: None):
        if not self.siril.is_file():
            raise FileNotFoundError('未找到 Siril，请选择 siril-cli 可执行文件')
        if not self.config.is_file():
            raise FileNotFoundError('未找到 Siril 配置，请选择已配置 StarNet 的配置文件')
        local_config = self.directory/'siril-local.ini'
        if not local_config.exists():
            shutil.copy2(self.config, local_config)
        script = self.directory/f'{name}.ssf'
        script.write_text('requires 1.2.0\nsetcpu 8\nset32bits\nsetext fits\n'+commands+'\nclose\n', encoding='utf-8')
        args = [str(self.siril), '-o', '-i', str(local_config), '-d', str(self.directory), '-s', str(script)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        with (self.directory/f'{name}.log').open('w', encoding='utf-8') as log:
            self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            creationflags=flags)
            for raw in iter(self.process.stdout.readline, b''):
                line = raw.decode('utf-8', errors='replace').strip()
                log.write(line+'\n'); log.flush()
                if line:
                    progress(line)
                if self.cancelled:
                    self.process.terminate()
            code = self.process.wait()
            self.process = None
        if self.cancelled:
            raise RuntimeError('已取消')
        if code:
            raise RuntimeError(f'Siril 处理失败，请查看 {name}.log')

    def prepare(self, progress=lambda value: None):
        if self.starless_source is not None:
            return self.prepare_pair(progress)
        progress('读取原图')
        pixels, profile = read_rgb(self.source)
        with self.source.open('rb') as source_file:
            fingerprint = hashlib.file_digest(source_file, 'sha256').hexdigest()
        meta_path = self.directory/'input.json'
        if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8'))['sha256'] != fingerprint:
            raise ValueError('此输出目录属于另一张照片，请创建新的输出目录')
        write_rgb(self.directory/'input.tif', pixels, profile)
        meta_path.write_text(json.dumps({'source': str(self.source), 'sha256': fingerprint,
            'shape': list(pixels.shape), 'nonlinear_input': True}, ensure_ascii=False, indent=2),encoding='utf-8')
        if not (self.directory/'starless.tif').exists():
            self.run_siril('separate', 'load input.tif\nsave original\nstarnet -nostarmask\nsave starless\nsavetif starless',progress)
        if not (self.directory/'starless.tif').exists():
            raise RuntimeError('Siril 未生成无星图，请检查 separate.log')
        return pixels, read_rgb(self.directory/'starless.tif')[0], profile

    def prepare_pair(self, progress=lambda value: None):
        if self.source.suffix.lower() in ('.fit', '.fits', '.fts') and self.starless_source.suffix.lower() in ('.fit', '.fits', '.fts'):
            from astropy.io import fits
            with fits.open(self.source, mode='denywrite', memmap=False) as stars_file:
                image = next((hdu for hdu in stars_file if hdu.shape), None)
                if image is not None and np.prod(image.shape) >= STREAM_PAIR_PIXELS:
                    return self.prepare_pair_streaming(progress)
        progress('读取星点图与无星图')
        stars, star_profile = read_rgb(self.source, clip=False)
        starless, profile = read_rgb(self.starless_source)
        if stars.shape != starless.shape:
            raise ValueError('星点图与无星图的尺寸或通道数不一致')
        if star_profile and profile and star_profile != profile:
            raise ValueError('两张图的 ICC 色彩配置不一致，请先转换到同一色彩空间')
        profile = profile or star_profile
        # Siril/StarNet's star mask is original minus starless, not a screen layer.
        np.add(stars, starless, out=stars)
        np.clip(stars, 0, 1, out=stars)
        with self.source.open('rb') as source_file, self.starless_source.open('rb') as background_file:
            fingerprint = hashlib.sha256(
                hashlib.file_digest(source_file, 'sha256').digest()
                + hashlib.file_digest(background_file, 'sha256').digest()
            ).hexdigest()
        meta_path = self.directory/'input.json'
        if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')).get('sha256') != fingerprint:
            raise ValueError('此工作目录属于另一组星点图和无星图')
        write_rgb(self.directory/'input.tif', stars, profile)
        write_rgb(self.directory/'starless.tif', starless, profile)
        meta_path.write_text(json.dumps({
            'source': str(self.source), 'starless_source': str(self.starless_source),
            'source_mode': 'siril-star-mask', 'sha256': fingerprint,
            'shape': list(stars.shape), 'nonlinear_input': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        return stars, starless, profile

    def prepare_pair_streaming(self, progress=lambda value: None):
        """Open large FITS pairs lazily without a second full-frame disk copy."""
        pair = LazyFitsPair(self.source, self.starless_source)
        progress('已核对只读 FITS 头部；正在生成原图占位')
        (self.directory/'input.json').write_text(json.dumps({
            'source': str(self.source), 'starless_source': str(self.starless_source),
            'source_mode': 'siril-star-mask', 'lazy_fits_pair_version': pair.VERSION,
            'source_stamps': list(pair.stamps), 'source_shapes': [list(s) for s in pair.source_shapes],
            'source_dtypes': list(pair.source_dtypes),
            'shape': list(pair.shape), 'nonlinear_input': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        self.streamed = True
        return pair.original, pair.background, None

    def siril_reduce(self, amount, profile=None, progress=lambda value: None):
        # DSA-Star_Reduction transfer expression, executed by real Siril PixelMath.
        # The original script is GPL-3.0-or-later; see THIRD_PARTY.md.
        if self.starless_source is not None and not (
            (self.directory/'original.fits').is_file() and (self.directory/'starless.fits').is_file()
        ):
            self.run_siril('pair-import',
                           'load input.tif\nsave original\nload starless.tif\nsave starless', progress)
        s = .5-.45*float(np.clip(amount, 0, 1))
        expression = f'~((~mtf(~{s:.8f},$original$)/~mtf(~{s:.8f},$starless$))*~$starless$)'
        self.run_siril('siril-reduce', f'load original.fits\npm "{expression}"\nsavetif siril-result',progress)
        result = read_rgb(self.directory/'siril-result.tif')[0]
        write_rgb(self.directory/'siril-result.tif', result, profile)
        return result

    def compare(self, amount=.55, progress=lambda value: None):
        original, starless, profile = self.prepare(progress)
        progress('计算本地方案')
        local = np.empty_like(original)
        for y in range(0, len(original), 256):
            local[y:y+256] = reduce_local(original[y:y+256],starless[y:y+256],amount)
        write_rgb(self.directory/'local-result.tif',local,profile)
        progress('调用 Siril 缩星')
        reference = self.siril_reduce(amount,profile,progress)
        metadata = {'amount': amount, 'siril_value': .5-.45*amount,
            'local_method': 'RGB-linked screen-layer midtone compression',
            'siril_method': 'DSA transfer expression executed in Siril PixelMath',
            'shared_starless': True, 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (self.directory/'comparison.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        return original,local,reference,profile


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('source'); parser.add_argument('output')
    parser.add_argument('--amount',type=float,default=.55)
    args=parser.parse_args()
    Comparison(args.source,args.output).compare(args.amount,lambda s:print(s,flush=True))
