"""Reusable photo proxies, Siril catalogues and derived keypoint features."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np

from persistent_cache import get_cache, make_file_key


_NAMESPACE = "alignment_stars_v1"
_BLOCK = 480 * 1024
_MAX_BYTES = 24 * 1024 * 1024


def extractor_identity(siril):
    """Identify the actual external extractor and the installed SkySeg assets."""
    import pretrained_detection

    assets = pretrained_detection._ASSETS
    files = ("manifest.json", "skysegsmall_sim-opt-fp16.bin", "skysegsmall_sim-opt-fp16.param")
    companions = [assets / name for name in files if (assets / name).is_file()]
    onnx = pretrained_detection.sky_onnx_identity()
    if onnx is not None:
        companions.append(Path(onnx[0]))
    return make_file_key(siril, algorithm="siril-dynamic-psf-sky-v1", full_content=True,
                         companions=companions,
                         parameters=(cv2.__version__, pretrained_detection.VERSION,
                                     pretrained_detection._enabled(),
                                     pretrained_detection.sky_configured(),
                                     pretrained_detection._runtime_fingerprint("ncnn"),
                                     pretrained_detection._sky_gpu_requested(),
                                     onnx, pretrained_detection._runtime_fingerprint("onnxruntime")))


def photo_key(source, extractor, proxy_spec):
    from meteor_raw_io import RAW_SUFFIXES

    decoder = ""
    if Path(source).suffix.lower() in RAW_SUFFIXES:
        import rawpy
        decoder = (rawpy.__version__, rawpy.libraw_version)
    return make_file_key(source, algorithm="star-photo-v1", full_content=True,
                         parameters=(extractor, proxy_spec, decoder))


def _load(key):
    cache = get_cache()
    header = cache.get(_NAMESPACE, key)
    if header is None:
        return None
    length = int.from_bytes(header[:4], "big")
    if len(header) != 36 or not 0 < length <= _MAX_BYTES:
        return None
    names = [f"{key}.{header[4:].hex()}.{i}" for i in range((length + _BLOCK - 1) // _BLOCK)]
    blocks = cache.get_many(_NAMESPACE, names)
    if len(blocks) != len(names):
        return None
    data = b"".join(blocks[name] for name in names)
    if len(data) != length or hashlib.sha256(data).digest() != header[4:]:
        return None
    return data


def _store(key, data):
    if not 0 < len(data) <= _MAX_BYTES:
        return
    digest = hashlib.sha256(data).digest()
    entries = {f"{key}.{digest.hex()}.{i // _BLOCK}": data[i:i + _BLOCK]
               for i in range(0, len(data), _BLOCK)}
    entries[key] = len(data).to_bytes(4, "big") + digest
    get_cache().put_many(_NAMESPACE, entries)


def catalogue(source, extractor, proxy_spec, outputs, prepare, check=None):
    """Restore exact derived artifacts or run the existing extraction path."""
    check = check or (lambda: None)
    check()
    try:
        key = photo_key(source, extractor, proxy_spec) if get_cache().reason != "disabled" else None
        data = _load(key) if key else None
        if data:
            with np.load(BytesIO(data), allow_pickle=False) as saved:
                stars = saved["stars"]
                meta = json.loads(saved["meta"].tobytes())
                blobs = [saved[f"file{i}"].tobytes() for i in range(len(outputs))]
            if stars.ndim == 2 and stars.shape[1] == 2 and np.isfinite(stars).all():
                check()
                for path, blob in zip(outputs, blobs):
                    if blob:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(blob)
                return stars, meta, True
    except (OSError, ValueError, KeyError):
        key = None
    stars, meta = prepare()
    check()
    try:
        if key and meta.get("cacheable", True) and key == photo_key(source, extractor, proxy_spec):
            payload = {f"file{i}": np.frombuffer(path.read_bytes() if path.is_file() else b"", np.uint8)
                       for i, path in enumerate(outputs)}
            stream = BytesIO()
            np.savez(stream, stars=stars, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8), **payload)
            _store(key, stream.getvalue())
    except (OSError, ValueError, KeyError):
        pass
    return stars, meta, False


def sift_features(image, mask, detector, *, algorithm):
    key = hashlib.sha256(f"{algorithm}:{cv2.__version__}:{image.shape}".encode("ascii"))
    key.update(memoryview(np.ascontiguousarray(image)))
    key.update(memoryview(np.ascontiguousarray(mask)))
    key = key.hexdigest()
    try:
        data = _load(key)
        if data:
            with np.load(BytesIO(data), allow_pickle=False) as saved:
                points, descriptors = saved["p"], saved["d"]
            if (points.shape == (len(descriptors), 2) and descriptors.ndim == 2
                    and descriptors.shape[1] == 128 and descriptors.dtype == np.float32):
                return points, descriptors
    except (OSError, ValueError, KeyError):
        pass
    points, descriptors = detector.detectAndCompute(image, mask)
    coords = np.asarray([point.pt for point in points], np.float32)
    if descriptors is not None:
        try:
            stream = BytesIO()
            np.savez_compressed(stream, p=coords, d=descriptors)
            _store(key, stream.getvalue())
        except (OSError, ValueError):
            pass
    return coords, descriptors
