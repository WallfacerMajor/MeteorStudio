"""Optional local semantic model with RGB ImageNet NCHW input."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from inference_runtime import native_library_paths


def requested_backend():
    return ("ONNXDirectML" if sys.platform == "win32"
            and os.environ.get("METEOR_SKYSEG_ONNX_DML") == "1" else "ONNXCPU")


def model_identity():
    path = os.environ.get("METEOR_SKYSEG_ONNX", "").strip()
    if not path:
        return None
    file = Path(path).expanduser().resolve()
    try:
        stat = file.stat()
    except OSError:
        return None
    return (str(file), stat.st_size, stat.st_mtime_ns,
            os.environ.get("METEOR_SKYSEG_ONNX_CLASS", "1"),
            os.environ.get("METEOR_SKYSEG_ONNX_OUTPUT", ""))


@lru_cache(maxsize=2)
def model_fingerprint(identity):
    digest = hashlib.sha256(repr(identity[3:]).encode("utf-8"))
    with Path(identity[0]).open("rb") as model:
        for chunk in iter(lambda: model.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=2)
def _native_file_fingerprint(files):
    digest = hashlib.sha256()
    for filename, _, _ in files:
        path = Path(filename)
        digest.update(path.name.encode("utf-8") + b"\0")
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return f"onnxruntime-native-sha256:{digest.hexdigest()}"


def frozen_runtime_fingerprint():
    """Hash the real runtime files when PyInstaller supplies virtual Python modules."""
    try:
        spec = importlib.util.find_spec("onnxruntime")
        if spec is None or not spec.origin:
            return None
        native = Path(spec.origin).resolve().parent / "capi"
        files = []
        for path in native_library_paths(native):
            stat = path.stat()
            files.append((str(path), stat.st_size, stat.st_mtime_ns))
        return _native_file_fingerprint(tuple(files)) if files else None
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=2)
def model_predictor(identity, backend="ONNXCPU"):
    if backend == "ONNXDirectML" and sys.platform != "win32":
        raise RuntimeError("DirectML is only available on Windows")
    import onnxruntime as ort

    path, _, _, sky_class, output = identity
    sky_class = int(sky_class)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    provider = "DmlExecutionProvider" if backend == "ONNXDirectML" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"ONNX Runtime provider unavailable: {provider}")
    if provider == "DmlExecutionProvider":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # DirectML 1.22 can execute SegFormer kernels individually but rejects
        # the fused attention graph at initialization on this model geometry.
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    providers = [provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else [provider]
    session = ort.InferenceSession(path, sess_options=options, providers=providers)
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"ONNX Runtime did not initialize {provider}")
    inputs = session.get_inputs()
    if (len(inputs) != 1 or len(inputs[0].shape) != 4
            or (isinstance(inputs[0].shape[1], int) and inputs[0].shape[1] != 3)):
        raise ValueError("Sky ONNX needs one NCHW RGB input with three channels")
    field = inputs[0]
    dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}.get(field.type)
    if dtype is None:
        raise ValueError("Sky ONNX input must use float32 or float16")
    height, width = (size if isinstance(size, int) and size > 0 else 640 for size in field.shape[2:])
    output_name = output or session.get_outputs()[0].name
    mean = np.asarray((.485, .456, .406), np.float32)
    std = np.asarray((.229, .224, .225), np.float32)

    def predict(rgb):
        image = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        tensor = (((image.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None])
        prediction = np.asarray(session.run([output_name], {field.name: np.ascontiguousarray(tensor, dtype=dtype)})[0],
                                dtype=np.float32)
        if prediction.ndim == 4 and prediction.shape[0] == 1:
            prediction = prediction[0]
        if prediction.ndim == 2:
            prediction = prediction[None]
        if prediction.ndim != 3 or not np.isfinite(prediction).all():
            raise ValueError("Sky ONNX output must be a finite NCHW segmentation map")
        bounded = float(prediction.min()) >= 0 and float(prediction.max()) <= 1
        if prediction.shape[0] == 1:
            plane = prediction[0]
            return plane if bounded else 1 / (1 + np.exp(np.clip(-plane, -80, 80)))
        if not 0 <= sky_class < prediction.shape[0]:
            raise ValueError("Sky ONNX class index out of range")
        if bounded and np.allclose(prediction.sum(axis=0), 1., atol=.01):
            return prediction[sky_class]
        likelihood = np.exp(np.clip(prediction - prediction.max(axis=0), -80, 0))
        return likelihood[sky_class] / likelihood.sum(axis=0)

    return predict
