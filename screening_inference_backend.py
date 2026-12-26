"""Optional DirectML session for photo screening's private MetDetPy models.

The composition model continues to use its existing CPU session. Each caller
owns one model and serializes its calls, as required by DirectML sessions.
"""

import os
import sys
import threading

_dml_initialization_failed = False


def requested_provider(*, force_cpu: bool = False) -> str:
    """Provider this process would try before constructing a model session."""
    import onnxruntime as ort
    disabled = os.environ.get("METEOR_SCREENING_DISABLE_DML", "").lower() in ("1", "true", "yes")
    if (force_cpu or sys.platform != "win32" or disabled or _dml_initialization_failed
            or "DmlExecutionProvider" not in ort.get_available_providers()):
        return "CPUExecutionProvider"
    return "DmlExecutionProvider"


def mark_dml_unavailable() -> None:
    global _dml_initialization_failed
    _dml_initialization_failed = True


def create_screening_model(*, force_cpu: bool = False):
    """Return ``(model, provider)``; use CPU if DirectML is unavailable.

    Only photo screening calls this factory. The original model weights,
    preprocessing, multiscale prediction, NMS, and FP32 dtype are preserved.
    """
    global _dml_initialization_failed
    import onnxruntime as ort
    from metdetpy_inference import YOLOModel
    from pretrained_detection import _verified

    weight = str(_verified("yolov5s_v2.onnx"))
    want_dml = requested_provider(force_cpu=force_cpu) == "DmlExecutionProvider"
    if want_dml:
        try:
            # The old path first loaded and warmed an unused CPU model, then
            # replaced only its session with DirectML. Construct the identical
            # FP32/multiscale model directly on DML, with the same CPU fallback
            # provider for unsupported ONNX nodes.
            model = YOLOModel(weight, dtype="float32", nms=True, warmup=True,
                              multiscale_pred=2, multiscale_partition=2,
                              providers_key="dml")
            if model.backend.device == "DmlExecutionProvider":
                model.backend._global_lock = threading.Lock()
                return model, "DmlExecutionProvider"
        except Exception:
            pass
        _dml_initialization_failed = True
    model = YOLOModel(weight, dtype="float32", nms=True, warmup=True,
                      multiscale_pred=2, multiscale_partition=2,
                      providers_key="cpu")
    model.backend._global_lock = threading.Lock()
    return model, "CPUExecutionProvider"
