"""Provider selection tests without loading weights or changing the local runtime."""
import os
import sys
import types
import unittest
from unittest.mock import patch

import screening_inference_backend as backend


class _Session:
    def __init__(self, *args, providers=None, **kwargs):
        self.providers = providers or ["CPUExecutionProvider"]

    def get_providers(self):
        return self.providers


class _Model:
    def __init__(self, *args, **kwargs):
        provider = ("DmlExecutionProvider" if kwargs.get("providers_key") == "dml"
                    else "CPUExecutionProvider")
        self.backend = types.SimpleNamespace(device=provider,
            model_session=_Session(providers=[provider]), _global_lock=None)


class ScreeningBackendTests(unittest.TestCase):
    def _modules(self, *, dml=True, fail=False):
        calls = []

        def model(*args, **kwargs):
            key = kwargs.get("providers_key")
            calls.append(key)
            if fail and key == "dml":
                raise RuntimeError("DML device unavailable")
            return _Model(*args, **kwargs)

        ort = types.SimpleNamespace(
            get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]
            if dml else ["CPUExecutionProvider"],
            SessionOptions=types.SimpleNamespace,
            ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
        )
        return ({"onnxruntime": ort,
                 "metdetpy_inference": types.SimpleNamespace(YOLOModel=model),
                 "pretrained_detection": types.SimpleNamespace(_verified=lambda _: "model.onnx")}, calls)

    def test_dml_and_forced_cpu(self):
        modules, calls = self._modules()
        with patch.object(backend, "_dml_initialization_failed", False), \
                patch.dict(sys.modules, modules), patch.object(sys, "platform", "win32"), \
                patch.dict(os.environ, {"METEOR_SCREENING_DISABLE_DML": ""}):
            model, provider = backend.create_screening_model()
            self.assertEqual(provider, "DmlExecutionProvider")
            self.assertEqual(model.backend.model_session.get_providers()[0], provider)
            _, provider = backend.create_screening_model(force_cpu=True)
            self.assertEqual(provider, "CPUExecutionProvider")
            self.assertEqual(calls, ["dml", "cpu"], "DML must not warm a throwaway CPU model")

    def test_macos_uses_cpu_without_probing_directml(self):
        modules, calls = self._modules()
        with patch.dict(sys.modules, modules), patch.object(sys, "platform", "darwin"), \
                patch("inference_runtime.enable_local_directml") as enable, \
                patch.object(modules["onnxruntime"], "get_available_providers") as probe:
            _, provider = backend.create_screening_model()
        self.assertEqual(provider, "CPUExecutionProvider")
        self.assertEqual(calls, ["cpu"])
        enable.assert_not_called()
        probe.assert_not_called()

    def test_unavailable_disabled_and_failure_fall_back(self):
        for modules, disabled in ((self._modules(dml=False), ""),
                                  (self._modules(), "1"),
                                  (self._modules(fail=True), "")):
            fake_modules, calls = modules
            with self.subTest(disabled=disabled), patch.object(backend, "_dml_initialization_failed", False), \
                    patch.dict(sys.modules, fake_modules), patch.object(sys, "platform", "win32"), \
                    patch.dict(os.environ, {"METEOR_SCREENING_DISABLE_DML": disabled}):
                model, provider = backend.create_screening_model()
                self.assertEqual(provider, "CPUExecutionProvider")
                self.assertEqual(model.backend.model_session.get_providers()[0], provider)
                if "dml" in calls:
                    backend.create_screening_model()
                    self.assertEqual(calls.count("dml"), 1, "failed DML initialization must not repeat")


if __name__ == "__main__":
    unittest.main()
