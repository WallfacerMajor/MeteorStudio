"""Explicit source launcher for the project's isolated DirectML runtime.

The normal GUI/CLI entry points and the user's Python installation are not
modified. This launcher imports the project-local runtime only in a child
process, and never constructs a shell command from user arguments.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".local-inference-runtime" / "dml"
FORMAT = "meteor-accelerator-v1"
UNAVAILABLE = 78


def _runtime_status(verify_model: bool = False, experimental_sky_vulkan: bool = False) -> dict:
    if sys.platform != "win32":
        raise RuntimeError("隔离 DirectML 运行库仅适用于 Windows。")
    if not (RUNTIME / "onnxruntime" / "__init__.py").is_file():
        raise RuntimeError(f"项目隔离 DirectML 运行库不存在：{RUNTIME}")
    sys.path.insert(0, str(RUNTIME))
    import onnxruntime as ort
    loaded = Path(ort.__file__).resolve()
    if RUNTIME.resolve() not in loaded.parents:
        raise RuntimeError(f"加载了非隔离 ONNX Runtime：{loaded}")
    providers = ort.get_available_providers()
    if "DmlExecutionProvider" not in providers:
        raise RuntimeError(f"隔离运行库未提供 DirectML：{providers}")
    from screening_inference_backend import requested_provider
    requested = requested_provider()
    result = {"format": FORMAT, "ok": True, "runtime_dir": str(RUNTIME),
              "ort_version": ort.__version__, "available_providers": providers,
              "requested_provider": requested,
              "skyseg_requested": "VulkanFP32" if experimental_sky_vulkan else "CPU",
              "skyseg_actual": None, "skyseg_verified": False}
    if verify_model:
        from screening_inference_backend import create_screening_model
        with contextlib.redirect_stdout(io.StringIO()):
            model, actual = create_screening_model()
        result["actual_model_provider"] = actual
        result["gpu_active"] = actual == "DmlExecutionProvider"
        result["gpu_active_scope"] = "MetDetPy model only; SkySeg not executed"
        del model
    return result


def _run_cpu(mode: str, args: list[str]) -> int:
    if mode == "cli":
        command = [sys.executable, str(ROOT / "meteor_cli.py"), *args]
    else:
        command = [sys.executable, str(ROOT / "meteor_composer.py")]
    return subprocess.call(command)


def _child(mode: str, args: list[str]) -> int:
    try:
        _runtime_status(False)
    except Exception as error:
        print(f"DirectML 不可用：{error}", file=sys.stderr)
        return UNAVAILABLE
    if mode == "cli":
        from meteor_cli import main
        return main(args)
    from meteor_composer import MeteorComposer
    application = MeteorComposer()
    application.show_toolbox()
    application.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "_child":
        if len(args) < 2 or args[1] not in {"cli", "gui"}:
            return 2
        return _child(args[1], args[2:])
    fallback_cpu = False
    experimental_sky_vulkan = False
    while args and args[0] in {"--fallback-cpu", "--experimental-sky-vulkan"}:
        option = args.pop(0)
        fallback_cpu |= option == "--fallback-cpu"
        experimental_sky_vulkan |= option == "--experimental-sky-vulkan"
    if not args or args[0] not in {"status", "cli", "gui"}:
        print("用法：python -m meteor_accel [--fallback-cpu] [--experimental-sky-vulkan] status [--verify-model] | cli <CLI 参数> | gui", file=sys.stderr)
        return 2
    mode, forwarded = args[0], args[1:]
    if mode == "status":
        if forwarded not in ([], ["--verify-model"]):
            return 2
        try:
            result = _runtime_status(forwarded == ["--verify-model"], experimental_sky_vulkan)
        except Exception as error:
            result = {"format": FORMAT, "ok": False,
                      "error": {"code": "dml_unavailable", "message": str(error)},
                      "cpu_fallback_available": fallback_cpu}
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0 if result["ok"] else UNAVAILABLE
    if mode == "gui" and forwarded:
        print("gui 不接受额外参数", file=sys.stderr)
        return 2
    # Decide fallback before the child starts. A command may legitimately
    # return any nonzero status after writing output; never run it twice.
    try:
        _runtime_status(False)
    except Exception as error:
        if not fallback_cpu:
            print(f"DirectML 不可用：{error}", file=sys.stderr)
            return UNAVAILABLE
        print(f"DirectML 不可用；本次明确回退到系统 CPU 入口：{error}", file=sys.stderr)
        return _run_cpu(mode, forwarded)
    child_env = os.environ.copy()
    # Edge verification is exact but can erase the Vulkan benefit on photo
    # sets rich in .5-boundary pixels. Keep the path explicit until a broad
    # real-photo workload demonstrates a consistent end-to-end gain.
    if experimental_sky_vulkan:
        child_env["METEOR_SKYSEG_VULKAN_FP32"] = "1"
    return subprocess.call([sys.executable, str(ROOT / "meteor_accel.py"),
                            "_child", mode, *forwarded], env=child_env)


if __name__ == "__main__":
    raise SystemExit(main())
