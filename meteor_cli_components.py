"""Headless discovery and compatibility checks shared with the desktop."""
from component_checks import COMPONENTS, diagnostic_report, inspect_components
from software_registry import SoftwareRegistry


def _inspect(payload):
    registry = SoftwareRegistry()
    results = inspect_components(registry, check=payload.get("check", False), keys=payload.get("keys"))
    return diagnostic_report(results)


COMMANDS = {
    "components.inspect": {
        "summary": "发现本机组件并按需运行兼容性自检，返回不含本机路径的诊断",
        "schema": {"type": "object", "additionalProperties": False, "properties": {
            "check": {"type": "boolean", "default": False},
            "keys": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": list(COMPONENTS)}},
        }},
        "run": _inspect,
    }
}
