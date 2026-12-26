"""Finite, ordered composition of registered headless commands."""
from __future__ import annotations

from pathlib import Path


STEP = {"type": "object", "properties": {
    "id": {"type": "string", "minLength": 1},
    "command": {"type": "string", "minLength": 1},
    "input": {"type": "object"},
}, "required": ["id", "command", "input"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {
    "steps": {"type": "array", "items": STEP, "minItems": 1},
}, "required": ["steps"], "additionalProperties": False}
SOFTWARE_KEYS = {"siril", "ptgui", "ffmpeg", "ffprobe", "executable",
                 "software", "siril_path", "ptgui_path", "ffmpeg_path"}


class WorkflowFailure(RuntimeError):
    def __init__(self, step: dict, completed: list[dict], message: str,
                 failed_result: dict | None = None):
        super().__init__(f"{step['id']} ({step['command']}): {message}")
        self.details = {"failed_step": step["id"], "failed_command": step["command"],
                        "completed": [_completed_paths(item) for item in completed]}
        if isinstance(failed_result, dict):
            self.details['failed_output'] = _completed_paths({
                'id': step['id'], 'command': step['command'], 'result': failed_result})


def _completed_paths(item: dict) -> dict:
    result = item["result"]
    return {"id": item["id"], "command": item["command"],
            **{key: value for key in ("output_dir", "result_path", "video_path",
                                      "image_path", "project_path", "project_file")
               if isinstance((value := result.get(key)), str)},
            **{key: value for key in ("source_paths", "video_paths", "result_paths",
                                      "project_paths")
               if isinstance((value := result.get(key)), list)}}


def _registry():
    # Lazy import avoids loading command modules when workflow is described.
    from meteor_cli import _commands
    return {name: spec for name, spec in _commands().items()
            if not name.startswith("workflow.")}


def _is_reference(value) -> bool:
    return isinstance(value, dict) and "$ref" in value


def _check_reference(value: dict, previous: set[str], location: str) -> None:
    if set(value) != {"$ref"} or not isinstance(value["$ref"], dict):
        raise ValueError(f"{location}: reference must contain only $ref object")
    ref = value["$ref"]
    if (set(ref) != {"step", "path"} or not isinstance(ref["step"], str)
            or ref["step"] not in previous):
        raise ValueError(f"{location}: reference must name an earlier step")
    path = ref["path"]
    if not isinstance(path, list) or any(
        not isinstance(part, str) and (not isinstance(part, int) or isinstance(part, bool) or part < 0)
        for part in path
    ):
        raise ValueError(f"{location}: reference path must be a key/index array")
    if path and path[0] not in {"result", "command", "ok"}:
        raise ValueError(f"{location}: reference path must start at result, command or ok")


def _validate_template(value, schema: dict, previous: set[str], location: str,
                       field_name: str = "") -> int:
    from meteor_cli import _validate
    if _is_reference(value):
        if location.endswith(".input"):
            raise ValueError(f"{location}: whole step input cannot be a reference")
        if field_name in SOFTWARE_KEYS:
            raise ValueError(f"{location}: software executable fields cannot be references")
        _check_reference(value, previous, location)
        return 1
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if isinstance(value, dict) and "object" in kinds:
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{location}.{key}: required")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise ValueError(f"{location}: unknown field {sorted(set(value) - set(properties))[0]}")
        return sum(_validate_template(item, properties.get(key,
                   schema.get("additionalProperties") if isinstance(
                       schema.get("additionalProperties"), dict) else {}),
                   previous, f"{location}.{key}", key) for key, item in value.items())
    if isinstance(value, list) and "array" in kinds:
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 1 << 30):
            raise ValueError(f"{location}: array length out of range")
        prefix = schema.get("prefixItems", [])
        return sum(_validate_template(item, prefix[index] if index < len(prefix)
                   else schema.get("items", {}), previous, f"{location}[{index}]", field_name)
                   for index, item in enumerate(value))
    _validate(value, schema, location)
    return 0


def _plan(payload: dict) -> tuple[list[dict], dict]:
    from meteor_cli import _validate
    _validate(payload, SCHEMA)
    registered = _registry()
    previous: set[str] = set()
    plan = []
    for step in payload["steps"]:
        name, step_id = step["command"], step["id"]
        if step_id in previous or not step_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid or duplicate step id: {step_id}")
        if name not in registered:
            raise ValueError(f"Unknown or recursive workflow command: {name}")
        count = _validate_template(step["input"], registered[name]["schema"],
                                   previous, f"steps.{step_id}.input")
        plan.append({"id": step_id, "command": name,
                     "summary": registered[name]["summary"], "references": count})
        previous.add(step_id)
    return plan, registered


def validate(payload: dict) -> dict:
    plan, _registered = _plan(payload)
    return {"steps": plan, "step_count": len(plan)}


def _resolve(value, responses: dict):
    if _is_reference(value):
        ref = value["$ref"]
        current = responses[ref["step"]]
        for segment in ref["path"]:
            try:
                current = current[segment]
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Unavailable reference: {ref['step']} {ref['path']}") from exc
        return current
    if isinstance(value, dict):
        return {key: _resolve(item, responses) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, responses) for item in value]
    return value


def _check_result(result: dict) -> None:
    if not isinstance(result, dict):
        raise ValueError("Step did not return an object")
    if result.get("status") in {"failed", "cancelled", "complete_with_errors", "partial"}:
        raise ValueError(f"Step reported {result['status']}")
    items = result.get("items")
    if isinstance(items, list) and any(isinstance(item, dict) and item.get("status")
                                       in {"failed", "cancelled"} for item in items):
        raise ValueError("Step reported incomplete batch items")
    for key in ("result_path", "video_path", "image_path", "project_path", "project_file", "manifest_path"):
        path = result.get(key)
        if isinstance(path, str) and path and not (
                Path(path).exists() if key == "result_path" else Path(path).is_file()):
            raise ValueError(f"Step result path is missing: {key}")
    output_dir = result.get("output_dir")
    if isinstance(output_dir, str) and output_dir and not Path(output_dir).is_dir():
        raise ValueError("Step output directory is missing")
    if "source_paths" in result and not result["source_paths"]:
        raise ValueError("Step returned no source photos")
    for key in ("video_paths", "result_paths", "project_paths"):
        paths = result.get(key)
        if isinstance(paths, list) and any(isinstance(path, str) and not Path(path).is_file()
                                           for path in paths):
            raise ValueError(f"Step result files are missing: {key}")


def run(payload: dict) -> dict:
    from meteor_cli import _validate
    _plan(payload)  # Complete static preflight before any side effect.
    registered = _registry()
    completed: list[dict] = []
    responses: dict[str, dict] = {}
    for step in payload["steps"]:
        result = None
        try:
            data = _resolve(step["input"], responses)
            _validate(data, registered[step["command"]]["schema"])
            result = registered[step["command"]]["run"](data)
            _check_result(result)
        except Exception as exc:
            raise WorkflowFailure(step, completed, str(exc), result) from exc
        item = {"id": step["id"], "command": step["command"], "result": result}
        completed.append(item)
        responses[step["id"]] = {"ok": True, "command": step["command"], "result": result}
    return {"status": "complete", "steps": completed, "last": completed[-1]["result"]}


COMMANDS = {
    "workflow.validate": {"summary": "预检顺序编排、依赖与静态输入字段，不执行步骤",
                          "schema": SCHEMA, "run": validate,
                          "outputs": {"step_count": "number of validated steps",
                                      "steps": "ordered id, command, summary and reference count"}},
    "workflow.run": {"summary": "按顺序执行已注册命令；上游结果以显式 $ref 引用",
                     "schema": SCHEMA, "run": run,
                     "outputs": {"steps": "ordered id, command and full result objects",
                                 "last": "final step result",
                                 "error.failed_step": "id of failed step",
                                 "error.completed": "completed step ids and output paths",
                                 "error.failed_output": "partial failed-step output paths, if any"}},
}
