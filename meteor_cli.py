"""Versioned, headless JSON command interface for MeteorStudio services."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import math
import sys
from pathlib import Path


PROTOCOL = "meteor-studio-cli-v1"
MODULES = ("meteor_cli_photos", "meteor_cli_screening", "meteor_cli_video", "meteor_cli_color",
           "meteor_cli_star", "meteor_cli_composite", "meteor_cli_alignment",
           "meteor_cli_workflow", "meteor_cli_cache")


class CliError(Exception):
    def __init__(self, code: str, message: str, status: int = 2, details: dict | None = None):
        super().__init__(message)
        self.code, self.status, self.details = code, status, details or {}


def _commands() -> dict:
    # Static import keeps the components command discoverable in the frozen CLI.
    import meteor_cli_components

    commands = {}
    for module_name in (*MODULES, meteor_cli_components.__name__):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = importlib.import_module(module_name)
        table = module.COMMANDS
        if not isinstance(table, dict):
            raise CliError("registry_error", f"Invalid command registry: {module_name}", 3)
        for name, spec in table.items():
            if (name in commands or not isinstance(name, str) or not name
                    or not isinstance(spec, dict) or not isinstance(spec.get("summary"), str)
                    or not isinstance(spec.get("schema"), dict) or not callable(spec.get("run"))):
                raise CliError("registry_error", f"Invalid or duplicate command: {name}", 3)
            commands[name] = spec
    return commands


def _validate(value, schema: dict, location: str = "input") -> None:
    kind = schema.get("type")
    valid = {
        "object": lambda x: isinstance(x, dict),
        "array": lambda x: isinstance(x, list),
        "string": lambda x: isinstance(x, str),
        "boolean": lambda x: isinstance(x, bool),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
                  and math.isfinite(x),
        "null": lambda x: x is None,
    }
    if kind is not None:
        choices = kind if isinstance(kind, list) else [kind]
        matched = next((name for name in choices if name in valid and valid[name](value)), None)
        if matched is None:
            raise CliError("validation_error", f"{location}: expected {kind}")
        kind = matched
    if "enum" in schema and value not in schema["enum"]:
        raise CliError("validation_error", f"{location}: value is outside allowed choices")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise CliError("validation_error", f"{location}.{name}: required")
        if schema.get("additionalProperties") is False:
            unknown = set(value) - set(properties)
            if unknown:
                raise CliError("validation_error", f"{location}: unknown field {sorted(unknown)[0]}")
        for name, item in value.items():
            if name in properties:
                _validate(item, properties[name], f"{location}.{name}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate(item, schema["additionalProperties"], f"{location}.{name}")
    elif kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 1 << 30):
            raise CliError("validation_error", f"{location}: array length out of range")
        prefix_items = schema.get("prefixItems", [])
        for index, item in enumerate(value):
            item_schema = (prefix_items[index] if index < len(prefix_items)
                           else schema.get("items"))
            if item_schema is not None:
                _validate(item, item_schema, f"{location}[{index}]")
    elif kind == "string":
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 1 << 30):
            raise CliError("validation_error", f"{location}: string length out of range")
    elif kind in {"integer", "number"}:
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise CliError("validation_error", f"{location}: number out of range")


def _load_json(text: str) -> dict:
    if text.startswith("\ufeff"):
        text = text[1:]
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise CliError("invalid_json", f"Duplicate JSON field: {key}")
            result[key] = value
        return result
    try:
        payload = json.loads(text, object_pairs_hook=pairs,
                             parse_constant=lambda value: (_ for _ in ()).throw(
                                 CliError("invalid_json", f"Invalid JSON number: {value}")))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CliError("invalid_json", str(exc)) from exc
    if not isinstance(payload, dict):
        raise CliError("validation_error", "input: expected object")
    return payload


def _response(command: str, result=None, error: CliError | None = None) -> dict:
    response = {"format": PROTOCOL, "ok": error is None, "command": command}
    if error is None:
        response["result"] = result
    else:
        response["error"] = {"code": error.code, "message": str(error), **error.details}
    return response


def _execute(argv: list[str]) -> tuple[dict, int]:
    action = argv[0] if argv else "help"
    if action in {"help", "--help", "-h"}:
        return _response("help", {"usage": [
            "meteor_cli list", "meteor_cli describe <command>",
            "meteor_cli run <command> --json <object>",
            "meteor_cli run <command> --input <file.json|->"]}), 0
    if action not in {"list", "describe", "run"}:
        raise CliError("invalid_usage", "Expected list, describe, run or help")
    commands = _commands()
    if action == "list":
        if len(argv) != 1:
            raise CliError("invalid_usage", "list takes no arguments")
        return _response("list", {"commands": [
            {"name": name, "summary": spec["summary"]} for name, spec in sorted(commands.items())]}), 0
    if len(argv) < 2:
        raise CliError("invalid_usage", f"{action} requires a command name")
    name = argv[1]
    if name not in commands:
        raise CliError("unknown_command", f"Unknown command: {name}")
    spec = commands[name]
    if action == "describe":
        if len(argv) != 2:
            raise CliError("invalid_usage", "describe takes one command name")
        description = {"summary": spec["summary"], "schema": spec["schema"]}
        if "outputs" in spec:
            description["outputs"] = spec["outputs"]
        return _response(name, description), 0
    if len(argv) != 4 or argv[2] not in {"--json", "--input"}:
        raise CliError("invalid_usage", "run requires --json <object> or --input <file.json|->")
    if argv[2] == "--input":
        if argv[3] == "-":
            raw = sys.stdin.read()
        else:
            try:
                raw = Path(argv[3]).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise CliError("input_error", str(exc)) from exc
    else:
        raw = argv[3]
    payload = _load_json(raw)
    _validate(payload, spec["schema"])
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = spec["run"](payload)
    except ValueError as exc:
        raise CliError("invalid_parameters", str(exc), details=getattr(exc, "details", None)) from exc
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        raise CliError("execution_error", str(exc), 3,
                       details=getattr(exc, "details", None)) from exc
    if not isinstance(result, dict):
        raise CliError("execution_error", "Command did not return an object", 3)
    return _response(name, result), 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = sys.argv[1:] if argv is None else argv
    try:
        response, status = _execute(args)
    except KeyboardInterrupt:
        response, status = _response(args[1] if len(args) > 1 else "run", error=CliError(
            "interrupted", "Command interrupted", 130)), 130
    except CliError as exc:
        response, status = _response(args[1] if args and args[0] in {"run", "describe"}
                                     and len(args) > 1 else args[0] if args else "help",
                                     error=exc), exc.status
    except Exception as exc:
        response, status = _response(args[0] if args else "help", error=CliError(
            "internal_error", str(exc), 3)), 3
    try:
        print(json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    except (TypeError, ValueError):
        print(json.dumps(_response(response["command"], error=CliError(
            "serialization_error", "Result is not valid JSON", 3)), ensure_ascii=False))
        return 3
    return status


if __name__ == "__main__":
    # PyInstaller's spawned SkySeg worker re-enters this executable with
    # multiprocessing's private arguments; hand control to its bootstrap.
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
