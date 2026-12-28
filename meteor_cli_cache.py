"""Headless commands for the optional application-owned analysis cache."""
from __future__ import annotations

from persistent_cache import configure, get_cache

_EMPTY = {"type": "object", "additionalProperties": False}

COMMANDS = {
    "cache.status": {"summary": "查看分析缓存路径、额度、占用、命中和跳过原因", "schema": _EMPTY,
                     "run": lambda _payload: get_cache().stats()},
    "cache.clear": {"summary": "清空应用自有分析缓存并回收数据库空页", "schema": _EMPTY,
                    "run": lambda _payload: get_cache().clear()},
    "cache.configure": {
        "summary": "配置分析缓存目录、额度、磁盘保留空间或禁用状态",
        "schema": {"type": "object", "additionalProperties": False, "properties": {
            "directory": {"type": "string", "minLength": 1},
            "max_mb": {"type": "integer", "minimum": 1, "maximum": 1024},
            "min_free_gb": {"type": "number", "minimum": 0, "maximum": 1024},
            "disabled": {"type": "boolean"}}},
        "run": lambda payload: configure(**payload),
    },
}
