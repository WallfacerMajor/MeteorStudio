"""Catch missing GUI globals after moving shared functions into core modules."""

from __future__ import annotations

import builtins
import dis
import importlib
import inspect
import types
import unittest


WINDOWS = (
    ("meteor_composer", "MeteorComposer"),
    ("meteor_screening", "MeteorScreeningWindow"),
    ("video_meteor", "VideoMeteorWindow"),
)


def _global_names(code: types.CodeType) -> set[str]:
    names = {instruction.argval for instruction in dis.get_instructions(code)
             if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}}
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names.update(_global_names(constant))
    return names


class GuiGlobalBindingsTest(unittest.TestCase):
    def test_window_methods_and_closures_resolve_globals(self) -> None:
        missing = []
        for module_name, class_name in WINDOWS:
            module = importlib.import_module(module_name)
            window = getattr(module, class_name)
            for name, member in inspect.getmembers(window):
                function = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
                if not inspect.isfunction(function) or function.__module__ != module_name:
                    continue
                globals_available = function.__globals__
                builtins_available = globals_available.get("__builtins__", builtins)
                builtin_names = (builtins_available.keys() if isinstance(builtins_available, dict)
                                 else vars(builtins_available).keys())
                for global_name in sorted(_global_names(function.__code__)):
                    if global_name not in globals_available and global_name not in builtin_names:
                        missing.append(f"{module_name}.{class_name}.{name}: {global_name}")
        self.assertEqual(missing, [], "GUI callback references unbound globals:\n" + "\n".join(missing))


if __name__ == "__main__":
    unittest.main()
