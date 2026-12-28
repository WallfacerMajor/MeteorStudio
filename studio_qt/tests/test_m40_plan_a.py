"""Focused regressions for the seven items in Qt M4.0 Plan A."""
from importlib import import_module


def load_tests(loader, _tests, _pattern):
    return loader.suiteClass(loader.loadTestsFromModule(import_module("studio_qt.tests." + name)) for name in (
        "m40_inference_alignment_cases", "m40_project_cases", "m40_video_laboratory_cases",
        "m40_panorama_cases", "m40_color_cases",
    ))
