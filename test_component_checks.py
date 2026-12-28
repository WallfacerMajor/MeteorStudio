"""Isolated component discovery, diagnostics, and workflow integration."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import plistlib
from unittest.mock import patch

import component_checks
import platform_utils
import software_registry as software
from component_checks import diagnostic_report, inspect_components
from software_registry import SoftwareRegistry


class ComponentChecksTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.settings = self.root / "settings.ini"
        self.registry_path = self.settings.with_suffix(".software.json")
        self.registry = SoftwareRegistry(self.registry_path)
        environment = patch.dict(os.environ, {"METEOR_QT_SETTINGS": str(self.settings)})
        environment.start()
        self.addCleanup(environment.stop)

    def executable(self, component, folder):
        spec = self.registry.specs[component]
        name = software._names(spec)[0]
        path = self.root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            path.write_bytes(b"MZ" + b"\0" * 58 + (64).to_bytes(4, "little") + b"PE\0\0")
        else:
            path.write_bytes(b"#!/bin/sh\nexit 0\n")
            path.chmod(0o700)
        return path

    def test_manual_precedence_invalid_selection_and_atomic_update(self):
        stored = self.executable("siril", "custom")
        auto = self.executable("siril", "discovered")
        incorrect = self.executable("ptgui", "discovered")
        self.registry.save("siril", str(stored))
        with patch.object(self.registry, "_candidates", return_value=[(auto, "system")]):
            self.assertEqual(self.registry.resolve("siril"), stored)
            before = self.registry_path.read_bytes()
            with self.assertRaises(ValueError):
                self.registry.save_many({"siril": "", "ffprobe": str(incorrect)})
            self.assertEqual(self.registry_path.read_bytes(), before)
            self.assertEqual(self.registry.paths["siril"], str(stored))
            stored.unlink()
            self.assertIsNone(self.registry.resolve("siril"))
            failed = inspect_components(self.registry, keys=["siril"])[0]
            self.assertEqual((failed.status, failed.source), ("needs_attention", "manual"))
            self.assertEqual(failed.path, stored)
            self.registry.save("siril", "")
            self.assertEqual(self.registry.resolve("siril"), auto)

    def test_discovery_finds_new_install_without_persisting(self):
        binary = self.executable("ptgui", "custom")
        with patch.object(self.registry, "_candidates", return_value=[(binary, "system")]):
            binary.unlink()
            absent = inspect_components(self.registry, keys=["ptgui"])[0]
            self.assertEqual((absent.status, absent.source), ("needs_attention", "missing"))
            self.executable("ptgui", "custom")
            found = inspect_components(self.registry, keys=["ptgui"])[0]
            self.assertEqual((found.status, found.source), ("found", "system"))
        self.assertFalse(self.registry_path.exists())

    def test_ffprobe_sibling_and_override_used_by_real_decoder_entry(self):
        import video_decode
        from video_meteor_core import VideoInfo

        binary = self.executable("ffmpeg", "tools")
        sibling = self.executable("ffprobe", "tools")
        override = self.executable("ffprobe", "separate")
        self.registry.save("ffmpeg", str(binary))
        self.assertEqual(SoftwareRegistry().resolve("ffprobe"), sibling)
        self.registry.save("ffprobe", str(override))

        metadata = {"streams": [{"codec_name": "h264", "r_frame_rate": "24/1", "avg_frame_rate": "24/1",
                                 "nb_frames": "120", "start_time": "0.0"}]}
        replies = [subprocess.CompletedProcess([], 0, stdout=json.dumps(metadata)),
                   subprocess.CompletedProcess([], 0)]
        with patch("video_decode.subprocess.run", side_effect=replies) as run, patch.object(sys, "platform", "win32" if os.name == "nt" else "linux"):
            info = VideoInfo(width=64, height=36, fps=24.0, frames=120, duration=5.0)
            self.assertTrue(video_decode.can_hybrid_decode(self.root / "sample.mp4", info))
        self.assertEqual(run.call_args_list[0].args[0][0], str(override))
        self.assertEqual(run.call_args_list[1].args[0][0], str(binary))

    def test_darwin_bundle_discovery_and_siril_catalogue(self):
        from panorama_alignment import _catalogue_path

        applications = self.root / "Applications"
        siril = applications / "SiriL.app" / "Contents"
        cli = siril / "Resources" / "bin" / "siril-cli"
        incomplete = siril / "MacOS" / "siril-cli"
        ptgui = applications / "PTGui Pro.app" / "Contents"
        renderer = ptgui / "MacOS" / "PTGui Renderer"
        for path in (cli, incomplete, renderer):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\xfe\xed\xfa\xcf")
            path.chmod(0o755)
        incomplete.write_bytes(b"\x7fELF")
        (ptgui / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": renderer.name}))
        stars = siril / "Resources" / "share" / "siril" / "catalogue" / "stars.csv"
        stars.parent.mkdir(parents=True)
        stars.write_text("name,mag\n", encoding="utf-8")
        with patch.object(sys, "platform", "darwin"), patch.object(Path, "home", return_value=self.root), \
                patch.object(os, "get_exec_path", return_value=[]), patch.dict(os.environ, {"METEOR_SIRIL_CATALOGUE": ""}):
            self.assertEqual(self.registry.resolve("siril"), cli)
            self.assertEqual(self.registry.resolve("ptgui"), renderer)
            self.registry.save_many({"siril": str(siril.parent), "ptgui": str(ptgui.parent)})
            self.assertEqual(SoftwareRegistry().resolve("siril"), cli)
            self.assertEqual(SoftwareRegistry().resolve("ptgui"), renderer)
            self.assertEqual(_catalogue_path(), stars)

    def test_darwin_frozen_keeps_internal_program_environment_and_sanitizes_external(self):
        contents = self.root / "Meteor Studio.app" / "Contents"
        executable = contents / "MacOS" / "MeteorStudio"
        frameworks = contents / "Frameworks"
        resources = contents / "Resources"
        internal = resources / "ffmpeg"
        for path in (executable, internal, frameworks / "runtime"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\xfe\xed\xfa\xcf")
            path.chmod(0o755)
        homebrew = self.root / "homebrew" / "bin"
        search = os.pathsep.join((str(frameworks), str(homebrew)))
        with patch.object(sys, "platform", "darwin"), patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "_MEIPASS", str(frameworks), create=True), patch.object(sys, "executable", str(executable)), \
                patch.dict(os.environ, {"PATH": search, "DYLD_LIBRARY_PATH": search}):
            location = self.registry.locate("ffmpeg")
            self.assertEqual((location.path, location.source), (internal, "bundled"))
            self.assertTrue(component_checks._trusted_software(internal, "ffmpeg"))
            self.assertIsNone(platform_utils.external_program_environment(internal))
            environment = platform_utils.external_program_environment(homebrew / "siril-cli")
            self.assertEqual(environment["PATH"], str(homebrew))
            self.assertEqual(environment["DYLD_LIBRARY_PATH"], str(homebrew))
            self.assertEqual(os.environ["PATH"], search)

    def test_probe_does_not_start_unknown_executables_or_licensed_gui(self):
        paths = {key: str(self.executable(key, "private-user-directory")) for key in self.registry.specs}
        self.registry.save_many(paths)
        with patch.object(component_checks, "_trusted_software", return_value=False), patch.object(
                    component_checks, "_run", side_effect=AssertionError("must not launch")):
            checks = inspect_components(self.registry, check=True, keys=["video", "siril", "starnet", "ptgui"])
        self.assertEqual([item.status for item in checks], ["unverified"] * 4)
        self.assertIn("权重", checks[2].detail)
        self.assertIn("许可证", checks[3].detail)
        export = json.dumps(diagnostic_report(checks), ensure_ascii=False)
        self.assertNotIn("private-user-directory", export)
        self.assertNotIn("path", export)
        self.assertNotIn("sample.mp4", export)

    def test_probe_timeout_is_reported(self):
        self.registry.save("siril", str(self.executable("siril", "tools")))
        with patch.object(component_checks, "_trusted_software", return_value=True), patch.object(
                component_checks, "_run", side_effect=subprocess.TimeoutExpired(["siril-cli"], 6)):
            result = inspect_components(self.registry, check=True, keys=["siril"])[0]
        self.assertEqual(result.status, "needs_attention")
        self.assertIn("超时", result.detail)

    def test_cli_schema_and_redacted_read_only_output(self):
        binary = self.executable("siril", "private-user-directory")
        self.registry.save("siril", str(binary))
        before = self.registry_path.read_bytes()
        done = subprocess.run([sys.executable, "-m", "meteor_cli", "run", "components.inspect", "--input", "-"],
                              input='{"keys":["siril"]}', capture_output=True, encoding="utf-8", timeout=20,
                              env=dict(os.environ, PYTHONIOENCODING="utf8"), check=True)
        report = json.loads(done.stdout)["result"]
        self.assertEqual(report["components"][0]["status"], "found")
        self.assertEqual(report["components"][0]["source"], "manual")
        self.assertNotIn("private-user-directory", done.stdout)
        self.assertEqual(self.registry_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
