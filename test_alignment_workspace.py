import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, TiffImagePlugin

from alignment_workspace import AlignmentWorkspace, needs_alignment_review


class FakeVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeWidget:
    def configure(self, **_kwargs):
        pass

    def focus_set(self):
        pass

    def selection_range(self, *_args):
        pass


class FakeInspector:
    def select(self, *_args):
        pass

    _inspector_canvas = SimpleNamespace(yview_moveto=lambda *_args: None)


class ReferenceFocalInputTests(unittest.TestCase):
    def test_original_fallback_requires_alignment_review(self):
        self.assertTrue(needs_alignment_review("已输出（原始状态）"))
        self.assertTrue(needs_alignment_review("已导出（需复查）"))
        self.assertFalse(needs_alignment_review("已导出"))

    def test_reference_without_exif_requires_user_value(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.png"
            Image.new("RGB", (80, 60), "black").save(path)
            fake = SimpleNamespace(
                sensor_diagonal=FakeVar(43.2666),
                reference_focal_length=FakeVar(""),
                reference_focal_input=FakeWidget(),
                reference_focal_status=FakeVar(""),
                configuration=FakeInspector(), inputs_tab=FakeInspector(),
                edit_inspector=FakeInspector(),
            )
            fake._focus_reference_focal = lambda message: AlignmentWorkspace._focus_reference_focal(fake, message)
            with self.assertRaisesRegex(ValueError, "请填写参考图焦距"):
                AlignmentWorkspace._reference_focal(fake, path)
            fake.reference_focal_length.value = "20"
            focal, source = AlignmentWorkspace._reference_focal(fake, path)
        self.assertEqual(focal, 20.0)
        self.assertIn("用户填写", source)

    def test_reference_exif_overrides_text_field(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.jpg"
            exif = Image.Exif()
            exif[37386] = TiffImagePlugin.IFDRational(35, 1)
            Image.new("RGB", (80, 60), "black").save(path, exif=exif)
            fake = SimpleNamespace(
                sensor_diagonal=FakeVar(43.2666),
                reference_focal_length=FakeVar("50"),
            )
            focal, source = AlignmentWorkspace._reference_focal(fake, path)
        self.assertEqual(focal, 35.0)
        self.assertEqual(source, "EXIF")


if __name__ == "__main__":
    unittest.main()
