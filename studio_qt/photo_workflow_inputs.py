"""Input validation shared by the photo workflow's two alignment routes."""
from pathlib import Path

from meteor_composer_core import image_info


def developed_base(base, kind):
    if base.get("kind") != kind or not base.get("developed_path"):
        raise ValueError("请先在暗房确认当前类型的精修底片。")
    path = Path(base["developed_path"]).resolve()
    if not path.is_file():
        raise ValueError("找不到精修底片，请回到暗房重新生成。")
    width, height, dtype, _ = image_info(path)
    if path.suffix.lower() not in {".tif", ".tiff"} or dtype != "uint16":
        raise ValueError("请在暗房生成 16 位 TIFF 精修底片后再继续。")
    if (base.get("width"), base.get("height")) != (width, height):
        raise ValueError("精修底片的尺寸已变化，请在暗房重新生成。")
    return str(path), (width, height)
