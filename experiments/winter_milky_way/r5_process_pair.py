"""Explicit local RGB16 source/starless pair processing; no model invocation."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

from .engine import PRESETS, validate
from .winter_workflow import open_developed, export_enhanced, read_rgb16_tiff


def _rgb8(pixels, width):
    height = max(1, round(pixels.shape[0]*width/pixels.shape[1]))
    resized = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
    return ((resized.astype(np.uint32)+128)//257).astype(np.uint8)


def _font(size=18):
    for path in ("C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _contact(before, after, box, destination):
    x0, y0, x1, y1 = box
    width = min(1000, x1-x0)
    a = _rgb8(before[y0:y1, x0:x1], width)
    b = _rgb8(after[y0:y1, x0:x1], width)
    canvas = Image.new("RGB", (width*2, a.shape[0]+38), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 6), "原叠图", font=_font(), fill="white")
    draw.text((width+12, 6), "增强成片", font=_font(), fill="white")
    canvas.paste(Image.fromarray(a), (0, 38))
    canvas.paste(Image.fromarray(b), (width, 38))
    canvas.save(destination, quality=95)


def _jpeg_data(image, box, width=2200):
    x0, y0, x1, y1 = box
    rgb8 = _rgb8(image[y0:y1, x0:x1], min(width, x1-x0))
    stream = BytesIO()
    Image.fromarray(rgb8).save(stream, "JPEG", quality=94, subsampling=0)
    return "data:image/jpeg;base64,"+base64.b64encode(stream.getvalue()).decode("ascii"), rgb8.shape[1], rgb8.shape[0]


def _comparison_html(before, after, region, destination):
    h, w = before.shape[:2]
    views = {}
    for key, label, box in (("region", "巴环与猎户座", region),
                            ("full", "完整画幅", (0, 0, w, h))):
        left, ww, hh = _jpeg_data(before, box)
        right, rw, rh = _jpeg_data(after, box)
        assert (ww, hh) == (rw, rh)
        views[key] = dict(before=left, after=right, width=ww, height=hh, label=label, box=box)
    data = json.dumps(views, ensure_ascii=False, separators=(",", ":"))
    html = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>冬季银河增强前后</title><style>body{margin:0;background:#191b1e;color:#ecedef;font:16px system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:18px}h1{font-size:21px}p{color:#b5bec4}button{color:inherit;background:#30363b;border:1px solid #69747a;border-radius:6px;padding:9px 13px;margin:0 8px 12px 0;cursor:pointer}button[aria-pressed="true"]{background:#516775}#viewer{position:relative;width:100%;overflow:hidden;touch-action:none;cursor:ew-resize}img{display:block;width:100%;height:100%;pointer-events:none}#before{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:white;pointer-events:none}#divider:after{content:"↔";position:absolute;top:50%;left:-18px;width:38px;height:38px;border-radius:50%;background:white;color:#222;text-align:center;line-height:38px}#caption{font-size:13px;color:#b5bec4}</style></head><body><main>
<h1>冬季银河 · 增强前后</h1><p>两幅图来自同坐标的原始叠图与正式 RGB16 成片。拖动分界线；按住按钮临时看原图。内嵌 JPEG 只供浏览。</p>
<button data-view="region" aria-pressed="true">巴环与猎户座</button><button data-view="full" aria-pressed="false">完整画幅</button><button id="hold">按住看原图</button>
<div id="viewer"><img id="after" alt="增强成片"><img id="before" alt="原始叠图"><div id="divider"></div></div><p id="caption"></p>
</main><script>const views=__VIEWS__;const viewer=document.getElementById('viewer'),before=document.getElementById('before'),after=document.getElementById('after'),divider=document.getElementById('divider');let split=50,drag=false,hold=false;
function paint(){before.style.clipPath=hold?'inset(0 0 0 0)':`inset(0 ${100-split}% 0 0)`;divider.style.left=split+'%';divider.hidden=hold}
function select(key){let v=views[key];before.src=v.before;after.src=v.after;viewer.style.aspectRatio=v.width+'/'+v.height;document.getElementById('caption').textContent=v.label+' · 原图坐标 '+v.box.join(', ');document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===key)));paint()}
function move(e){let r=viewer.getBoundingClientRect();split=Math.max(0,Math.min(100,(e.clientX-r.left)/r.width*100));paint()}
viewer.addEventListener('pointerdown',e=>{drag=true;viewer.setPointerCapture(e.pointerId);move(e)});viewer.addEventListener('pointermove',e=>{if(drag)move(e)});viewer.addEventListener('pointerup',()=>drag=false);viewer.addEventListener('pointercancel',()=>drag=false);
document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>select(b.dataset.view)));let button=document.getElementById('hold');function setHold(v){hold=v;paint()}button.addEventListener('pointerdown',e=>{button.setPointerCapture(e.pointerId);setHold(true)});button.addEventListener('pointerup',()=>setHold(false));button.addEventListener('pointercancel',()=>setHold(false));button.addEventListener('keydown',e=>{if(e.key===' '||e.key==='Enter')setHold(true)});button.addEventListener('keyup',e=>{if(e.key===' '||e.key==='Enter')setHold(false)});window.addEventListener('blur',()=>setHold(false));select('region');</script></body></html>'''
    destination.write_text(html.replace("__VIEWS__", data), encoding="utf-8")


def _box(values, shape, *, default):
    h, w = shape[:2]
    if values is None:
        coords = default(w, h)
    else:
        coords = tuple(int(v) for v in values)
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"裁切/局部坐标超出 {w}×{h} 图像：{coords}")
    return coords


def _delivery_artifacts(original, starless, result, folder, region, tight):
    width = min(1400, original.shape[1])
    source_preview = _rgb8(original, width)
    starless_preview = _rgb8(starless, width)
    result_preview = _rgb8(result, width)
    stars_preview = np.maximum(source_preview.astype(np.int32)-starless_preview.astype(np.int32), 0).astype(np.uint8)
    for name, pixels in (("original-1400.jpg", source_preview),
                         ("starless-1400.jpg", starless_preview),
                         ("stars-1400.jpg", stars_preview),
                         ("result-1400.jpg", result_preview)):
        Image.fromarray(pixels).save(folder / name, quality=96)
    _contact(original, result, region, folder / "巴环同坐标前后.jpg")
    x0, y0, x1, y1 = region
    Image.fromarray(((original[y0:y1,x0:x1].astype(np.uint32)+128)//257).astype(np.uint8)).save(folder / "巴环原图1比1.png")
    Image.fromarray(((result[y0:y1,x0:x1].astype(np.uint32)+128)//257).astype(np.uint8)).save(folder / "巴环增强1比1.png")
    with tifffile.TiffFile(folder / "result.tif") as tif:
        icc = tif.pages[0].tags[34675].value if 34675 in tif.pages[0].tags else None
    tags = [(34675, "B", len(icc), icc, False)] if icc else None
    x0, y0, x1, y1 = tight
    tifffile.imwrite(folder / "result-tight.tif", result[y0:y1,x0:x1],
                     photometric="rgb", extratags=tags)
    Image.fromarray(_rgb8(result[y0:y1,x0:x1], width)).save(folder / "result-tight-1400.jpg", quality=96)
    _comparison_html(original, result, region, folder / "查看增强前后.html")
    (folder / "delivery.json").write_text(json.dumps({"region": region, "tight_crop": tight,
        "preview": "同一 RGB16 原图/成片以相同 sRGB 显示转换至 JPEG；无额外调色",
        "star_view": "黑底只展示原图减无星底图的正向星点，负向有符号残差仍保留于正式合成"},
        ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="用已提供的无星 TIFF 增强冬季银河；输入只读")
    parser.add_argument("--source", type=Path, required=True, help="原始已显影 RGB16 TIFF")
    parser.add_argument("--starless", type=Path, required=True, help="同尺寸、同色域 RGB16 无星 TIFF")
    parser.add_argument("--enhanced", type=Path, help="已有 RGB16 增强成片；提供时只建交付图，不重复增强")
    parser.add_argument("--output", type=Path, required=True, help="输出根目录；自动建立独立时间戳子目录")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="立体")
    parser.add_argument("--settings", type=Path, help="可选 JSON 参数，覆盖预设")
    parser.add_argument("--ground-mask", type=Path, help="可选同尺寸单通道地景蒙版，白色保护")
    parser.add_argument("--emission", type=float, help="覆盖发射星云强度 0–100")
    parser.add_argument("--emission-reach", type=float, help="覆盖弱信号范围 0–100")
    parser.add_argument("--emission-hue", type=float, help="覆盖星云色调 0 暖红至 100 粉紫")
    parser.add_argument("--emission-saturation", type=float, help="覆盖星云颜色浓度 0–100")
    parser.add_argument("--region", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"),
                        help="同坐标局部；默认按本轮巴环画幅比例")
    parser.add_argument("--tight-crop", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"),
                        help="紧裁区域；默认轻裁左右与顶部，保留底部")
    args = parser.parse_args(argv)
    settings = dict(PRESETS[args.preset], scope="auto")
    if args.settings is not None:
        settings.update(json.loads(args.settings.read_text(encoding="utf-8-sig")))
    for key in ("emission", "emission_reach", "emission_hue", "emission_saturation"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    settings = validate(settings)
    if args.enhanced is None:
        prepared = open_developed(args.source, starless_source=args.starless)
        ground = None
        if args.ground_mask is not None:
            ground = tifffile.imread(args.ground_mask)
            if ground.ndim != 2 or ground.shape != prepared.model.shape or ground.dtype not in (np.uint8, np.uint16):
                raise ValueError("地景蒙版须为与原片同尺寸的单通道 8/16 位图")
        folder = export_enhanced(prepared, args.output, settings, ground_mask=ground)
        original, starless = prepared.levels[0], prepared.model.starless_native
        result = tifffile.memmap(folder / "result.tif")
    else:
        original = read_rgb16_tiff(args.source)
        starless = read_rgb16_tiff(args.starless)
        result = read_rgb16_tiff(args.enhanced)
        if original.shape != starless.shape or original.shape != result.shape:
            raise ValueError("原图、无星图和已有成片须为同尺寸 RGB16")
        root = args.output.expanduser().resolve()
        if root.exists() and not root.is_dir():
            raise ValueError("输出根目录是文件，请选择文件夹")
        root.mkdir(parents=True, exist_ok=True)
        folder = root / (datetime.now().strftime("冬季银河交付_%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:10])
        folder.mkdir()
        shutil.copyfile(args.enhanced, folder / "result.tif")
    region = _box(args.region, result.shape, default=lambda w,h:
                  (round(.45*w), round(.02*h), round(.77*w), round(.56*h)))
    tight = _box(args.tight_crop, result.shape, default=lambda w,h:
                 (round(w*240/7760), round(h*24/5220), round(w*7520/7760), h))
    _delivery_artifacts(original, starless, result, folder, region, tight)
    print(folder)
    return folder


if __name__ == "__main__":
    main()
