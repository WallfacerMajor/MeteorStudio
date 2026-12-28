"""Reference-anchored tree transition and optional camera-coordinate denoising.

All inputs are read only. RGB16 reference/sky/mask are cropped and rendered;
lights are full camera-coordinate *linear* RGB16 frames. No registered light
is ever substituted inside a tree. Work is performed in bounded row strips.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import tifffile

if __package__:
    from .prepare_sample import develop, blend_display
else:
    from prepare_sample import develop, blend_display

cv2.setNumThreads(1)


def _path(path):
    value = Path(path).resolve()
    if not value.is_file():
        raise FileNotFoundError(f"缺少输入文件：{value}")
    return value


def _signature(paths, index, crop):
    return {"files": [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths],
            "reference_index": index, "crop_xywh": list(crop), "schema": 2}


def _sample_structure(frame, crop):
    x, y, w, h = crop
    # Use the lower image only for camera registration. No fixed pixel site.
    y += round(h * .68)
    h = max(16, round(h * .32))
    sample = cv2.resize(np.asarray(frame[y:y+h:8, x:x+w:8]),
                        (max(64, w//16), max(32, h//16)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1), cv2.CV_32F)


def prepare(reference_path, sky_path, ground_mask_path, light_paths,
            reference_index, cache_dir, *, crop_xywh=None, gains=None,
            auto_mask_path=None, manual_override_path=None, token=None, progress=None):
    """Validate inputs and cache small, reference-specific frame registration.

    Returns a JSON-serializable dictionary; no full-frame image is cached.
    The cache can be reused for changes of blend strengths or a hand mask.
    """
    reference, sky, mask = map(_path, (reference_path, sky_path, ground_mask_path))
    auto_mask = _path(auto_mask_path) if auto_mask_path else mask
    footprint = _path(manual_override_path) if manual_override_path else None
    lights = tuple(map(_path, light_paths))
    if not lights or not 0 <= reference_index < len(lights):
        raise ValueError("线性帧列表或参考帧索引无效")
    cache = Path(cache_dir).resolve()
    if cache in {p.parent for p in (reference, sky, mask, *lights)}:
        raise ValueError("缓存目录必须与输入目录分开")
    ref, dst, coarse = (tifffile.memmap(p) for p in (reference, sky, mask))
    if (ref.ndim != 3 or ref.shape[2] != 3 or ref.dtype != np.uint16 or
            dst.shape != ref.shape or dst.dtype != np.uint16 or
            coarse.shape != ref.shape[:2] or coarse.dtype != np.uint8):
        raise ValueError("参考、天空须同尺寸 RGB16，蒙版须同尺寸 uint8")
    if tifffile.memmap(auto_mask).shape != coarse.shape:
        raise ValueError("自动地景蒙版尺寸不一致")
    if footprint is not None:
        override = tifffile.memmap(footprint)
        if override.shape != coarse.shape or override.dtype != np.uint8:
            raise ValueError("手绘覆盖足迹须为同尺寸 uint8")
    light_shape = tifffile.memmap(lights[reference_index]).shape
    if crop_xywh is None:
        if light_shape[:2] != ref.shape[:2]:
            raise ValueError("全帧线性素材需要 crop_xywh")
        crop_xywh = (0, 0, ref.shape[1], ref.shape[0])
    x, y, w, h = map(int, crop_xywh)
    if (w, h) != (ref.shape[1], ref.shape[0]) or x < 0 or y < 0 or x+w > light_shape[1] or y+h > light_shape[0]:
        raise ValueError("crop_xywh 与参考帧或线性帧尺寸不一致")
    identity = _signature((reference, *lights), reference_index, (x,y,w,h))
    cache.mkdir(parents=True, exist_ok=True)
    record = cache / "branch-transition-prepare.json"
    if record.exists():
        try:
            prior = json.loads(record.read_text(encoding="utf-8"))
            if prior.get("signature") == identity:
                prior["sky"] = str(sky)
                prior["mask"] = str(mask)
                prior["auto_mask"] = str(auto_mask)
                prior["manual_override"] = str(footprint) if footprint else None
                if gains is not None:
                    prior["gains"] = list(map(float,gains))
                return prior
        except (ValueError, OSError):
            pass
    model = _sample_structure(tifffile.memmap(lights[reference_index]), (x,y,w,h))
    candidates = sorted(range(len(lights)), key=lambda i: abs(i-reference_index))[:11]
    accepted = []
    for i in candidates:
        if token is not None:
            token.raise_if_cancelled()
        if i == reference_index:
            accepted.append([i, 0.0, 0.0])
            continue
        frame = tifffile.memmap(lights[i])
        if frame.shape != light_shape or frame.dtype != np.uint16:
            continue
        shift, score = cv2.phaseCorrelate(model, _sample_structure(frame, (x,y,w,h)))
        dx, dy = shift[0]*16, shift[1]*16
        if score >= .20 and max(abs(dx), abs(dy)) <= 5:
            accepted.append([i, float(dx), float(dy)])
        if progress:
            progress(round(100*(len(accepted)+1)/max(1,len(candidates))), "检查固定机位线性帧…")
    accepted.sort(key=lambda entry: abs(entry[0]-reference_index))
    result = {"signature": identity, "reference": str(reference), "sky": str(sky),
              "mask": str(mask), "auto_mask": str(auto_mask),
              "manual_override": str(footprint) if footprint else None,
              "lights": [str(p) for p in lights],
              "reference_index": reference_index, "crop_xywh": [x,y,w,h],
              "accepted": accepted[:7], "cache_dir": str(cache),
              "gains": list(map(float,gains)) if gains is not None else None}
    record.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _smooth(v):
    v = np.clip(v, 0, 1)
    return v*v*(3-2*v)


def _temporal(frames, accepted, crop, y0, y1):
    x, top, w, _ = crop
    layers = []
    for i, dx, dy in accepted:
        frame = frames[i]
        pad = 8
        sy0 = max(0, top+y0-pad)
        sy1 = min(frame.shape[0], top+y1+pad)
        sx0 = max(0, x-pad)
        sx1 = min(frame.shape[1], x+w+pad)
        source = np.asarray(frame[sy0:sy1, sx0:sx1])
        affine = np.float32([[1, 0, sx0-x-dx], [0, 1, sy0-top-y0-dy]])
        layers.append(cv2.warpAffine(source, affine, (w, y1-y0),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(layers)


def render(prepared, output_path, *, transition_strength=1.0,
           ground_denoise_strength=0.0, manual_mask_path=None,
           protection_path=None, legacy_path=None, token=None, progress=None):
    """Write RGB16 composite and uint8 enhancement-protection map.

    Protection: 255 means retain reference star/branch/lamp detail. With both
    strengths zero, an existing legacy_path is copied byte-for-byte if given.
    """
    if not 0 <= transition_strength <= 1 or not 0 <= ground_denoise_strength <= 1:
        raise ValueError("力度必须在 0 到 1 之间")
    paths = [_path(prepared[key]) for key in ("reference", "sky", "mask")]
    lights = tuple(map(_path, prepared["lights"]))
    mask_path = _path(manual_mask_path) if manual_mask_path else paths[2]
    auto_mask_path = _path(prepared.get("auto_mask",prepared["mask"]))
    footprint_path = _path(prepared["manual_override"]) if prepared.get("manual_override") else None
    output = Path(output_path).resolve()
    protection = Path(protection_path).resolve() if protection_path else output.with_name(output.stem+"-protect.tif")
    if output in {*paths, *lights, mask_path} or protection in {*paths, *lights, mask_path, output}:
        raise ValueError("输出与输入不能同路径")
    ref, sky, mask, auto_mask = (tifffile.memmap(p) for p in (paths[0], paths[1], mask_path, auto_mask_path))
    footprint = tifffile.memmap(footprint_path) if footprint_path else None
    if (mask.shape != ref.shape[:2] or mask.dtype != np.uint8 or
            auto_mask.shape != mask.shape or auto_mask.dtype != np.uint8):
        raise ValueError("手绘蒙版须与参考图同尺寸 uint8")
    if footprint is not None and (footprint.shape != mask.shape or footprint.dtype != np.uint8):
        raise ValueError("手绘覆盖足迹须与参考图同尺寸 uint8")
    output.parent.mkdir(parents=True, exist_ok=True)
    protection.parent.mkdir(parents=True, exist_ok=True)
    if not transition_strength and not ground_denoise_strength and legacy_path:
        shutil.copyfile(_path(legacy_path), output)
        tifffile.imwrite(protection, np.asarray(mask), photometric="minisblack")
        return {"output": str(output), "protection": str(protection), "legacy_exact": True}
    h, w = mask.shape
    if not transition_strength and not ground_denoise_strength:
        original = tifffile.memmap(output,shape=ref.shape,dtype=np.uint16,photometric="rgb",bigtiff=False)
        for y in range(0,h,128):
            y1 = min(h,y+128)
            weight = 1-np.asarray(mask[y:y1],np.float32)/255
            original[y:y1] = blend_display(sky[y:y1],ref[y:y1],weight)
        original.flush(); original._mmap.close()
        tifffile.imwrite(protection,np.asarray(mask),photometric="minisblack")
        return {"output":str(output),"protection":str(protection),"legacy_exact":True}
    result = tifffile.memmap(output, shape=ref.shape, dtype=np.uint16, photometric="rgb", bigtiff=False)
    protect = tifffile.memmap(protection, shape=(h,w), dtype=np.uint8, bigtiff=False)
    frames = {i: tifffile.memmap(lights[i]) for i, _, _ in prepared["accepted"]}
    enough = len(frames) >= 3
    crop = prepared["crop_xywh"]
    # The coarse mask establishes a search region, never a fixed-height cut.
    # Downsampled signed distances avoid two full-size float maps.
    small = cv2.resize(np.asarray(mask), (max(1,w//4),max(1,h//4)), interpolation=cv2.INTER_AREA)
    binary = (small >= 128).astype(np.uint8)
    inside = (cv2.distanceTransform(binary, cv2.DIST_L2, 3)*4 if np.any(binary == 0)
              else np.full(binary.shape,10000,np.float32))
    outside = (cv2.distanceTransform(1-binary, cv2.DIST_L2, 3)*4 if np.any(binary == 1)
               else np.full(binary.shape,10000,np.float32))
    changed = 0
    for y in range(0, h, 64):
        if token is not None:
            token.raise_if_cancelled()
        y1 = min(h, y+64)
        # Far above every coarse/hand ground pixel the old and new solutions
        # are exactly the Siril sky. Avoid seeking seven RAW files there.
        if not np.any(mask[max(0,y-120):min(h,y1+120)]):
            result[y:y1] = sky[y:y1]
            protect[y:y1] = 0
            if progress:
                progress(round(100*y1/h), "重融枝缝与地景…")
            continue
        r = np.asarray(ref[y:y1], np.float32)
        s = np.asarray(sky[y:y1], np.float32)
        m = np.asarray(mask[y:y1], np.float32)/255
        map_x = np.broadcast_to(((np.arange(w,dtype=np.float32)+.5)*(inside.shape[1]/w)-.5)[None],(y1-y,w))
        map_y = np.broadcast_to(((np.arange(y,y1,dtype=np.float32)+.5)*(inside.shape[0]/h)-.5)[:,None],(y1-y,w))
        d_in = cv2.remap(inside,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        d_out = cv2.remap(outside,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # Estimate sky background across fine twigs from the reference itself.
        halo = 80
        ry0, ry1 = max(0,y-halo),min(h,y1+halo)
        gray8 = cv2.cvtColor((np.asarray(ref[ry0:ry1])//257).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        reduced = cv2.resize(gray8,(max(1,w//4),max(1,(ry1-ry0)//4)),interpolation=cv2.INTER_AREA)
        closed = cv2.morphologyEx(reduced,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(33,33)))
        bg = cv2.resize(cv2.GaussianBlur(closed,(0,0),2).astype(np.float32),(w,ry1-ry0),interpolation=cv2.INTER_LINEAR)[y-ry0:y1-ry0]*257
        lum = cv2.cvtColor(r,cv2.COLOR_RGB2GRAY)
        fine = _smooth(((bg-lum)/np.maximum(bg*.58,1800)-.17)/.55)
        # The reference must own visible branches. Open sky rapidly returns to
        # the Siril stack, removing the old wide single-frame noise collar.
        # The hand mask is a broad envelope. It cannot seal sky openings deep
        # inside a canopy, so local branch darkness drives opacity there.
        deep_anchor = _smooth((d_in-420)/300)
        tree = np.where(m >= .5, fine*(1-deep_anchor)+m*deep_anchor,
                        fine*(1-_smooth(d_out/120)))
        explicitly_painted = np.abs(np.asarray(mask[y:y1],np.int16)-
                                    np.asarray(auto_mask[y:y1],np.int16)) > 2
        if footprint is not None:
            explicitly_painted |= np.asarray(footprint[y:y1]) > 0
        tree = np.where(explicitly_painted,m,tree)
        sky_neighbor = (1-_smooth(d_out/100))*(1-tree)
        temporal = None
        if enough and (transition_strength or ground_denoise_strength):
            stack = _temporal(frames,prepared["accepted"],crop,y,y1).astype(np.float32)
            med = np.median(stack,axis=0)
            raw_ref = stack[0] if prepared["accepted"][0][0] == prepared["reference_index"] else np.asarray(frames[prepared["reference_index"]][crop[1]+y:crop[1]+y1,crop[0]:crop[0]+w],np.float32)
            gains = prepared.get("gains")
            if gains is None:
                # A caller without the Siril sidecar stays conservative.
                developed = r
            else:
                developed = develop(med.astype(np.uint16),np.asarray(gains,np.float64))[0].astype(np.float32)
            mad = np.median(np.abs(stack-med[None]),axis=0).mean(axis=2)
            diff = np.abs((med-raw_ref).mean(axis=2))
            moving = (diff > np.maximum(650,2.7*mad)) | (mad > np.maximum(500,raw_ref.mean(axis=2)*.08))
            bright = np.max(r,axis=2)>45000
            edges = np.abs(cv2.Laplacian(lum,cv2.CV_32F))>1300
            star = ((raw_ref-med).mean(axis=2)>np.maximum(250,1.8*mad)) & (cv2.Laplacian(lum,cv2.CV_32F)<-400)
            safe = ~(moving | bright | star | (edges & (diff>500)))
            # Keep continuous lightness while removing large color noise.
            correction = developed-r
            correction = np.clip(correction,-4500,4500)
            temporal = np.clip(r+correction*safe[...,None],0,65535)
        if temporal is None:
            temporal = r
        # Only sky holes immediately adjacent to twigs receive the camera
        # median. Stars and unstable branches are held by the reference gate.
        difference_halo = np.asarray(sky[ry0:ry1],np.float32)-np.asarray(ref[ry0:ry1],np.float32)
        color_offset = cv2.GaussianBlur(difference_halo,(0,0),18)[y-ry0:y1-ry0]
        sky_local = np.clip(temporal+color_offset,0,65535)
        sky_mix = s*(1-sky_neighbor[...,None]*transition_strength)+sky_local*(sky_neighbor[...,None]*transition_strength)
        canopy = 1-_smooth((d_in-300)/300)
        branch_foreground = r+(temporal-r)*canopy[...,None]
        branch_new = sky_mix*(1-tree[...,None])+branch_foreground*tree[...,None]
        # Tiny positive features in the reference are real frame detail;
        # preserve their cores before any temporal correction or alpha mix.
        local = cv2.medianBlur(lum.astype(np.float32),5)
        star_core = (lum-local > np.maximum(900,bg*.07)) & (d_in < 8) & (d_out < 48)
        branch_new = np.where(star_core[...,None],r,branch_new)
        old = s*(1-m[...,None])+r*m[...,None]
        # Orthogonal strengths: ground-only must not change the sky transition.
        deep = _smooth((d_in-300)/300)*tree
        branch_delta = transition_strength*(branch_new-old)
        ground_delta = ground_denoise_strength*deep[...,None]*(temporal-r)
        merged = old+branch_delta+ground_delta
        result[y:y1] = np.clip(np.rint(merged),0,65535).astype(np.uint16)
        # Enhancement protection follows physical foreground opacity, not
        # denoised sky openings. Ground-only retains the existing hand mask.
        foreground_protection = m*(1-transition_strength)+tree*transition_strength
        protect[y:y1] = np.clip(np.rint(foreground_protection*255),0,255).astype(np.uint8)
        changed += int(np.count_nonzero(np.max(np.abs(merged-old),axis=2)>1))
        if progress:
            progress(round(100*y1/h), "重融枝缝与地景…")
    result.flush(); protect.flush()
    result._mmap.close(); protect._mmap.close()
    for frame in (ref,sky,mask,auto_mask,*frames.values(),*([footprint] if footprint is not None else [])):
        if hasattr(frame,"_mmap") and frame._mmap is not None:
            frame._mmap.close()
    return {"output":str(output),"protection":str(protection),
            "accepted_frame_count":len(frames),"temporal_used":enough,
            "changed_fraction":changed/(h*w),"legacy_exact":False}


def main(argv=None):
    """Official headless entry for an existing, immutable Siril stack."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description="冬季银河原始 Siril 叠图枝缝重融")
    parser.add_argument("--siril-dir", type=Path, required=True, help="已有 winter-stack.json 的 Siril 目录（只读）")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的独立输出目录")
    parser.add_argument("--transition", type=float, default=1.0, help="枝缝过渡力度 0..1")
    parser.add_argument("--ground-denoise", type=float, default=0.0, help="固定机位地景降噪力度 0..1")
    parser.add_argument("--mask", type=Path, help="可选手绘地景蒙版 RGB 图同尺寸 uint8 灰度 TIFF")
    parser.add_argument("--reference-index", type=int, help="可选参考帧序号，从1开始；须已有相应显影参考层")
    args = parser.parse_args(argv)
    source = args.siril_dir.resolve()
    out = args.output_dir.resolve()
    sidecar_path = _path(source/"winter-stack.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar.get("kind") != "winter_siril_stack" or sidecar.get("schema") != 1:
        parser.error("输入目录不是 winter_siril_stack schema=1")
    if not 0 <= args.transition <= 1 or not 0 <= args.ground_denoise <= 1:
        parser.error("两项力度须在 0..1")
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        parser.error("输出目录必须与 Siril 输入目录分开")
    if out.exists() and any(out.iterdir()):
        parser.error("输出目录须为空，避免覆盖已有作品")
    index = args.reference_index or int(sidecar["reference_index_1based"])
    if not 1 <= index <= len(sidecar["sources"]):
        parser.error("参考帧序号越界")
    if index != int(sidecar["reference_index_1based"]):
        parser.error("独立 CLI 当前要求使用 Siril 已显影的参考帧；软件内可另选参考帧")
    reference = _path(source/sidecar["reference_layer"])
    sky = _path(source/sidecar["sky_layer"])
    mask_source = _path(args.mask) if args.mask else _path(source/sidecar["current_ground_mask"])
    lights = [_path(source/"siril-work"/f"light_{i:05d}.tif") for i in range(1,len(sidecar["sources"])+1)]
    out.mkdir(parents=True,exist_ok=True)
    mask_name = "ground-mask-current.tif"
    shutil.copyfile(mask_source,out/mask_name)
    default_name = "ground-mask-default.tif"
    shutil.copyfile(_path(source/sidecar["default_ground_mask"]),out/default_name)
    prepared = prepare(reference,sky,out/mask_name,lights,index-1,out/"branch-cache",
                       crop_xywh=sidecar["crop_xywh"],gains=sidecar["gains"],
                       auto_mask_path=out/default_name)
    image_name = "winter-branch-rgb16.tif"
    protect_name = "winter-branch-protect.tif"
    report = render(prepared,out/image_name,transition_strength=args.transition,
                    ground_denoise_strength=args.ground_denoise,
                    protection_path=out/protect_name,
                    legacy_path=source/sidecar["base_image"] if not args.transition and not args.ground_denoise else None)
    base = _path(source/sidecar["base_image"])
    stat = base.stat()
    document = dict(sidecar)
    document.update(source_siril_dir=str(source),default_ground_mask=default_name,
                    current_ground_mask=mask_name,current_image=image_name,
                    reference_index_current=index,
                    source_identity={"path":str(base),"size":stat.st_size,"modified_ns":stat.st_mtime_ns},
                    canvas_shape=[int(sidecar["crop_xywh"][3]),int(sidecar["crop_xywh"][2])],
                    versions=[{"image":image_name,"mask":mask_name,"reference_index_1based":index,
                               "transition_strength":args.transition,"ground_denoise_strength":args.ground_denoise,
                               "protection_mask":protect_name}])
    (out/"winter-stack.json").write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"branch-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"image":str(out/image_name),"protection":str(out/protect_name),
                      "sidecar":str(out/"winter-stack.json"),"report":report},ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
