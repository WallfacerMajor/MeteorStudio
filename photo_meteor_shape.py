"""Measure linear light in a single long exposure and adjacent registered images."""
from __future__ import annotations

import math
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np


def _rectified(image, points, inverse):
    xy = points if inverse is None else points @ inverse[:2,:2].T + inverse[:2,2]
    return cv2.remap(image,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).astype(np.float32)


def _profile(tile):
    first,last = tile[:4],tile[-4:]
    sky = (np.median(first,axis=0)+np.median(last,axis=0))*.5
    sky_values = np.concatenate((first,last),axis=0)-sky
    noise = max(.70,1.4826*float(np.median(np.abs(sky_values))))
    return tile-sky,noise


def _inverse(matrix):
    return cv2.invertAffineTransform(np.asarray(matrix,dtype=np.float64)) if matrix is not None else None


def _morphology(ridge, signal, noise, y):
    positive = signal >= 2.*noise
    if np.count_nonzero(positive) < 8:
        return None
    weights = np.clip(ridge - noise,0.,None)
    columns = weights.sum(axis=0).clip(.01)
    centroid = (weights * y[:,None]).sum(axis=0)/columns
    width = np.sqrt((weights*(y[:,None]-centroid)**2).sum(axis=0)/columns)*2.355
    along = np.flatnonzero(positive)
    centerline = np.polyval(np.polyfit(along,centroid[positive],1),along)
    residual = float(np.sqrt(np.mean((centroid[positive]-centerline)**2)))
    values = signal[positive]
    peak = int(np.argmax(signal))
    left,right = (float(np.mean(part)) for part in (signal[:12],signal[-12:]))
    peak_strength = float(signal[peak]/max(1.,np.percentile(values,60)))
    bright_bands = signal > max(3.8*noise,np.max(signal)*.46)
    runs = np.flatnonzero(np.diff(np.r_[False,bright_bands,False])).reshape(-1,2)
    return {"detected_fraction":round(float(np.mean(positive)),4),
            "ridge_residual_pixels":round(residual,3),"median_width_pixels":round(float(np.median(width[positive])),3),
            "width_p10_pixels":round(float(np.percentile(width[positive],10)),3),
            "width_p90_pixels":round(float(np.percentile(width[positive],90)),3),
            "peak_at_fraction":round(peak/max(1,len(signal)-1),3),"peak_ratio":round(peak_strength,3),
            "end_a_brightness":round(left,3),"end_b_brightness":round(right,3),
            "separate_bright_sections":sum(bool((b-a)>=3) for a,b in runs),
            "local_brightening":bool(peak_strength>=1.72 and signal[peak]>=5.*noise),
            "brightness_taper":bool(max(left,right)>=3.*noise and abs(left-right)>=.45*max(left,right))}


def measure_track_shape(gray, track_xy, *, before=None,after=None,before_matrix=None,after_matrix=None,
                        continuous_motion=False,persistent_optics=False):
    """Score a bounded optical contribution. End A/B follow candidate coordinates, not time."""
    a,b = np.asarray(track_xy,dtype=np.float64)
    delta = b-a
    length = float(np.linalg.norm(delta))
    output = {"axis_degrees":round(math.degrees(math.atan2(delta[1],delta[0]))%180.,2),
              "length_analysis_pixels":round(length,3),"direction":"unknown",
              "score_delta":0.,"status":"insufficient_ridge","profile":[]}
    if length < 6. or min(gray.shape) < 22:
        return output
    unit = delta/length
    y = np.arange(-9,10,dtype=np.float64)
    x = np.linspace(0., 1., 64)
    axis = a + x[:,None] * delta
    points = axis[None,:,:] + y[:,None,None] * np.asarray((-unit[1],unit[0]))[None,None,:]
    valid = (points[:,:,0]>=1)&(points[:,:,0]<=gray.shape[1]-2)&(points[:,:,1]>=1)&(points[:,:,1]<=gray.shape[0]-2)
    if np.mean(valid) < .66:
        return {**output,"status":"outside_photo"}
    middle = _rectified(gray,points,None)
    detail,noise = _profile(middle)
    core = slice(5,14)
    ridge = detail[core]
    signal = np.clip(np.sort(ridge,axis=0)[-3:].mean(axis=0),0,None)
    own_shape = _morphology(ridge,signal,noise,y[core])
    output["profile"] = np.round(signal,3).tolist()
    if own_shape is None:
        return output
    output.update(own_shape,status="measured",sky_noise=round(noise,3),
                  saturated_fraction=round(float(np.mean(np.max(middle[core],axis=0)>=250.)),3))
    if any(neighbor is None or neighbor.shape != gray.shape or matrix is None
           for neighbor,matrix in ((before,before_matrix),(after,after_matrix))):
        return output
    previous, following = (_profile(_rectified(neighbor,points,_inverse(matrix)))[0]
                           for neighbor,matrix in ((before,before_matrix),(after,after_matrix)))
    # Require the same locations to be brighter than both adjacent exposures.
    flash = np.minimum(detail-previous,detail-following)[core]
    flash_curve = np.sort(flash,axis=0)[-3:].mean(axis=0)
    excess = flash_curve >= max(1.75,2.3*noise)
    strength = float(np.mean(np.clip(flash_curve/noise,0.,6.)))
    follow = np.sort(following[core],axis=0)[-3:].mean(axis=0)
    prev = np.sort(previous[core],axis=0)[-3:].mean(axis=0)
    post_only = (follow-prev>=max(2.5,2.3*noise)) & (signal>=2.5*noise)
    post_fraction = float(np.mean(post_only))
    output.update(flash_profile=np.round(flash_curve,3).tolist(),
                  current_only_fraction=round(float(np.mean(excess)),4),
                  ridge_stack_strength=round(strength,3),afterglow_fraction=round(post_fraction,4),
                  afterglow_possible=bool(post_fraction>=.17 and not continuous_motion and not persistent_optics))
    if (not continuous_motion and not persistent_optics and length>=12. and np.mean(excess)>=.51
            and output["ridge_residual_pixels"]<=1.65 and output["detected_fraction"]>=.61
            and output["saturated_fraction"]<=.40):
        # A weak track may earn support through accumulation across its length.
        # Asymmetric shape and possible afterglow explain evidence without
        # promoting a direction or the direction of an airplane.
        output["score_delta"] = round(float(np.clip((strength-1.9)*2.0,0.,5.)),3)
    return output


def score_shape_rows(rows,cache,flight_rows=(),stopped=None):
    """Reuse rolling pixels and the exact candidate list; keep scores side by side."""
    import rawpy

    from photo_flight_review import _candidate_id

    flying = {(row["path"],item["candidate_id"]):item["status"] for row in flight_rows for item in row["candidates"]}
    for row in rows:
        if stopped is not None and stopped():
            break
        if not row["candidates"]:
            continue
        path = Path(row["path"])
        try:
            current = cache.get(path).gray
            prior = next_frame = None
            alignment = row.get("alignment")
            if alignment and min(alignment["before_quality"],alignment["after_quality"])>=.15:
                prior,next_frame = (cache.get(Path(row[name])).gray for name in ("before","after"))
        except (ValueError,OSError,RuntimeError,rawpy.LibRawError,cv2.error):
            current = prior = next_frame = alignment = None
        transforms = [None,None]
        if current is not None and alignment:
            scale = (np.asarray(current.shape[::-1])-1)/(np.asarray(row["analysis_size"])-1)
            conjugate = np.diag([*scale,1.])
            inverse = np.linalg.inv(conjugate)
            for index,key in enumerate(("before_matrix","after_matrix")):
                affine = np.eye(3)
                affine[:2] = alignment[key]
                transforms[index] = (conjugate @ affine @ inverse)[:2]
        bank = []
        for index,item in enumerate(row["candidates"],1):
            identity = _candidate_id(item)
            if current is None:
                shape = {"status":"unavailable","score_delta":0.,"direction":"unknown","profile":[]}
            else:
                track = np.asarray(item["track_normalized"])*(np.asarray(current.shape[::-1])-1)
                shape = measure_track_shape(current,track,before=prior,after=next_frame,
                    before_matrix=transforms[0],after_matrix=transforms[1],
                    continuous_motion=bool(item["continuous_motion"] or flying.get((row["path"],identity)) in
                                           ("continuous_motion","consistent_one_side")),
                    persistent_optics=bool(item["persistent_aligned_optics"]))
            old_rank = item["temporal_rank"]
            adjusted = min(100.,old_rank+shape["score_delta"])
            bank.append({"candidate_id":identity,"candidate_index":item.get("candidate_index"),"source":item["source"],
                         "track_normalized":item["track_normalized"],"original_score":item.get("original_score"),
                         "original_length_px":round(float(np.linalg.norm(np.diff(np.asarray(item["track_xy"]),axis=0))),2),
                         "unchanged_temporal_score":old_rank,"temporal_position_in_frame":index,
                         "shape_assisted_rank":round(adjusted,4),"shape":shape})
        yield {"path":str(path),"candidates":bank}


def _shape_figure(folder,path,item):
    shape = item["shape"]
    points = shape.get("profile",[])
    if not points:
        return None
    height,width = 180,770
    picture = np.full((height,width,3),(24,30,38),dtype=np.uint8)
    x = np.linspace(48,width-24,len(points))
    margin = 32
    base = height-margin
    reference = max(max(points),max(shape.get("flash_profile",[]),default=0.),1.)
    cv2.line(picture,(48,base),(width-24,base),(92,109,126),1,cv2.LINE_AA)
    for field,color in (("profile",(249,214,142)),("flash_profile",(113,210,255))):
        values = shape.get(field)
        if values:
            y = base-np.clip(np.asarray(values)/reference,0.,1.)*(base-margin)
            polygon = np.rint(np.column_stack((x,y))).astype(np.int32)
            cv2.polylines(picture,[polygon],False,color,2,cv2.LINE_AA)
    for label,p in (("A",(48,height-10)),("B",(width-38,height-10))):
        cv2.putText(picture,label,p,cv2.FONT_HERSHEY_SIMPLEX,.46,(205,218,226),1,cv2.LINE_AA)
    key = sha256((path+item["candidate_id"]).encode()).hexdigest()[:18]
    name = f"亮度剖面-{key}.png"
    written,blob = cv2.imencode(".png",picture)
    if written:
        blob.tofile(folder/name)
        return name
    return None


def write_shape_report(folder,rows,cache,limit=36,*,selected_paths=(),flight_rows=(),stopped=None):
    output = list(score_shape_rows(rows,cache,flight_rows,stopped=stopped))
    chosen = set(selected_paths)
    indexed = [(row,item) for row in output for item in row["candidates"] if not chosen or row["path"] in chosen]
    if chosen:
        display = indexed[:limit]
    else:
        base = sorted(indexed,key=lambda found:-found[1]["unchanged_temporal_score"])[:limit]
        assisted = sorted(indexed,key=lambda found:-found[1]["shape_assisted_rank"])[:limit]
        base_ids = {(frame["path"],item["candidate_id"]) for frame,item in base}
        display = base + [(frame,item) for frame,item in assisted if (frame["path"],item["candidate_id"]) not in base_ids]
    cards = []
    for frame,item in display:
        shape = item["shape"]
        evidence = []
        if shape.get("local_brightening"):
            evidence.append("沿线局部亮峰")
        if shape.get("brightness_taper"):
            evidence.append("一端亮度渐弱")
        if shape.get("afterglow_possible"):
            evidence.append("后帧可见近原位残余，需核实尾迹")
        if shape.get("separate_bright_sections",0)>1:
            evidence.append("沿线亮度有断续")
        name = _shape_figure(folder,frame["path"],item)
        figure = f'<a href="{name}"><img src="{name}" loading="lazy" alt="沿候选轨迹亮度剖面"></a>' if name else ""
        angle = f"轴角 {shape.get('axis_degrees',0):g}°" if "axis_degrees" in shape else "轴角未量得"
        morphology = (f" · 亮脊偏离 {shape['ridge_residual_pixels']:g} 像素"
                      f" · 亮脊宽度约 {shape['width_p10_pixels']:g}–{shape['width_p90_pixels']:g} 像素"
                      if "ridge_residual_pixels" in shape else " · 亮脊证据偏弱")
        cards.append(f"<article data-temporal='{item['unchanged_temporal_score']}' data-shape='{item['shape_assisted_rank']}'>"
                     f"<h2>{escape(Path(frame['path']).name)} · {item['candidate_id']}</h2>"
                     f"<p>时序 {item['unchanged_temporal_score']:.1f} · 开启轨迹辅助 {item['shape_assisted_rank']:.1f}"
                     f" · 轨迹贡献 +{shape['score_delta']:g}</p><p>{angle} · 原片轨长 {item['original_length_px']:g} 像素"
                     f"{morphology} · 长曝光来向未确认</p>" + figure + (f"<p>{' · '.join(evidence)}</p>" if evidence else "")+"</article>")
    result = folder/"meteor_track_shape.json"
    result.write_text(json.dumps({"format":"meteor-photo-track-shape-v1","results":output},ensure_ascii=False,
                                 indent=2,allow_nan=False),encoding="utf-8")
    html = folder/"流星轨迹形态.html"
    html.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>流星轨迹形态</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{background:#141b21;color:#edf3f9;font:16px sans-serif;max-width:1020px;margin:auto;padding:22px}}
h1,h2{{font-weight:570}}img{{width:min(100%,770px)}}article{{padding:12px 0;border-top:1px solid #4b5965}}a{{color:#addef8}}</style>
<h1>流星轨迹形态</h1><p>浅蓝为沿亮线的强度，浅黄为相邻画面扣除后的强度，A／B 是两端的像面位置。
亮度非光度定标，轴角从照片右侧顺时针量到 180°。单张长曝光中的亮端和暗端不足以判断来向。
轨迹辅助只计入前后差分中的连贯亮脊，最高加 5 分，原筛片和时序分可随时对照。</p>
<p><a href="meteor_track_shape.json">逐条形态及辅助分 JSON</a> ·
<label><input type="checkbox" id="shape-ranking">按轨迹辅助分排序</label></p>
<main>{''.join(cards) or '<p>当前没有可显示的轨迹。</p>'}</main>
<script>
const rankToggle=document.getElementById('shape-ranking');
const listing=document.querySelector('main');
const articles=Array.from(listing.querySelectorAll('article'));
rankToggle.addEventListener('change',()=>{{
const key=rankToggle.checked?'shape':'temporal';
const ordered=articles.slice().sort((a,b)=>Number(b.dataset[key])-Number(a.dataset[key]));
listing.append(...ordered);
}});
</script></html>""",encoding="utf-8")
    return {"gallery":str(html),"result_path":str(result),
            "boosted_tracks":sum(item["shape"]["score_delta"]>0. for row in output for item in row["candidates"])}
