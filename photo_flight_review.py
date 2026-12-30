"""Explain apparent moving tracks from an existing three-photo review."""
from __future__ import annotations

from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path

import numpy as np


def _project(line, matrix, size):
    points = np.asarray(line, dtype=np.float64) * (np.asarray(size) - 1)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _neighborhood(center, by_path):
    group = []
    for key, sign in (("before", -1), ("after", 1)):
        row = center
        matrix = np.eye(3)
        quality = 1.
        visited = {center["path"]}
        for step in range(1, 4):
            alignment = row.get("alignment")
            adjacent = row.get(key)
            if (not alignment or not adjacent or adjacent in visited or
                    alignment.get(key + "_quality", 0.) < .15):
                break
            transform = np.eye(3)
            transform[:2] = alignment[key + "_matrix"]
            matrix = matrix @ transform
            quality = min(quality, alignment[key + "_quality"])
            visited.add(adjacent)
            group.append((step * sign, adjacent, matrix.copy(), quality))
            row = by_path.get(adjacent, {})
    return group


def _candidate_match(center, neighbor, points, mid, axial, normal, length, step, expected):
    delta = points[1] - points[0]
    size = float(np.linalg.norm(delta))
    if size < 5.:
        return None
    delta /= size
    angle = math.degrees(math.acos(min(1., abs(float(axial @ delta)))))
    displacement = points.mean(axis=0) - mid
    shift = float(displacement @ axial)
    offset = float(displacement @ normal)
    if (angle > 7. or abs(offset) > max(6., min(26., .075 * length)) or
            abs(shift) < max(10., .42 * min(length, size)) * abs(step) or
            abs(shift) > max(95., .24 * max(center["analysis_size"])) * abs(step)):
        return None
    if expected is not None:
        target = expected * step
        if target * shift <= 0. or abs(target - shift) > max(26., .55 * abs(target), .48 * length):
            return None
    support = neighbor.get("support") or {}
    return {"candidate_id":_candidate_id(neighbor),"source":neighbor["source"],
            "projected_xy":np.round(points,2).tolist(),"shift":round(shift,2),
            "cross_track":round(offset,2),"angle_difference":round(angle,2),
            "optical_support":bool(support.get("coverage",0.) >= .42 and
                                   support.get("positive_fraction",0.) >= .51)}


def _candidate_id(candidate):
    if candidate["source"] == "existing":
        return f"orig-{candidate['candidate_index']}"
    signature = json.dumps(candidate["track_normalized"], separators=(",", ":"))
    return "weak-" + sha256(signature.encode()).hexdigest()[:10]


def _compatible_speeds(links):
    speeds = [item["shift"] / item["frame_offset"] for item in links]
    if not speeds:
        return []
    return max(([link for speed, link in zip(speeds, links)
                 if anchor * speed > 0. and .55 <= abs(speed / anchor) <= 1.82]
                for anchor in speeds),
               key=lambda matching: (len(matching), sum(link["optical_support"] for link in matching)))


def _axis(candidate, size):
    points = _project(candidate["track_normalized"], np.eye(3), size)
    delta = points[1] - points[0]
    length = float(np.linalg.norm(delta))
    unit = delta / max(1e-5,length)
    return points, points.mean(axis=0), unit, np.asarray((-unit[1], unit[0])), length


def associate_flight_tracks(rows):
    """Recover motion links without changing any classification or candidate score."""
    from photo_temporal_review import _number

    by_path = {row["path"]:row for row in rows}
    output = []
    for row in rows:
        if not row["candidates"]:
            continue
        size = row["analysis_size"]
        links = _neighborhood(row, by_path)
        candidates = row["candidates"]
        raw_sort = sorted((item for item in candidates if item.get("original_score") is not None),
                          key=lambda item: (-item["original_score"], item.get("candidate_index",0)))
        original_positions = {_candidate_id(item):index for index,item in enumerate(raw_sort,1)}
        details = []
        for rank,item in enumerate(candidates,1):
            _, mid, axial, normal, length = _axis(item,size)
            raw_motion = item.get("continuous_motion")
            expected = (raw_motion["after_shift"]-raw_motion["before_shift"])/2 if raw_motion else None
            matches = []
            for step,path,matrix,quality in links if length >= 8. else ():
                other = by_path.get(path,{})
                possible = []
                for track in other.get("candidates",()):
                    points = _project(track["track_normalized"],matrix,other["analysis_size"])
                    match = _candidate_match(row,track,points,mid,axial,normal,length,step,expected)
                    if match is not None:
                        possible.append(match)
                number = _number(Path(path))
                common = {"path":path,"frame_offset":step,"original_frame_number":number[1] if number else None,
                          "alignment_quality":round(quality,4),"matrix":np.round(matrix[:2],5).tolist()}
                if raw_motion and abs(step) == 1:
                    key = "before" if step < 0 else "after"
                    shift = raw_motion[key + "_shift"]
                    confidence = raw_motion[key + "_coverage"]
                    matches.append({**common,"method":"aligned_optical_strip","shift":shift,
                                    "strip_coverage":confidence,"optical_support":True})
                elif possible:
                    match = min(possible, key=lambda found: (
                        not found["optical_support"], abs(found["cross_track"]) + found["angle_difference"],
                        abs(found["shift"]-expected*step) if expected is not None else 0.))
                    matches.append({**common,**match,"method":"registered_candidate_geometry"})
            chain = _compatible_speeds(matches)
            if raw_motion:
                chain = [found for found in matches if found["method"] == "aligned_optical_strip" or found in chain]
            directions = {math.copysign(1, found["frame_offset"]) for found in chain}
            bright = sum(found.get("optical_support",False) for found in chain)
            if raw_motion or len(directions) == 2 and bright >= 2:
                status = "continuous_motion"
            elif len(chain) >= 2 and bright:
                status = "consistent_one_side"
            elif matches:
                status = "possible_continuation"
            else:
                status = "insufficient_evidence"
            speed = float(np.median([found["shift"]/found["frame_offset"] for found in chain])) if chain else None
            # Image endpoint ordering has no physical meaning by itself.
            angle = math.degrees(math.atan2(axial[1],axial[0]))
            direction = None
            if status == "continuous_motion" or status == "consistent_one_side":
                direction = (angle + (180. if speed is not None and speed < 0. else 0.)) % 360.
            raw_length = np.linalg.norm(np.diff(np.asarray(item["track_xy"]),axis=0))
            identity = _candidate_id(item)
            details.append({"candidate_id":identity,"source":item["source"],"track_normalized":item["track_normalized"],
                            "candidate_index":item.get("candidate_index"),"original_score":item.get("original_score"),
                            "temporal_rank":item["temporal_rank"],"original_position_in_frame":original_positions.get(identity),
                            "temporal_position_in_frame":rank,"motion_already_used_in_temporal_rank":bool(raw_motion),
                            "axis_degrees":round(angle%180.,2),"length_original_pixels":round(float(raw_length),2),
                            "status":status,"direction_degrees":round(direction,2) if direction is not None else None,
                            "signed_displacement_pixels_per_exposure":round(speed,2) if direction is not None else None,
                            "confirmed_neighbor_links":sorted(chain,key=lambda value:value["frame_offset"]),
                            "possible_neighbor_links":sorted((value for value in matches if value not in chain),
                                                            key=lambda value:value["frame_offset"]),
                            "capture_interval":"连续曝光编号与光学配准已核对，未报告精确秒数" if links else None})
        output.append({"path":row["path"],"analysis_size":size,"source_size":row["source_size"],"candidates":details})
    return output


_LABELS = {
    "continuous_motion":"有跨帧连续移动证据",
    "consistent_one_side":"同侧多帧延续，建议复核",
    "possible_continuation":"单侧或少量线索，建议查看",
    "insufficient_evidence":"跨帧证据不足，保留人工判断",
}


def _strip(frame, center, along, normal, inverse, span, half_width, size):
    import cv2

    x = np.linspace(-span, span, 750, dtype=np.float32)
    y = np.linspace(-half_width, half_width, 53, dtype=np.float32)
    points = center + x[None,:,None] * along + y[:,None,None] * normal
    source = points @ inverse[:2,:2].T + inverse[:2,2]
    source *= (np.asarray(frame.gray.shape[::-1]) - 1) / (np.asarray(size) - 1)
    pixels = cv2.remap(frame.gray, source[:,:,0].astype(np.float32),
                       source[:,:,1].astype(np.float32), cv2.INTER_LINEAR)
    return pixels, x


def _brightness(pixels, axis, interval):
    signal = np.median(pixels[23:30],axis=0) - np.maximum(
        np.median(pixels[4:17],axis=0), np.median(pixels[36:49],axis=0))
    selected = signal[(axis>=interval[0]) & (axis<=interval[1])]
    if len(selected) < 20:
        return None
    strong = selected > max(3.5, float(np.percentile(selected,90)) * .52)
    bands = np.flatnonzero(np.diff(np.r_[False,strong,False])).reshape(-1, 2)
    bands = [pair for pair in bands if pair[1] - pair[0] >= 3]
    if len(bands) >= 2 and np.max(selected) >= 8.:
        return "沿轴有分开的亮段，可能有断续或闪烁"
    if np.mean(strong) >= .50:
        return "可见较连续的亮线"
    return None


def _write_strips(folder, row, item, cache, *, capture_times=None):
    import cv2

    from photo_temporal_review import exposure

    size = row["analysis_size"]
    _, center, along, normal, length = _axis(item,size)
    base_path = row["path"]
    links = [*item["confirmed_neighbor_links"], *item["possible_neighbor_links"]]
    span = max(100., length * .8, max((abs(value["shift"]) for value in links),default=0.) + length * .63)
    neighbors = {value["frame_offset"]:dict(value) for value in links}
    # Adjacent examined frames also help the photographer compare a nearby
    # true meteor whose own geometry has no corresponding moving track.
    for step,key in ((-1,"before"),(1,"after")):
        aligned = row.get("alignment")
        if step not in neighbors and aligned and row.get(key):
            neighbors[step] = {"path":row[key],"matrix":aligned[key+"_matrix"],"shift":None,
                               "alignment_quality":aligned[key+"_quality"]}
    neighbors[0] = {"path":base_path,"matrix":np.eye(3)[:2].tolist(),"shift":0.}
    names = sorted(neighbors)
    planes = []
    annotations = []
    capture = (lambda path:capture_times.get(str(path))) if capture_times is not None else (
        lambda path:exposure(path).captured)
    captured = capture(Path(base_path))
    for offset in names:
        linked = neighbors[offset]
        path = Path(linked["path"])
        matrix = np.eye(3)
        matrix[:2] = linked["matrix"]
        try:
            frame = cache.get(path)
        except (OSError, KeyError):
            continue
        preview,axis = _strip(frame,center,along,normal,np.linalg.inv(matrix),span,
                              max(13.,min(36., .12*length)),size)
        shift = linked["shift"]
        brightness = _brightness(preview,axis,(shift-.48*length,shift+.48*length)) if shift is not None else None
        moment = capture(path) if offset else captured
        seconds = (moment - captured).total_seconds() if moment is not None and captured is not None else None
        annotations.append({"frame_offset":offset,"path":str(path),"elapsed_seconds_from_center":seconds,
                            "brightness_shape":brightness})
        planes.append((offset, path.name, preview, shift))
    if not planes:
        return None, annotations
    levels = np.concatenate([pixels[::3,::4].ravel() for _,_,pixels,_ in planes])
    dark, white = np.percentile(levels,[31,99.6])
    white = max(white,dark+8.)
    tiles = []
    for offset, label, pixels, shift in planes:
        scaled = np.power(np.clip((pixels.astype(np.float32)-dark)/(white-dark),0.,1.),.72)
        displayed = cv2.cvtColor(np.rint(255*scaled).astype(np.uint8),cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(displayed,0,0,160,9,cv2.BORDER_CONSTANT,value=(20,24,29))
        cv2.putText(tile,f"{offset:+d}  {label}",(8,24),cv2.FONT_HERSHEY_SIMPLEX,.42,(212,228,237),1,cv2.LINE_AA)
        if shift is not None:
            left,right = (round((value+span)*749./(2*span))+160 for value in
                          (max(-span,shift-length/2),min(span,shift+length/2)))
            cv2.line(tile,(left,46),(right,46),(177,216,249),1,cv2.LINE_AA)
            if offset == 0 and item["direction_degrees"] is not None:
                start,end = (left,right) if item["signed_displacement_pixels_per_exposure"] > 0 else (right,left)
                cv2.arrowedLine(tile,(start,7),(end,7),(83,199,255),1,cv2.LINE_AA,tipLength=.15)
        tiles.append(tile)
    output = sha256((base_path+item["candidate_id"]).encode()).hexdigest()[:18]
    name = f"飞行条带-{output}.jpg"
    success,data = cv2.imencode(".jpg",np.concatenate(tiles),[cv2.IMWRITE_JPEG_QUALITY,92])
    if success:
        data.tofile(folder/name)
        return name, annotations
    return None, annotations


def write_flight_report(folder, rows, cache, limit=36, *, selected_paths=(), stopped=None,capture_times=None):
    import cv2
    import rawpy

    output = associate_flight_tracks(rows)
    by_path = {row["path"]:row for row in rows}
    chosen = set(selected_paths)
    cards = []
    written = 0
    candidates = [(frame,item) for frame in output for item in frame["candidates"]
                  if (frame["path"] in chosen if chosen else item["status"] != "insufficient_evidence")]
    # Keep a deliberately selected frame together, including its unrelated
    # tracks. Ordinarily prioritize bilateral evidence and the old review score.
    if not chosen:
        priority = tuple(_LABELS)
        candidates.sort(key=lambda found:(priority.index(found[1]["status"]),
                                           -float(found[1]["original_score"] or 0.)))
    for frame,item in candidates[:limit]:
        if stopped is not None and stopped():
            break
        original = by_path[frame["path"]]
        try:
            name,annotations = _write_strips(folder,original,item,cache,capture_times=capture_times)
        except (OSError,ValueError,RuntimeError,rawpy.LibRawError,cv2.error):
            name,annotations = None,[]
        item["brightness_observations"] = annotations
        thumb = (f'<a href="{name}"><img src="{name}" loading="lazy" alt="沿轨对齐观察条带"></a>'
                 if name else "")
        direction = (f"多帧位移方向 {item['direction_degrees']:g}°（右为 0°，顺时针）"
                     if item["direction_degrees"] is not None else "方向未确认")
        original_score = "无原筛片候选" if item["original_score"] is None else (
            f"原分 {item['original_score']:g} · 同帧第 {item['original_position_in_frame']} 条")
        motion_note = ("既有时序分已纳入前后光学移动证据" if item["motion_already_used_in_temporal_rank"]
                       else "补充证据仅供查看")
        relative_time = {entry["frame_offset"]:entry["elapsed_seconds_from_center"] for entry in annotations}
        link_text = []
        for link in item["confirmed_neighbor_links"]:
            start_gap = relative_time.get(link["frame_offset"])
            gap = f"，曝光起始相隔 {abs(start_gap):g} 秒" if start_gap else ""
            link_text.append(f"{escape(Path(link['path']).name)}（{link['frame_offset']:+d} 帧），"
                             f"轴向位移 {link['shift']:+g} 像素，配准 {link['alignment_quality']:.2f}{gap}")
        signals = [f"{entry['frame_offset']:+d} 帧 {escape(entry['brightness_shape'])}"
                   for entry in annotations if entry["brightness_shape"]]
        if link_text or signals:
            details = "<p>" + "<br>".join(link_text+signals) + "</p>"
        else:
            details = ""
        cards.append(f"<article><h2>{escape(Path(frame['path']).name)} · {item['candidate_id']}</h2>"
                     f"<strong>{_LABELS[item['status']]}</strong><p>{original_score} · 时序分 {item['temporal_rank']:.1f}"
                     f" · 同帧第 {item['temporal_position_in_frame']} 条 · {motion_note}</p>"
                     f"<p>轨迹轴 {item['axis_degrees']:g}° · 原片长 {item['length_original_pixels']:g} 像素 · {direction}</p>"
                     + thumb + details + "</article>")
        written += bool(name)
    json_path = folder/"flight_track_review.json"
    json_path.write_text(json.dumps({"format":"meteor-photo-flight-review-v1","results":output},
                                   ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    html = folder/"飞行轨迹复核.html"
    html.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>飞行轨迹复核</title>
<style>body{{background:#141b21;color:#eaf0f4;font:16px sans-serif;max-width:1020px;margin:auto;padding:22px}}
h1,h2{{font-weight:570}}article{{padding:12px 0;border-top:1px solid #4b5965}}img{{width:100%;height:auto}}
p{{color:#cbd4db;line-height:1.45}}a{{color:#addef8}}</style>
<h1>飞行轨迹复核</h1><p>按候选查看相邻曝光。前后最多各三张，逐步对齐星场；同图中的其他轨迹分别判断。
移动线索可能来自飞机、卫星或其他目标。箭头依据已配准画面间的位移。亮段变化来自灰度，类型待人工核对。</p>
<p>轨迹本体上方的箭头和下方的引导线用于定位。位移以星点配准后的图像像素表示，正负号沿各自候选轴。
曝光起始间隔取自相机记录，可用于解释连拍次序。
<a href="flight_track_review.json">逐条证据 JSON</a> · 已生成 {written} 组条带</p>
<main>{''.join(cards) or '<p>当前没有可展示的飞行线提示。</p>'}</main></html>""",encoding="utf-8")
    return {"gallery":str(html),"result_path":str(json_path),"illustrated_tracks":written}
