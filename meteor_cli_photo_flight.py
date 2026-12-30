"""Add a flight-trajectory report beside an existing temporal review."""
from __future__ import annotations

import json
from pathlib import Path


def _prepare_report(payload):
    from output_paths import new_output_dir,validate_output_parent
    from photo_temporal_review import FrameCache

    source = Path(payload["temporal_result"]).expanduser().resolve(strict=True)
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if data.get("format") != "meteor-photo-temporal-review-v1":
        raise ValueError("选择照片时序复核生成的 temporal_review.json")
    rows = data["results"]
    paths = [Path(row["path"]) for row in rows]
    folder = new_output_dir(payload["output_dir"],[source,*paths],"照片飞行轨迹复核")
    setting = payload.get("cache_dir")
    directory = validate_output_parent(setting,paths) if setting else None
    cache = FrameCache(directory,native=payload.get("detail")=="native")
    selected = payload.get("selected_paths",[])
    requested = {str(path) for path in paths if str(path) in selected or path.name in selected}
    if selected and not requested:
        raise ValueError("指定原片不在时序复核清单")
    return folder,rows,cache,payload.get("preview_limit",36),requested


def review_flight(payload):
    from photo_flight_review import write_flight_report

    folder,rows,cache,limit,requested = _prepare_report(payload)
    return write_flight_report(folder,rows,cache,limit,selected_paths=requested)


def review_shape(payload):
    from photo_flight_review import associate_flight_tracks
    from photo_meteor_shape import write_shape_report

    folder,rows,cache,limit,requested = _prepare_report(payload)
    return write_shape_report(folder,rows,cache,limit,selected_paths=requested,flight_rows=associate_flight_tracks(rows))


def review_weak_priority(payload):
    from photo_weak_index import write_weak_index
    from photo_weak_priority import write_weak_priority

    folder,rows,cache,_,_ = _prepare_report(payload)
    priorities = write_weak_priority(folder,rows,cache)
    gallery = write_weak_index(folder,rows,cache,priorities=priorities)
    return {"gallery":str(gallery),"result_path":str(folder/"weak_review_priorities.json"),
            "ranked_candidates":len(priorities["candidates"])}


def add_track_reports(result,cache_location,detail="balanced",stopped=None):
    if not result.get("gallery") or result.get("cancelled"):
        return result
    from photo_flight_review import write_flight_report
    from photo_meteor_shape import write_shape_report
    from photo_temporal_review import FrameCache
    from photo_weak_index import write_weak_index
    from photo_weak_priority import write_weak_priority

    source = Path(result["result_path"])
    rows = json.loads(source.read_text(encoding="utf-8"))["results"]
    cache = FrameCache(Path(cache_location),native=detail=="native")
    flight = write_flight_report(source.parent,rows,cache,36,stopped=stopped)
    if stopped is not None and stopped():
        return result
    paths = json.loads(Path(flight["result_path"]).read_text(encoding="utf-8"))["results"]
    shape = write_shape_report(source.parent,rows,cache,36,flight_rows=paths,stopped=stopped)
    if stopped is not None and stopped():
        return result
    priorities = write_weak_priority(source.parent,rows,cache,stopped=stopped)
    discovery_index = write_weak_index(source.parent,rows,cache,stopped=stopped,discovery=True)
    existing_index = write_weak_index(source.parent,rows,cache,stopped=stopped,existing=True)
    weak_index = write_weak_index(source.parent,rows,cache,stopped=stopped,priorities=priorities)
    if stopped is not None and stopped():
        return result
    for gallery in (result.get("gallery"),result.get("weak_gallery")):
        if gallery:
            path = Path(gallery)
            html = path.read_text(encoding="utf-8")
            tabs = (' · <a href="弱迹按分数查看.html">弱迹按分数查看</a>'
                    ' · <a href="仅已有候选排序.html">仅已有候选排序</a>'
                    ' · <a href="弱迹发现全量.html">去重前全部发现</a>'
                    ' · <a href="飞行轨迹复核.html">飞行轨迹复核</a>'
                    ' · <a href="流星轨迹形态.html">流星轨迹形态与辅助分</a>')
            path.write_text(html.replace("</nav>",tabs+"</nav>",1),encoding="utf-8")
    return {**result,"flight_review":flight,"track_shape":shape,"weak_index":str(weak_index),
            "existing_index":str(existing_index),"discovery_index":str(discovery_index)}


_PATH = {"type":"string","minLength":1}
_SCHEMA = {"type":"object","properties":{
        "temporal_result":_PATH,"output_dir":_PATH,"cache_dir":_PATH,
        "selected_paths":{"type":"array","items":_PATH},
        "detail":{"type":"string","enum":["balanced","native"]},
        "preview_limit":{"type":"integer","minimum":0,"maximum":180}},
        "required":["temporal_result","output_dir"],"additionalProperties":False}
COMMANDS = {"photo.flight-review":{
    "summary":"从照片时序结果生成飞行轨迹的逐条证据和对齐条带",
    "schema":_SCHEMA,"run":review_flight},"photo.track-shape":{
    "summary":"从照片时序结果生成逐条流星轨迹形态及可选辅助分排序",
    "schema":_SCHEMA,"run":review_shape},"photo.weak-priority":{
    "summary":"对已经冻结的独立弱迹按天空与跨曝光重复线做复核排序",
    "schema":_SCHEMA,"run":review_weak_priority}}
