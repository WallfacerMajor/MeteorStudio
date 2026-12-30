"""Shared headless command for the optional photo timeline review."""
from __future__ import annotations

from collections import Counter
from hashlib import file_digest, sha256
from html import escape
import json
import os
from pathlib import Path
from time import perf_counter


def _path(value) -> Path:
    return Path(value).expanduser().resolve(strict=True)


def _read_archive(path):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("筛选结果没有照片候选清单")
    output = {}
    for row in data["results"]:
        source = Path(row["path"]).expanduser().resolve()
        if source in output:
            raise ValueError("筛选结果存在重复原片路径")
        output[source] = row
    return output


def _needed_paths(paths, centers):
    from photo_temporal_review import _number

    keys = set()
    for path in centers:
        number = _number(path)
        if number is None:
            continue
        prefix, value, digits = number
        vicinity = {value-1, value, value+1}
        if value == 10**digits-1:
            vicinity.update((0,1))
        if value in (0,1):
            vicinity.add(10**digits-1)
        keys.update((path.parent, path.suffix.casefold(), prefix, item, digits) for item in vicinity)
    return [path for path in paths if path in centers or
            (_number(path) is not None and (path.parent, path.suffix.casefold(), *_number(path)) in keys)]


def _export_previews(folder, rows, cache, limit, *, name="前中后复核.html", lead="照片时序复核"):
    import cv2
    import numpy as np

    def priority(row):
        scores = [item["temporal_rank"] or 0 for item in row["candidates"]]
        extra = any(item["source"] == "independent_residual" for item in row["candidates"])
        return (extra, max(scores, default=0))

    from photo_temporal_review import _residuals, _warp

    examples = sorted((row for row in rows if row["candidates"] and row.get("alignment")),
                      key=priority, reverse=True)
    if limit > 0:
        examples = examples[:limit]
    cards = []
    for index, row in enumerate(examples):
        thumb_paths = []
        images = {field:cache.get(Path(row[field])).gray for field in ("before","path","after")}
        pair = row["alignment"]
        center = images["path"]
        registered = [_warp(images[key],np.asarray(pair[key+"_matrix"],dtype=np.float32),center.shape)
                      for key in ("before","after")]
        contrast, _, _ = _residuals(registered[0],center,registered[1])
        white = max(2., float(np.percentile(contrast[::6,::6],99.6)))
        images["difference"] = np.rint(255*np.power(np.clip(contrast/white,0,1),.65)).astype(np.uint8)
        for label, field in (("前一张","before"),("当前原片","path"),("后一张","after"),("对齐差分","difference")):
            pixels = images[field]
            if field in ("before","after"):
                key=sha256(row[field].encode("utf-8")).hexdigest()[:18]
                output=f"frame-{key}.jpg"
            else:
                output=f"{name.removesuffix('.html')}-{index:04d}-{field}.jpg"
            if not (folder/output).is_file():
                width = min(1000,pixels.shape[1])
                height = max(1, round(pixels.shape[0] * width / pixels.shape[1]))
                miniature = cv2.resize(pixels,(width,height),interpolation=cv2.INTER_AREA)
                display = cv2.cvtColor(miniature,cv2.COLOR_GRAY2BGR)
                if field in ("path","difference"):
                    for i,candidate in enumerate(row["candidates"][:12],1):
                        points=np.asarray(candidate["track_normalized"])*(width-1,height-1)
                        u=points[1]-points[0]
                        length=float(np.linalg.norm(u))
                        if length<.5:
                            continue
                        n=np.asarray((-u[1],u[0]))/length
                        a,b=np.rint(points+n*4.).astype(int)
                        color=(55,212,255) if candidate["source"]=="independent_residual" else (210,213,112)
                        cv2.line(display,a,b,color,1,cv2.LINE_AA)
                        caption=tuple(np.rint((a+b)*.5+n*7.).astype(int))
                        cv2.putText(display,str(i),caption,cv2.FONT_HERSHEY_SIMPLEX,.34,color,1,cv2.LINE_AA)
                written, blob=cv2.imencode(".jpg",display,[cv2.IMWRITE_JPEG_QUALITY,87])
                if not written:
                    continue
                blob.tofile(folder/output)
            thumb_paths.append(f'<figure><a href="{output}"><img src="{output}" alt="{label}" '
                               f'loading="lazy"></a><figcaption>{label}</figcaption></figure>')
        photo_name = escape(Path(row["path"]).name)
        path_text = escape(row["path"])
        counts = Counter(item["source"] for item in row["candidates"])
        table = []
        for candidate in row["candidates"][:12]:
            source = "独立弱迹" if candidate["source"] == "independent_residual" else "原筛片"
            old = candidate.get("original_score")
            ranked = candidate.get("temporal_rank")
            motion = (" · 前后连续" if candidate.get("continuous_motion") else
                      " · 三帧同位置" if candidate.get("persistent_aligned_optics") else "")
            table.append(f"<li>{source} · {ranked:.1f} 分{motion}"
                         + (f" · 原分 {old:g}" if old is not None else "") + "</li>")
        cards.append(f'<article><h2>{photo_name}</h2><div class="frames">{"".join(thumb_paths)}</div>'
                     f'<p>原筛片 {counts["existing"]} · 独立弱迹 {counts["independent_residual"]}</p>'
                     f'<ol>{"".join(table)}</ol><details><summary>原片路径</summary>'
                     f'<p>{path_text}</p></details></article>')
    html = folder/name
    html.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>{lead}</title>
    <style>body{{background:#141b21;color:#edf1f5;font:16px sans-serif;max-width:1400px;padding:20px;margin:auto}}
    article{{border-top:1px solid #46545c;margin:14px 0}}.frames{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}}
    figure{{margin:0}}img{{width:100%}}figcaption{{color:#c5cbd3}}a{{color:#aed9ff}}summary{{cursor:pointer}}
    @media(max-width:700px){{.frames{{display:block}}}}</style>
    <h1>{lead}</h1><p>已处理 {len(rows)} 张，显示 {len(examples)} 组优先复核。黄色是独立弱迹，浅蓝是原筛片轨迹。点击可放大。</p>
    <nav><a href="前中后复核.html">全部候选示例</a> · <a href="独立弱迹.html">独立弱迹示例</a></nav>
    <main>{"".join(cards) or "<p>当前没有可并列显示的三帧候选。JSON 保留了所有原记录及处理状态。</p>"}</main></html>""",
                    encoding="utf-8")
    return html


def _checkpoint(payload, inputs, result_path, model_digest, archive_snapshot):
    setting = payload.get("checkpoint_dir")
    if not setting:
        return None
    from output_paths import validate_output_parent

    parent=validate_output_parent(setting, inputs)
    identity=sha256()
    for source in sorted(inputs):
        value=source.stat()
        identity.update(str((source,value.st_size,value.st_mtime_ns)).encode("utf-8"))
    for source in (result_path, Path(__file__), Path(__file__).with_name("photo_temporal_review.py"),
                   Path(__file__).with_name("photo_temporal_model.py") if model_digest else None):
        if source is not None:
            with source.open("rb") as stream:
                identity.update(file_digest(stream,"sha256").digest())
    if archive_snapshot is not None:
        identity.update(json.dumps(archive_snapshot,ensure_ascii=False,sort_keys=True).encode("utf-8"))
    identity.update(str((model_digest,payload.get("detail","balanced"),
                         payload.get("discover_weak",True),payload.get("use_gpu",True))).encode())
    destination=parent/identity.hexdigest()
    destination.mkdir(parents=True,exist_ok=True)
    return destination


def _read_completed(checkpoint, path):
    if checkpoint is None:
        return None,None
    key=sha256(str(path).encode("utf-8")).hexdigest()
    item=checkpoint/f"{key}.json"
    try:
        row=json.loads(item.read_text(encoding="utf-8"))
        if row.get("path")==str(path) and "candidates" in row:
            return item,row
    except (OSError,ValueError,TypeError):
        pass
    return item,None


def _save_completed(path,row):
    if path is None:
        return
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="w",dir=path.parent,encoding="utf-8",suffix=".tmp",delete=False) as handle:
        temporary=Path(handle.name)
        json.dump(row,handle,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    try:
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def review(payload: dict, *, on_photo=None, stopped=None, archive_snapshot=None) -> dict:
    import cv2
    import rawpy

    from meteor_screening_core import screening_sources_from_paths, discover_screening_sources
    from output_paths import new_output_dir, validate_output_parent
    from photo_temporal_review import Frame, FrameCache, review_center, sequence_neighbors

    began = perf_counter()
    result_path = _path(payload["result_path"]) if payload.get("result_path") else None
    archive = (_read_archive(result_path) if archive_snapshot is None else
               {Path(row["path"]).expanduser().resolve():row for row in archive_snapshot})
    model_path = _path(payload["model_path"]) if payload.get("model_path") else None
    requested = payload.get("paths")
    source_dir = payload.get("source_dir")
    if requested and source_dir:
        raise ValueError("请选择原片路径或一个连续目录")
    if requested:
        sources = screening_sources_from_paths([_path(value) for value in requested])
    elif source_dir:
        sources = discover_screening_sources(_path(source_dir))
    elif archive:
        sources = screening_sources_from_paths(archive)
    else:
        raise ValueError("请选择连续原片、照片目录或已有筛选结果")
    originals = [item.path.resolve() for item in sources]
    centers = [_path(path) for path in payload.get("center_paths",())] or originals
    if not centers or len(set(centers)) != len(centers) or not set(centers).issubset(originals):
        raise ValueError("待复核原片为空、重复或不在选定的连续组")
    relevant = _needed_paths(originals, set(centers)) if payload.get("center_paths") else originals
    inputs = [*relevant, *(path for path in (result_path,model_path) if path is not None)]
    folder = new_output_dir(payload["output_dir"], inputs, "照片时序复核")
    cache_location = payload.get("cache_dir")
    persistent = validate_output_parent(cache_location, inputs) if cache_location else None
    cache = FrameCache(persistent, native=payload.get("detail","balanced")=="native")
    model = None
    digest = None
    if model_path is not None:
        from photo_temporal_model import PhotoTemporalModel

        gpu = payload.get("use_gpu", True)
        if gpu:
            from inference_runtime import enable_local_directml
            enable_local_directml()
        model = PhotoTemporalModel(model_path, gpu=gpu)
        with model_path.open("rb") as stream:
            digest = file_digest(stream,"sha256").hexdigest()

    checkpoint = _checkpoint(payload,inputs,result_path,digest,archive_snapshot)
    sequences = sequence_neighbors(relevant, stopped=stopped)
    rows = []
    errors = []
    cancelled = False
    positions = {item.path.resolve(): i for i,item in enumerate(sources)}
    # Emit original order in the report, but walk the actual exposure sequence
    # and reuse the three-frame rolling cache while processing.
    groups = {}
    for path in centers:
        groups.setdefault(path.parent,[]).append(path)
    for group in groups.values():
        group.sort(key=lambda x: (
            archive.get(x,{}).get("sequence_index")
            if isinstance(archive.get(x,{}).get("sequence_index"),int) else positions[x]))
    processing = [path for group in groups.values() for path in group]
    from photo_temporal_review import _number
    if not archive and not payload.get("center_paths"):
        for part in groups.values():
            part.sort(key=lambda value: (
                (_number(value)[0], _number(value)[1]) if _number(value) else (value.name,-1)))
        processing = [path for group in groups.values() for path in group]
    workers = max(1, min(8,payload.get("workers",1)))
    if workers > 1 and persistent is None:
        raise ValueError("并行复核请提供磁盘缓存目录，以便共享原片像素")
    from threading import Lock

    model_lock = Lock() if workers > 1 and model is not None else None
    started_review = perf_counter()
    monitor = Lock()
    processed = resumed = 0

    def process(path, cache):
        nonlocal resumed
        completed_path, completed = _read_completed(checkpoint,path)
        if completed is not None:
            with monitor:
                resumed += 1
            return {**completed,"resumed":True}
        neighbors = sequences.get(path)
        step = perf_counter()
        before = after = None
        current = None
        read_failed = False
        reason = neighbors.reason if neighbors else "缺少可验证的前后连拍"
        try:
            if neighbors is not None and neighbors.previous is not None:
                before = cache.get(neighbors.previous)
            current = cache.get(path)
            if neighbors is not None and neighbors.following is not None:
                after = cache.get(neighbors.following)
        except (OSError, ValueError, RuntimeError, cv2.error, rawpy.LibRawError) as error:
            with monitor:
                errors.append({"path":str(path),"reason":str(error)})
            reason = "原片或相邻原片读取失败，保留原候选"
            read_failed = True
        if current is None:
            import numpy as np

            existing = archive.get(path,{})
            width = max(2, int(existing.get("analysis_width") or 2))
            height = max(2, int(existing.get("analysis_height") or 2))
            current = Frame(path,np.empty((height,width),dtype="uint8"),width,height)
            before = after = None
        raw = archive.get(path)
        row = review_center(current,before,after,raw,model,
                            discover=payload.get("discover_weak",True), missing_reason=reason,
                            model_lock=model_lock)
        row["elapsed_seconds"] = round(perf_counter()-step,4)
        if not read_failed:
            _save_completed(completed_path,row)
        return row

    def review_chunk(paths, worker_cache):
        nonlocal processed
        batch = []
        for path in paths:
            if stopped is not None and stopped():
                break
            row = process(path,worker_cache)
            batch.append(row)
            if on_photo is not None:
                with monitor:
                    processed += 1
                    on_photo(processed,len(centers),row)
        return batch

    if workers == 1:
        rows = review_chunk(processing,cache)
    else:
        from concurrent.futures import ThreadPoolExecutor

        # Prefer source-contiguous chunks so one worker reuses its local
        # before/center/after views. Each cache is bounded to three frames.
        import math

        chunk_size = min(24, max(3, math.ceil(len(processing)/workers)))
        chunks = [group[index:index+chunk_size] for group in groups.values()
                  for index in range(0,len(group),chunk_size)]
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="temporal-photo") as pool:
            def run_chunk(chunk):
                return review_chunk(chunk,FrameCache(persistent,native=payload.get("detail","balanced")=="native"))
            rows = [row for batch in pool.map(run_chunk,chunks) for row in batch]
    cancelled = bool(stopped is not None and stopped() and len(rows) < len(processing))
    result = folder/"temporal_review.json"
    counts = {"photos":len(rows),"reviewed":sum(row["status"]=="reviewed" for row in rows),
              "existing":sum(item["source"]=="existing" for row in rows for item in row["candidates"]),
              "independent":sum(item["source"]=="independent_residual" for row in rows for item in row["candidates"]),
              "motion":sum(bool(item["continuous_motion"]) for row in rows for item in row["candidates"]),
              "persistent":sum(bool(item["persistent_aligned_optics"]) for row in rows for item in row["candidates"])}
    document = {"format":"meteor-photo-temporal-review-v1","original_results":str(result_path) if result_path else None,
                "use_existing_project_candidates":archive_snapshot is not None,
                "model_sha256":digest,"model_backend":getattr(model,"provider",None),
                "counts":counts,"results":rows,"errors":errors,"cancelled":cancelled,
                "scan_seconds":round(perf_counter()-started_review,4),
                "checkpoint_dir":str(checkpoint) if checkpoint else None,"resumed_photos":resumed}
    result.write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    cache_index = None
    if persistent is not None:
        cached = []
        for source in relevant:
            try:
                pixels = cache.cached_path(source)
            except OSError:
                continue
            if pixels is not None and pixels.is_file():
                cached.append({"path":str(source),"cache_file":pixels.name})
        if cached:
            cache_index = folder/"本地照片缓存索引.json"
            cache_index.write_text(json.dumps({"format":"meteor-photo-local-cache-index-v1",
                                               "cache_dir":str(persistent),"frames":cached},
                                              ensure_ascii=False,separators=(",", ":")),encoding="utf-8")
    gallery = weak_gallery = None
    if not cancelled and payload.get("preview_limit",36):
        gallery = _export_previews(folder,rows,cache,payload.get("preview_limit",36))
        weak_rows = [{**row,"candidates":[item for item in row["candidates"]
                                         if item["source"]=="independent_residual"]} for row in rows]
        weak_limit=payload.get("preview_limit",36)
        weak_gallery = _export_previews(folder,weak_rows,cache,min(weak_limit,24),
                                        name="独立弱迹.html",lead="独立弱迹复核")
    return {"result_path":str(result),"gallery":str(gallery) if gallery else None,
            "cache_index":str(cache_index) if cache_index else None,
            "weak_gallery":str(weak_gallery) if weak_gallery else None,
            "counts":counts,"model_backend":document["model_backend"],
            "elapsed_seconds":round(perf_counter()-began,3),"cancelled":cancelled,"resumed_photos":resumed}


_PATH={"type":"string","minLength":1}
COMMANDS={"photo.temporal-review":{
    "summary":"使用真实连续原片发现弱迹并复核写真轨迹",
    "schema":{"type":"object","properties":{
        "source_dir":_PATH,"paths":{"type":"array","items":_PATH,"minItems":1},
        "center_paths":{"type":"array","items":_PATH,"minItems":1},
        "result_path":_PATH,"model_path":_PATH,"cache_dir":_PATH,"checkpoint_dir":_PATH,"output_dir":_PATH,
        "use_gpu":{"type":"boolean"},"discover_weak":{"type":"boolean"},
        "detail":{"type":"string","enum":["balanced","native"]},
        "workers":{"type":"integer","minimum":1,"maximum":8},
        "preview_limit":{"type":"integer","minimum":-1,"maximum":180}},
        "required":["output_dir"],"additionalProperties":False},
    "run":review}}
