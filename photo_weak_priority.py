"""Optional foreground-aware ordering over a completed weak-photo result."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def _anchor_rows(rows):
    groups = []
    for row in rows:
        path = row["path"]
        previous = groups[-1][-1] if groups else None
        alignment = previous.get("alignment") if previous else None
        stable = bool(alignment and previous.get("after") == path
                      and previous["analysis_size"] == row["analysis_size"]
                      and Path(previous["path"]).parent == Path(path).parent
                      and alignment["after_quality"] >= .25
                      and np.linalg.norm(np.asarray(alignment["after_matrix"])[:,2]) <= 6.)
        if stable and len(groups[-1]) < 24:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def _load_sky(cache,path):
    from pretrained_detection import detection_sky_mask, skyseg_last_call_status

    try:
        gray = cache.get(Path(path)).gray
        ratio = min(1.,1400./max(gray.shape))
        small = cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA) if ratio < 1. else gray
        photo = cv2.cvtColor(small,cv2.COLOR_GRAY2RGB)
        mask = detection_sky_mask(photo)
    except (ValueError,OSError,RuntimeError,cv2.error):
        return None,None
    current = skyseg_last_call_status() or {}
    return mask, {key:current.get(key) for key in ("actual","result_source")}


def _mask_overlap(line, mask):
    shape = np.asarray(mask.shape[::-1]) - 1
    points = np.rint(np.asarray(line) * shape).astype(int)
    samples = np.rint(np.linspace(*points,21)).astype(int)
    samples = np.clip(samples,0,shape)
    return float(np.mean(mask[samples[:,1],samples[:,0]]>0))


def _repeat_counts(by_camera):
    from scipy.spatial import cKDTree

    result = {}
    for tracks in by_camera.values():
        endpoints = np.asarray([data[2] for data in tracks],dtype=np.float64)
        shifts = endpoints[:,1]-endpoints[:,0]
        lengths = np.linalg.norm(shifts,axis=1).clip(.1)
        units = shifts/lengths[:,None]
        normals = np.stack((-units[:,1],units[:,0]),axis=1)
        centers = endpoints.mean(axis=1)
        tree = cKDTree(centers)
        frames = np.asarray([data[0] for data in tracks])
        for i,near in enumerate(tree.query_ball_point(centers,np.clip(.42*lengths,13.,55.))):
            nearby = np.asarray(near,dtype=int)
            nearby = nearby[np.abs(frames[nearby]-frames[i])>=3]
            if not len(nearby):
                continue
            movement = centers[nearby]-centers[i]
            ratio = lengths[nearby]/lengths[i]
            possible = ((np.abs(units[nearby] @ units[i]) >= .9877)
                        & (ratio >= .45) & (ratio <= 2.22)
                        & (np.abs(movement @ normals[i]) <= np.clip(.060*lengths[i],3.,13.))
                        & (np.abs(movement @ units[i]) <= .40*np.maximum(lengths[nearby],lengths[i])))
            unique = np.unique(frames[nearby[possible]])
            count = len(unique) if len(unique)>=4 and int(np.ptp(unique))>=12 else 0
            if count:
                result[tracks[i][1]] = count
    return result


def weak_priority(rows, *, sky_loader, stopped=None):
    """Keep the frozen score and rank separately by scene evidence."""
    tracks = defaultdict(list)
    indexed = {}
    sources = []
    for i,row in enumerate(rows):
        path = row["path"]
        file = Path(path)
        for rank,item in enumerate((item for item in row["candidates"] if item["source"]=="independent_residual"),1):
            key = (path,rank)
            shape = np.asarray(row["analysis_size"])-1
            line = np.asarray(item["track_normalized"]) * shape
            tracks[(str(file.parent),file.suffix.casefold(),tuple(row["analysis_size"]))].append((i,key,line))
            indexed[key] = {"path":path,"photo_rank":rank,"temporal_rank":item["temporal_rank"],
                            "track_normalized":item["track_normalized"],"sky_region":"unrestricted"}
    repeated = _repeat_counts(tracks)
    for group in _anchor_rows(rows):
        if stopped is not None and stopped():
            break
        candidates = [row for row in group if (row["path"],1) in indexed]
        if not candidates:
            continue
        anchor = candidates[len(candidates)//2]["path"]
        mask, backend = sky_loader(anchor)
        if mask is not None and np.any(mask):
            # Leave a buffer around the skyline to keep line segments close
            # to tree edges or moving slightly between exposures in review.
            radius = max(2,round(.015*min(mask.shape)))
            outer = cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
            radius = max(2,round(.033*min(mask.shape)))
            inner = cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
            for other in candidates:
                rank = 1
                while (key:=(other["path"],rank)) in indexed:
                    item = indexed[key]
                    core = _mask_overlap(item["track_normalized"],inner)
                    margin = _mask_overlap(item["track_normalized"],outer)
                    item["sky_region"] = ("background" if margin < .15 else
                                          ("sky_core" if core >= .72 else "sky_boundary"))
                    item["mask_reference"] = anchor
                    rank += 1
        sources.append({"anchor":anchor,"covered_photos":len(candidates),"usable_mask":mask is not None and bool(np.any(mask)),
                        "backend":backend})
    for identity,item in indexed.items():
        count = repeated.get(identity,0)
        item["recurring_other_exposures"] = count
        item["priority_tier"] = (3 if item["sky_region"]=="background" else
                                 (2 if count else int(item["sky_region"]=="sky_boundary")))
    return {"format":"meteor-photo-weak-priority-v1","policy":"skyseg-plus-fixed-scene-review-order",
            "coverage":sources,"candidates":list(indexed.values())}


def write_weak_priority(folder,rows,cache,*,stopped=None):
    output = weak_priority(rows,sky_loader=lambda path:_load_sky(cache,path),stopped=stopped)
    path = folder/"weak_review_priorities.json"
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return output
