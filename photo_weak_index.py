"""Whole-sequence weak-candidate browser for a completed temporal review."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


_SCRIPT = """
const candidates = JSON.parse(document.getElementById('candidate-data').textContent);
const status = document.getElementById('count');
const list = document.getElementById('candidates');
const query = document.getElementById('query');
const maxPerPhoto = document.getElementById('per-photo');
const maxGlobal = document.getElementById('limit');
const customLimit = document.getElementById('custom-limit');
const viewMode = document.getElementById('weak-view');
const original = document.getElementById('preview');
const closeView = document.getElementById('crop');
const selectedTitle = document.getElementById('selection');
const imageLink = document.getElementById('picture-link');
let current = null;

function marker(canvas, first, second) {
  const ctx = canvas.getContext('2d');
  const dx = second[0] - first[0];
  const dy = second[1] - first[1];
  const length = Math.hypot(dx, dy) || 1;
  const normalX = -dy / length * 8;
  const normalY = dx / length * 8;
  ctx.beginPath();
  ctx.moveTo(first[0]+normalX, first[1]+normalY);
  ctx.lineTo(second[0]+normalX, second[1]+normalY);
  ctx.strokeStyle = '#ffd278';
  ctx.lineWidth = 2;
  ctx.stroke();
}

function showCandidate(item) {
  current = item;
  selectedTitle.textContent = item.name + ' · 本图第 ' + item.photoRank + ' 条 · ' +
    (item.discovery ? '发现强度 ' : '时序分 ') + item.score.toFixed(1);
  if (item.original != null) selectedTitle.textContent += ' · 原分 ' + item.original.toFixed(1);
  if (item.oldIndex != null) selectedTitle.textContent += ' · 原候选索引 ' + item.oldIndex;
  if (item.oldMatches?.length) selectedTitle.textContent += ' · 近似旧候选索引 ' + item.oldMatches.join('、');
  if (!item.preview) {
    imageLink.removeAttribute('href');
    original.hidden = true;
    closeView.hidden = true;
    selectedTitle.textContent += ' · 原片预览读取失败';
    return;
  }
  imageLink.href = item.preview;
  const img = new Image();
  img.onload = () => {
    if (current !== item) return;
    original.hidden = false;
    closeView.hidden = false;
    original.width = img.naturalWidth;
    original.height = img.naturalHeight;
    const points = item.line.map(p => [p[0] * (original.width-1), p[1] * (original.height-1)]);
    original.getContext('2d').drawImage(img,0,0);
    marker(original,...points);
    const xs = points.map(p => p[0]);
    const ys = points.map(p => p[1]);
    const pad = Math.max(22, Math.hypot(xs[0]-xs[1],ys[0]-ys[1])*.50);
    const left = Math.max(0, Math.min(...xs)-pad);
    const top = Math.max(0, Math.min(...ys)-pad);
    const w = Math.min(original.width, Math.max(...xs)+pad)-left;
    const h = Math.min(original.height, Math.max(...ys)+pad)-top;
    if (w < 1 || h < 1) { closeView.hidden = true; return; }
    const scale = Math.min(3.0, 650/w, 450/h);
    closeView.width = Math.round(w*scale);
    closeView.height = Math.round(h*scale);
    const view = closeView.getContext('2d');
    view.drawImage(img,left,top,w,h,0,0,closeView.width,closeView.height);
    marker(closeView,...points.map(p => [(p[0]-left)*scale,(p[1]-top)*scale]));
  };
  img.onerror = () => {
    if (current !== item) return;
    original.hidden = true;
    closeView.hidden = true;
    selectedTitle.textContent += ' · 原片预览读取失败';
  };
  img.src = item.preview;
}

function paint() {
  const name = query.value.trim().toLowerCase();
  const per = Number(maxPerPhoto.value) || Infinity;
  const countLimit = Number(customLimit.value);
  const limit = countLimit > 0 ? Math.floor(countLimit) : (Number(maxGlobal.value) || Infinity);
  const mode = viewMode.value;
  const counts = new Map();
  const matching = candidates.filter(item => item.name.toLowerCase().includes(name) &&
    (mode !== 'sky' || item.region !== 'background') &&
    (mode !== 'matched' || item.oldMatches?.length));
  if (mode === 'archive') matching.sort((a,b) => b.original-a.original);
  else if (mode !== 'original') matching.sort((a,b) => a.tier-b.tier || b.score-a.score);
  const applicable = matching.filter(item => {
    const rank = (counts.get(item.photoKey) || 0) + 1;
    counts.set(item.photoKey,rank);
    return rank <= per;
  });
  const shown = applicable.slice(0,limit);
  status.textContent = '显示 ' + shown.length + ' / ' + applicable.length + ' 条，全组 ' + candidates.length + ' 条';
  list.replaceChildren();
  if (!shown.length) {
    current = null;
    selectedTitle.textContent = '当前筛选范围没有候选';
    original.hidden = true;
    closeView.hidden = true;
    return;
  }
  const doc = document.createDocumentFragment();
  shown.forEach((item,index) => {
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'candidate';
    let reason = item.region === 'background' ? ' · 天空外' : (item.region === 'sky_boundary' ? ' · 近天空边界' : '');
    if (item.repeats) reason += ' · 多张同位置重复';
    if (item.oldMatches?.length) reason += ' · 与旧候选近似';
    const value = mode === 'archive' ? item.original : item.score;
    row.textContent = (index+1) + '. ' + value.toFixed(1) + ' · ' + item.name + ' · 本图第 ' + item.photoRank + ' 条' + reason;
    row.onclick = () => {
      list.querySelector('[aria-current="true"]')?.removeAttribute('aria-current');
      row.setAttribute('aria-current','true');
      showCandidate(item);
    };
    doc.append(row);
  });
  list.append(doc);
  list.firstChild.click();
}

for (const control of [query,maxPerPhoto,maxGlobal,customLimit,viewMode]) control.addEventListener('input',paint);
paint();
"""


def _thumbnail(folder, path, cache):
    import cv2
    import rawpy

    token = sha256(path.encode("utf-8")).hexdigest()[:18]
    name = f"frame-{token}.jpg"
    if (folder/name).is_file():
        return name
    try:
        image = cache.get(Path(path)).gray
    except (OSError,ValueError,RuntimeError,rawpy.LibRawError,cv2.error):
        return None
    width = min(1000,image.shape[1])
    height = round(image.shape[0] * width / image.shape[1])
    pixels = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    written,blob = cv2.imencode(".jpg",pixels,[cv2.IMWRITE_JPEG_QUALITY,88])
    if written:
        blob.tofile(folder/name)
        return name
    return None


def write_weak_index(folder,rows,cache,*,stopped=None,priorities=None,existing=False,discovery=False):
    tags = {(item["path"],item["photo_rank"]):item for item in (priorities or {}).get("candidates",())}
    coverage = (priorities or {}).get("coverage",())
    masked = sum(item["covered_photos"] for item in coverage if item["usable_mask"])
    fallback = sum(item["covered_photos"] for item in coverage if not item["usable_mask"])
    candidates = []
    for row in rows:
        if stopped is not None and stopped():
            return None
        source = "existing" if existing else "independent_residual"
        tracks = (row["discovery_inventory"] if discovery else
                  [item for item in row["candidates"] if item["source"]==source])
        if not tracks:
            continue
        preview = _thumbnail(folder,row["path"],cache)
        key = sha256(row["path"].encode("utf-8")).hexdigest()[:18]
        for i,item in enumerate(tracks,1):
            tag = tags.get((row["path"],i),{})
            candidates.append({"name":Path(row["path"]).name,"photoKey":key,"preview":preview,
                               "score":item["strength"] if discovery else item["temporal_rank"],
                               "photoRank":i,"line":item["track_normalized"],"discovery":discovery,
                               "original":item.get("original_score"),"oldMatches":item.get("old_candidate_matches",()),
                               "oldIndex":item.get("candidate_index"),
                               "region":tag.get("sky_region","unrestricted"),"tier":tag.get("priority_tier",0),
                               "repeats":tag.get("recurring_other_exposures",0)})
    candidates.sort(key=lambda item:-item["score"])
    encoded = json.dumps(candidates,ensure_ascii=False,separators=(",", ":")).replace("<","\\u003c")
    related = [("前中后复核.html","前中后三帧与差分"),("独立弱迹.html","独立弱迹分图"),
               ("弱迹按分数查看.html","额外弱迹浏览"),("仅已有候选排序.html","仅已有候选排序"),
               ("弱迹发现全量.html","去重前全部发现"),
               ("weak_review_priorities.json","查看天空覆盖与排序证据")]
    filename = "弱迹发现全量.html" if discovery else ("仅已有候选排序.html" if existing else "弱迹按分数查看.html")
    links = " · ".join(f'<a href="{path}">{name}</a>' for path,name in related
                       if path!=filename and (folder/path).is_file())
    output = folder/filename
    title = "去重前全部发现" if discovery else ("仅已有候选排序" if existing else "独立弱迹排序")
    description = ("本页只查看已有筛片轨迹，包含同一张照片的多条独立轨迹。可在原筛片分和时序复核分之间切换。"
                   if existing else "候选来自整个有效画面。先看天空内部，天空边界和多张照片同位置反复出现的线往后列。"
                   f"SkySeg 天空范围可用 {masked} 张，走有效整图兜底 {fallback} 张。浏览顺序保留原时序分。")
    options = ('<option value="original" selected>按时序复核分</option><option value="archive">按原筛片分</option>' if existing else
               '<option value="sky" selected>天空弱迹优先</option><option value="all">所有候选，天空排前</option>'
               '<option value="original">所有候选，按时序原分</option>')
    if discovery:
        description = ("这里包括与原候选近似重合的差分线。按原始光学提线强度降序，"
                       "同分保留照片及其发现顺序。没有 ONNX 时序模型分。同一亮线可能有多个提案。")
        options = ('<option value="original" selected>全部原始提案，按发现强度</option>'
                   '<option value="matched">与原候选重叠的差分线</option>')
    output.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{background:#141b21;color:#edf1f5;font:16px sans-serif;max-width:1280px;margin:auto;padding:22px}}
h1,h2{{font-weight:570}}a{{color:#addef8}}label{{margin:0 14px 10px 0;display:inline-block}}
select,input,button{{background:#202d36;color:#edf1f5;border:1px solid #5b7282;padding:7px 10px;border-radius:4px}}
.split{{display:grid;grid-template-columns:minmax(225px,1fr) 2.2fr;gap:14px}}#candidates{{max-height:71vh;overflow:auto}}
.candidate{{display:block;width:100%;text-align:left;margin-bottom:5px;cursor:pointer}}
.candidate[aria-current=true]{{border-color:#ffd278;color:#ffe1a5}}canvas{{display:block;max-width:100%;height:auto;margin-bottom:8px}}
canvas[hidden]{{display:none}}@media(max-width:760px){{.split{{display:block}}#candidates{{max-height:42vh}}}}</style>
<h1>{title}</h1><p>{description}
点击一条可查看原片位置和局部放大，线旁的引导标记用于定位。</p>
<p>{links}</p>
<label>查看 <select id="weak-view">{options}</select></label>
<label>每张原片 <select id="per-photo"><option value="0" {'selected' if existing else ''}>全部</option>
<option value="1" {'' if existing else 'selected'}>最佳 1 条</option>
<option value="3">前 3 条</option><option value="5">前 5 条</option></select></label>
<label>全组 <select id="limit"><option value="10">前 10 条</option><option value="30">前 30 条</option>
<option value="50" {'' if existing else 'selected'}>前 50 条</option><option value="100" {'selected' if existing else ''}>前 100 条</option>
<option value="200">前 200 条</option>
<option value="300">前 300 条</option><option value="0">全部</option></select></label>
<label>自定条数 <input id="custom-limit" type="number" min="1" placeholder="可选，直接输入"></label>
<label>原片名 <input id="query" type="search" placeholder="如 DSC02261"></label><p id="count" aria-live="polite"></p>
<div class="split"><section id="candidates" aria-label="按分数排列的候选"></section><section>
<h2 id="selection">选择弱迹</h2><a id="picture-link" aria-label="打开无标记整幅原片预览"><canvas id="preview" hidden></canvas></a>
<canvas id="crop" hidden aria-label="所选轨迹的局部放大"></canvas></section></div>
<script type="application/json" id="candidate-data">{encoded}</script><script>{_SCRIPT}</script></html>""",encoding="utf-8")
    return output
