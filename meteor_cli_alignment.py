"""Headless inspection and editable-project handoff for alignment outputs."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path


def _file(value: str, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} 必须是文件路径')
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'{label} 不存在：{path}')
    return path


def _manifest(value: str) -> tuple[Path, dict]:
    path = _file(value, 'manifest_path')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if (not isinstance(data, dict) or not isinstance(data.get('items'), list)
            or not isinstance(data.get('project_dir'), str)):
        raise ValueError('需要完整的 alignment_manifest.json')
    return path, data


def _requires_original(status) -> bool:
    from meteor_composer_core import alignment_status_requires_original
    return alignment_status_requires_original(status)


def _mode(item: dict, decisions: dict) -> str:
    source = item.get('source')
    override = decisions.get(str(Path(source).resolve()).casefold())
    if override:
        return override
    return 'original' if _requires_original(item.get('status')) or item.get('output_layer') == source else 'aligned'


def _items(data: dict, decisions: dict | None = None) -> list[dict]:
    decisions = decisions or {}
    if not isinstance(decisions, dict):
        raise ValueError('decisions 必须是 source 路径到 aligned/original/discard 的对象')
    decisions = {str(Path(key).expanduser().resolve()).casefold(): value
                 for key, value in decisions.items()}
    known = {str(Path(item.get('source')).resolve()).casefold()
             for item in data['items'] if isinstance(item, dict) and isinstance(item.get('source'), str)}
    if set(decisions) - known:
        raise ValueError('decisions 含未知 source；请使用 manifest 中的原始 source 完整路径')
    rows = []
    for item in data['items']:
        if not isinstance(item, dict) or not isinstance(item.get('source'), str):
            raise ValueError('manifest items 无效')
        mode = _mode(item, decisions)
        if mode not in ('aligned', 'original', 'discard'):
            raise ValueError('decisions 仅支持 aligned/original/discard')
        layer = item.get('output_layer')
        if mode == 'aligned' and (not layer or _requires_original(item.get('status')) or layer == item['source']):
            raise ValueError(f"没有可用的对齐图：{item['source']}")
        rows.append({'source': item['source'], 'output_layer': layer,
                     'status': str(item.get('status') or ''), 'source_mode': mode,
                     'confirmed_tracks': len(item.get('confirmed_tracks') or []),
                     'aligned_tracks': len(item.get('aligned_tracks') or [])})
    return rows


def inspect(payload: dict) -> dict:
    path, data = _manifest(payload['manifest_path'])
    rows = _items(data, payload.get('decisions'))
    return {'manifest_path': str(path), 'project_path': str(data.get('project_file') or ''),
            'base_layer': data.get('base_layer'), 'items': rows,
            'ready': bool(data.get('base_layer') and any(
                row['output_layer'] and row['source_mode'] != 'discard' for row in rows))}


def handoff(payload: dict) -> dict:
    from meteor_composer_core import alignment_tracks_to_strokes, image_info
    from meteor_composer_project import create

    manifest_path, data = _manifest(payload['manifest_path'])
    rows = _items(data, payload.get('decisions'))
    base = _file(payload.get('base') or data.get('base_layer'), 'base_layer')
    sources, strokes, originals, modes, statuses = [], {}, {}, {}, {}
    missing_mapping = []
    for item, row in zip(data['items'], rows):
        if row['source_mode'] == 'discard':
            continue
        if not row['output_layer']:
            raise ValueError(f"缺少输出层：{row['source']}")
        layer = _file(row['output_layer'], 'output_layer')
        original = _file(row['source'], 'source')
        key = str(layer)
        if key in strokes:
            raise ValueError(f'重复的输出层：{key}')
        sources.append(key)
        originals[key] = str(original)
        modes[key] = row['source_mode']
        statuses[key] = row['status']
        tracks = ((item.get('confirmed_tracks') or []) if row['source_mode'] == 'original'
                  else (item.get('aligned_tracks') or []))
        if not isinstance(tracks, list):
            raise ValueError(f'轨迹格式无效：{original}')
        selected = []
        for track in tracks:
            if not isinstance(track, dict):
                continue
            start_key, end_key = ('start_normalized', 'end_normalized') if row['source_mode'] == 'original' else ('aligned_start_normalized', 'aligned_end_normalized')
            start, end = track.get(start_key), track.get(end_key)
            if not (isinstance(start, (list, tuple)) and isinstance(end, (list, tuple))
                    and len(start) == len(end) == 2 and all(
                        isinstance(v, (int, float)) and math.isfinite(v) for v in [*start, *end])):
                missing_mapping.append({'source': str(original), 'mode': row['source_mode']})
                continue
            selected.append({start_key: start, end_key: end, 'score': track.get('score', 100)})
        width, height, *_ = image_info(original if row['source_mode'] == 'original' else layer)
        strokes[key] = [asdict(stroke) for stroke in alignment_tracks_to_strokes(
            selected, width, height, source_mode=row['source_mode'])]
    if not sources:
        raise ValueError('没有可交接的照片；请检查 decisions 和对齐输出')
    created = create({'base': str(base), 'sources': sources,
                      'strokes': strokes, 'original_sources': originals,
                      'source_modes': modes, 'alignment_statuses': statuses,
                      'output_dir': payload['output_dir'], 'output_mode': 'combined'})
    return {**created, 'manifest_path': str(manifest_path), 'sources': sources,
            'unmapped_tracks': missing_mapping, 'selected': len(sources),
            'status': 'complete_with_errors' if missing_mapping else 'complete'}


def control_points_inspect(payload: dict) -> dict:
    from starpoint_bridge.bridge import project_images

    path = _file(payload['project_file'], 'project_file')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    images = [str(item) for item in project_images(data, path.parent)]
    project = data['project']
    points = project.get('controlpoints', [])
    return {'project_file': str(path), 'source_paths': images,
            'image_count': len(images), 'control_points': len(points),
            'projection': project.get('projection')}


S = {'type': 'string'}
COMMANDS = {
    'photo.alignment.inspect': {'summary': '读取逐张对齐 manifest、状态和来源模式',
        'schema': {'type': 'object', 'properties': {'manifest_path': S,
            'decisions': {'type': 'object', 'additionalProperties': {'type': 'string',
                'enum': ['aligned', 'original', 'discard']}}},
            'required': ['manifest_path'], 'additionalProperties': False}, 'run': inspect,
        'outputs': {'items': '每张 source、output_layer、status、source_mode 与轨迹数',
                    'base_layer': '合成共享底图路径'}},
    'photo.alignment.handoff': {'summary': '按逐张对齐结果建立可继续编辑的独立合成项目',
        'schema': {'type': 'object', 'properties': {'manifest_path': S, 'base': S,
            'output_dir': S, 'decisions': {'type': 'object', 'additionalProperties':
                {'type': 'string', 'enum': ['aligned', 'original', 'discard']}}},
            'required': ['manifest_path', 'output_dir'], 'additionalProperties': False},
        'run': handoff,
        'outputs': {'project_path': '独立可编辑 MeteorStudio 项目',
                    'sources': '已交接的输出层路径', 'unmapped_tracks': '缺少对应坐标的明确轨迹'}},
    'photo.control_points.inspect': {'summary': '只读检查 PTGui 工程包含的照片及控制点',
        'schema': {'type': 'object', 'properties': {'project_file': S},
                   'required': ['project_file'], 'additionalProperties': False},
        'run': control_points_inspect,
        'outputs': {'source_paths': '工程中的原照片', 'control_points': '现有控制点数'}},
}
