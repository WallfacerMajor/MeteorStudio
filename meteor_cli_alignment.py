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


def panorama_align(payload: dict) -> dict:
    from panorama_alignment import solve_panorama_alignment, solve_panorama_alignment_batch
    common = (payload['base'], payload['reference_pts'])
    if not payload.get('anchors') and not payload.get('target_transfer_manifest'):
        raise ValueError('需要命名亮星 anchors 或经原底真星复核的 target_transfer_manifest')
    options = {'anchors': payload.get('anchors') or [],
               'catalogue_path': payload.get('catalogue_path'),
               'target_transfer_manifest': payload.get('target_transfer_manifest')}
    if ('source_raw' in payload) == ('sources' in payload):
        raise ValueError('请选择单帧 source_raw+tracks 或批量 sources 之一')
    if 'sources' in payload:
        result = solve_panorama_alignment_batch(*common, payload['sources'], payload['output_dir'], **options)
        return {**result, 'status': 'complete_with_errors' if result['failed_frames'] else 'complete'}
    if 'tracks' not in payload:
        raise ValueError('单帧对齐需要 tracks 原 RAW 轨迹数组')
    result = solve_panorama_alignment(*common, payload['source_raw'], payload['tracks'],
                                      payload['output_dir'],
                                      reference_source_solution=payload.get('reference_source_solution'),
                                      sidereal_reference_solution=payload.get('sidereal_reference_solution'),
                                      **options)
    return {**result, 'status': 'complete_with_review' if any(
        row['status'] != 'verified' for row in result['tracks']) else 'complete'}


def panorama_stars(payload: dict) -> dict:
    from panorama_alignment import list_reference_stars
    stars = list_reference_stars(payload.get('catalogue_path'),
                                 max_magnitude=float(payload.get('max_magnitude', 3.5)))
    return {'count': len(stars), 'stars': stars}


def panorama_align_project(payload: dict) -> dict:
    from panorama_alignment import solve_panorama_alignment_batch
    from panorama_composite import load_project
    project = load_project(payload['project_path'])
    grouped = {}
    for track in project['tracks']:
        if payload.get('new_only') and track.get('status') != 'awaiting_alignment':
            continue
        raw = track['source_raw']
        grouped.setdefault(raw, []).append({'id': track['id'],
            'raw_endpoints_xy': track['source_endpoints_xy']})
    if not grouped:
        raise ValueError('项目中没有可对齐的原 RAW 轨迹')
    result = solve_panorama_alignment_batch(project['base_path'], payload['reference_pts'],
        [{'source_raw': raw, 'tracks': tracks,
          'reference_source_solution': payload.get('reference_source_solutions', {}).get(raw),
          'sidereal_reference_solution': payload.get('sidereal_reference_solutions', {}).get(raw)}
         for raw, tracks in grouped.items()],
        payload['output_dir'], anchors=project['anchors'],
        catalogue_path=payload.get('catalogue_path'),
        target_transfer_manifest=payload.get('target_transfer_manifest'))
    return {**result, 'status': 'complete_with_errors' if result['failed_frames'] else 'complete'}


def panorama_transfer_anchors(payload: dict) -> dict:
    from panorama_anchor_transfer import transfer_anchors
    return {**transfer_anchors(payload['reference_base'], payload['reference_pts'],
                               payload['reference_project'], payload['target_base'],
                               payload['target_pts'], payload['output_dir']), 'status': 'complete'}


def panorama_generate_base_from_pts(payload: dict) -> dict:
    from panorama_pts_canvas import generate_base_from_pts
    return {**generate_base_from_pts(payload['reference_pts'], payload['output_dir'],
             ptgui_exe=payload.get('ptgui_exe'),
             fraction_of_optimum=float(payload.get('fraction_of_optimum', 1.0))),
            'status': 'complete'}


def panorama_relative_align_project(payload: dict) -> dict:
    from panorama_composite import load_project
    from panorama_relative_alignment import solve_relative_alignment
    project = load_project(payload['project_path'])
    grouped = {}
    for track in project['tracks']:
        if payload.get('new_only') and track.get('status') != 'awaiting_alignment':
            continue
        grouped.setdefault(track['source_raw'], []).append({
            'id': track['id'], 'raw_endpoints_xy': track['source_endpoints_xy']})
    if not grouped:
        raise ValueError('项目中没有可对齐的原 RAW 轨迹')
    results, failed = [], []
    for raw, tracks in grouped.items():
        try:
            result = solve_relative_alignment(project['base_path'], raw, tracks,
                                              payload['output_dir'],
                                              star_pairs=(payload.get('star_pairs_by_source') or {}).get(raw))
            results.extend(result['tracks'])
        except Exception as exc:
            failed.append({'source_raw': raw, 'reason': str(exc)})
    output = Path(payload['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'format': 'MeteorStudioPanoramaAlignmentManifest', 'version': 1,
                'base_path': project['base_path'],
                'base_size': list(reversed(project['base_shape'][:2])),
                'tracks': results, 'failed_frames': failed}
    path = output / 'relative_alignment_manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'manifest_path': str(path), 'aligned_tracks': len(results),
            'failed_frames': failed,
            'status': 'complete_with_errors' if failed else 'complete'}


def panorama_export_ps_layers(payload: dict) -> dict:
    from panorama_ps_layers import cli_export_ps_layers
    return cli_export_ps_layers(payload)


def panorama_align_from_pts(payload: dict) -> dict:
    from ptgui_meteor_alignment import run_pts_meteor_alignment
    return run_pts_meteor_alignment(payload['reference_pts'], payload['meteor_files'],
        payload['output_dir'], siril=payload['siril'], ptgui=payload['ptgui'],
        reference_canvas=payload.get('reference_canvas'),
        render_layers=payload.get('render_layers', True),
        reference_candidates=payload.get('reference_candidates'))


def panorama_replace_sources(payload: dict) -> dict:
    from panorama_replacement import replace_sources, restore_sources
    action = payload.get('action', 'replace')
    if action == 'restore':
        return restore_sources(payload['project_path'], payload['output_dir'],
                               track_ids=payload.get('track_ids'))
    if not payload.get('replacement_dir'):
        raise ValueError('替换时需要 replacement_dir')
    if payload.get('declared_color_space') != 'srgb':
        raise ValueError('请明确确认外调 TIFF 使用 sRGB 色彩空间')
    return replace_sources(payload['project_path'], payload['replacement_dir'],
                           payload['output_dir'], track_ids=payload.get('track_ids'),
                           declared_color_space=payload['declared_color_space'])


S = {'type': 'string'}
COMMANDS = {
    'panorama.align_from_pts': {'summary': '仅凭原 PTGui PTS 与流星原片运行 Siril 实星、PTGui 逐张工程和精确画布图层',
        'schema': {'type': 'object', 'properties': {'reference_pts': S,
            'meteor_files': {'type': 'array', 'minItems': 1, 'items': S},
            'output_dir': S, 'siril': S, 'ptgui': S, 'reference_canvas': S,
            'render_layers': {'type': 'boolean'},
            'reference_candidates': {'type': 'array', 'items': S}},
            'required': ['reference_pts','meteor_files','output_dir','siril','ptgui'],
            'additionalProperties': False},
        'run': panorama_align_from_pts,
        'outputs': {'manifest_path': '逐张真实星点/独立 PTS/图层/待审结果',
                    'base_path': '原 PTS 自动生成的底图或显式当前底图'}},
    'panorama.export_ps_layers': {'summary': '将已核对的银拱项目导出为 Photoshop 分层工程',
        'schema': {'type': 'object', 'properties': {'project_path': S,
            'output_dir': S, 'export_psb': {'type': 'boolean'}},
            'required': ['project_path', 'output_dir'], 'additionalProperties': False},
        'run': panorama_export_ps_layers,
        'outputs': {'psb_path': '可直接打开的分层 PSB',
                    'manifest_path': '图层来源和参数记录'}},
    'panorama.generate_base_from_pts': {'summary': '只读原 PTS 生成独立 PTGui 原生 16 位底图与实际画布尺寸',
        'schema': {'type': 'object', 'properties': {'reference_pts': S, 'output_dir': S,
            'ptgui_exe': S, 'fraction_of_optimum': {'type': 'number',
              'exclusiveMinimum': 0, 'maximum': 1}},
            'required': ['reference_pts', 'output_dir'], 'additionalProperties': False},
        'run': panorama_generate_base_from_pts,
        'outputs': {'base_path': '新生成的原生 16 位 TIFF，不依赖已有成片',
                    'base_size': 'PTGui 实际输出宽高'}},
    'panorama.relative_align_project': {'summary': '无 PTS 底图与原 RAW 的相对实星配准，失败轨迹保持待处理',
        'schema': {'type': 'object', 'properties': {'project_path': S, 'output_dir': S,
            'new_only': {'type': 'boolean'},
            'star_pairs_by_source': {'type': 'object', 'additionalProperties': {
              'type': 'array', 'items': {'type': 'object', 'properties': {
                'source_xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'base_xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}},
                'required': ['source_xy', 'base_xy'], 'additionalProperties': False}}}},
            'required': ['project_path', 'output_dir'], 'additionalProperties': False},
        'run': panorama_relative_align_project,
        'outputs': {'manifest_path': '可交给 panorama.attach 的逐轨星点结果',
                    'failed_frames': '未通过几何核验的原片及原因'}},
    'panorama.transfer_anchors': {'summary': '从两张原始 PTGui 银拱底图的共有真星转移已验证天空锚，并独立留出复核',
        'schema': {'type': 'object', 'properties': {'reference_base': S, 'reference_pts': S,
            'reference_project': S, 'target_base': S, 'target_pts': S, 'output_dir': S},
            'required': ['reference_base', 'reference_pts', 'reference_project',
                         'target_base', 'target_pts', 'output_dir'], 'additionalProperties': False},
        'run': panorama_transfer_anchors,
        'outputs': {'manifest_path': '原 TIFF/PTS 来源、真星训练/独立留出与目标天空参数的审计清单'}},
    'panorama.replace_sources': {'summary': '按原 RAW 主文件名批量校验并替换外调 RGB16 TIFF，或恢复原 RAW',
        'schema': {'type': 'object', 'properties': {'project_path': S,
            'replacement_dir': S, 'output_dir': S,
            'action': {'type': 'string', 'enum': ['replace', 'restore']},
            'track_ids': {'type': 'array', 'items': S},
            'declared_color_space': {'type': 'string', 'enum': ['srgb']}},
            'required': ['project_path', 'output_dir'], 'additionalProperties': False},
        'run': panorama_replace_sources,
        'outputs': {'project_path': '保留原 RAW/几何/参数的新项目副本',
                    'report_path': '每张原片的替换校验状态'}},
    'panorama.align_project': {'summary': '从已有银拱合成项目的原 RAW 轨迹批量星点对齐',
        'schema': {'type': 'object', 'properties': {'project_path': S, 'reference_pts': S,
            'output_dir': S, 'catalogue_path': S, 'target_transfer_manifest': S,
            'new_only': {'type': 'boolean'},
            'reference_source_solutions': {'type': 'object', 'additionalProperties': S},
            'sidereal_reference_solutions': {'type': 'object', 'additionalProperties': S}},
            'required': ['project_path', 'reference_pts', 'output_dir'],
            'additionalProperties': False}, 'run': panorama_align_project,
        'outputs': {'manifest_path': '可交给 panorama.attach 的逐轨合并清单'}},
    'panorama.align': {'summary': '原 RAW 星点盲解并配准到原 PTGui 360° Mercator 银拱，逐轨输出局部 16 位图',
        'schema': {'type': 'object', 'properties': {
            'base': S, 'reference_pts': S, 'source_raw': S,
            'reference_source_solution': S,
            'sidereal_reference_solution': S,
            'target_transfer_manifest': S,
            'sources': {'type': 'array', 'minItems': 1, 'items': {'type': 'object',
                'properties': {'source_raw': S, 'reference_source_solution': S,
                    'sidereal_reference_solution': S,
                    'tracks': {'type': 'array', 'minItems': 1, 'items': {'type': 'object'}}},
                'required': ['source_raw', 'tracks']}},
            'tracks': {'type': 'array', 'minItems': 1, 'items': {'type': 'object'}},
            'anchors': {'type': 'array', 'minItems': 4, 'items': {'type': 'object',
                'properties': {'name': S, 'ra_deg': {'type': 'number'}, 'dec_deg': {'type': 'number'},
                    'x': {'type': 'number'}, 'y': {'type': 'number'}},
                'required': ['name', 'x', 'y']}},
            'output_dir': S, 'catalogue_path': S},
            'required': ['base', 'reference_pts', 'output_dir'],
            'additionalProperties': False}, 'run': panorama_align,
        'outputs': {'manifest_path': '逐轨几何、可见性审核状态和 16 位局部源图',
                    'solution_path': '单帧可重复从原 RAW 渲染的解算文件'}},
    'panorama.stars': {'summary': '列出已安装 Siril 星表中的常见亮星名称和天球坐标',
        'schema': {'type': 'object', 'properties': {'catalogue_path': S,
            'max_magnitude': {'type': 'number'}}, 'additionalProperties': False},
        'run': panorama_stars, 'outputs': {'stars': '亮星名称、别名、RA/Dec 度和视星等'}},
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
