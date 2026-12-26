"""Headless, composable photo commands backed by MeteorStudio services."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path


def _path(value, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是文件路径")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} 不存在：{path}")
    return path


def _folder(value, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是文件夹路径")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{label} 不存在：{path}")
    return path


def _sources(folder: Path):
    from meteor_screening_core import discover_screening_sources, sort_screening_sources
    return sort_screening_sources(discover_screening_sources(folder))


def scan(payload: dict) -> dict:
    folder = _folder(payload['source_dir'], 'source_dir')
    sources = _sources(folder)
    return {'source_dir': str(folder), 'count': len(sources),
            'sources': [{'path': str(item.path), 'proxy_path': str(item.proxy_path)} for item in sources]}


def screen(payload: dict) -> dict:
    """Real temporal/model candidate probe; GUI two-stage refinement is separate."""
    import cv2
    import numpy as np
    from dataclasses import asdict
    from meteor_cli_common import new_output_dir
    from meteor_composer_core import detect_trails
    from meteor_screening_core import (ScreeningCandidate, ScreeningResult,
        read_screening_image, temporal_reference, screening_sky_support_valid,
        screening_ridge_shape, mark_temporal_repeats)
    from pretrained_detection import detection_sky_mask, PretrainedTrails

    folder = _folder(payload['source_dir'], 'source_dir')
    sources = _sources(folder)
    if len(sources) < 3:
        raise ValueError('至少需要 3 张连续照片')
    limit = int(payload.get('max_dimension', 1400))
    if not 512 <= limit <= 3000:
        raise ValueError('max_dimension 必须在 512–3000 之间')
    paths = [item.path for item in sources]
    output = new_output_dir(payload['output_dir'], paths, '照片候选')
    previous_threads = cv2.getNumThreads()
    results = []
    try:
        cv2.setNumThreads(1)
        # A bounded five-frame cache matches the interactive analysis proxy.
        cache = {}
        for index, source in enumerate(sources):
            needed = range(max(0, index - 3), min(len(sources), index + 4))
            for other in needed:
                key = str(sources[other].path)
                if key not in cache:
                    cache[key] = read_screening_image(sources[other].proxy_path, max_dimension=limit)
            current = cache[str(source.path)]
            neighbors = [cache[str(sources[other].path)] for other in needed if other != index
                         and cache[str(sources[other].path)].shape == current.shape]
            if not neighbors:
                raise ValueError(f'缺少同尺寸相邻照片：{source.path.name}')
            reference, displacement = temporal_reference(current, neighbors)
            semantic_sky = detection_sky_mask(current)
            if semantic_sky is not None and not np.any(semantic_sky):
                semantic_sky = None
            from valid_pixels import valid_pixel_mask
            region = semantic_sky if semantic_sky is not None else valid_pixel_mask(current)
            trails, planes = detect_trails(current, reference, ranked=True, valid_region=region)
            candidates = []
            if isinstance(trails, PretrainedTrails):
                from meteor_screening_core import pretrained_screening_candidates
                candidates = pretrained_screening_candidates(current, reference, trails)
            else:
                gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
                distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
                for start, end, score in trails:
                    if screening_sky_support_valid(distance, start, end) and not screening_ridge_shape(gray, start, end)['reject']:
                        candidates.append(ScreeningCandidate(start, end, int(score), legacy_score=float(score)))
            candidates.sort(key=lambda item: item.score, reverse=True)
            scope = (f'星空区域 {float(np.mean(semantic_sky > 0)):.0%}' if semantic_sky is not None
                     else '检测范围：有效整图（未限定天空）')
            note = scope + (f'；相邻星点配准 {displacement:.1f}px' if displacement >= 1.2 else '')
            results.append(ScreeningResult(str(source.path), candidates,
                candidates[0].score if candidates else 0, plane_count=planes, note=note,
                analysis_width=int(current.shape[1]), analysis_height=int(current.shape[0]), sequence_index=index))
            cache = {key: value for key, value in cache.items()
                     if key in {str(sources[other].path) for other in range(max(0, index - 2), min(len(sources), index + 4))}}
    finally:
        cv2.setNumThreads(previous_threads)
    if len({(item.analysis_height, item.analysis_width) for item in results}) == 1:
        mark_temporal_repeats(results, (results[0].analysis_height, results[0].analysis_width))
    destination = output / 'screening_results.json'
    destination.write_text(json.dumps({'format': 'meteor-cli-candidate-probe-v1',
        'capability': 'temporal_model_candidate_probe', 'source_dir': str(folder),
        'results': [asdict(item) for item in results]}, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'output_dir': str(output), 'result_path': str(destination),
            'photos': len(results), 'candidates': sum(len(item.candidates) for item in results),
            'capability': 'temporal_model_candidate_probe',
            'limitation': '不包含 GUI 标准两阶段的模型精查与人工复核；须用 photo.select 确认。'}


def select(payload: dict) -> dict:
    from screening_cli_selection import select as run_selection
    return run_selection(payload)


def export_selected(payload: dict) -> dict:
    from screening_cli_selection import export_selected as run_export
    return run_export(payload)


def _software(value, key: str, label: str, required=True):
    if value:
        return _path(value, label)
    from software_registry import SoftwareRegistry
    found = SoftwareRegistry().resolve(key)
    if required and found is None:
        raise ValueError(f'缺少 {label}；请提供 {key} 路径或先在软件设置中配置')
    return found


def align(payload: dict) -> dict:
    from meteor_cli_common import output_parent
    from ptgui_pipeline import (run_alignment_pipeline, read_lens_info, alignment_batch_status,
                                confirmed_tracks_from_payload)
    base = _path(payload['reference'], 'reference')
    files = [_path(item, 'meteor_files') for item in payload['meteor_files']]
    if not files:
        raise ValueError('meteor_files 至少一张')
    siril = _software(payload.get('siril'), 'siril', 'Siril CLI')
    ptgui = _software(payload.get('ptgui'), 'ptgui', 'PTGui')
    fallback = payload.get('focal_length')
    reference_focal = payload.get('reference_focal_length', fallback)
    diagonal = float(payload.get('sensor_diagonal', 43.2666))
    if not 1 <= diagonal <= 100:
        raise ValueError('sensor_diagonal 必须在 1–100 mm 之间')
    source_lens = [read_lens_info(path, float(fallback or 1), diagonal) for path in files]
    if fallback is None and any(item.source.startswith('兜底值') for item in source_lens):
        raise ValueError('流星照片缺少 EXIF 焦距；请显式提供 focal_length')
    base_lens = read_lens_info(base, float(reference_focal or 1), diagonal)
    if reference_focal is None and base_lens.source.startswith('兜底值'):
        raise ValueError('参考图缺少 EXIF 焦距；请提供 reference_focal_length')
    handoff_path = payload.get('screening_handoff')
    handoff = json.loads(_path(handoff_path, 'screening_handoff').read_text(encoding='utf-8')) if handoff_path else None
    if handoff is not None and handoff.get('format') != 'meteor-screening-handoff-v1':
        raise ValueError('不支持的筛选交接格式')
    confirmed = confirmed_tracks_from_payload(handoff.get('confirmed_tracks', {})) if handoff else None
    parent = output_parent(payload['output_dir'], [base, *files,
        *([_path(handoff_path, 'screening_handoff')] if handoff_path else [])])
    export_layers = payload.get('export_layers', True)
    result = run_alignment_pipeline(base, files, parent, ptgui, siril,
        focal_length=float(fallback or source_lens[0].focal_length),
        reference_focal_length=float(reference_focal or base_lens.focal_length),
        sensor_diagonal=diagonal, export_layers=export_layers,
        laboratory=payload.get('laboratory', False),
        panorama_projection=payload.get('projection', 'rectilinear'),
        canvas_scale=payload.get('canvas_scale', 1.0),
        screening_handoff=handoff, confirmed_tracks_by_file=confirmed)
    response = {'output_dir': str(Path(result.project_dir).resolve()),
            'result_path': str(Path(result.project_file or result.project_dir).resolve()),
            'manifest_path': str((Path(result.project_dir) / 'alignment_manifest.json').resolve()),
            'base_layer': str(Path(result.base_layer).resolve()) if result.base_layer else None,
            'result': asdict(result)}
    response['status'] = alignment_batch_status(result)
    if export_layers:
        response['source_paths'] = [str(Path(item.output_layer).resolve()) for item in result.items if item.output_layer]
    return response


def control_points(payload: dict) -> dict:
    from meteor_cli_common import output_parent
    from starpoint_bridge.bridge import run
    project = _path(payload['project_file'], 'project_file') if payload.get('project_file') else None
    images = [_path(item, 'images') for item in payload.get('images', [])]
    if not project and len(images) < 2:
        raise ValueError('请提供工程或至少两张照片')
    siril = _software(payload.get('siril'), 'siril', 'Siril CLI')
    ptgui = _software(payload.get('ptgui'), 'ptgui', 'PTGui', required=project is None)
    parent = output_parent(payload['output_dir'], [*images, *([project] if project else [])])
    destination, report = run(images, project, parent, siril, ptgui,
        mode=payload.get('mode', 'adjacent'),
        remove_existing_points=payload.get('remove_existing_points', False))
    incomplete = any('error' in item for item in report.get('images', [])) or len(
        report.get('matched_components', [])) > 1
    return {'output_dir': str(destination.parent.resolve()),
            'result_path': str(destination.resolve()), 'report': report,
            'source_paths': [str(item['path']) for item in report.get('images', [])],
            'status': 'complete_with_errors' if incomplete else 'complete'}


def compose(payload: dict) -> dict:
    from meteor_composer_project import compose_single_photo
    return compose_single_photo(payload)


def _schema(properties, required):
    return {'type': 'object', 'properties': properties, 'required': required,
            'additionalProperties': False}


S = {'type': 'string'}
PATHS = {'type': 'array', 'items': S}
STROKE = _schema({'points': {'type': 'array', 'minItems': 2,
                            'items': {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1}, 'minItems': 2, 'maxItems': 2}},
                  'width': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
                  'feather': {'type': 'integer', 'minimum': 0, 'maximum': 1000}}, ['points'])
COMMANDS = {
    'photo.scan': {'summary': '发现连续照片及同名代理图', 'schema': _schema({'source_dir': S}, ['source_dir']), 'run': scan},
    'photo.screen': {'summary': '无界面时序与模型候选探测（不含 GUI 两阶段精查）',
                     'schema': _schema({'source_dir': S, 'output_dir': S, 'max_dimension': {'type': 'integer'}}, ['source_dir', 'output_dir']), 'run': screen},
    'photo.select': {'summary': '复核候选并保存可继续编辑的选择、交接和明确候选反馈，不复制原图',
                     'schema': _schema({'result_path': S, 'output_dir': S,
                       'decisions': {'type': 'object', 'additionalProperties': {'type': 'string', 'enum': ['accept', 'reject']}},
                       'candidate_labels': {'type': 'object', 'additionalProperties': {'type': 'object', 'additionalProperties': {'type': 'string', 'enum': ['meteor', 'not_meteor', '']}}},
                       'manual_tracks': {'type': 'object', 'additionalProperties': {'type': 'array', 'items': _schema({
                           'start': {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1}, 'minItems': 2, 'maxItems': 2},
                           'end': {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1}, 'minItems': 2, 'maxItems': 2}}, ['start', 'end'])}},
                        'score_cutoff': {'type': 'integer', 'minimum': 0, 'maximum': 100}}, ['result_path', 'output_dir']), 'run': select},
    'photo.export_selected': {'summary': '按已保存的照片复核结果复制入选原图并生成报告',
                     'schema': _schema({'review_path': S, 'output_dir': S},
                                       ['review_path', 'output_dir']), 'run': export_selected},
    'photo.align': {'summary': '调用 Siril 与 PTGui 逐张生成流星对齐工程',
                    'schema': _schema({'reference': S, 'meteor_files': PATHS, 'output_dir': S,
                                       'siril': S, 'ptgui': S, 'screening_handoff': S,
                                       'focal_length': {'type': 'number', 'minimum': 1, 'maximum': 1000},
                                       'reference_focal_length': {'type': 'number', 'minimum': 1, 'maximum': 1000},
                                       'sensor_diagonal': {'type': 'number', 'minimum': 1, 'maximum': 100},
                                       'export_layers': {'type': 'boolean'}, 'laboratory': {'type': 'boolean'},
                                       'projection': {'type': 'string', 'enum': ['rectilinear', 'mercator', 'equirectangular', 'stereographic']},
                                       'canvas_scale': {'type': 'number', 'minimum': 1, 'maximum': 1.8}}, ['reference', 'meteor_files', 'output_dir']), 'run': align,
                    'outputs': {'manifest_path': '对齐 manifest，供 photo.alignment.handoff 使用', 'source_paths': '已输出的对齐图路径'}},
    'photo.control_points': {'summary': '整组照片或已有工程生成 StarPointBridge 控制点',
                    'schema': _schema({'images': PATHS, 'project_file': S, 'output_dir': S,
                        'siril': S, 'ptgui': S, 'mode': {'type': 'string', 'enum': ['adjacent', 'reference', 'all']},
                        'remove_existing_points': {'type': 'boolean'}}, ['output_dir']), 'run': control_points},
    'photo.compose': {'summary': '对明确轨迹执行原始像素 16 位流星合成',
                    'schema': _schema({'base': S, 'source': S, 'output_dir': S,
                        'strokes': {'type': 'array', 'items': STROKE}, 'screening_handoff': S,
                        'blend_mode': {'type': 'string', 'enum': ['screen', 'add']}},
                        ['base', 'source', 'output_dir']), 'run': compose},
}
