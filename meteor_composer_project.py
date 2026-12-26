"""Tk-free project, candidate, optimization, feedback and export services."""
from __future__ import annotations

from dataclasses import asdict, fields
import json
import math
from pathlib import Path

from output_paths import new_output_dir, output_parent


def _file(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} 必须是文件路径')
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'{label} 不存在：{path}')
    return path


def _load(value):
    path = _file(value, 'project_path')
    data = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or not isinstance(data.get('source_dir'), str)
            or not isinstance(data.get('base_dir'), str) or not isinstance(data.get('strokes'), dict)):
        raise ValueError('无效的 MeteorStudio 项目')
    if not isinstance(data.get('candidates', {}), dict):
        raise ValueError('项目候选结构无效')
    return path, data


def _sources(data):
    return [Path(key).expanduser().resolve() for key in data.get('strokes', {})]


def _save_copy(data, output_dir, inputs, prefix):
    folder = new_output_dir(output_dir, inputs, prefix)
    path = folder / 'MeteorStudio_project.json'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return {'output_dir': str(folder), 'project_path': str(path), 'result_path': str(path)}


def _stroke(value):
    from meteor_composer_core import Stroke
    if not isinstance(value, dict):
        raise ValueError('流星笔画必须是对象')
    allowed = {item.name for item in fields(Stroke)}
    if set(value) - allowed:
        raise ValueError('流星笔画包含未知字段')
    points = value.get('points')
    if not isinstance(points, list) or len(points) < 2 or any(
        not isinstance(point, (list, tuple)) or len(point) != 2 or
        any(not isinstance(coordinate, (int, float)) or not math.isfinite(coordinate)
            or not -5 <= coordinate <= 5
            for coordinate in point) for point in points):
        raise ValueError('points 必须是归一化坐标的至少两个点')
    width = value.get('width')
    feather = value.get('feather', 6)
    if not isinstance(width, int) or not 1 <= width <= 1000 or not isinstance(feather, int) or not 0 <= feather <= 1000:
        raise ValueError('width/feather 超出范围')
    _validate_changes({key: item for key, item in value.items() if key in _EDITABLE})
    return Stroke(**{**value, 'points': [tuple(point) for point in points]})


def create(payload):
    from meteor_composer_core import PROJECT_VERSION, alignment_tracks_to_strokes, image_info
    mode = payload.get('output_mode', 'combined')
    if mode not in ('combined', 'separate'):
        raise ValueError('output_mode 仅支持 combined/separate')
    sources = [_file(value, 'sources') for value in payload['sources']]
    if (not sources or len(set(sources)) != len(sources)
            or len({item.stem.casefold() for item in sources}) != len(sources)):
        raise ValueError('sources 必须是不重复主文件名的照片')
    if any(item.suffix.lower() not in {'.tif', '.tiff', '.arw', '.nef', '.nrw', '.cr2', '.cr3', '.crw', '.jpg', '.jpeg', '.png'} for item in sources):
        raise ValueError('sources 必须是受支持的照片格式')
    if mode == 'combined':
        base = _file(payload['base'], 'base')
        base_files = [base]
        base_text = str(base)
    else:
        base = Path(payload['base']).expanduser().resolve()
        listed = payload.get('bases', [])
        if listed:
            base_files = [_file(value, 'bases') for value in listed]
            if len({item.parent for item in base_files}) != 1:
                raise ValueError('bases 必须在同一文件夹')
            base_text = str(base_files[0].parent)
        elif base.is_dir():
            base_files = [item for item in base.iterdir() if item.is_file()
                          and item.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}]
            base_text = str(base)
        else:
            base_files = [_file(str(base), 'base')]
            base_text = str(base)
        by_stem = {item.stem.casefold(): item for item in base_files}
        if len(by_stem) != len(base_files):
            raise ValueError('同名底图存在多个格式，请用 bases 明确选择一种')
        if any(item.stem.casefold() not in by_stem for item in sources):
            raise ValueError('分别输出模式缺少与 source 同名的底图')
    supplied = payload.get('strokes', {})
    if not isinstance(supplied, dict):
        raise ValueError('strokes 必须是按 source 路径索引的对象')
    marks = {}
    for key, value in supplied.items():
        normalized = str(Path(key).expanduser().resolve())
        if normalized in marks:
            raise ValueError('strokes 包含规范化后重复的 source 路径')
        marks[normalized] = value
    if set(marks) - {str(item) for item in sources}:
        raise ValueError('strokes 的键必须是完整 source 路径')
    handoff_path = _file(payload['screening_handoff'], 'screening_handoff') if payload.get('screening_handoff') else None
    if marks and handoff_path:
        raise ValueError('strokes 与 screening_handoff 只能选一种')
    if handoff_path:
        handoff = json.loads(handoff_path.read_text(encoding='utf-8'))
        if handoff.get('format') != 'meteor-screening-handoff-v1':
            raise ValueError('无效的筛选交接文件')
        items = handoff.get('confirmed_tracks', {}).get('items', [])
        for source in sources:
            matched = [item for item in items if
                       Path(item.get('source_path', '')).expanduser().resolve() == source or
                       Path(item.get('source_name', '')).stem.casefold() == source.stem.casefold()]
            if len(matched) > 1:
                raise ValueError(f'交接轨迹匹配多张照片：{source.name}')
            if len(matched) == 1:
                width, height, *_rest = image_info(source)
                marks[str(source)] = [asdict(item) for item in alignment_tracks_to_strokes(
                    matched[0].get('tracks', []), width, height)]
    decoded = {str(source): [asdict(_stroke(item)) for item in marks.get(str(source), [])]
               for source in sources}
    original_sources = {str(item): str(item) for item in sources}
    for key, value in payload.get('original_sources', {}).items():
        normalized = str(Path(key).expanduser().resolve())
        if normalized not in decoded:
            raise ValueError(f'original_sources 含未知 source：{key}')
        original_sources[normalized] = str(_file(value, 'original_sources'))
    statuses = {}
    for key, value in payload.get('alignment_statuses', {}).items():
        normalized = str(Path(key).expanduser().resolve())
        if normalized not in decoded or not isinstance(value, str):
            raise ValueError(f'alignment_statuses 无效：{key}')
        statuses[normalized] = value
    for key, mode_value in payload.get('source_modes', {}).items():
        normalized = str(Path(key).expanduser().resolve())
        if normalized not in decoded or mode_value not in ('aligned', 'original'):
            raise ValueError(f'source_modes 无效：{key}')
        for item in decoded[normalized]:
            item['source_mode'] = mode_value
    output = payload['output_dir']
    data = {'version': PROJECT_VERSION, 'source_dir': str(sources[0].parent),
            'screening_source_paths': [str(item) for item in sources],
            'explicit_source_paths': len({item.parent for item in sources}) > 1,
            'explicit_source_root': str(sources[0].parent),
            'screening_reviews': {}, 'base_dir': base_text,
            'base_files': [str(item) for item in base_files],
            'output_mode': mode, 'output_dir': str(Path(output).expanduser().resolve()),
            'adjustment_defaults': {'match_exposure': True, 'curve_enabled': False,
                'curve_shadows': 15, 'curve_highlights': 25, 'preserve_brightness': True,
                'meteor_brightness': 100, 'background_cleanup': 70, 'auto_optimize': True},
            'image_adjustments': {}, 'blend_mode': '滤色', 'export_tiff': True,
            'original_sources': original_sources, 'alignment_statuses': statuses,
            'candidates': {}, 'strokes': decoded}
    return _save_copy(data, output, [*base_files, *sources,
        *([handoff_path] if handoff_path else [])], '合成项目')


def compose_single_photo(payload):
    """One-image 16-bit composition used by the small photo CLI workflow."""
    from meteor_composer_core import (Stroke, read_image, to_uint16, compose_meteor_objects,
        atomic_write_tiff, alignment_tracks_to_strokes)
    base_path = _file(payload['base'], 'base')
    source_path = _file(payload['source'], 'source')
    base = to_uint16(read_image(base_path))
    source = to_uint16(read_image(source_path))
    if base.shape != source.shape:
        raise ValueError('底图与流星素材尺寸必须一致；请先执行 photo.align')
    entries = payload.get('strokes', [])
    if not isinstance(entries, list) or (entries and payload.get('screening_handoff')):
        raise ValueError('strokes 必须是数组，且与 screening_handoff 只能选一种')
    if not entries and not payload.get('screening_handoff'):
        raise ValueError('至少需要一条明确轨迹')
    strokes = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError('笔画必须是对象')
        points = item.get('points', [])
        if not isinstance(points, list) or any(
            not isinstance(point, (list, tuple)) or len(point) != 2 or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1
                for value in point) for point in points):
            raise ValueError('photo.compose 轨迹坐标需在 0–1 内')
        stroke = _stroke({'points': points, 'width': item.get('width', 12),
                          'feather': item.get('feather', 6), 'locked': True})
        strokes.append(stroke)
    handoff_path = None
    if payload.get('screening_handoff'):
        handoff_path = _file(payload['screening_handoff'], 'screening_handoff')
        handoff = json.loads(handoff_path.read_text(encoding='utf-8'))
        if handoff.get('format') != 'meteor-screening-handoff-v1':
            raise ValueError('不支持的筛选交接格式')
        matches = [item for item in handoff.get('confirmed_tracks', {}).get('items', [])
                   if Path(item.get('source_path', '')).resolve() == source_path or
                      Path(item.get('source_name', '')).stem.casefold() == source_path.stem.casefold()]
        if len(matches) != 1:
            raise ValueError('交接文件中必须恰好有一组对应的已确认轨迹')
        strokes = alignment_tracks_to_strokes(matches[0].get('tracks', []), base.shape[1], base.shape[0])
        if not strokes:
            raise ValueError('交接文件没有已确认轨迹')
    blend = {'screen': '滤色', 'add': '线性减淡（添加）'}.get(payload.get('blend_mode', 'screen'))
    if blend is None:
        raise ValueError('blend_mode 必须是 screen 或 add')
    result, _mask = compose_meteor_objects(source, base, strokes,
        match_exposure=True, curve_enabled=False, curve_shadows=0, curve_highlights=0,
        blend_mode=blend)
    output = new_output_dir(payload['output_dir'], [base_path, source_path,
        *([handoff_path] if handoff_path else [])], '流星合成')
    destination = output / 'composite_16bit.tif'
    atomic_write_tiff(destination, result)
    return {'output_dir': str(output), 'result_path': str(destination),
            'width': int(result.shape[1]), 'height': int(result.shape[0]),
            'bit_depth': 16, 'strokes': len(strokes)}


def inspect(payload):
    path, data = _load(payload['project_path'])
    marks = data['strokes']
    def row(index, item):
        return {'index': index, 'points': item.get('points', []),
                'auto_score': item.get('auto_score'), 'locked': bool(item.get('locked', False)),
                'erase': bool(item.get('erase', False)),
                'source_mode': item.get('source_mode', 'aligned'),
                'width': item.get('width'), 'feather': item.get('feather'),
                'brightness_override': item.get('brightness_override'),
                'background_cleanup_override': item.get('background_cleanup_override'),
                'blend_mode_override': item.get('blend_mode_override'),
                'transform': {key: item.get(key, default) for key, default in
                    (('offset_x', 0), ('offset_y', 0), ('rotation', 0),
                     ('length_scale', 1), ('width_scale', 1))}}
    return {'project_path': str(path), 'version': data.get('version'),
            'output_mode': data.get('output_mode', 'combined'),
            'base_dir': data['base_dir'], 'source_dir': data['source_dir'],
            'sources': [{'path': key, 'strokes': [row(i, item) for i, item in enumerate(values)],
                         'candidates': [row(i, item) for i, item in enumerate(
                             data.get('candidates', {}).get(key, []))]}
                        for key, values in marks.items()],
            'strokes': sum(len(value) for value in marks.values())}


_EDITABLE = {'brightness_override', 'background_cleanup_override', 'saturation_override',
             'preserve_brightness_override', 'match_exposure_override', 'blend_mode_override',
             'feather', 'width', 'opacity', 'offset_x', 'offset_y', 'rotation',
             'length_scale', 'width_scale', 'source_mode', 'star_removal', 'mask_choke',
             'locked', 'auto_blend_enabled', 'auto_strength', 'auto_black_point',
             'auto_cleanup', 'auto_brightness', 'auto_feather', 'black_point_override'}

_NUMBER_LIMITS = {
    'brightness_override': (0, 500), 'background_cleanup_override': (0, 100),
    'saturation_override': (0, 300), 'opacity': (0, 1),
    'offset_x': (-5, 5), 'offset_y': (-5, 5), 'rotation': (-360, 360),
    'length_scale': (.05, 20), 'width_scale': (.05, 20),
    'star_removal': (0, 100), 'mask_choke': (0, 100),
    'auto_black_point': (0, 255), 'auto_cleanup': (0, 100),
    'auto_brightness': (0, 500), 'black_point_override': (0, 255),
}
_NULLABLE = {'brightness_override', 'background_cleanup_override', 'saturation_override',
             'preserve_brightness_override', 'match_exposure_override', 'blend_mode_override',
             'auto_black_point', 'auto_cleanup', 'auto_brightness', 'auto_feather',
             'black_point_override'}


def _validate_changes(changes):
    for key, value in changes.items():
        if key not in _EDITABLE:
            raise ValueError(f'不支持的单颗字段：{key}')
        if value is None and key in _NULLABLE:
            continue
        if key in _NUMBER_LIMITS:
            lower, upper = _NUMBER_LIMITS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f'{key} 超出 {lower}–{upper} 范围')
        elif key in {'width', 'feather', 'auto_feather'}:
            if isinstance(value, bool) or not isinstance(value, int) or not (0 if key != 'width' else 1) <= value <= 1000:
                raise ValueError(f'{key} 必须是有效像素整数')
        elif key in {'locked', 'auto_blend_enabled', 'preserve_brightness_override', 'match_exposure_override'}:
            if not isinstance(value, bool):
                raise ValueError(f'{key} 必须是布尔值')
        elif key == 'source_mode' and value not in ('aligned', 'original'):
            raise ValueError('source_mode 仅支持 aligned/original')
        elif key == 'blend_mode_override' and value not in ('滤色', '线性减淡（添加）'):
            raise ValueError('blend_mode_override 无效')
        elif key == 'auto_strength' and value not in ('保守', '标准', '强力'):
            raise ValueError('auto_strength 无效')


def edit(payload):
    path, data = _load(payload['project_path'])
    source = str(_file(payload['source'], 'source'))
    entries = data['strokes'].get(source)
    if entries is None:
        raise ValueError('source 不在项目中')
    action = payload['action']
    if action == 'add':
        added = asdict(_stroke(payload['stroke']))
        if added.get('source_mode') == 'original' and source not in data.get('original_sources', {}):
            raise ValueError('该素材没有可用的原始来源')
        entries.append(added)
        index = len(entries) - 1
    elif action == 'lock_candidate':
        index = payload.get('index')
        candidates = data.get('candidates', {}).get(source, [])
        if not isinstance(index, int) or not 0 <= index < len(candidates):
            raise ValueError('候选 index 不存在')
        mark = {**candidates[index], 'locked': True}
        if mark.get('source_mode') == 'original' and source not in data.get('original_sources', {}):
            raise ValueError('该素材没有可用的原始来源')
        if any(item.get('points') == mark.get('points') and
               item.get('source_mode', 'aligned') == mark.get('source_mode', 'aligned')
               for item in entries):
            raise ValueError('该候选已加入蒙版')
        entries.append(asdict(_stroke(mark)))
        index = len(entries) - 1
    else:
        index = payload.get('index')
        if not isinstance(index, int) or not 0 <= index < len(entries):
            raise ValueError('无效的笔画 index')
        if action == 'delete':
            entries.pop(index)
        elif action == 'set':
            changes = payload.get('changes')
            if not isinstance(changes, dict) or not changes or set(changes) - _EDITABLE:
                raise ValueError('changes 为空或包含不支持的字段')
            _validate_changes(changes)
            candidate = {**entries[index], **changes}
            if candidate.get('source_mode') not in ('aligned', 'original'):
                raise ValueError('source_mode 仅支持 aligned/original')
            if candidate.get('blend_mode_override') not in (None, '滤色', '线性减淡（添加）'):
                raise ValueError('blend_mode_override 无效')
            if candidate.get('source_mode') == 'original' and source not in data.get('original_sources', {}):
                raise ValueError('该素材没有可用的原始来源')
            entries[index] = asdict(_stroke(candidate))
        else:
            raise ValueError('未知 action')
    result = _save_copy(data, payload['output_dir'], [path, _file(source, 'source')], '合成编辑')
    return {**result, 'source': source, 'index': index, 'action': action}


def detect(payload):
    from meteor_composer_core import (read_image_for_preview, detection_preview, place_source_on_canvas,
                                 analyze_composite_candidates, load_meteor_ranker)
    path, data = _load(payload['project_path'])
    source = str(_file(payload['source'], 'source'))
    pairs = _pairings(data)
    if source not in pairs:
        raise ValueError('source 不在项目中')
    mode = payload.get('source_mode', 'aligned')
    if mode not in ('aligned', 'original'):
        raise ValueError('source_mode 仅支持 aligned/original')
    actual = _file(data.get('original_sources', {}).get(source, source) if mode == 'original' else source,
                   'source')
    if mode == 'original' and source not in data.get('original_sources', {}):
        raise ValueError('该素材没有可用的原始来源')
    base_preview, base_scale = detection_preview(read_image_for_preview(pairs[source]))
    source_preview, _ = detection_preview(read_image_for_preview(actual))
    if source_preview.shape != base_preview.shape:
        source_preview = place_source_on_canvas(source_preview, base_preview.shape[0], base_preview.shape[1])
    candidates, planes = analyze_composite_candidates(
        source_preview, base_preview, base_scale, load_meteor_ranker(), mode,
    )
    data.setdefault('candidates', {})[source] = [asdict(item) for item in candidates]
    result = _save_copy(data, payload['output_dir'], [path, _file(source, 'source'), actual, pairs[source]], '合成候选')
    return {**result, 'source': source, 'candidates': len(candidates), 'plane_count': planes,
            'note': '仅提出候选；原有锁定蒙版保持不变。使用 composite.edit 的 lock_candidate 明确加入。'}


def threshold(payload):
    from meteor_composer_core import (
        Stroke, select_candidate_strokes, CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX,
    )
    path, data = _load(payload['project_path'])
    source = str(_file(payload['source'], 'source'))
    if source not in data['strokes']:
        raise ValueError('source 不在项目中')
    score = payload['score_cutoff']
    if (isinstance(score, bool) or not isinstance(score, int)
            or not CANDIDATE_SCORE_MIN <= score <= CANDIDATE_SCORE_MAX):
        raise ValueError(f'score_cutoff 必须在 {CANDIDATE_SCORE_MIN}–{CANDIDATE_SCORE_MAX}')
    known = {item.name for item in fields(Stroke)}
    def decode(items):
        return [Stroke(**{name: value for name, value in item.items() if name in known})
                for item in items]
    selected = select_candidate_strokes(
        decode(data['strokes'][source]),
        decode(data.get('candidates', {}).get(source, [])), score,
        data.get('screening_reviews', {}).get(source, {}),
    )
    data['strokes'][source] = [asdict(item) for item in selected]
    data.setdefault('candidate_thresholds', {})[source] = score
    result = _save_copy(data, payload['output_dir'], [path, _file(source, 'source')], '候选阈值')
    return {**result, 'source': source, 'strokes': len(selected), 'score_cutoff': score}


def optimize(payload):
    from meteor_composer_core import (Stroke, read_image_for_preview, to_uint16, place_source_on_canvas,
                                 analyze_meteor_blend_parameters,
                                 normalized_source_mode, apply_auto_blend_parameters)
    path, data = _load(payload['project_path'])
    pairs = _pairings(data)
    source_filter = str(_file(payload['source'], 'source')) if payload.get('source') else None
    if source_filter and source_filter not in pairs:
        raise ValueError('source 不在项目中')
    index_filter = payload.get('index')
    if index_filter is not None and (not isinstance(index_filter, int) or source_filter is None):
        raise ValueError('index 需要同时指定 source')
    strength = payload.get('strength', '标准')
    if strength not in ('保守', '标准', '强力'):
        raise ValueError('strength 仅支持 保守/标准/强力')
    applied = 0
    inputs = [path]
    for source, base_path in pairs.items():
        if source_filter and source != source_filter:
            continue
        values = data['strokes'].get(source, [])
        indices = [index_filter] if index_filter is not None else range(len(values))
        base = to_uint16(read_image_for_preview(base_path))
        actual_cache = {}
        for index in indices:
            if not 0 <= index < len(values):
                raise ValueError('无效的流星 index')
            if values[index].get('erase') or not values[index].get('points'):
                continue
            stroke = _stroke(values[index])
            mode = normalized_source_mode(stroke)
            if mode == 'original' and source not in data.get('original_sources', {}):
                raise ValueError('该素材没有可用的原始来源')
            actual_path = _file(data.get('original_sources', {}).get(source, source)
                                if mode == 'original' else source, 'source')
            if mode not in actual_cache:
                image = to_uint16(read_image_for_preview(actual_path))
                actual_cache[mode] = (place_source_on_canvas(image, base.shape[0], base.shape[1])
                                      if image.shape[:2] != base.shape[:2] else image)
            group = [ _stroke(item) for item in values
                     if stroke.group_id and item.get('group_id') == stroke.group_id and not item.get('erase')]
            parameters = analyze_meteor_blend_parameters(actual_cache[mode], base, stroke,
                                                          strength, group or [stroke])
            member_indices = ([i for i, item in enumerate(values) if item.get('group_id') == stroke.group_id]
                              if stroke.group_id else [index])
            feather_factor = int(parameters['feather']) / max(1, stroke.feather)
            for member_index in member_indices:
                member = _stroke(values[member_index])
                proposal = (int(round(max(1, member.feather) * feather_factor))
                            if len(member_indices) > 1 else int(parameters['feather']))
                apply_auto_blend_parameters(member, parameters, proposal)
                values[member_index] = asdict(member)
            applied += 1
            inputs.append(actual_path)
        inputs.append(base_path)
    if applied == 0:
        raise ValueError('没有可优化的流星')
    result = _save_copy(data, payload['output_dir'], inputs, '合成优化')
    return {**result, 'optimized': applied}


def _pairings(data):
    mode = data.get('output_mode', 'combined')
    base_text = data['base_dir']
    sources = _sources(data)
    if mode not in ('combined', 'separate'):
        raise ValueError('output_mode 无效')
    if mode == 'combined':
        base = _file(base_text, 'base_dir')
        return {str(source): base for source in sources}
    base = Path(base_text).expanduser().resolve()
    choices = [Path(item).expanduser().resolve() for item in data.get('base_files', [])]
    if base.is_dir() and not choices:
        choices = [item for item in base.iterdir() if item.is_file()]
    indexed = {item.stem.casefold(): item for item in choices}
    pairs = {}
    for source in sources:
        match = indexed.get(source.stem.casefold())
        if match is None:
            raise ValueError(f'缺少同名底图：{source.name}')
        pairs[str(source)] = _file(str(match), 'base')
    return pairs


def render(payload, *, preview=False):
    from meteor_composer_core import (export_composite_layers, Stroke, image_info,
                                 strokes_for_composite_crop)
    from meteor_composite_workflow_core import usable_mark
    path, data = _load(payload['project_path'])
    pairs = _pairings(data)
    known = {item.name for item in fields(Stroke)}
    marked = {}
    for key, values in data['strokes'].items():
        if key not in pairs:
            continue
        strokes = [Stroke(**{name: value for name, value in item.items() if name in known})
                   for item in values]
        if any(item.source_mode == 'original' for item in strokes) and key not in data.get('original_sources', {}):
            raise ValueError(f'该素材没有可用的原始来源：{key}')
        if any(usable_mark(item) for item in strokes):
            marked[Path(key)] = strokes
    if not marked:
        raise ValueError('项目中没有可合成的流星标记')
    pending = []
    for source_path, strokes in marked.items():
        width, height, *_rest = image_info(pairs[str(source_path)])
        for index, stroke in enumerate(strokes):
            if not stroke.erase and stroke.points and strokes_for_composite_crop(
                [stroke], width, height, bool(data.get('adjustment_defaults', {}).get('auto_optimize', True))
            ) is None:
                pending.append({'source': str(source_path), 'index': index,
                                'reason': '画面外或无有效蒙版范围；请移动、切换原始来源或删除'})
    originals = {key: _file(value, 'original_sources')
                 for key, value in data.get('original_sources', {}).items() if key in pairs}
    inputs = [path, *marked, *pairs.values(), *originals.values()]
    parent = output_parent(payload['output_dir'], inputs)
    defaults = {'match_exposure': bool(data.get('match_exposure', False)),
                'curve_enabled': bool(data.get('curve_enabled', False)),
                'curve_shadows': float(data.get('curve_shadows', 15)),
                'curve_highlights': float(data.get('curve_highlights', 25)),
                'preserve_brightness': bool(data.get('preserve_brightness', True)),
                'meteor_brightness': float(data.get('meteor_brightness', 100)),
                'background_cleanup': float(data.get('background_cleanup', 70)),
                'auto_optimize': bool(data.get('auto_optimize', True))}
    defaults.update(data.get('adjustment_defaults', {}))
    _status, folder, count, *_rest = export_composite_layers(parent, marked, pairs,
        data.get('image_adjustments', {}), defaults, not preview, False,
        data.get('blend_mode', '滤色'), originals,
        data.get('output_mode', 'combined'), float(data.get('base_exposure_ev', 0)))
    report = folder / 'processing_report.json'
    manifest = json.loads(report.read_text(encoding='utf-8'))
    outputs = manifest.get('final_outputs') or [path for item in manifest['items'] for path in item['outputs']]
    return {'output_dir': str(folder.resolve()), 'result_path': str(report.resolve()),
            'outputs': outputs, 'photos': count, 'preview': preview,
            'pending_out_of_frame': pending}


def preview(payload):
    return render(payload, preview=True)


def export(payload):
    return render(payload, preview=False)


def _learning_inputs(payload):
    from meteor_composer_core import learning_toolkit
    path, data = _load(payload['project_path'])
    pairs = _pairings(data)
    marked = {}
    for key, values in data['strokes'].items():
        explicit = [value for value in values if value.get('erase') or value.get('locked')
                    or value.get('auto_score') is None]
        if explicit and key in pairs:
            marked[Path(key)] = [_stroke(item) for item in explicit]
    feedback_path = (_file(payload['screening_feedback'], 'screening_feedback')
                     if payload.get('screening_feedback') else None)
    toolkit = learning_toolkit(feedback_path)
    return path, marked, pairs, toolkit, feedback_path


def feedback(payload):
    from meteor_learning import build_feedback_dataset, build_screening_feedback_dataset
    path, marked, pairs, toolkit, feedback_path = _learning_inputs(payload)
    masks = build_feedback_dataset(marked, pairs, toolkit, lambda *_args: None)
    screening = build_screening_feedback_dataset(toolkit)
    summary = {'format': 'meteor-composite-feedback-summary-v1',
        'mask_positive': int(masks['y'].sum()), 'mask_samples': int(len(masks['y'])),
        'explicit_screening_samples': int(len(screening['y'])),
        'explicit_screening_positive': int(screening['y'].sum()),
        'eligible_for_training': (len(masks['y']) + len(screening['y']) >= 30 and
            0 < int(masks['y'].sum() + screening['y'].sum()) < len(masks['y']) + len(screening['y']))}
    folder = new_output_dir(payload['output_dir'], [path, *marked, *pairs.values(),
        *([feedback_path] if feedback_path else [])], '合成反馈')
    result_path = folder / 'feedback_summary.json'
    result_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'output_dir': str(folder), 'result_path': str(result_path), **summary}


def learn(payload):
    from meteor_learning import learn_from_feedback
    from meteor_composer_core import bundled_resource_path
    path, marked, pairs, toolkit, feedback_path = _learning_inputs(payload)
    model_path = bundled_resource_path('meteor_ranker.json')
    dataset_path = bundled_resource_path('candidate_dataset.npz')
    if not model_path.is_file() or not dataset_path.is_file():
        raise ValueError('安装包缺少基础模型或训练数据')
    model = json.loads(model_path.read_text(encoding='utf-8'))
    folder = new_output_dir(payload['output_dir'], [path, *marked, *pairs.values(),
        *([feedback_path] if feedback_path else [])], '合成训练')
    report = learn_from_feedback(marked, pairs, toolkit, dataset_path, model,
        folder / 'meteor_ranker.json', lambda *_args: None, folder / 'candidate_dataset.npz')
    result_path = folder / 'training_report.json'
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'output_dir': str(folder), 'result_path': str(result_path), 'report': report}


