"""Discoverable command schemas for the Tk-free compositor project service."""
from __future__ import annotations

from meteor_composer_project import (
    create, inspect, edit, detect, threshold, optimize, preview, export, feedback, learn,
    _EDITABLE, _NUMBER_LIMITS, _NULLABLE,
)
from meteor_composer_core import CANDIDATE_SCORE_MIN, CANDIDATE_SCORE_MAX
from panorama_composite import cli_create as panorama_create, cli_inspect as panorama_inspect
from panorama_composite import cli_append as panorama_append
from panorama_composite import cli_attach as panorama_attach, cli_export as panorama_export
from panorama_composite import cli_edit as panorama_edit
from panorama_composite import cli_preview_roi as panorama_preview_roi

S = {'type': 'string'}
def schema(properties, required):
    return {'type': 'object', 'properties': properties, 'required': required,
            'additionalProperties': False}


PROJECT = schema({'project_path': S}, ['project_path'])
RENDER = schema({'project_path': S, 'output_dir': S}, ['project_path', 'output_dir'])
def bounded(lower, upper, nullable=False):
    return {'type': ['number', 'null'] if nullable else 'number',
            'minimum': lower, 'maximum': upper}


EDIT_PROPERTIES = {key: bounded(*bounds, nullable=key in _NULLABLE)
                   for key, bounds in _NUMBER_LIMITS.items()}
EDIT_PROPERTIES.update({
    'width': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
    'feather': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
    'auto_feather': {'type': ['integer', 'null'], 'minimum': 0, 'maximum': 1000},
    'locked': {'type': 'boolean'}, 'auto_blend_enabled': {'type': 'boolean'},
    'preserve_brightness_override': {'type': ['boolean', 'null']},
    'match_exposure_override': {'type': ['boolean', 'null']},
    'source_mode': {'type': 'string', 'enum': ['aligned', 'original']},
    'blend_mode_override': {'type': ['string', 'null'],
                            'enum': [None, '滤色', '线性减淡（添加）']},
    'auto_strength': {'type': 'string', 'enum': ['保守', '标准', '强力']},
})
STROKE = schema({'points': {'type': 'array', 'minItems': 2,
    'items': {'type': 'array', 'items': {'type': 'number', 'minimum': -5, 'maximum': 5},
              'minItems': 2, 'maxItems': 2}}, **EDIT_PROPERTIES}, ['points', 'width'])
COMMANDS = {
    'panorama.create': {'summary': '从同夜已确认 RAW 轨迹 CSV 和 PTGui 银拱建立分块合成项目',
        'schema': schema({'selection_csv': S, 'night': S, 'base': S,
            'output_dir': S, 'ids': {'type': 'array', 'items': S},
            'groups': {'type': 'array', 'items': S}},
            ['selection_csv', 'night', 'base', 'output_dir']), 'run': panorama_create},
    'panorama.append': {'summary': '从同夜已确认轨迹 CSV 追加轨迹到银拱项目副本，保留已有对齐和编辑',
        'schema': schema({'project_path': S, 'selection_csv': S, 'output_dir': S,
            'ids': {'type': 'array', 'items': S}, 'groups': {'type': 'array', 'items': S}},
            ['project_path', 'selection_csv', 'output_dir']), 'run': panorama_append},
    'panorama.inspect': {'summary': '检查银拱项目的同夜轨迹、锚星、对齐和待处理状态',
        'schema': PROJECT, 'run': panorama_inspect},
    'panorama.attach': {'summary': '把原 RAW 星点投影结果接入可编辑银拱项目副本',
        'schema': schema({'project_path': S, 'alignment_manifest': S, 'output_dir': S},
                         ['project_path', 'alignment_manifest', 'output_dir']), 'run': panorama_attach},
    'panorama.edit': {'summary': '另存银拱项目：全部流星 EV、逐颗曝光/蒙版/启停、可见性确认或亮星锚点',
        'schema': schema({'project_path': S, 'output_dir': S,
            'action': {'type': 'string', 'enum': ['global_exposure', 'set', 'confirm_visible', 'set_anchors']},
            'global_exposure_ev': bounded(-8, 8), 'track_id': S,
            'track_ids': {'type': 'array', 'items': S, 'minItems': 1},
            'changes': schema({'enabled': {'type': 'boolean'},
                'mask_width_px': bounded(.5, 1000), 'feather_px': bounded(0, 1000),
                'exposure_ev': bounded(-8, 8), 'star_removal': bounded(0, 100),
                'blend_mode': {'type': 'string', 'enum': ['screen', 'add']},
                'target_endpoints_xy': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                    'items': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                              'items': {'type': 'number'}}}}, []),
            'anchors': {'type': 'array', 'items': schema({
                'name': S, 'ra_deg': bounded(0, 360), 'dec_deg': bounded(-90, 90),
                'x': {'type': 'number'}, 'y': {'type': 'number'}},
                ['name', 'ra_deg', 'dec_deg', 'x', 'y'])}},
            ['project_path', 'output_dir', 'action']), 'run': panorama_edit},
    'panorama.export': {'summary': '从原 RAW 稀疏投影和原银拱 TIFF 分块导出 RGBA16、ICC、来源标注',
        'schema': schema({'project_path': S, 'output_dir': S,
            'export_meteor_layer': {'type': 'boolean'}}, ['project_path', 'output_dir']),
        'run': panorama_export},
    'panorama.preview_roi': {'summary': '从原 RAW 按正式融合链计算目标区域 1:1 预览与局部 16 位 TIFF',
        'schema': schema({'project_path': S, 'output_dir': S,
            'box': {'type': 'array', 'items': {'type': 'integer'},
                    'minItems': 4, 'maxItems': 4}},
            ['project_path', 'output_dir', 'box']), 'run': panorama_preview_roi},
    'composite.create': {'summary': '从底图、流星照片与明确轨迹建立桌面可打开项目',
        'schema': schema({'base': S, 'sources': {'type': 'array', 'items': S, 'minItems': 1},
            'output_dir': S, 'strokes': {'type': 'object', 'additionalProperties':
                {'type': 'array', 'items': STROKE}}, 'screening_handoff': S,
            'output_mode': {'type': 'string', 'enum': ['combined', 'separate']},
            'bases': {'type': 'array', 'items': S},
            'original_sources': {'type': 'object', 'additionalProperties': S},
            'source_modes': {'type': 'object', 'additionalProperties':
                {'type': 'string', 'enum': ['aligned', 'original']}},
            'alignment_statuses': {'type': 'object', 'additionalProperties': S}},
            ['base', 'sources', 'output_dir']), 'run': create},
    'composite.inspect': {'summary': '无窗口检查项目、素材和标记',
        'schema': PROJECT, 'run': inspect},
    'composite.edit': {'summary': '增删笔画、锁定候选或修改单颗融合与变换，另存项目副本',
        'schema': schema({'project_path': S, 'source': S, 'output_dir': S,
            'action': {'type': 'string', 'enum': ['add', 'delete', 'set', 'lock_candidate']},
            'index': {'type': 'integer', 'minimum': 0}, 'stroke': STROKE,
            'changes': schema(EDIT_PROPERTIES, [])},
            ['project_path', 'source', 'output_dir', 'action']), 'run': edit},
    'composite.detect': {'summary': '用桌面同一检测服务分析一张素材的候选，保留原蒙版',
        'schema': schema({'project_path': S, 'source': S, 'output_dir': S,
            'source_mode': {'type': 'string', 'enum': ['aligned', 'original']}},
            ['project_path', 'source', 'output_dir']), 'run': detect},
    'composite.threshold': {'summary': '按分数从候选生成自动蒙版，保留手绘和锁定笔画',
        'schema': schema({'project_path': S, 'source': S, 'output_dir': S,
            'score_cutoff': {'type': 'integer', 'minimum': CANDIDATE_SCORE_MIN,
                             'maximum': CANDIDATE_SCORE_MAX}},
            ['project_path', 'source', 'output_dir', 'score_cutoff']), 'run': threshold},
    'composite.optimize': {'summary': '按照片或单颗测量实际 16 位融合参数，另存项目副本',
        'schema': schema({'project_path': S, 'output_dir': S, 'source': S,
            'index': {'type': 'integer', 'minimum': 0},
            'strength': {'type': 'string', 'enum': ['保守', '标准', '强力']}},
            ['project_path', 'output_dir']), 'run': optimize},
    'composite.preview': {'summary': '按项目实际 16 位合成链生成无标记及来源标注 JPG 预览',
        'schema': RENDER, 'run': preview},
    'composite.export': {'summary': '按项目实际 16 位合成链导出 TIFF、JPG、来源标注及蒙版',
        'schema': RENDER, 'run': export},
    'composite.feedback': {'summary': '只统计明确笔画和显式候选判断形成的学习样本',
        'schema': schema({'project_path': S, 'output_dir': S, 'screening_feedback': S},
            ['project_path', 'output_dir']), 'run': feedback},
    'composite.learn': {'summary': '用明确反馈训练独立模型副本，绝不写个人配置',
        'schema': schema({'project_path': S, 'output_dir': S, 'screening_feedback': S},
            ['project_path', 'output_dir']), 'run': learn},
}
