"""The headless registry and processing services must not import window code."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class NoTkCliTests(unittest.TestCase):
    def test_headless_import_guard_and_full_registry(self):
        code = '''
import builtins, json, sys, tempfile
from pathlib import Path
import numpy as np, tifffile
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    root = name.split('.')[0]
    if root in {'tkinter', 'toolbox', 'meteor_composer'} or root.endswith('_workspace'):
        raise AssertionError('window import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
import software_registry, ptgui_pipeline, meteor_composer_core
import laboratory, light_pollution, white_balance, meteor_cli
names = meteor_cli._commands()
assert len(names) >= 44, len(names)
assert 'photo.align' in names and 'workflow.run' in names
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    original = root / 'input'; original.mkdir()
    source = original / 'sample.tif'
    tifffile.imwrite(source, np.full((48, 64, 3), 12000, np.uint16), photometric='rgb')
    output = root / 'output'
    metrics = names['laboratory.metrics']['run']({'source': str(source)})
    assert metrics['metrics']['width'] == 64
    balance = names['color.white_balance']['run']({'source': str(source), 'output_dir': str(output)})
    assert Path(balance['result_path']).is_file()
    manifest = root / 'alignment_manifest.json'
    manifest.write_text(json.dumps({'project_dir': str(root), 'base_layer': str(source),
        'items': [{'source': str(source), 'output_layer': str(source),
                   'status': '已输出（原始状态）'}]}, ensure_ascii=False), encoding='utf-8')
    inspected = names['photo.alignment.inspect']['run']({'manifest_path': str(manifest)})
    assert inspected['items'][0]['source_mode'] == 'original'
assert 'tkinter' not in sys.modules
print(json.dumps({'commands':len(names), 'tk_loaded':False}))
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).parent,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"tk_loaded": false', result.stdout.lower())

    def test_registry_keeps_desktop_alias_and_explicit_choice(self):
        from software_registry import SoftwareRegistry
        from toolbox import SoftwareRegistry as DesktopRegistry
        from output_paths import output_parent, new_output_dir
        from meteor_cli_common import output_parent as CliOutputParent
        from meteor_cli_common import new_output_dir as CliNewOutputDir
        from build_windows import HIDDEN_IMPORTS
        self.assertIs(DesktopRegistry, SoftwareRegistry)
        self.assertIs(CliOutputParent, output_parent)
        self.assertIs(CliNewOutputDir, new_output_dir)
        self.assertIn('software_registry', HIDDEN_IMPORTS)
        self.assertIn('output_paths', HIDDEN_IMPORTS)
        with tempfile.TemporaryDirectory() as temporary:
            registry = SoftwareRegistry(Path(temporary) / 'software.json')
            registry.save('siril', sys.executable)
            self.assertEqual(registry.resolve('siril'), Path(sys.executable))
            registry.save('siril', '')
            self.assertEqual(registry.paths['siril'], '')


if __name__ == '__main__':
    unittest.main()
