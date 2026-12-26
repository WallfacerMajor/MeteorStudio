"""Compare optimized local float32 math with immutable R12, including 16-bit bytes."""
import importlib.util
import json
from pathlib import Path

import numpy as np

import engine


ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT/'dist-20261203-star-component-r12'/'StarReductionCompare'/'source'/'engine.py'
spec = importlib.util.spec_from_file_location('frozen_r12_engine', FROZEN)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def compare(original, background, amount):
    original_before = original.copy()
    background_before = background.copy()
    with np.errstate(all='ignore'):
        old = legacy.reduce_local(original, background, amount)
        new = engine.reduce_local(original, background, amount)
    assert np.array_equal(old, new, equal_nan=True), (original.dtype, background.dtype, amount)
    assert np.array_equal(original, original_before, equal_nan=True)
    assert np.array_equal(background, background_before, equal_nan=True)
    with np.errstate(all='ignore'):
        old16 = np.rint(np.clip(old, 0, 1)*65535).astype(np.uint16)
        new16 = np.rint(np.clip(new, 0, 1)*65535).astype(np.uint16)
    assert old16.tobytes() == new16.tobytes()


def main():
    rng = np.random.default_rng(13013)
    original = rng.uniform(-.25, 1.25, (67, 73, 3)).astype(np.float32)
    background = rng.uniform(-.4, 1.4, (67, 73, 3)).astype(np.float32)
    original[1, 2] = [0, .5, 1]
    original[3, 4] = [np.nan, .2, .7]
    original[5, 6] = [np.inf, -.2, 0]
    checked = []
    for name, source, base in (
        ('float32_interleaved', original, background),
        ('float32_planar', np.ascontiguousarray(original.transpose(2, 0, 1)).transpose(1, 2, 0),
         np.ascontiguousarray(background.transpose(2, 0, 1)).transpose(1, 2, 0)),
        ('float64', original.astype(np.float64), background.astype(np.float64)),
        ('float16', original.astype(np.float16), background.astype(np.float16)),
        ('mixed_float32_64', original, background.astype(np.float64)),
        ('broadcast_shapes', original, background[:1]),
    ):
        for amount in (0, .55, .92424242, 1):
            compare(source, base, amount)
        checked.append(name)

    evidence = json.loads((ROOT/'review-artifacts'/'star-reduction-export-20261203'/
                           'acceptance-r4b-cold-c23k.json').read_text(encoding='utf-8'))
    paths = list(evidence['source_before'])
    pair = engine.LazyFitsPair(*paths)
    before = tuple(pair._stamp(path) for path in pair.paths)
    try:
        source = pair.original[6200:6223]
        base = pair.background[6200:6223]
        compare(source, base, .92424242)
        checked.append('native_22975x23')
        pair.validate()
        assert tuple(pair._stamp(path) for path in pair.paths) == before
    finally:
        pair.close()
    print(json.dumps({'checked': checked, 'strengths': [0, .55, .92424242, 1],
                      'float_and_16bit_bytes_exact': True, 'inputs_unmodified': True}))


if __name__ == '__main__':
    main()
