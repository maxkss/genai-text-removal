"""Corrupted/stale Telea data must not silently enter training."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from text_removal.data import prepare, sha
from text_removal.dataset import TextDataset

ROOT = Path(__file__).resolve().parents[1]


def script(name, root):
    subprocess.run([sys.executable, str(ROOT/'scripts'/name), str(root)], check=True)


def test_cache_repairs_corruption_and_invalidates_changed_manifest(tmp_path):
    prepare(tmp_path, (4, 2, 2))
    script('cache_telea.py', tmp_path)
    manifest = tmp_path/'manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    row = rows[0]
    cached = tmp_path/'telea'/f"{row['id']}.png"
    original = cached.read_bytes()
    cached.write_bytes(b'corrupted')
    script('cache_telea.py', tmp_path)
    assert cached.read_bytes() == original
    source = tmp_path/row['source']
    Image.fromarray(np.zeros((256, 256, 3), dtype='uint8')).save(source)
    row['source_sha256'] = sha(source)
    manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    script('cache_telea.py', tmp_path)
    assert not np.array(Image.open(cached)).any()
    assert cached.read_bytes() != original


def test_packed_arrays_match_png_dataset(tmp_path):
    prepare(tmp_path, (4, 2, 2))
    script('cache_telea.py', tmp_path)
    script('pack_dataset.py', tmp_path)
    for split in ('train', 'val', 'test'):
        unpacked = TextDataset(tmp_path, split, input_mode='telea')
        packed = TextDataset(tmp_path, split, input_mode='telea', packed=True)
        for i in range(len(unpacked)):
            for key in ('source', 'target', 'mask', 'x'):
                assert np.array_equal(unpacked[i][key], packed[i][key])
