"""Cache a deterministic baseline without accessing targets."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from text_removal.data import sha


def one(task):
    root, r, expected_hash = task
    dst = root / 'telea' / f"{r['id']}.png"
    if not dst.exists() or expected_hash is None or sha(dst) != expected_hash:
        s = np.array(Image.open(root / r['source']).convert('RGB'))
        m = np.array(Image.open(root / r['mask']))
        y = cv2.inpaint(s, m, 3, cv2.INPAINT_TELEA)
        tmp = dst.with_suffix('.tmp.png')
        Image.fromarray(y).save(tmp)
        tmp.replace(dst)
    return r['id'], sha(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    a = p.parse_args()
    root = Path(a.root)
    (root / 'telea').mkdir(exist_ok=True)
    rows = [json.loads(x) for x in (root / 'manifest.jsonl').read_text().splitlines()]
    index_path = root / 'telea/index.json'
    previous = json.loads(index_path.read_text()) if index_path.exists() else {}

    # manifest·OpenCV 버전·반경이 같은 캐시만 재사용하며, 개별 이미지 해시가 달라진 항목은 다시 계산한다.
    reusable = (
        previous.get('manifest_sha256') == sha(root / 'manifest.jsonl')
        and previous.get('opencv') == cv2.__version__
        and previous.get('radius') == 3
    )
    expected = previous.get('sha256', {}) if reusable else {}
    index_path.unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        hashes = {}
        tasks = [(root, r, expected.get(r['id'])) for r in rows]
        for index, (sample_id, checksum) in enumerate(pool.map(one, tasks), start=1):
            hashes[sample_id] = checksum
            if index % max(1, len(rows) // 10) == 0 or index == len(rows):
                print(
                    f'Telea cache: {index:,}/{len(rows):,} ({index / len(rows):.0%})',
                    flush=True,
                )
    (root / 'telea/index.json').write_text(
        json.dumps(
            dict(
                manifest_sha256=sha(root / 'manifest.jsonl'),
                opencv=cv2.__version__,
                radius=3,
                sha256=hashes,
            )
        )
    )
    print('Cached Telea:', len(hashes), flush=True)


if __name__ == '__main__':
    main()
