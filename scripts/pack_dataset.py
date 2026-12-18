"""Memory-mappable uint8 arrays avoid repeated PNG decoding during full training."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import numpy as np
from PIL import Image
from text_removal.data import sha


def read(task):
    root, r = task

    # 학습에 필요한 네 종류의 이미지를 10채널 uint8 배열로 결합해 디스크 사용량을 줄인다.
    images = [
        np.array(Image.open(root / r[k]).convert('RGB')).transpose(2, 0, 1)
        for k in ['source', 'target']
    ]
    m = np.array(Image.open(root / r['mask']))[None]
    telea = np.array(
        Image.open(root / 'telea' / f"{r['id']}.png").convert('RGB')
    ).transpose(2, 0, 1)
    return np.concatenate([*images, m, telea], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    a = p.parse_args()
    root = Path(a.root)
    rows = [json.loads(x) for x in (root / 'manifest.jsonl').read_text().splitlines()]
    folder = root / 'packed'
    folder.mkdir(exist_ok=True)
    (folder / 'index.json').unlink(missing_ok=True)
    info = {
        'manifest_sha256': sha(root / 'manifest.jsonl'),
        'channels': ['source:0-3', 'target:3-6', 'mask:6-7', 'telea:7-10'],
        'splits': {},
    }

    # 분할별 메모리맵 파일에 manifest 순서대로 기록하고, 표본 ID 목록으로 읽기 순서를 연결한다.
    for split in ['train', 'val', 'test']:
        subset = [r for r in rows if r['split'] == split]
        dst = folder / f'{split}.npy'
        arr = np.lib.format.open_memmap(
            str(dst) + '.tmp',
            mode='w+',
            dtype='uint8',
            shape=(len(subset), 10, 256, 256),
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            # 32장씩 디코딩해 대기 중인 이미지가 메모리에 한꺼번에 쌓이지 않도록 한다.
            for start in range(0, len(subset), 32):
                tasks = [(root, r) for r in subset[start : start + 32]]
                for offset, data in enumerate(pool.map(read, tasks)):
                    arr[start + offset] = data
        arr.flush()
        del arr
        Path(str(dst) + '.tmp').replace(dst)
        info['splits'][split] = {'n': len(subset), 'ids': [r['id'] for r in subset]}
        print('Packed', split, len(subset), flush=True)
    (folder / 'index.json').write_text(json.dumps(info))


if __name__ == '__main__':
    main()
