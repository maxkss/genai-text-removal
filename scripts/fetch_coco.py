"""Download official annotations and a deterministic, attributed COCO val subset."""

import argparse
import concurrent.futures
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path


def download(url, path):
    # COCO 공식 S3 경로에서 원본 파일을 내려받는다.
    url = url.replace(
        'https://images.cocodataset.org/',
        'https://s3.amazonaws.com/images.cocodataset.org/',
    )
    if path.exists():
        return
    tmp = path.with_suffix('.part')
    for attempt in range(4):
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                tmp.open('wb') as out,
            ):
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            tmp.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


# 전체 주석 ZIP 대신 필요한 바이트 범위를 HTTP Range로 읽어 이미지 명세를 가져온다.
class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=90) as r:
            self.size = int(r.headers['Content-Length'])
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else self.pos + offset if whence == 1 else self.size + offset
        )
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0:
            return b''
        req = urllib.request.Request(
            self.url,
            headers={'Range': f'bytes={self.pos}-{min(self.size,self.pos+n)-1}'},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise RuntimeError('Server must support range requests')
            data = r.read()
        self.pos += len(data)
        return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=560)
    a = p.parse_args()
    root = Path('data/coco')
    root.mkdir(parents=True, exist_ok=True)
    annotation = root / 'instances_val2017.json'
    if not annotation.exists():
        remote = RemoteZip(
            'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip'
        )
        with zipfile.ZipFile(remote) as z:
            raw = z.read('annotations/instances_val2017.json')
        annotation.write_bytes(raw)
    meta = json.loads(annotation.read_text())
    licenses = {x['id']: x for x in meta['licenses']}

    # 이미지 ID의 해시 순서로 표본을 고정하고 출처 URL·라이선스·원본 해시를 함께 저장한다.
    candidates = sorted(
        meta['images'], key=lambda x: hashlib.sha256(str(x['id']).encode()).hexdigest()
    )[: a.count]

    def fetch(info):
        path = root / info['file_name']
        url = info['coco_url'].replace('http:', 'https:')
        download(url, path)
        return dict(
            id=info['id'],
            path=str(path),
            url=url,
            flickr_url=info.get('flickr_url'),
            license=licenses[info['license']],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    print(f'COCO images: {len(candidates):,}', flush=True)
    entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        for index, entry in enumerate(pool.map(fetch, candidates), start=1):
            entries.append(entry)
            if index % max(1, len(candidates) // 10) == 0 or index == len(candidates):
                print(
                    f'COCO {index:,}/{len(candidates):,} ({index / len(candidates):.0%})',
                    flush=True,
                )
    (root / 'sources.json').write_text(json.dumps(entries, indent=2))
    print(json.dumps({'images': len(entries), 'manifest': str(root / 'sources.json')}))


if __name__ == '__main__':
    main()
