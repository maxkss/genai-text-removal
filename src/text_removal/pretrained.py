"""Verify and unpack the project's immutable A6000 evaluation bundle."""

import hashlib
import json
import shutil
import tempfile
import zipfile
import urllib.request
from urllib.parse import urlparse
from pathlib import Path, PurePosixPath


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_bundle(url, destination, expected_sha256):
    """Download a public HTTPS release asset atomically and reuse verified files."""

    # 같은 ZIP이 이미 있으면 해시를 확인해 재사용하고, 새 다운로드는 임시 파일에 받은 뒤 교체한다.
    destination = Path(destination)
    if destination.is_file() and file_sha(destination) == expected_sha256:
        print('Using verified cached bundle:', destination, flush=True)
        return destination
    if urlparse(url).scheme != 'https':
        raise ValueError('A public HTTPS download URL is required')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix='.download-', dir=destination.parent, delete=False
    ) as f:
        temp = Path(f.name)
    try:
        request = urllib.request.Request(
            url, headers={'User-Agent': 'genai-text-removal-colab/1.0'}
        )
        with (
            urllib.request.urlopen(request, timeout=90) as response,
            temp.open('wb') as output,
        ):
            downloaded = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded // (16 * 1024 * 1024) > (downloaded - len(chunk)) // (
                    16 * 1024 * 1024
                ):
                    print(f'Downloaded {downloaded / 1024**2:.0f} MiB', flush=True)
        if file_sha(temp) != expected_sha256:
            raise ValueError(
                'Downloaded ZIP SHA256 mismatch; existing file was preserved'
            )
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print('Downloaded and verified:', destination, flush=True)
    return destination


def verify_bundle(root):
    root = Path(root)
    info = json.loads((root / 'bundle.json').read_text())

    # 패키지 명세의 해시를 실제 파일과 비교한 뒤, 원본 학습 manifest와 테스트 표본의 연결을 확인한다.
    for name, expected in info['files'].items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:
            raise ValueError('Unsafe bundle path')
        if file_sha(root / name) != expected:
            raise ValueError(f'Bundle file hash mismatch: {name}')
    manifest = root / 'data/full/manifest.jsonl'
    if file_sha(manifest) != info['training_manifest_sha256']:
        raise ValueError('Original training manifest mismatch')
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    test = [r for r in rows if r['split'] == 'test']
    if len(test) != info['test_samples']:
        raise ValueError('Test sample count mismatch')
    for row in test:
        for key in ('source', 'target', 'mask'):
            name = 'data/full/' + row[key]
            if info['files'].get(name) != row[key + '_sha256']:
                raise ValueError(f'Test manifest mismatch: {name}')
    for name, expected in info['checkpoints'].items():
        if info['files'].get(name) != expected:
            raise ValueError('Checkpoint provenance mismatch')
    return info


def load_bundle(archive, destination, expected_sha256):
    """Only load a bundle with the checksum pinned in the notebook; no pickle loading."""
    archive, destination = Path(archive), Path(destination)
    if file_sha(archive) != expected_sha256:
        raise ValueError('ZIP SHA256 mismatch: select the supplied A6000 bundle')

    # ZIP 파일 목록과 경로를 확인하고 임시 디렉터리에 추출한다. 검증이 끝난 패키지만 최종 경로로 옮긴다.
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read('bundle.json'))
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(info['files']) | {
            'bundle.json'
        }:
            raise ValueError('Unexpected or duplicate ZIP members')
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name:
                raise ValueError('Unsafe ZIP member')
        if destination.exists():
            if json.loads((destination / 'bundle.json').read_text()) != info:
                raise ValueError('Existing bundle differs; choose a new destination')
            return verify_bundle(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix='.bundle-', dir=destination.parent))
        try:
            for name in names:
                output = temp / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as source, output.open('wb') as target:
                    shutil.copyfileobj(source, target)
            verify_bundle(temp)
            temp.rename(destination)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise
    return info
