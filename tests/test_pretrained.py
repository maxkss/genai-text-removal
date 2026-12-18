import hashlib
import json
import zipfile
import io

import pytest

from text_removal.pretrained import file_sha, load_bundle, download_bundle


def make_bundle(tmp_path, extra=None):
    payload = {'runs/full_l1_42/best.pt': b'checkpoint bytes'}
    row = {'split': 'test'}
    for key in ('source', 'target', 'mask'):
        row[key] = f'test/{key}.png'
        payload['data/full/' + row[key]] = key.encode()
        row[key + '_sha256'] = hashlib.sha256(key.encode()).hexdigest()
    payload['data/full/manifest.jsonl'] = (json.dumps(row)+'\n').encode()
    if extra: payload.update(extra)
    hashes = {name: hashlib.sha256(value).hexdigest() for name,value in payload.items()}
    info = dict(files=hashes, training_manifest_sha256=hashes['data/full/manifest.jsonl'],
                test_samples=1, checkpoints={'runs/full_l1_42/best.pt':hashes['runs/full_l1_42/best.pt']})
    archive = tmp_path / 'bundle.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name,value in payload.items(): z.writestr(name,value)
        z.writestr('bundle.json',json.dumps(info))
    return archive


def test_verified_bundle_reuse_and_tamper_detection(tmp_path):
    archive=make_bundle(tmp_path); root=tmp_path/'unpacked'
    assert load_bundle(archive,root,file_sha(archive))['test_samples']==1
    load_bundle(archive,root,file_sha(archive))
    (root/'runs/full_l1_42/best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_bundle(archive,root,file_sha(archive))


def test_reject_wrong_download_before_extraction(tmp_path):
    archive=make_bundle(tmp_path); root=tmp_path/'unpacked'
    with pytest.raises(ValueError,match='ZIP SHA256 mismatch'):
        load_bundle(archive,root,'0'*64)
    assert not root.exists()


def test_reject_path_traversal_even_with_pinned_zip(tmp_path):
    archive=make_bundle(tmp_path,{'../escape':b'bad'})
    with pytest.raises(ValueError,match='Unsafe ZIP member'):
        load_bundle(archive,tmp_path/'unpacked',file_sha(archive))
    assert not (tmp_path/'escape').exists()


def test_download_and_cache_skip_network(tmp_path, monkeypatch):
    content = b'verified release payload'
    digest = hashlib.sha256(content).hexdigest()
    calls = []
    def open_url(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(content)
    monkeypatch.setattr('urllib.request.urlopen', open_url)
    target = tmp_path/'asset.zip'
    for _ in range(2):
        assert download_bundle('https://example.org/asset.zip',target,digest) == target
    assert target.read_bytes() == content
    assert len(calls) == 1


def test_bad_download_preserves_previous_file(tmp_path, monkeypatch):
    target = tmp_path/'asset.zip'
    target.write_bytes(b'previous')
    monkeypatch.setattr('urllib.request.urlopen', lambda *a,**k: io.BytesIO(b'wrong download'))
    with pytest.raises(ValueError,match='Downloaded ZIP SHA256 mismatch'):
        download_bundle('https://example.org/asset.zip',target,'0'*64)
    assert target.read_bytes() == b'previous'
    assert list(tmp_path.glob('.download-*')) == []
