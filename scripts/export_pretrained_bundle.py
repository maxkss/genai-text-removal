"""Package original A6000 checkpoints and the exact held-out test set for Colab."""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from text_removal.pretrained import file_sha


def main():
    selection = json.loads((ROOT/'results/full/frozen_selection.json').read_text())
    manifest = ROOT/'data/full/manifest.jsonl'
    provenance = json.loads((ROOT/'results/full/provenance.json').read_text())
    if file_sha(manifest) != provenance['dataset_sha256']:
        raise ValueError('Current manifest differs from the original A6000 experiment')
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    names = {'data/full/manifest.jsonl', 'data/full/generation.json',
             'data/coco/sources.json', 'results/full/frozen_selection.json',
             'results/full/aggregate.json', 'results/full/REPORT.md'}
    for r in rows:
        if r['split'] == 'test':
            for key in ('source', 'target', 'mask'):
                name = 'data/full/' + r[key]
                if file_sha(ROOT/name) != r[key+'_sha256']:
                    raise ValueError(f'Data mismatch: {name}')
                names.add(name)
    for name, expected in selection['checkpoints'].items():
        if file_sha(ROOT/name) != expected:
            raise ValueError(f'Checkpoint mismatch: {name}')
        folder = Path(name).parent
        for filename in ['best.pt','config.json','environment.json','metrics.jsonl','status.json']:
            names.add(str(folder/filename))
    info = dict(format_version=1, training_device='RTX A6000',
                training_manifest_sha256=file_sha(manifest), test_samples=1000, seeds=[42,43,44],
                checkpoints=selection['checkpoints'],
                scope='Original test images only; full manifest preserved for checkpoint compatibility; no training images',
                files={n:file_sha(ROOT/n) for n in sorted(names)})
    out = ROOT/'artifacts/a6000_pretrained_test.zip'
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in sorted(names): z.write(ROOT/name, name)
        z.writestr('bundle.json', json.dumps(info, ensure_ascii=False, indent=2))
    tmp.replace(out)
    checksum = file_sha(out)
    out.with_suffix('.sha256').write_text(checksum+'  '+out.name+'\n')
    print(json.dumps(dict(path=str(out), bytes=out.stat().st_size, sha256=checksum, test_samples=1000, checkpoints=6)))


if __name__ == '__main__':
    main()
