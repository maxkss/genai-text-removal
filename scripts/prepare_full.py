"""Expand pilot splits without ever moving an old background across splits."""

import concurrent.futures
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from text_removal.data import (
    FONTS,
    TEXT,
    font_check,
    procedural,
    render_pair,
    sha,
    validate,
)

ROOT = Path('data/full')


def phash(path):
    im = Image.open(path).convert('L')
    side = min(im.size)
    x = (im.width - side) // 2
    y = (im.height - side) // 2
    arr = np.asarray(im.crop((x, y, x + side, y + side)).resize((32, 32))).astype(
        'float32'
    )
    coeff = cv2.dct(arr)[:8, :8].flatten()[1:]
    return sum(int(x) << i for i, x in enumerate(coeff > np.median(coeff)))


@lru_cache(maxsize=4)
def font_sha(path):
    return sha(path)


def build_pair(task):
    split, idx, entry, seed = task
    folder = ROOT / split
    prefix = f'full_{idx:05d}'
    if entry is None:
        bg, kind = procedural(seed)
        bgid = f'procedural_{seed}'
        source = {'generator': 'procedural-v1', 'seed': seed}
        origin = hashlib.sha256(np.asarray(bg).tobytes()).hexdigest()
    else:
        with Image.open(entry['path']) as im:
            im = im.convert('RGB')
            side = min(im.size)
            left = (im.width - side) // 2
            top = (im.height - side) // 2
            bg = im.crop((left, top, left + side, top + side)).resize(
                (256, 256), Image.Resampling.LANCZOS
            )
        bgid = f"coco_{entry['id']}"
        kind = 'natural'
        source = entry
        origin = entry['sha256']
    bg.info.clear()
    target = folder / f'{prefix}_target.png'
    bg.save(target)
    records = []
    ratio = None
    # Keep sentences disjoint by split; expand combinations within each split.
    ko_adj = {
        'train': [
            '푸른',
            '밝은',
            '작은',
            '멋진',
            '새로운',
            '조용한',
            '따뜻한',
            '시원한',
        ],
        'val': ['맑은', '고운', '넓은', '편안한'],
        'test': ['빛나는', '즐거운', '아름다운', '반가운'],
    }[split]
    en_adj = {
        'train': ['Blue', 'Bright', 'Little', 'Cool', 'New', 'Quiet', 'Warm', 'Fresh'],
        'val': ['Clear', 'Fine', 'Wide', 'Calm'],
        'test': ['Shiny', 'Happy', 'Lovely', 'Nice'],
    }[split]
    ko_nouns = [
        '하늘',
        '마을',
        '거리',
        '공원',
        '바다',
        '마음',
        '시간',
        '노래',
        '커피',
        '여행',
        '하루',
        '나무',
    ]
    en_nouns = [
        'sky',
        'town',
        'street',
        'park',
        'sea',
        'heart',
        'time',
        'song',
        'coffee',
        'trip',
        'day',
        'tree',
    ]
    texts = []
    for lang in ('ko', 'en'):
        adjs, nouns = (ko_adj, ko_nouns) if lang == 'ko' else (en_adj, en_nouns)
        text = adjs[(idx // len(nouns)) % len(adjs)] + ' ' + nouns[idx % len(nouns)]
        forbidden = {s for sp, ls in TEXT.items() if sp != split for s in ls[lang]}
        if text in forbidden:
            text = TEXT[split][lang][idx % len(TEXT[split][lang])]
        texts.append(text)
    font = FONTS[idx % 2]
    rendered, pair_seed = render_pair(bg, texts, font, seed * 10)
    for li, lang in enumerate(('ko', 'en')):
        text = texts[li]
        src, mask, meta = rendered[li]
        sid = f'{split}_{prefix}_{lang}'
        render_seed = pair_seed + li
        src_path = folder / f'{sid}_source.png'
        mask_path = folder / f'{sid}_mask.png'
        src.save(src_path)
        mask.save(mask_path)
        records.append(
            dict(
                id=sid,
                split=split,
                language=lang,
                text=text,
                background_id=bgid,
                background_sha256=origin,
                background_kind=kind,
                source_metadata=source,
                render_seed=render_seed,
                font=str(font),
                font_index=1,
                font_sha256=font_sha(str(font)),
                source=str(src_path.relative_to(ROOT)),
                target=str(target.relative_to(ROOT)),
                mask=str(mask_path.relative_to(ROOT)),
                source_sha256=sha(src_path),
                target_sha256=sha(target),
                mask_sha256=sha(mask_path),
                **meta,
            )
        )
    return records


def main():
    if (ROOT / 'manifest.jsonl').exists():
        print(json.dumps(validate(ROOT)))
        return
    old = [
        json.loads(x)
        for x in Path('data/pilot/manifest.jsonl').read_text().splitlines()
    ]
    sources = json.loads(Path('data/coco/sources.json').read_text())
    if len(sources) < 4800:
        raise ValueError('Download at least 4800 sources first')
    for split in TEXT:
        (ROOT / split).mkdir(parents=True, exist_ok=True)
    for r in old:
        for key in ['source', 'target', 'mask']:
            dst = ROOT / r[key]
            if not dst.exists():
                os.link(Path('data/pilot') / r[key], dst)
    previous = {r['background_id']: r['split'] for r in old}
    previous_natural = {
        r['source_metadata']['id']: r['split']
        for r in old
        if r['background_kind'] == 'natural'
    }
    print('Computing source perceptual hashes', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        perceptual = dict(
            zip(
                [e['id'] for e in sources],
                pool.map(phash, [e['path'] for e in sources]),
            )
        )
    assigned = [(perceptual[i], split) for i, split in previous_natural.items()]
    remaining = [e for e in sources if e['id'] not in previous_natural]
    # Preserve all old exact hashes, including cross-ID duplicates.
    used_hashes = {r['background_sha256'] for r in old}
    tasks = []
    rejected = []
    for si, (split, need_natural, need_proc) in enumerate(
        [('train', 3600, 900), ('val', 320, 80), ('test', 320, 80)]
    ):
        selected = []
        for e in remaining:
            if e['sha256'] in used_hashes:
                continue
            h = perceptual[e['id']]
            if any(
                sp != split and (h ^ other).bit_count() <= 6 for other, sp in assigned
            ):
                rejected.append(e['id'])
                continue
            selected.append(e)
            assigned.append((h, split))
            used_hashes.add(e['sha256'])
            if len(selected) == need_natural:
                break
        if len(selected) != need_natural:
            raise ValueError(
                f'Insufficient non-leaking images for {split}: {len(selected)}'
            )
        ids = {e['id'] for e in selected}
        remaining = [e for e in remaining if e['id'] not in ids]
        for idx, entry in enumerate(selected + [None] * need_proc):
            tasks.append((split, idx, entry, 500000 + si * 100000 + idx))
    rows = list(old)
    # Font validation includes all generated vocabulary before workers start.
    extra = '푸른밝은작은멋진새로운조용한따뜻한시원한맑은고운넓은편안한빛나는즐거운아름다운반가운하늘마을거리공원바다마음시간노래커피여행하루나무'
    from fontTools.ttLib import TTFont

    for font in FONTS:
        cmap = TTFont(str(font), fontNumber=1).getBestCmap()
        assert all(ord(c) in cmap for c in extra)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(build_pair, tasks, chunksize=8)):
            rows.extend(result)
            if i % 250 == 0:
                print(f'Rendered {i}/{len(tasks)} new background pairs', flush=True)
    tmp = ROOT / 'manifest.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    tmp.replace(ROOT / 'manifest.jsonl')
    (ROOT / 'generation.json').write_text(
        json.dumps(
            dict(
                seed=42,
                counts=[10000, 1000, 1000],
                natural_fraction=0.8,
                scope='full',
                generator='v2',
                preserved_manifest_sha256=sha('data/pilot/manifest.jsonl'),
                rejected_near_duplicates=len(set(rejected)),
                perceptual_threshold=6,
            ),
            indent=2,
        )
    )
    assert all(
        previous[r['background_id']] == r['split']
        for r in rows
        if r['background_id'] in previous
    )
    print(json.dumps(validate(ROOT)), flush=True)


if __name__ == '__main__':
    main()
