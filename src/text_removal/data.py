"""Deterministic paired synthesis; split original backgrounds before rendering."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from fontTools.ttLib import TTFont

FONTS = [
    Path('/usr/share/fonts/opentype/noto') / f
    for f in ('NotoSansCJK-Regular.ttc', 'NotoSerifCJK-Regular.ttc')
]
TEXT = {
    'train': {
        'ko': [
            '푸른 하늘',
            '오늘의 커피',
            '행복한 하루',
            '새로운 시작',
            '조용한 거리',
            '따뜻한 마음',
        ],
        'en': [
            'Blue sky',
            'Fresh coffee',
            'Happy day',
            'New start',
            'Quiet street',
            'Warm heart',
        ],
    },
    'val': {
        'ko': ['작은 정원', '좋은 아침', '편안한 시간'],
        'en': ['Small garden', 'Good morning', 'Relax time'],
    },
    'test': {
        'ko': ['빛나는 별', '아름다운 풍경', '즐거운 여행'],
        'en': ['Bright stars', 'Lovely view', 'Nice journey'],
    },
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def procedural(seed, size=256):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size
    c = rng.uniform(0.08, 0.92, (3, 3))
    kind = ['gradient', 'waves', 'tiles'][seed % 3]
    w = (
        xx
        if kind == 'gradient'
        else ((np.sin(xx * rng.uniform(8, 30) + yy * 8) + 1) / 2)
    )
    if kind == 'tiles':
        w = ((xx * 12).astype(int) + (yy * 12).astype(int)) % 2
    arr = (1 - w[..., None]) * c[0] + w[..., None] * c[1]
    arr += rng.normal(0, 0.008, arr.shape)
    return Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)), kind


def font_check(fonts):
    # Noto CJK 컬렉션의 한국어 face(index 1)에서 합성 문장에 필요한 글리프를 확인한다.
    chars = set(
        ''.join(s for split in TEXT.values() for seq in split.values() for s in seq)
    ) - {' '}
    for p in fonts:
        cmap = TTFont(str(p), fontNumber=1).getBestCmap()
        missing = [c for c in chars if ord(c) not in cmap]
        if missing:
            raise ValueError(f'Missing glyphs {p}: {missing}')


class MaskRenderError(RuntimeError):
    """A sampled text layout cannot satisfy the required mask constraints."""


def render(background, text, font_path, seed, target_ratio=None):
    # 문자 크기·외곽선·그림자·회전을 바꾸어 합성할 문자 레이어를 만든다.
    rng = np.random.default_rng(seed)
    for _ in range(100):
        size = int(rng.integers(20, 39))
        font = ImageFont.truetype(str(font_path), size, index=1)
        stroke = int(rng.integers(0, 3))
        box = font.getbbox(text, stroke_width=stroke)
        tile = Image.new('RGBA', (box[2] - box[0] + 28, box[3] - box[1] + 28))
        shadow = Image.new('RGBA', tile.size)
        sd = ImageDraw.Draw(shadow)
        offset = int(rng.integers(1, 4))
        sd.text(
            (14 - box[0] + offset, 14 - box[1] + offset),
            text,
            font=font,
            fill=(0, 0, 0, 140),
            stroke_width=stroke,
        )
        tile = Image.alpha_composite(tile, shadow.filter(ImageFilter.GaussianBlur(1)))
        color = tuple(int(x) for x in rng.integers(20, 240, 3)) + (255,)
        ImageDraw.Draw(tile).text(
            (14 - box[0], 14 - box[1]),
            text,
            font=font,
            fill=color,
            stroke_width=stroke,
            stroke_fill=(240, 240, 240, 255),
        )
        tile = tile.rotate(
            float(rng.uniform(-10, 10)), Image.Resampling.BICUBIC, expand=True
        )
        if max(tile.size) > 244:
            continue
        layer = Image.new('RGBA', background.size)
        x = int(rng.integers(5, 251 - tile.width))
        y = int(rng.integers(5, 251 - tile.height))
        layer.alpha_composite(tile, (x, y))

        # 그림자와 안티앨리어싱까지 포함한 알파 영역을 팽창시켜 제거 마스크로 사용한다.
        alpha = np.asarray(layer)[..., 3]
        radius = int(rng.integers(1, 4))
        mask = cv2.dilate(
            (alpha > 0).astype('uint8'), np.ones((2 * radius + 1,) * 2, 'uint8')
        )

        # 전체 마스크 면적과 언어 쌍의 면적 차이를 함께 제한해 복원 난이도를 맞춘다.
        ratio = float(mask.mean())
        if not 0.02 <= ratio <= 0.25:
            continue
        if target_ratio is not None and abs(ratio - target_ratio) > 0.025:
            continue
        src = Image.alpha_composite(background.convert('RGBA'), layer).convert('RGB')
        return (
            src,
            Image.fromarray(mask * 255),
            dict(
                mask_ratio=ratio,
                font_size=size,
                stroke=stroke,
                dilation=radius,
                effect_pixels=int((alpha > 0).sum()),
            ),
        )
    raise MaskRenderError(f'Cannot render valid matched mask: {text}')


def render_pair(background, texts, font_path, seed, max_attempts=30):
    """Resample both layouts if the first language's area cannot be matched."""

    # 한국어 마스크 면적에 영어를 맞춘다. 배치가 맞지 않으면 두 언어를 같은 시도에서 다시 뽑는다.
    for attempt in range(max_attempts):
        pair_seed = seed + attempt * 10000000
        try:
            ko = render(background, texts[0], font_path, pair_seed)
            en = render(
                background, texts[1], font_path, pair_seed + 1, ko[2]['mask_ratio']
            )
            return (ko, en), pair_seed
        except MaskRenderError:
            continue
    raise MaskRenderError(
        f'Cannot match language pair after {max_attempts} attempts: {texts}'
    )


def prepare(out, counts=(1000, 200, 200), seed=42, natural_manifest=None):
    out = Path(out)
    if (out / 'manifest.jsonl').exists():
        raise FileExistsError(f'Dataset already exists: {out}')
    if any(n % 2 or n < 2 for n in counts):
        raise ValueError('Counts must be positive even numbers')
    font_check(FONTS)
    font_hashes = {str(p): sha(p) for p in FONTS}
    natural = json.loads(Path(natural_manifest).read_text()) if natural_manifest else []
    required = sum(int(n // 2 * 0.8) for n in counts)
    if natural_manifest and len(natural) < required:
        raise ValueError(f'Need {required} distinct natural backgrounds')
    rng = np.random.default_rng(seed)

    # 고정 seed로 배경 순서를 정하고, 분할마다 서로 다른 배경을 한 번씩 배정한다.
    rng.shuffle(natural)
    cursor = 0
    records, background_hashes = [], set()
    for split_idx, (split, count) in enumerate(zip(TEXT, counts)):
        print(f'Data generation: {split} · {count:,} images', flush=True)
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)

        # 하나의 정답 배경을 한·영 두 이미지가 공유한다. 자연 배경은 중앙 정사각형으로 잘라 크기를 통일한다.
        for pair in range(count // 2):
            bg_seed = seed + split_idx * 100000 + pair
            if natural and pair < int(count // 2 * 0.8):
                entry = natural[cursor]
                cursor += 1
                p = Path(entry['path'])
                with Image.open(p) as im:
                    im = im.convert('RGB')
                    side = min(im.size)
                    left, top = (im.width - side) // 2, (im.height - side) // 2
                    bg = im.crop((left, top, left + side, top + side)).resize(
                        (256, 256), Image.Resampling.LANCZOS
                    )
                bg_id, origin_hash = f"coco_{entry['id']}", sha(p)
                kind, source = 'natural', entry
            else:
                bg, kind = procedural(bg_seed)
                bg_id = f'procedural_{bg_seed}'
                origin_hash = hashlib.sha256(np.asarray(bg).tobytes()).hexdigest()
                source = {'generator': 'procedural-v1', 'seed': bg_seed}
            if origin_hash in background_hashes:
                raise ValueError('Duplicate source background')
            background_hashes.add(origin_hash)
            target = folder / f'{pair:05d}_target.png'
            bg.save(target)
            texts = [
                TEXT[split][lang][pair % len(TEXT[split][lang])]
                for lang in ('ko', 'en')
            ]
            font = FONTS[pair % len(FONTS)]

            # 같은 배경에 문자를 합성한 뒤 실제 사용한 seed와 파일 해시를 표본 명세에 기록한다.
            rendered, pair_seed = render_pair(bg, texts, font, bg_seed * 10)
            for language_idx, lang in enumerate(('ko', 'en')):
                sid = f'{split}_{pair:05d}_{lang}'
                text = texts[language_idx]
                render_seed = pair_seed + language_idx
                src, mask, metadata = rendered[language_idx]
                src_path, mask_path = (
                    folder / f'{sid}_source.png',
                    folder / f'{sid}_mask.png',
                )
                src.save(src_path)
                mask.save(mask_path)
                records.append(
                    dict(
                        id=sid,
                        split=split,
                        language=lang,
                        text=text,
                        background_id=bg_id,
                        background_sha256=origin_hash,
                        background_kind=kind,
                        source_metadata=source,
                        render_seed=render_seed,
                        font=str(font),
                        font_index=1,
                        font_sha256=font_hashes[str(font)],
                        source=str(src_path.relative_to(out)),
                        mask=str(mask_path.relative_to(out)),
                        target=str(target.relative_to(out)),
                        source_sha256=sha(src_path),
                        mask_sha256=sha(mask_path),
                        target_sha256=sha(target),
                        **metadata,
                    )
                )
            if (pair + 1) % max(1, count // 8) == 0 or pair + 1 == count // 2:
                print(
                    f'  {split}: {(pair + 1) * 2:,}/{count:,} images ({(pair + 1) * 2 / count:.0%})',
                    flush=True,
                )
    (out / 'manifest.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records)
    )
    (out / 'generation.json').write_text(
        json.dumps(
            dict(
                seed=seed,
                counts=counts,
                natural_fraction=0.8 if natural else 0,
                scope='pilot',
                generator='v1.1-paired-retry',
            ),
            indent=2,
        )
    )
    return validate(out)


def validate(root):
    root = Path(root)
    records = [
        json.loads(x) for x in (root / 'manifest.jsonl').read_text().splitlines()
    ]

    # 분할 간 배경·문장 중복, 파일 해시, 마스크 밖 픽셀 보존을 표본별로 확인한다.
    splits, texts, hashes, paired = {}, {}, {}, {}
    stats = {}
    for r in records:
        split = r['split']
        for mapping, key in (
            (splits, r['background_id']),
            (hashes, r['background_sha256']),
            (texts, r['text']),
        ):
            if key in mapping and mapping[key] != split:
                raise AssertionError('Cross-split leakage')
            mapping[key] = split
        for field in ('source', 'target', 'mask'):
            assert sha(root / r[field]) == r[field + '_sha256']
        s, t = [
            np.asarray(Image.open(root / r[k]).convert('RGB'))
            for k in ('source', 'target')
        ]
        mask = np.asarray(Image.open(root / r['mask']))
        assert s.shape == t.shape == (256, 256, 3)
        assert set(np.unique(mask)) == {0, 255}
        m = mask > 0
        assert 0.02 <= m.mean() <= 0.25
        assert np.array_equal(s[~m], t[~m]), 'Unmasked text/effect pixels'
        assert not np.array_equal(s[m], t[m])
        paired.setdefault(r['background_id'], []).append(r)
        key = split + '/' + r['language']
        stats.setdefault(key, []).append(float(m.mean()))
    for pair in paired.values():
        assert len(pair) == 2 and {r['language'] for r in pair} == {'ko', 'en'}
        assert abs(pair[0]['mask_ratio'] - pair[1]['mask_ratio']) <= 0.025
    report = dict(
        samples=len(records),
        backgrounds=len(paired),
        integrity='passed',
        manifest_sha256=sha(root / 'manifest.jsonl'),
        groups={
            k: dict(n=len(v), mask_mean=float(np.mean(v))) for k, v in stats.items()
        },
    )
    (root / 'validation.json').write_text(json.dumps(report, indent=2))

    # 각 분할의 첫 한·영 쌍을 나란히 배치해 합성 이미지·마스크·정답의 대응을 확인한다.
    rows = []
    for split in TEXT:
        for r in [r for r in records if r['split'] == split][:2]:
            ims = [
                Image.open(root / r[k]).convert('RGB')
                for k in ('source', 'mask', 'target')
            ]
            row = Image.new('RGB', (768, 256))
            for i, im in enumerate(ims):
                row.paste(im, (i * 256, 0))
            rows.append(row)
    sheet = Image.new('RGB', (768, len(rows) * 256))
    for i, row in enumerate(rows):
        sheet.paste(row, (0, i * 256))
    sheet.save(root / 'contact_sheet.jpg')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--counts', nargs=3, type=int, default=[1000, 200, 200])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--natural-manifest')
    p.add_argument('--validate-only', action='store_true')
    a = p.parse_args()
    print(
        json.dumps(
            (
                validate(a.out)
                if a.validate_only
                else prepare(a.out, a.counts, a.seed, a.natural_manifest)
            ),
            indent=2,
        )
    )
