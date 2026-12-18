import argparse
import csv
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
from .dataset import TextDataset
from .data import sha
from .models import build_generator, composite


def metrics(pred, target, mask):
    # 마스크 내부 오차와 전체 구조 유사도를 나누어 측정하고, 팽창·침식 차이로 경계 영역을 정의한다.
    error = pred - target
    m = mask.astype(bool)
    mse = float(np.mean(error[m] ** 2))
    full = float(np.mean(error**2))
    dil = cv2.dilate(m.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
    ero = cv2.erode(m.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
    band = dil & ~ero
    return dict(
        masked_mae=float(np.abs(error[m]).mean()),
        masked_psnr=10 * math.log10(1 / max(mse, 1e-12)),
        psnr=10 * math.log10(1 / max(full, 1e-12)),
        ssim=float(structural_similarity(pred, target, channel_axis=2, data_range=1)),
        boundary_mae=float(np.abs(error[band]).mean()),
        outside_max=float(np.abs(error[~m]).max()),
    )


def evaluate(
    data, checkpoints, out, device='cuda', split='val', limit=None, with_lpips=False
):
    if device.startswith('cuda'):
        import ctypes

        code = ctypes.CDLL('libcuda.so.1').cuInit(0)
        if code:
            raise RuntimeError(f'CUDA driver initialization failed: {code}')
    torch.set_num_threads(4)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ds = TextDataset(data, split, limit)
    models = {}

    # 같은 데이터 명세로 학습된 가중치를 읽고 평가 모드로 전환한다. 모든 방법은 동일한 테스트 표본을 사용한다.
    for path in checkpoints:
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck['config']
        if cfg['manifest_sha256'] != sha(Path(data) / 'manifest.jsonl'):
            raise ValueError('Checkpoint and dataset manifest mismatch')
        model = build_generator(cfg).to(device)
        model.load_state_dict(ck['model'])
        model.eval()
        models[cfg.get('label', cfg['condition'])] = (
            model,
            cfg.get('input_mode', 'masked'),
        )
    perceptual = None
    if with_lpips:
        import lpips

        perceptual = lpips.LPIPS(net='alex').to(device).eval()
    started = time.perf_counter()
    print(
        f'Evaluation started: {len(ds):,} images × {1 + len(models)} methods · device={device}',
        flush=True,
    )
    rows = []
    panels = []
    for i in range(len(ds)):
        b = ds[i]
        r = ds.records[i]
        src = b['source'].permute(1, 2, 0).numpy()
        target = b['target'].permute(1, 2, 0).numpy()
        mask = b['mask'][0].numpy()

        # Telea 기준선을 현재 입력에서 계산한다. 보정 모델에도 이 Telea 결과와 같은 마스크를 전달한다.
        preds = {
            'telea': cv2.inpaint(
                np.uint8(np.rint(src * 255)), np.uint8(mask * 255), 3, cv2.INPAINT_TELEA
            ).astype('float32')
            / 255
        }

        # 추론 결과는 원본과 마스크로 합성해 평가한다. 따라서 편집 영역 밖의 값은 모든 방법에서 동일하다.
        with torch.no_grad():
            for name, (model, input_mode) in models.items():
                x = b['x']
                if input_mode == 'telea':
                    x = torch.cat(
                        (torch.from_numpy(preds['telea']).permute(2, 0, 1), b['mask'])
                    )
                raw = model(x[None].to(device)).float().cpu()[0]
                preds[name] = (
                    composite(b['source'], raw, b['mask']).permute(1, 2, 0).numpy()
                )
        perceptual_values = {}
        if perceptual is not None:
            yy, xx = np.where(mask > 0)
            y0, y1 = max(0, int(yy.min()) - 16), min(256, int(yy.max()) + 17)
            x0, x1 = max(0, int(xx.min()) - 16), min(256, int(xx.max()) + 17)

            # 모든 방법에서 같은 문자 bbox와 16px 여백을 자른 뒤 128×128로 맞춰 LPIPS를 비교한다.
            def roi(arr):
                t = (
                    torch.from_numpy(arr[y0:y1, x0:x1].copy())
                    .permute(2, 0, 1)[None]
                    .to(device)
                )
                return (
                    torch.nn.functional.interpolate(
                        t, size=(128, 128), mode='bilinear', align_corners=False
                    )
                    * 2
                    - 1
                )

            with torch.no_grad():
                batch = torch.cat([roi(p) for p in preds.values()])
                values = (
                    perceptual(batch, roi(target).expand(len(preds), -1, -1, -1))
                    .flatten()
                    .cpu()
                    .tolist()
                )
            perceptual_values = dict(zip(preds, values))

        # 표본×방법 단위의 지표를 보존해 언어·배경·seed별 집계와 실패 분석에 재사용한다.
        for name, pred in preds.items():
            rows.append(
                dict(
                    id=r['id'],
                    language=r['language'],
                    background=r['background_kind'],
                    background_id=r['background_id'],
                    mask_ratio=r['mask_ratio'],
                    method=name,
                    **metrics(pred, target, mask),
                    **(
                        {'roi_lpips': perceptual_values[name]}
                        if perceptual is not None
                        else {}
                    ),
                )
            )
        if i < 8:
            # 각 방법을 3열로 배치해 본 과제 모델과 기준선의 제목을 읽을 수 있게 한다.
            images = [src, np.repeat(mask[..., None], 3, 2), *preds.values(), target]
            names = [
                'Input · Text image',
                'Input · Mask',
                *preds,
                'Target · Ground truth',
            ]
            tile_width, tile_height = 320, 382
            columns = 3
            panel = Image.new(
                'RGB',
                (columns * tile_width, math.ceil(len(images) / columns) * tile_height),
                'white',
            )
            draw = ImageDraw.Draw(panel)
            from matplotlib import font_manager

            font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 20)
            for j, (name, arr) in enumerate(zip(names, images)):
                title, color = name, '#303740'
                if name == 'telea':
                    title, color = 'Baseline · Telea', '#606975'
                elif name.startswith('refiner_l1_seed'):
                    title, color = 'Ours A · L1 refiner', '#2878b5'
                elif name.startswith('refiner_gan_seed'):
                    title, color = 'Ours B · GAN refiner', '#b96209'
                x, y = (j % columns) * tile_width, (j // columns) * tile_height
                draw.text((x + 8, y + 6), title, fill=color, font=font)
                detail = f"sample {i + 1} · {r['language']}"
                if name.startswith('refiner_'):
                    detail += ' · seed ' + name.rsplit('seed', 1)[1]
                draw.text((x + 8, y + 32), detail, fill=color, font=font)
                tile = Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)).resize(
                    (320, 320)
                )
                panel.paste(tile, (x, y + 62))
            panel.save(out / f'comparison_{i + 1:02d}.jpg', quality=95)
            panels.append(panel)
        if (i + 1) % max(1, len(ds) // 20) == 0 or i + 1 == len(ds):
            elapsed = time.perf_counter() - started
            eta = elapsed / (i + 1) * (len(ds) - i - 1)
            print(
                f'Evaluation {i + 1:,}/{len(ds):,} ({(i + 1) / len(ds):.0%}) · '
                f'elapsed={elapsed:.1f}s · ETA={eta:.1f}s',
                flush=True,
            )
    with (out / 'per_sample.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # 전체·한국어·영어 성능을 각각 집계하고, 표본별 CSV와 비교 이미지를 함께 저장한다.
    summary = {}
    for name in ['telea', *models]:
        summary[name] = {}
        for lang in ['all', 'ko', 'en']:
            subset = [
                r
                for r in rows
                if r['method'] == name and (lang == 'all' or r['language'] == lang)
            ]
            summary[name][lang] = {
                'n': len(subset),
                **{
                    key: float(np.mean([r[key] for r in subset]))
                    for key in (
                        [
                            'masked_mae',
                            'masked_psnr',
                            'psnr',
                            'ssim',
                            'boundary_mae',
                            'outside_max',
                        ]
                        + (['roi_lpips'] if perceptual is not None else [])
                    )
                },
            }
    (out / 'summary.json').write_text(
        json.dumps(
            dict(
                split=split,
                scope='validation' if split == 'val' else split,
                metrics=summary,
            ),
            indent=2,
        )
    )
    sheet = Image.new('RGB', (panels[0].width, sum(p.height for p in panels)))
    offset = 0
    for p in panels:
        sheet.paste(p, (0, offset))
        offset += p.height
    sheet.save(out / 'comparison.jpg')
    print(
        f'Evaluation complete: {len(rows):,} rows · {time.perf_counter() - started:.1f}s',
        flush=True,
    )
    for name, values in summary.items():
        scores = values['all']
        print(
            f"  {name}: MAE={scores['masked_mae']:.6f} · PSNR={scores['masked_psnr']:.3f} dB",
            flush=True,
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    p.add_argument('--limit', type=int)
    p.add_argument('--lpips', action='store_true')
    a = p.parse_args()
    evaluate(a.data, a.checkpoints, a.out, a.device, a.split, a.limit, a.lpips)
