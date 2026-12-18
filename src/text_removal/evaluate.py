import argparse
import csv
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
from .dataset import TextDataset
from .data import sha
from .models import build_generator, composite


def metrics(pred, target, mask):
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
        preds = {
            'telea': cv2.inpaint(
                np.uint8(np.rint(src * 255)), np.uint8(mask * 255), 3, cv2.INPAINT_TELEA
            ).astype('float32')
            / 255
        }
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

            # Common union bbox + 16px margin, resized to 128x128 for every method.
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
            images = [src, np.repeat(mask[..., None], 3, 2), *preds.values(), target]
            panel = Image.new('RGB', (256 * len(images), 280), 'white')
            draw = ImageDraw.Draw(panel)
            for j, (name, arr) in enumerate(
                zip(['source', 'mask', *preds, 'target'], images)
            ):
                panel.paste(
                    Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)), (256 * j, 24)
                )
                draw.text((j * 256 + 5, 5), name, fill='black')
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
    sheet = Image.new('RGB', (panels[0].width, len(panels) * 280))
    for i, p in enumerate(panels):
        sheet.paste(p, (0, 280 * i))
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
