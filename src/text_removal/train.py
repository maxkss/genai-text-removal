"""Epoch-boundary resumable, paired-order A/B training."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .data import sha
from .dataset import TextDataset
from .models import (
    build_generator,
    PatchGAN,
    masked_l1,
    composite,
    adversarial,
    boundary_gradient_loss,
)


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def model_hash(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.cpu().numpy().tobytes())
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path, model, disc, og, od, sg, sd, scaler, epoch, step, best, cfg, initial_hash
):
    payload = dict(
        model=model.state_dict(),
        disc=disc.state_dict() if disc else None,
        og=og.state_dict(),
        od=od.state_dict() if od else None,
        sg=sg.state_dict(),
        sd=sd.state_dict() if sd else None,
        scaler=scaler.state_dict(),
        epoch=epoch,
        step=step,
        best=best,
        config=cfg,
        initial_hash=initial_hash,
        rng=dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        ),
    )
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def run(cfg):
    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'last.pt').exists() and not cfg.get('resume'):
        raise FileExistsError('Use --resume or new output folder')
    if cfg['device'].startswith('cuda'):
        import ctypes

        code = ctypes.CDLL('libcuda.so.1').cuInit(0)
        if code:
            raise RuntimeError(f'CUDA driver initialization failed: {code}')
    torch.set_num_threads(4)
    seed_all(cfg['seed'])
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Explicit GPU UUID required')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = dict(cfg, manifest_sha256=sha(Path(cfg['data']) / 'manifest.jsonl'))
    validation = json.loads((Path(cfg['data']) / 'validation.json').read_text())
    if (
        validation['integrity'] != 'passed'
        or validation['manifest_sha256'] != cfg['manifest_sha256']
    ):
        raise ValueError('Dataset has not passed validation for this manifest')

    # 생성기를 seed별로 초기화하고 초기 가중치 해시를 기록해 A/B 조건의 동일한 출발점을 비교한다.
    g = build_generator(cfg).to(device)
    initial_hash = model_hash(g)
    if cfg.get('initialize_from') and not cfg.get('resume'):
        initial = torch.load(
            cfg['initialize_from'], map_location=device, weights_only=False
        )
        if initial['config']['manifest_sha256'] != cfg['manifest_sha256']:
            raise ValueError('Warm start dataset mismatch')
        g.load_state_dict(initial['model'])
        initial_hash = model_hash(g)

    # GAN 조건에만 판별기와 별도 optimizer를 구성한다. 생성기 구조와 기본 학습률은 두 조건이 공유한다.
    d = PatchGAN(cfg['base']).to(device) if cfg['condition'] == 'gan' else None
    og = torch.optim.Adam(g.parameters(), lr=cfg['lr'], betas=(0.5, 0.999))
    od = (
        torch.optim.Adam(d.parameters(), lr=cfg['lr'], betas=(0.5, 0.999))
        if d
        else None
    )

    # 학습 후반부에는 학습률을 선형으로 낮추며, CUDA에서만 혼합 정밀도와 gradient scaling을 적용한다.
    decay = lambda epoch: min(
        1.0, max(0.0, (cfg['epochs'] - epoch) / max(1, cfg['epochs'] // 2))
    )
    sg = torch.optim.lr_scheduler.LambdaLR(og, decay)
    sd = torch.optim.lr_scheduler.LambdaLR(od, decay) if od else None
    amp = device.type == 'cuda' and cfg['amp']
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, step, best = 0, 0, float('inf')

    # 재개 시 모델뿐 아니라 optimizer·scheduler·난수 상태도 복원해 이어지는 학습 순서를 유지한다.
    if cfg.get('resume'):
        ck = torch.load(cfg['resume'], map_location=device, weights_only=False)
        for k in (
            'manifest_sha256',
            'condition',
            'seed',
            'base',
            'cap',
            'batch',
            'epochs',
            'lr',
            'adv_weight',
            'amp',
            'train_limit',
            'val_limit',
            'architecture',
            'input_mode',
            'gradient_weight',
            'gan_start_epoch',
            'workers',
        ):
            if cfg.get(k) != ck['config'].get(k):
                raise ValueError(f'Resume config mismatch: {k}')
        g.load_state_dict(ck['model'])
        og.load_state_dict(ck['og'])
        sg.load_state_dict(ck['sg'])
        if d:
            d.load_state_dict(ck['disc'])
            od.load_state_dict(ck['od'])
            sd.load_state_dict(ck['sd'])
        scaler.load_state_dict(ck['scaler'])
        start, step, best = ck['epoch'], ck['step'], ck['best']
        initial_hash = ck['initial_hash']
        random.setstate(ck['rng']['python'])
        np.random.set_state(ck['rng']['numpy'])
        torch.set_rng_state(ck['rng']['torch'].cpu())
        if device.type == 'cuda' and ck['rng']['cuda'] is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck['rng']['cuda']])
    input_mode = cfg.get('input_mode', 'masked')
    if input_mode == 'telea':
        cache = json.loads((Path(cfg['data']) / 'telea/index.json').read_text())
        if cache['manifest_sha256'] != cfg['manifest_sha256']:
            raise ValueError('Stale Telea cache')
    train = TextDataset(
        cfg['data'], 'train', cfg['train_limit'], input_mode, cfg.get('packed', False)
    )
    val = TextDataset(
        cfg['data'], 'val', cfg['val_limit'], input_mode, cfg.get('packed', False)
    )
    vl = DataLoader(
        val,
        batch_size=cfg['batch'],
        shuffle=False,
        num_workers=cfg.get('workers', 0),
        pin_memory=device.type == 'cuda',
    )
    atomic_json(
        out / 'status.json', dict(status='initializing', pid=os.getpid(), epoch=start)
    )
    atomic_json(out / 'config.json', cfg)
    atomic_json(
        out / 'environment.json',
        dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu_visibility=os.environ.get('CUDA_VISIBLE_DEVICES'),
            gpu=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
            initial_generator_sha256=initial_hash,
            parameters=sum(p.numel() for p in g.parameters()),
            source_sha256={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
        ),
    )

    # 진단 단계에서는 가중치를 갱신하지 않고 표본 수로 가중한 masked MAE를 계산한다.
    def measure(ds):
        g.eval()
        values = []
        with torch.no_grad():
            for b in ds:
                b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                with torch.autocast(device.type, enabled=amp):
                    p = g(b['x'])
                values.append(
                    (masked_l1(p.float(), b['target'], b['mask']).item(), len(b['x']))
                )
        return sum(x * n for x, n in values) / sum(n for _, n in values)

    probe_indices = np.random.default_rng(42).choice(
        len(train), min(len(train), cfg.get('train_probe', len(train))), replace=False
    )
    train_probe = Subset(train, sorted(probe_indices.tolist()))
    if start == 0:
        atomic_json(
            out / 'initial_metrics.json',
            {
                'train_mae': measure(
                    DataLoader(
                        train_probe,
                        batch_size=cfg['batch'],
                        num_workers=cfg.get('workers', 0),
                        pin_memory=device.type == 'cuda',
                    )
                ),
                'val_mae': measure(vl),
            },
        )
    begin = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    stop = min(cfg['epochs'], cfg.get('stop_after') or cfg['epochs'])
    for epoch in range(start, stop):
        # epoch별 데이터 순서를 seed로 고정해 같은 seed의 두 조건이 동일한 미니배치를 보도록 한다.
        order_generator = torch.Generator().manual_seed(cfg['seed'] + epoch)
        loader = DataLoader(
            train,
            batch_size=cfg['batch'],
            shuffle=True,
            generator=order_generator,
            num_workers=cfg.get('workers', 0),
            pin_memory=device.type == 'cuda',
        )
        g.train()
        if d:
            d.train()
        total_l1 = total_adv = total_d = 0.0
        seen = 0
        epoch_start = time.perf_counter()
        print(
            f"[{cfg['condition']} seed={cfg['seed']}] epoch {epoch + 1}/{cfg['epochs']} · {len(train):,} train images",
            flush=True,
        )
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            og.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                p = g(b['x'])
                y = composite(b['source'], p, b['mask'])

            # 판별기 갱신: 실제 정답과 생성 결과를 비교한다. detach로 생성기까지 역전파되는 것을 끊는다.
            if d:
                for param in d.parameters():
                    param.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    dl = (
                        adversarial(d(b['x'], b['target']), b['mask'], True)
                        + adversarial(d(b['x'], y.detach()), b['mask'], False)
                    ) / 2
                scaler.scale(dl).backward()
                scaler.step(od)
                for param in d.parameters():
                    param.requires_grad_(False)
            else:
                dl = torch.zeros((), device=device)
            with torch.autocast(device.type, enabled=amp):
                # 생성기 갱신: L1·경계 기울기 손실을 결합하고 warm-up 이후 적대적 손실을 추가한다.
                l1 = masked_l1(p.float(), b['target'], b['mask'])
                adv = (
                    adversarial(d(b['x'], y), b['mask'], True)
                    if d
                    else torch.zeros((), device=device)
                )
                grad = (
                    boundary_gradient_loss(y.float(), b['target'], b['mask'])
                    if cfg.get('gradient_weight', 0)
                    else l1.new_zeros(())
                )
                adv_weight = (
                    cfg['adv_weight'] if epoch >= cfg.get('gan_start_epoch', 0) else 0.0
                )
                loss = l1 + adv_weight * adv + cfg.get('gradient_weight', 0) * grad
            if not torch.isfinite(loss + dl):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(og)
            scaler.update()
            n = len(b['x'])
            seen += n
            total_l1 += l1.item() * n
            total_adv += adv.item() * n
            total_d += dl.item() * n
            step += 1
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - epoch_start
        val_mae = measure(vl)
        train_mae = measure(
            DataLoader(
                train_probe,
                batch_size=cfg['batch'],
                num_workers=cfg.get('workers', 0),
                pin_memory=device.type == 'cuda',
            )
        )

        # 모델 선택에는 validation MAE만 사용한다. 마지막 상태는 재개용, 최적 상태는 테스트 평가용으로 저장한다.
        improved = val_mae < best
        best = min(best, val_mae)
        sg.step()
        if sd:
            sd.step()
        row = dict(
            epoch=epoch + 1,
            step=step,
            train_loss=total_l1 / seen,
            train_mae=train_mae,
            val_mae=val_mae,
            adv=total_adv / seen,
            disc=total_d / seen,
            train_seconds=train_seconds,
            samples_per_second=seen / train_seconds,
            peak_vram_mb=(
                torch.cuda.max_memory_allocated() / 2**20
                if device.type == 'cuda'
                else 0
            ),
        )
        with (out / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        save_checkpoint(
            out / 'last.pt',
            g,
            d,
            og,
            od,
            sg,
            sd,
            scaler,
            epoch + 1,
            step,
            best,
            cfg,
            initial_hash,
        )
        if improved:
            import shutil

            shutil.copyfile(out / 'last.pt', out / 'best.pt')
        atomic_json(out / 'status.json', dict(status='running', pid=os.getpid(), **row))
        elapsed = time.perf_counter() - begin
        eta = elapsed / (epoch + 1 - start) * (stop - epoch - 1)
        print(
            f"[{cfg['condition']} seed={cfg['seed']}] epoch {epoch + 1}/{cfg['epochs']} · "
            f"L1={row['train_loss']:.6f} · train MAE={train_mae:.6f} · val MAE={val_mae:.6f} · "
            f"adv={row['adv']:.4f} · disc={row['disc']:.4f} · "
            f"{row['samples_per_second']:.1f} images/s · elapsed={elapsed:.1f}s · ETA={eta:.1f}s",
            flush=True,
        )
    atomic_json(
        out / 'status.json',
        dict(
            status='completed' if stop == cfg['epochs'] else 'paused',
            pid=os.getpid(),
            epoch=stop,
            step=step,
            best_val_mae=best,
            seconds=time.perf_counter() - begin,
        ),
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume')
    p.add_argument('--stop-after', type=int)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    cfg.update(resume=a.resume, stop_after=a.stop_after)
    try:
        run(cfg)
    except Exception as exc:
        Path(cfg['out']).mkdir(parents=True, exist_ok=True)
        atomic_json(
            Path(cfg['out']) / 'status.json', dict(status='failed', error=str(exc))
        )
        raise


if __name__ == '__main__':
    main()
