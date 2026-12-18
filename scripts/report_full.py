"""Summarize all seeds without picking the best test seed."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('results/full')
    rows=list(csv.DictReader((root/'test/per_sample.csv').open()))
    methods=sorted({r['method'] for r in rows})
    by_method={m:{r['id']:r for r in rows if r['method']==m} for m in methods}
    ids=sorted(by_method['telea'])
    assert len(ids)==1000 and all(set(v)==set(ids) for v in by_method.values())
    metric_names=['masked_mae','masked_psnr','ssim','roi_lpips','boundary_mae']
    baseline={k:float(np.mean([float(by_method['telea'][i][k]) for i in ids])) for k in metric_names}
    summary={'telea':baseline,'conditions':{},'scope':'test, all three seeds averaged; not an ensemble'}
    bg={i:by_method['telea'][i]['background_id'] for i in ids}
    for condition in ['l1','gan']:
        names=[f'refiner_{condition}_seed{s}' for s in [42,43,44]]
        means={k:[float(np.mean([float(by_method[n][i][k]) for i in ids])) for n in names] for k in metric_names}
        grouped=defaultdict(list)
        for i in ids:
            value=np.mean([float(by_method[n][i]['masked_mae']) for n in names])-float(by_method['telea'][i]['masked_mae'])
            grouped[bg[i]].append(value)
        differences=np.array([np.mean(v) for v in grouped.values()])
        rng=np.random.default_rng(2026)
        draws=differences[rng.integers(0,len(differences),(5000,len(differences)))].mean(1)
        summary['conditions'][condition]={'metrics':{k:{'mean':float(np.mean(v)),'seed_std':float(np.std(v,ddof=1)),'seeds':v} for k,v in means.items()},
          'paired_background_mae_difference':float(differences.mean()),'paired_bootstrap_95ci':np.quantile(draws,[.025,.975]).tolist(),
          'relative_mae_improvement_percent':float((baseline['masked_mae']-np.mean(means['masked_mae']))/baseline['masked_mae']*100),
          'bootstrap_unit':'background; both languages together; average seed-specific error differences, not predictions'}
    (root/'aggregate.json').write_text(json.dumps(summary,indent=2))
    # Evidence that each GAN comparison shares initial G weights, data and training budget.
    fairness={}
    for seed in [42,43,44]:
        paths=[Path(f'runs/full_{c}_{seed}') for c in ['l1','gan']]
        env=[json.loads((p/'environment.json').read_text()) for p in paths]
        configs=[json.loads((p/'config.json').read_text()) for p in paths]
        match=env[0]['initial_generator_sha256']==env[1]['initial_generator_sha256']
        keys=['data','manifest_sha256','seed','architecture','base','batch','epochs','lr','gradient_weight','input_mode']
        assert match and all(configs[0][k]==configs[1][k] for k in keys)
        fairness[str(seed)]={'same_initial_generator':match,'same_controlled_settings':True,'gpu':env[0]['gpu_visibility']}
    (root/'fairness.json').write_text(json.dumps(fairness,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for j,c in enumerate(['l1','gan']):
        for seed in [42,43,44]:
            history=[json.loads(s) for s in Path(f'runs/full_{c}_{seed}/metrics.jsonl').read_text().splitlines()]
            axes[j].plot([r['epoch'] for r in history],[r['val_mae'] for r in history],label=f'seed {seed}')
        axes[j].set(title=f'Telea + learned {c} refinement',xlabel='Epoch',ylabel='Validation masked MAE')
        axes[j].grid(alpha=.2); axes[j].legend()
    fig.savefig(root/'learning_curves.png',dpi=160); fig.savefig(root/'learning_curves.svg'); plt.close(fig)
    lines=['# 본 학습 결과', '', 'GPU 0에서 학습 10,000장, 검증 1,000장, 조건별 30 epoch, seed 42·43·44의 6개 학습을 완료했다. 최선 검증 MAE 체크포인트를 고정한 후 테스트 1,000장을 평가했다.', '',
      '모델은 **Telea 복원 + 학습 잔차 보정** 방식이다. 아래 평균은 독립 모델 3개의 평가값 평균이며 앙상블 예측 결과가 아니다.', '',
      '| 방법 | Masked MAE ↓ | Masked PSNR ↑ | ROI LPIPS ↓ |', '|---|---:|---:|---:|',
      f"| Telea | {baseline['masked_mae']:.6f} | {baseline['masked_psnr']:.3f} | {baseline['roi_lpips']:.5f} |"]
    for c in ['l1','gan']:
        r=summary['conditions'][c]; m=r['metrics']
        lines.append(f"| Telea + {c.upper()} 보정 | {m['masked_mae']['mean']:.6f} ± {m['masked_mae']['seed_std']:.6f} | {m['masked_psnr']['mean']:.3f} | {m['roi_lpips']['mean']:.5f} |")
    lines+=['', '±는 seed 간 표준편차다. 다음 신뢰구간은 배경 단위 paired bootstrap이며 seed 표준편차와 다른 불확실성을 나타낸다.', '']
    for c in ['l1','gan']:
        r=summary['conditions'][c]; lo,hi=r['paired_bootstrap_95ci']
        lines.append(f"- {c.upper()}: Telea 대비 평균 MAE 개선율 {r['relative_mae_improvement_percent']:.2f}%. 보정−Telea MAE 차이의 95% bootstrap 구간 [{lo:.6f}, {hi:.6f}]. 음수는 보정 모델의 오차가 낮음을 뜻한다.")
    lines+=['', '## 원인 분석과 변경', '',
      '초기 5 epoch 모델은 아직 수렴하지 않았고 단순한 배경에서도 큰 오차를 보였다. 기존 모델을 추가 학습한 대조 결과와 구조적 가설은 [원인 분석](../diagnosis/ANALYSIS.md)에 기록했다. 픽셀을 처음부터 생성하던 구조를 Telea의 국소 복원값에서 잔차를 학습하는 구조로 바꾸고 원래 해상도 skip connection과 경계 기울기 손실을 추가했다. 각 구조 변경의 독립 기여도를 분리한 실험은 아니다.', '',
      'A/B는 동일 생성기 초기 가중치·데이터·학습량을 공유하며 적대적 손실 사용 여부를 비교한다. 모든 seed를 보고했고 최종 테스트는 모델 선택에 사용하지 않았다.', '',
      '## 재현과 제한', '',
      '- 데이터 원본 6,000개, 한·영 12,000장. 원본 ID/해시 분할, 이전 파일럿 분할 보존, 근접 중복 검사, 마스크 밖 원본 일치를 검사했다.',
      '- 학습 로그·체크포인트: `runs/full_{l1,gan}_{42,43,44}`. 세부 수치: `test/per_sample.csv`, `aggregate.json`. 선택 고정 증거: `frozen_selection.json`.',
      '- LPIPS는 합집합 bbox + 16px 여백, 128×128 리사이즈, AlexNet v0.1을 사용한다. 전체 SSIM은 원본 복사 영역의 영향을 받는 보조 지표다.',
      '- 정확한 합성 마스크와 단문 중심 평가다. OCR·번역 오차, 실제 촬영 장면 일반화, Colab 실행은 이 결과로 검증되지 않는다.',
      '- 원래 배경에 있던 문자는 남을 수 있다. 근접 중복 검사가 모든 유사 이미지를 제거했다는 보장은 없다.', '',
      '![검증 곡선](learning_curves.png)', '', '![테스트 예시](test/comparison.jpg)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
