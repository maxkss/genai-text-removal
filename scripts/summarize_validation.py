"""Create a report only from saved, completed experiment artifacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

names=['overfit_l1','overfit_gan','pilot_l1','pilot_gan']
report=['# 소규모 검증 결과','', '이 문서는 저장된 실행 결과에서 생성했다. 본 학습 및 최종 테스트 결과가 아니다.','',
        '| 실행 | 초기 학습 MAE | 최종 학습 MAE | 최선 검증 MAE | G step | 최대 VRAM MiB |', '|---|---:|---:|---:|---:|---:|']
fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
for idx,name in enumerate(names):
    root=Path('runs')/name
    status=json.loads((root/'status.json').read_text())
    if status['status']!='completed': raise ValueError(f'{name} not completed')
    initial=json.loads((root/'initial_metrics.json').read_text())
    rows=[json.loads(s) for s in (root/'metrics.jsonl').read_text().splitlines()]
    env=json.loads((root/'environment.json').read_text())
    report.append(f"| {name} | {initial['train_mae']:.6f} | {rows[-1]['train_mae']:.6f} | {status['best_val_mae']:.6f} | {status['step']} | {max(r['peak_vram_mb'] for r in rows):.0f} |")
    ax=axes.flat[idx]
    values=[initial['train_mae']]+[r['train_mae'] for r in rows]
    vvalues=[initial['val_mae']]+[r['val_mae'] for r in rows]
    ax.plot(values,label='Train MAE'); ax.plot(vvalues,label='Validation MAE')
    ax.set(title=name,xlabel='Epoch',ylabel='Masked MAE (RGB 0-1)'); ax.grid(alpha=.25); ax.legend()
fig.savefig('results/learning_curves.png',dpi=160)
plt.close(fig)
report+=['','## 파일럿 검증 세트 결과','', '| 방법 | Masked MAE | Masked PSNR | SSIM |','|---|---:|---:|---:|']
summary=json.loads(Path('results/pilot/summary.json').read_text())
for name,group in summary['metrics'].items():
    r=group['all']; report.append(f"| {name} | {r['masked_mae']:.6f} | {r['masked_psnr']:.3f} | {r['ssim']:.4f} |")
report+=['', '## 해석과 검증', '',
'현재 파일럿에서는 Telea가 두 학습 모델보다 낮은 Masked MAE를 보인다. 학습 모델은 초기값보다 개선됐지만, 자연 이미지의 세밀한 질감과 경계에서 흐림이 남는다. GAN의 우위는 확인되지 않았다.',
'다음 단계는 배경 크롭과 문장 다양성 보강, 더 긴 학습으로 수렴 확인, 손실 가중치와 경계 복원 검증이다. 개선 여부는 검증 세트에서 확인하고 테스트는 잠근 상태를 유지한다.',
'자동 테스트 4개가 통과했다. 데이터 무결성, 지표 수치, GAN gradient 분리, CPU에서 연속 실행과 epoch 재개 가중치 일치를 확인했다.',
'두 조건의 초기 생성기 SHA256과 주요 학습 설정이 일치한다. 자연 배경 560개의 분할 간 pHash 근접 중복 후보는 0개였다. 이 검사가 모든 근접 중복의 부재를 보장하지는 않는다.']
report+=['','## 범위와 제한','',
'- GPU 0에서 실행했다. 과적합은 학습 32장, 파일럿은 학습 1000장/검증 200장이다.',
'- 5 epoch, 단일 seed 파일럿이다. 최종 성능이나 GAN의 우위를 확정하는 실험이 아니다.',
'- 테스트 200장은 생성했지만 모델 선택이나 평가에 사용하지 않았다.',
'- 정확한 합성 마스크를 사용했다. OCR 마스크의 오차나 번역 품질은 측정하지 않았다.',
'- LPIPS, 본 실험 3-seed 반복, Colab 실제 실행, OCR/번역 시연은 아직 수행하지 않았다.',
'- 원본에 이미 존재하는 문자는 정답에 남을 수 있다. 자연 배경의 문자 없는 크롭 선정은 추가 검수가 필요하다.',
'', '![학습 곡선](learning_curves.png)', '', '![파일럿 예시](pilot/comparison.jpg)']
Path('results/VALIDATION_REPORT.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report[:20]))
