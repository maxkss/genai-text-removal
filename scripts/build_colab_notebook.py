"""Build a self-contained Colab notebook from the reviewed project sources."""

import json
import black
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(
        dict(cell_type='markdown', metadata={}, source=s.strip().splitlines(True))
    )


def code(s, **metadata):
    if not s.lstrip().startswith('%%'):
        s = black.format_str(
            s.strip(), mode=black.Mode(line_length=88, string_normalization=False)
        )
    cells.append(
        dict(
            cell_type='code',
            metadata=metadata,
            source=s.strip().splitlines(True),
            execution_count=None,
            outputs=[],
        )
    )


md(
    '''# 한·영 문자 제거와 배경 복원
## Telea 기반 잔차 보정과 적대적 학습의 비교

문자가 합성된 이미지에서 문자 영역을 제거하고 배경을 복원한다. OpenCV Telea를 기준선으로 두고, L1·경계 기울기 손실로 학습한 잔차 보정 모델(A)과 적대적 손실을 추가한 모델(B)을 비교한다. 입력은 RGB 이미지와 합성 문자 마스크이며, 출력은 복원된 RGB 이미지이다.

**본 과제에서 구현·학습한 대상은 A(L1 잔차 보정)와 B(GAN 잔차 보정)이다.** Telea는 OpenCV의 기존 알고리즘을 사용하는 비교 기준선이다. 두 모델은 Telea 결과를 입력으로 받아 배경 복원 잔차를 학습한다.

| 그림·표의 표기 | 역할 | 구현·학습 범위 |
|---|---|---|
| **Baseline · Telea** (회색) | 기존 기준선 | OpenCV Telea를 그대로 적용 |
| **Ours A · L1 refiner** (파랑) | 본 과제 모델 A | 잔차 보정 모델 구현, L1·경계 기울기 손실로 학습 |
| **Ours B · GAN refiner** (주황) | 본 과제 모델 B | 동일 생성기에 조건부 PatchGAN 학습을 결합 |
| **Target · Ground truth** | 정답 배경 | 모델 출력과 비교할 원본 이미지 |

본 과제의 작업은 한·영 합성 데이터 구성, 잔차 보정 모델과 학습 파이프라인 구현, 두 손실 조건의 통제 비교 및 정량·정성 평가이다. Telea, U-Net 계열 구조와 PatchGAN은 기존 방법을 활용한다.

실험은 **데이터 구성 → 모델 학습 → 검증 기반 모델 선택 → 테스트 평가 → 결과 분석** 순서로 진행한다. 동일한 배경의 한국어·영어 이미지 쌍으로 언어별 성능을 비교하며, 마스크 내부 오차와 지각 품질을 함께 측정한다.

| 실행 설정 | 데이터(train / val / test) | Epoch | Seed | 용도 |
|---|---:|---:|---|---|
| `pretrained` (기본) | 10,000 / 1,000 / 1,000 | 30 | 42, 43, 44 | A6000 가중치 6개와 테스트 데이터로 평가 |
| `train` · `pilot` | 1,000 / 200 / 200 | 10 | 42 | 축소 학습 실험 |
| `train` · `full` | 10,000 / 1,000 / 1,000 | 30 | 42, 43, 44 | 전체 학습 실험 |
| `train` · `smoke` | 64 / 16 / 16 | 2 | 42 | 실행 과정 확인 |

기본 모드는 공개 GitHub Release에서 가중치와 테스트 데이터를 내려받는다. 직접 학습은 `ACTION='train'`과 `TRAIN_MODE`로 선택한다.'''
)
code('''from pathlib import Path
import os
import sys
import json
import subprocess
import hashlib
import zipfile
import time

NOTEBOOK_VERSION = '2026-12-18.7'
print('Notebook version:', NOTEBOOK_VERSION)
WORK = Path('/content/genai_text_removal').resolve()
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)

# 실행 경로와 장치 설정
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['PYTHONPATH'] = str(WORK / 'src')
os.environ['TORCH_HOME'] = str(WORK / '.cache/torch')
os.environ['MPLCONFIGDIR'] = str(WORK / '.cache/matplotlib')
for folder in ['src/text_removal', 'scripts', 'configs', 'results', 'runs']:
    Path(folder).mkdir(parents=True, exist_ok=True)

def command(*args):
    started = time.perf_counter()
    print('실행:', ' '.join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True, cwd=WORK)
    print(f'완료 · {time.perf_counter() - started:.1f}초', flush=True)
''')
md(
    '''## 1. 모델과 처리 과정
데이터 합성, 모델, 학습과 평가 구현을 다음 함수로 구성한다.

| 주요 함수 | 입력 | 출력·역할 |
|---|---|---|
| `prepare` / `validate` | 데이터 경로, 분할별 장수, 자연 배경 목록 | 이미지·마스크·정답, manifest 생성 및 무결성 검사 |
| `TextDataset` | 데이터 경로와 분할 | 4채널 입력, 3채널 정답, 1채널 마스크 |
| `ResidualRefiner.forward` | Telea RGB + 마스크 `[N,4,H,W]` | 잔차를 더한 복원 RGB `[N,3,H,W]` |
| `PatchGAN.forward` | 조건 입력과 정답/복원 이미지 | 패치별 진위 로짓 |
| `run` | 학습 설정 | epoch 로그, 검증 best/last 체크포인트 |
| `evaluate` | 체크포인트, 평가 분할 | 샘플별 CSV, 집계 JSON, 비교 이미지 |

생성기는 `clip(Telea + 0.25·tanh(잔차), 0, 1)`을 출력합니다. 마스크 밖은 입력을 그대로 복사합니다. 두 조건 모두 `L_mask + 0.1 L_gradient`를 사용하고, B만 warm-up 후 `0.001 L_adv`를 더합니다. 판별기는 마스크 점유율로 가중한 BCE를 사용합니다. 잔차 출력층은 0으로 초기화하므로 학습 시작점은 Telea와 같습니다.'''
)
files = (
    ['pyproject.toml']
    + [
        str(p.relative_to(ROOT))
        for p in sorted((ROOT / 'src/text_removal').glob('*.py'))
    ]
    + [
        f'scripts/{n}.py'
        for n in ['fetch_coco', 'prepare_full', 'cache_telea', 'pack_dataset']
    ]
)
for name in files:
    code(f'%%writefile {name}\n' + (ROOT / name).read_text(), cellView='form')
md(
    '''## 2. 실행 환경
PyTorch로 학습·추론을 수행하고, OpenCV로 Telea 복원, Noto CJK 폰트로 한·영 문자 합성을 수행한다. 아래 출력은 이번 실행에 사용한 장치와 주요 라이브러리 버전이다.'''
)
code('''command('apt-get', 'update', '-qq')
command('apt-get', 'install', '-y', '-qq', 'fonts-noto-cjk')
command(sys.executable, '-m', 'pip', 'install', '-q', '-e', '.', 'torchvision', 'pandas')

# 이전 실행에서 import한 프로젝트 모듈도 새 소스로 다시 불러옵니다.
import importlib
for module_name in list(sys.modules):
    if module_name == 'text_removal' or module_name.startswith('text_removal.'):
        del sys.modules[module_name]
importlib.invalidate_caches()
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU', 'torch:', torch.__version__)

sys.path.insert(0, str(WORK / 'src'))
from text_removal.data import prepare, validate, sha
from text_removal.train import run
from text_removal.evaluate import evaluate
from IPython.display import display, Image as DisplayImage
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown
import cv2
from PIL import Image

plt.rcParams.update({
    'figure.dpi': 100, 'savefig.dpi': 160, 'font.size': 11,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'lines.linewidth': 2.2, 'axes.spines.top': False, 'axes.spines.right': False,
})

# 표와 그림에서 기준선과 본 과제의 두 모델을 같은 이름으로 표시한다.
MODEL_LABELS = {'telea': 'Baseline · Telea', 'l1': 'Ours A · L1 refiner', 'gan': 'Ours B · GAN refiner'}
def method_label(name):
    if name == 'telea':
        return MODEL_LABELS['telea']
    for condition in ['l1', 'gan']:
        if name.startswith(f'refiner_{condition}_seed'):
            return MODEL_LABELS[condition] + ' · seed ' + name.rsplit('seed', 1)[1]
    return name

display(pd.DataFrame([{
    'Python': sys.version.split()[0],
    'PyTorch': torch.__version__,
    'NumPy': np.__version__,
    'OpenCV': cv2.__version__,
    'Device': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU',
}]))
''')
md(
    '''## 3. 실험 설계
두 조건은 같은 seed에서 생성기 초기값, 데이터 순서, batch 크기와 학습 횟수를 공유한다. 모델은 validation masked MAE가 가장 낮은 epoch에서 선택하고, 선택된 가중치로 test를 평가한다.

`pretrained`의 학습 곡선은 A6000 학습 기록이며, 테스트 지표와 복원 이미지는 현재 실행에서 계산한다. `train`은 데이터 준비부터 학습·평가까지 수행한다.'''
)
code('''ACTION = 'pretrained'  # 'pretrained': 기존 A6000 가중치 / 'train': 직접 학습
TRAIN_MODE = 'pilot'  # 직접 학습 시 'smoke', 'pilot', 'full'
BUNDLE_URL = 'https://github.com/maxkss/genai-text-removal/releases/download/a6000-v1/a6000_pretrained_test.zip'
BUNDLE_PATH = '/content/a6000_pretrained_test.zip'  # 다운로드 캐시; 기존 로컬 파일 경로도 가능
EXPERIMENT = 'v1'  # 실험 이름
assert ACTION in ('pretrained', 'train')
assert TRAIN_MODE in ('smoke', 'pilot', 'full')
assert EXPERIMENT and all(c.isalnum() or c in '-_' for c in EXPERIMENT)

# 실행 모드에서 데이터 규모·학습 횟수·seed를 함께 선택하고, 같은 실험 이름의 결과를 한 경로에 모은다.
MODE = 'pretrained' if ACTION == 'pretrained' else TRAIN_MODE
settings = {
    'pretrained': dict(counts=[10000,1000,1000], epochs=30, seeds=[42,43,44], batch=64, warmup=3),
    'smoke': dict(counts=[64,16,16], epochs=2, seeds=[42], batch=8, warmup=0),
    'pilot': dict(counts=[1000,200,200], epochs=10, seeds=[42], batch=16, warmup=3),
    'full': dict(counts=[10000,1000,1000], epochs=30, seeds=[42,43,44], batch=64, warmup=3),
}[MODE]
BUNDLE_ROOT = WORK / 'pretrained/a6000_v1'
DATA = BUNDLE_ROOT / 'data/full' if ACTION == 'pretrained' else WORK / 'data' / MODE
OUT = WORK / 'results' / f'colab_{MODE}_{EXPERIMENT}'
RUNS = BUNDLE_ROOT / 'runs' if ACTION == 'pretrained' else WORK / 'runs' / f'colab_{MODE}_{EXPERIMENT}'
OUT.mkdir(parents=True, exist_ok=True)
if ACTION == 'train': RUNS.mkdir(parents=True, exist_ok=True)
def run_folder(condition, seed):
    return RUNS / (f'full_{condition}_{seed}' if ACTION == 'pretrained' else f'refiner_{condition}_seed{seed}')
record = json.loads(json.dumps(dict(action=ACTION, mode=MODE, experiment=EXPERIMENT, **settings)))
record_path = OUT / 'experiment.json'
if record_path.exists():
    assert json.loads(record_path.read_text()) == record, '설정 변경 시 새 EXPERIMENT 사용'
record_path.write_text(json.dumps(record, indent=2))
print(f"실험 {EXPERIMENT} · {MODE} · batch {settings['batch']} · {settings['epochs']} epochs")
print(f"데이터 train/val/test: {settings['counts']} · seeds: {settings['seeds']}")
print('선택한 실행:', 'A6000 가중치 평가 (학습 생략)' if ACTION == 'pretrained' else f'직접 학습: {MODE}')
print('데이터 경로:', DATA)
print('결과 경로:', OUT)

# 직접 학습 데이터는 생성 설정을 기준으로 재사용한다. 새 데이터만 합성하고 기존 데이터는 다시 검증한다.
def prepare_training_data(root, counts, natural_manifest=None):
    root = Path(root)
    if (root/'manifest.jsonl').exists():
        generation = json.loads((root/'generation.json').read_text())
        expected_natural = .8 if natural_manifest else 0
        if generation['counts'] != list(counts) or generation['seed'] != 42 or generation['natural_fraction'] != expected_natural:
            raise RuntimeError(f'기존 데이터 설정이 다릅니다: {root}. 별도 경로를 사용하세요.')
        print('기존 데이터 검증 후 재사용:', root)
        return validate(root)
    previous_cwd = Path.cwd()
    try:
        os.chdir(WORK)  # COCO 출처 목록의 프로젝트 상대 경로를 해석합니다.
        return prepare(root, tuple(counts), natural_manifest=natural_manifest)
    finally:
        os.chdir(previous_cwd)

def require_ready(previous_step, *paths):
    expected_mode = 'pretrained' if ACTION == 'pretrained' else TRAIN_MODE
    expected_data = BUNDLE_ROOT/'data/full' if ACTION == 'pretrained' else WORK/'data'/TRAIN_MODE
    expected_out = WORK/'results'/f'colab_{expected_mode}_{EXPERIMENT}'
    expected_runs = BUNDLE_ROOT/'runs' if ACTION == 'pretrained' else WORK/'runs'/f'colab_{expected_mode}_{EXPERIMENT}'
    current_record = dict(action=ACTION, mode=MODE, experiment=EXPERIMENT, **settings)
    if MODE != expected_mode or DATA != expected_data or OUT != expected_out or RUNS != expected_runs or record != current_record:
        raise RuntimeError('실행 설정이 서로 다릅니다. 3. 실험 설정 셀 전체를 다시 실행한 뒤 순서대로 진행하세요.')
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise RuntimeError(f'{previous_step} 단계를 먼저 정상 완료해야 합니다. '
                           f'ACTION={ACTION}, MODE={MODE}. 없는 파일: {missing}. '
                           '앞선 셀에서 가장 처음 발생한 오류를 해결한 뒤 다시 실행하세요.')

# 표본×방법 조합의 완전성과 지표를 확인한 뒤, 뒤쪽 보고서 셀들이 공유할 평가 표를 읽는다.
def read_test_results():
    require_ready('7. 최종 테스트 평가', OUT/'test/per_sample.csv')
    frame = pd.read_csv(OUT/'test/per_sample.csv')
    metrics = ['masked_mae','masked_psnr','ssim','roi_lpips','boundary_mae']
    methods = {'telea'} | {f'refiner_{c}_seed{s}' for s in settings['seeds'] for c in ['l1','gan']}
    test_ids = {r['id'] for r in map(json.loads, (DATA/'manifest.jsonl').read_text().splitlines()) if r['split']=='test'}
    assert len(test_ids) == settings['counts'][2], '테스트 데이터 개수 불일치'
    assert set(frame.method) == methods, '평가 방법 누락 또는 이전 결과 혼입'
    assert not frame.duplicated(['id','method']).any(), '중복 평가 결과'
    assert all(set(g.id) == test_ids for _,g in frame.groupby('method')), '테스트 샘플 누락'
    assert np.isfinite(frame[metrics].to_numpy()).all(), '유효하지 않은 평가 지표'
    assert (frame.outside_max == 0).all(), '마스크 밖 픽셀 변경'
    return frame, frame.groupby('method')[metrics].mean(), metrics

# 현재 실험·가중치·코드의 해시로 평가 결과를 연결해 집계와 그림이 같은 실행을 설명하도록 한다.
def completed_test_results():
    require_ready('7. 최종 테스트 평가', DATA/'manifest.jsonl', OUT/'evaluation_complete.json')
    state = json.loads((OUT/'evaluation_complete.json').read_text())
    expected_checkpoints = {str(run_folder(c,s)/'best.pt') for s in settings['seeds'] for c in ['l1','gan']}
    if state['experiment'] != record or state['manifest_sha256'] != sha(DATA/'manifest.jsonl') or set(state['checkpoints']) != expected_checkpoints:
        raise RuntimeError('현재 설정과 평가 결과가 다릅니다. 6번과 7번 셀을 다시 실행하세요.')
    files = {**state['checkpoints'], **{str(WORK/p):h for p,h in state['source_sha256'].items()},
             **{str(OUT/p):h for p,h in state['artifacts'].items()}}
    if any(not Path(p).is_file() or sha(p) != h for p,h in files.items()):
        raise RuntimeError('평가 이후 코드·가중치·결과 파일이 변경되었습니다. 7번 셀을 다시 실행하세요.')
    return read_test_results()
''')
md(
    '''### A6000 학습 결과 불러오기
패키지는 6개 체크포인트, 학습 로그, 테스트 이미지 1,000장과 원본 데이터 명세를 포함한다. 다운로드·파일 확인을 마친 뒤 모델 수와 데이터 규모를 출력한다.'''
)
bundle_hash = (ROOT / 'artifacts/a6000_pretrained_test.sha256').read_text().split()[0]
code("""require_ready('3. 실험 설정')
if ACTION == 'pretrained':
    from text_removal.pretrained import download_bundle, load_bundle

    # 가중치·로그·테스트 데이터 패키지를 내려받고, 동일한 평가 입력을 재현할 수 있도록 파일을 확인한다.
    bundle_path = download_bundle(BUNDLE_URL, BUNDLE_PATH, EXPECTED_BUNDLE_SHA256)
    bundle_info = load_bundle(bundle_path, BUNDLE_ROOT, EXPECTED_BUNDLE_SHA256)
    print('가중치 검증:', len(bundle_info['checkpoints']), '개 / 테스트:', bundle_info['test_samples'], '장')
else:
    print('직접 학습 모드: 기존 가중치 패키지 불필요')
""".replace('EXPECTED_BUNDLE_SHA256', repr(bundle_hash)))
md(
    '''## 4. 데이터 구성과 입력 예시
한 배경에 한국어와 영어 문장을 각각 합성한다. 두 언어의 마스크 면적 차이는 2.5%p 이내로 맞추고, 배경과 문장을 train·validation·test로 분리한다. pilot과 full은 자연 배경 80%를 사용하며, smoke는 절차적 배경을 사용한다. 자연 배경은 COCO val2017에서 가져오고 출처는 `data/coco/sources.json`에 기록한다.

아래 표와 그림은 분할·언어별 표본 수, 마스크 면적 분포, 문자 이미지·마스크·정답 배경의 관계를 보여준다. 기본 모드의 픽셀 통계와 예시는 패키지에 포함된 test를 대상으로 한다.'''
)
code('''require_ready('3. 실험 설정')
if ACTION == 'train':
    # 직접 학습에서는 배경 수집 → 한·영 합성 → 데이터 검증 → Telea 캐시 순서로 준비한다.
    if MODE != 'smoke':
        command(sys.executable, 'scripts/fetch_coco.py', '--count', 5000 if MODE == 'full' else 560)
    if MODE == 'full':
        prepare_training_data(WORK/'data/pilot', (1000,200,200), natural_manifest=WORK/'data/coco/sources.json')
        command(sys.executable, 'scripts/prepare_full.py')
    else:
        prepare_training_data(DATA, tuple(settings['counts']), natural_manifest=None if MODE == 'smoke' else WORK/'data/coco/sources.json')
    validation = validate(DATA)
    assert validation['integrity'] == 'passed'
    display(validation)
    command(sys.executable, 'scripts/cache_telea.py', DATA)
    if MODE == 'full':
        command(sys.executable, 'scripts/pack_dataset.py', DATA)
    records = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text().splitlines()]
    display(pd.DataFrame(records).groupby(['split','language']).size().rename('samples').to_frame())
else:
    require_ready('A6000 가중치 패키지 불러오기', DATA/'manifest.jsonl')
    print('평가 데이터: A6000 실험의 test 분할 1,000장')
    records = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text().splitlines()]
    display(pd.DataFrame([r for r in records if r['split']=='test']).groupby('language').size().rename('test samples').to_frame())
''')
code('''require_ready('데이터 구성', DATA / 'manifest.jsonl')
records = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text().splitlines()]
metadata = pd.DataFrame(records)
observed = metadata[metadata['split'] == 'test'] if ACTION == 'pretrained' else metadata

# 분할 규모와 관측 대상의 마스크 면적 분포
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
counts = metadata.groupby(['split', 'language']).size().unstack(fill_value=0)
counts.reindex(['train', 'val', 'test']).plot.bar(ax=axes[0], rot=0)
axes[0].set(title='Dataset manifest', ylabel='Images', xlabel='Split')
for language, group in observed.groupby('language'):
    axes[1].hist(group.mask_ratio * 100, bins=15, alpha=.6, label=language)
axes[1].set(title='Mask area distribution', xlabel='Image area (%)', ylabel='Images')
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / 'data_distribution.png')
plt.show()
display(observed.groupby(['split', 'language', 'background_kind']).agg(
    images=('id', 'size'), mean_mask_ratio=('mask_ratio', 'mean')
))

# 첫 테스트 배경의 한·영 합성 쌍
preview = metadata[metadata['split'] == 'test'].head(2)
fig, axes = plt.subplots(2, 3, figsize=(8, 5))
for row_index, (_, row) in enumerate(preview.iterrows()):
    for col_index, field in enumerate(['source', 'mask', 'target']):
        with Image.open(DATA / row[field]) as im:
            axes[row_index, col_index].imshow(np.asarray(im), cmap='gray' if field == 'mask' else None)
        axes[row_index, col_index].set_title(f'{row["language"]} · {field}')
        axes[row_index, col_index].axis('off')
fig.tight_layout()
fig.savefig(OUT / 'data_examples.png')
plt.show()
print(f'데이터 구성 완료 · manifest {len(metadata):,}장 · 관측 대상 {len(observed):,}장')
''')
md(
    '''## 5. 두 조건의 학습과 가중치 선택
A는 마스크 내부 L1 손실과 경계 기울기 손실을 사용한다. B는 같은 목적함수에 조건부 PatchGAN의 적대적 손실을 더한다. 생성기 출력층의 초기값은 0이므로 두 모델은 Telea 결과에서 출발한다.

매 epoch의 L1, 진단 표본 train MAE, 전체 validation MAE, 적대적 손실, 판별기 손실과 처리 속도를 기록한다. `pretrained`는 A6000 학습 가중치를 선택하고, `train`은 설정한 epoch까지 학습한다.'''
)
code('''require_ready('데이터 준비 또는 가중치 패키지 불러오기', DATA/'manifest.jsonl')
if ACTION == 'train':
    checkpoints = []
    for seed in settings['seeds']:
        for condition in ['l1', 'gan']:
            print(f'모델 학습 · 조건={condition} · seed={seed} · epochs={settings["epochs"]}', flush=True)
            name = f'refiner_{condition}_seed{seed}'
            folder = run_folder(condition, seed)
            cfg = dict(data=str(DATA), out=str(folder), device=DEVICE, seed=seed,
                       architecture='telea_refiner', input_mode='telea', base=16, cap=256,
                       batch=settings['batch'], epochs=settings['epochs'], lr=0.0002,
                       adv_weight=0.001, gradient_weight=0.1, gan_start_epoch=settings['warmup'],
                       amp=DEVICE == 'cuda', train_limit=None, val_limit=None, train_probe=256,
                       condition=condition, workers=0, packed=MODE == 'full', label=name)
            state = folder / 'status.json'

            # 완료된 모델은 읽어오고, 중단된 모델은 마지막 epoch부터 이어서 학습한다.
            if (folder / 'config.json').exists():
                previous = json.loads((folder / 'config.json').read_text())
                for key in ('data', 'out'):
                    previous[key] = str((WORK / previous[key]).resolve())
                assert all(previous.get(k) == v for k,v in cfg.items()), '기존 실행 설정 불일치'
                assert previous['manifest_sha256'] == sha(DATA / 'manifest.jsonl')
            if state.exists() and json.loads(state.read_text())['status'] == 'completed':
                print('이미 완료:', name)
            else:
                if (folder / 'last.pt').exists():
                    cfg['resume'] = str(folder / 'last.pt')
                run(cfg)
            assert (folder / 'best.pt').exists()
            checkpoints.append(str(folder / 'best.pt'))

    # 같은 seed에서 초기 생성기 가중치가 같은지 검증
    for seed in settings['seeds']:
        envs = [json.loads((run_folder(c, seed) / 'environment.json').read_text()) for c in ['l1','gan']]
        assert envs[0]['initial_generator_sha256'] == envs[1]['initial_generator_sha256']
    print('완료한 모델:', len(checkpoints))
else:
    checkpoints = [str(run_folder(c, seed) / 'best.pt') for seed in settings['seeds'] for c in ['l1','gan']]
    assert all(Path(p).is_file() for p in checkpoints)
    print('선택한 A6000 모델:', len(checkpoints), '개')
''')
md(
    '''## 6. 학습 곡선과 선택된 모델
train MAE는 고정된 최대 256장의 진단 표본에서, validation MAE는 검증 분할 전체에서 측정한다. 학습·검증 오차, L1 손실과 GAN 손실의 변화를 함께 표시하고, 모델별 최적 epoch와 검증 성능을 요약한다.'''
)
code('''require_ready('가중치 선택 또는 두 조건 학습', DATA/'manifest.jsonl',
              *[run_folder(c,s)/'metrics.jsonl' for s in settings['seeds'] for c in ['l1','gan']])
checkpoints = [str(run_folder(c,s)/'best.pt') for s in settings['seeds'] for c in ['l1','gan']]
require_ready('가중치 선택 또는 두 조건 학습', *checkpoints)
print('학습곡선 출처:', '기존 A6000 학습' if ACTION == 'pretrained' else '현재 런타임 학습')

# 학습·검증 오차와 목적함수의 변화
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
selected_rows = []
for column, condition in enumerate(['l1', 'gan']):
    for seed in settings['seeds']:
        logs = pd.read_json(run_folder(condition, seed) / 'metrics.jsonl', lines=True)
        best = logs.loc[logs.val_mae.idxmin()]
        axes[0, column].plot(logs.epoch, logs.val_mae, label=f'val · {seed}')
        axes[0, column].plot(logs.epoch, logs.train_mae, '--', alpha=.6, label=f'train · {seed}')
        axes[0, column].scatter(best.epoch, best.val_mae, marker='*', s=100)
        axes[1, 0].plot(logs.epoch, logs.train_loss, label=f'{"Ours A" if condition == "l1" else "Ours B"} · {seed}')
        if condition == 'gan':
            axes[1, 1].plot(logs.epoch, logs.adv, label=f'generator adv · {seed}')
            axes[1, 1].plot(logs.epoch, logs.disc, '--', label=f'discriminator · {seed}')
        selected_rows.append(dict(condition=condition, seed=seed, best_epoch=int(best.epoch),
                                  best_val_mae=best.val_mae, final_train_mae=logs.iloc[-1].train_mae,
                                  train_seconds=logs.train_seconds.sum()))
    axes[0, column].set(title=MODEL_LABELS[condition], ylabel='Masked MAE')
axes[1, 0].set(title='Our models: training L1', ylabel='Loss')
axes[1, 1].set(title='Ours B: GAN losses', ylabel='Loss')
for ax in axes.flat:
    ax.set_xlabel('Epoch')
    ax.legend(fontsize=9)
    ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(OUT / 'learning_curves.png')
plt.show()
selected_models = pd.DataFrame(selected_rows)
display(selected_models.assign(condition=selected_models.condition.map(MODEL_LABELS)))
selected_models.to_csv(OUT / 'selected_models.csv', index=False)
print(f'모델 선택 완료 · {len(selected_models)}개 · validation MAE 기준')

# validation으로 선택한 체크포인트와 데이터 해시를 고정해 테스트에서 평가한 모델을 기록한다.
frozen = dict(checkpoints={p:sha(p) for p in checkpoints}, manifest_sha256=sha(DATA/'manifest.jsonl'),
              selection='minimum validation masked MAE', test_used_for_selection=False, training_origin='A6000' if ACTION=='pretrained' else 'current runtime')
fpath = OUT / 'frozen_selection.json'
if fpath.exists():
    previous = json.loads(fpath.read_text())
    previous['checkpoints'] = {str((WORK/p).resolve()):h for p,h in previous['checkpoints'].items()}
    assert previous == frozen, '테스트 평가 후 모델 변경: 별도 연구로 분리하세요.'
fpath.write_text(json.dumps(frozen, indent=2))
''')
md('''## 7. 테스트 성능
Telea와 모든 모델을 동일한 테스트 이미지에서 평가한다. 진행 로그는 처리 이미지 수, 완료율, 경과 시간과 예상 남은 시간을 표시한다.

| 지표 | 측정 대상 | 방향 |
|---|---|---|
| Masked MAE | 마스크 내부의 평균 절대 오차 | 낮을수록 좋음 |
| Masked PSNR | 마스크 내부의 신호 대 잡음비 | 높을수록 좋음 |
| ROI LPIPS | 문자 영역 bbox + 16px 여백, 128×128, AlexNet v0.1 | 낮을수록 좋음 |
| Boundary MAE | 마스크 경계 주변 오차 | 낮을수록 좋음 |
| SSIM | 전체 이미지 구조 유사도 | 높을수록 좋음 |

마스크 밖 픽셀은 입력에서 복사한다. 따라서 전체 SSIM은 보조 지표로 해석한다.''')
code(
    '''require_ready('6. 학습 곡선과 검증 기준 모델 선택', DATA/'manifest.jsonl', OUT/'frozen_selection.json')
checkpoints = [str(run_folder(c,s)/'best.pt') for s in settings['seeds'] for c in ['l1','gan']]
require_ready('가중치 선택 또는 두 조건 학습', *checkpoints)
frozen = json.loads((OUT/'frozen_selection.json').read_text())
assert frozen['manifest_sha256'] == sha(DATA/'manifest.jsonl'), '모델 선택 후 데이터가 변경되었습니다.'
assert {str((WORK/p).resolve()):h for p,h in frozen['checkpoints'].items()} == {p:sha(p) for p in checkpoints}, '모델 선택 후 가중치가 변경되었습니다.'

# 평가 산출물 초기화
for name in ['evaluation_complete.json','condition_summary.csv','detail_comparison.png','failures_l1.csv','failures_gan.csv','method_means.csv']:
    (OUT/name).unlink(missing_ok=True)

# 모든 체크포인트와 Telea를 같은 테스트 분할에서 평가하고, 이후 표와 그림은 이 결과 파일에서 생성한다.
evaluate(str(DATA), checkpoints, str(OUT/'test'), device=DEVICE, split='test', with_lpips=True)
df, table, metric_names = read_test_results()
evaluation_state = dict(experiment=record, manifest_sha256=sha(DATA/'manifest.jsonl'),
                        checkpoints={p:sha(p) for p in checkpoints},
                        source_sha256={str(p.relative_to(WORK)):sha(p) for p in (WORK/'src').rglob('*.py')},
                        artifacts={name:sha(OUT/name) for name in ['test/per_sample.csv','test/summary.json','test/comparison.jpg']})
(OUT/'evaluation_complete.json').write_text(json.dumps(evaluation_state,indent=2))
display(table.rename(index=method_label))
table.to_csv(OUT / 'method_means.csv')
'''
)
md(
    '''## 8. 조건별 성능과 오차 분포
모델별 테스트 평균을 조건별로 집계하고, 학습 seed 사이의 표준편차를 계산한다. 단일 seed의 표준편차는 결측값으로 표시한다. MAE 차이의 95% 신뢰구간은 같은 배경의 한·영 이미지를 묶어 5,000회 bootstrap한 결과이며, 학습 seed 평균을 고정한 데이터 표본 변동을 나타낸다.

성능 막대그래프는 조건별 평균을, 산점도와 히스토그램은 이미지별 개선·악화 양상을 보여준다. MAE 차이는 **모델 − Telea**로 정의하므로 음수일 때 개선이다.'''
)
code('''df, table, metric_names = completed_test_results()
baseline = df[df.method == 'telea'].set_index('id')
summary_rows = []
for condition in ['l1','gan']:
    names = [f'refiner_{condition}_seed{s}' for s in settings['seeds']]

    # 각 seed의 테스트 평균을 조건별로 집계한다. seed 표준편차는 반복 학습 사이의 변동을 나타낸다.
    means = table.loc[names]
    item = dict(condition=condition, seeds=len(names))
    for metric in metric_names:
        item[metric] = means[metric].mean()
        item[metric+'_seed_std'] = means[metric].std(ddof=1) if len(names)>1 else None
    item['mae_improvement_percent'] = 100*(1-item['masked_mae']/table.loc['telea','masked_mae'])

    # 먼저 seed별 오차를 이미지 단위로 평균낸 뒤 Telea와의 차이를 구한다.
    per_id = df[df.method.isin(names)].groupby('id').masked_mae.mean()
    differences = (per_id - baseline.masked_mae).to_frame('delta').join(baseline.background_id)

    # 같은 배경의 한·영 이미지를 한 묶음으로 재표집해 두 표본의 상관을 유지한 95% 구간을 구한다.
    values = differences.groupby('background_id').delta.mean().to_numpy()
    rng = np.random.default_rng(2026)
    draws = values[rng.integers(0,len(values),size=(5000,len(values)))].mean(axis=1)
    item['mae_delta_ci_low'], item['mae_delta_ci_high'] = np.quantile(draws,[.025,.975])
    summary_rows.append(item)
summary = pd.DataFrame(summary_rows)
display(summary.assign(condition=summary.condition.map(MODEL_LABELS)))
summary.to_csv(OUT/'condition_summary.csv',index=False)
display(df.assign(method=df.method.map(method_label)).groupby(['method','language'])[metric_names].mean())
display(df.assign(method=df.method.map(method_label)).groupby(['method','background'])[metric_names].mean())

# 조건별 평균 지표와 배경 bootstrap 신뢰구간
condition_table = pd.concat([
    table.loc[['telea']].rename(index={'telea': MODEL_LABELS['telea']}),
    summary.set_index('condition')[metric_names].rename(index={'l1': MODEL_LABELS['l1'], 'gan': MODEL_LABELS['gan']})
])
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
for ax, metric in zip(axes, ['masked_mae', 'masked_psnr', 'roi_lpips']):
    condition_table[metric].plot.bar(ax=ax, rot=0, color=['#929aa5', '#2878b5', '#e58a2b'])
    ax.set_title({'masked_mae': 'Masked MAE ↓', 'masked_psnr': 'Masked PSNR ↑', 'roi_lpips': 'ROI LPIPS ↓'}[metric])
    ax.set_xlabel('')
    ax.set_xticklabels(['Baseline' + chr(10) + 'Telea', 'Ours A' + chr(10) + 'L1 refiner', 'Ours B' + chr(10) + 'GAN refiner'])
    for i, value in enumerate(condition_table[metric]):
        ax.annotate(f'{value:.4f}', (i, value), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.margins(y=.18)
fig.tight_layout()
fig.savefig(OUT / 'condition_metrics.png')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for index, row in summary.iterrows():
    delta = row.masked_mae - table.loc['telea', 'masked_mae']
    axes[0].plot([row.mae_delta_ci_low, row.mae_delta_ci_high], [index, index], linewidth=3)
    axes[0].scatter(delta, index, s=60)
    names = [f'refiner_{row.condition}_seed{s}' for s in settings['seeds']]
    errors = df[df.method.isin(names)].groupby('id').masked_mae.mean()
    deltas = errors - baseline.masked_mae
    axes[1].hist(deltas, bins=30, alpha=.55, label=MODEL_LABELS[row.condition])
axes[0].set_yticks(range(len(summary)), summary.condition.map(MODEL_LABELS))
axes[0].set(title='MAE difference (95% CI)', xlabel='Our model − Baseline Telea (MAE)')
axes[1].set(title='Per-image MAE difference', xlabel='Our model − Baseline Telea (MAE)', ylabel='Images')
for ax in axes:
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / 'improvement_distribution.png')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))

# 대각선 아래의 점은 Telea보다 오차가 줄어든 이미지다. 축 범위를 같게 두어 개선 방향을 읽는다.
for ax, condition in zip(axes, ['l1', 'gan']):
    names = [f'refiner_{condition}_seed{s}' for s in settings['seeds']]
    errors = df[df.method.isin(names)].groupby('id').masked_mae.mean().reindex(baseline.index)
    ax.scatter(baseline.masked_mae, errors, s=12, alpha=.4)
    upper = max(baseline.masked_mae.max(), errors.max()) * 1.05
    ax.plot([0, upper], [0, upper], '--', color='black', linewidth=1)
    ax.set(title=MODEL_LABELS[condition], xlabel='Baseline · Telea MAE', ylabel='Our model MAE', xlim=(0, upper), ylim=(0, upper))
    ax.set_aspect('equal')
fig.tight_layout()
fig.savefig(OUT / 'per_image_comparison.png')
plt.show()
print(f'집계 완료 · 테스트 {len(baseline):,}장 · 평가 행 {len(df):,}개')
''')
md(
    '''## 9. 복원 예시와 실패 분석
테스트 순서상 첫 이미지들의 전체 복원 결과와 첫 이미지의 문자 영역 확대 결과를 비교한다. 실패 표는 모든 seed의 이미지별 MAE를 평균한 뒤 Telea보다 오차가 증가한 순서로 정렬한다. 개선 이미지 수와 실패 사례를 함께 살펴 복잡한 구조·질감에서 남는 오차를 분석한다.'''
)
code('''df, table, metric_names = completed_test_results()
baseline = df[df.method == 'telea'].set_index('id')
# 표본별 패널을 따로 표시해 여러 모델을 한 줄로 축소할 때 생기는 글자 뭉개짐을 줄인다.
for panel_path in sorted((OUT / 'test').glob('comparison_[0-9][0-9].jpg'))[:2]:
    display(DisplayImage(filename=str(panel_path), width=720))

# 실제 출력으로 확대 비교: 첫 seed, 첫 테스트 샘플
from PIL import Image
from text_removal.dataset import TextDataset
from text_removal.models import build_generator, composite
import cv2
sample = TextDataset(DATA, 'test')[0]
src = sample['source'].permute(1,2,0).numpy()
mask = sample['mask'][0].numpy()
telea = cv2.inpaint(np.uint8(np.rint(src*255)), np.uint8(mask*255), 3, cv2.INPAINT_TELEA)/255.
images = {'Input · Text image':src, MODEL_LABELS['telea']:telea}
for condition in ['l1','gan']:
    ck = torch.load(run_folder(condition, settings["seeds"][0])/'best.pt', map_location=DEVICE, weights_only=False)
    model = build_generator(ck['config']).to(DEVICE).eval(); model.load_state_dict(ck['model'])
    x = torch.cat([torch.from_numpy(telea.astype('float32')).permute(2,0,1),sample['mask']])[None].to(DEVICE)
    with torch.no_grad():
        pred = model(x)[0].cpu()
    images[MODEL_LABELS[condition]] = composite(sample['source'],pred,sample['mask']).permute(1,2,0).numpy()
images['Target · Ground truth'] = sample['target'].permute(1,2,0).numpy()
y,x = np.where(mask>0)
y0,y1=max(0,y.min()-16),min(256,y.max()+17)
x0,x1=max(0,x.min()-16),min(256,x.max()+17)
fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
for ax in axes.flat:
    ax.axis('off')
for ax,(name,arr) in zip(axes.flat,images.items()):
    ax.imshow(arr[y0:y1,x0:x1]); ax.set_title(name); ax.axis('off')
fig.tight_layout(); fig.savefig(OUT/'detail_comparison.png'); plt.show()
for condition in ['l1','gan']:
    names = [f'refiner_{condition}_seed{s}' for s in settings['seeds']]

    # 이미지별 seed 평균 오차를 Telea와 비교하고, 증가량이 큰 순서로 실패 사례를 정렬한다.
    error = df[df.method.isin(names)].groupby('id').masked_mae.mean()
    failures = baseline[['language','background','mask_ratio','masked_mae']].rename(columns={'masked_mae':'telea_mae'})
    failures = failures.assign(model_mae=error, delta=error-baseline.masked_mae).sort_values('delta',ascending=False)
    failures.to_csv(OUT/f'failures_{condition}.csv')
    print(condition, '개선 이미지:', int((failures.delta<0).sum()), '/', len(failures))
    display(failures.head(10))
''')
md(
    '''## 10. 결과 해석
L1·경계 손실은 픽셀과 경계 오차를 줄이는 방향으로, 적대적 손실은 조건부 판별기가 평가하는 복원 패턴을 학습하는 방향으로 작용한다. 아래 요약은 이번 테스트에서 계산한 지표를 바탕으로 두 조건의 개선율과 지각 품질을 비교한다.

실험 범위는 정확한 합성 마스크가 주어진 단문 제거와 공유 폰트의 한·영 데이터이다. 자연 촬영 문자에 대한 적용에서는 마스크 검출, 폰트와 배경 분포의 차이를 추가로 고려해야 한다.'''
)
code('''df, table, metric_names = completed_test_results()

# 현재 실행의 집계값을 문장으로 변환해 개선율·신뢰구간·조건별 순위를 보고서에 기록한다.
report_summary = pd.read_csv(OUT / 'condition_summary.csv')
paragraphs = [f"이번 실행: 테스트 이미지 {df['id'].nunique():,}장, 학습 seed {len(settings['seeds'])}개를 평가했다."]
for _, row in report_summary.iterrows():
    direction = '감소' if row.mae_improvement_percent >= 0 else '증가'
    paragraphs.append(
        f"- **{MODEL_LABELS[row.condition]}**: masked MAE {row.masked_mae:.6f}, "
        f"Telea 대비 {abs(row.mae_improvement_percent):.2f}% {direction}. "
        f"PSNR {row.masked_psnr:.3f} dB, ROI LPIPS {row.roi_lpips:.5f}. "
        f"MAE 차이의 95% 구간은 [{row.mae_delta_ci_low:.6f}, {row.mae_delta_ci_high:.6f}]이다."
    )
best_pixel = report_summary.loc[report_summary.masked_mae.idxmin(), 'condition']
best_perceptual = report_summary.loc[report_summary.roi_lpips.idxmin(), 'condition']
paragraphs.append(f"학습 조건 중 평균 MAE가 가장 낮은 조건은 **{MODEL_LABELS[best_pixel]}**, 평균 LPIPS가 가장 낮은 조건은 **{MODEL_LABELS[best_perceptual]}**이다.")
interpretation = chr(10).join(paragraphs)
display(Markdown(interpretation))
(OUT / 'interpretation.md').write_text(interpretation)

''')
md(
    '''## 11. 실험 산출물
설정, 학습 로그, 선택된 가중치, 평가 표, 시각화와 실행 환경을 ZIP으로 묶는다. 데이터는 manifest와 출처 목록으로 기록한다. 아래 목록은 저장된 결과 파일과 크기를 보여준다.'''
)
code('''df, table, metric_names = completed_test_results()
require_ready('8. 조건별 집계와 9. 생성 예시', OUT/'condition_summary.csv', OUT/'detail_comparison.png',
              OUT/'failures_l1.csv', OUT/'failures_gan.csv')

# 결과를 만든 설정·장치·소스 버전을 함께 기록해 표와 그림의 실행 출처를 남긴다.
provenance = dict(platform=sys.platform, python=sys.version, torch=torch.__version__,
                  device=torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'cpu',
                  manifest_sha256=sha(DATA/'manifest.jsonl'), experiment=record,
                  training_origin='A6000' if ACTION=='pretrained' else 'current runtime',
                  evaluation_origin='current runtime',
                  source_sha256={str(p.relative_to(WORK)):sha(p) for p in (WORK/'src').rglob('*.py')})
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
from importlib.metadata import distributions
(OUT/'installed-packages.txt').write_text(chr(10).join(sorted(
    f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata['Name'])))
archive = WORK / f'colab_{MODE}_{EXPERIMENT}_results.zip'

# 학습 기록·가중치·평가 산출물·소스를 묶고, 원본 데이터 대신 manifest와 출처 목록을 포함한다.
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for folder in [OUT,RUNS,WORK/'src',WORK/'scripts']:
        for path in folder.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                z.write(path, str(path.relative_to(WORK)))
    for path in [DATA/'manifest.jsonl', DATA/'validation.json', DATA/'generation.json',
                 BUNDLE_ROOT/'data/coco/sources.json' if ACTION=='pretrained' else WORK/'data/coco/sources.json', WORK/'pyproject.toml']:
        if path.exists(): z.write(path,str(path.relative_to(WORK)))
outputs = [dict(file=str(p.relative_to(OUT)), KiB=round(p.stat().st_size / 1024, 1))
           for p in sorted(OUT.rglob('*')) if p.is_file()]
display(pd.DataFrame(outputs))
print(f'결과 ZIP: {archive.name} · {archive.stat().st_size / 1024**2:.1f} MiB')
from google.colab import files
files.download(str(archive))
''')
for i, cell in enumerate(cells):
    cell['id'] = f'cell-{i:03d}'
nb = dict(
    nbformat=4,
    nbformat_minor=5,
    metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'),
        colab=dict(name='assignment.ipynb', provenance=[]),
        accelerator='GPU',
    ),
    cells=cells,
)
path = ROOT / 'notebooks/assignment.ipynb'
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
print(path, len(cells), 'cells')
if __name__ == '__main__':
    pass
