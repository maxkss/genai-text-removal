"""Build a self-contained Colab notebook from the reviewed project sources."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=s.strip().splitlines(True)))
def code(s, **metadata):
    cells.append(dict(cell_type='code', metadata=metadata, source=s.strip().splitlines(True), execution_count=None, outputs=[]))

md('''# 한·영 문자 제거와 배경 복원: 두 학습 조건 비교

**실행 방법:** Colab에서 이 노트북을 열고 `런타임 → 런타임 유형 변경 → GPU`를 선택한 뒤 위에서부터 실행합니다. 전체 코드는 노트북 안에 포함됩니다. 기본 모드는 GitHub Release에서 `a6000_pretrained_test.zip`을 자동 다운로드해 A6000 가중치를 바로 평가합니다. 로그인이나 수동 업로드가 필요 없습니다.

- 입력: 문자 이미지와 정확한 합성 마스크. 출력: 마스크 내부의 복원된 배경.
- 기준선: OpenCV Telea. A: Telea + L1·기울기 손실로 학습한 잔차 보정. B: 같은 생성기에 조건부 PatchGAN 손실 추가.
- **기본 `ACTION="pretrained"`**: 기존 6개 가중치와 정확한 테스트 1,000장을 불러와 학습 없이 평가합니다. 제공 ZIP에는 원본 가중치·테스트 데이터·A6000 학습 로그가 포함됩니다.
- **`ACTION="train"`**: 직접 학습합니다. 아래 `TRAIN_MODE`를 선택합니다.
- 학습 기본 `pilot`: 자연 배경 80%, 1,000/200/200장, 10 epoch, seed 42. **서버 본 실험과 다른 축소 실험**입니다.
- `smoke`: 절차적 배경 64/16/16장, 2 epoch. 실행 경로 검사이며 성능 결론에 사용하지 않습니다.
- `full`: 서버와 같은 데이터 생성 절차, 10,000/1,000/1,000장, 30 epoch, seed 42·43·44. 다운로드·저장 공간과 런타임 예산이 더 필요합니다. GPU·라이브러리 차이로 수치는 달라질 수 있습니다.

이 파일은 Colab 실행 출력을 미리 채우지 않았습니다. 아래에서 생성되는 결과만 현재 실행 결과입니다. 런타임 초기화 시 `/content` 파일이 사라지므로 마지막 셀에서 결과를 다운로드하세요.''')
code('''from pathlib import Path
import os, sys, json, subprocess, hashlib, zipfile

NOTEBOOK_VERSION = '2026-12-18.3'
print('Notebook version:', NOTEBOOK_VERSION)
WORK = Path('/content/genai_text_removal').resolve()
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
# Colab이 제공한 장치만 사용합니다. 서버의 물리 GPU UUID 검사를 호출하지 않습니다.
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['PYTHONPATH'] = str(WORK / 'src')
os.environ['TORCH_HOME'] = str(WORK / '.cache/torch')
os.environ['MPLCONFIGDIR'] = str(WORK / '.cache/matplotlib')
for folder in ['src/text_removal', 'scripts', 'configs', 'results', 'runs']:
    Path(folder).mkdir(parents=True, exist_ok=True)

def command(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=WORK)
''')
md('''## 1. 전체 소스 준비
아래 셀은 기존 프로젝트 구현을 파일로 저장합니다. 수정 없이 순서대로 실행하세요.

| 주요 함수 | 입력 | 출력·역할 |
|---|---|---|
| `prepare` / `validate` | 데이터 경로, 분할별 장수, 자연 배경 목록 | 이미지·마스크·정답, manifest 생성 및 무결성 검사 |
| `TextDataset` | 데이터 경로와 분할 | 4채널 입력, 3채널 정답, 1채널 마스크 |
| `ResidualRefiner.forward` | Telea RGB + 마스크 `[N,4,H,W]` | 잔차를 더한 복원 RGB `[N,3,H,W]` |
| `PatchGAN.forward` | 조건 입력과 정답/복원 이미지 | 패치별 진위 로짓 |
| `run` | 학습 설정 | epoch 로그, 검증 best/last 체크포인트 |
| `evaluate` | 체크포인트, 평가 분할 | 샘플별 CSV, 집계 JSON, 비교 이미지 |

생성기는 `clip(Telea + 0.25·tanh(잔차), 0, 1)`을 출력합니다. 마스크 밖은 입력을 그대로 복사합니다. 두 조건 모두 `L_mask + 0.1 L_gradient`를 사용하고, B만 warm-up 후 `0.001 L_adv`를 더합니다. 판별기는 마스크 점유율로 가중한 BCE를 사용합니다. 잔차 출력층은 0으로 초기화하므로 학습 시작점은 Telea와 같습니다.''')
files = ['pyproject.toml'] + [str(p.relative_to(ROOT)) for p in sorted((ROOT/'src/text_removal').glob('*.py'))] + [f'scripts/{n}.py' for n in ['fetch_coco','prepare_full','cache_telea','pack_dataset']]
for name in files:
    code(f'%%writefile {name}\n' + (ROOT/name).read_text(), cellView='form')
md('''## 2. 의존성과 GPU 확인
Noto CJK 폰트를 설치하고 프로젝트 의존성을 설치합니다. PyTorch/torchvision은 호환되는 조합으로 패키지 관리자가 해결합니다. 설치 중 런타임 재시작 안내가 나오면 재시작 후 위에서부터 다시 실행하세요. COCO는 공식 val2017의 일부를 사용하며 이미지별 출처·라이선스는 `data/coco/sources.json`에 보존합니다.''')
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
if DEVICE == 'cpu': print('CPU 평가도 가능하지만 GPU 런타임을 권장합니다.')
sys.path.insert(0, str(WORK / 'src'))
from text_removal.data import prepare, validate, sha
from text_removal.train import run
from text_removal.evaluate import evaluate
from IPython.display import display, Image as DisplayImage
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
''')
md('''## 3. 실험 설정
아래 셀 전체를 실행해야 모드와 경로가 함께 설정됩니다. `ACTION` 한 줄만 따로 실행하지 마세요. 셀이 출력하는 실행 모드와 절대 데이터 경로를 확인하세요.
기본값은 `ACTION="pretrained"`입니다. `ACTION="train"`으로 바꾸면 직접 학습하며 `TRAIN_MODE`가 적용됩니다. 가중치 모드에서 표시하는 학습곡선은 A6000의 기존 학습 로그이고, 평가 표·복원 이미지는 현재 런타임에서 새로 계산합니다. 모델 선택에는 validation만 사용하고 test는 학습 완료 후 평가합니다. 테스트 결과를 본 뒤 설정을 바꾸어 같은 테스트를 다시 선택 기준으로 사용하지 마세요.

동일 seed의 A/B는 초기 생성기·데이터 순서·batch·epoch가 같습니다. full은 원래 설정인 batch 64를 사용합니다. 메모리가 부족해 batch를 바꾸면 별도 실험으로 이름을 바꾸고 두 조건에 동일하게 적용하세요.''')
code('''ACTION = 'pretrained'  # 'pretrained': 기존 A6000 가중치 / 'train': 직접 학습
TRAIN_MODE = 'pilot'  # 직접 학습 시 'smoke', 'pilot', 'full'
BUNDLE_URL = 'https://github.com/maxkss/genai-text-removal/releases/download/a6000-v1/a6000_pretrained_test.zip'
BUNDLE_PATH = '/content/a6000_pretrained_test.zip'  # 다운로드 캐시; 기존 로컬 파일 경로도 가능
EXPERIMENT = 'v1'  # 설정 변경 시 새 이름 사용
assert ACTION in ('pretrained', 'train')
assert TRAIN_MODE in ('smoke', 'pilot', 'full')
assert EXPERIMENT and all(c.isalnum() or c in '-_' for c in EXPERIMENT)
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
print(record)
print('선택한 실행:', 'A6000 가중치 평가 (학습 생략)' if ACTION == 'pretrained' else f'직접 학습: {MODE}')
print('데이터 경로:', DATA)
print('결과 경로:', OUT)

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
md('''### A6000 가중치 패키지 불러오기 (기본 모드)
`BUNDLE_URL`의 공개 GitHub Release에서 패키지를 자동 다운로드합니다. 기존 `BUNDLE_PATH` 파일의 SHA256이 맞으면 다시 다운로드하지 않습니다. 다운로드 중단이나 해시 불일치 시 불완전한 파일을 사용하지 않습니다. 기존 6개 체크포인트를 수정하지 않고 사용합니다.

가중치와 연결된 **원래 manifest의 해시**를 유지하며 테스트 이미지 1,000장만 포함합니다. 학습 데이터가 없는 평가 전용 패키지이므로 이 폴더에서 재학습하지 않습니다. ZIP 해시, 각 파일 해시, 체크포인트 출처와 테스트 파일 목록을 검증한 뒤 사용합니다. 새로 합성한 데이터로 기존 테스트 결과를 대체하지 않습니다.''')
bundle_hash = (ROOT/'artifacts/a6000_pretrained_test.sha256').read_text().split()[0]
code("""require_ready('3. 실험 설정')
if ACTION == 'pretrained':
    from text_removal.pretrained import download_bundle, load_bundle
    bundle_path = download_bundle(BUNDLE_URL, BUNDLE_PATH, EXPECTED_BUNDLE_SHA256)
    bundle_info = load_bundle(bundle_path, BUNDLE_ROOT, EXPECTED_BUNDLE_SHA256)
    print('가중치 검증:', len(bundle_info['checkpoints']), '개 / 테스트:', bundle_info['test_samples'], '장')
else:
    print('직접 학습 모드: 기존 가중치 패키지 불필요')
""".replace('EXPECTED_BUNDLE_SHA256', repr(bundle_hash)))
md('''## 4. 직접 학습 모드의 데이터 생성·검증과 Telea 캐시
`pretrained`에서는 이 준비 과정을 건너뜁니다. 테스트 평가 시 Telea 기준선은 현재 런타임에서 계산합니다.
한 배경에 한·영 이미지 한 쌍을 만듭니다. 마스크 면적을 맞출 수 없는 배치는 양쪽 문자 배치를 함께 다시 추출하며, 면적 차이 제한(2.5%p)은 유지합니다. 이미 생성에 성공한 데이터는 재검증 후 재사용하고, manifest 생성 전에 실패했다면 같은 셀을 다시 실행해 생성을 완료할 수 있습니다. 원본 배경과 문장을 분할하고, 이진 마스크·마스크 밖 원본 일치·파일 해시를 검사합니다. 기본 pilot은 서버의 파일럿 생성 절차입니다. full은 기존 파일럿 분할을 보존하면서 근접 중복을 검사해 확장합니다. 자연 이미지에 원래 있던 문자는 제거 대상이 아닙니다.''')
code('''require_ready('3. 실험 설정')
if ACTION == 'train':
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
    print('기존 테스트 데이터를 사용합니다. 데이터 생성·Telea 캐시·학습용 패킹을 건너뜁니다.')
    records = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text().splitlines()]
    display(pd.DataFrame([r for r in records if r['split']=='test']).groupby('language').size().rename('test samples').to_frame())
''')
md('''## 5. 가중치 선택 또는 두 조건 실제 학습
`pretrained`에서는 학습을 건너뛰고 원본 가중치를 선택합니다. 아래 학습 설명은 `train`에만 해당합니다.
매 epoch 학습 L1, 진단 표본 train MAE, 전체 validation MAE를 기록합니다. 검증 MAE가 가장 낮은 체크포인트를 선택합니다. 중단 후 같은 설정으로 이 셀을 다시 실행하면 마지막 저장 epoch에서 재개합니다. `train_loss`는 기울기·적대적 항을 합친 총손실이 아니라 기록된 L1 항입니다.''')
code('''require_ready('데이터 준비 또는 가중치 패키지 불러오기', DATA/'manifest.jsonl')
if ACTION == 'train':
    checkpoints = []
    for seed in settings['seeds']:
        for condition in ['l1', 'gan']:
            name = f'refiner_{condition}_seed{seed}'
            folder = run_folder(condition, seed)
            cfg = dict(data=str(DATA), out=str(folder), device=DEVICE, seed=seed,
                       architecture='telea_refiner', input_mode='telea', base=16, cap=256,
                       batch=settings['batch'], epochs=settings['epochs'], lr=0.0002,
                       adv_weight=0.001, gradient_weight=0.1, gan_start_epoch=settings['warmup'],
                       amp=DEVICE == 'cuda', train_limit=None, val_limit=None, train_probe=256,
                       condition=condition, workers=0, packed=MODE == 'full', label=name)
            state = folder / 'status.json'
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
    print('학습 생략: 원본 A6000 체크포인트', len(checkpoints), '개 사용')
''')
md('''## 6. 학습 곡선과 검증 기준 모델 선택
train 곡선은 고정 최대 256장의 진단 표본입니다. 모든 학습 이미지가 최적화에 사용됩니다. 선택한 체크포인트 해시를 test 평가 전에 고정합니다.''')
code('''require_ready('가중치 선택 또는 두 조건 학습', DATA/'manifest.jsonl',
              *[run_folder(c,s)/'metrics.jsonl' for s in settings['seeds'] for c in ['l1','gan']])
checkpoints = [str(run_folder(c,s)/'best.pt') for s in settings['seeds'] for c in ['l1','gan']]
require_ready('가중치 선택 또는 두 조건 학습', *checkpoints)
print('학습곡선 출처:', '기존 A6000 학습' if ACTION == 'pretrained' else '현재 런타임 학습')
fig, axes = plt.subplots(1,2, figsize=(12,4))
for ax, condition in zip(axes, ['l1','gan']):
    for seed in settings['seeds']:
        logs = pd.read_json(run_folder(condition, seed) / 'metrics.jsonl', lines=True)
        ax.plot(logs.epoch, logs.val_mae, label=f'val seed {seed}')
        ax.plot(logs.epoch, logs.train_mae, '--', alpha=.6, label=f'train probe {seed}')
    ax.set(title=condition, xlabel='Epoch', ylabel='Masked MAE'); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / 'learning_curves.png'); plt.show()
frozen = dict(checkpoints={p:sha(p) for p in checkpoints}, manifest_sha256=sha(DATA/'manifest.jsonl'),
              selection='minimum validation masked MAE', test_used_for_selection=False, training_origin='A6000' if ACTION=='pretrained' else 'current runtime')
fpath = OUT / 'frozen_selection.json'
if fpath.exists():
    previous = json.loads(fpath.read_text())
    previous['checkpoints'] = {str((WORK/p).resolve()):h for p,h in previous['checkpoints'].items()}
    assert previous == frozen, '테스트 평가 후 모델 변경: 별도 연구로 분리하세요.'
fpath.write_text(json.dumps(frozen, indent=2))
''')
md('''## 7. 최종 테스트 평가
기준선과 모든 모델을 같은 테스트 이미지에서 평가합니다. MAE↓, PSNR↑, LPIPS↓. 전체 SSIM은 마스크 밖 원본 복사의 영향을 받으므로 보조 지표입니다. LPIPS는 텍스트 합집합 bbox + 16px 여백을 128×128로 맞춘 AlexNet v0.1입니다. 첫 실행에는 가중치를 내려받습니다.''')
code('''require_ready('6. 학습 곡선과 검증 기준 모델 선택', DATA/'manifest.jsonl', OUT/'frozen_selection.json')
checkpoints = [str(run_folder(c,s)/'best.pt') for s in settings['seeds'] for c in ['l1','gan']]
require_ready('가중치 선택 또는 두 조건 학습', *checkpoints)
frozen = json.loads((OUT/'frozen_selection.json').read_text())
assert frozen['manifest_sha256'] == sha(DATA/'manifest.jsonl'), '모델 선택 후 데이터가 변경되었습니다.'
assert {str((WORK/p).resolve()):h for p,h in frozen['checkpoints'].items()} == {p:sha(p) for p in checkpoints}, '모델 선택 후 가중치가 변경되었습니다.'
# 실패한 재평가 뒤 이전 파일을 성공한 현재 결과로 내보내지 않습니다.
for name in ['evaluation_complete.json','condition_summary.csv','detail_comparison.png','failures_l1.csv','failures_gan.csv','method_means.csv']:
    (OUT/name).unlink(missing_ok=True)
evaluate(str(DATA), checkpoints, str(OUT/'test'), device=DEVICE, split='test', with_lpips=True)
df, table, metric_names = read_test_results()
evaluation_state = dict(experiment=record, manifest_sha256=sha(DATA/'manifest.jsonl'),
                        checkpoints={p:sha(p) for p in checkpoints},
                        source_sha256={str(p.relative_to(WORK)):sha(p) for p in (WORK/'src').rglob('*.py')},
                        artifacts={name:sha(OUT/name) for name in ['test/per_sample.csv','test/summary.json','test/comparison.jpg']})
(OUT/'evaluation_complete.json').write_text(json.dumps(evaluation_state,indent=2))
display(table)
table.to_csv(OUT / 'method_means.csv')
''')
md('''## 8. 조건별 평균·시드 변동·개선 신뢰구간
시드별 지표의 평균이며 예측 앙상블이 아닙니다. 단일 시드에서는 seed 표준편차를 추정할 수 없습니다. bootstrap은 같은 배경의 한·영 이미지를 함께 재표집하며 시드 평균을 고정합니다. 새 학습 seed 전체의 불확실성을 나타내지 않습니다.''')
code('''df, table, metric_names = completed_test_results()
baseline = df[df.method == 'telea'].set_index('id')
summary_rows = []
for condition in ['l1','gan']:
    names = [f'refiner_{condition}_seed{s}' for s in settings['seeds']]
    means = table.loc[names]
    item = dict(condition=condition, seeds=len(names))
    for metric in metric_names:
        item[metric] = means[metric].mean()
        item[metric+'_seed_std'] = means[metric].std(ddof=1) if len(names)>1 else None
    item['mae_improvement_percent'] = 100*(1-item['masked_mae']/table.loc['telea','masked_mae'])
    per_id = df[df.method.isin(names)].groupby('id').masked_mae.mean()
    differences = (per_id - baseline.masked_mae).to_frame('delta').join(baseline.background_id)
    values = differences.groupby('background_id').delta.mean().to_numpy()
    rng = np.random.default_rng(2026)
    draws = values[rng.integers(0,len(values),size=(5000,len(values)))].mean(axis=1)
    item['mae_delta_ci_low'], item['mae_delta_ci_high'] = np.quantile(draws,[.025,.975])
    summary_rows.append(item)
summary = pd.DataFrame(summary_rows)
display(summary)
summary.to_csv(OUT/'condition_summary.csv',index=False)
display(df.groupby(['method','language'])[metric_names].mean())
display(df.groupby(['method','background'])[metric_names].mean())
''')
md('''## 9. 생성 예시와 실패 사례
전체 비교 이미지와 마스크 영역 확대 이미지를 함께 확인합니다. 예시는 테스트 순서상 첫 이미지이며 유리한 결과만 선별한 것이 아닙니다. 실패 사례는 모든 시드의 샘플별 MAE 평균이 Telea보다 더 커진 순서입니다.''')
code('''df, table, metric_names = completed_test_results()
baseline = df[df.method == 'telea'].set_index('id')
display(DisplayImage(filename=str(OUT/'test/comparison.jpg'), width=1400))
# 실제 출력으로 확대 비교: 첫 seed, 첫 테스트 샘플
from PIL import Image
from text_removal.dataset import TextDataset
from text_removal.models import build_generator, composite
import cv2
sample = TextDataset(DATA, 'test')[0]
src = sample['source'].permute(1,2,0).numpy()
mask = sample['mask'][0].numpy()
telea = cv2.inpaint(np.uint8(np.rint(src*255)), np.uint8(mask*255), 3, cv2.INPAINT_TELEA)/255.
images = {'source':src, 'Telea':telea}
for condition in ['l1','gan']:
    ck = torch.load(run_folder(condition, settings["seeds"][0])/'best.pt', map_location=DEVICE, weights_only=False)
    model = build_generator(ck['config']).to(DEVICE).eval(); model.load_state_dict(ck['model'])
    x = torch.cat([torch.from_numpy(telea.astype('float32')).permute(2,0,1),sample['mask']])[None].to(DEVICE)
    with torch.no_grad():
        pred = model(x)[0].cpu()
    images[condition] = composite(sample['source'],pred,sample['mask']).permute(1,2,0).numpy()
images['target'] = sample['target'].permute(1,2,0).numpy()
y,x = np.where(mask>0)
y0,y1=max(0,y.min()-16),min(256,y.max()+17)
x0,x1=max(0,x.min()-16),min(256,x.max()+17)
fig, axes = plt.subplots(1,len(images),figsize=(15,4))
for ax,(name,arr) in zip(axes,images.items()):
    ax.imshow(arr[y0:y1,x0:x1]); ax.set_title(name); ax.axis('off')
fig.tight_layout(); fig.savefig(OUT/'detail_comparison.png'); plt.show()
for condition in ['l1','gan']:
    names = [f'refiner_{condition}_seed{s}' for s in settings['seeds']]
    error = df[df.method.isin(names)].groupby('id').masked_mae.mean()
    failures = baseline[['language','background','mask_ratio','masked_mae']].rename(columns={'masked_mae':'telea_mae'})
    failures = failures.assign(model_mae=error, delta=error-baseline.masked_mae).sort_values('delta',ascending=False)
    failures.to_csv(OUT/f'failures_{condition}.csv')
    print(condition, '개선 이미지:', int((failures.delta<0).sum()), '/', len(failures))
    display(failures.head(10))
''')
md('''## 10. 결과 해석과 한계
실행 결과를 확인한 뒤 아래 내용을 작성하세요. 개선을 사전에 가정하지 않습니다.

1. Telea 대비 두 조건의 MAE·PSNR·LPIPS는 각각 어떻게 달라졌는가?
2. 픽셀 오차와 지각 지표의 순위가 다른가? L1과 적대적 손실의 목적과 연결해 설명한다.
3. 복잡한 구조·질감과 단순한 배경에서 어떤 차이가 있는가? 확대 이미지의 흐림·경계 단절을 확인한다.
4. 정확한 합성 마스크, 단문, 공유 폰트라는 조건이 일반화를 어떻게 제한하는가?
5. 단일 시드 pilot과 3시드 full의 불확실성 차이를 구분한다.

OCR·번역·실제 촬영 환경은 검증하지 않았습니다. 이 모델은 Telea를 사용하는 결합 모델입니다. 결정적 복원이므로 같은 입력에서 다양한 출력을 생성하는 모델은 아닙니다.

**별도 서버 실험 참고값(Colab 실행 결과 아님):** 테스트 1,000장/3개 시드에서 Telea MAE 0.086535, L1 보정 0.078597, GAN 보정 0.079589. ROI LPIPS는 각각 0.17934, 0.16730, 0.16399였습니다. 직접 학습 pilot 결과와 같은 실험으로 취급하지 않습니다. pretrained 모드에서는 동일한 체크포인트와 테스트 입력으로 재평가하되 라이브러리·장치 차이에 따른 수치 차이를 확인합니다.''')
md('''## 11. 재현 정보·결과 저장
이 셀은 7번 평가 셀이 성공한 뒤 실행합니다. 앞선 셀에 오류가 있으면 가장 처음 발생한 오류부터 해결하세요. 가중치 모드에서는 `data/pilot`을 사용하지 않습니다.
설정, 코드 해시, 패키지 버전, 학습 로그, 체크포인트, 평가 결과를 ZIP으로 저장합니다. 원본 데이터는 크기와 개별 이미지 이용 조건을 고려해 ZIP에 포함하지 않고 manifest와 출처 목록을 보존합니다. ZIP은 결과 보관용이며, 재개하려면 같은 데이터도 준비해야 합니다. 노트북 자체는 Colab의 `파일 → 다운로드 → .ipynb 다운로드`로 **실행 출력이 포함된 버전**을 별도로 저장하세요.''')
code('''df, table, metric_names = completed_test_results()
require_ready('8. 조건별 집계와 9. 생성 예시', OUT/'condition_summary.csv', OUT/'detail_comparison.png',
              OUT/'failures_l1.csv', OUT/'failures_gan.csv')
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
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for folder in [OUT,RUNS,WORK/'src',WORK/'scripts']:
        for path in folder.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                z.write(path, str(path.relative_to(WORK)))
    for path in [DATA/'manifest.jsonl', DATA/'validation.json', DATA/'generation.json',
                 BUNDLE_ROOT/'data/coco/sources.json' if ACTION=='pretrained' else WORK/'data/coco/sources.json', WORK/'pyproject.toml']:
        if path.exists(): z.write(path,str(path.relative_to(WORK)))
print('저장:', archive, 'bytes:', archive.stat().st_size)
from google.colab import files
files.download(str(archive))
''')
for i, cell in enumerate(cells):
    cell['id'] = f'cell-{i:03d}'
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),colab=dict(name='assignment.ipynb',provenance=[]),accelerator='GPU'), cells=cells)
path=ROOT/'notebooks/assignment.ipynb'
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(path, len(cells), 'cells')
if __name__ == '__main__':
    pass
