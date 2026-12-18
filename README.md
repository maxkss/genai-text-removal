# 한·영 텍스트 제거 및 배경 복원

[GitHub 저장소](https://github.com/maxkss/genai-text-removal) · [Colab에서 열기](https://colab.research.google.com/github/maxkss/genai-text-removal/blob/main/notebooks/assignment.ipynb) · [A6000 가중치 Release](https://github.com/maxkss/genai-text-removal/releases/tag/a6000-v1)

설계: [DESIGN.md](DESIGN.md). GPU 0에서 두 조건 × 세 seed의 본 학습과 테스트 평가를 완료했다. 최신 수치와 제한은 [본 학습 보고서](results/full/REPORT.md), 초기 검증은 [소규모 검증 보고서](results/VALIDATION_REPORT.md)를 참조한다.

## Colab 노트북

[notebooks/assignment.ipynb](notebooks/assignment.ipynb)를 Colab에 업로드하고 위에서부터 실행한다. 전체 프로젝트 코드는 노트북에 포함된다. GPU를 권장하며 CPU 평가도 지원한다.

- **`ACTION = 'pretrained'` (기본):** [A6000 가중치·테스트 패키지](https://github.com/maxkss/genai-text-removal/releases/download/a6000-v1/a6000_pretrained_test.zip)를 GitHub Release에서 자동 다운로드한다. GitHub 로그인이나 수동 업로드가 필요 없다. 원본 체크포인트 6개, 기존 테스트 1,000장, A6000 학습 로그가 포함된 약 197MB ZIP이다. `BUNDLE_URL`은 다운로드 주소, `BUNDLE_PATH`는 로컬 캐시 경로다. 정상 캐시는 재사용하며 다운로드 후 SHA256을 검사한다. 데이터 생성·학습을 건너뛰고 현재 런타임에서 평가·복원 예시·실패 분석을 새로 계산한다. 학습곡선은 기존 A6000 기록임을 표시한다.
- **`ACTION = 'train'`:** 직접 학습한다. `TRAIN_MODE = 'pilot'`(기본)은 자연 배경 80%, 1,000/200/200장, 10 epoch, seed 42의 축소 실험이다. `smoke`는 절차적 배경 64/16/16장, 2 epoch의 실행 검사다. `full`은 본 실험과 같은 데이터 생성 절차, 10,000/1,000/1,000장, 30 epoch, seed 42·43·44를 사용한다.

가중치 모드에서는 ZIP과 개별 파일의 SHA256을 검증한다. 원본 전체 manifest를 유지해 체크포인트의 데이터 해시 검사를 통과하며 실제 이미지 파일은 테스트 분할만 포함한다. 가중치 패키지 폴더는 학습용 데이터가 아니다. 장치·라이브러리 차이로 재평가 수치는 조금 달라질 수 있다. 직접 학습 결과는 별도 출력 폴더에 저장한다.

노트북에는 Colab 실행 결과를 미리 넣지 않았다. Colab 실행 후 출력이 포함된 `.ipynb`와 결과 ZIP을 저장해야 한다. 로컬 검증과 Colab 실제 실행은 구분한다. 중단한 학습은 같은 설정으로 셀을 재실행하면 마지막 epoch에서 재개한다. 런타임 초기화 시 `/content`가 사라지므로 결과를 다운로드한다.

패키지를 다시 만들 때는 `python3 scripts/export_pretrained_bundle.py`를 실행한다. 노트북 생성 의존성은 `pip install -e ".[notebook]"`으로 설치한다. 이후 `python3 scripts/build_colab_notebook.py`로 노트북에 포함된 코드와 패키지 체크섬을 갱신한다. 노트북 생성 명령은 기존 실행 출력을 지우므로 실행 결과를 보관한 사본과 구분한다.

로컬 CPU smoke 학습·평가와 결과 집계·ZIP 저장 검증은 [노트북 검증 기록](notebooks/VALIDATION.md)에 정리했다.

### 직접 학습 중 마스크 생성 오류

`Cannot render valid matched mask: New start`가 나오면 최신 노트북(시작 셀에 `2026-12-18.5` 표시)을 사용한다. 한·영 마스크를 함께 재시도하도록 수정했으며, 생성이 중단되어 manifest가 없는 폴더는 데이터 준비 셀을 다시 실행해 완성할 수 있다. 이미 생성된 정상 데이터는 재검증 후 재사용한다. 뒤의 `manifest.jsonl` 관련 오류는 데이터 생성 실패에 따른 후속 오류이므로 가장 처음 실패한 셀부터 해결한다. 기존 가중치만 평가하려면 `ACTION='pretrained'`로 설정 셀 전체를 실행한다.

## 공개 저장소 구성

소스·설정·테스트·노트북·과제 안내 PDF·설계 문서·전체 결과 파일을 보존한다. `experiments/server/`에는 서버의 학습 로그와 실행 설정, 데이터 manifest·생성 설정·검증 기록·COCO 출처 목록을 원래 상대 경로로 보관한다. 완료 상태 파일이 새 학습을 잘못 건너뛰지 않도록 이 기록은 실행용 `runs/`, `data/`와 분리했다.

가상환경·캐시·약 12GB의 생성 데이터·중간 학습 체크포인트는 Git 이력에 넣지 않는다. 데이터는 제공된 생성 코드로 준비하고, 최종 A6000 체크포인트와 원본 테스트 입력은 Release에서 받는다. `artifacts/a6000_pretrained_test.sha256`에 배포 패키지의 체크섬을 기록한다. 서버 결과와 새 환경의 실행 결과는 구분한다.

## 환경

이 서버에서는 `uv venv --python python3 .venv`로 격리 환경을 만들고 다음처럼 설치한다.

```bash
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e . pytest
export PYTHONPATH="$PWD/src"
```

검증된 전체 버전은 `requirements-lock.txt`에 고정했다. 같은 서버 환경은 `uv pip install --python .venv/bin/python -r requirements-lock.txt`로 재현한다. 다른 서버/Colab에서는 해당 장치의 CUDA에 맞는 PyTorch를 먼저 설치한다. Colab 실행은 아직 검증하지 않았다.

## 데이터

```bash
python3 scripts/fetch_coco.py --count 560
.venv/bin/python -m text_removal.data --out data/smoke --counts 64 32 32
.venv/bin/python -m text_removal.data --out data/pilot --counts 1000 200 200 --natural-manifest data/coco/sources.json
.venv/bin/python -m text_removal.data --out data/pilot --validate-only
.venv/bin/python -m pytest -q
```

`data/smoke`는 절차적 배경만 사용하는 코드 검사 데이터다. `data/pilot`은 자연 배경 80%와 절차적 배경 20%이며, 한 배경에서 한국어·영어 한 쌍을 만든다. COCO 공식 val2017 중 선택한 원본을 프로젝트 내부 train/val/test로 나눈다. COCO 공식 split 성능 비교를 주장하지 않는다.

폰트 기본값은 `/usr/share/fonts/opentype/noto/Noto{Sans,Serif}CJK-Regular.ttc`, 한국어 face index 1이다. 생성 전 사용 글리프를 검사한다. 다른 환경에서는 `data.py`의 `FONTS` 경로를 맞춘다.

검사 항목: 원본 ID/해시 및 문장 분할 누수, 파일 해시, 이진 마스크, 마스크 밖 원본 일치, 마스크 면적 2~25%, 한·영 쌍의 면적 차이 2.5%p 이하. 자연 이미지에 원래 포함된 글자는 제거 대상이 아니며, 대규모 실험 전 문자 없는 배경 선정과 근접 중복 검수를 강화해야 한다.

## GPU 0 소규모 실행

```bash
bash scripts/run_small_validation.sh
python3 scripts/status.py
```

물리 GPU 0 UUID를 스크립트에 명시했다. 내부 장치명은 `cuda:0`이다. 스크립트는 32개 샘플 과적합 A/B 각 240 step, 파일럿 A/B 각 315 step을 순서대로 실행한다. 이미 실행한 출력 폴더에는 자동 덮어쓰지 않는다.

재개는 해당 설정의 전체 epoch 수를 바꾸지 않고 수행한다.

```bash
CUDA_VISIBLE_DEVICES=GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425 .venv/bin/python -m text_removal.train --config configs/pilot_l1.json --resume runs/pilot_l1/last.pt
```

체크포인트는 이 프로젝트에서 만든 신뢰할 수 있는 파일만 읽는다. 모델·optimizer·scheduler·AMP scaler·난수 상태·manifest 해시를 저장하며 epoch 경계에서 재개한다. 연속 실행과 재개의 가중치 일치 테스트는 CPU에서 수행했다. `metrics.jsonl`, `status.json`, `environment.json`을 통해 진행 상태와 GPU를 확인할 수 있다. 독립 백그라운드 작업의 자동 완료 메시지는 보장하지 않는다.

## 결과 해석

- 과적합 평가는 학습 샘플의 학습 가능성 검사이며 일반화 성능이 아니다.
- 파일럿 평가는 validation 200장이다. test는 최종 설정 확정 전 사용하지 않는다.
- 마스크 영역 MAE/PSNR, 전체 PSNR/SSIM, 경계 MAE를 계산한다. 전체 지표는 마스크 밖을 복사하므로 보조 지표다.
- LPIPS와 본 실험 3-seed 결과는 완료했다. Colab 노트북은 제공하며 Colab 실제 실행, OCR·번역 시연은 아직 검증하지 않았다.
- `results/*/comparison.jpg`는 원본 / 마스크 / Telea / L1 / GAN / 정답 순서다.
- COCO 출처·개별 이미지 라이선스는 `data/coco/sources.json`에 남긴다. 폰트는 시스템 설치 Noto CJK를 사용한다.

## 본 학습과 개선 실험

[원인 분석](results/diagnosis/ANALYSIS.md)에 기존 U-Net과 개선 모델의 비교를 기록했다. 개선 모델은 **Telea + 학습 잔차 보정**이며, Telea를 사용하지 않는 순수 모델로 해석하면 안 된다.

본 데이터는 10,000/1,000/1,000장으로 확장했다. 파일럿 1,400장의 기존 분할을 그대로 유지했다. `data/full/validation.json`, `results/diagnosis/full_split_audit.json`에 검사 결과가 있다.

```bash
python3 scripts/fetch_coco.py --count 5000
.venv/bin/python scripts/prepare_full.py
.venv/bin/python scripts/cache_telea.py data/full
.venv/bin/python scripts/pack_dataset.py data/full
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_full.py
```

물리 GPU 0의 UUID가 예상한 장치인지 파이프라인이 확인한다. 이 서버에서는 PyTorch import 이전에 CUDA를 초기화하는 `scripts/cuda_entry.py`를 사용한다. 드라이버나 시스템 설정을 변경하지 않는다.

`run_full.py`는 완료한 조건을 확인하고, 중단된 조건은 마지막 epoch 체크포인트에서 재개한다. `runs/full_pipeline.json`은 전체 상태, `runs/full_{l1,gan}_{42,43,44}/status.json`은 조건별 상태다. 독립 백그라운드로 실행하면 자동 완료 메시지는 보장되지 않으므로 이 상태 파일과 로그로 확인한다.

본 학습 설정은 `configs/full_*.json`에 고정했다. 각 조건은 30 epoch, batch 64, seed 42·43·44를 사용한다. train MAE 진단은 고정 무작위 256장으로 계산하며 실제 학습에는 10,000장 전체를 쓴다.

모든 학습이 완료되면 검증 MAE로 선택된 체크포인트의 SHA256을 `results/full/frozen_selection.json`에 고정한 뒤 테스트를 평가한다. 이후 `results/full/REPORT.md`, `aggregate.json`, 학습 곡선과 예시 이미지가 생성된다. 보고서 파일이 생기기 전에는 본 실험 완료로 간주하지 않는다.
