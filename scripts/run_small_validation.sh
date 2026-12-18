#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425
export PYTHONPATH="$PWD/src"
mkdir -p runs
.venv/bin/python -m text_removal.train --config configs/overfit_l1.json > runs/overfit_l1.log 2>&1
.venv/bin/python -m text_removal.train --config configs/overfit_gan.json > runs/overfit_gan.log 2>&1
.venv/bin/python -m text_removal.evaluate --data data/smoke --checkpoints runs/overfit_l1/last.pt runs/overfit_gan/last.pt --out results/overfit --split train --limit 32 > runs/overfit_evaluation.log 2>&1
.venv/bin/python -m text_removal.train --config configs/pilot_l1.json > runs/pilot_l1.log 2>&1
.venv/bin/python -m text_removal.train --config configs/pilot_gan.json > runs/pilot_gan.log 2>&1
.venv/bin/python -m text_removal.evaluate --data data/pilot --checkpoints runs/pilot_l1/best.pt runs/pilot_gan/best.pt --out results/pilot > runs/pilot_evaluation.log 2>&1
