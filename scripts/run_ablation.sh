#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425
.venv/bin/python -m text_removal.train --config configs/ablation_refiner_l1.json > runs/ablation_refiner_l1.log 2>&1
.venv/bin/python -m text_removal.train --config configs/ablation_refiner_gan.json > runs/ablation_refiner_gan.log 2>&1
.venv/bin/python -m text_removal.train --config configs/extended_original.json > runs/extended_original.log 2>&1
.venv/bin/python -m text_removal.evaluate --data data/pilot --checkpoints runs/extended_original/best.pt runs/ablation_refiner_l1/best.pt runs/ablation_refiner_gan/best.pt --out results/ablation > runs/ablation_evaluation.log 2>&1
