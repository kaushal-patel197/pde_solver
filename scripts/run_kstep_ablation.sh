#!/usr/bin/env bash
# Trains ResNet-FML at K ∈ {1, 3, 5} on the Phase-1 dataset, single seed.
# Each run writes into results/phase1_kstep/K<k>/.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/phase1_mvp.npz
for K in 1 3 5; do
  OUT="results/phase1_kstep/K${K}"
  echo "=== K=${K} -> ${OUT} ==="
  .venv/bin/python -m fml_bench.train \
    --data "$DATA" \
    --out "$OUT" \
    --epochs 500 --batch-size 256 --seed 0 --k-step "$K"
done
echo "=== all K-step runs complete ==="
