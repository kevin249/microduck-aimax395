#!/usr/bin/env bash
# Reproduce the tracking-v1 CPU experiment in a fresh per-run directory.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON_BIN:-"$ROOT/.venv/bin/python"}
OUT=${1:?usage: bash scripts/train_cpu.sh ABSOLUTE_OUTPUT_DIR [SEED]}
SEED=${2:-42}
[[ "$OUT" = /* ]] || { echo 'output directory must be absolute' >&2; exit 2; }
mkdir -- "$OUT"  # refuse accidental reuse or overwrite of a previous run
trap 'status=$?; printf "%s\n" "$status" > "$OUT/exit_code"; exit "$status"' EXIT
exec > >(tee "$OUT/train.log") 2>&1
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date -u
"$PY" -m tiny_sonic.expert "$ROOT/runs/velstand.onnx"
"$PY" -m tiny_sonic record --expert "$ROOT/runs/velstand.onnx" --out "$OUT/refs" --seed "$SEED"
"$PY" -m tiny_sonic imitate --expert "$ROOT/runs/velstand.onnx" --refs "$OUT/refs" \
  --rounds 20 --out "$OUT/imitation.pt" --seed "$SEED"
"$PY" -m tiny_sonic train --device cpu --updates 10 --horizon 256 --minibatch 64 \
  --lr 0.00001 --init "$OUT/imitation.pt" --out "$OUT/tracking.pt" --seed "$SEED" \
  "$OUT/refs/left.json" "$OUT/refs/right.json"
"$PY" -m tiny_sonic export "$OUT/tracking.pt" "$OUT/tracking.onnx"
"$PY" -m tiny_sonic sim "$OUT/tracking.onnx" \
  "$OUT/refs/left.json" "$OUT/refs/right.json" "$OUT/refs/heldout_left.json" "$OUT/refs/heldout_right.json" \
  --seeds 7 42 143 --report "$OUT/sim.json"
"$PY" -m tiny_sonic fixture "$OUT/tracking.onnx" "$OUT/refs/left.json" "$OUT/parity.json"
sha256sum "$OUT/tracking.onnx" "$OUT/tracking.pt"
date -u