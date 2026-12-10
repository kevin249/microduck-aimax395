#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON_BIN:-"$ROOT/.venv/bin/python"}
REF=${1:?usage: bash scripts/train_mozi_recover_cpu.sh ABS_REFERENCE ABS_OUTPUT_DIR [SEED] [ROUNDS]}
OUT=${2:?choose a fresh absolute output directory}
SEED=${3:-42}
ROUNDS=${4:-20}
[[ "$REF" = /* && "$OUT" = /* && -f "$REF" ]] || { echo 'expected absolute paths and existing reference' >&2; exit 2; }
mkdir -- "$OUT"
trap 'status=$?; printf "%s\n" "$status" > "$OUT/exit_code"; exit "$status"' EXIT
exec > >(tee "$OUT/train.log") 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$ROOT"
UPSTREAM=()
if [[ -n ${MOZI_UPSTREAM:-} ]]; then
  UPSTREAM=(--upstream "$MOZI_UPSTREAM")
else
  "$PY" -m tiny_sonic.upstream mozi_rl
fi
cp -- "$REF" "$OUT/reference.json"
"$PY" -m tiny_sonic.mozi_recover fit "$OUT/reference.json" "$OUT/fit.json" \
  --seed "$SEED" --rounds "$ROUNDS" "${UPSTREAM[@]}"
"$PY" -m tiny_sonic.mozi_recover export "$OUT/reference.json" "$OUT/fit.json" "$OUT/recovery.onnx"
"$PY" -m tiny_sonic.mozi_recover evaluate "$OUT/reference.json" "$OUT/recovery.onnx" \
  --report "$OUT/sim.json" "${UPSTREAM[@]}"