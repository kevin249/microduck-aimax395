#!/usr/bin/env bash
# Record, train and evaluate fixed-gap MOZI in a fresh run directory.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON_BIN:-"$ROOT/.venv/bin/python"}
OUT=${1:?usage: bash scripts/train_mozi_gap_cpu.sh ABSOLUTE_OUTPUT_DIR [SEED] [UPDATES]}
SEED=${2:-42}
UPDATES=${3:-35}
[[ "$OUT" = /* ]] || { echo 'output directory must be absolute' >&2; exit 2; }
mkdir -- "$OUT"
trap 'status=$?; printf "%s\n" "$status" > "$OUT/exit_code"; exit "$status"' EXIT
exec > >(tee "$OUT/train.log") 2>&1
cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date -u
UPSTREAM=()
if [[ -n ${MOZI_UPSTREAM:-} ]]; then
  UPSTREAM=(--upstream "$MOZI_UPSTREAM")
else
  "$PY" -m tiny_sonic.upstream mozi_rl
fi
"$PY" -m tiny_sonic.mozi_track record "$OUT/reference.json" "${UPSTREAM[@]}"
"$PY" -m tiny_sonic.mozi_track_train train "$OUT/reference.json" "$OUT/tracking.pt" \
  --seed "$SEED" --updates "$UPDATES" "${UPSTREAM[@]}"
"$PY" -m tiny_sonic.mozi_track_train export "$OUT/reference.json" "$OUT/tracking.pt" "$OUT/tracking.onnx"
"$PY" -m tiny_sonic.mozi_track evaluate "$OUT/reference.json" "$OUT/tracking.onnx" \
  --report "$OUT/sim.json" "${UPSTREAM[@]}"
sha256sum "$OUT/reference.json" "$OUT/tracking.onnx"
date -u