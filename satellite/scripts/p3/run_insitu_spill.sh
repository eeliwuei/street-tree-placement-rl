#!/bin/sh
# F7: out-of-shadow cooling at the LAUSD stops (fluxes with / without trees).
# Interpreter: TREE_RL_PY_SOLWEIG; data root: TREE_RL_DATA (default = repository root).
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
DATA="$(cd "${TREE_RL_DATA:-$REPO}" && pwd)" || exit 1
export TREE_RL_DATA="$DATA"   # absolute, so the Python scripts see the same root after the cd below
SAT="$DATA/satellite"
PY_SOLWEIG="${TREE_RL_PY_SOLWEIG:-python3}"
cd "$SAT" || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=8 TQDM_DISABLE=1
export TMPDIR="$SAT/work/p3/tmp"
mkdir -p work/p3/logs "$TMPDIR"
"$PY_SOLWEIG" -I "$REPO/satellite/scripts/p3/p3_insitu_spill.py" > work/p3/logs/insitu_spill.log 2>&1
echo "insitu_spill rc=$? $(date -u)" >> work/p3/logs/insitu.status
