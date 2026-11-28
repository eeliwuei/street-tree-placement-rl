#!/bin/bash
# E1+E2: 332 held-out conditions, 50 worker processes.
# Usage: run_e12.sh [n_processes]   (default 50)
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
"$PY" e12.py "${1:-50}" > e12.log 2>&1
echo "e12 exit $? $(date -u)" >> e123.status
