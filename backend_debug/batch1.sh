#!/bin/bash
# Base case, GPU and CPU mode, each twice, three sites (separate processes).
#   bash backend_debug/batch1.sh
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4 TQDM_DISABLE=1
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p logs
for site in bilbao_w2 kronhuset athens; do
  ( "$PY" run_case.py --site $site --tag gpu_a > logs/${site}_gpu_a.log 2>&1
    "$PY" run_case.py --site $site --tag gpu_b > logs/${site}_gpu_b.log 2>&1 ) &
  ( SOLWEIG_NO_GPU=1 "$PY" run_case.py --site $site --tag cpu_a > logs/${site}_cpu_a.log 2>&1
    SOLWEIG_NO_GPU=1 "$PY" run_case.py --site $site --tag cpu_b > logs/${site}_cpu_b.log 2>&1 ) &
done
wait
echo done > logs/batch1.done
