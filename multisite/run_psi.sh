#!/bin/bash
# Canopy transmissivity sensitivity: 5 benchmark sites x 2 tree sizes, every design recomputed at
# transmissivity 0.03 / 0.2 / 0.3 (corrected CPU shadow mode). Run from anywhere:
#   bash multisite/run_psi.sh            (N_JOBS parallel jobs, default 4)
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export PY
export SOLWEIG_NO_GPU=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4 TQDM_DISABLE=1
mkdir -p logs_fix
for s in kronhuset athens bilbao_w1 bilbao_w2 jarntorget; do for t in small large; do echo "$s $t"; done; done | \
  xargs -P "${N_JOBS:-4}" -L 1 bash -c "\"\$PY\" reeval_psi.py --site \$0 --tree \$1 > logs_fix/psi_\$0_\$1.log 2>&1"
echo "psi done $(date)" > logs_fix/psi.status
