#!/bin/bash
# E3: 30 conditions (e3_configs.txt), 6 conditions at a time, 10 physics processes each.
# Usage: run_e3.sh [parallel_conditions] [processes_per_condition]   (defaults 6 and 10)
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
mkdir -p logs
NP="${2:-10}"
cat e3_configs.txt | xargs -P "${1:-6}" -L 1 bash -c "\"$PY\" e3.py \$0 \$1 $NP > logs/e3_\$0_\$1.log 2>&1"
echo "e3 exit $? $(date -u)" >> e123.status
