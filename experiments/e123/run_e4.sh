#!/bin/bash
# E4: equal-budget hill climbing (V0 + ISO) on the 332 held-out conditions.
# Usage: run_e4.sh <config_list> <parallel_conditions> [TMPDIR]   e.g. run_e4.sh e4_configs.txt 6
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
mkdir -p logs
if [ -n "$3" ]; then mkdir -p "$3"; export TMPDIR="$3"; fi
cat "$1" | xargs -P "$2" -L 1 bash -c "\"$PY\" e4.py \$0 \$1 16 > logs/e4_\$0_\$1.log 2>&1"
echo "e4 exit $? $(date -u)" >> e123.status
