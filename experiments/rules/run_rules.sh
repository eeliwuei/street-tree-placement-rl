#!/bin/bash
# SOLWEIG evaluation of the v2 rule baselines.
# Usage: run_rules.sh <config_list (site tree)> <parallel_conditions> <processes_per_condition> [TMPDIR]
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
mkdir -p logs
if [ -n "$4" ]; then mkdir -p "$4"; export TMPDIR="$4"; fi
NP=$3
cat "$1" | xargs -P "$2" -L 1 bash -c "\"$PY\" eval_rules.py \$0 \$1 $NP > logs/r2_\$0_\$1.log 2>&1"
echo "rules_v2 exit $? $(date -u)" >> rules.status
