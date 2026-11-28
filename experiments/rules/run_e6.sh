#!/bin/bash
# E6: GA/ILS at equal budget on the 162 unseen-city conditions (e6_fwd.txt).
# Usage: run_e6.sh <config_list> <parallel_conditions> <processes_per_condition> [TMPDIR]   e.g. run_e6.sh e6_fwd.txt 6 16
# (On the original machines this waited for the rule evaluation in rules.status to finish first.)
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
if [ -n "$4" ]; then mkdir -p "$4"; export TMPDIR="$4"; fi
mkdir -p logs
cat "$1" | xargs -P "$2" -L 1 bash -c "\"$PY\" e6.py \$0 \$1 $3 > logs/e6_\$0_\$1.log 2>&1"
echo "e6 exit $? $(date -u)" >> rules.status
