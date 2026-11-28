#!/bin/bash
# E5 offline evaluation over e5_off_configs.txt.
# Usage: run_off.sh <arm,arm,...> <parallel_conditions> [keyword to wait for in ../e5/e5.status] [TMPDIR]
cd "$(dirname "$0")"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
if [ -n "$3" ]; then until grep -q "$3" ../e5/e5.status 2>/dev/null; do sleep 120; done; fi
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 E5_OFF_ARMS="$1"
if [ -n "$4" ]; then mkdir -p "$4"; export TMPDIR="$4"; fi
mkdir -p logs
cat e5_off_configs.txt | xargs -P "$2" -L 1 bash -c "\"$PY\" e5_offline.py \$0 \$1 16 >> logs/off_\$0_\$1.log 2>&1"
echo "off $1 exit $? $(date -u)" >> ../e5/e5.status
