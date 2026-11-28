#!/bin/bash
# E5 online pilot over the 30 E3 conditions (e123/e3_configs.txt).
# Usage: run_e5.sh <log_dir> <arm,arm,...> <parallel_conditions> [TMPDIR]
#   e.g. run_e5.sh . menu_random,rule,rule_hist,llm,llm_think 2
# The llm/llm_think arms need an OpenAI-compatible endpoint serving Qwen3-32B (E5_URL, see e5_llm.py).
# Results go to e5/e5_out and e5/e5_log; per-condition logs to <log_dir>/logs.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$1" && cd "$1"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
mkdir -p logs
if [ -n "$4" ]; then mkdir -p "$4"; export TMPDIR="$4"; fi
ARMS="$2"
cat "$HERE/../e123/e3_configs.txt" | xargs -P "$3" -L 1 bash -c "\"$PY\" \"$HERE/e5_llm.py\" \$0 \$1 16 $ARMS > logs/e5_\$0_\$1.log 2>&1"
echo "e5 $ARMS exit $? $(date -u)" >> "$HERE/e5.status"
