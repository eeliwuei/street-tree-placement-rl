#!/bin/bash
# Run p13: same as the control p10g, but the policy prior is the learned cooling map (--learned-prior, model from
# fit_out_model.py, runs/out_model/out_model.pt). The paper's lineage run is mode "ratio" (p13ratio_grpo_fix2_dil_s42),
# whose designs seed the p16 surrogate.
# Usage: bash run_p13.sh [seed=42] [gpu index] [replace|out|ratio]
#        preflight (2 short iterations): bash run_p13.sh pf [gpu index] [mode]
#        evaluate the initial prior only (all sites, no training): bash run_p13.sh init [gpu index] [mode]
# Interpreters: TREE_RL_PY_TORCH (torch) and TREE_RL_PY_SOLWEIG (solweig); outputs under ${TREE_RL_DATA:-<repo>}/policy.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${TREE_RL_DATA:-$ROOT}/policy"
PY_TORCH="${TREE_RL_PY_TORCH:-python3}"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$WORK"; cd "$WORK"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=4
SEED=${1:-42}; GPU=${2:-}; MODE=${3:-replace}
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
COMMON="--phys-python $PY --episodes 32 --arch dil --channels 32 --device cuda --gamma-init 1.0 --algo grpo --learned-prior runs/out_model/out_model.pt --learned-mode $MODE"
if [ "$SEED" = "pf" ]; then
  "$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/pf_p13_$MODE $COMMON \
    --train-sites kronhuset bilbao_w1 --test-sites athens --seed 42 \
    --iters 2 --configs-per-iter 4 --eval-every 1 --groups 2 --workers-per-group 4 --phys-threads 2 > runs/pf_p13_$MODE.log 2>&1
  echo "pf exit $?" >> runs/pf_p13_$MODE.log
  exit 0
fi
if [ "$SEED" = "init" ]; then
  "$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/init_p13_$MODE $COMMON \
    --registry "$HERE/registry_all_v3.json" --seed 42 \
    --iters 0 --configs-per-iter 8 --eval-every 20 --groups 4 --workers-per-group 4 --phys-threads 2 > runs/init_p13_$MODE.log 2>&1
  echo "init exit $?" >> runs/init_p13_$MODE.log
  exit 0
fi
R=p13${MODE}_grpo_fix2_dil_s${SEED}
mkdir -p runs/$R
echo "initial policy = learned cooling maps (out_model.pt, mode $MODE, gamma-init 1); GRPO as p10g" > runs/$R/PRIOR_INIT
"$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/$R $COMMON \
  --registry "$HERE/registry_all_v3.json" --seed $SEED \
  --iters 300 --configs-per-iter 8 --eval-every 20 --groups 4 --workers-per-group 4 --phys-threads 2 > runs/$R.log 2>&1
echo "$R exit $? $(date -u)" >> runs/p13.status
