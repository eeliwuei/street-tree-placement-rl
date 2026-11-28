#!/bin/bash
# Stage 2 of the learned placement policy: GRPO scored additionally by the per-condition surrogate
# (--surr-configs, see train_policy.Surrogate), continued from the p11 model after 300 iterations.
# The two arms differ only in the surrogate: ctl = physics only (8 conditions per iteration);
# surr = additionally 96 conditions per iteration scored by the surrogate only (the final paper policy, p16surr_from_p11).
# Other settings as p11 (GRPO, KL anchor to the formula prior, all-ground spill prior, rich-obs); learning rate 1e-4 -> 1e-5.
# Surrogate warm-start data: designs.jsonl of the runs listed in SR (p10g s42/s43, p11 s42, p13ratio s42).
# Usage: bash run_p16.sh <ctl|surr|pf> [gpu index] [iterations=60]     (the paper uses 40 iterations)
# Interpreters: TREE_RL_PY_TORCH (torch) and TREE_RL_PY_SOLWEIG (solweig); outputs under ${TREE_RL_DATA:-<repo>}/policy.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${TREE_RL_DATA:-$ROOT}/policy"
PY_TORCH="${TREE_RL_PY_TORCH:-python3}"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$WORK"; cd "$WORK"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4
ARM=$1; GPU=${2:-}; IT=${3:-60}
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
SR="runs/p10g_grpo_fix2_dil_s42 runs/p10g_grpo_fix2_dil_s43 runs/p11_grpo_fix2_dil_s42 runs/p13ratio_grpo_fix2_dil_s42"
COMMON="--exported exported_fix2 --phys-python $PY --episodes 32 --arch dil --channels 32 --device cuda --seed 42
  --algo grpo --spill2-all --rich-obs --gamma-init 1.0 --kl-coef 0.02 --adv-clip 3.0 --lr 1e-4 --lr-final 1e-5 --ent 0.0
  --init runs/p11_grpo_fix2_dil_s42/last.pt"
if [ "$ARM" = "pf" ]; then
  "$PY_TORCH" "$HERE/train_policy.py" $COMMON --out runs/pf_p16 --train-sites kronhuset bilbao_w1 --test-sites athens \
    --iters 2 --configs-per-iter 2 --eval-every 1 --groups 2 --workers-per-group 4 --phys-threads 2 \
    --surr-configs 2 --surr-runs $SR > runs/pf_p16.log 2>&1
  echo "pf exit $?" >> runs/pf_p16.log
  exit 0
fi
EXTRA=""
[ "$ARM" = "surr" ] && EXTRA="--surr-configs 96 --surr-runs $SR"
R=p16${ARM}_from_p11
mkdir -p runs/$R
"$PY_TORCH" "$HERE/train_policy.py" $COMMON --out runs/$R --registry "$HERE/registry_all_v3.json" \
  --iters $IT --configs-per-iter 8 --eval-every 20 --groups 6 --workers-per-group 4 --phys-threads 2 $EXTRA > runs/$R.log 2>&1
echo "$R exit $? $(date -u)" >> runs/p16.status
