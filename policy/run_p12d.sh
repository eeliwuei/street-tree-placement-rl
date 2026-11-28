#!/bin/bash
# Run p12d (lineage only): identical to the control p10g plus difference-reward sampling (--diff-groups 4: the
# 8 designs of a group differ in one tree only), to test whether per-tree credit assignment speeds up learning.
# Needs exported_fix2/spill2 (export_spill2.py, see run_p10.sh export). Its physics-evaluated designs
# (runs/p12d_grpo_fix2_dil_s42/designs.jsonl) are read by experiments/rules/analyze_rules.py and experiments/exit/build_demos.py.
# Usage: bash run_p12d.sh [seed=42] [gpu index]     preflight: bash run_p12d.sh pf [gpu index]
# Interpreters: TREE_RL_PY_TORCH (torch) and TREE_RL_PY_SOLWEIG (solweig); outputs under ${TREE_RL_DATA:-<repo>}/policy.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${TREE_RL_DATA:-$ROOT}/policy"
PY_TORCH="${TREE_RL_PY_TORCH:-python3}"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$WORK"; cd "$WORK"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=4
SEED=${1:-42}; GPU=${2:-}
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if [ "$SEED" = "pf" ]; then
  "$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/pf_p12d \
    --phys-python "$PY" --train-sites kronhuset bilbao_w1 --test-sites athens \
    --iters 2 --episodes 32 --configs-per-iter 4 --eval-every 1 --groups 2 --workers-per-group 4 --phys-threads 2 \
    --arch dil --channels 32 --seed 42 --device cuda --spill2-prior --gamma-init 1.0 --algo grpo --diff-groups 4 > runs/pf_p12d.log 2>&1
  echo "pf exit $?" >> runs/pf_p12d.log
  exit 0
fi
mkdir -p runs/p12d_grpo_fix2_dil_s${SEED}
echo "initial policy = additive spill greedy (gamma-init 1), same as p10; GRPO + difference-reward sampling (4 groups of 8)" > runs/p12d_grpo_fix2_dil_s${SEED}/PRIOR_INIT
"$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/p12d_grpo_fix2_dil_s${SEED} \
  --phys-python "$PY" --registry "$HERE/registry_all_v3.json" \
  --iters 300 --episodes 32 --configs-per-iter 8 --eval-every 20 --groups 4 --workers-per-group 4 --phys-threads 2 \
  --arch dil --channels 32 --seed $SEED --device cuda --spill2-prior --gamma-init 1.0 --algo grpo --diff-groups 4 > runs/p12d_grpo_fix2_dil_s${SEED}.log 2>&1
echo "p12d_grpo_fix2_dil_s${SEED} exit $? $(date -u)" >> runs/p12d.status
