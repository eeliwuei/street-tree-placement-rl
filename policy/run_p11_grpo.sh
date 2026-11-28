#!/bin/bash
# Stage 1 of the learned placement policy (run p11_grpo_fix2_dil_s42): GRPO from the formula prior.
# Changes against the earlier PPO training (cross-site value-baseline bias of 8.4x plus f0 shaping distortion,
# which left only 51.6 % of advantage signs correct):
#   1) --algo grpo: critic-free group-relative advantage (the 32 designs of a condition are compared directly)
#   2) --kl-coef 0.02 --lr 1e-4 --lr-final 1e-5 --ent 0.0: stable updates (lr 3e-4 gave clip_frac 0.33 and a flat entropy)
#   3) --spill2-all --gamma-init 1.0: "spill to all ground" prior (computed on the GPU, no re-export)
#   4) --rich-obs: ground mask area_A, early/mid/late-period weights and shade, exact placed-tree map
# Data: exported_fix2 (southern-hemisphere leaf-on MS_LEAF_ON=1 and corrected shadow kernel MS_TREE_GROUND=0).
# Usage: bash run_p11_grpo.sh [seed=42] [gpu index] [groups=6] [workers_per_group=4]
# Interpreters: TREE_RL_PY_TORCH (torch) and TREE_RL_PY_SOLWEIG (solweig); outputs under ${TREE_RL_DATA:-<repo>}/policy.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${TREE_RL_DATA:-$ROOT}/policy"
PY_TORCH="${TREE_RL_PY_TORCH:-python3}"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$WORK"; cd "$WORK"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4

SEED=${1:-42}
GPU=${2:-}
N_GROUPS=${3:-6}
WPG=${4:-4}
OUT="runs/p11_grpo_fix2_dil_s${SEED}"

mkdir -p "$OUT"
echo "initial policy = all-ground additive spill greedy (gamma-init 1), trained with critic-free GRPO" > "$OUT/PRIOR_INIT"

[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
"$PY_TORCH" "$HERE/train_policy.py" \
  --exported exported_fix2 --out "$OUT" \
  --phys-python "$PY" --registry "$HERE/registry_all_v3.json" \
  --iters 300 --episodes 32 --configs-per-iter 8 --eval-every 20 \
  --groups "$N_GROUPS" --workers-per-group "$WPG" --phys-threads 2 \
  --arch dil --channels 32 --seed "$SEED" --device cuda \
  --algo grpo --spill2-all --rich-obs --gamma-init 1.0 \
  --kl-coef 0.02 --adv-clip 3.0 --lr 1e-4 --lr-final 1e-5 --ent 0.0 \
  > "${OUT}.log" 2>&1
echo "p11_grpo_fix2_dil_s${SEED} exit $? $(date -u)" >> runs/p11.status
