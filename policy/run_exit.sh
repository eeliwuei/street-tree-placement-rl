#!/bin/bash
# Expert iteration (ExIt) round 0, Supplementary S3: starting from p16surr iteration 40, imitation only (no sampling, no GRPO).
# Demonstrations = for every imit training condition, the best design ever evaluated with physics
# (experiments/exit/build_demos.py); control c1 = the imitating policy's own argmax designs.
# Model selection uses only the validation set (5 whole cities, 80 conditions); at the end best.pt is evaluated
# once on all 1,076 conditions (done.json final_best_summary).
# Usage: bash run_exit.sh <name> <demos r0|c1|path> <lse|max> <seed> [gpu index] [iterations=30] [extra args...]
# TP selects the trainer (default train_policy_exitdev_v1.py, the version that produced all runs/exit_* results).
# TREE_RL_EXIT_DIR overrides the directory of demos_r0.jsonl, demos_c1.jsonl and split_v1.json (default <repo>/experiments/exit).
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
NAME=$1; DEMO=$2; LOSS=$3; SEED=$4; GPU=${5:-}; IT=${6:-30}; shift 6 2>/dev/null || shift $#
EX="${TREE_RL_EXIT_DIR:-$ROOT/experiments/exit}"
case $DEMO in r0) DF=$EX/demos_r0.jsonl;; c1) DF=$EX/demos_c1.jsonl;; *) DF=$DEMO;; esac
TP=${TP:-$HERE/train_policy_exitdev_v1.py}
case $TP in /*) ;; *) [ -f "$TP" ] || TP=$HERE/$TP;; esac
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
R=runs/$NAME
mkdir -p $R
"$PY_TORCH" "$TP" --exported exported_fix2 --out $R --phys-python "$PY" --episodes 32 --arch dil --channels 32 --device cuda \
  --seed $SEED --algo grpo --spill2-all --rich-obs --gamma-init 1.0 --kl-coef 0.02 --adv-clip 3.0 --ent 0.0 \
  --init runs/p16surr_from_p11/last.pt --registry "$HERE/registry_all_v3.json" \
  --exit-only --exit-demos "$DF" --exit-loss $LOSS --exit-batch 32 --lr-exit 1e-4 --exit-kl-init 0.05 \
  --val-sites "$EX/split_v1.json" --select-on val --eval-subset val --iters $IT --eval-every 2 \
  --groups ${GROUPS_:-4} --workers-per-group ${WPG:-4} --phys-threads 2 "$@" > $R.log 2>&1
echo "$NAME exit $? $(date -u)" >> runs/exit.status
