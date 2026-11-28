#!/bin/bash
# Data export for all conditions (stage "export") and the PPO run p10 (stage "train"), with both corrections:
#   1) southern-hemisphere leaf-on in summer (MS_LEAF_ON=1)  2) corrected shadow kernel (MS_TREE_GROUND=0)
# Exports go to exported_fix2 (W and K use the new kernel; the denominator greedy_A of the ratio is still the
# cooling of the original TreePlanter greedy under the corrected physics).
# The "export" stage writes export_fix2_logs/sites.txt (5 demo sites + registry_all_v3 sites = 538 sites, 1,076
# npz files), runs export_site.py in parallel and then export_spill2.py (spill2/, needed by the --spill2-prior runs p10g and p12d,
# by --learned-prior (p13) and by fit_out_model.py / export_top_positions.py; not by p11/p16, which use --spill2-all).
# The "train" stage (PPO, additive spill prior, gamma init 1) is the earlier PPO run and is not needed for the paper policy.
# Usage: bash run_p10.sh <export|train> [seed=42] [gpu index] [parallel jobs=24]
# Interpreters: TREE_RL_PY_SOLWEIG (solweig) and TREE_RL_PY_TORCH (torch); outputs under ${TREE_RL_DATA:-<repo>}/policy.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WORK="${TREE_RL_DATA:-$ROOT}/policy"
PY_TORCH="${TREE_RL_PY_TORCH:-python3}"
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p "$WORK"; cd "$WORK"
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 TQDM_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4
STAGE=$1; SEED=${2:-42}; GPU=${3:-}; PAR=${4:-24}
export HERE PY
if [ "$STAGE" = "export" ]; then
  mkdir -p export_fix2_logs
  ( echo jarntorget; echo kronhuset; echo bilbao_w1; echo bilbao_w2; echo athens
    "$PY" -I -c "import json,sys;print(chr(10).join(sorted(json.load(open(sys.argv[1])))))" "$HERE/registry_all_v3.json" ) > export_fix2_logs/sites.txt
  cat export_fix2_logs/sites.txt | xargs -P $PAR -n 4 bash -c "\"\$PY\" \"\$HERE/export_site.py\" --out exported_fix2 --sites \"\$@\" >> export_fix2_logs/\$1.log 2>&1" _
  echo "export_site fix2 done $(date -u) $(ls exported_fix2/*.npz | wc -l) files" >> export_fix2.status
  for k in $(seq 0 11); do "$PY" "$HERE/export_spill2.py" --exported "$WORK/exported_fix2" --registry "$HERE/registry_all_v3.json" --part $k --parts 12 > export_fix2_logs/spill2_$k.log 2>&1 & done
  wait
  echo "export_spill2 fix2 done $(date -u) $(ls exported_fix2/spill2 | wc -l) files" >> export_fix2.status
  exit 0
fi
mkdir -p runs/p10_fix2_dil_s${SEED}
echo "initial policy = additive spill greedy (gamma-init 1), not plain greedy" > runs/p10_fix2_dil_s${SEED}/PRIOR_INIT
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY_TORCH" "$HERE/train_policy.py" --exported exported_fix2 --out runs/p10_fix2_dil_s${SEED} \
  --phys-python "$PY" --registry "$HERE/registry_all_v3.json" \
  --iters 300 --episodes 32 --configs-per-iter 8 --eval-every 20 --groups 4 --workers-per-group 4 --phys-threads 2 \
  --arch dil --channels 32 --seed $SEED --device cuda --spill2-prior --gamma-init 1.0 > runs/p10_fix2_dil_s${SEED}.log 2>&1
echo "p10_fix2_dil_s${SEED} exit $? $(date -u)" >> runs/p10.status
