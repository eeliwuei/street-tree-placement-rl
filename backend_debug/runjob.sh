#!/bin/bash
# One line of a jobs file: <site> <tag> [run_case args] [CPU]
# Jobs marked CPU run with SOLWEIG_NO_GPU=1, all others in solweig's default GPU mode.
#   bash backend_debug/runjob.sh "bilbao_w2 g_flat --flat-dem"
#   xargs -P 4 -I{} bash backend_debug/runjob.sh "{}" < backend_debug/jobs2.txt
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=4 TQDM_DISABLE=1
PY="${TREE_RL_PY_SOLWEIG:-python3}"
mkdir -p logs
set -- $1
site=$1; tag=$2; shift 2
args=(); cpu=0
for x in "$@"; do if [ "$x" = CPU ]; then cpu=1; else args+=("$x"); fi; done
if [ $cpu = 1 ]; then SOLWEIG_NO_GPU=1 "$PY" run_case.py --site $site --tag $tag "${args[@]}" > logs/${site}_$tag.log 2>&1
else "$PY" run_case.py --site $site --tag $tag "${args[@]}" > logs/${site}_$tag.log 2>&1; fi
echo "$site $tag exit $?"
