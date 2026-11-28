#!/bin/sh
# F6: LiDAR surfaces for the three LAUSD schoolyards, then SOLWEIG vs observed Tmrt.
# Interpreters: TREE_RL_PY_LIDAR (laspy), TREE_RL_PY_SAT (pystac-client, planetary-computer), TREE_RL_PY_SOLWEIG.
# Data root: TREE_RL_DATA (default = repository root); everything is read and written under $TREE_RL_DATA/satellite.
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
DATA="$(cd "${TREE_RL_DATA:-$REPO}" && pwd)" || exit 1
export TREE_RL_DATA="$DATA"   # absolute, so the Python scripts see the same root after the cd below
SAT="$DATA/satellite"
PY_LIDAR="${TREE_RL_PY_LIDAR:-python3}"
PY_SAT="${TREE_RL_PY_SAT:-python3}"
PY_SOLWEIG="${TREE_RL_PY_SOLWEIG:-python3}"
cd "$SAT" || exit 1
CODE="$REPO/satellite/scripts/p3"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 TQDM_DISABLE=1
export TMPDIR="$SAT/work/p3/tmp"
mkdir -p work/p3/logs "$TMPDIR"
for c in lausd_he lausd_be lausd_se; do
  [ -f work/p3/$c/ept_stats.json ] || "$PY_LIDAR" -I "$CODE/p3_ept.py" --city $c --workers 6 --max-gb 2 > work/p3/logs/ept_$c.log 2>&1
  [ -f work/p3/$c/naip_ndvi.npy ] || "$PY_SAT" -I "$CODE/p3_naip.py" --city $c > work/p3/logs/naip_$c.log 2>&1
  [ -f work/p3/$c/layers.npz ] || "$PY_SAT" -I "$CODE/p3_layers.py" --city $c > work/p3/logs/layers_$c.log 2>&1
  echo "$c surface rc=$?" >> work/p3/logs/insitu.status
done
"$PY_SOLWEIG" -I "$CODE/p3_insitu.py" > work/p3/logs/insitu.log 2>&1
echo "insitu rc=$?" >> work/p3/logs/insitu.status
