# -*- coding: utf-8 -*-
"""Step 7b: physics transfer test (exactly the procedure of VALIDATION.md section 3, only the canopy layer of the
global version changes).

For 12 validation sites (4 per LiDAR city), the greedy design of 10 small trees on the global version + 20 random
designs are each scored with SOLWEIG on both the global and the LiDAR version; reported are the share of the LiDAR
optimum cooling obtained by the design optimised on the global version (regret) and the rank agreement (Spearman).

Uses run() of globalgen/validate_physics.py with three path changes (the original file is not modified):
  * global-version sites: variant=best reads globalgen/validation/sites/best (original layers, read only); other
    variants read canopy_fix/validation/sites/<variant>
  * results go to canopy_fix/validation/physics/<variant>/<site>.json
  * the SOLWEIG base cache goes to canopy_fix/cache_fix (multisite/cache_fix is not touched)
Pure-CPU corrected mode is required: SOLWEIG_NO_GPU=1 (the GPU shadow kernel drops 1-4 m vegetation).

    SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 TQDM_DISABLE=1 \\
      "${TREE_RL_PY_SOLWEIG:-python3}" -I globalgen/canopy_fix/phys_transfer.py --variant ens2 --n-random 20 --sites amsterdam_t0000_0000 ...
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if not os.environ.get("SOLWEIG_NO_GPU"):
    raise SystemExit("set SOLWEIG_NO_GPU=1 (CPU = corrected physics mode)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

sys.path.insert(0, str(C.ROOT / "multisite"))
import site_problem as SP  # noqa: E402
import validate_physics as VP  # noqa: E402

SP.CACHE = C.CACHE_FIX
SP.CACHE.mkdir(parents=True, exist_ok=True)
VP.OUT = C.HERE / "validation" / "physics"


def register(lidar_name, variant):
    city = lidar_name.split("_t")[0]
    epw = VP.lidar_epw(city)
    gname = f"gv_{variant}_{lidar_name}"
    base = C.GG / "validation" / "sites" if variant == "best" else C.HERE / "validation" / "sites"
    gdir = base / variant / f"gv_{lidar_name}"
    if not (gdir / "DSM.tif").exists():
        raise FileNotFoundError(gdir)
    SP.SITES[lidar_name] = dict(kind="prepared", label=lidar_name, met="epw", met_file=epw)
    SP.SITES[gname] = dict(kind="prepared", label=gname, met="epw", met_file=epw)
    VP._DIRS[gname] = gdir
    return gname


VP.register = register

if __name__ == "__main__":
    VP.main()            # parses --variant / --sites / --n-random / --seed, ends with os._exit(0)
