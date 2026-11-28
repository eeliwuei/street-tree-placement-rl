# -*- coding: utf-8 -*-
"""Step 8: physics check of the g2_/g3_ global sites (exactly as globalgen/verify_global.py: SiteProblem builds,
greedy places 10 small trees, SOLWEIG rerun gives cooling > 0), only with the registry
generated_sites_global_<VERIFY_SET>.json (v2 default, v3 = g3_ sites), results in canopy_fix/verify_g<N>/ and the
SOLWEIG base cache in canopy_fix/cache_fix (multisite/cache_fix is not touched). Pure-CPU corrected mode.

    VERIFY_SET=v3 SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 TQDM_DISABLE=1 \\
        "${TREE_RL_PY_SOLWEIG:-python3}" -I globalgen/canopy_fix/verify_v2.py --part 0 --parts 6
    VERIFY_SET=v3 "${TREE_RL_PY_SOLWEIG:-python3}" -I globalgen/canopy_fix/verify_v2.py --collect
        -> canopy_fix/verify_results_g3.json
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

import verify_global as VG  # noqa: E402

_V = os.environ.get("VERIFY_SET", "v2")                # v2 = g2_ sites, v3 = g3_ sites (with noplant.tif)
VG.REG = C.MULTI / f"generated_sites_global_{_V}.json"
VG.OUT = C.HERE / f"verify_g{_V[1:]}"
VG.HERE = C.HERE                     # collect() writes HERE / verify_results.json -> renamed below
_orig_collect = VG.collect


def collect():
    _orig_collect()
    f = C.HERE / "verify_results.json"
    f.replace(C.HERE / f"verify_results_g{_V[1:]}.json")


VG.collect = collect
if os.environ.get("VERIFY_REVERSE"):
    # a second worker starts from the other end of the same part (existing results are skipped), so two workers
    # share one batch of sites
    VG.sorted = lambda x, **k: list(reversed(sorted(x, **k)))

if __name__ == "__main__":
    if "--collect" not in sys.argv:
        if not os.environ.get("SOLWEIG_NO_GPU"):
            raise SystemExit("set SOLWEIG_NO_GPU=1")
        sys.path.insert(0, str(C.ROOT / "multisite"))
        import site_problem as SP
        SP.CACHE = C.CACHE_FIX
        SP.CACHE.mkdir(parents=True, exist_ok=True)
        # noplant.tif (g3_ sites): restrict the trunk candidate positions only (noplant_patch.py; equivalent to the
        # site_problem.py handling described in RESULTS.md section 14)
        import noplant_patch
        noplant_patch.install(SP)
    VG.main()
