# -*- coding: utf-8 -*-
"""Tmrt / shadow by pixel class at the hour of maximum sun altitude, GPU vs CPU base runs.
Low canopy = CDSM in [1, 4) m (0.25*CDSM < 1 m -> TDSM becomes NaN in SurfaceData preprocessing).
usage (from backend_debug/): python plausibility.py <site> [<site> ...]   (reads runs/<site>/gpu_a.npz, cpu_a.npz)"""
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import data_path  # noqa: E402

for site in sys.argv[1:]:
    g = np.load(f"runs/{site}/gpu_a.npz"); c = np.load(f"runs/{site}/cpu_a.npz")
    cd = rasterio.open(data_path("multisite", "sites", site, "CDSM.tif")).read(1)
    ground = (g["dsm_used"] - g["dem_used"]) < 2
    j = int(np.argmax(g["sun_alt"]))
    sc = c["shadow"][j]
    classes = [("open ground, sunlit in CPU", ground & (cd < 1) & (sc > 0.99)),
               ("ground in building shade (CPU)", ground & (cd < 1) & (sc < 0.01)),
               ("under low canopy 1-4 m", ground & (cd >= 1) & (cd < 4)),
               ("under canopy >= 4 m", ground & (cd >= 4))]
    print(f"== {site}: hour {g['hours'][j]}, sun alt {g['sun_alt'][j]:.1f} deg")
    print("  %-32s %7s %10s %10s %10s %10s" % ("class", "cells", "Tmrt GPU", "Tmrt CPU", "shad GPU", "shad CPU"))
    for n, m in classes:
        if m.sum():
            print("  %-32s %7d %10.1f %10.1f %10.3f %10.3f" % (n, m.sum(), g["tmrt"][j][m].mean(), c["tmrt"][j][m].mean(),
                                                         g["shadow"][j][m].mean(), c["shadow"][j][m].mean()))
