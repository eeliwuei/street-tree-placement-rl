# -*- coding: utf-8 -*-
"""Where do two runs differ? Pixel classes for the window-mean (9-16 h) Tmrt / shadow / vegetation-SVF difference.
usage (from backend_debug/): python spatial.py <site> <tag_a> <tag_b>   (reads runs/<site>/<tag>.npz)"""
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import data_path  # noqa: E402

site, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
a = np.load(f"runs/{site}/{A}.npz"); b = np.load(f"runs/{site}/{B}.npz")
cd = rasterio.open(data_path("multisite", "sites", site, "CDSM.tif")).read(1)
dsm, dem = a["dsm_used"], a["dem_used"]
bld = (dsm - dem) >= 2
ground = ~bld
canopy = cd > 0
near_bld = ndimage.binary_dilation(bld, iterations=3) & ground
near_can = ndimage.binary_dilation(canopy, iterations=5) & ground & ~canopy
H, W = dsm.shape
yy, xx = np.mgrid[:H, :W]
border = (np.minimum(np.minimum(yy, H - 1 - yy), np.minimum(xx, W - 1 - xx)) < 15) & ground
gy, gx = np.gradient(dem)
slope = np.degrees(np.arctan(np.hypot(gy, gx)))
steep = (slope > 5) & ground
hrs = a["hours"]; win = (hrs >= 9) & (hrs <= 16)
dT = a["tmrt"][win].astype(np.float64).mean(0) - b["tmrt"][win].mean(0)
dS = a["shadow"][win].astype(np.float64).mean(0) - b["shadow"][win].mean(0)
dV = a["svf_svf_veg"].astype(np.float64) - b["svf_svf_veg"]
print(f"== {site} {A}-{B}: window 9-16 h; slope>5deg cells {steep.sum()}")
print("  %-24s %7s %8s %9s %8s %8s" % ("class", "cells", "dTmrt", "|dT|>0.5", "dShadow", "dSVFveg"))
for name, m in [("ground (A)", ground), ("ground under canopy", ground & canopy), ("ground <=5px of canopy", near_can),
                ("ground <=3px of bldg", near_bld), ("ground open (other)", ground & ~canopy & ~near_can & ~near_bld),
                ("ground border 15px", border), ("ground slope>5deg", steep), ("roofs", bld)]:
    if m.sum() == 0:
        continue
    print("  %-24s %7d %+8.3f %9.1f%% %+8.4f %+8.4f" % (name, m.sum(), dT[m].mean(), 100 * (np.abs(dT[m]) > 0.5).mean(),
                                                    dS[m].mean(), dV[m].mean()))
q = np.percentile(dT[ground], [1, 5, 25, 50, 75, 95, 99])
print("  dTmrt ground percentiles 1/5/25/50/75/95/99:", " ".join("%+.2f" % v for v in q))
h, e = np.histogram(dT[ground], bins=[-50, -5, -1, -0.1, 0.1, 1, 5, 10, 20, 50])
print("  histogram:", ", ".join("[%g,%g): %.1f%%" % (e[i], e[i + 1], 100 * h[i] / ground.sum()) for i in range(len(h))))
