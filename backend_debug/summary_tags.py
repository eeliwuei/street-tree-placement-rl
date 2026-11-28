# -*- coding: utf-8 -*-
"""Table: each run of a site vs a GPU reference and a CPU reference (window 9-16 h, ground = DSM-DEM < 2 m).
usage (from backend_debug/): python summary_tags.py <site> <gpu_ref> <cpu_ref> tag1 tag2 ...   (refs usually gpu_a cpu_a)"""
import json
import sys
import numpy as np
site, G, C, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def load(t):
    return np.load(f"runs/{site}/{t}.npz")
def win_mean(z, k="tmrt"):
    h = z["hours"]; w = (h >= 9) & (h <= 16)
    return z[k][w].astype(np.float64).mean(0)
g, c = load(G), load(C)
ground = (g["dsm_used"] - g["dem_used"]) < 2
print(f"== {site}  (ground cells {ground.sum()})")
print("  %-14s %-34s %9s %9s %9s %9s %9s %8s" % ("tag", "gpu state", "Tmrt_gnd", "-gpuref", "-cpuref", "shadow", "svf_veg", "dispatch"))
for t in [G, C] + tags:
    z = load(t)
    info = json.load(open(f"runs/{site}/{t}.json"))
    gnd = (z["dsm_used"] - z["dem_used"]) < 2      # flat-DEM runs keep the same nDSM, so same ground
    T = win_mean(z)
    st = info["gpu_state"]
    s = "".join(k[0].upper() if v else k[0].lower() for k, v in [("shadow/svf", st["shadow_svf"]), ("aniso", st["aniso"]), ("gvf", st["gvf"]), ("precompgvf", st["gvfpre"])])
    same_g = all(np.array_equal(z[k], g[k], equal_nan=True) for k in ("tmrt", "shadow"))
    same_c = all(np.array_equal(z[k], c[k], equal_nan=True) for k in ("tmrt", "shadow"))
    extra = " ==GPUREF" if same_g else (" ==CPUREF" if same_c else "")
    print("  %-14s %-34s %9.3f %+9.3f %+9.3f %9.4f %9.4f %8d%s" % (
        t, s + (" NO_GPU" if info["no_gpu_env"] else ""), T[gnd].mean(), T[gnd].mean() - win_mean(g)[ground].mean(),
        T[gnd].mean() - win_mean(c)[ground].mean(), win_mean(z, "shadow")[gnd].mean(), z["svf_svf_veg"][gnd].mean(),
        info["gpu_dispatch"], extra))
