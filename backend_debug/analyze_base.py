# -*- coding: utf-8 -*-
"""Compare two runs of run_case.py (usually gpu_a vs cpu_a) for one site: determinism, per-hour, per-component.
usage (from backend_debug/): python analyze_base.py <site> <tag_a> <tag_b>   (reads runs/<site>/<tag>.npz)"""
import sys
import numpy as np
site, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
a = np.load(f"runs/{site}/{A}.npz"); b = np.load(f"runs/{site}/{B}.npz")
dsm, dem = a["dsm_used"], a["dem_used"]
ground = (dsm - dem) < 2
print(f"== {site}: {A} vs {B}; grid {dsm.shape}, ground cells {ground.sum()}")
for k in a.files:
    if a[k].dtype == np.uint8:
        x, y = a[k], b[k]
        print(f"  {k:14s} bytes differing {(x != y).mean():.4%}  bits differing {np.unpackbits((x ^ y).ravel()).mean():.4%}")
        continue
    if a[k].ndim == 2 and a[k].shape == dsm.shape:
        d = a[k].astype(np.float64) - b[k].astype(np.float64)
        if np.abs(d).max() > 0:
            print(f"  {k:14s} max|d| {np.nanmax(np.abs(d)):.4g}  mean d {np.nanmean(d):+.4g}  mean d ground {np.nanmean(d[ground]):+.4g}  frac>1e-4 {(np.abs(d) > 1e-4).mean():.3%}")
        else:
            print(f"  {k:14s} identical")
hours, alt = a["hours"], a["sun_alt"]
print("  hour  alt   dTmrt_gnd  |d|>0.1K  dShadow_mean  frac_shadow_diff  dKdown  dKup  dLdown  dLup")
for j in range(len(hours)):
    dt = a["tmrt"][j].astype(np.float64) - b["tmrt"][j]
    ds = a["shadow"][j].astype(np.float64) - b["shadow"][j]
    row = [f"{hours[j]:4d} {alt[j]:5.1f}", f"{dt[ground].mean():+9.3f}", f"{(np.abs(dt[ground]) > 0.1).mean():7.1%}",
           f"{ds[ground].mean():+10.4f}", f"{(np.abs(ds[ground]) > 1e-3).mean():8.2%}"]
    for k in ("kdown", "kup", "ldown", "lup"):
        row.append(f"{(a[k][j].astype(np.float64) - b[k][j])[ground].mean():+7.2f}")
    print("  " + "  ".join(row))
