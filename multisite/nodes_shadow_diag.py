# -*- coding: utf-8 -*-
"""Detailed check of step 1: one tree, shadow kernel K of the cheap model against the shadow change of the physics model,
hour by hour. Usage: python multisite/nodes_shadow_diag.py <site> <tree>"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "globalgen" / "canopy_fix"))
import site_problem
from site_problem import SiteProblem, greedy
site, tree = sys.argv[1], sys.argv[2]
p = SiteProblem(site, tree, (9, 16))
g = greedy(p, 1)
y, x = int(g["ys"][0]), int(g["xs"][0])
(r0, r1), (c0, c1) = p.clip_rows, p.clip_cols
rr = list(p.r_range)
print("tree", tree, "height", p.height, "dia", p.dia, "trunk", p.trunk, "pix", p.pix, "K shape", p.K.shape, "pos clip", (y, x))
base = p.base_run()
S0 = base["shadow"][rr].astype(float)[:, r0:r1, c0:c1]
full = p.to_full([y], [x])
c, t, canopy = p.planted_cdsm(full)
fy, fx = full[0]
print("canopy cells", int(canopy.sum()), "cdsm at trunk", float(c[fy, fx]), "existing cdsm there", float(p.cdsm[fy, fx]), "tdsm at trunk", float(t[fy, fx]),
      "new canopy max", float((c - p.cdsm).max()), "new trunk-zone max", float((t - 0.25 * p.cdsm).max()))
tm, sh, alt, azi, hours = p._run_solweig(c, t, rr[-1] + 1)
S1 = sh[rr].astype(float)[:, r0:r1, c0:c1]
K = p.K.astype(float)
nt, kh, kw = K.shape
py0, px0 = p.buffer_y[0], p.buffer_x[0]
h, w = S0.shape[1:]
y0, x0 = y - py0, x - px0
ys, xs, ye, xe = max(y0, 0), max(x0, 0), min(y0 + kh, h), min(x0 + kw, w)
A = p.area_A[r0:r1, c0:c1]
for j in range(nt):
    u = np.zeros((h, w)); u[ys:ye, xs:xe] = K[j, ys - y0:ye - y0, xs - x0:xe - x0]
    d = (S0[j] - S1[j])
    print(f"hour {hours[rr[j]]:2d} alt {alt[rr[j]]:5.1f} azi {azi[rr[j]]:6.1f} | K cells {int((u > 0).sum()):4d}  K on ground&sun {float((u * (S0[j] > 0.99) * A).sum()):7.1f}"
          f" | phys shadow change: cells {int((d > 0.01).sum()):4d} sum {d.sum():7.1f}  mean change where changed {d[d > 0.01].mean() if (d > 0.01).any() else 0:.3f}"
          f"  overlap cells {int(((u > 0) & (d > 0.01)).sum()):4d}")
j = nt // 2
u = np.zeros((h, w)); u[ys:ye, xs:xe] = K[j, ys - y0:ye - y0, xs - x0:xe - x0]
d = S0[j] - S1[j]
m = (u > 0) | (d > 0.01)
yy, xx = np.where(m)
a0, a1, b0, b1 = yy.min() - 1, yy.max() + 2, xx.min() - 1, xx.max() + 2
print("map at hour", hours[rr[j]], " K=shadow in cheap model  P=shadow in physics  B=both  T=trunk  #=building  v=existing tree shade (S0<0.99)  .=other")
for r in range(a0, a1):
    line = ""
    for q in range(b0, b1):
        ch = "."
        if not A[r, q]: ch = "#"
        elif S0[j, r, q] < 0.99: ch = "v"
        k_, p_ = u[r, q] > 0, d[r, q] > 0.01
        if k_ and p_: ch = "B"
        elif k_: ch = "K"
        elif p_: ch = "P"
        if (r, q) == (y, x): ch = "T"
        line += ch
    print(line)
print("phys shadow values S1 in the changed cells (unique, rounded):", np.unique(np.round(S1[j][d > 0.01], 2))[:20])
