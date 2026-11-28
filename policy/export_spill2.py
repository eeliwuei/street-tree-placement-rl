# -*- coding: utf-8 -*-
"""For every exported (site, tree type), prepare the quantities of the additive shadow-spill prior
(same definition as multisite/exp_spill2.py):
  S     sunlit ground (nt, h, w) = (W > 0) and ground
  wbar  mean of W over sunlit ground at each time step
  c     = rho * f0(greedy) / fa(greedy), aligns the magnitudes of the two terms (greedy = greedy_pos from the
        export file; no physics run)
  ell, R length and cut-off radius of the exponential kernel (m)
Saved to <exported>/spill2/<site>__<tree>.npz. Defaults ell = 6 m, rho = 0.5 (best of six settings on 188
held-out conditions).
Usage: python export_spill2.py --exported exported_fix2 --part 0 --parts 12
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
MS = HERE.parent / "multisite"
sys.path.insert(0, str(MS))
ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--parts", type=int, default=1)
ap.add_argument("--registry", type=Path, default=HERE / "registry_all_v3.json")
ap.add_argument("--sites", nargs="*")
ap.add_argument("--exported", default="exported_fix", help="export directory name (exported_fix2 for the corrected mode)")
ap.add_argument("--ell", type=float, default=6.0)
ap.add_argument("--rho", type=float, default=0.5)
a = ap.parse_args()
os.environ.setdefault("SOLWEIG_NO_GPU", "1")
from site_problem import SiteProblem  # noqa: E402

out = HERE / a.exported / "spill2"
out.mkdir(parents=True, exist_ok=True)
R = 40
yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
rr = np.hypot(yy, xx)
G = np.exp(-rr / a.ell)
G[rr > R] = 0
G /= G.sum()
sites = a.sites or (["jarntorget", "kronhuset", "bilbao_w1", "bilbao_w2", "athens"] + sorted(json.loads(a.registry.read_text(encoding="utf-8"))))
jobs = [(s, t) for s in sites for t in ("small", "large")]
for i, (s, t) in enumerate(jobs):
    f = out / f"{s}__{t}.npz"
    zf = HERE / a.exported / f"{s}__{t}.npz"
    if i % a.parts != a.part or f.exists() or not zf.exists():
        continue
    z = np.load(zf)
    p = SiteProblem(s, t, (9, 16))
    (r0, r1), (c0, c1) = p.clip_rows, p.clip_cols
    W, K = p.W.astype(np.float64), p.K.astype(np.float64)
    nt, h, w = W.shape
    assert W.shape == z["W"].shape, "export file does not match the current site crop"
    py0, px0 = p.buffer_y[0], p.buffer_x[0]
    kh, kw = K.shape[1:]
    ground = p.area_A[r0:r1, c0:c1].astype(np.float64)
    S = (W > 0) * ground[None]
    wbar = np.array([W[k][S[k] > 0].mean() if (S[k] > 0).any() else 0.0 for k in range(nt)])
    u = np.zeros_like(W)
    for Y, X in z["greedy_pos"].tolist():
        y0, x0 = int(Y) - r0 - py0, int(X) - c0 - px0
        ys, xs, ye, xe = max(y0, 0), max(x0, 0), min(y0 + kh, h), min(x0 + kw, w)
        u[:, ys:ye, xs:xe] = np.maximum(u[:, ys:ye, xs:xe], K[:, ys - y0:ye - y0, xs - x0:xe - x0])
    f0g = float((W * u).sum())
    fag = sum(wbar[k] * float((S[k] * (1 - u[k]) * signal.fftconvolve(u[k] * S[k], G, mode="same")).sum()) for k in range(nt))
    c = a.rho * f0g / fag if fag > 0 else 0.0
    np.savez_compressed(f, S=S.astype(np.uint8), wbar=wbar.astype(np.float32), c=np.float32(c), ell=np.float32(a.ell), R=np.int32(R),
                        rho=np.float32(a.rho))
    print(s, t, round(c, 4), flush=True)
os._exit(0)
