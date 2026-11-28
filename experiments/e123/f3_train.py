# -*- coding: utf-8 -*-
"""Companion of f3: the same geometry features for training sites (registry_all_v3 role != test), used to judge
whether held-out sites fall outside the training distribution.
Needs no designs, only reads SiteProblem arrays. Environment as for e12. Usage: python f3_train.py <n_processes>"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e123_lib as L  # noqa: E402

H = Path(__file__).resolve().parent


def geo(st):
    s, t = st
    try:
        p = L.load_problem(s, t)
        pix = float(p.pix); A = p.area_A; cm = p.candidate_mask; bld = ~p.ground_full
        near = ndimage.binary_dilation(A, iterations=max(1, int(round(30 / pix))))
        _, ncomp = ndimage.label(cm)
        return dict(site=s, tree=t, n_cand_cells=int(cm.sum()), packing=float(10 * (np.sqrt(3) / 2) * p.dia ** 2 / max(cm.sum(), 1)),
                    base_tmrt=float(p._tbase_mean[A].mean()), canopy_frac_A=float(((p.cdsm > 0) & A).sum() / max(A.sum(), 1)),
                    mean_bld_height=float((p.dsm - p.dem)[bld].mean()) if bld.any() else 0.0,
                    bld_frac_near_A=float(bld[near].mean()), cand_components=int(ncomp), area_A_m2=float(A.sum() * pix * pix),
                    lat=float(p.lat))
    except Exception as e:  # noqa: BLE001
        return dict(site=s, tree=t, error=repr(e)[:300])


if __name__ == "__main__":
    reg = json.loads((L.ROOT / "policy/registry_all_v3.json").read_text(encoding="utf-8"))
    sites = [k for k, v in reg.items() if v.get("role") != "test" and (L.data_path(f"policy/exported_fix2/{k}__small.npz")).exists()]
    jobs = [(s, t) for s in sites for t in ("small", "large")]
    with Pool(int(sys.argv[1])) as pool:
        rows = pool.map(geo, jobs, chunksize=2)
    with open(H / "f3_train_features.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    roles = {}
    for v in reg.values():
        roles[v.get("role")] = roles.get(v.get("role"), 0) + 1
    print("roles", roles, "ok", sum("error" not in r for r in rows), "err", sum("error" in r for r in rows))
