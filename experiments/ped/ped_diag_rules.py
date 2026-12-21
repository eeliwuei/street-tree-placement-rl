# -*- coding: utf-8 -*-
"""Post-hoc diagnostic (no SOLWEIG): share of building-side trunks inside the pedestrian zone P and 2-6 m from its
buildings, on all held-out conditions. The rule counts structures above 0.5 m as buildings, the zone those of at
least 2 m, so the shares are below 1. Same valid designs as ped_rules.py. Writes ped_diag_rules.json."""
import json, os, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402
from ped_rules import valid_designs  # noqa: E402


def job(c):
    s, t = c["site"], c["tree"]
    used = [d["pos"] for d in valid_designs(s, t) if d["rule"] == "building_side"]
    if not used:
        return {"site": s, "tree": t, "n": 0}
    p = E.L.load_problem(s, t)
    P = E.ped_mask(p)
    dist = ndimage.distance_transform_edt(p.ground_full) * float(p.pix)
    y, x = np.concatenate([np.asarray(q, int) for q in used]).T
    d = dist[y, x]
    return {"site": s, "tree": t, "n": len(d), "in_P": float(P[y, x].mean()), "band": float(((d >= 2) & (d <= 6)).mean()),
            "max_dist": float(d.max())}


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.environ.get("NPROC", 16))) as pool:
        rows = pool.map(job, E.e12.configs(), chunksize=1)
    ok = [r for r in rows if r["n"]]
    summ = {"n_conditions": len(ok), "in_P_mean": float(np.mean([r["in_P"] for r in ok])),
            "band_mean": float(np.mean([r["band"] for r in ok])),
            "share_conditions_all_in_P": float(np.mean([r["in_P"] == 1 for r in ok]))}
    (HERE / "ped_diag_rules.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))
