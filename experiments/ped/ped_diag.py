# -*- coding: utf-8 -*-
"""Diagnostic for item C (no SOLWEIG): where the trees of each design stand relative to buildings and to mask P.
Per condition: trunk distance to the nearest building cell for greedy, policy and best tier-1 rule seeds, and the
number of trunks inside P. Every 8th held-out condition (42 of 332). Writes ped_diag.json."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402

rows = []
for c in E.e12.configs()[::8]:
    p = E.L.load_problem(c["site"], c["tree"])
    P = E.ped_mask(p)
    dist = ndimage.distance_transform_edt(p.ground_full) * float(p.pix)   # metres to nearest building cell
    _, seeds = E.best_tier1(c["site"], c["tree"])
    def st(pos):
        pos = np.asarray(pos, int).reshape(-1, 2)
        return {"dist_median": float(np.median(dist[pos[:, 0], pos[:, 1]])),
                "in_P_share": float(P[pos[:, 0], pos[:, 1]].mean())}
    rows.append({"site": c["site"], "tree": c["tree"], "greedy": st(c["greedy"]), "policy": st(c["policy"]),
                 "rule": st(np.concatenate([np.asarray(d["pos"]) for d in seeds])), "P_share": float(P.sum() / p.area_A.sum()),
                 "P_has_building": bool((P & ~p.ground_full).any())})
    print(rows[-1], flush=True)
summ = {d: {"dist_median_of_medians": float(np.median([r[d]["dist_median"] for r in rows])),
            "in_P_share_mean": float(np.mean([r[d]["in_P_share"] for r in rows]))}
        for d in ("greedy", "policy", "rule")}
summ["n"] = len(rows); summ["any_P_has_building"] = any(r["P_has_building"] for r in rows)
(HERE / "ped_diag.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
print(json.dumps(summ, indent=1))
