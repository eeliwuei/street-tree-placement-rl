# -*- coding: utf-8 -*-
"""Diagnostic, no SOLWEIG run: distance of every trunk to the nearest building and share of trunks inside the
pedestrian zone, for all 332 held-out conditions. Replaces ped_diag.py, whose every-8th sample held only small
trees because the conditions alternate between small and large trees.

    python ped_diag_all.py <part> <parts>     writes ped_diag_all_<part>.json; merged into ped_diag_all.json"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402

rows = []
part, parts = int(sys.argv[1]), int(sys.argv[2])
for c in E.e12.configs()[part::parts]:
    p = E.L.load_problem(c["site"], c["tree"])
    P = E.ped_mask(p)
    dist = ndimage.distance_transform_edt(p.ground_full) * float(p.pix)   # metres to nearest building cell
    _, seeds = E.best_tier1(c["site"], c["tree"])
    def st(pos):
        pos = np.asarray(pos, int).reshape(-1, 2)
        return {"dist_median": float(np.median(dist[pos[:, 0], pos[:, 1]])),
                "in_P_share": float(P[pos[:, 0], pos[:, 1]].mean())}
    rows.append({"site": c["site"], "tree": c["tree"], "greedy": st(c["greedy"]), "policy": st(c["policy"]),
                 "zone_greedy": st(json.loads((HERE / "zone_greedy_out" / f"{c['site']}__{c['tree']}.json").read_text())["Z"]["pos"]),
                 "rule": st(np.concatenate([np.asarray(d["pos"]) for d in seeds])), "P_share": float(P.sum() / p.area_A.sum()),
                 "P_has_building": bool((P & ~p.ground_full).any())})
    print(rows[-1], flush=True)
(HERE / f"ped_diag_all_{part}.json").write_text(json.dumps(rows))
