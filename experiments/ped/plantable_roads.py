# -*- coding: utf-8 -*-
"""Share of trunks on carriageways (definition of plantable.py) for the designs made on all open ground. Geometry only, no simulation."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import plantable as PL
E, HERE = PL.E, PL.HERE


def one(c):
    s, t = c["site"], c["tree"]; p = E.L.load_problem(s, t)
    r0 = PL.carriageway(s, p); D = {"greedy": [c["greedy"]], "policy": [c["policy"]], "best_found": [PL.best_found(s, t, c)[1]]}
    for d in PL.valid(s, t): D.setdefault(d["rule"], []).append(d["pos"])
    f = HERE / f"street_zone_out/{s}__{t}.json"
    if f.exists():
        q = json.loads(f.read_text())
        if q.get("S"): D["street_greedy"] = [q["S"]["pos"]]
    f = HERE / f"zone_greedy_out/{s}__{t}.json"
    if f.exists():
        q = json.loads(f.read_text())
        for k, v in q.items():
            if isinstance(v, dict) and "pos" in v: D["zone_out_" + k] = [v["pos"]]
    cand = p.cand_greedy.astype(bool); rc = r0[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
    return {"site": s, "tree": t, "cand_road": float(rc[cand].mean()), "ground_road": float(r0[p.area_A].mean()),
            "share": {k: float(np.mean([np.mean([r0[y, x] for y, x in q]) for q in v])) for k, v in D.items() if v}}


if __name__ == "__main__":
    with Pool(24) as P: R = P.map(one, E.e12.configs(), chunksize=4)
    (HERE / "plantable_roads.json").write_text(json.dumps(R))
    for k in sorted({k for r in R for k in r["share"]}): v = [r["share"][k] for r in R if k in r["share"]]; print(k, len(v), round(np.mean(v), 3))
    print("candidate cells", np.mean([r["cand_road"] for r in R]), "ground", np.mean([r["ground_road"] for r in R]))
