# -*- coding: utf-8 -*-
"""Mask fallback of the g3_ sites: the TreePlanter greedy (the reference of training and evaluation) stops early when
the mask fragments the candidate set (fewer than 10 trees placed). These sites move to a milder mask in order
mask8 -> mask2 -> no mask until greedy places 10 trees in the physics check.

    python -I globalgen/canopy_fix/g3_fallback.py next   # reads verify_results_g3.json, moves failed sites to the
                                                         # next mask and deletes their check results
    then rerun verify_v2.py on these sites (VERIFY_SET=v3 --only ...) and --collect; repeat until nothing fails.
site.json -> noplant.tag / fallback of each site records the mask finally used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

import make_global_sites as M  # noqa: E402
from gg_common import Grid, write_tif  # noqa: E402

ORDER = ["mask8", "mask2", None]


def main():
    res = json.loads((C.HERE / "verify_results_g3.json").read_text(encoding="utf-8"))
    failed = sorted(res["failed"])
    todo = []
    for name in failed:
        d = C.SITES / name
        sj = json.loads((d / "site.json").read_text(encoding="utf-8"))
        cur = (sj.get("noplant") or {}).get("tag")
        nxt = ORDER[ORDER.index(cur) + 1] if cur in ORDER[:-1] else None
        city = sj["city"]
        doc = json.loads((C.GG / "cities" / f"{city}.json").read_text(encoding="utf-8"))
        g = Grid(doc["epsg"], *doc["window"])
        x0, y0, x1, y1 = sj["window"]
        r, c = int(g.y1 - y1), int(x0 - g.x0)
        hist = (sj.get("noplant") or {}).get("fallback_history", []) + [cur]
        if nxt is None:
            if (d / "noplant.tif").exists():
                (d / "noplant.tif").unlink()
            sj["noplant"] = dict(tag=None, fallback_history=hist,
                                 note="no mask: TreePlanter greedy could not place 10 trees with any mask")
        else:
            z = np.load(C.WORK / "global" / M.window_key(city, g) / f"noplant_{nxt}.npz", allow_pickle=False)
            m = z["mask"][r:r + 300, c:c + 300]
            write_tif(d / "noplant.tif", m.astype(np.float32), Grid(sj["epsg"], x0, y0, x1, y1))
            sj["noplant"] = dict(tag=nxt, params=json.loads(str(z["params"])), share=round(float(m.mean()), 4),
                                 fallback_history=hist,
                                 note="1 = do not plant (possibly existing canopy or small structure)")
        (d / "site.json").write_text(json.dumps(sj, indent=1, ensure_ascii=False), encoding="utf-8")
        f = C.HERE / "verify_g3" / f"{name}.json"
        if f.exists():
            f.unlink()
        todo.append(name)
        print(name, cur, "->", nxt, flush=True)
    (C.HERE / "logs" / "g3_fallback_todo.txt").write_text(" ".join(todo), encoding="utf-8")
    print(len(todo), "sites to re-verify")


if __name__ == "__main__":
    main()
