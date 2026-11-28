# -*- coding: utf-8 -*-
"""E1 robustness rescoring + E2 decomposition of the gain (evaluation only, no training).
Conditions: 332 held-out conditions (athens + the 165 role=test sites of registry_all_v3 x small/large tree).
Designs: greedy = greedy_tp_pos from the export file (the original TreePlanter greedy used as the ratio
         denominator; greedy_pos if absent); policy = p16surr_from_p11 evaluation at iteration 40
         (deterministic design, held-out 1.0531).
Under every setting (e123_lib.VARIANTS) the baseline, greedy and policy are recomputed. V0 additionally
outputs kdown/kup/ldown/lup for the E2 decomposition.
Usage: python e12.py <n_processes> [max_conditions]   results are appended to e12_results.jsonl (resumable)."""
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e123_lib as L  # noqa: E402

POL = L.ROOT / "policy"              # site registry (in the repository)
POLD = L.data_path("policy")         # exported conditions and training runs (data)
OUT = Path(__file__).resolve().parent / "e12_results.jsonl"
COMPS = ("kdown", "kup", "ldown", "lup")


def configs():
    reg = json.loads((POL / "registry_all_v3.json").read_text(encoding="utf-8"))
    test = ["athens"] + [k for k, v in reg.items() if v.get("role") == "test"]
    pol = {}
    for line in open(POLD / "runs/p16surr_from_p11/designs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["tag"] == "eval" and d["it"] == 40:
            pol[(d["site"], d["tree"])] = d
    cs = []
    for s in test:
        for t in ("small", "large"):
            z = np.load(POLD / f"exported_fix2/{s}__{t}.npz")
            g = z["greedy_tp_pos"] if "greedy_tp_pos" in z.files else z["greedy_pos"]
            e = pol[(s, t)]
            cs.append(dict(site=s, tree=t, greedy=g.tolist(), policy=e["pos"], greedy_A_ref=float(z["greedy_A"]),
                           policy_A_logged=e["cool_A"]))
    return cs


def job(c):
    t0 = time.time()
    try:
        p = L.load_problem(c["site"], c["tree"])
        out = dict(site=c["site"], tree=c["tree"], greedy_A_ref=c["greedy_A_ref"], policy_A_logged=c["policy_A_logged"],
                   var={})
        base0 = None
        for vn, var in L.VARIANTS.items():
            try:
                outs = ("tmrt",) + (COMPS if vn in ("V0", "ISO") else ())
                if vn == "TRK50":
                    base = base0                       # existing trees unchanged: baseline equals V0
                else:
                    base = L.fields(p, None, var, outs)
                if vn == "V0":
                    base0 = base
                r = {}
                for dn in ("greedy", "policy"):
                    des = L.fields(p, c[dn], var, outs)
                    r[dn] = L.decompose(p, base, des, COMPS) if vn in ("V0", "ISO") else {"cool_A": L.cool_A(p, base, des)}
                out["var"][vn] = r
            except Exception:
                out["var"][vn] = {"error": traceback.format_exc()[-800:]}
        out["sec"] = time.time() - t0
        return out
    except Exception:
        return dict(site=c["site"], tree=c["tree"], error=traceback.format_exc()[-1500:])


if __name__ == "__main__":
    cs = configs()
    if len(sys.argv) > 2:
        cs = cs[: int(sys.argv[2])]
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "error" not in d:
                done.add((d["site"], d["tree"]))
    todo = [c for c in cs if (c["site"], c["tree"]) not in done]
    print(f"configs {len(cs)} done {len(done)} todo {len(todo)}", flush=True)
    with Pool(int(sys.argv[1]), maxtasksperchild=4) as pool, open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(job, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(i + 1, r["site"], r["tree"], "ERR" if "error" in r else f"{r['sec']:.0f}s", flush=True)
    os._exit(0)
