# -*- coding: utf-8 -*-
"""Two post hoc rescoring jobs, run on 25 Dec 2026 after the second plantable-ground run. No design is changed.

day2: plantable.py and plantable2.py took the hourly rows of the second day by the row numbers of the main day. An
      EPW day that opens a month whose previous month comes from another year has no 00:00 row, so in 40 of the 332
      conditions the second day was scored one hour earlier or later than the main day. Here the rows are found by hour.
late: whole-block greedy and the best of the six tier-1 rules (seed mean, main settings) on plantable ground, both
      over 09:00-18:00, first valid seed of the rule.

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python plantable_fix_day2.py --job day2|late
    [--only SITE TREE]    output: plantable_fix_out/<job>__<site>__<tree>.json
"""
import argparse, json, os, time, traceback
import numpy as np
import plantable as PL
E = PL.E
OUT = PL.HERE / "plantable_fix_out"
SIX = PL.SIX


def hour_rows(p):
    h = [w.datetime.hour for w in p.weather()]
    return range(h.index(9), h.index(16))


def read(d, k, s, t): return json.loads((PL.HERE / d / f"{k}__{s}__{t}.json").read_text())


def day2(c, only=False):
    s, t = c["site"], c["tree"]; A, B, C = read("plantable_out", "A", s, t), read("plantable_out", "B", s, t), read("plantable2_out", "C", s, t)
    clock = lambda k: [x[11:] for x in B[k]]
    if "day2_hours" not in B or (clock("hours") == clock("day2_hours") and not only): return None
    p = E.L.load_problem(s, t); Z = {k: v for k, v in PL.zone_masks(s, p).items() if k in "APR"}
    rows = [d for d in A["designs"] if d["g"] == "M" and d["ok"]]
    D = {d["d"]: d["pos"] for d in rows if d["d"] in ("GM", "ZM", "SM")}                   # same list as plantable.stage_b
    for r in ["building_side", "sunny_row"] + PL.STREET + PL.FRONT:
        q = [d for d in rows if d["d"] == r]
        if q: D[r + "_M"] = q[0]["pos"]
    D["greedy"], D["policy"], D["BF"] = c["greedy"], c["policy"], PL.best_found(s, t, c)[1]
    for d in PL.valid(s, t): D.setdefault(d["rule"], d["pos"])
    X = {}
    for z in "RP":                                                                        # same list as plantable2 C4
        r, same = C.get("best_" + z, (None, True))
        if not same: X[r] = [d for d in C["designs"] if d["g"] == "M" and d["ok"] and d["d"] == r][0]["pos"]
    assert set(D) == set(B["scores"]["DAY2"]) and set(X) == set(C["off"].get("DAY2", {})), (set(D) ^ set(B["scores"]["DAY2"]), X.keys())
    p.day, p._weather_mem = B["day2"][0], None; p.r_range = hour_rows(p)
    hours = [str(p.weather()[j].datetime) for j in p.r_range]; assert [h[11:] for h in hours] == clock("hours")
    base = E.fields_steps(p, None, {})
    sc = lambda pos: {k: float((base["tmrt"] - E.fields_steps(p, pos, {})["tmrt"])[m].mean()) if m.any() else None for k, m in Z.items()}
    return {"site": s, "tree": t, "day2_hours": hours, "B": {k: sc(v) for k, v in D.items()}, "off": {k: sc(v) for k, v in X.items()}}


def late(c, only=False):
    s, t = c["site"], c["tree"]; C = read("plantable2_out", "C", s, t); J = {}
    for d in C["designs"]:
        if d["g"] == "M" and d["ok"]: J.setdefault(d["d"], []).append(d)
    if "GM" not in J: return {"site": s, "tree": t, "skip": True}
    r = max((k for k in SIX if k in J), key=lambda k: np.mean([d["A"] for d in J[k]]))
    p = E.L.load_problem(s, t); p.r_range = range(p.r_range[0], p.r_range[0] + 10); m = p.area_A
    base = E.fields_steps(p, None, {}); out = {"site": s, "tree": t, "rule": r}
    for n, d in (("GM", J["GM"][0]), ("rule", J[r][0])):
        x = (base["tmrt_steps"] - E.fields_steps(p, d["pos"], {})["tmrt_steps"])[:, m].mean(1)
        out[n] = {"steps": [float(v) for v in x], "A_stored": d["A"]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); ap.add_argument("--only", nargs=2); ap.add_argument("--start", type=int, default=0); a = ap.parse_args()
    assert os.environ.get("MS_TREE_GROUND") == "0"
    OUT.mkdir(exist_ok=True); cs = E.e12.configs(); assert len(cs) == 332
    if a.only: cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    for c in cs[a.start:] + cs[:a.start]:
        f = OUT / f"{a.job}__{c['site']}__{c['tree']}.json"
        try: os.close(os.open(f.with_suffix(".lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError: continue
        t0 = time.time()
        try: r = {"day2": day2, "late": late}[a.job](c, bool(a.only))
        except Exception: r = {"error": traceback.format_exc()[-1500:]}
        if r is None: continue
        r["sec"] = time.time() - t0; g = f.with_suffix(".err") if "error" in r else f
        g.with_suffix(".tmp").write_text(json.dumps(r)); g.with_suffix(".tmp").replace(g)
