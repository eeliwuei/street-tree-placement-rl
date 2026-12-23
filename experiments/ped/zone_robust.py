# -*- coding: utf-8 -*-
"""Do the zone results survive other model settings and other zone widths?

Protocol, fixed 2026-12-23 before any run of this script and after all earlier zone results were known:
  Designs   fixed, taken from the earlier runs and not optimized again: zone greedy Z (zone_greedy_out), the reference
            greedy, the policy, and the six tier-1 rules.
  Settings  V0 main settings, all valid seeds of every rule (repeats ped_rules.py and must reproduce it);
            T30 canopy transmissivity 0.30 and ISO isotropic sky, first valid seed of every rule.
  Zones     P 2-6 m from buildings (as before); B04 up to 4 m; B210 2-10 m; B010 up to 10 m; A the whole block. All on
            the ground cells of A without water, distance to buildings of at least 2 m height as in ped_eval.ped_mask.
  Main measure   for each of (T30, P), (ISO, P), (V0, B04), (V0, B210), (V0, B010): zone cooling of Z minus that of the
            best tier-1 rule, the rule chosen per condition by its cooling in the same zone and setting (V0: seed mean;
            T30, ISO: the single seed). Difference in K and ratio of the two mean coolings; 95 % city-cluster bootstrap,
            10,000 draws, seed 0.
  Reading   the claim "greedy aimed at the zone beats the simple rules" holds for a setting or zone if the interval of
            the difference lies above 0. It is reported for every case, whatever the outcome.
  Also reported in every case: Z and the reference greedy against the building-side rule; by tree size; block mean of the
            reference greedy against the best block-mean rule and of Z against the reference greedy.
  Conditions: the 332 held-out conditions.

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python zone_robust.py --part k --parts N
Writes zone_robust_out/<site>__<tree>.json and, for scoring other zones later without SOLWEIG, the window-mean Tmrt
reduction of every design in zone_robust_maps/<site>__<tree>.npz (int16, 0.001 K; not in the repository).
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402
from ped_rules import valid_designs  # noqa: E402

OUT, MAPS = HERE / "zone_robust_out", HERE / "zone_robust_maps"
SETTINGS = {"V0": {}, "T30": {"trans": 0.30}, "ISO": {"aniso": False}}


def zones(p):
    dist = ndimage.distance_transform_edt(p.ground_full) * float(p.pix)
    ok = p.area_A & p.ground_full
    if p.water_full is not None:
        ok = ok & ~p.water_full
    return {"P": E.ped_mask(p), "B04": ok & (dist <= 4), "B210": ok & (dist >= 2) & (dist <= 10), "B010": ok & (dist <= 10),
            "A": p.area_A}


def job(c):
    assert os.environ.get("MS_TREE_GROUND") == "0", "set MS_TREE_GROUND=0 (corrected kernel)"
    t0 = time.time()
    s, t = c["site"], c["tree"]
    p = E.L.load_problem(s, t)
    Zs = zones(p)
    zg = json.loads((HERE / "zone_greedy_out" / f"{s}__{t}.json").read_text())["Z"]
    old = {(m["rule"], m["seed"]): m["ped_cool"] for m in json.loads((HERE / "ped_rules_out" / f"{s}__{t}.json").read_text())["designs"]}
    rules = [d for d in valid_designs(s, t) if d["rule"] in E.T1]
    first = {}
    for d in rules:
        first.setdefault(d["rule"], d)
    out = {"site": s, "tree": t, "n": {k: int(m.sum()) for k, m in Zs.items()}, "scores": {}}
    maps, dev = {}, 0.0
    for name, var in SETTINGS.items():
        base = E.L.fields(p, None, var)["tmrt"]
        todo = [("Z", -1, zg["pos"]), ("greedy", -1, c["greedy"]), ("policy", -1, c["policy"])]
        todo += [(d["rule"], d["seed"], d["pos"]) for d in (rules if name == "V0" else first.values())]
        rows = []
        for rule, seed, pos in todo:
            d = base - E.L.fields(p, pos, var)["tmrt"]
            r = {"design": rule, "seed": seed, **{k: float(d[m].mean()) if m.any() else None for k, m in Zs.items()}}
            rows.append(r)
            maps[f"{name}__{rule}__{seed}"] = np.round(np.nan_to_num(np.where(p.area_A, d, 0)) * 1000).clip(-32000, 32000).astype(np.int16)
            if name == "V0":
                ref = zg["ped_cool"] if rule == "Z" else old.get((rule, seed))
                if ref is not None:
                    dev = max(dev, abs(ref - r["P"]))
        out["scores"][name] = rows
    out["max_dev"] = dev
    out["sec"] = time.time() - t0
    np.savez_compressed(MAPS / f"{s}__{t}.npz", **maps)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only", nargs=2)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True); MAPS.mkdir(exist_ok=True)
    cs = E.e12.configs()
    assert len(cs) == 332, len(cs)
    if a.only:
        cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    for k, c in enumerate(cs):
        f = OUT / f"{c['site']}__{c['tree']}.json"
        if (not a.only and k % a.parts != a.part) or f.exists():
            continue
        try:
            r = job(c)
        except Exception:
            r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
        f.write_text(json.dumps(r))
        print(c["site"], c["tree"], r.get("sec", "ERR"), flush=True)
