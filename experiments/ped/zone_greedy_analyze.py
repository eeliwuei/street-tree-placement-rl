# -*- coding: utf-8 -*-
"""Analysis of zone_greedy.py (protocol in its docstring). Reads zone_greedy_out/, ped_out/ and ped_rules_out/;
writes zone_greedy_summary.json. City-cluster bootstrap: 10,000 draws, seed 0."""
import json, re
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
T1 = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]


def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)


rows, errors, short, check = [], [], [], Counter()
for f in sorted((HERE / "zone_greedy_out").glob("*.json")):
    d = json.loads(f.read_text())
    if "error" in d:
        errors.append(f.stem); continue
    v = json.loads((HERE / "ped_out" / f.name).read_text())["V0"]
    by = {}
    for m in json.loads((HERE / "ped_rules_out" / f.name).read_text())["designs"]:
        by.setdefault(m["rule"], []).append(m)
    g = HERE.parent / "rules" / "greedy_spacing_out" / f.name
    if g.exists():
        check["G reproduces greedy_spacing" if d["G"]["pos"] == json.loads(g.read_text())["positions"] else "G differs"] += 1
    check["base ok"] += d["base_matches_ped_eval"]
    check["Z feasible"] += d["Z"]["spacing_ok"] and d["Z"]["cand_ok"]
    check["Z gain not positive"] += d["Z"]["min_gain"] <= 0
    if d["Z"]["n"] < 10:
        short.append(f.stem); continue
    mean = {r: {k: float(np.mean([m[k] for m in by[r]])) for k in ("ped_cool", "exceed_55", "exceed_60")} for r in by}
    best = max((r for r in T1 if r in mean), key=lambda r: mean[r]["ped_cool"])
    single = max([v["greedy"]["ped_cool"], v["policy"]["ped_cool"]] + [m["ped_cool"] for ms in by.values() for m in ms])
    rows.append(dict(c=city(d["site"]), tree=d["tree"], Z=d["Z"], G=d["G"], ref=v["greedy"], pol=v["policy"], base=v["base"],
                     rule=mean[best], mean=mean, single=single, anyrule=max(m["ped_cool"] for r in T1 if r in by for m in by[r])))

cs = np.array([r["c"] for r in rows]); U = np.unique(cs)
draws = np.random.default_rng(0).integers(0, len(U), (10000, len(U)))


def boot(a, b=None, keep=None):
    """mean of a, or ratio of sums a/b, with its city-bootstrap interval"""
    k = np.ones(len(cs), bool) if keep is None else keep
    a = np.where(k, np.nan_to_num(np.asarray(a, float)), 0.0)
    b = k.astype(float) if b is None else np.where(k, np.nan_to_num(np.asarray(b, float)), 0.0)
    sa, sb = (np.array([x[cs == u].sum() for u in U]) for x in (a, b))
    q = sa[draws].sum(1) / sb[draws].sum(1)
    return [float(a.sum() / b.sum()), float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5)), int(k.sum())]


col = lambda f: np.array([f(r) for r in rows], float)
P = {k: col(lambda r: r[k]["ped_cool"]) for k in ("Z", "G", "ref", "pol", "rule")}
P["single"], P["anyrule"] = col(lambda r: r["single"]), col(lambda r: r["anyrule"])
nan = float("nan")
for k in T1 + ["shade_area", "hotspot"]:
    P[k] = col(lambda r: r["mean"].get(k, {}).get("ped_cool", nan))
out = {"n": len(rows), "errors": errors, "fewer_than_ten": short, "checks": dict(check), "zone_cooling_K": {}, "exceed": {}}
for k, v in P.items():
    ok = np.isfinite(v)
    out["zone_cooling_K"][k] = boot(v, keep=ok)
for k in ("rule", "building_side", "ref", "G", "single", "anyrule", "pol"):
    ok = np.isfinite(P[k])
    out[f"Z_vs_{k}"] = {"diff_K": boot(P["Z"] - P[k], keep=ok), "ratio_of_means": boot(P["Z"], P[k], ok),
                        "win": float(np.mean(P["Z"][ok] > P[k][ok]))}
ok = np.isfinite(P["building_side"])
out["building_side_vs_ref"] = {"diff_K": boot(P["building_side"] - P["ref"], keep=ok), "ratio_of_means": boot(P["building_side"], P["ref"], ok)}
for t in ("small", "large"):
    k = np.array([r["tree"] == t for r in rows])
    out[f"Z_vs_rule_{t}"] = {"diff_K": boot(P["Z"] - P["rule"], keep=k), "ratio_of_means": boot(P["Z"], P["rule"], k)}
A = {k: col(lambda r: r[k]["cool_A"]) for k in ("Z", "G", "ref")}
out["block_mean"] = {k: boot(A[k]) for k in A}
out["block_mean"]["Z_over_G_ratio_of_means"], out["block_mean"]["Z_over_ref_ratio_of_means"] = boot(A["Z"], A["G"]), boot(A["Z"], A["ref"])
out["trunks_in_zone_share"] = {k: float(np.mean([r[k]["trunks_in_P"] / 10 for r in rows])) for k in ("Z", "G")}
for th in (55, 60):
    e = f"exceed_{th}"; b = col(lambda r: r["base"][e]); k = b > 0
    out["exceed"][e] = {"Z": boot(b - col(lambda r: r["Z"][e]), keep=k), "ref": boot(b - col(lambda r: r["ref"][e]), keep=k),
                        "rule": boot(b - col(lambda r: r["rule"][e]), keep=k)}
    for q in T1 + ["shade_area", "hotspot"]:
        x = col(lambda r: r["mean"].get(q, {}).get(e, nan)); kk = k & np.isfinite(x)
        out["exceed"][e][q] = boot(b - x, keep=kk)
lo, hi = out["Z_vs_rule"]["diff_K"][1:3]
out["reading"] = "zone greedy beats the best zone rule" if lo > 0 else "best zone rule beats zone greedy" if hi < 0 else "no clear difference"
(HERE / "zone_greedy_summary.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    for k, v in out.items(): print(k, json.dumps(v))
