# -*- coding: utf-8 -*-
"""City-cluster bootstrap 95 % CI for E1/E3. Reads only e12_results.jsonl and e3_out/*.json. Writes cluster_ci.json."""
import json, re, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
E = ROOT / "experiments/e123"
split = json.loads((ROOT / "experiments/exit/split_v1.json").read_text())
unseen = {tuple(k) for k in split["unseen"]}
def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)
rng = np.random.default_rng(0)
def cboot(vals, cities, n=10000):
    vals = np.asarray(vals, float); cs = np.asarray(cities); U = np.unique(cs)
    idx = {u: np.where(cs == u)[0] for u in U}
    bs = np.empty(n)
    for b in range(n):
        pick = rng.choice(U, len(U))
        ii = np.concatenate([idx[u] for u in pick]); bs[b] = vals[ii].mean()
    return [float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(U), len(vals)]
out = {"E1": {}, "E3": {}}
rows = [json.loads(l) for l in open(E / "e12_results.jsonl")]
for var in rows[0]["var"]:
    r = [(x["site"], x["tree"], x["var"][var]["policy"]["cool_A"] / x["var"][var]["greedy"]["cool_A"]) for x in rows if var in x["var"] and "policy" in x["var"][var]]
    out["E1"][var] = {"all": cboot([v for _, _, v in r], [city(s) for s, _, _ in r]),
                      "unseen": cboot([v for s, t, v in r if (s, t) in unseen], [city(s) for s, t, v in r if (s, t) in unseen]),
                      "small": cboot([v for s, t, v in r if t == "small"], [city(s) for s, t, v in r if t == "small"]),
                      "large": cboot([v for s, t, v in r if t == "large"], [city(s) for s, t, v in r if t == "large"])}
# paired ISO - V0
d = [(x["site"], x["var"]["ISO"]["policy"]["cool_A"] / x["var"]["ISO"]["greedy"]["cool_A"] - x["var"]["V0"]["policy"]["cool_A"] / x["var"]["V0"]["greedy"]["cool_A"]) for x in rows if "ISO" in x["var"]]
out["E1"]["ISO_minus_V0"] = cboot([v for _, v in d], [city(s) for s, _ in d])
e3 = [json.loads(open(f).read()) for f in sorted(glob.glob(str(E / "e3_out/*.json")))]
e3 = [e for e in e3 if e.get("done")]
for m, getv in {"policy": lambda e: e["policy"]["A"], "PG": lambda e: e["PG"]["A"], "HC_ref": lambda e: e["HC_ref"]["A"],
                "HC_policy": lambda e: e["HC_policy"]["A"], "HC_PG": lambda e: e["HC_PG"]["A"]}.items():
    out["E3"][m] = cboot([getv(e) / e["greedy_A_ref"] for e in e3], [city(e["site"]) for e in e3])
best = [max(e[k]["A"] for k in ("policy", "PG", "HC_ref", "HC_policy", "HC_PG")) for e in e3]
share = [(e["policy"]["A"] - e["greedy_A_ref"]) / (b - e["greedy_A_ref"]) for e, b in zip(e3, best) if b > e["greedy_A_ref"]]
out["E3"]["share_median"] = float(np.median(share)); out["E3"]["n"] = len(e3)
(ROOT / "experiments/rules/cluster_ci.json").write_text(json.dumps(out, indent=1))
for k, v in out["E1"].items(): print("E1", k, v if k == "ISO_minus_V0" else v["all"], "unseen", v.get("unseen") if isinstance(v, dict) else "")
for k, v in out["E3"].items(): print("E3", k, v)
