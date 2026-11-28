# -*- coding: utf-8 -*-
"""Additional statistics: city-cluster CI for held-out blocks within training cities; policy ratio by Köppen group
(city-cluster CI); F3 Spearman correlations (BH-FDR) and multiple regression. Read-only."""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
E = ROOT / "experiments/e123"
H = ROOT / "experiments/rules"
split = json.loads((ROOT / "experiments/exit/split_v1.json").read_text())
unseen = {tuple(k) for k in split["unseen"]}
cid = json.loads((H / "cities_index.json").read_text())
KOP = {"gothenburg": "Cfb", "bilbao": "Cfb", "athens": "Csa", "amsterdam": "Cfb", "marseille": "Csa", "phoenix": "BWh"}  # 6 LiDAR/demo cities: assigned (Beck et al. 2023 classes)
for d in cid["sites"]: KOP.setdefault(d["city"], d["koppen"])
def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)
kop = lambda s: KOP[city(s).replace("g3_", "")]
rng = np.random.default_rng(0)
def cboot(vals, cities, n=10000):
    vals = np.asarray(vals, float); cs = np.asarray(cities); U = np.unique(cs); idx = {u: np.where(cs == u)[0] for u in U}
    bs = [vals[np.concatenate([idx[u] for u in rng.choice(U, len(U))])].mean() for _ in range(n)]
    return [round(float(vals.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), int(len(U)), int(len(vals))]
rows = [json.loads(l) for l in open(E / "e12_results.jsonl")]
R = [(x["site"], x["tree"], x["var"]["V0"]["policy"]["cool_A"] / x["var"]["V0"]["greedy"]["cool_A"],
      x["var"]["ISO"]["policy"]["cool_A"] / x["var"]["ISO"]["greedy"]["cool_A"]) for x in rows]
out = {}
seen = [r for r in R if (r[0], r[1]) not in unseen]
out["seen_V0"] = cboot([r[2] for r in seen], [city(r[0]) for r in seen])
for g in "ABCD":
    rr = [r for r in R if kop(r[0])[0] == g]
    out[f"koppen_{g}_V0"] = cboot([r[2] for r in rr], [city(r[0]) for r in rr])
    out[f"koppen_{g}_ISO"] = cboot([r[3] for r in rr], [city(r[0]) for r in rr])
    for t in ("small", "large"):
        r2 = [r for r in rr if r[1] == t]
        out[f"koppen_{g}_{t}_V0"] = cboot([r[2] for r in r2], [city(r[0]) for r in r2])
# F3
F = [json.loads(l) for l in open(E / "f3_features.jsonl")]
feats = ["n_cand_cells", "base_tmrt", "mean_bld_height", "canopy_frac_A", "bld_frac_near_A", "packing", "cand_components", "area_A_m2"]
out["spearman"] = {}
for t in ("small", "large"):
    ff = [f for f in F if f["tree"] == t]
    y = np.array([f["ratio_V0"] for f in ff])
    res = []
    for k in feats:
        x = np.array([f.get(k, np.nan) for f in ff], float); m = np.isfinite(x)
        rho, p = spearmanr(x[m], y[m]); res.append((k, float(rho), float(p)))
    # BH
    ps = np.array([p for _, _, p in res]); order = np.argsort(ps); q = np.empty(len(ps)); prev = 1.0
    for i in range(len(ps) - 1, -1, -1):
        j = order[i]; prev = min(prev, ps[j] * len(ps) / (i + 1)); q[j] = prev
    out["spearman"][t] = {k: [round(r, 3), float(f"{p:.2g}"), float(f"{qq:.2g}")] for (k, r, p), qq in zip(res, q)}
    # multiple regression (predictors scaled by the training-set SD)
    T = [json.loads(l) for l in open(E / "f3_train_features.jsonl")]
    T = [f for f in T if f["tree"] == t]
    use = ["base_tmrt", "n_cand_cells", "mean_bld_height", "canopy_frac_A"]
    sd = {k: np.nanstd([f[k] for f in T]) for k in use}
    X = np.array([[f[k] / sd[k] for k in use] for f in ff]); X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, (y - 1) * 100, rcond=None)
    pred = X @ beta; r2 = 1 - ((y - 1) * 100 - pred).var() / ((y - 1) * 100).var()
    out[f"ols_{t}"] = {"coef_points_per_trainSD": {k: round(float(b), 2) for k, b in zip(use, beta[1:])}, "R2": round(float(r2), 3), "n": len(ff)}
(H / "extra_stats.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
