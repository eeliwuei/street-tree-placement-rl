"""F7 analysis: out-of-shadow cooling at sunlit stops (tests P1-P3 as fixed in p3_insitu_spill.py).

    ${TREE_RL_PY_SOLWEIG:-python3} -I scripts/p3/p3_insitu_spill_fit.py
Reads results/p3/insitu/stops_flux.csv, writes results/p3/insitu/spill_fit.json and prints a table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import P3R  # noqa: E402

NB = 2000


def design(S, xcols, fe):
    X = [S[c].values.astype(float) for c in xcols]
    for f in fe:
        lv = sorted(set(map(str, S[f].tolist())))
        X += [np.array([str(q) == v for q in S[f].tolist()], float) for v in lv[1:]]
    X.append(np.ones(len(S)))
    return np.column_stack(X)


def fit(S, y, xcols, fe=("school",)):
    """OLS; SE by cluster bootstrap over transects. Returns coefficient, SE, 95 % percentile interval per x."""
    S = S.dropna(subset=[y] + list(xcols)).copy()
    X = design(S, xcols, fe)
    b = np.linalg.lstsq(X, S[y].values.astype(float), rcond=None)[0]
    cl = np.array([f"{a}_{b}" for a, b in zip(S.school.tolist(), S.transect.tolist())])   # stops without a transect number share one cluster per school
    ids = np.unique(cl)
    rng = np.random.default_rng(42)
    idx = {c: np.nonzero(cl == c)[0] for c in ids}
    bs = []
    for _ in range(NB):
        pick = np.concatenate([idx[c] for c in rng.choice(ids, len(ids))])
        Sb = S.iloc[pick]
        try:
            bs.append(np.linalg.lstsq(_aligned(Sb, S, xcols, fe), Sb[y].values.astype(float),
                                      rcond=None)[0][:len(xcols)])
        except Exception:
            continue
    bs = np.array(bs)
    return {c: dict(b=float(b[k]), se=float(bs[:, k].std()), lo=float(np.percentile(bs[:, k], 2.5)),
                    hi=float(np.percentile(bs[:, k], 97.5)), sd_x=float(S[c].std()))
            for k, c in enumerate(xcols)} | {"n": int(len(S)), "clusters": int(len(ids))}


def _aligned(Sb, S, xcols, fe):
    """Design matrix of a bootstrap sample with the fixed-effect levels of the full sample."""
    X = [Sb[c].values.astype(float) for c in xcols]
    for f in fe:
        lv = sorted(set(map(str, S[f].tolist())))
        X += [np.array([str(q) == v for q in Sb[f].tolist()], float) for v in lv[1:]]
    X.append(np.ones(len(Sb)))
    return np.column_stack(X)


def main():
    S = pd.read_csv(P3R / "insitu" / "stops_flux.csv")
    S["alb_obs"] = S.kup_obs / S.kdn_obs
    for n in ("tmrt", "kup", "lup", "kdown", "ldown"):
        S[f"d_{n}"] = S[f"{n}_t"] - S[f"{n}_n"]                 # simulated effect of the trees at the stop
    S["r_tmrt"] = S.obs - S.tmrt_n                              # observed minus simulated-without-trees
    S["r_kup"] = S.kup_obs - S.kup_n
    S["r_lup"] = S.lup_obs - S.lup_n
    S["r_kdn"] = S.kdn_obs - S.kdown_n
    S["r_ldn"] = S.ldn_obs - S.ldown_n
    S["tsh_2_10"] = (S.tsh_2_5 * (25 - 4) + S.tsh_5_10 * (100 - 25)) / (100 - 4)
    sun = S[(S.src == "sun") & (S.authors_shade == "unshaded") & (S.sun_el > 20)].copy()
    res = {"n_all": int(len(S)), "n_sun": int(len(sun)),
           "sim_tree_effect_at_sun_stops": {n: dict(mean=float(sun[f"d_{n}"].mean()), sd=float(sun[f"d_{n}"].std()),
                                                    min=float(sun[f"d_{n}"].min()), max=float(sun[f"d_{n}"].max()))
                                            for n in ("tmrt", "kup", "lup", "kdown", "ldown")},
           "shade_near_sun_stops": {c: dict(mean=float(sun[c].mean()), sd=float(sun[c].std()), max=float(sun[c].max()))
                                    for c in ("tsh_fp", "tsh_0_2", "tsh_2_10", "tsh_10_20", "dist_tsh")}}
    res["P1_tmrt"] = fit(sun, "r_tmrt", ["d_tmrt"])
    res["P1_tmrt_surfaceFE"] = fit(sun, "r_tmrt", ["d_tmrt"], fe=("school", "surface"))
    res["P2_kup"] = fit(sun, "r_kup", ["d_kup"])
    res["P2_lup"] = fit(sun, "r_lup", ["d_lup"])
    res["P2_kup_surfaceFE"] = fit(sun, "r_kup", ["d_kup"], fe=("school", "surface"))
    res["P2_lup_surfaceFE"] = fit(sun, "r_lup", ["d_lup"], fe=("school", "surface"))
    for y in ("alb_obs", "lup_obs", "obs", "kside_obs", "lside_obs", "kdn_obs"):
        res[f"P3_{y}"] = fit(sun, y, ["tsh_fp", "tsh_2_10", "sun_el"], fe=("school", "surface"))
    res["NC_kdn"] = fit(sun, "r_kdn", ["d_kup"])
    # Post hoc (added after seeing P1, 2026-11-20): 29 of the 146 stops are sunlit by the stop-time shadow test but
    # tree-shaded in the 30-min SOLWEIG steps around them (simulated direct shortwave drops by > 20 W/m2), so their
    # d_tmrt is a shadow-timing mismatch, not out-of-shadow cooling. "clean" keeps stops the simulation also has in sun.
    clean = sun[sun.d_kdown > -20].copy()
    res["n_clean"] = int(len(clean))
    res["clean_sim_tree_effect"] = {n: dict(mean=float(clean[f"d_{n}"].mean()), sd=float(clean[f"d_{n}"].std()))
                                    for n in ("tmrt", "kup", "lup", "kdown", "ldown")}
    res["clean_bias_rmse"] = {lab: dict(bias=float((clean[f"tmrt_{t}"] - clean.obs).mean()),
                                        rmse=float(np.sqrt(((clean[f"tmrt_{t}"] - clean.obs) ** 2).mean())))
                              for t, lab in (("t", "with_trees"), ("n", "without_trees"))}
    res["C1_tmrt"] = fit(clean, "r_tmrt", ["d_tmrt"])
    res["C1_tmrt_surfaceFE"] = fit(clean, "r_tmrt", ["d_tmrt"], fe=("school", "surface"))
    res["C2_kup_surfaceFE"] = fit(clean, "r_kup", ["d_kup"], fe=("school", "surface"))
    res["C2_lup_surfaceFE"] = fit(clean, "r_lup", ["d_lup"], fe=("school", "surface"))
    (P3R / "insitu" / "spill_fit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["sim_tree_effect_at_sun_stops"], indent=0))
    print(json.dumps(res["shade_near_sun_stops"], indent=0))
    for k, v in res.items():
        if not isinstance(v, dict) or "n" not in v:
            continue
        for c, r in v.items():
            if isinstance(r, dict):
                print(f"{k:24s} {c:10s} b={r['b']:+9.3f} se={r['se']:8.3f} [{r['lo']:+9.3f},{r['hi']:+9.3f}] "
                      f"sd_x={r['sd_x']:.3f} n={v['n']} cl={v['clusters']}")


if __name__ == "__main__":
    main()
