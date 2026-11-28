# -*- coding: utf-8 -*-
"""Summary of the physics transfer test (definitions of VALIDATION.md section 3), per variant over the 12 sites:
  keep = on the LiDAR version, cooling of the greedy design optimised on the global version / cooling of the greedy
         design optimised on the LiDAR version (= 1 - regret)
  Spearman = rank correlation of the scores of 21 designs (global greedy + 20 random) on the two versions
  trees on LiDAR non-ground = share of the 10 trunk cells of the global design that are building or existing canopy
         on the LiDAR version
  base Tmrt difference = global version - LiDAR version (common ground, mean 9-16 h)
    python -I globalgen/canopy_fix/summarize_phys.py best ens2 mask2 mask8 mask8f   -> results/physics_<variants>.md / .json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

PH = C.HERE / "validation" / "physics"


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def one(f):
    r = json.loads(f.read_text(encoding="utf-8"))
    D = {d["design"]: d for d in r["designs"]}
    gg, gl = D["greedy_global"], D["greedy_lidar"]
    keep = gg["cool_A_lidar"] / gl["cool_A_lidar"]
    des = [d for d in r["designs"] if d["design"] not in ("greedy_lidar", "greedy_lidar_masked")]
    mask_keep = D["greedy_lidar_masked"]["cool_A_lidar"] / gl["cool_A_lidar"] if "greedy_lidar_masked" in D else None
    rho = spearman(np.array([d["cool_A_global"] for d in des]), np.array([d["cool_A_lidar"] for d in des]))
    rnd = [d for d in des if d["design"].startswith("random")]
    best_g = max(rnd, key=lambda d: d["cool_A_global"])
    return dict(site=r["site"], keep=keep, regret=1 - keep, rho=rho,
                cool_g_on_g=gg["cool_A_global"], cool_l_on_l=gl["cool_A_lidar"], cool_g_on_l=gg["cool_A_lidar"],
                ratio_own=gg["cool_A_global"] / gl["cool_A_lidar"],
                trees_bad=float(np.mean([d["trees_on_lidar_nonground"] / 10 for d in des])),
                trees_bad_greedy=gg["trees_on_lidar_nonground"] / 10,
                keep_random_mean=float(np.mean([d["cool_A_lidar"] for d in rnd]) / gl["cool_A_lidar"]),
                keep_best_of_random=best_g["cool_A_lidar"] / gl["cool_A_lidar"],
                dT_base=r["base"]["diff_common_mean"], dT_mae=r["base"]["diff_common_mae"],
                cand_iou=r["base"]["cand_iou"], mask_keep=mask_keep)


def main():
    variants = sys.argv[1:]
    out = {}
    for v in variants:
        out[v] = [one(f) for f in sorted((PH / v).glob("*.json"))]
    L = []
    sites = sorted({r["site"] for v in out for r in out[v]})
    L.append("| site | " + " | ".join(f"{v}: keep / rho / trees on LiDAR non-ground / base dTmrt" for v in variants) + " |")
    L.append("|---|" + "---|" * len(variants))
    for s in sites:
        cells = []
        for v in variants:
            r = next((x for x in out[v] if x["site"] == s), None)
            cells.append("-" if r is None else f"{r['keep']:.3f} / {r['rho']:.2f} / {r['trees_bad_greedy']:.1f} / {r['dT_base']:+.2f}")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("| variant | n | keep mean | keep median | keep min | sites keep < 0.8 | rho mean | rho min | trees on LiDAR non-ground (all designs) | base dTmrt mean / MAE (K) | cool ratio G/L own greedy | greedy trees on LiDAR non-ground | mask cost: LiDAR optimum inside mask / unrestricted |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    summ = {}
    for v in variants:
        R = out[v]
        if not R:
            continue
        k = np.array([r["keep"] for r in R])
        summ[v] = dict(n=len(R), keep_mean=float(k.mean()), keep_median=float(np.median(k)), keep_min=float(k.min()),
                       n_bad=int((k < 0.8).sum()), rho_mean=float(np.mean([r["rho"] for r in R])),
                       rho_min=float(np.min([r["rho"] for r in R])),
                       trees_bad=float(np.mean([r["trees_bad"] for r in R])),
                       dT=float(np.mean([r["dT_base"] for r in R])), dT_mae=float(np.mean([r["dT_mae"] for r in R])),
                       ratio_own=float(np.mean([r["ratio_own"] for r in R])),
                       trees_bad_greedy=float(np.mean([r["trees_bad_greedy"] for r in R])),
                       mask_keep=(float(np.mean([r["mask_keep"] for r in R])) if R[0]["mask_keep"] is not None else None))
        s = summ[v]
        L.append(f"| {v} | {s['n']} | {s['keep_mean']:.3f} | {s['keep_median']:.3f} | {s['keep_min']:.3f} | {s['n_bad']} | "
                 f"{s['rho_mean']:.2f} | {s['rho_min']:.2f} | {s['trees_bad']:.3f} | {s['dT']:+.2f} / {s['dT_mae']:.2f} | "
                 f"{s['ratio_own']:.2f} | {s['trees_bad_greedy']:.3f} | "
                 f"{'-' if s['mask_keep'] is None else '%.3f' % s['mask_keep']} |")
    C.OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(variants)
    (C.OUT / f"physics_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (C.OUT / f"physics_{tag}.json").write_text(json.dumps(dict(sites=out, summary=summ), indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
