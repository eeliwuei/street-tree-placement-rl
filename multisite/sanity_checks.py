# -*- coding: utf-8 -*-
"""Per-site sanity checks -> multisite/runs/sanity_<site>.json and multisite/figs/<site>.png.

    python multisite/sanity_checks.py --site athens      (solweig environment, $TREE_RL_PY_SOLWEIG)
Checks: base run, candidate counts (small / large tree), base mean Tmrt on both evaluation areas,
truncated-day rerun == full-day rerun, and a one-tree test: the argmax of the cheap objective against
5 random candidate positions (seed 42), all scored with the full SOLWEIG rerun.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from site_problem import SITES, SiteProblem, greedy
from tree_rl_paths import data_path  # on sys.path via site_problem

HERE = Path(__file__).resolve().parent
OUT = data_path("multisite")
ap = argparse.ArgumentParser()
ap.add_argument("--site", required=True, choices=list(SITES))
a = ap.parse_args()

p = SiteProblem(a.site, "small")
out = {"small": p.site_info()}
pl = SiteProblem(a.site, "large")
il = pl.site_info()
out["large"] = {k: il[k] for k in ("n_candidates", "area_A_cells", "area_B_cells", "base_tmrt_window_mean_A",
                                   "base_tmrt_window_mean_B", "tmrt_shade", "kernel_shape", "bd_b")}

# one tree: cheap argmax vs random candidates, full rerun
g = greedy(p, 1)
best = p.to_full(g["ys"], g["xs"])
full = p.check(best, full_day=True)
trunc = p.check(best)
out["truncated_equals_full_day"] = bool(full["cool_A"] == trunc["cool_A"] and full["cool_B"] == trunc["cool_B"])
rng = np.random.default_rng(42)
rand = []
for k in rng.choice(len(p.cand_list), 5, replace=False):
    pos = [tuple(int(v) for v in p.cand_list[k])]
    r = p.check(pos)
    rand.append({"pos": pos[0], **r})
out["one_tree"] = {"cheap_argmax": {"pos": best[0], **trunc}, "random": rand,
                   "argmax_beats_all_random_A": bool(all(trunc["cool_A"] > r["cool_A"] for r in rand)),
                   "argmax_beats_all_random_B": bool(all(trunc["cool_B"] > r["cool_B"] for r in rand))}
(OUT / "runs").mkdir(parents=True, exist_ok=True)
(OUT / "runs" / f"sanity_{a.site}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")

# figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

cls = np.zeros(p.dsm.shape, dtype=int)                 # 0 other ground
cls[p.area_B] = 1                                      # evaluation area B
cls[p.candidate_mask] = 2                              # candidate cells (small tree)
if p.water_full is not None:
    cls[p.water_full] = 3
cls[p.cdsm > 0] = 4                                    # existing canopy
cls[~p.ground_full] = 5                                # buildings
cols = ["#f2f2f2", "#fde9a9", "#f4b942", "#6baed6", "#31a354", "#4d4d4d"]
labs = ["other ground", "area B (plantable zone)", "candidate cells", "water", "existing canopy", "building (DSM-DEM >= 2 m)"]
fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=130)
ax.imshow(cls, cmap=ListedColormap(cols), vmin=-0.5, vmax=5.5, interpolation="nearest")
ax.plot(best[0][1], best[0][0], marker="*", color="red", ms=12, ls="none")
ax.set_title(f"{a.site}: {p.rows_full} x {p.cols_full} m, {int(p.candidate_mask.sum())} candidates (small tree)\n"
             f"red star = argmax of the cheap objective for one tree", fontsize=9)
ax.set_xticks([]); ax.set_yticks([])
ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, labs)], loc="center left",
          bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
fig.tight_layout()
(OUT / "figs").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figs" / f"{a.site}.png", bbox_inches="tight")
o = out["one_tree"]
print(a.site, "cand small/large", out["small"]["n_candidates"], out["large"]["n_candidates"],
      "| trunc==full", out["truncated_equals_full_day"],
      "| argmax A %.4f B %.4f" % (trunc["cool_A"], trunc["cool_B"]),
      "| random A", [round(r["cool_A"], 4) for r in rand], "B", [round(r["cool_B"], 4) for r in rand])
