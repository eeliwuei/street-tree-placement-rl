# -*- coding: utf-8 -*-
"""Tables for VALIDATION.md from validation/raster_metrics.csv, building_errors.csv and physics/*.json.

    python globalgen/summarize_validation.py
Writes validation/tables.md (markdown tables) and validation/summary.json (the numbers in the tables),
and validation/figs/*.png.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import data_path  # noqa: E402

VAL = HERE / "validation"


def fnum(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{d}f}"


def load_rows():
    with open(VAL / "raster_metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            if k in ("city", "site", "variant", "height_shares"):
                continue
            try:
                r[k] = float(v)
            except ValueError:
                r[k] = float("nan")
    return rows


def agg(rows, key, how="mean"):
    v = np.array([r[key] for r in rows], float)
    v = v[np.isfinite(v)]
    if not v.size:
        return float("nan")
    return float(np.median(v) if how == "median" else v.mean())


RASTER_COLS = [  # (column, label, digits)
    ("bld_frac_g", "bld frac G", 3), ("bld_frac_l", "bld frac L", 3), ("bld_iou", "bld IoU", 3),
    ("bldh_px_bias", "bld h bias (m)", 2), ("bldh_px_mae", "bld h MAE (m)", 2), ("bldh_px_r", "bld h r", 2),
    ("can_frac_g", "can frac G", 3), ("can_frac_l", "can frac L", 3), ("can_iou", "can IoU", 3),
    ("can_recall", "can recall", 3), ("can_precision", "can prec.", 3),
    ("canh_px_bias", "can h bias (m)", 2), ("canh_px_mae", "can h MAE (m)", 2),
    ("lowcan_frac_l", "low can frac L", 3), ("lowcan_frac_g", "low can frac G", 3),
    ("lowcan_recall_any", "low can recall", 3), ("lowcan_recall_low", "low can recall as low", 3),
    ("lowcanh_px_bias", "low can h bias", 2), ("lowcanh_px_mae", "low can h MAE", 2),
    ("tallcanh_px_bias", "tall can h bias", 2), ("tallcanh_px_mae", "tall can h MAE", 2), ("canh_px_r", "can h r", 2),
    ("can_on_lidar_building", "G canopy on L roofs", 3),
    ("dem_rmse_rel", "DEM RMSE rel (m)", 2), ("water_iou", "water IoU", 3),
    ("plant_frac_g", "plantable G", 3), ("plant_frac_l", "plantable L", 3), ("plant_iou", "plantable IoU", 3)]


def raster_tables(rows):
    out = {}
    lines = []
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    cities = list(dict.fromkeys(r["city"] for r in rows))
    # per city, default variant, all columns
    for vv in ("best", "default"):
        if not any(r["variant"] == vv for r in rows):
            continue
        lines += [f"### Raster agreement per city (variant `{vv}`, mean over the 10 sites of each city)", "",
                  "| city | " + " | ".join(c[1] for c in RASTER_COLS) + " |",
                  "|---|" + "---:|" * len(RASTER_COLS)]
        for city in cities + ["all"]:
            rr = [r for r in rows if r["variant"] == vv and (city == "all" or r["city"] == city)]
            vals = {c: agg(rr, c) for c, _, _ in RASTER_COLS}
            out[f"{vv}/{city}"] = vals
            lines.append(f"| {city} | " + " | ".join(fnum(vals[c], d) for c, _, d in RASTER_COLS) + " |")
        lines.append("")
    # variants, all cities pooled
    sel = [("bld_iou", 3), ("bldh_px_bias", 2), ("bldh_px_mae", 2), ("bldh_px_r", 2), ("can_frac_g", 3),
           ("can_iou", 3), ("canh_px_bias", 2), ("canh_px_mae", 2), ("lowcan_recall_any", 3),
           ("can_on_lidar_building", 3), ("dem_rmse_rel", 2), ("water_iou", 3), ("plant_iou", 3)]
    lab = dict((c, l) for c, l, _ in RASTER_COLS)
    for city in cities + ["all"]:
        lines += [f"### Variants, {city} ({'30' if city == 'all' else '10'} sites, mean)", "",
                  "| variant | " + " | ".join(lab[c] for c, _ in sel) + " |", "|---|" + "---:|" * len(sel)]
        for v in variants:
            rr = [r for r in rows if r["variant"] == v and (city == "all" or r["city"] == city)]
            vals = {c: agg(rr, c) for c, _ in sel}
            out[f"{v}/{city}"] = {**out.get(f"{v}/{city}", {}), **vals}
            lines.append(f"| {v} | " + " | ".join(fnum(vals[c], d) for c, d in sel) + " |")
        lines.append("")
    return lines, out


def building_tables():
    with open(VAL / "building_errors.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = ["### Per-building height error (Overture footprints with >= 20 px in a site and >= 10 LiDAR building px)", "",
             "Truth = median LiDAR nDSM over the footprint pixels that LiDAR marks as building (>= 2 m).", "",
             "| variant | city | source | n | bias (m) | MAE (m) | RMSE (m) | r | median abs rel. err |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    out = {}
    groups = defaultdict(list)
    for r in rows:
        if r["h_lidar"] in ("", "nan"):
            continue
        city = r["site"].split("_t")[0]
        g, l = float(r["h_global"]), float(r["h_lidar"])
        for c in (city, "all"):
            groups[(r["variant"], c, r["source"])].append((g, l))
            groups[(r["variant"], c, "ALL")].append((g, l))
    for (v, c, s), pts in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "all", kv[0][1], kv[0][2] != "ALL", kv[0][2])):
        a = np.array(pts)
        if len(a) < 10:
            continue
        d = a[:, 0] - a[:, 1]
        r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) if a[:, 0].std() > 0 else float("nan")
        rel = float(np.median(np.abs(d) / np.maximum(a[:, 1], 1.0)))
        st = dict(n=len(a), bias=float(d.mean()), mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())), r=r,
                  med_abs_rel=rel)
        out[f"{v}/{c}/{s}"] = st
        lines.append(f"| {v} | {c} | {s} | {st['n']} | {fnum(st['bias'])} | {fnum(st['mae'])} | {fnum(st['rmse'])} | "
                     f"{fnum(st['r'])} | {fnum(rel)} |")
    lines.append("")
    return lines, out


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def physics_tables():
    lines, out = [], {}
    pdir = VAL / "physics"
    if not pdir.exists():
        return lines, out
    for vdir in sorted(p for p in pdir.iterdir() if p.is_dir()):
        res = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(vdir.glob("*.json"))]
        if not res:
            continue
        lines += [f"### Physics, variant `{vdir.name}` ({len(res)} sites, SOLWEIG fix mode, small trees, 10 trees)", "",
                  "cool_A in K (window-mean Tmrt reduction over all ground, 9-16 h). G = global-product version, "
                  "L = LiDAR version (same tile, same EPW). rho = Spearman over the greedy-global design + random designs "
                  "drawn on G, scored on G vs on L. regret = 1 - cool_A_L(greedy on G) / cool_A_L(greedy on L).", "",
                  "| site | base Tmrt A G | base Tmrt A L | ΔTmrt common mean | ΔTmrt MAE | cand IoU | cool_A G (greedy G) | "
                  "cool_A L (greedy L) | cool_A L (greedy G) | regret | rho (n) | rho random only | trees of G designs on L non-ground |",
                  "|---|" + "---:|" * 12]
        agg_ = defaultdict(list)
        for r in res:
            b = r["base"]
            D = {d["design"]: d for d in r["designs"]}
            gG = D["greedy_global"]
            gL = D["greedy_lidar"]
            reg = 1 - gG["cool_A_lidar"] / gL["cool_A_lidar"] if gL["cool_A_lidar"] > 0 else float("nan")
            ds = [d for d in r["designs"] if d["design"] != "greedy_lidar"]
            rnd = [d for d in ds if d["design"].startswith("random")]
            rho = spearman([d["cool_A_global"] for d in ds], [d["cool_A_lidar"] for d in ds]) if len(ds) > 3 else float("nan")
            rho_r = spearman([d["cool_A_global"] for d in rnd], [d["cool_A_lidar"] for d in rnd]) if len(rnd) > 3 else float("nan")
            bad = sum(d["trees_on_lidar_nonground"] for d in ds) / max(10 * len(ds), 1)
            # best-of-random picked on G, evaluated on L, vs the best random on L
            if rnd:
                pick = max(rnd, key=lambda d: d["cool_A_global"])
                best = max(d["cool_A_lidar"] for d in rnd)
                regret_rand = 1 - pick["cool_A_lidar"] / best if best > 0 else float("nan")
            else:
                regret_rand = float("nan")
            beats_all_random = bool(rnd and gG["cool_A_lidar"] > max(d["cool_A_lidar"] for d in rnd))
            # context: regret of a typical random feasible design (mean of the random designs on L)
            regret_rnd_mean = 1 - float(np.mean([d["cool_A_lidar"] for d in rnd])) / gL["cool_A_lidar"] if rnd and gL["cool_A_lidar"] > 0 else float("nan")
            row = dict(base_G=b["tmrt_A_global"], base_L=b["tmrt_A_lidar"], dT_mean=b["diff_common_mean"],
                       dT_mae=b["diff_common_mae"], cand_iou=b["cand_iou"], coolG=gG["cool_A_global"],
                       coolL=gL["cool_A_lidar"], coolL_gG=gG["cool_A_lidar"], regret=reg, rho=rho, rho_random=rho_r,
                       n=len(ds), bad=bad, regret_random_pick=regret_rand, regret_random_mean=regret_rnd_mean, beats_all_random=float(beats_all_random), cool_ratio=gG["cool_A_global"] / gL["cool_A_lidar"])
            out[f"{vdir.name}/{r['site']}"] = row
            city = r["site"].split("_t")[0]
            for c in (city, "all"):
                agg_[c].append(row)
            lines.append(f"| {r['site']} | {fnum(row['base_G'])} | {fnum(row['base_L'])} | {fnum(row['dT_mean'])} | "
                         f"{fnum(row['dT_mae'])} | {fnum(row['cand_iou'], 3)} | {fnum(row['coolG'], 4)} | "
                         f"{fnum(row['coolL'], 4)} | {fnum(row['coolL_gG'], 4)} | {fnum(row['regret'], 3)} | "
                         f"{fnum(row['rho'], 2)} ({row['n']}) | {fnum(row['rho_random'], 2)} | {fnum(row['bad'], 3)} |")
        lines.append("")
        lines += ["| group | sites | mean ΔTmrt | mean ΔTmrt MAE | mean cand IoU | mean cool_A G/L ratio (greedy) | "
                  "mean regret | median regret | max regret | mean rho | min rho | mean rho random-only | "
                  "mean regret of best-random pick | mean regret of a random design (context) | share of G-design trees on L non-ground | cool_A ratio min / max |", "|---|" + "---:|" * 15]
        for c, rr in agg_.items():
            def m(k, f=np.nanmean):
                return float(f(np.array([x[k] for x in rr], float)))
            s = dict(sites=len(rr), dT=m("dT_mean"), dT_mae=m("dT_mae"), cand_iou=m("cand_iou"), ratio=m("cool_ratio"),
                     regret=m("regret"), regret_med=m("regret", np.nanmedian), regret_max=m("regret", np.nanmax),
                     rho=m("rho"), rho_min=m("rho", np.nanmin), rho_random=m("rho_random"),
                     regret_rand=m("regret_random_pick"), regret_rnd_mean=m("regret_random_mean"),
                     bad=m("bad"), beats=int(np.nansum([x["beats_all_random"] for x in rr])), ratio_min=m("cool_ratio", np.nanmin), ratio_max=m("cool_ratio", np.nanmax))
            out[f"{vdir.name}/summary/{c}"] = s
            lines.append(f"| {c} | {s['sites']} | {fnum(s['dT'])} | {fnum(s['dT_mae'])} | {fnum(s['cand_iou'], 3)} | "
                         f"{fnum(s['ratio'], 2)} | {fnum(s['regret'], 3)} | {fnum(s['regret_med'], 3)} | "
                         f"{fnum(s['regret_max'], 3)} | {fnum(s['rho'], 2)} | {fnum(s['rho_min'], 2)} | "
                         f"{fnum(s['rho_random'], 2)} | {fnum(s['regret_rand'], 3)} | {fnum(s['regret_rnd_mean'], 3)} | "
                         f"{fnum(s['bad'], 3)} | {fnum(s['ratio_min'], 3)} / {fnum(s['ratio_max'], 3)} | {s['beats']} / {s['sites']} |")
        lines.append("")
    return lines, out


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = VAL / "figs"
    fd.mkdir(parents=True, exist_ok=True)
    with open(VAL / "building_errors.csv", encoding="utf-8") as f:
        br = [r for r in csv.DictReader(f) if r["h_lidar"] not in ("", "nan")]
    vs = ["default", "h_no_osm", "h_no_osm_open", "h_ghsl_only"]
    fig, axs = plt.subplots(1, len(vs), figsize=(4.2 * len(vs), 4.2), dpi=120)
    cols = {"amsterdam": "#1f77b4", "marseille": "#d62728", "phoenix": "#ff7f0e"}
    for ax, v in zip(axs, vs):
        for c, col in cols.items():
            pts = np.array([(float(r["h_lidar"]), float(r["h_global"])) for r in br if r["variant"] == v and r["site"].startswith(c)])
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.35, c=col, label=c)
        ax.plot([0, 60], [0, 60], "k-", lw=0.6)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 60)
        ax.set_xlabel("LiDAR height (m)")
        ax.set_ylabel("global-product height (m)")
        ax.set_title(v, fontsize=9)
        ax.legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(fd / "building_heights.png")
    plt.close(fig)


def site_figure(sites=("amsterdam_t0300_0300", "marseille_t0300_0000", "phoenix_t0600_0300"), variant="best"):
    """LiDAR vs global-product version of one site per city: classes and canopy height."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import rasterio
    root = data_path("multisite", "sites")

    def rd(d, n):
        f = d / n
        if not f.exists():
            return None
        with rasterio.open(f) as s_:
            return s_.read(1).astype(float)

    fig, axs = plt.subplots(len(sites), 4, figsize=(16, 4.1 * len(sites)), dpi=110)
    cm = ListedColormap(["#efece4", "#6b6b6b", "#2e8b3d", "#4a90d9"])
    for i, sname in enumerate(sites):
        for j, (lab, d) in enumerate((("LiDAR", root / sname), ("global", VAL / "sites" / variant / f"gv_{sname}"))):
            dsm, dem, cd = rd(d, "DSM.tif"), rd(d, "DEM.tif"), rd(d, "CDSM.tif")
            w = rd(d, "water.tif")
            cls = np.zeros(dsm.shape)
            if w is not None:
                cls[w > 0] = 3
            cls[cd > 0] = 2
            cls[(dsm - dem) >= 2] = 1
            axs[i, 2 * j].imshow(cls, cmap=cm, vmin=0, vmax=3, interpolation="nearest")
            axs[i, 2 * j].set_title(f"{sname} {lab}: ground / building / canopy / water", fontsize=8)
            im = axs[i, 2 * j + 1].imshow(np.where((dsm - dem) >= 2, dsm - dem, np.where(cd > 0, -cd, np.nan)),
                                          cmap="RdYlGn_r", vmin=-25, vmax=40, interpolation="nearest")
            axs[i, 2 * j + 1].set_title(f"{lab}: building height (+) / canopy height (-), m", fontsize=8)
            fig.colorbar(im, ax=axs[i, 2 * j + 1], fraction=0.04)
    for a in axs.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    (VAL / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(VAL / "figs" / "lidar_vs_global_sites.png")
    plt.close(fig)


def transfer_figure(variant="best"):
    """cool_A of each design on the global version (x) vs on the LiDAR version (y), one panel per site."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((VAL / "physics" / variant).glob("*.json"))]
    if not res:
        return
    n = len(res)
    cols = 4
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(4 * cols, 3.6 * ((n + cols - 1) // cols)), dpi=110)
    for ax, r in zip(axs.ravel(), res):
        for d in r["designs"]:
            c, mk = ("#999999", "o")
            if d["design"] == "greedy_global":
                c, mk = ("#d62728", "*")
            elif d["design"] == "greedy_lidar":
                c, mk = ("#1f77b4", "*")
            ax.scatter(d["cool_A_global"], d["cool_A_lidar"], c=c, marker=mk, s=60 if mk == "*" else 18)
        lo = min(min(d["cool_A_global"], d["cool_A_lidar"]) for d in r["designs"])
        hi = max(max(d["cool_A_global"], d["cool_A_lidar"]) for d in r["designs"])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.5)
        ax.set_title(r["site"], fontsize=8)
        ax.set_xlabel("cool_A on global version (K)", fontsize=7)
        ax.set_ylabel("cool_A on LiDAR version (K)", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"design transfer ({variant}): red = greedy on global, blue = greedy on LiDAR, grey = random designs drawn on global", fontsize=9)
    fig.tight_layout()
    fig.savefig(VAL / "figs" / f"design_transfer_{variant}.png")
    plt.close(fig)


def main():
    rows = load_rows()
    try:
        transfer_figure("best")
        transfer_figure("best_no_osm")
    except Exception as e:                                    # noqa: BLE001
        print("transfer figure failed:", e)
    try:
        site_figure()
    except Exception as e:                                    # noqa: BLE001
        print("site figure failed:", e)
    l1, o1 = raster_tables(rows)
    l2, o2 = building_tables()
    l3, o3 = physics_tables()
    (VAL / "tables.md").write_text("\n".join(l1 + l2 + l3), encoding="utf-8")
    (VAL / "summary.json").write_text(json.dumps(dict(raster=o1, buildings=o2, physics=o3), indent=1), encoding="utf-8")
    try:
        figures(rows)
    except Exception as e:                                    # noqa: BLE001
        print("figure failed:", e)
    print("\n".join(l1 + l2[:60] + l3))


if __name__ == "__main__":
    main()
