# -*- coding: utf-8 -*-
"""Step 3: on which kinds of sites does the policy fail? Computes site geometry features for the 332 held-out
conditions and joins them with the E1 V0 policy/greedy ratio, the E2 region differences and (if present) the
E3/E4 search results; writes f3_features.jsonl.
Only reads arrays SiteProblem already has; does not run SOLWEIG.
Needs the same environment as e12: SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0. Usage: python f3.py <n_processes>"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e123_lib as L  # noqa: E402
import e12  # noqa: E402

H = Path(__file__).resolve().parent


def feats(c):
    try:
        p = L.load_problem(c["site"], c["tree"])
        pix = float(p.pix)
        A = p.area_A
        assert p._tbase_mean.shape == A.shape == p.candidate_mask.shape == p.dsm.shape
        cm = p.candidate_mask
        bld = ~p.ground_full
        canopy = p.cdsm > 0
        # distance to the nearest building (m), a proxy for street width / openness
        dist_b = ndimage.distance_transform_edt(~bld) * pix if bld.any() else np.full(A.shape, np.nan)
        dist_e = ndimage.distance_transform_edt(np.pad(np.ones(A.shape), 1))[1:-1, 1:-1] * pix
        near = ndimage.binary_dilation(A, iterations=max(1, int(round(30 / pix))))
        lab, ncomp = ndimage.label(cm)
        g = np.array(c["greedy"]); q = np.array(c["policy"])
        dgq = np.hypot(g[:, None, 0] - q[None, :, 0], g[:, None, 1] - q[None, :, 1])
        ri, ci = linear_sum_assignment(dgq)
        md = dgq[ri, ci]
        n = len(g)
        rad = np.sqrt((g[:, 0] - g[:, 0].mean()) ** 2 + (g[:, 1] - g[:, 1].mean()) ** 2)
        lab_sz = ndimage.sum(np.ones(A.shape), lab, range(1, ncomp + 1)) if ncomp else np.array([0.0])
        r = dict(site=c["site"], tree=c["tree"], lat=float(p.lat), pix=pix,
                 area_A_m2=float(A.sum() * pix * pix),
                 cand_m2=float(cm.sum() * pix * pix),
                 n_cand_cells=int(cm.sum()),
                 cand_in_A_frac=float((cm & A).sum() / max(A.sum(), 1)),
                 cand_outside_A_frac=float((cm & ~A).sum() / max(cm.sum(), 1)),
                 cand_components=int(ncomp),
                 cand_largest_comp_share=float(lab_sz.max() / max(cm.sum(), 1)),
                 bld_frac_near_A=float(bld[near].mean()),
                 no_bld=bool(not bld.any()),
                 A_edge_closer_than_bld=float(np.mean(dist_e[A] < np.nan_to_num(dist_b[A], nan=np.inf))),
                 dia_m=float(p.dia * pix), n_trees=int(n),
                 packing=float(n * (np.sqrt(3) / 2) * p.dia ** 2 / max(cm.sum(), 1)),
                 greedy_spread_dia=float(rad.mean() / p.dia),
                 canopy_frac_A=float((canopy & A).sum() / max(A.sum(), 1)),
                 mean_bld_height=float((p.dsm - p.dem)[bld].mean()) if bld.any() else 0.0,
                 cand_dist_to_bld_m=float(np.nanmedian(dist_b[cm])) if (cm.any() and bld.any()) else np.nan,
                 A_dist_to_bld_m=float(np.nanmedian(dist_b[A])) if bld.any() else np.nan,
                 base_tmrt=float(p._tbase_mean[A].mean()),
                 matched_same=int((md < 1.0).sum()),
                 matched_within_dia=int((md < p.dia).sum()),
                 matched_mean_shift_m=float(md.mean() * pix),
                 policy_logged_ratio=float(c["policy_A_logged"] / c["greedy_A_ref"]))
        return r
    except Exception as e:  # noqa: BLE001
        return dict(site=c["site"], tree=c["tree"], error=repr(e)[:500])


if __name__ == "__main__":
    cs = e12.configs()
    with Pool(int(sys.argv[1])) as pool:
        rows = pool.map(feats, cs, chunksize=1)
    e12r = {}
    for line in open(H / "e12_results.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if "error" not in d:
            e12r[(d["site"], d["tree"])] = d
    with open(H / "f3_features.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            d = e12r.get((r["site"], r["tree"]))
            if d:
                for vn in ("V0", "ISO"):
                    v = d["var"].get(vn, {})
                    if "error" not in v:
                        gk, pk = v["greedy"]["cool_A"], v["policy"]["cool_A"]
                        r[f"greedy_K_{vn}"], r[f"policy_K_{vn}"], r[f"diff_K_{vn}"] = gk, pk, pk - gk
                        r[f"ratio_{vn}"] = pk / gk if gk > 0.01 else None
                        for reg in ("canopy", "shade", "near", "mid", "far"):
                            dd = v["policy"][reg]["tmrt"] - v["greedy"][reg]["tmrt"]
                            r[f"dK_{reg}_{vn}"] = dd
                            r[f"d_{reg}_{vn}"] = dd / gk if gk > 0.01 else None
                if "ratio_V0" in r and r["ratio_V0"] is not None and "policy_logged_ratio" in r:
                    r["surr_gap"] = r["policy_logged_ratio"] - r["ratio_V0"]
            for nm, sub in (("e3", "e3_out"), ("e4", "e4_out")):
                fp = H / sub / f"{r['site']}__{r['tree']}.json"
                if fp.exists():
                    try:
                        z = json.loads(fp.read_text(encoding="utf-8"))
                    except ValueError:
                        z = {}
                    if z.get("done") and nm == "e3":
                        ks = ("policy", "PG", "HC_ref", "HC_policy", "HC_PG")
                        r["e3_best"] = max(z[k]["A"] for k in ks if k in z) / z["greedy_A_ref"]
                        r["e3_hc_policy"] = z["HC_policy"]["A"] / z["greedy_A_ref"]
                    if z.get("done") and nm == "e4":
                        for m in ("V0", "ISO"):
                            if m in z:
                                b = z[m]["ref0"]
                                for k in ("ref", "policy"):
                                    r[f"e4_{m}_{k}_final"] = z[m][k]["trace"][-1] / b
            f.write(json.dumps(r) + "\n")
    print("ok", sum("error" not in r for r in rows), "err", sum("error" in r for r in rows))
