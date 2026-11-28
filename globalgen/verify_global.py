# -*- coding: utf-8 -*-
"""Physics check of every global site: SiteProblem builds, greedy places 10 small trees, SOLWEIG rerun gives
cool_A / cool_B > 0. Same check as citygen/verify_sites.py, but for multisite/generated_sites_global.json.

    MS_SOLWEIG_MODE=fix "${TREE_RL_PY_SOLWEIG:-python3}" globalgen/verify_global.py --part 0 --parts 4
    "${TREE_RL_PY_SOLWEIG:-python3}" globalgen/verify_global.py --collect
Results: globalgen/verify/<site>.json (one per site; skipped if present) -> verify_results.json via --collect.
The weather day is SiteProblem's rule (July day with the largest GHI in the EPW) for every site.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import ROOT, resolve  # noqa: E402
REG = ROOT / "multisite" / "generated_sites_global.json"
OUT = HERE / "verify"
N_TREES = 10


def load_sites(SP):
    reg = json.loads(REG.read_text(encoding="utf-8"))
    for n, d in reg.items():
        SP.SITES[n] = dict(kind=d["kind"], label=d.get("label", n), met="epw", met_file=resolve(d["met_file"]))
    return reg


def verify(SP, name):
    from site_problem import greedy
    t0 = time.time()
    p = SP.SiteProblem(name, "small")
    g = greedy(p, N_TREES)
    pos = p.to_full(g["ys"], g["xs"])
    r = p.check(pos)
    info = p.site_info()
    return dict(day=p.day, day_rule=p.day_rule, ta_max=info["ta_max"], ghi=info["ghi_daily_sum_Wh_m2"], lat=p.lat,
                lon=p.lon, n_candidates=int(len(p.cand_list)), building_fraction=info["building_fraction"],
                canopy_fraction=info["existing_canopy_fraction"], water_cells=info["water_cells"],
                n_placed=int(g["n_placed"]), cool_A=r["cool_A"], cool_B=r["cool_B"], objective=r["objective"],
                base_tmrt_A=info["base_tmrt_window_mean_A"], tmrt_shade_source=p.tmrt_shade_source,
                positions=[list(map(int, q)) for q in pos], seconds=round(time.time() - t0, 1),
                mode=os.environ.get("MS_SOLWEIG_MODE", "gpu"))


def collect():
    reg = json.loads(REG.read_text(encoding="utf-8"))
    res, err = {}, {}
    for n in reg:
        f = OUT / f"{n}.json"
        e = OUT / f"{n}.error.txt"
        if f.exists():
            res[n] = json.loads(f.read_text(encoding="utf-8"))
        elif e.exists():
            err[n] = e.read_text(encoding="utf-8")
    bad = {n: r for n, r in res.items() if not (r["cool_A"] > 0 and r["n_placed"] == N_TREES)}
    (HERE / "verify_results.json").write_text(json.dumps(dict(results=res, errors=err, failed=sorted(bad),
                                                              missing=sorted(set(reg) - set(res) - set(err))), indent=1),
                                              encoding="utf-8")
    print(f"{len(res)} verified, {len(bad)} failed check, {len(err)} errors, {len(reg) - len(res) - len(err)} missing")
    for n in sorted(bad):
        print("  FAIL", n, bad[n]["cool_A"], bad[n]["n_placed"])
    for n in sorted(err):
        print("  ERROR", n, err[n][:200])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    if a.collect:
        collect()
        return
    sys.path.insert(0, str(ROOT / "multisite"))
    import site_problem as SP
    if not SP.MODE_FIX:
        raise SystemExit("run with MS_SOLWEIG_MODE=fix")
    reg = load_sites(SP)
    names = [n for n in sorted(reg) if (not a.only or any(n.startswith(o) for o in a.only))
             and zlib.crc32(n.encode()) % a.parts == a.part]
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        f = OUT / f"{n}.json"
        if f.exists():
            continue
        try:
            r = verify(SP, n)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=1), encoding="utf-8")
            tmp.replace(f)
            (OUT / f"{n}.error.txt").unlink(missing_ok=True)
            print(n, f"cool_A {r['cool_A']:.4f} n {r['n_placed']} {r['seconds']} s", flush=True)
        except Exception as e:                                    # noqa: BLE001
            import traceback
            traceback.print_exc()
            (OUT / f"{n}.error.txt").write_text(repr(e)[:2000], encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
