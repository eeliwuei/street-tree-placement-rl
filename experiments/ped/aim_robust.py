# -*- coding: utf-8 -*-
"""Runs aim_PROTOCOL.md. SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python aim_robust.py [--start k] [--rev]
Output: aim_out/<site>__<tree>.json"""
import argparse, json, os, time, traceback
import numpy as np
import plantable as PL
from plantable_fix_day2 import hour_rows, read
E, SZ = PL.E, PL.SZ
OUT = PL.HERE / "aim_out"
PAIR = {"R": ("SM", "SWM"), "P": ("ZM", "ZWM")}


def job(c):
    s, t = c["site"], c["tree"]; C, B = read("plantable2_out", "C", s, t), read("plantable_out", "B", s, t)
    p = E.L.load_problem(s, t); road = PL.carriageway(s, p); Z = PL.zone_masks(s, p); cand = p.cand_greedy.astype(bool)
    clip = lambda a: a[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
    for z in "RP": Z[z + "w"] = Z[z] & ~road; Z[z + "w_in"] = Z[z + "_in"] & ~road
    out = {"site": s, "tree": t, "n": {k: int(m.sum()) for k, m in Z.items()}, "scores": {}, "interior": {}}
    pos = lambda g, d: next((x["pos"] for x in C["designs"] if x["g"] == g and x["d"] == d and x["ok"]), None)
    D = {d: pos("M", d) for q in PAIR.values() for d in q}; D = {k: v for k, v in D.items() if v}
    mean = lambda d, ks: {k: float(d[Z[k]].mean()) if Z[k].any() else None for k in ks}
    # interior
    k = int(round(50 / float(p.pix))); ins = np.zeros_like(road); ins[k:-k, k:-k] = True; I = cand & ~clip(road) & clip(ins)
    base = E.fields_steps(p, None, {})
    for z, (g, _) in PAIR.items():
        a, w = pos("I", g), z + "w_in"
        if a is None or Z[w].sum() < SZ.MIN_CELLS: continue
        b = PL.with_mask(p, I, lambda: PL.greedy_over(p, Z[w])[0])
        if not PL.ok(p, b): continue
        out["interior"][z] = {n: mean(base["tmrt"] - E.fields_steps(p, q, {})["tmrt"], [z + "_in", w, "A_in"]) for n, q in (("zone", a), ("part", b))}
        out["interior"][z]["pos_part"] = [list(map(int, q)) for q in b]

    def run(name, var):
        bs = E.fields_steps(p, None, var); R = {}
        for n, q in D.items():
            f = E.fields_steps(p, q, var)
            if name == "LATE":
                d = bs["tmrt_steps"] - f["tmrt_steps"]; R[n] = {"all": mean(d.mean(0), ["R", "P", "Rw", "Pw"]), "late": mean(d[7:].mean(0), ["R", "P", "Rw", "Pw"])}
            else: R[n] = mean(bs["tmrt"] - f["tmrt"], ["R", "P", "Rw", "Pw"])
        out["scores"][name] = R
    run("T30", {"trans": 0.30}); run("ISO", {"aniso": False})
    full, rg = list(p.weather()), p.r_range
    p.r_range = range(rg[0], rg[0] + 10); run("LATE", {}); p.r_range = rg
    p._weather_mem = PL.half_weather(full); run("HALF", {})
    if B["day2"][0] != p.day:
        p.day, p._weather_mem = B["day2"][0], None; p.r_range = hour_rows(p); run("DAY2", {})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, default=0); ap.add_argument("--rev", action="store_true"); a = ap.parse_args()
    assert os.environ.get("MS_TREE_GROUND") == "0"
    OUT.mkdir(exist_ok=True); cs = E.e12.configs(); assert len(cs) == 332
    if a.rev: cs = cs[::-1]
    for c in cs[a.start:] + cs[:a.start]:
        f = OUT / f"{c['site']}__{c['tree']}.json"
        try: os.close(os.open(f.with_suffix(".lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError: continue
        t0 = time.time()
        try: r = job(c)
        except Exception: r = {"error": traceback.format_exc()[-1500:]}
        r["sec"] = time.time() - t0; g = f.with_suffix(".err") if "error" in r else f
        g.with_suffix(".tmp").write_text(json.dumps(r)); g.with_suffix(".tmp").replace(g)
