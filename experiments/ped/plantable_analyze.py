# -*- coding: utf-8 -*-
"""Analysis of plantable.py as fixed in plantable_PROTOCOL.md (script written before the batch had finished; no result seen).
    python plantable_analyze.py [OUT_DIR] > plantable_report.txt ; also writes plantable_summary.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "plantable_out"
UNT = ["sunny_row", "edge_row", "max_canopy", "even_spread", "random", "building_side"]
STREET = ["kerb_row", "kerb_sunny", "street_sunny_row", "street_sunniest", "street_random"]
FRONT = ["building_side", "bside_2d", "front_sunniest", "front_random"]
split = json.loads((HERE.parents[1] / "experiments/exit/split_v1.json").read_text()); unseen = {tuple(k) for k in split["unseen"]}
RR = {tuple(r["k"]): r for r in json.loads((HERE.parent / "rules/rules_rows.json").read_text())}
city = lambda s: "bilbao" if s.startswith("bilbao") else re.sub(r"_t\d{4}_\d{4}$", "", s)
S = {}


def boot(a, b, cities, name, unit="K", quiet=False):
    """a, b per condition. Difference of means, ratio of means, mean of ratios, each with a 95 % city-cluster bootstrap interval."""
    a, b = np.array(a, float), np.array(b, float); c = np.array(cities); U = sorted(set(c)); ix = [np.flatnonzero(c == u) for u in U]
    dr = np.random.default_rng(0).integers(0, len(U), (10000, len(U)))
    sa, sb, n = (np.array([v[i].sum() for i in ix]) for v in (a, b, np.ones(len(a))))
    pos = b > 1e-6; q = np.where(pos, a / np.where(pos, b, 1), 0); sq, sn = (np.array([v[i].sum() for i in ix]) for v in (q, pos.astype(float)))
    f = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    r = {"n": len(a), "cities": len(U), "a": float(a.mean()), "b": float(b.mean()), "diff": [float((a - b).mean())] + f((sa[dr].sum(1) - sb[dr].sum(1)) / n[dr].sum(1)),
         "ratio": [float(a.sum() / b.sum())] + f(sa[dr].sum(1) / sb[dr].sum(1)), "mean_ratio": [float(q[pos].mean())] + f(sq[dr].sum(1) / np.maximum(sn[dr].sum(1), 1)),
         "win": float((a > b).mean())}
    S[name] = r
    if not quiet:
        g = lambda v, k=3: f"{v[0]:.{k}f} ({v[1]:.{k}f} to {v[2]:.{k}f})"
        print(f"{name:58s} n={r['n']:3d}/{r['cities']:2d}  {r['a']:.4f} vs {r['b']:.4f}  diff {g(r['diff'],4)} K  ratio {g(r['ratio'])}  mean ratio {g(r['mean_ratio'])}  win {r['win']:.2f}{'' if r['diff'][1] > 0 else '   NOT ABOVE 0'}")
    return r


A = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / "A__*.json")))]
B = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / "B__*.json")))]
print(len(A), "stage A,", len(B), "stage B,", len(glob.glob(str(OUT / "*.err"))), "errors")


def table(x, g):   # design -> {metric: seed mean}
    T = {}
    for d in x["designs"]:
        if d["g"] == g and d["ok"]: T.setdefault(d["d"], []).append(d)
    return {k: {m: float(np.mean([d[m] for d in v])) for m in ("A", "P", "R", "A_in", "P_in", "R_in", "shade_ch", "ex55", "ex60") if v[0].get(m) is not None} for k, v in T.items()}


print("\ncandidate cells kept on plantable ground: mean share", np.mean([x["cand_M"] / x["cand"] for x in A]).round(3), "min", min(x["cand_M"] / x["cand"] for x in A).__round__(3),
      "| skipped", sum("skip_M" in x for x in A), "| designs not ok", {k: n for k in ["GM", "ZM", "SM"] + UNT + STREET + FRONT[1:] if (n := sum(d["d"] == k and d["g"] == "M" and not d["ok"] for x in A for d in x["designs"]))})
rows = [(x, table(x, "M"), table(x, "W")) for x in A]


def contrasts(tag, sel, z, met, greedy, targeted, g=1, quiet=False):
    G, T, U, C, F = [], [], [], [], {}
    for r in rows:
        x, t = r[0], r[g]
        if not sel(x) or greedy not in t: continue
        tt = [k for k in targeted if k in t]; uu = [k for k in UNT if k in t and k not in targeted]
        if not tt or (g == 1 and not uu): continue
        best = max(tt, key=lambda k: t[k][z]); F[best] = F.get(best, 0) + 1
        G.append(t[greedy][met]); T.append(t[best][met]); C.append(city(x["site"]))
        if uu: U.append(t[max(uu, key=lambda k: t[k][z])][met])
    if not G: return
    boot(G, T, C, f"{tag}: optimization gain ({greedy} - best targeted)", quiet=quiet)
    if len(U) == len(G):
        boot(T, U, C, f"{tag}: targeting gain (best targeted - best untargeted)", quiet=quiet); boot(G, U, C, f"{tag}: both", quiet=quiet)
    if not quiet: print("   best targeted rule:", dict(sorted(F.items(), key=lambda v: -v[1])))


ALL = lambda x: True
print("\n== 1 MAIN: plantable ground, main settings"); contrasts("street", ALL, "R", "R", "SM", STREET); contrasts("frontage", ALL, "P", "P", "ZM", FRONT)
print("\n== single targeted rules against greedy (one fixed rule for all conditions)")
for z, gname, L in (("R", "SM", STREET), ("P", "ZM", FRONT)):
    for k in L:
        q = [(t[gname][z], t[k][z], city(x["site"])) for x, t, _ in rows if gname in t and k in t]
        if q: boot(*zip(*q), f"{z}: {gname} vs {k}")
print("\n== block mean: price of aiming, and greedy against rules on plantable ground")
for a in ("ZM", "SM"): q = [(t[a]["A"], t["GM"]["A"], city(x["site"])) for x, t, _ in rows if a in t and "GM" in t]; boot(*zip(*q), f"A: {a} vs GM")
q = [(t["GM"]["A"], max(t[k]["A"] for k in UNT if k in t), city(x["site"])) for x, t, _ in rows if "GM" in t]; boot(*zip(*q), "A: GM vs best of six rules")
for m in ("shade_ch", "ex55", "ex60"): print(m, {k: round(float(np.mean([t[k][m] for _, t, _ in rows if k in t])), 1) for k in ["GM", "ZM", "SM"] + UNT + STREET + FRONT[1:]})
print("\n== 2 by tree size, latitude, city group")
for nm, sel in (("small", lambda x: x["tree"] == "small"), ("large", lambda x: x["tree"] == "large"), ("|lat|<23.5", lambda x: abs(x["lat"]) < 23.5), ("|lat|>=23.5", lambda x: abs(x["lat"]) >= 23.5),
                ("unseen", lambda x: (x["site"], x["tree"]) in unseen)):
    contrasts("street " + nm, sel, "R", "R", "SM", STREET); contrasts("frontage " + nm, sel, "P", "P", "ZM", FRONT)
print("\n== 3 interior ground, at least 50 m from the block edge (rule chosen on the whole zone)")
contrasts("street interior", lambda x: x["n"]["R_in"] >= 200, "R", "R_in", "SM", STREET); contrasts("frontage interior", lambda x: x["n"]["P_in"] >= 200, "P", "P_in", "ZM", FRONT)
print("\n== 4 wider carriageways (+2 m), one seed"); contrasts("street wide", ALL, "R", "R", "SM", STREET, 2); contrasts("frontage wide", ALL, "P", "P", "ZM", FRONT, 2)
print("\n== roadway"); print({k: round(float(np.mean([d["on_road"] / max(len(d["pos"]), 1) for x in A for d in x["designs"] if d["d"] == k and d["g"] == "M"])), 3) for k in ["GM", "ZM", "SM"]})

print("\n== 5 off-sample: fixed designs, rule chosen under the main settings on the seed mean")
At = {(x["site"], x["tree"]): t for x, t, _ in rows}
six = lambda R: [k for k in UNT if k in R]
def val(R, d, w, z): return R[d][z] if w is None else R[d][w][z]
for st, w in (("V0", None), ("T30", None), ("ISO", None), ("HALF", None), ("DAY2", None), ("LATE", "late"), ("LATE", "all")):
    tag = st + (":" + w if w else ""); X = [b for b in B if st in b["scores"]]
    for z, gname, L in (("R", "SM", STREET), ("P", "ZM", FRONT)):
        q = []
        for b in X:
            t, R = At.get((b["site"], b["tree"]), {}), b["scores"][st]
            tt = [k for k in L if k in t and k + "_M" in R]
            if gname in R and tt: k = max(tt, key=lambda k: t[k][z]); q.append((val(R, gname, w, z), val(R, k + "_M", w, z), city(b["site"])))
        if q: boot(*zip(*q), f"{tag} {z}: optimization gain")
    q, p, g = [], [], []
    for b in X:
        R, rr = b["scores"][st], RR[(b["site"], b["tree"])]; k = rr["J_best_tier1_rule"]; c = city(b["site"])
        if k not in R: continue
        q.append((val(R, "BF", w, "A"), val(R, k, w, "A"), c)); p.append((val(R, "policy", w, "A"), val(R, "greedy", w, "A"), c)); g.append((val(R, "greedy", w, "A"), val(R, k, w, "A"), c))
    boot(*zip(*q), f"{tag} A: best found - best simple rule"); boot(*zip(*g), f"{tag} A: greedy - best simple rule"); boot(*zip(*p), f"{tag} A: policy - greedy")
d = [b["bf_stored"] / RR[(b["site"], b["tree"])]["best"] for b in B]; print("stored best found design / best value of the paper: min", min(d).__round__(4), "share equal", np.mean(np.array(d) > .99999).round(3))
f = HERE / "prior_heldout.json"
if f.exists():
    print("\n== 6 policy minus prior"); P = {tuple(k): v for k, v in json.loads(f.read_text())}
    H = [r for k, r in RR.items() if r["held"] and k in P]
    for nm, sel in (("held-out", H), ("unseen", [r for r in H if r["unseen"]])): boot([r["pol"] / r["greedy"] for r in sel], [P[tuple(r["k"])] / r["greedy"] for r in sel], [r["city"] for r in sel], f"policy vs prior, both over greedy, {nm}"); boot([r["pol"] for r in sel], [P[tuple(r["k"])] for r in sel], [r["city"] for r in sel], f"policy vs prior, K, {nm}")
    print("\n== 7 block mean by group (published designs)")
    HH = [r for r in RR.values() if r["held"]]
    for nm, key in (("climate", lambda r: r["kop"]), ("size", lambda r: r["k"][1])):
        for v in sorted({key(r) for r in HH}):
            s = [r for r in HH if key(r) == v]; c = [r["city"] for r in s]; boot([r["greedy"] for r in s], [r["J_best_tier1"] for r in s], c, f"{nm} {v}: greedy vs best rule"); boot([r["best"] for r in s], [r["J_best_tier1"] for r in s], c, f"{nm} {v}: best found vs best rule")
(HERE / "plantable_summary.json").write_text(json.dumps(S, indent=1))
