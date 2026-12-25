# -*- coding: utf-8 -*-
"""Analysis fixed in plantable2_PROTOCOL.md (written before the batch had finished; no result seen).
    python plantable2_analyze.py > plantable2_report.txt ; also writes plantable2_summary.json"""
import glob, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE / "plantable2_out"
UNT = ["sunny_row", "edge_row", "max_canopy", "even_spread", "random"]
STREET = ["kerb_row", "kerb_sunny", "street_sunny_row", "street_sunniest", "street_random"]
FRONT = ["building_side", "bside_2d", "front_sunniest", "front_random"]
unseen = {tuple(k) for k in json.loads((HERE.parents[1] / "experiments/exit/split_v1.json").read_text())["unseen"]}
city = lambda s: "bilbao" if s.startswith("bilbao") else re.sub(r"_t\d{4}_\d{4}$", "", s)
S = {}


def boot(a, b, c, name, show=True, trim=False):
    a, b, c = np.array(a, float), np.array(b, float), np.array(c); U = sorted(set(c)); ix = [np.flatnonzero(c == u) for u in U]
    dr = np.random.default_rng(0).integers(0, len(U), (10000, len(U))); sa, sb, n = (np.array([v[i].sum() for i in ix])[dr].sum(1) for v in (a, b, np.ones(len(a))))
    P = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]; pos = b > 1e-6; q = a[pos] / b[pos]
    r = {"n": len(a), "cities": len(U), "a": float(a.mean()), "b": float(b.mean()), "diff": [float((a - b).mean())] + P((sa - sb) / n), "median_diff": float(np.median(a - b)),
         "ratio": [float(a.sum() / b.sum())] + P(sa / sb), "mean_ratio": float(q.mean()), "median_ratio": float(np.median(q)), "win": float((a > b).mean())}
    if trim: k = np.argsort(a - b)[:-5]; r["drop5"] = boot(a[k], b[k], c[k], name + " | without top 5", show=False)
    S[name] = r
    if show:
        g = lambda v, k: f"{v[0]:.{k}f} ({v[1]:.{k}f} to {v[2]:.{k}f})"
        print(f"{name:66s} n={r['n']:3d}/{r['cities']:2d} {r['a']:.4f} vs {r['b']:.4f}  diff {g(r['diff'], 4)} median {r['median_diff']:.4f}  ratio {g(r['ratio'], 3)}  median ratio {r['median_ratio']:.3f}  win {r['win']:.2f}{'' if r['diff'][1] > 0 else '  NOT ABOVE 0'}"
              + (f"\n{'':20s}without top 5: diff {g(r['drop5']['diff'], 4)} ratio {g(r['drop5']['ratio'], 3)}" if trim else ""))
    return r


X = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / "C__*.json")))]; D = {(d["site"], d["tree"]): d for d in (json.loads(Path(f).read_text()) for f in glob.glob(str(OUT / "D__*.json"))) if not d.get("skip")}
print(len(X), "C,", len(D), "D,", len(glob.glob(str(OUT / "*.err"))), "errors")


def table(x, g):
    T = {}
    for d in x["designs"]:
        if d["g"] == g and d["ok"]: T.setdefault(d["d"], []).append(d)
    return {k: {m: float(np.mean([d[m] for d in v])) for m in x["n"] if v[0].get(m) is not None} for k, v in T.items()}


R = [(x, {g: table(x, g) for g in "MIOW"}) for x in X]
best = lambda t, L, z: max((k for k in L if k in t), key=lambda k: t[k][z], default=None)
for g in "MI": print(g, "designs not ok", {k: n for k in UNT + STREET + FRONT + ["GM", "ZM", "SM"] if (n := sum(d["g"] == g and d["d"] == k and not d["ok"] for x in X for d in x["designs"]))},
                     "| filled trees per design", {k: round(float(np.mean([d["fill"] for x in X for d in x["designs"] if d["g"] == g and d["d"] == k])), 2) for k in STREET + FRONT})


def steps(tag, g, z, greedy, L, rnd, sel=lambda x: True, show=True, min_cells=500):
    Q = []
    for x, T in R:
        t = T[g]
        if not sel(x) or x["n"][z] < min_cells or greedy not in t or rnd not in t or "random" not in t: continue
        b, u = best(t, L, z), best(t, UNT, z)
        Q.append([t[greedy][z], t[b][z], t[rnd][z], t["random"][z], t[u][z], city(x["site"]), t[greedy]["A" if g == "M" else "A_in"], t[b]["A" if g == "M" else "A_in"], t["GM"]["A" if g == "M" else "A_in"] if "GM" in t else np.nan, b])
    if len(Q) < 5: return
    G, B, N, A, U, C = ([q[i] for q in Q] for i in range(6)); G, B, N, A, U = map(np.array, (G, B, N, A, U))
    boot(N, A, C, f"{tag}: 1 aiming (random in zone - random anywhere)", show); boot(B, N, C, f"{tag}: 2 rule skill (best targeted - random in zone)", show)
    boot(G, B, C, f"{tag}: 3 optimization (greedy - best targeted)", show, trim=True); boot(B, U, C, f"{tag}: best targeted - best untargeted", show, trim=True)
    boot(N - A, G - N, C, f"{tag}: aiming against placement within the zone", show); boot(N, U, C, f"{tag}: random in zone - best untargeted", show); boot(G, U, C, f"{tag}: greedy - best untargeted", show)
    if show:
        v = [(q[6], q[7], q[8]) for q in Q if q[8] == q[8]]; print("   block mean: greedy, best targeted, whole-block greedy", np.mean(v, 0).round(4), "| best rule", {k: sum(q[9] == k for q in Q) for k in L})


Zs = (("street", "R", "SM", STREET, "street_random"), ("frontage", "P", "ZM", FRONT, "front_random"))
print("\n== C1 all plantable ground")
for n, z, gr, L, rn in Zs: steps(n, "M", z, gr, L, rn)
print("\n== C2 interior designs, counted in the interior")
for n, z, gr, L, rn in Zs: steps(n + " interior", "I", z + "_in", gr, L, rn)
print("\n== walkable part of the zones (no carriageway cells)")
for n, z, gr, L, rn in Zs: steps(n + " walkable, greedy aimed at zone", "M", z + "w", gr, L, rn); steps(n + " walkable, greedy aimed at it", "M", z + "w", "SWM" if z == "R" else "ZWM", L, rn)
print("\n== groups (C1)")
for nm, sel in (("small", lambda x: x["tree"] == "small"), ("large", lambda x: x["tree"] == "large"), ("lat<23.5", lambda x: abs(x["lat"]) < 23.5), ("lat>=23.5", lambda x: abs(x["lat"]) >= 23.5), ("unseen", lambda x: (x["site"], x["tree"]) in unseen)):
    for n, z, gr, L, rn in Zs: steps(f"{n} {nm}", "M", z, gr, L, rn, sel)
print("\n== single rules (C1)")
for n, z, gr, L, rn in Zs:
    for k in L: q = [(T["M"][gr][z], T["M"][k][z], city(x["site"])) for x, T in R if gr in T["M"] and k in T["M"]]; boot(*zip(*q), f"{n}: {gr} vs {k}")
print("\n== roads 2 m wider (first run's greedy, new rules, one seed)")
A1 = {(a["site"], a["tree"]): a for a in (json.loads(Path(f).read_text()) for f in glob.glob(str(HERE / "plantable_out/A__*.json")))}
for n, z, gr, L, rn in Zs:
    q = []
    for x, T in R:
        o = [d for d in A1[x["site"], x["tree"]]["designs"] if d["g"] == "W" and d["d"] == gr and d["ok"]]; b = best(T["W"], L, z)
        if o and b: q.append((o[0][z], T["W"][b][z], city(x["site"])))
    boot(*zip(*q), f"{n} wide: optimization")
print("\n== outside the zone (cooling moved): K on the ground outside, against whole-block greedy and best untargeted rule for the block")
for n, z, gr, L, rn in Zs:
    o = "O" + z; q = [(T["M"][gr][o], T["M"][best(T["M"], L, z)][o], T["M"]["GM"][o], T["M"][best(T["M"], UNT, "A")][o], city(x["site"])) for x, T in R if gr in T["M"] and "GM" in T["M"] and best(T["M"], L, z) and x["n"][o]]
    print(n, "outside: zone greedy, best targeted rule, whole-block greedy, best block rule", np.mean([v[:4] for v in q], 0).round(4))
    boot([v[0] for v in q], [v[2] for v in q], [v[4] for v in q], f"{n}: outside zone, zone greedy - whole-block greedy"); boot([v[1] for v in q], [v[3] for v in q], [v[4] for v in q], f"{n}: outside zone, best targeted - best block rule")
print("\n== whole block"); SIX = UNT + ["building_side"]
q = [(T["M"]["GM"]["A"], T["M"][best(T["M"], SIX, "A")]["A"], city(x["site"])) for x, T in R if "GM" in T["M"]]; boot(*zip(*q), "C1 block: greedy - best of six")
q = [(T["M"]["GM"]["A_in"], T["M"][best(T["M"], SIX, "A")]["A_in"], city(x["site"])) for x, T in R if "GM" in T["M"]]; boot(*zip(*q), "C1 block designs counted in the interior: greedy - best of six")
q = [(T["I"]["GM"]["A_in"], T["I"][best(T["I"], SIX, "A_in")]["A_in"], city(x["site"])) for x, T in R if "GM" in T["I"]]; boot(*zip(*q), "C2 interior block: greedy - best of six")
q = [(max(D[x["site"], x["tree"]]["trace"][-1], T["I"]["GM"]["A_in"], T["I"][best(T["I"], SIX, "A_in")]["A_in"]), T["I"][best(T["I"], SIX, "A_in")]["A_in"], city(x["site"]), x["tree"]) for x, T in R if "GM" in T["I"] and (x["site"], x["tree"]) in D]
if q:
    boot(*list(zip(*q))[:3], "D interior block: best found - best of six", trim=True)
    for t in ("small", "large"): boot(*list(zip(*[v for v in q if v[3] == t]))[:3], f"D interior block {t}: best found - best of six")
    q = [(D[x["site"], x["tree"]]["trace"][-1], T["I"]["GM"]["A_in"], city(x["site"])) for x, T in R if "GM" in T["I"] and (x["site"], x["tree"]) in D]; boot(*zip(*q), "D interior block: searched - greedy")
for m, nm in (("A", "whole block"), ("A_in", "interior"), ("Aw", "off carriageways")):
    for a, b in (("BF", "rule"), ("greedy", "rule"), ("policy", "greedy"), ("policy", "rule")): q = [(T["O"][a][m], T["O"][b][m], city(x["site"])) for x, T in R if a in T["O"] and b in T["O"]]; boot(*zip(*q), f"C3 original designs, {nm}: {a} - {b}")
print("\n== C4 off-sample, rule chosen under the main settings, first seed")
B1 = {(b["site"], b["tree"]): b for b in (json.loads(Path(f).read_text()) for f in glob.glob(str(HERE / "plantable_out/B__*.json")))}
for st, w in (("T30", None), ("ISO", None), ("HALF", None), ("DAY2", None), ("LATE", "late"), ("LATE", "all")):
    for n, z, gr, L, rn in Zs:
        q = []
        for x in X:
            b = B1[x["site"], x["tree"]]["scores"].get(st); k = x.get("best_" + z)
            if not b or gr not in b or not k: continue
            r = b.get(k[0] + "_M") if k[1] else x["off"].get(st, {}).get(k[0])
            if r is None: continue
            v = lambda s: s[w][z] if w else s[z]; q.append((v(b[gr]), v(r), city(x["site"])))
        if q: boot(*zip(*q), f"{st}{':' + w if w else ''} {n}: optimization")
print("\n== cell-hours over the block (C1)")
for m in ("shade_ch", "ex55", "ex60"): print(m, {k: round(float(np.mean([d[m] for x in X for d in x["designs"] if d["g"] == "M" and d["ok"] and d["d"] == k]))) for k in ["GM", "SM", "ZM"] + UNT + STREET + FRONT})
print("carriageway share of street zone, frontage zone", np.mean([1 - x["n"]["Rw"] / max(x["n"]["R"], 1) for x in X]).round(3), np.mean([1 - x["n"]["Pw"] / max(x["n"]["P"], 1) for x in X]).round(3))
(HERE / "plantable2_summary.json").write_text(json.dumps(S, indent=1))
