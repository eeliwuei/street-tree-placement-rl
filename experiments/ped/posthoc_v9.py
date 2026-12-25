"""Post hoc comparisons added on 25 Dec 2026 (Section 4.2 and Supplementary S10). Reads stored outputs only.
    python posthoc_v9.py > posthoc_v9_report.txt
Same city bootstrap as plantable2_analyze.py (10,000 draws, seed 0). The day-2 lines replace those of the two frozen
reports: 40 conditions had been scored one hour off (plantable_fix_day2.py)."""
import contextlib, glob, io, json
from pathlib import Path
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import plantable2_analyze as P
HERE = Path(__file__).resolve().parent
best, city, R = P.best, P.city, P.R
S9 = {}


def b(name, q):
    q = list(q); S9[name] = P.boot([v[0] for v in q], [v[1] for v in q], [v[2] for v in q], name)
    print(f"{'':20s}A > B in {sum(v[0] > v[1] for v in q)} of {len(q)}")


c = lambda x: city(x["site"])
print("== aim changed, everything else fixed: ground of the zone off carriageways")
for n, z, g, gw, L, rn in (("street", "R", "SM", "SWM", P.STREET, "street_random"), ("frontage", "P", "ZM", "ZWM", P.FRONT, "front_random")):
    w = z + "w"; q = [(x, T["M"]) for x, T in R if x["n"][w] >= 500 and {g, gw, rn, "random"} <= set(T["M"])]
    print(n, "conditions", len(q), "blocks", len({x["site"] for x, t in q}), "| another rule is best off carriageways in", sum(t[best(t, L, w)][w] > t[best(t, L, z)][w] + 1e-10 for x, t in q))
    b(f"{n}, off carriageways: aimed at it - aimed at whole zone", [(t[gw][w], t[g][w], c(x)) for x, t in q])
    b(f"{n}, off carriageways: aimed at whole zone - rule best for whole zone", [(t[g][w], t[best(t, L, z)][w], c(x)) for x, t in q])
    b(f"{n}, off carriageways: aimed at whole zone - rule best there", [(t[g][w], t[best(t, L, w)][w], c(x)) for x, t in q])
    b(f"{n}, off carriageways: aimed at it - rule best there", [(t[gw][w], t[best(t, L, w)][w], c(x)) for x, t in q])
    b(f"{n}, whole zone: aimed off carriageways - aimed at whole zone", [(t[gw][z], t[g][z], c(x)) for x, t in q])
    b(f"{n}, block: aimed off carriageways - aimed at whole zone", [(t[gw]["A"], t[g]["A"], c(x)) for x, t in q])
    s = [(x["n"][w] / x["n"][z], t, best(t, L, z), x) for x, t in q]
    b(f"{n}: optimization gain, part off carriageways (B is 0)", [(k * (t[g][w] - t[r][w]), 0.0, c(x)) for k, t, r, x in s])
    b(f"{n}: optimization gain, part on carriageways (B is 0)", [(t[g][z] - t[r][z] - k * (t[g][w] - t[r][w]), 0.0, c(x)) for k, t, r, x in s])
print("\n== street zone, building-side rule added to the untargeted rules")
SIX = P.UNT + ["building_side"]
q = [(x, T["M"]) for x, T in R if x["n"]["R"] >= 500 and {"SM", "street_random", "random"} <= set(T["M"])]
b("street: best targeted - best of six untargeted", [(t[best(t, P.STREET, "R")]["R"], t[best(t, SIX, "R")]["R"], c(x)) for x, t in q])
b("street: random in zone - best of six untargeted", [(t["street_random"]["R"], t[best(t, SIX, "R")]["R"], c(x)) for x, t in q])
print("\n== whole block, original designs")
H = [r for r in json.loads((HERE.parent / "rules/rules_rows.json").read_text()) if r["held"]]
b("best found - best tier-1 rule", [(r["best"], r["J_best_tier1"], r["city"]) for r in H])
load = lambda k: [json.loads(Path(f).read_text()) for f in glob.glob(str(HERE / f"plantable_fix_out/{k}__*.json"))]
F = {(v["site"], v["tree"]): v for v in load("late")}
if len(F) == 332:
    print("\n== whole block on plantable ground, 09:00-18:00, first valid seed of the best of six rules")
    V = [v for v in F.values() if not v.get("skip")]
    print("largest difference between rescored and stored main cooling (K)", max(abs(np.mean(v[k]["steps"][:7]) - v[k]["A_stored"]) for v in V for k in ("GM", "rule")))
    for nm, sl in (("main window", slice(0, 7)), ("09:00-18:00", slice(0, 10)), ("last three steps", slice(7, 10))):
        b(f"plantable block, {nm}: greedy - best of six rules", [(np.mean(v["GM"]["steps"][sl]), np.mean(v["rule"]["steps"][sl]), city(v["site"])) for v in V])
G = {(v["site"], v["tree"]): v for v in load("day2")}
if G:
    print("\n== second day, rows matched by hour")
    B1 = {k: v for k, v in P.B1.items()}; RR = {tuple(r["k"]): r for r in H}
    off = {k for k, v in B1.items() if "day2_hours" in v and [h[11:] for h in v["hours"]] != [h[11:] for h in v["day2_hours"]]}
    print("conditions one hour off", len(off), "| rescored", len(off & set(G)), "| control conditions", len(set(G) - off))
    for k in set(G) - off: print("control", k, "largest difference (K)", max(abs(G[k]["B"][d][m] - B1[k]["scores"]["DAY2"][d][m]) for d in G[k]["B"] for m in "APR"))
    assert off <= set(G)
    sc = {k: (G[k]["B"] if k in off else v["scores"].get("DAY2")) for k, v in B1.items()}
    for tag, new in (("as first run", False), ("corrected", True)):
        for n, z, gr, L, rn in P.Zs:
            q = []
            for x in P.X:
                k = (x["site"], x["tree"]); s = sc[k] if new else B1[k]["scores"].get("DAY2"); r = x.get("best_" + z)
                if not s or gr not in s or not r: continue
                o = G[k]["off"] if new and k in off else x["off"].get("DAY2", {})
                r = s.get(r[0] + "_M") if r[1] else o.get(r[0])
                if r is not None: q.append((s[gr][z], r[z], c(x)))
            b(f"day 2 {tag}, {n}: optimization", q)
        for a_, b_ in (("BF", None), ("greedy", None), ("policy", "greedy")):
            q = []
            for k, v in B1.items():
                s = sc[k] if new else v["scores"].get("DAY2"); r = b_ or RR[k]["J_best_tier1_rule"]
                if s and r in s: q.append((s[a_]["A"], s[r]["A"], city(k[0])))
            b(f"day 2 {tag}, block: {a_} - {b_ or 'best tier-1 rule'}", q)
(HERE / "posthoc_v9_summary.json").write_text(json.dumps(S9, indent=1))
