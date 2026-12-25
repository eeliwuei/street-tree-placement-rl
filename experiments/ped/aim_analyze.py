"""Analysis of aim_robust.py as fixed in aim_PROTOCOL.md (written before any output was read).
    python aim_analyze.py > aim_report.txt"""
import contextlib, glob, io, json
from pathlib import Path
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import plantable2_analyze as P
HERE = Path(__file__).resolve().parent; load = lambda d: {(v["site"], v["tree"]): v for v in (json.loads(Path(f).read_text()) for f in glob.glob(str(HERE / d)))}
A, F = load("aim_out/*.json"), load("plantable_fix_out/day2__*.json"); S = {}
print(len(A), "conditions,", len(glob.glob(str(HERE / "aim_out/*.err"))), "errors")
err = [0.0]
for k, a in A.items():
    for st, sc in a["scores"].items():
        B = (F[k]["B"] if st == "DAY2" and k in F else P.B1[k]["scores"].get(st, {}))
        for g in ("SM", "ZM"):
            if g in sc and g in B:
                for z in "RP":
                    for w in (("all", "late") if st == "LATE" else (None,)):
                        x, y = (sc[g][w][z], B[g][w][z]) if w else (sc[g][z], B[g][z])
                        if x is not None: err.append(abs(x - y))
    for z, v in a["interior"].items():
        c = next(d for x in P.X if (x["site"], x["tree"]) == k for d in x["designs"] if d["g"] == "I" and d["d"] == {"R": "SM", "P": "ZM"}[z]); err.append(abs(v["zone"][z + "_in"] - c[z + "_in"]))
print("check: largest difference from stored values (K)", max(err), "over", len(err) - 1)
T = {(x["site"], x["tree"]): (x, t["M"]) for x, t in P.R}


def show(name, q):
    S[name] = P.boot([v[0] for v in q], [v[1] for v in q], [v[2] for v in q], name); print(f"{'':20s}part > zone in {sum(v[0] > v[1] for v in q)} of {len(q)}")


for n, z, (g, gw), rn in (("street", "R", ("SM", "SWM"), "street_random"), ("frontage", "P", ("ZM", "ZWM"), "front_random")):
    w = z + "w"; keys = [k for k, (x, t) in T.items() if x["n"][w] >= 500 and {g, gw, rn, "random"} <= set(t)]
    show(f"{n} main", [(T[k][1][gw][w], T[k][1][g][w], P.city(k[0])) for k in keys])
    show(f"{n} interior designs", [(v["part"][w + "_in"], v["zone"][w + "_in"], P.city(k[0])) for k, a in A.items() for v in [a["interior"].get(z)] if v and a["n"][w + "_in"] >= 500])
    for st, sub in (("T30", None), ("ISO", None), ("HALF", None), ("DAY2", None), ("LATE", "all"), ("LATE", "late")):
        q = [(s[gw], s[g], P.city(k[0])) for k in keys for s in [A[k]["scores"].get(st)] if s and g in s and gw in s]
        show(f"{n} {st}{':' + sub if sub else ''}", [((a[sub] if sub else a)[w], (b[sub] if sub else b)[w], c) for a, b, c in q])
(HERE / "aim_summary.json").write_text(json.dumps(S, indent=1))
