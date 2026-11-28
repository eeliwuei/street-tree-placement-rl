# -*- coding: utf-8 -*-
"""The 15 E3 sites: one per fully held-out city (9) + 6 of the remaining held-out sites (fixed seed), each with
small and large trees -> 30 conditions (written to e3_configs.txt: python pick_e3.py > e3_configs.txt)."""
import json, re, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
reg = json.load(open(ROOT / "policy/registry_all_v3.json"))
city = lambda s: re.sub(r"^g3_", "", re.sub(r"_t\d+_\d+$", "", s))
roles = {}
for k, v in reg.items():
    roles.setdefault(city(k), set()).add(v.get("role"))
test = ["athens"] + sorted(k for k, v in reg.items() if v.get("role") == "test")
full = sorted({city(s) for s in test if "train" not in roles.get(city(s), set())})
pick = []
for c in full:
    ss = [s for s in test if city(s) == c]
    pick.append(ss[zlib.crc32(c.encode()) % len(ss)])
rest = sorted((s for s in test if city(s) not in full), key=lambda s: zlib.crc32(s.encode()))
seen = set()
for s_ in rest:                       # at most one site per city, 6 cities
    if city(s_) not in seen and len(seen) < 6:
        seen.add(city(s_)); pick.append(s_)
for s in pick:
    for t in ("small", "large"):
        print(s, t)
