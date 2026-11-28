# -*- coding: utf-8 -*-
"""Data split for round 0 of expert iteration (ExIt), fixed once.
held_out = the original 332 held-out conditions (registry role=test + athens); unseen = the 9 cities that occur
only in the held-out set.
val = 5 whole training cities drawn at random (seed 0; bilbao excluded because it has 40 sites) -> 80 conditions;
used only for model selection.
imit = all other training conditions (including the 4 default sites). Writes split_v1.json and prints its sha256."""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
P = ROOT / "policy"
reg = json.loads((P / "registry_all_v3.json").read_text())
city = lambda k: re.sub(r"_t\d{4}_\d{4}$", "", k)
DEF_TRAIN, DEF_TEST = ["jarntorget", "kronhuset", "bilbao_w1", "bilbao_w2"], ["athens"]
train_sites = DEF_TRAIN + [k for k, v in reg.items() if v["role"] == "train"]
test_sites = DEF_TEST + [k for k, v in reg.items() if v["role"] == "test"]
cities = sorted({city(k) for k in train_sites if k not in DEF_TRAIN and city(k) != "bilbao"})
val_cities = sorted(np.random.default_rng(0).choice(cities, 5, replace=False).tolist())
T = ("small", "large")
val = [[s, t] for s in train_sites if city(s) in val_cities and s not in DEF_TRAIN for t in T]
imit = [[s, t] for s in train_sites for t in T if [s, t] not in val]
UNSEEN = {"athens", "g3_baghdad", "g3_buenosaires", "g3_istanbul", "g3_kinshasa", "g3_lima", "g3_manila", "g3_montreal", "g3_nairobi"}
held = [[s, t] for s in test_sites for t in T]
out = {"val_cities": val_cities, "val": val, "imit": imit, "held_out": held,
       "unseen": [k for k in held if city(k[0]) in UNSEEN], "seen": [k for k in held if city(k[0]) not in UNSEEN]}
assert not ({tuple(k) for k in val} & {tuple(k) for k in imit}) and not ({tuple(k) for k in held} & {tuple(k) for k in imit + val})
f = Path(__file__).resolve().parent / "split_v1.json"
f.write_text(json.dumps(out, indent=0))
print({k: len(v) for k, v in out.items()}, "sha256", hashlib.sha256(f.read_bytes()).hexdigest()[:16])
