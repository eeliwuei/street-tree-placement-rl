# Paper-time check from f3_features.jsonl: losses per tree size, minima under V0/ISO, held-out city counts.
import json,re,collections,sys,numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
F=[json.loads(l) for l in open(ROOT/'experiments/e123/f3_features.jsonl')]
for t in ['small','large']:
    s=[f for f in F if f['tree']==t]
    r=np.array([f['ratio_V0'] for f in s])
    print(t,len(s),'lose',int((r<1).sum()),'min',r.min().round(4),'ISO min',min(f['ratio_ISO'] for f in s))
city=lambda s: re.sub(r"^g3_","",re.sub(r"_t\d+_\d+$","",s))
c=collections.Counter(city(f['site']) for f in F); print('heldout cities',len(c)); print(dict(c))
# registry split
reg=json.load(open(ROOT/'policy/registry_all_v3.json'))
print(type(reg), (list(reg.keys())[:5] if isinstance(reg,dict) else reg[:2]))
