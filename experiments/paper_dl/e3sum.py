# Paper-time recomputation from e3_out: means/medians/CIs, policy share of the best-known gain, win counts, HC traces.
import json,glob,sys,numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
rows=[json.load(open(f)) for f in sorted(glob.glob(str(ROOT/'experiments/e123/e3_out/*.json')))]
rows=[r for r in rows if r.get('done')]
print('n done',len(rows))
keys=['policy','PG','HC_ref','HC_policy','HC_PG']
rng=np.random.default_rng(0)
for k in keys:
    v=np.array([r[k]['A']/r['greedy_A_ref'] for r in rows])
    b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(4000)]
    print(k, round(v.mean(),4), np.round(np.percentile(b,[2.5,97.5]),4), 'median',round(np.median(v),4))
best=np.array([max(r[k]['A'] for k in keys)/r['greedy_A_ref'] for r in rows])
pol=np.array([r['policy']['A']/r['greedy_A_ref'] for r in rows])
print('best',best.mean().round(4),'pol/best',(pol/best).mean().round(4))
share=(pol-1)/(best-1); print('share med',np.median(share).round(3),'mean',share.mean().round(3))
for k in ['PG','HC_ref']:
    print('policy beats',k,sum(r['policy']['A']>r[k]['A'] for r in rows))
for t in ['small','large']:
    s=[r for r in rows if r['tree']==t]
    print(t,{k:round(np.mean([r[k]['A']/r['greedy_A_ref'] for r in s]),4) for k in keys})
for k in ['HC_ref','HC_policy','HC_PG']:
    tr=np.array([np.array(r[k]['trace'])/r['greedy_A_ref'] for r in rows])
    print(k,'trace len',tr.shape, {16*i:round(tr[:,i].mean(),4) for i in (0,6,12,18,19,24,25) if i<tr.shape[1]})
# evals for HC_ref to reach policy mean
tr=np.array([np.array(r['HC_ref']['trace'])/r['greedy_A_ref'] for r in rows]).mean(0)
print('HC_ref mean trace',np.round(tr,4))
print('n_evals',[r['n_evals'] for r in rows][:5], 'minutes mean',np.mean([r['minutes'] for r in rows]).round(1))
for r in rows:
    p=r['policy']['A']/r['greedy_A_ref']
    if p<1.0 or r['PG']['A']>r['policy']['A']*1.02: print(' notable',r['site'],r['tree'],round(p,4),'PG',round(r['PG']['A']/r['greedy_A_ref'],4))
