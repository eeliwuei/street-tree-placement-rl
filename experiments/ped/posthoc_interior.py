"""Whole-zone designs counted only in the block interior (Sec. 4.3) and tree shares in the interior.
Run in experiments/ped after unpacking plantable_out.tar.gz and plantable2_out.tar.gz. Computed after the fixed analysis."""
import sys,io,contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()): import plantable2_analyze as Q
for n,z,gr,L,rn in Q.Zs:
    q=[]
    for x,T in Q.R:
        t=T['M']
        if gr in t and x['n'][z+'_in']>=500 and x['n'][z]>=500: q.append((t[gr][z+'_in'],t[Q.best(t,L,z)][z+'_in'],Q.city(x['site'])))
    r=Q.boot(*zip(*q),'x',show=False); print(n,r['n'],r['ratio'],r['win'])
import numpy as np
f = lambda p: np.mean([50 <= y < 250 and 50 <= x < 250 for y, x in p]); S, O = [], []
for x, T in Q.R:                                  # open-data blocks: 300 by 300 cells
    if not x['site'].startswith('g3_'): continue
    m = lambda g, n: np.mean([f(d['pos']) for d in x['designs'] if d['g'] == g and d['ok'] and d['d'] == n])
    if 'SM' in T['M']: S.append((m('M', 'SM'), m('M', Q.best(T['M'], Q.STREET, 'R'))))
    if all(k in T['O'] for k in ('greedy', 'rule', 'policy', 'BF')): O.append([m('O', k) for k in ('greedy', 'rule', 'policy', 'BF')])
print('interior share of trees: street greedy, best targeted rule', len(S), np.mean(S, 0).round(3)); print('original greedy, rule, policy, best found', len(O), np.mean(O, 0).round(3))
