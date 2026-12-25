"""Three steps, aiming against placement from both baselines (Table 4).
Run in experiments/ped after unpacking plantable_out.tar.gz and plantable2_out.tar.gz. Computed after the fixed analysis."""
import sys,io,contextlib,json
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()): import plantable2_analyze as Q
import numpy as np
g=lambda v:"%.3f (%.3f to %.3f)"%tuple(v)
for n,z,gr0,L,rn in Q.Zs:
  for lab,gg,m,gr in (('main','M',z,gr0),('interior','I',z+'_in',gr0),('walk','M',z+'w','SWM' if z=='R' else 'ZWM')):
    q=[]
    for x,T in Q.R:
        t=T[gg]
        if x['n'][m]<500 or gr not in t or rn not in t or 'random' not in t: continue
        q.append((t[gr][m],t[Q.best(t,L,m)][m],t[rn][m],t['random'][m],t[Q.best(t,Q.UNT,m)][m],Q.city(x['site'])))
    G,B,N,A,U=(np.array([v[i] for v in q]) for i in range(5)); C=[v[5] for v in q]
    print(n,lab,len(q),'means A U N B G',*np.round([A.mean(),U.mean(),N.mean(),B.mean(),G.mean()],3))
    for nm,a,b in (('aim',N,A),('aim vs untargeted',N,U),('skill',B,N),('opt',G,B),('place',G,N),('aim-place',N-A,G-N),('aimU-place',N-U,G-N)):
        r=Q.boot(a,b,C,'x',show=False); print('   ',nm,g(r['diff']),'med %.3f win %.2f'%(r['median_diff'],r['win']))
