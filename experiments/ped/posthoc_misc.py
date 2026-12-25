"""Best single targeted designs, filled-up rules, shares of block cooling, values of Fig. 4.
Run in experiments/ped after unpacking plantable_out.tar.gz and plantable2_out.tar.gz. Computed after the fixed analysis."""
import sys,io,contextlib,json,glob
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    import plantable2_analyze as Q
import numpy as np
Zs=Q.Zs; T=lambda x,g:Q.table(x,g)
q3=lambda r:"%.3f (%.3f-%.3f)"%tuple(r['ratio'])
for n,z,gr,L,rn in Zs:
  for g,zz in (("M",z),("I",z+"_in")):
    a=[];w=[];gm=[]
    for x,t in Q.R:
        t=t[g]
        if gr not in t or rn not in t or 'random' not in t or x['n'][zz]<500: continue
        s=[d[zz] for d in x['designs'] if d['g']==g and d['ok'] and d['d'] in L]
        a.append((t[gr][zz],max(s),Q.city(x['site'])))
        b=t[Q.best(t,L,zz)][zz]; w.append(t[gr][zz]>b)
        if 'GM' in t: gm.append((t['GM'][zz],b,Q.city(x['site'])))
    r=Q.boot(*zip(*a),'x',show=False); print(n,g,'greedy vs best single targeted design',q3(r),r['diff'],'| wins',sum(w),len(w))
    r=Q.boot(*zip(*gm),'x',show=False); print('   whole-block greedy vs best targeted',q3(r),len(gm))
  # fills
  f=[any(d['fill'] for d in x['designs'] if d['g']=='M' and d['d'] in L) for x in Q.X]; print(n,'conditions with any filled tree',sum(f))
  f={k:sum(any(d['fill'] for d in x['designs'] if d['g']=='M' and d['d']==k) for x in Q.X) for k in L}; print(f)
  # main settings, first seed
  q=[]
  for x in Q.X:
    k=x.get('best_'+z); 
    if not k: continue
    d=[d for d in x['designs'] if d['g']=='M' and d['d']==k[0] and d['ok']][0]; g=[d for d in x['designs'] if d['g']=='M' and d['d']==gr and d['ok']]
    if g: q.append((g[0][z],d[z],Q.city(x['site'])))
  r=Q.boot(*zip(*q),'x',show=False); print(n,'first seed main',q3(r),r['n'])
# invalid
for g in 'MI':
    tot=sum(1 for x in Q.X for d in x['designs'] if d['g']==g); bad=sum(1 for x in Q.X for d in x['designs'] if d['g']==g and not d['ok']); print(g,tot,bad)
# trunks outside zone not available; tables of means with CIs for figure
def ci(v,c):
    c=np.array(c);v=np.array(v);U=sorted(set(c));dr=np.random.default_rng(0).integers(0,len(U),(10000,len(U)));s=np.array([v[c==u].sum() for u in U])[dr].sum(1);m=np.array([(c==u).sum() for u in U])[dr].sum(1);return [len(v),float(v.mean())]+[float(a) for a in np.percentile(s/m,[2.5,97.5])]
J={}
keys=['GM','ZM','SM']+Q.UNT+Q.STREET+Q.FRONT
SIX=Q.UNT+['building_side']
for z in 'ARP':
  for k in keys:
    v=[(t['M'][k][z],Q.city(x['site'])) for x,t in Q.R if k in t['M'] and t['M'][k].get(z) is not None and x['n'][z]>=(500 if z!='A' else 0)]; J[f'{k}_{z}']=ci(*zip(*v))
  for nm,L in (('bestS',Q.STREET),('bestF',Q.FRONT),('bestU',Q.UNT)):
    own={'bestS':'R','bestF':'P','bestU':z}[nm]
    v=[]
    for x,t in Q.R:
      t=t['M'];b=Q.best(t,L,own)
      if b and x['n'][own]>=500 and x['n'][z]: v.append((t[b][z],Q.city(x['site'])))
    J[f'{nm}_{z}']=ci(*zip(*v))
json.dump(J,open('plantable_cooling.json','w'),indent=0)
for k in ('bestS_A','bestS_R','bestF_A','bestF_P','bestU_A','bestU_R','bestU_P','GM_R','GM_P','SM_R','ZM_P','street_random_R','front_random_P','random_R','random_P'): print(k,np.round(J[k],3))
# outside zone with aimed: block shares
for n,z,gr,L,rn in Zs:
  for g,A in (('M','A'),('I','A_in')):
    v=[(t[g][gr][A],t[g][Q.best(t[g],L,z if g=='M' else z+'_in')][A],t[g]['GM'][A],Q.city(x['site'])) for x,t in Q.R if gr in t[g] and 'GM' in t[g] and Q.best(t[g],L,z)]
    a,b,c,d=zip(*v); print(n,g,'block kept greedy',q3(Q.boot(a,c,d,'x',show=False)),'rule',q3(Q.boot(b,c,d,'x',show=False)))
# zone aimed gives, in walkable: whole
S=json.load(open('plantable2_summary.json'))
