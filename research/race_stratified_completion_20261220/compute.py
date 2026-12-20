from core import *
def totals(x):
 return dict(planned=len(x),unsupported=int((~x.supported).sum()),BH=int((x.q_bh<.05).sum()),BY=int((x.q_by<.05).sum()))
def consistency(groups):
 frames=[]
 for (d,r),(u,v,z) in groups.items():
  frames.append(pd.concat([z.rename(columns={'q':'mw_q','p':'mw_p','supported':'mw_supported'}),pd.DataFrame(welch(u,v))],axis=1))
 x=correct(pd.concat(frames,ignore_index=True))
 x['mw']=x.mw_q<.05;x['welch']=x.q_bh<.05;x['both']=x.mw&x.welch
 x['interpretable']=x.supported&(x.beta*x.hedges_g).abs().gt(0)
 x['same_sign']=x.interpretable&(x.beta*x.hedges_g>0)
 x['band']=pd.cut(x.case_n,[4,9,19,np.inf],labels=['5-9','10-19','20+'])
 save(x,'welch_all_9600')
 save(x.groupby(['mw','welch']).size().reset_index(name='keys'),'welch_discovery_overlap')
 out=[]
 for k in ['canonical_race','disease','anatomical_region','band']:
  for val,y in x.groupby(k,observed=True):
   out.append(dict(stratum=k,value=val,**totals(y),mw=y.mw.sum(),both=y.both.sum(),retention=y.both.sum()/max(1,y.mw.sum()) if y.mw.any() else np.nan,median_abs_g=y.hedges_g.abs().median(),mean_g=y.hedges_g.mean(),same=y.same_sign.sum(),direction_n=y.interpretable.sum()))
 save(pd.DataFrame(out),'welch_retention_by_stratum')
 dump('welch_consistency_summary',dict(**totals(x),both=int(x.both.sum()),MW_only=int((x.mw&~x.welch).sum()),Welch_only=int((x.welch&~x.mw).sum()),neither=int((~x.welch&~x.mw).sum()),same=int(x.same_sign.sum()),direction_n=int(x.interpretable.sum()),agreement=float((x.mw==x.welch).mean()),retention=float(x.both.sum()/x.mw.sum())))
def pairs(groups):
 frames=[]
 for d in sorted(set(k[0] for k in groups)):
  for i,j in itertools.combinations(sorted(k[1] for k in groups if k[0]==d),2):
   u,v,z=groups[d,i];a,b,w=groups[d,j]
   t=interaction([u,v,a,b]);reverse=interaction([a,b,u,v])
   np.testing.assert_allclose(t['p'],reverse['p']);np.testing.assert_allclose(t['beta'],-reverse['beta'])
   y=pd.DataFrame(t);y[F]=z[F]
   for l,h in [('A',z),('B',w)]:
    for k in ['canonical_race','case_mean','reference_mean','case_n','reference_n','q','hedges_g']:y[k+'_'+l]=h[k]
    y['contrast_'+l]=h.case_mean-h.reference_mean
   np.testing.assert_allclose(y.beta,y.contrast_B-y.contrast_A,atol=1e-12)
   frames.append(y)
 x=correct(pd.concat(frames,ignore_index=True));assert len(x)==1920 and x.disease.nunique()==10
 save(x,'interaction_all_planned')
 for k in ['bh','by']:save(x[x['q_'+k]<.05],'interaction_significant_'+k)
 save(x[['disease','canonical_race_A','canonical_race_B','case_n_A','reference_n_A','case_n_B','reference_n_B','df']].drop_duplicates(),'interaction_design_audit')
 save(x.sort_values('p').iloc[[0,1,len(x)//2,-1]],'interaction_examples')
 dump('interaction_summary',dict(**totals(x),pairs=len(frames),min_p=float(x.p.min()),min_q=float(x.q_bh.min())))
def detail(r,f,a):
 audit=r.groupby(['race','canonical_race'],dropna=False).size().reset_index(name='n')
 audit['included']=audit.canonical_race.notna()&(audit.n>=5);save(audit,'reference_detailed_cohort_audit')
 g=r[r.canonical_race.notna()].groupby('race')
 assert g.size().min()>=5 and g.size().sum()==5049 and len(g)==6
 y=r[r.canonical_race.notna()].melt(id_vars='race',value_vars=f,var_name='feature').groupby(['feature','race']).value.agg(n='size',mean='mean',sd='std',median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reset_index()
 y['iqr']=y.q75-y.q25;save(y,'reference_detailed_group_summaries')
 arrays=[u[f].values for _,u in g]
 H,p=st.kruskal(*arrays,axis=0)
 for j in [0,50,119]:
  ranks=st.rankdata(np.concatenate([u[:,j] for u in arrays]));n=len(ranks)
  np.testing.assert_allclose(H[j],(12*sum(len(t)*t.mean()**2 for t in np.split(ranks,np.cumsum(g.size())[:-1]))/(n*(n+1))-3*(n+1))/st.tiecorrect(ranks),atol=1e-9)
 x=correct(pd.DataFrame(dict(feature=f,H=H,p=p,supported=np.isfinite(p))))
 save(x,'reference_detailed_all_120')
 z=x.merge(a[['feature','H','p','q']],on='feature',suffixes=('','_broad'),validate='1:1')
 save(z,'reference_broad_detailed_comparison')
 dump('reference_detailed_summary',dict(**totals(x),images=5049,broad=104,both=int(((z.q<.05)&(z.q_bh<.05)).sum())))
if __name__=='__main__':
 groups,r,f,a=baseline()
 for name,fn,args in [('welch_consistency',consistency,[groups]),('interaction',pairs,[groups]),('reference_detailed',detail,[r,f,a])]:
  if not (D/(name+'_summary.json')).exists():fn(*args)
