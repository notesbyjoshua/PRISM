from core import *
x=get('race_stratified_sensitivity/gmdb_permutation_aggregate')
m=read(B/'primary_all_tests.csv')
d=c.load_sources()[0]
assert d.patient_id.is_unique
x=x.merge(m[K+['case_n','hedges_g','q','p']],on=K,validate='m:1')
assert len(x)==19200 and (x.case_n==x.n_case).all() and (x.B==100000).all()
np.testing.assert_allclose(x.main_g,x.hedges_g);np.testing.assert_allclose(x.main_q,x.q)
for (s,r),g in x.groupby(K[:2]):
 other=d[(d.canonical_race==r)&(d.disease!=s)]
 assert (g.n_other==len(other)).all() and not other.disease.eq(s).any()
out={}
for k,g in x.groupby('null_specification'):
 assert len(g)==9600 and not g.duplicated(K).any()
 b=g.B;n=g.exceedances;alpha=.05/(2*len(g))
 p=np.where(g.supported,(n+1)/(b+1),1.)
 np.testing.assert_allclose(g.p_empirical_permutation,p)
 np.testing.assert_allclose(g.q_global_BH_empirical,adj(p))
 x.loc[g.index,'q_by']=adj(p,'by')
 for l,z in [('lower',np.where(n==0,0,st.beta.ppf(alpha,n,b-n+1))),('upper',np.where(n==b,1,st.beta.ppf(1-alpha,n+1,b-n)))]:
  v=np.where(g.supported,(1+b*z)/(1+b),1.)
  x.loc[g.index,'p_MC_'+l]=v
  np.testing.assert_allclose(adj(v),g['q_MC_simultaneous_'+l],atol=1e-12)
 y=g[g.supported & (g.main_g*g.observed_hedges_g).abs().gt(0)]
 same=y.main_g*y.observed_hedges_g>0
 out[k]=dict(supported=int(g.supported.sum()),direction_n=len(y),same=int(same.sum()),pearson_g=y.main_g.corr(y.observed_hedges_g),BH=int((g.q_global_BH_empirical<.05).sum()),upper_BH=int((g.q_MC_simultaneous_upper<.05).sum()),ambiguous=int(g.MC_FDR_decision_ambiguous.sum()),same_overlap=int((same&(y.main_q<.05)&(y.q_global_BH_empirical<.05)).sum()))
save(x,'within_gmdb_overlap_all_keys');dump('within_gmdb_summary',out);print(out)
