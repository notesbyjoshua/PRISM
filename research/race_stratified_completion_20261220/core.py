from freeze import *
import sys,itertools
sys.path.insert(0,'revision_results/race_stratified_20261115')
import common as c
import numpy as np,pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests
K=['disease','canonical_race','feature'];F=['disease','feature'];G=['disease','anatomical_region']
def read(p): return pd.read_csv(p,float_precision='round_trip')
def get(pattern): 
 p,=L.glob(pattern+'.csv');return read(p)
def save(x,n):x.to_csv(D/(n+'.csv'),index=False)
def adj(p,method='bh'):
 p=np.asarray(p,float)
 q=st.false_discovery_control(p,method=method)
 np.testing.assert_allclose(q,multipletests(p,method='fdr_'+method)[1],atol=1e-12)
 return q
def verify(x,a='q_bh',b='q_by'):
 for k,m in [(a,'bh'),(b,'by')]:
  if k:np.testing.assert_allclose(x[k],adj(x.p,m),atol=1e-12)
def correct(x):
 for m in ['bh','by']:x['q_'+m]=adj(x.p,m)
 return x
def interval(b,se,df):
 ok=(se>0)&np.isfinite(se)&np.isfinite(df)&(df>0)
 t=b/np.where(ok,se,np.nan);delta=st.t.ppf(.975,df)*se
 return dict(beta=b,se=se,df=df,t=t,lower=np.where(ok,b-delta,np.nan),upper=np.where(ok,b+delta,np.nan),p=np.where(ok,2*st.t.sf(abs(t),df),1.),supported=ok)
def interaction(arr):
 n=np.array(list(map(len,arr)))
 if min(n)<2:return None
 means=np.array([x.mean(0) for x in arr])
 return interval((means[2]-means[3])-(means[0]-means[1]),np.sqrt(sum(x.var(0,ddof=1)/(len(x)-1) for x in arr)),n.sum()-4)
def welch(a,b):
 r=st.ttest_ind(a,b,equal_var=False)
 v=a.var(0,ddof=1)/len(a);w=b.var(0,ddof=1)/len(b)
 with np.errstate(invalid='ignore',divide='ignore'):
  out=interval(a.mean(0)-b.mean(0),np.sqrt(v+w),(v+w)**2/(v*v/(len(a)-1)+w*w/(len(b)-1)))
 ok=out['supported']
 for k,y in [('p',r.pvalue),('df',r.df),('lower',r.confidence_interval().low),('upper',r.confidence_interval().high)]:
  np.testing.assert_allclose(out[k][ok],y[ok],atol=1e-11)
 out['p']=np.where(ok,r.pvalue,1.)
 return out
def baseline():
 m=json.load(open(B/'statistics_manifest.json'));h=json.load(open(D/'before.json'))
 assert all(h[p]==v for p,v in m['source_sha256'].items())
 d,r,f,defs,audit,_=c.load_sources()
 assert f==read(B/'exact_120_feature_definitions.csv').feature.tolist()==m['features']
 cells=c.cohort_counts(d).query('eligible')[K[:2]]
 d=d.merge(cells,validate='m:1')
 sel=read(B/'PRIVATE_reference_selection.csv')
 s=r.merge(sel,on=['file','image_sha256','race','canonical_race'],validate='1:1')
 assert len(d)==d.patient_id.nunique()==736 and len(cells)==80 and d.disease.nunique()==67
 assert len(sel)==len(s)==889 and s.canonical_race.value_counts().to_dict()==dict(African=52,Asian=190,European=647)
 assert r.image_sha256.is_unique and not set(r.image_sha256)&set(d.image_sha256)
 x=read(B/'primary_all_tests.csv');a=read(B/'analysis_A_all_120.csv')
 assert len(x)==9600 and not x.duplicated(K).any() and x.supported.all() and set(a.feature)==set(f)
 verify(x,'q',None);verify(a,'q',None);x['mw_by']=adj(x.p,'by')
 assert ((x.q<.05).sum(),(x.mw_by<.05).sum(),(a.q<.05).sum())==(982,249,104)
 groups={}
 for k,z in x.groupby(K[:2]):
  u=d[(d.disease==k[0])&(d.canonical_race==k[1])][f].values
  v=s[s.canonical_race==k[1]][f].values
  z=z.set_index('feature').loc[f].reset_index()
  for j,y in [('case',u),('reference',v)]:
   assert np.isfinite(y).all() and (z[j+'_n']==len(y)).all()
   np.testing.assert_allclose(z[j+'_mean'],y.mean(0),atol=1e-12)
   np.testing.assert_allclose(z[j+'_sd'],y.std(0,ddof=1),atol=1e-12)
  groups[k]=(u,v,z)
 for k,z in r.groupby('canonical_race'):
  assert (a[k+'_n']==len(z)).all()
  np.testing.assert_allclose(a.set_index('feature').loc[f,k+'_mean'],z[f].mean(),atol=1e-12)
 dump('NEW_STUDY_MANIFEST',dict(id='PRISM_RACE_STRATIFIED_20261115',patients=len(d),syndromes=67,cells=len(groups),reference_paths=len(s),audit=audit,source=m['source_sha256'],features=f))
 return groups,r,f,a
if __name__=='__main__': baseline();print('baseline PASS')
