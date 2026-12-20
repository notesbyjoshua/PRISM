from core import *
import statsmodels.api as sm
a=np.arange(6.)[:,None];b=a*2
def test_welch():
 r=welch(a,b)
 assert np.isclose(r['beta'],-2.5) and np.isclose(r['df'],125/17)
 assert welch(a,a*0)['supported']
 assert welch(a*0,a*0)['p']==1
def test_model():
 arr=[a,b,b+4,a]
 x=np.repeat([[1,1,0,0],[1,0,0,0],[1,1,1,1],[1,0,1,0]],6,axis=0)
 m=sm.OLS(np.vstack(arr),x).fit(cov_type='HC3',use_t=True)
 r=interaction(arr)
 for k,y in zip(['beta','se','p'],[m.params,m.bse,m.pvalues]):assert np.isclose(r[k],y[-1])
 assert interaction(arr[2:]+arr[:2])['beta']==-r['beta']
 assert interaction([a,b,a,b])['p']==1 and interaction([a[:1],b,a,b]) is None
def test_adjust():
 assert np.allclose(adj([.01,.03,.9]),[.03,.045,.9])
 assert np.all(adj([.01,.03,.9],'by')>=adj([.01,.03,.9]))
def test_kw():
 assert np.isclose(st.kruskal([1,2],[3,4]).statistic,2.4)
def test_crosswalk():
 assert c.map_group('Indian','FairFace')=='Asian' and c.map_group('Latino_Hispanic','FairFace') is None
def test_distinct_corrections():
 x=correct(pd.DataFrame({"p":[.02,.8]}))
 verify(x)
 assert x.q_bh.iloc[0]<.05<x.q_by.iloc[0]
