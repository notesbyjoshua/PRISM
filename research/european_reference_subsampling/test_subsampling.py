import importlib.util
from pathlib import Path
import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests
s=importlib.util.spec_from_file_location('eu_run',Path(__file__).with_name('run.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
@pytest.mark.parametrize('n',[300,450,550,647])
def test_samples(n):
 a=m.draw(n,0);assert len(a)==len(set(a))==n
 np.testing.assert_array_equal(a,m.draw(n,0))
 assert set(a).issubset(range(647))
 if n==647:assert set(a)==set(range(647))
def test_global_family():
 p=np.ones(9600);p[:120]=np.linspace(.00001,.01,120);frozen=p[120:].copy()
 q=m.core.bh(p);np.testing.assert_allclose(q,multipletests(p,method='fdr_bh')[1]);np.testing.assert_array_equal(p[120:],frozen)
def test_stability_boundary():
 g=np.ones((1000,2));q=np.ones((1000,2));q[:800,0]=.01;q[:799,1]=.01
 _,_,stable=m.stability(g,q,np.ones(2));np.testing.assert_array_equal(stable,[True,False])
 g[:51,0]=-1
 assert not m.stability(g,q,np.ones(2))[2][0]
