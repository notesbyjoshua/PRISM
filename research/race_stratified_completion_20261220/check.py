from compute import *
for n,s in [('welch_all_9600','welch_consistency'),('interaction_all_planned','interaction'),('reference_detailed_all_120','reference_detailed')]:
 x=read(D/(n+'.csv'));correct(x);verify(x);save(x,n)
 if n.startswith('interaction'):
  save(x[x.q_by<.05],'interaction_significant_by');save(x[x.q_bh<.05],'interaction_significant_bh')
  save(x.sort_values('p').iloc[[0,1,len(x)//2,-1]],'interaction_examples')
 if n.startswith('reference'):
  z=read(D/'reference_broad_detailed_comparison.csv');assert z.feature.equals(x.feature);z['q_by']=x.q_by;save(z,'reference_broad_detailed_comparison')
 if n.startswith('welch'):
  z=read(D/'welch_retention_by_stratum.csv')
  z['BY']=[int(((x[row.stratum]==row.value)&(x.q_by<.05)).sum()) for row in z.itertuples()];save(z,'welch_retention_by_stratum')
 print(n,totals(x))
 dump(s+'_summary',{**json.load(open(D/(s+'_summary.json'))),**totals(x)})
