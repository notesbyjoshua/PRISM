from ledger import *
x=local('candidate_evidence_ledger')
t=get('targeted_patient*/target_loo_summary').rename(columns={'category':'canonical_race'})
lookup={s.split('__')[0]:s for s in x.disease.unique()};assert len(lookup)==x.disease.nunique()
t['disease']=t.disease.map(lookup)
z=t.merge(x,on=K,validate='1:1');assert len(z)==6
np.testing.assert_allclose(z.original_g,z.hedges_g);np.testing.assert_allclose(z.original_q,z.mw_q)
x=add(x,t,K,'cell_LOO_')
save(x,'candidate_evidence_ledger')
y=local('candidate_detail')
save(x[np.asarray(flag(x,keys(y,K),K))|x.cell_LOO_n.notna()|(x.disease.str.startswith('WILLIAMS')&x.feature.eq('lower_vermilion_height')&x.canonical_race.eq('Asian'))],'candidate_detail')
q=get('race_stratified_pitch_sensitivity/repetition_summary')
assert len(q)==2000 and not q.duplicated(['arm','repetition']).any() and q.supported_tests.eq(2760).all()
assert sorted(q.discoveries.gt(0).groupby(q.arm).sum())==[7,229]
assert len(get('race_stratified_sensitivity/fairface_placebo_summary'))==1000
for p in ['race_stratified_pitch_sensitivity/validation_report','race_stratified_sensitivity/validation_summary','stratified_case_reference_van_elteren_20261206/verification','race_stratified_20261115/validation_summary']:
 assert json.load(open(L/(p+'.json')))['status']=='PASS'
for n in ['interaction_all_planned','welch_all_9600','reference_detailed_all_120']:
 z=local(n);verify(z);print(n,int((z.q_bh<.05).sum()),int((z.q_by<.05).sum()))
h=json.load(open(D/'before.json'));checks={}
for pattern in ['anatomical*/provenance','van*06/provenance','regional*/provenance','race_stratified_liter*/review_manifest','stratified_case*/provenance']:
 p,=L.glob(pattern+'.json')
 for k,v in json.load(open(p)).items():
  if k.endswith('_sha256') and isinstance(v,dict):
   errors=[]
   for name,expected in v.items():
    f=P(name)
    if f.is_absolute():f=f.relative_to(P.cwd())
    if k=='code_sha256' and len(f.parts)==1:f=P('research')/p.parent.name.rsplit('_',1)[0]/f
    if not f.is_file():f=p.parent/f
    if h.get(str(f))!=expected and (not f.is_file() or sha(f)!=expected):errors.append(name)
   checks[pattern+' '+k]=[len(v),errors]
   print(pattern,k,len(v),len(errors),errors[:1])
assert h['research/van_elteren_discovery_review/run.py']==json.load(open(next(L.glob('van*06/provenance.json'))))['code_sha256']
assert not any(z[1] for z in checks.values())
dump('reused_hash_audit',checks)
