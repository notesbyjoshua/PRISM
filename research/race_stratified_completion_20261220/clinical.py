from core import *
sys.path.insert(0,'research/race_stratified_literature_20261115')
import audit as au
lit=L/'race_stratified_literature_20261115'
src=lit/'public_sources'
def keys(x,k=F):return set(x[k].itertuples(index=False,name=None))
def flag(x,s,k=F):return [z in s for z in x[k].itertuples(index=False,name=None)]
def datasets():
 m=read(B/'primary_all_tests.csv');m['mw_by']=adj(m.p,'by')
 v=get('stratified_case*/primary_all_tests');vs=get('stratified_case*/sensitivity_all_tests')
 r=get('anatomical*/all_region_tests');a=get('anatomical*/primary_feature_contributions')
 for y in [v,vs]:
  assert len(y)==len(keys(y))==8040 and keys(y)==keys(m);verify(y)
 for _,y in r.groupby(['mode','statistic']):
  assert len(y)==len(keys(y,G))==469;verify(y)
 r=r.query("statistic=='mean_square' and mode=='primary' and q_bh<0.05")
 mw=keys(m[m.q<.05]);ve=keys(v[v.q_bh<.05])
 assert (len(mw),len(ve),len(mw&ve),len(r))==(891,960,812,234)
 assert (v.q_by<.05).sum()==299 and (r.q_by<.05).sum()==118
 assert len(a)==len(keys(a))==8040 and keys(a)==keys(v)
 only=keys(r,G)-keys(a[flag(a,mw|ve)],G)
 top=a[flag(a,only,G)].sort_values(['contribution_share','feature'],ascending=[False,True]).drop_duplicates(G)
 assert len(top)==17
 multi=get('van*06/all_95_candidates')
 single=v[flag(v,ve-mw-keys(multi))]
 assert len(single)==53 and single.eligible_demographic_groups.eq(1).all() and len(multi)==95 and keys(multi)<=ve-mw
 return m,v,vs,r,a,top,multi,single
def run():
 m,v,vs,r,a,top,multi,single=datasets()
 old=get('race_stratified_liter*/all_982*')
 assert len(old)==982 and keys(old,K)==keys(m[m.q<.05],K)
 for name,item in json.load(open(src/'download_manifest.json')).items():assert sha(src/name)==item['sha256']
 versions=json.load(open(lit/'annotation_screen_summary.json'))
 assert [versions[k+'_version'] for k in ['HPO_ontology','HPO_annotation','Orphadata']]==['2026-09-01','2026-09-02','2026-06-23']
 terms,_,anc=au.ontology(src/'hp.obo');ann=au.annotation_tables(src)
 mapping=pd.read_csv(lit/'feature_to_clinical_trait_mapping.csv',keep_default_na=False)
 assert len(mapping)==mapping.feature.nunique()==120
 ids=pd.read_csv(lit/'disease_identity_and_source_coverage.csv',keep_default_na=False)
 missing=set(m.disease)-set(ids.disease)
 if missing:ids=pd.concat([ids,au.disease_mapping(missing,ann,au.nomenclature(src/'orphanet_nomenclature.xml'))])
 assert ids.disease.is_unique
 save(ids,'diagnosis_crosswalk')
 ann=pd.concat([ann,au.supplementary_annotations()],ignore_index=True).fillna('')
 def screen(x):
  results=[];evidence=[]
  for row in x.itertuples():
   dx=ids[ids.disease==row.disease].iloc[0];rule=mapping[mapping.feature==row.feature].iloc[0]
   expected=json.loads(rule.expected_trait_directions);related=set(rule.related_nondirectional_terms.split('|'))-{''}
   records=ann[ann.disease_id.isin(dx.disease_ids.split('|'))]
   signs=set();labels=set();neg=False
   for e in records.itertuples():
    for t in (set(expected)|related)&set(anc(e.term_id)):
     evidence.append(dict(disease=row.disease,feature=row.feature,disease_id=e.disease_id,annotated_term_id=e.term_id,annotated_term=terms.get(e.term_id,{}).get('name',''),mapped_trait_id=t,mapped_trait=terms[t]['name'],negated=e.negated,source=e.source,reference=e.reference,source_url=getattr(e,'source_url',''),expected_direction=expected.get(t,0)))
     if e.negated:neg=True;continue
     labels.add(t+' '+terms[t]['name'])
     if t in expected:signs.add(int(expected[t]))
   if dx.scope_unresolved or not dx.disease_ids:status='diagnosis_scope_unresolved'
   elif not len(records):status='no_exact_scope_annotation_coverage'
   elif len(signs)>1:status='heterogeneous_reported_trait_directions'
   elif signs and row.rank_delta==0:status='zero_rank_contrast'
   elif signs:status='directionally_related_support' if np.sign(row.rank_delta) in signs else 'potential_relative_direction_mismatch'
   elif labels:status='related_trait_not_directionally_comparable'
   elif neg:status='only_negated_related_annotation'
   elif not expected:status='measurement_construct_not_directionally_mapped'
   else:status='not_identified_in_reviewed_annotation_catalogs'
   results.append(dict(disease=row.disease,feature=row.feature,literature_status=status,mapped_disease_ids=dx.disease_ids,clinical_comparability=rule.relation,comparability_note=rule.clinical_comparability_note,traits=' | '.join(sorted(labels)),expected_relative_signs=str(sorted(signs)),diagnosis_scope_note=dx.scope_note))
  return x.merge(pd.DataFrame(results),on=F,validate='1:1'),pd.DataFrame(evidence)
 new,e=screen(single);reg,er=screen(top)
 reg['scope']='Descriptive leading Z squared contributor only. No feature discovery or regional direction.'
 reg=reg.rename(columns={'literature_status':'contributor_status'})
 reg['regional_evidence']=np.where(reg.traits.fillna('').ne('')&~reg.contributor_status.str.contains('unresolved'),'indirect via leading measure','uncertain regional correspondence')
 save(reg,'regional_annotation_review')
 new['method']='VE single only';old['method']='MW';multi['method']='VE multi only'
 multi=multi.rename(columns={'clinical_class':'literature_status','disease_ids':'mapped_disease_ids'})
 cross={'directionally_related_support':1,'potential_relative_direction_mismatch':2,'related_trait_not_directionally_comparable':3,'Broader or indirectly documented':3,'Quantitative extension of a known phenotype':3,'not_identified_in_reviewed_annotation_catalogs':4}
 x=pd.concat([old,multi,new],ignore_index=True)
 x['class_id']=x.literature_status.map(cross).fillna(5).astype(int)
 x['set']=np.where(flag(x,keys(v[v.q_bh<.05])),np.where(x.method=='MW','shared','VE only'),'MW only')
 x['direction_basis']=np.where(x.method=='MW','g','rank_delta')
 x['observed_sign']=np.sign(x.hedges_g.where(x.method=='MW',x.rank_delta))
 x['scope_note']='Catalog + existing targeted sources only. No new full text. See clinical_source_registry and original notes.'
 x=x.drop(columns=['q_bh','q_by','mw_by'],errors='ignore').merge(v[F+['q_bh','q_by','direction_pattern']].rename(columns={'q_bh':'ve_bh','q_by':'ve_by','direction_pattern':'ve_pattern'}),on=F,validate='m:1').merge(m[K+['mw_by']],on=K,how='left',validate='m:1')
 assert len(keys(x))==1039 and len(x)==1130
 save(x,'feature_annotation_consolidated');save(x[x.method=='VE single only'],'feature_annotation_audit_new_rows')
 save(x[['literature_status','class_id']].drop_duplicates(),'annotation_mapping_crosswalk')
 save(x.groupby(['method','set','class_id','literature_status']).size().reset_index(name='records'),'annotation_summary_by_method')
 sources=[get('race_stratified_liter*/matched_annotation_evidence'),get('van*06/clinical_annotation_evidence'),e,er,get('race_stratified_liter*/targeted_narrative_source_registry')]
 for t,l in zip(sources,['MW','VE multi','VE single','regional contributor','prior narrative']):t['review_scope']=l
 save(pd.concat(sources,ignore_index=True),'clinical_source_registry')
 print(pd.crosstab(x.method,x.class_id));print(reg.regional_evidence.value_counts())
if __name__=='__main__':run()
