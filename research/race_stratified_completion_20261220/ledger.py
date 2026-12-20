from clinical import *
def local(n):return read(D/(n+'.csv'))
def add(x,z,k,prefix):
 return x.merge(z.rename(columns={a:prefix+a for a in z if a not in k}),on=k,how='left',validate='m:1')
def run():
 m,v,vs,r,a,top,multi,single=datasets()
 x=local('welch_all_9600').rename(columns={'anatomical_region':'source_region','q_bh':'welch_bh','q_by':'welch_by','p':'welch_p'})
 x=x.merge(a[F+['anatomical_region','contribution_share']],on=F,validate='m:1')
 for z,l in [(v,'VE_'),(vs,'VE_sex_')]:x=add(x,z[F+['p','q_bh','q_by','rank_delta','case_n','reference_n','direction_pattern']],F,l)
 reg=get('anatomical*/all_region_tests').query("statistic=='mean_square'")
 for mode,y in reg.groupby('mode'):x=add(x,y[G+['p','q_bh','q_by','mc_bh_borderline']],G,'region_'+mode+'_')
 x['regional_only_lead']=flag(x,keys(top))
 for k,y in local('within_gmdb_overlap_all_keys').groupby('null_specification'):
  x=add(x,y[K+['n_other','observed_hedges_g','p_empirical_permutation','q_global_BH_empirical','q_MC_simultaneous_upper']],K,k+'_')
 ref=get('race_stratified_sensitivity/reference_resampling_aggregate')
 assert len(ref)==9600 and ref.repetitions.eq(1000).all()
 x=add(x,ref[K+['reference_varies','descriptive_stable','sign_agreement_frequency','significant_frequency']],K,'MW_')
 assert x[x.mw].MW_descriptive_stable.sum()==849 and x[x.mw&x.MW_reference_varies].MW_descriptive_stable.sum()==269
 loo=get('selected*/summary').rename(columns={'race':'canonical_race'})
 loo=loo[loo.status=='COMPLETED'];assert len(loo)==4 and (loo.omissions_n==loo.n_patients).all()
 x=add(x,loo[K+['omissions_n','direction_retained_x_n','global_significance_retained_x_n','largest_relative_g_change_percent','stability_flag']],K,'selected_')
 x=add(x,get('african*/loo_summary')[K+['omissions','effect_direction_retained','global_significance_retained','loo_pass']],K,'African_')
 x=add(x,get('under*/candidate_validation_summary')[K+['loo_sign_agreement','loo_max_abs_delta_g','clinical_evidence_status','normalization_assessment']],K,'review_')
 for name in ['patient_leave_one_out','reference_resampling']:
  y=get('van*06/'+name).merge(v[F+['rank_delta']],on=F,suffixes=('','_base'),validate='m:1')
  y['aligned']=y.rank_delta*y.rank_delta_base>0;y['retained']=y.q_bh<.05
  z=y.groupby(F).agg(n=('p','size'),aligned=('aligned','sum'),retained=('retained','sum')).reset_index()
  x=add(x,z,F,'VE_'+name+'_')
 x=add(x,get('van*06/conditional_permutation'),F,'VE_')
 for (mode,variant),y in get('regional*/all_469_replacement_tests').groupby(['mode','variant']):
  assert len(y)==469;verify(y)
 for _,z in get('regional*/normalization_tests').groupby('mode'):verify(z)
 for k,y in get('regional*/normalization_tests').query("mode=='primary'").groupby('variant'):
  x=add(x,y[F+['rank_delta','q_bh','q_by','sign_matches_original']],F,'scale_'+k+'_')
 for k,y in get('regional*/region_tests').query("mode=='primary'").groupby('variant'):
  x=add(x,y[F+['supported','q_bh_469','q_by_469']],F,'removal_'+k+'_')
 ann=local('feature_annotation_consolidated')
 cols=['literature_status','class_id','clinical_comparability','mapped_disease_ids','comparability_note','reported_directional_traits','reviewed_source_links','targeted_urls','interpretation','traits']
 x=add(x,ann[ann.method=='MW'][K+cols],K,'MW_')
 x=add(x,ann[ann.method!='MW'][F+cols],F,'VE_only_')
 x=add(x,local('regional_annotation_review')[F+['regional_evidence','traits','contributor_status']],F,'lead_')
 x=x[x.mw|(x.VE_q_bh<.05)|x.regional_only_lead|x.selected_omissions_n.notna()|x.scale_original_bizygomatic_q_bh.notna()].copy()
 x['missing_note']='NA outside prior selected protocols or no linked evidence. VE and region results repeat across categories. Fixed reference has no sampling evidence.'
 save(x,'candidate_evidence_ledger')
 y=x[x.selected_omissions_n.notna()|x.scale_original_bizygomatic_q_bh.notna()|x.regional_only_lead|((x.VE_only_class_id>0)&x.feature.isin(['eb_lateral_thickness_r','forehead_width_upper','midface_width']))|((x.MW_class_id==1)&x.disease.str.startswith('DOWN'))]
 save(y,'candidate_detail')
 print(y[~y.regional_only_lead].assign(disease=lambda t:t.disease.str[:11])[K+['case_n','hedges_g','mw_q','welch_bh','VE_q_bh','VE_sex_q_bh','VE_patient_leave_one_out_retained','MW_class_id','VE_only_class_id','within_race_q_global_BH_empirical']].round(4).to_string(index=False))
 print('sex',len(keys(r,G)&keys(reg[(reg['mode']=='sex')&(reg.q_bh<.05)],G)),len(keys(multi)&keys(vs[vs.q_bh<.05])))
if __name__=='__main__':run()
