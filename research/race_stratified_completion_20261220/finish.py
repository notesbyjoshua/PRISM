from tables import *
from importlib.metadata import version
import sys
R=P(__file__).parent
plan=json.load(open(D/'FROZEN_COMPLETION_PLAN.json'))
protect=json.load(open(D/'protection.json'))
assert not protect['changed'] and not git('diff','--stat') and git('check-ignore',str(D/'FINAL_COMPLETION_REPORT.md'))
assert '6 passed' in (D/'tests.log').read_text() and '14 passed' in (D/'regression.log').read_text()
for n,count in [('interaction_all_planned',1920),('interaction_significant_by',41),('interaction_significant_bh',68),('welch_all_9600',9600),('within_gmdb_overlap_all_keys',19200),('reference_detailed_all_120',120),('feature_annotation_consolidated',1130),('feature_annotation_audit_new_rows',53),('regional_annotation_review',17),('candidate_evidence_ledger',1554)]:
 assert len(rows(n))==count
assert all(not v[1] for v in json.load(open(D/'reused_hash_audit.json')).values())
paths=dict(Welch='welch_all_9600.csv',interaction='interaction_all_planned.csv',direct_join='within_gmdb_overlap_all_keys.csv',detailed='reference_detailed_all_120.csv',annotation_extension='feature_annotation_audit_new_rows.csv',ledger='candidate_evidence_ledger.csv',package='FINAL_COMPLETION_REPORT.md')
status=[]
for r in rows('COMPLETION_INVENTORY'):
 t=r['task_id'];p=str(D/paths[t]) if t in paths else r['source_paths']
 status.append([t,'COMPLETED_NEW' if t in paths else 'REUSE_VERIFIED',p,'none for scoped analysis','see report for scope and limitations'])
status.extend([['precision_extension','BLOCKED','research/race_stratified_sensitivity/core.py','signed design cap 100000','retain uncertainty bounds'],['KBG exact jaw_width','BLOCKED',str(B/'exact_120_feature_definitions.csv'),'absent feature','no substitution'],['absolute components','BLOCKED','local_review/regional_candidate_followup_20261214/normalization_input_audit.json','no aligned components','relative scale only'],['mean_adjusted_model','NOT_APPLICABLE','FROZEN_COMPLETION_PLAN.json','optional model excluded','no pooled mean inference'],['clinical confirmation','NOT_APPLICABLE','annotation_results.md','outside catalog screen','no novelty claim']])
write(D/'ANALYSIS_STATUS_FINAL','task_id status path exact_gap consequence',status)
note('FINAL_COMPLETION_REPORT','''# PRISM · November 15 race-stratified study
Private retrospective follow-up · December 20, 2026

## Findings
Welch retained 779 of 982 primary MW discoveries. Of 9,600 comparisons, 1,444 met BH and 354 met BY. The interaction analysis identified 68 BH and 41 BY differences in 1,920 contrasts. Detailed reference comparisons identified 114 BH and 111 BY differences on the same 5,049 images used in the broad analysis. All three new families had complete support.

The two within-GMDB designs produced 103 and 92 point-estimate discoveries, with no discoveries under simultaneous upper bounds. No additional assignments were generated. The signed plan fixes milestones and a cap at 100,000. The direct comparator already excluded the target syndrome and included accepted patients from other syndromes within each recorded category. The 13/1,000 random same-source placebo repetitions with any finding belong to a separate simulation from the 7/1,000 random and 229/1,000 imbalanced pitch repetitions.

## Evidence and interpretation
All 1,039 distinct discovered syndrome–feature pairs are represented. The 53 previously uncovered single-category pairs include 15 unmatched in the reviewed catalogs. Three of 17 grouped-only regions had indirect correspondence via the leading constituent. Neither individual significance nor novelty follows. The frozen reviews do not constitute a new full-text search. See annotation_results.md, clinical_source_registry.csv and candidate_shortlist.md.

Lead with the primary rank tests. Present interactions separately, including null examples. Use Welch as a sensitivity analysis. Discuss the effects of shared controls, small patient cells, head pose, scale choice and the complete confounding of case status with image source. Avoid ancestry, causal or diagnostic interpretations. The results support internal computational checks only. External clinical replication remains necessary.

## Reuse and verification
Reused the locked 736 patients, 889 reference paths, broad reference tests, MW, van Elteren, regional tests, placebo and reference draws, permutation counts, selected LOO protocols, sex analyses, regional removals, scale tests and prior reviews. No landmarks, baseline tests or simulations were regenerated. The October selector and manuscript remain unchanged.

The baseline source, execution and artifact hashes matched. The three new families passed independent SciPy and statsmodels adjustment checks after correcting an initial BY column assignment from stored p-values. The saved 18-test normalization families were checked per design. Six new fixtures and 14 existing sensitivity tests passed. All 1,099 previously hashed files matched. See VERIFICATION_REPORT.json and reused_hash_audit.json. No publication, upload or commit was performed.

## Package guide
Start with MANUSCRIPT_METHODS_INSERTIONS.md and MANUSCRIPT_RESULTS_INSERTIONS.md. MANUSCRIPT_SUMMARY_TABLES contains population, discovery, clinical and sensitivity tables. FIGURE_SOURCE_TABLES contains aggregate plot inputs. candidate_evidence_ledger.csv retains category-specific details and repeated pooled results. SUPPLEMENTARY_INDEX.csv locates reused and new results. ANALYSIS_STATUS_FINAL.csv lists exceptions. Historical jaw_width was absent and no raw scale components were available. The optional adjusted mean model and omnibus tests were excluded by design. Keep all outputs private pending review.''')
for _,_,p,_,_ in status:
 assert P(p).is_file() or (D/p).is_file(),p
items=[[p,'existing','private'] for p in json.load(open(D/'before.json')) if p.startswith('local_review/') and p.endswith(('.csv','.json','.md')) and 'PRIVATE' not in p and 'checkpoint' not in p and 'smoke' not in p]
items.extend([str(p),'follow-up','private'] for p in sorted(D.rglob('*')) if p.is_file() and p.suffix in ['.csv','.md','.json'] and p.name not in ['SUPPLEMENTARY_INDEX.csv','SOURCE_AND_EXECUTION_MANIFEST.json','VERIFICATION_REPORT.json'])
write(D/'SUPPLEMENTARY_INDEX','path origin release',items)
dump('VERIFICATION_REPORT',dict(status='PASS for scoped computational checks',fixtures=6,existing_synthetic_regression=14,failed_final=0,protection=protect,baseline='source, execution, artifacts, exact means and SD, keys, patient uniqueness, content and eligibility checked',adjustments='SciPy and statsmodels BH/BY. Initial BY column error corrected from preserved p before reporting. Normalization checked over 18 per design.',MC='plus-one and simultaneous bounds reconstructed. No continuation.',clinical='frozen release hashes, exact keyed coverage. No independent full-text adjudication.',limits='Selected LOO only. Prior simulation draws validated via stored records, not regenerated.'))
dump('SOURCE_AND_EXECUTION_MANIFEST',dict(plan=plan,elapsed_wall_seconds=time.time()-plan['start'],python=sys.version,versions={k:version(k) for k in ['scipy','statsmodels','numpy','pandas','pyarrow','pytest']},code={str(p):sha(p) for p in R.glob('*.py')},sources='before.json and NEW_STUDY_MANIFEST.json',results={str(p.relative_to(D)):sha(p) for p in D.rglob('*') if p.is_file() and p.name!='SOURCE_AND_EXECUTION_MANIFEST.json'},git=git('status','--short'),new_random_draws=0,steps='freeze, tests, baseline, compute, gmdb, check, clinical, ledger, extra, tables, protect, finish. Do not repeat completed production stages.'))
print('verified',len(items))
