from pathlib import Path as P
import hashlib,json,subprocess,csv,time
L=P('local_review')
D=L/'race_stratified_completion_20261220'
B=L/'race_stratified_20261115'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git',*args],text=True)
def dump(n,x): (D/(n+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False,default=str))
if __name__=='__main__':
 start=time.time()
 assert git('check-ignore',str(D/'probe.csv')) and not (D/'FROZEN_COMPLETION_PLAN.json').exists()
 m=json.load(open(B/'statistics_manifest.json'))
 dirs=[p for p in L.iterdir() if p.name.startswith(('race_stratified','stratified_case','anatomical','van_elteren','regional','selected','undercharacterized','african','reference_stability','discovery_comparison','targeted_patient','european_reference')) and p!=D and 'smoke' not in p.name]
 files=set(map(P,m['source_sha256']))|set(map(P,m['code_sha256']))|{P('SENSITIVITY_ANALYSIS.json')}
 for d in dirs+[P('publication'),P('manuscript'),P('research'),P('stats_results')]:
  files.update(p for p in d.rglob('*') if p.is_file() and '__pycache__' not in str(p) and 'completion_20261220' not in str(p))
 h={str(p):sha(p) for p in sorted(files)}
 dump('before',h)
 for k in ['source_sha256','code_sha256']:
  print(k,[p for p,v in m[k].items() if h[p]!=v],flush=True)
 for p,v in json.load(open(B/'final_artifact_hashes.json')).items():
  if h.get(str(B/p))!=v:print('artifact differs',p)
 base='PRISM_RACE_STRATIFIED_20261115'
 with open(D/'COMPLETION_INVENTORY.csv','x') as f:
  w=csv.writer(f);w.writerow('task_id manuscript_section baseline_id status source_paths manifest_or_hash existing_results exact_gap planned_action reason priority'.split())
  for row in """extraction 2.1 exact_120_feature_definitions
broad 3.1 analysis_A_all_120
MW 3.2 primary_all_tests
VE 3.2 stratified_case*/primary_all_tests
regions 3.2 anatomical*/all_region_tests
comparison 3.2 anatomical*/region_feature_overlap
sex 3.3 stratified_case*/sensitivity_all_tests
reference 3.3 race_stratified_sensitivity/reference_resampling_aggregate
placebo 3.3 race_stratified_sensitivity/fairface_placebo_summary
pitch 3.3 race_stratified_pitch_sensitivity/discovery_summary_overall
permutation 3.3 race_stratified_sensitivity/gmdb_permutation_aggregate
LOO 3.3 selected*/summary
VE_LOO 3.3 van*06/patient_leave_one_out
removal 3.3 regional*/all_469_replacement_tests
scale 3.3 regional*/normalization_tests
HPO 3.4 race_stratified_liter*/all_982*
clinical 3.4 van*06/all_95*
Welch 3.3 -
interaction 3.2 -
direct_join 3.3 -
detailed 3.1 -
annotation_extension 3.4 -
ledger 3.5 -
package 3.5 -""".splitlines():
   t,s,a=row.split();p=next((L if '/' in a else B).glob(a+'.csv'),None)
   w.writerow([t,s,base,'PARTIAL' if p else 'MISSING',p or B,h.get(str(p),'before.json'),p.name if p else 'none', 'verify scope' if p else t,'validate and reuse' if p else 'compute or join','existing run' if p else 'no equivalent output','medium' if t=='detailed' else 'high'])
 dump('FROZEN_COMPLETION_PLAN',dict(start=start,commit=git('rev-parse','HEAD'),status=git('status','--short'),baseline=base,design='retrospective deterministic; no RNG, zero new permutations or LOO; one run per missing family; no optional regression/omnibus',correction='global BH and BY separately per family q<.05, unsupported p=1; marginal 95% CI',Welch='9600 scipy unequal variance two sided; positive SE; bands 5-9 10-19 20+; compare g signs',interaction='all unordered lexical pairs x120, B minus A, saturated HC3 t N-4',reference='KW 120, original detailed labels n>=5 on mapped content-screened pool; exclude unmapped',gmdb='reuse both 100k designs; Pearson g; no extension',clinical='exact frozen catalog mappings only for missing rows and descriptive leading regional measures; retain uncertainty; descriptive case selection per handoff section 8; no novelty claims'))
