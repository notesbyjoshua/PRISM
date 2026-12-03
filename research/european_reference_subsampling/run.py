import sys,json,argparse,hashlib,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.race_stratified_sensitivity import core
from research.reference_stability_diagnostic.engine import Bank,stability
from scipy.stats import mannwhitneyu

def draw(n,rep):
    return np.random.default_rng(np.random.SeedSequence([2026112001,n,rep])).choice(647,n,replace=False)

def run(resume=False):
    out=core.baseline.private_output(ROOT/'local_review/european_reference_subsampling_20261120')
    loaded=core.load_baseline(); bank=Bank(loaded,core); primary=bank.primary
    assert (len(primary),len(bank.cells),bank.cells.disease.nunique(),int(bank.cells.n_current_gmdb.sum()),len(bank.features),int(primary.q.lt(.05).sum()))==(9600,80,67,736,120,982)
    original=core.baseline.sample_reference(bank.reference,bank.sampling['quotas'],bank.sampling['seed'])
    fixed={race:np.flatnonzero(data['ref'].file.isin(original.file)) for race,data in bank.races.items()}
    eu=bank.races['European']; assert len(eu['y'])==647 and eu['ref'].image_sha256.is_unique
    mask=primary.canonical_race.eq('European').to_numpy()&primary.q.lt(.05).to_numpy(); assert mask.sum()==595
    p,g,*_=bank.evaluate(fixed)
    np.testing.assert_allclose(p,primary.p,rtol=1e-9,atol=1e-14);np.testing.assert_allclose(g,primary.hedges_g,rtol=1e-10,atol=1e-12)
    sources=core.source_signature(bank.sources)
    protected=core.baseline.protected_hashes()
    for folder in ['race_stratified_20261115','race_stratified_sensitivity','reference_stability_diagnostic','sensitivity_summary_figure']:
        for f in (ROOT/'local_review'/folder).rglob('*'):
            if f.is_file(): protected[str(f.relative_to(ROOT))]=core.baseline.sha(f)
    code={str(Path(__file__).relative_to(ROOT)):core.baseline.sha(Path(__file__))}
    plan={'study':'PRISM_RACE_STRATIFIED_20261115','sizes':[300,450,550],'repetitions':1000,'seed':2026112001,'family':9600,'original_European_discoveries':595,'pool':647,'source_sha256':sources,'code_sha256':code,'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','matplotlib']},'rule':'q<.05 in >=80% and original nonzero g sign in >=95%','nonEuropean':'Original fixed reference selections; frozen p-values included in global BH','interpretation':'Finite-pool subset size/composition sensitivity; not independent replication or equivalent to African/Asian pool resampling'}
    path=out/'ANALYSIS_PLAN.json'
    if path.exists(): assert json.loads(path.read_text())==plan
    else: core.write_json(path,plan);core.write_json(out/'protected_before.json',protected)
    assert json.loads((out/'protected_before.json').read_text())==protected
    sig=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    aggregates=[];details=[];repetitions=[];checks=0
    for size in plan['sizes']:
        cp=core.Checkpoints(out,str(size),sig,resume)
        gs=[];qs=[];rows=[]
        for rep in range(cp.state['completed'],1000):
            selection={**fixed,'European':draw(size,rep)}
            pp,gg,*_=bank.evaluate(selection)
            other=~primary.canonical_race.eq('European').to_numpy()
            np.testing.assert_allclose(pp[other],primary.p.to_numpy()[other],rtol=1e-9,atol=1e-14)
            pp[other]=primary.p.to_numpy()[other]
            q=core.bh(pp)
            np.testing.assert_allclose(q,multipletests(pp,method='fdr_bh')[1],rtol=1e-12,atol=1e-15)
            if rep in [0,1,999]:
                y=eu['y'][selection['European']]
                for j,x in enumerate(eu['cases']):
                    where=eu['where'].reshape(len(eu['cases']),120)[j]
                    _,direct_p,direct_g=core.tests_direct(x,y)
                    np.testing.assert_allclose(pp[where],direct_p,rtol=1e-9,atol=1e-14)
                    np.testing.assert_allclose(gg[where],direct_g,rtol=1e-10,atol=1e-12)
                    for f in [0,25,97,119]:
                        ties=len(np.unique(np.r_[x[:,f],y[:,f]]))<len(x)+len(y)
                        method='exact' if min(len(x),len(y))<=8 and not ties else 'asymptotic'
                        np.testing.assert_allclose(pp[where[f]],mannwhitneyu(x[:,f],y[:,f],alternative='two-sided',method=method,use_continuity=True).pvalue,rtol=1e-9,atol=1e-14)
                        checks+=1
            gs.append(gg[mask]);qs.append(q[mask]);rows.append([size,rep,int((q<.05).sum()),int((q[mask]<.05).sum())])
            if (rep+1)%25==0:
                cp.append(rep+1,g=np.array(gs),q=np.array(qs),summary=np.array(rows));gs=[];qs=[];rows=[]
                print(f'n={size}: {rep+1}/1000',flush=True)
        G=np.vstack(cp.arrays('g'));Q=np.vstack(cp.arrays('q'))
        assert G.shape==Q.shape==(1000,595)
        frequency,sign,stable=stability(G,Q,primary.hedges_g.to_numpy()[mask])
        frame=primary.loc[mask,core.KEYS+['hedges_g','q']].copy();frame['subset_n']=size
        frame['q_recurrence']=frequency;frame['sign_agreement']=sign;frame['stable']=stable
        frame['g_q025'],frame['g_median'],frame['g_q975']=np.quantile(G,[.025,.5,.975],axis=0)
        frame['q_q025'],frame['q_median'],frame['q_q975']=np.quantile(Q,[.025,.5,.975],axis=0)
        details.append(frame)
        rows=np.vstack(cp.arrays('summary'));repetitions.append(pd.DataFrame(rows,columns=['subset_n','repetition','global_discoveries','original_European_retained']))
        aggregates.append({'subset_n':size,'denominator':595,'stable':int(stable.sum()),'stable_percent':100*stable.mean(),'mean_q_recurrence':frequency.mean(),'mean_sign_agreement':sign.mean(),'mean_global_discoveries':rows[:,2].mean(),'mean_original_European_retained':rows[:,3].mean(),'repetitions':1000,'pool_n':647})
    aggregate=pd.DataFrame(aggregates);detail=pd.concat(details);rep=pd.concat(repetitions)
    aggregate.to_csv(out/'european_reference_subsample_stability_aggregate.csv',index=False)
    detail.to_csv(out/'european_reference_subsample_association_details.csv',index=False)
    rep.to_csv(out/'repetition_summary.csv',index=False)
    examples=[('Coffin-Siris syndrome','chin_height'),('KBG SYNDROME; KBGS','forehead_width_mid'),('KBG SYNDROME; KBGS','jaw_bigonial_width'),('Kabuki syndrome','chin_width')]
    chosen=[]
    for label,feature in examples:
        f=detail.loc[detail.disease.str.split('__').str[0].eq(label)&detail.feature.eq(feature)]
        assert len(f)==3;chosen.append(f)
    examples=pd.concat(chosen);examples.to_csv(out/'clinical_examples.csv',index=False)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    bars=ax.bar(aggregate.subset_n.astype(str),aggregate.stable_percent,color='#315C7A')
    ax.bar_label(bars,labels=[f'{x.stable}/595 ({x.stable_percent:.1f}%)' for x in aggregate.itertuples()],padding=5)
    ax.set(ylim=(0,110),xlabel='European reference subset size (pool n = 647)',ylabel='Original European findings meeting stability rule (%)',title='European finite-pool reference-subset sensitivity')
    fig.text(.5,.01,'1,000 draws per size; ≥80% global-q recurrence and ≥95% sign agreement.\nSmaller subsets vary size and composition; no independent reference replication.',ha='center',fontsize=8)
    fig.set_constrained_layout_pads(h_pad=.35)
    for ext in ['png','pdf']:fig.savefig(out/f'european_reference_subsampling_figure.{ext}',dpi=300)
    plt.close(fig)
    text='# European finite-pool reference-subset sensitivity\n\nStatus: COMPLETE\n\n'+aggregate.to_markdown(index=False)+'\n\n## Clinical examples\n\n'+examples[['disease','feature','subset_n','q_recurrence','sign_agreement','stable']].to_markdown(index=False)
    text+='\n\nEach size used 1,000 shared without-replacement European subsets; cases and original African/Asian references remained fixed. Every draw retained all 9,600 p-values for global BH. The deterministic full 647-image pool reproduced the baseline and was not counted as a stability condition.\n\nThese results describe smaller subsets of the same 647 European photographs. Changes can reflect reduced power, composition and global BH interactions. They cannot test new European controls, independent replication or source confounding. African/Asian sampling from larger available pools measures a different design, so no blended revised stability statistic is calculated. Original European 580/595 and overall 849/982 statistics remain unchanged; recorded categories are annotations, not verified ancestry or clinical validation.\n'
    (out/'RESULTS_AND_LIMITATIONS.md').write_text(text)
    assert core.source_signature(bank.sources)==sources
    for name,h in protected.items(): assert core.baseline.sha(ROOT/name)==h,name
    validation={'status':'PASS','draws':3000,'full_pool_baseline_match':True,'all_3000_BH_checks':True,'direct_SciPy_feature_checks':checks,'protected_files_unchanged':len(protected),'case_patients_fixed':True,'nonEuropean_p_fixed':True}
    core.write_json(out/'validation.json',validation)
    (out/'VALIDATION_REPORT.md').write_text(json.dumps(validation,indent=2)+'\n\nCommand: .venv/bin/python research/european_reference_subsampling/run.py --resume\n')
    core.write_json(out/'run_manifest.json',{'status':'COMPLETE','plan_signature':sig,'output_sha256':{str(p.relative_to(out)):core.baseline.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='run_manifest.json'}})
    print(aggregate.to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');run(parser.parse_args().resume)
