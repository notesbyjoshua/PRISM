import argparse
import importlib.metadata
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.race_stratified_sensitivity import core
from research.race_stratified_literature_20261115.sources import annotation_tables, nomenclature, ontology
from revision_results.race_stratified_20261115 import common
sys.path.insert(0, str(common.HERE))
from run_race_stratified import two_sample
from clinical_review import QUERIES, REVIEWS, SOURCES

REVIEW = ROOT / 'local_review'
OUTPUT = REVIEW / 'african_candidate_review_loo'
CLINICAL = REVIEW / 'race_stratified_literature_20261115'
REFERENCE = REVIEW / 'race_stratified_sensitivity'
KEYS = core.KEYS
PASS = 'POTENTIALLY_UNDOCUMENTED_AFTER_TARGETED_REVIEW'
OUTCOMES = ['effect_direction_retained', 'global_significance_retained', 'both_retained']


def checked_csv(path, expected):
    if common.sha(path) != expected:
        raise ValueError(f'Source hash mismatch: {path.name}')
    return pd.read_csv(path, float_precision='round_trip')


def screen(primary):
    manifest = json.loads((CLINICAL / 'review_manifest.json').read_text())
    if manifest['primary_sha256'] != common.sha(common.PRIVATE / 'primary_all_tests.csv'):
        raise ValueError('Clinical audit uses a different primary table')
    name = 'all_982_association_literature_audit.csv'
    audit = checked_csv(CLINICAL / name, manifest['result_sha256'][name])
    name = 'reference_resampling_aggregate.csv'
    hashes = json.loads((REFERENCE / 'artifact_sha256.json').read_text())
    reference = checked_csv(REFERENCE / name, hashes[name])
    if len(reference) != 9600 or len(audit) != 982 or primary.significant.sum() != 982:
        raise ValueError('Unexpected primary, reference or clinical audit family size')
    ref_cols = ['observed_main_g', 'observed_main_q', 'repetitions', 'reference_varies',
                'significant_frequency', 'sign_agreement_frequency', 'descriptive_stable']
    a = primary.loc[primary.canonical_race.eq('African')].merge(
        reference[KEYS + ref_cols], on=KEYS, validate='one_to_one', how='left', indicator=True)
    if len(a) != 600 or not a._merge.eq('both').all() or not a.repetitions.eq(1000).all() or not a.reference_varies.all():
        raise ValueError('African reference family does not match the primary rows')
    np.testing.assert_allclose(a.hedges_g, a.observed_main_g, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(a.q, a.observed_main_q, rtol=1e-12, atol=1e-14)
    stable = a.significant_frequency.ge(.8) & a.sign_agreement_frequency.ge(.95)
    if a.significant.sum() != 135 or (a.significant & stable).sum() != 76:
        raise ValueError('Reconcile African baseline and stability counts before screening')
    np.testing.assert_array_equal(stable, a.descriptive_stable)
    annotations = [c for c in audit if c in KEYS or c not in primary]
    a = a.drop(columns='_merge').merge(audit[annotations], on=KEYS, validate='one_to_one', how='left', indicator=True)
    if not a._merge.eq('both').equals(a.significant):
        raise ValueError('African clinical audit keys do not match significant primary keys')
    a = a.loc[a.significant & stable & a.hedges_g.abs().ge(.8)].drop(columns='_merge').copy()
    a['abs_g'] = a.hedges_g.abs()
    a = a.sort_values(['q', 'significant_frequency', 'case_n', 'abs_g', 'disease', 'feature'],
                      ascending=[True, False, False, False, True, True]).reset_index(drop=True)
    a.insert(0, 'screen_rank', a.index + 1)
    for col in ['significant_frequency', 'sign_agreement_frequency']:
        a[col + '_count'] = (a[col] * a.repetitions).round().astype(int)
    return a


def check_catalogs(out, review):
    frozen = CLINICAL / 'public_sources'
    current = out / 'current_catalogs'
    manifest = json.loads((frozen / 'download_manifest.json').read_text())
    versions = {}
    for name, entry in manifest.items():
        if common.sha(frozen / name) != entry['sha256']:
            raise ValueError(f'Frozen source hash mismatch: {name}')
        fresh = common.sha(current / name)
        versions[name] = {'url': entry['source_url'], 'frozen_sha256': entry['sha256'], 'current_sha256': fresh}
        if fresh != entry['sha256']:
            raise ValueError(f'New catalog content requires clinical re-review: {name}')
    terms, _, ancestors = ontology(frozen / 'hp.obo')
    annotations = annotation_tables(frozen)
    entries = {entry['orpha']: entry for entry in nomenclature(frozen / 'orphanet_nomenclature.xml')}
    used = []
    for orpha, _ in review.values():
        record = entries[orpha]
        ids = [record['orpha']] + [f'OMIM:{i}' for i in record['omim']]
        used.extend(ids)
    persisted = annotations.loc[annotations.disease_id.isin(used),
                                ['disease_id', 'term_id', 'source', 'reference', 'negated']].drop_duplicates().copy()
    persisted['term'] = persisted.term_id.map(lambda i: terms.get(i, {}).get('name', ''))
    persisted['ancestor_ids'] = persisted.term_id.map(lambda i: '|'.join(sorted(ancestors(i) - {i})))
    persisted['term_synonyms'] = persisted.term_id.map(lambda i: '|'.join(terms.get(i, {}).get('synonyms', [])))
    persisted.to_csv(out / 'catalog_annotations.csv', index=False)
    return versions, terms, entries


def check_scipy(x, y, result):
    direct = mannwhitneyu(x, y, alternative='two-sided', method='auto', use_continuity=True)
    np.testing.assert_allclose([result['mannwhitney_u'], result['p']], [direct.statistic, direct.pvalue], rtol=1e-12)
    df = len(x) + len(y) - 2
    ss = sum(np.sum((values - values.mean()) ** 2) for values in [x, y])
    j = math.exp(math.lgamma(df / 2) - math.lgamma((df - 1) / 2)) / math.sqrt(df / 2)
    g = j * (x.mean() - y.mean()) / math.sqrt(ss / df) if ss else np.nan
    np.testing.assert_allclose(result['hedges_g'], g, rtol=1e-11, atol=1e-13)


def loo(chosen, loaded):
    disease, reference, features, _, _, _, primary, sampling, _ = loaded
    sampled = common.sample_reference(reference, sampling['quotas'], sampling['seed'])
    fixed = sampled.loc[sampled.canonical_race.eq('African'), features].to_numpy(float, copy=True)
    fixed.setflags(write=False)
    original_p = primary.p.to_numpy(float)
    iterations, summaries = [], []
    for syndrome, targets in chosen.groupby('disease', sort=False):
        cell = primary.loc[primary.disease.eq(syndrome) & primary.canonical_race.eq('African')]
        cases = disease.loc[disease.disease.eq(syndrome) & disease.canonical_race.eq('African')].sort_values('patient_id')
        x = cases[features].to_numpy(float)
        n = len(x)
        positions = cell.index.to_numpy()
        outside = primary.index.difference(positions)
        if (cell.feature.tolist() != features or len(positions) != 120 or len(outside) != 9480 or
                n != cases.patient_id.nunique() or not cell.case_n.eq(n).all() or not cell.reference_n.eq(len(fixed)).all() or
                n < 3 or not cell.supported.all()):
            raise ValueError('Invalid cell size, identities or ordered testing family')
        baseline = [two_sample(a, b) for a, b in zip(x.T, fixed.T)]
        for stat in ['mannwhitney_u', 'p', 'hedges_g']:
            np.testing.assert_allclose([row[stat] for row in baseline], cell[stat], rtol=1e-11, atol=1e-14)
        cache = {t.feature: [] for t in targets.itertuples()}
        for i in range(n):
            subset = np.delete(x, i, axis=0)
            values = [two_sample(a, b) for a, b in zip(subset.T, fixed.T)]
            perturbed = original_p.copy()
            perturbed[positions] = [v['p'] for v in values]
            np.testing.assert_array_equal(perturbed[outside], original_p[outside])
            q = core.bh(perturbed)
            np.testing.assert_allclose(q, multipletests(perturbed, method='fdr_bh')[1], rtol=1e-12, atol=1e-15)
            for t in targets.itertuples():
                j = features.index(t.feature)
                v = values[j]
                check_scipy(subset[:, j], fixed[:, j], v)
                g, global_q = v['hedges_g'], q[positions[j]]
                direction = bool(np.isfinite(g) and np.sign(g) == np.sign(t.hedges_g))
                signif = bool(global_q < .05)
                delta = abs(g - t.hedges_g) / abs(t.hedges_g)
                row = dict(screen_rank=t.screen_rank, disease=syndrome, canonical_race='African',
                           feature=t.feature, iteration=i + 1, case_n_after=n - 1, below_primary_minimum=n - 1 < 5,
                           **v, global_q=global_q, effect_direction_retained=direction,
                           global_significance_retained=signif, both_retained=direction and signif,
                           relative_g_change=delta, exceeds_25_percent=bool(delta > .25))
                iterations.append(row)
                cache[t.feature].append(row)
        for t in targets.itertuples():
            result = pd.DataFrame(cache[t.feature])
            counts = {k: int(result[k].sum()) for k in OUTCOMES}
            max_change = result.relative_g_change.max()
            summaries.append(dict(screen_rank=t.screen_rank, disease=syndrome, canonical_race='African',
                                  feature=t.feature, case_n=n, reference_n=len(fixed), omissions=n,
                                  baseline_u=t.mannwhitney_u, baseline_p=t.p, baseline_q=t.q, baseline_g=t.hedges_g,
                                  reference_significant_draws=t.significant_frequency_count,
                                  reference_direction_draws=t.sign_agreement_frequency_count, **counts,
                                  loo_g_min=result.hedges_g.min(), loo_g_max=result.hedges_g.max(),
                                  loo_q_min=result.global_q.min(), loo_q_max=result.global_q.max(),
                                  max_relative_g_change=max_change, below_primary_minimum=n - 1 < 5,
                                  loo_pass=counts['both_retained'] == n and np.isfinite(max_change) and max_change <= .25))
    return pd.DataFrame(summaries).sort_values('screen_rank'), pd.DataFrame(iterations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--screen-only', action='store_true')
    args = parser.parse_args()
    out = common.private_output(OUTPUT)
    loaded = core.load_baseline()
    candidates = screen(loaded[6])
    candidates.to_csv(out / 'candidate_screen.csv', index=False)
    if args.screen_only:
        return
    review_path = Path(__file__).with_name('clinical_review.py')
    ratings = []
    for disease_name, (orpha, groups) in REVIEWS.items():
        for status, features, rationale, sources, hpo in groups:
            if not set(sources.split()).issubset(SOURCES):
                raise ValueError(f'Unknown source key: {sources}')
            ratings.extend(dict(disease=disease_name, feature=f, clinical_status=status,
                                clinical_rationale=rationale, source_keys=sources,
                                reviewed_orpha_id=orpha, hpo_terms=hpo) for f in features.split())
    candidates = candidates.merge(pd.DataFrame(ratings), on=['disease', 'feature'], validate='one_to_one',
                                  how='outer', indicator=True)
    if not candidates._merge.eq('both').all():
        raise ValueError('Clinical reviews must cover exactly the statistical screen')
    candidates = candidates.drop(columns='_merge').sort_values('screen_rank')
    chosen = candidates.loc[candidates.clinical_status.eq(PASS)].head(5)
    candidates['selection_decision'] = np.select(
        [candidates.index.isin(chosen.index), candidates.clinical_status.eq(PASS)],
        ['selected_for_LOO', 'eligible_beyond_first_five'], default='excluded_at_clinical_review')
    candidates.to_csv(out / 'candidate_screen.csv', index=False)
    versions, terms, entries = check_catalogs(out, REVIEWS)
    write_evidence(out, candidates, terms, entries)
    common.write_json(out / 'pre_loo_manifest.json', {
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'software': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'statsmodels']},
        'screen_sha256': common.sha(out / 'candidate_screen.csv'), 'code_sha256': common.sha(__file__),
        'clinical_decisions_sha256': common.sha(review_path), 'catalogs': versions,
        'baseline_sources': core.source_signature(loaded[-1]),
        'reference_aggregate_sha256': common.sha(REFERENCE / 'reference_resampling_aggregate.csv'),
        'clinical_audit_sha256': common.sha(CLINICAL / 'all_982_association_literature_audit.csv'),
        'loo_family': 'Recompute 120 affected cell tests and keep 9,480 original p-values for global BH',
    })
    if chosen.empty:
        summary = pd.DataFrame(columns=KEYS + ['loo_pass'])
        iterations = pd.DataFrame(columns=KEYS + ['iteration', 'p', 'hedges_g', 'global_q'])
    else:
        summary, iterations = loo(chosen, loaded)
    summary.to_csv(out / 'loo_summary.csv', index=False)
    iterations.to_csv(out / 'loo_iterations.csv', index=False)
    write_report(out, candidates, summary, iterations)
    names = ['pre_loo_manifest.json', 'candidate_screen.csv', 'clinical_evidence.md',
             'loo_summary.csv', 'loo_iterations.csv', 'REPORT.md', 'catalog_annotations.csv']
    common.write_json(out / 'output_sha256.json', {name: common.sha(out / name) for name in names})
    print(summary.to_string(index=False))


def write_evidence(out, candidates, terms, entries):
    lines = ['# African-group clinical evidence review', '',
             'Public sources checked November 23, 2026. The current official downloads matched the original files byte '
             'for byte. Versions were HPO v2026-09-01, HPO annotations 2026-09-02 and Orphadata 2026-06-23. '
             'See the manifest for URLs and hashes and the annotation CSV for disease-specific terms, ancestry through '
             'the ontology and synonyms. HPO terms listed beside a decision include comparison terms and do not all '
             'represent positive disease annotations.', '', '## Disease scope and public search terms', '']
    for orpha, _ in REVIEWS.values():
        e = entries[orpha]
        aliases = ', '.join(e['synonyms']) or 'no synonym in the nomenclature file'
        omim = ', '.join('OMIM:' + i for i in e['omim'])
        lines.append(f'- {e["name"]} ({orpha}, {omim}). Aliases: {aliases}. [Orphanet](https://www.orpha.net/en/disease/detail/{orpha.split(":")[1]})')
    lines += ['']
    lines += [f'- **{disease}**. Search terms used in combinations: {query}.' for disease, query in QUERIES.items()]
    lines += ['', 'GeneReviews chapters were available for Williams, Noonan and Rubinstein–Taybi. For Down syndrome and '
              'Mabry, the review used the NHGRI atlas or Orphanet and available primary or clinical case literature. '
              'Indexed abstract evidence is identified in the source list. Searches used public disease and trait terms only.',
              '', '## Sources and locations', '']
    lines += [f'- **{key}**. {location}. [Source]({url})' for key, (url, location) in SOURCES.items()]
    lines += ['', '## Candidate review in the prespecified order', '']
    for row in candidates.itertuples():
        name = row.disease.split('__')[0].split(';')[0]
        direction = 'increased' if row.hedges_g > 0 else 'decreased'
        hpo = ', '.join(f'{i} {terms.get(i, {}).get("name", "")}' for i in row.hpo_terms.split())
        links = ' · '.join(f'[{key}]({SOURCES[key][0]})' for key in row.source_keys.split())
        lines += [f'### {row.screen_rank}. {name}, `{row.feature}` ({direction})', '',
                  f'**{row.clinical_status}**. {row.clinical_rationale}', '',
                  f'FaceKit definition: `{row.formula}`', '',
                  f'HPO comparisons: {hpo or "see catalog and source descriptions"}. Sources: {links}', '']
    (out / 'clinical_evidence.md').write_text('\n'.join(lines))


def write_report(out, candidates, summary, iterations):
    passed = summary.loc[summary.loo_pass.astype(bool)]
    decision = ('**No suitable African-group candidate met all criteria.**' if passed.empty else
                f'**Recommended exploratory candidate:** {passed.iloc[0].disease.split("__")[0]}, '
                f'recorded African category, `{passed.iloc[0].feature}`.')
    lines = ['# African candidate review and patient leave-one-out', '', decision, '',
             'The validated primary family contained 9,600 tests and 982 original global BH discoveries, including 135 '
             'in the recorded African category. Of those 135, 76 met both stability thresholds in the original '
             '1,000 reference draws (global q < 0.05 in at least 80% and original effect sign in at least 95%). '
             'All 76 had |g| ≥ 0.8 and were clinically reviewed in the frozen order of original q, reference significance '
             'retention, cohort size, absolute g and exact disease/feature key.', '',
             '## Clinical decisions', '']
    lines += [f'- {status}: {n}.' for status, n in candidates.clinical_status.value_counts().items()]
    lines += ['', '## Patient leave-one-out', '']
    for r in summary.itertuples():
        lines += [f'- **Rank {r.screen_rank}, {r.disease.split("__")[0]}, `{r.feature}`.** '
                  f'{r.case_n} cases and {r.reference_n} references. Original U = {r.baseline_u:g}, '
                  f'p = {r.baseline_p:.7g}, global q = {r.baseline_q:.7g}, g = {r.baseline_g:.6f}. '
                  f'Reference draws retained significance in {r.reference_significant_draws}/1,000 and direction in '
                  f'{r.reference_direction_draws}/1,000. Omission runs retained direction in {r.effect_direction_retained}/'
                  f'{r.omissions}, significance in {r.global_significance_retained}/{r.omissions}, and both in '
                  f'{r.both_retained}/{r.omissions}. LOO g ranged from {r.loo_g_min:.6f} to {r.loo_g_max:.6f}, and global '
                  f'q from {r.loo_q_min:.7g} to {r.loo_q_max:.7g}. Largest relative g change was '
                  f'{r.max_relative_g_change:.2%}. **{"Pass" if r.loo_pass else "Fail"}**. '
                  f'{"Omission reduced the cell below the primary minimum of five cases." if r.below_primary_minimum else ""}']
        c = candidates.loc[candidates.screen_rank.eq(r.screen_rank)].iloc[0]
        links = ' · '.join(f'[{key}]({SOURCES[key][0]})' for key in c.source_keys.split())
        lines += ['', f'{c.clinical_rationale} {links}', '']
        if r.feature == 'eb_thickness_mean':
            lines += ['The brow metric uses projected eyebrow polygon area divided by squared bizygomatic width. A larger '
                      'ratio may reflect greater brow area, smaller facial width, or both. A clinician could privately review '
                      'the landmark placement, brow contour, facial-width denominator, pose, expression and image quality '
                      'against the original fixed references. No manual photograph or landmark review was performed.', '']
    lines += ['In each omission all 120 features of the affected cell were recomputed using the original primary '
              'implementation. The other 9,480 p-values stayed fixed. The original selected African reference set was '
              'replayed from its sampling manifest and held fixed. BH was applied to all 9,600 tests. The script '
              'checked baseline U, p and g for every feature in each tested cell and baseline q via the loader. '
              f'Independent SciPy, effect-size and statsmodels checks passed for the {len(iterations)} target omission records.',
              '', 'Clinical exclusions are decisions within the reviewed evidence. The exploratory result uses the same '
              'patients for selection and robustness assessment. It cannot establish clinical novelty, external replication '
              'or independence from image source and normalization. Recorded categories are dataset labels. The omission CSV '
              'uses anonymous indices and all results stay in the local review directory.', '',
              '## Reproduce', '', '```sh', '.venv/bin/python research/african_candidate_review_loo/run.py', '```',
              '', 'The run uses the frozen baseline plus the four verified public files in `current_catalogs/`. '
              'The pre-LOO manifest pins sources, code, review decisions and software versions.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
