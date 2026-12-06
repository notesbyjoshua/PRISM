import itertools
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
import statsmodels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.race_stratified_sensitivity import core
from revision_results.race_stratified_20261115 import common

OUTPUT = ROOT / 'local_review/within_syndrome_van_elteren_20261206'
SEED = 20261206
DRAWS = 199_999
EXACT_LIMIT = 200_000
BATCH = 2048
REGIONS = {
    'eyes / orbital dimensions': 'Eyes and gaze', 'ocular position / iris / gaze': 'Eyes and gaze',
    'eyebrows': 'Eyebrows', 'nose': 'Nose', 'philtrum / mouth / lips': 'Mouth and philtrum',
    'cheeks / malar region': 'Cheeks and midface', 'global face shape / proportions': 'Face shape and forehead',
    'forehead': 'Face shape and forehead', 'chin / jaw': 'Chin and jaw',
}
JSHS = {
    'Coffin-Siris syndrome__46fda5b4': ('European', 'chin_height'),
    'Kabuki syndrome__fa463433': ('Asian', 'chin_width'),
    'DOWN SYNDROME__9402613d': ('African', 'eb_thickness_mean'),
}
PAIR = ['disease', 'category_a', 'category_b']


def strata_for(frame, category_a, category_b):
    shared = []
    for (age, sex), rows in frame.groupby(['age_band', 'sex_label'], observed=True, sort=True):
        a, b = (rows.loc[rows.canonical_race.eq(cat)] for cat in [category_a, category_b])
        if len(a) and len(b):
            shared.append((str(age), sex, a, b))
    return shared


def van_elteren(strata, rng):
    observed, var, weight_pairs = np.zeros(120), np.zeros(120), 0.
    banks = []
    for x, y in strata:
        n, a = len(x) + len(y), len(x)
        ranks = rankdata(np.concatenate([x, y]), axis=0) - (n + 1) / 2
        ranks /= n + 1
        observed += ranks[:a].sum(axis=0)
        var += a * len(y) / (n * (n - 1)) * np.square(ranks).sum(axis=0)
        weight_pairs += a * len(y) / (n + 1)
        combinations = math.comb(n, a)
        bank = None
        if combinations <= EXACT_LIMIT:
            subsets = np.asarray(list(itertools.combinations(range(n), a)))
            bank = np.empty((combinations, 120))
            for start in range(0, combinations, BATCH):
                bank[start:start+BATCH] = ranks[subsets[start:start+BATCH]].sum(axis=1)
        banks.append((n, a, ranks, combinations, bank))
    space = math.prod(item[3] for item in banks)
    exact = space <= EXACT_LIMIT
    draws = space if exact else DRAWS
    hits = np.zeros(120, dtype=np.int64)
    omnibus_hits = 0
    denom = np.where(var > 0, np.sqrt(var), 1)
    threshold = np.abs(observed / denom)
    for start in range(0, draws, BATCH):
        size = min(BATCH, draws - start)
        combined = np.zeros((size, 120))
        indices = np.arange(start, start + size)
        for n, a, ranks, combinations, bank in banks:
            if exact:
                combined += bank[indices % combinations]
                indices //= combinations
            elif bank is not None:
                combined += bank[rng.integers(combinations, size=size)]
            else:
                selected = np.argpartition(rng.random((size, n)), a-1, axis=1)[:, :a]
                combined += ranks[selected].sum(axis=1)
        absolute = np.abs(combined / denom)
        hits += (absolute >= threshold - 1e-12).sum(axis=0)
        omnibus_hits += int((absolute.max(axis=1) >= threshold.max() - 1e-12).sum())
    offset = int(not exact)
    p = (hits + offset) / (draws + offset)
    p_any = (omnibus_hits + offset) / (draws + offset)
    delta = 2 * observed / weight_pairs
    return p, p_any, observed / denom, delta, exact, draws, space, hits


def main():
    out = common.private_output(OUTPUT)
    patients, _, features, definitions, _, counts, baseline, _, sources = core.load_baseline()
    if len(features) != 120 or len(baseline) != 9600 or baseline.significant.sum() != 982:
        raise ValueError('Unexpected primary baseline')
    mapping = definitions[['feature', 'anatomical_region', 'formula', 'units']].copy()
    mapping['group'] = mapping.anatomical_region.map(REGIONS)
    assert mapping.group.notna().all() and mapping.feature.tolist() == features
    mapping.to_csv(out / 'feature_groups.csv', index=False)
    eligible = counts.loc[counts.eligible].copy()
    sizes = eligible.set_index(['disease', 'canonical_race']).n_current_gmdb.to_dict()
    patient = patients.loc[patients.canonical_race.isin(common.RACES)].copy()
    assert patient.patient_id.is_unique
    patient['age_band'] = pd.cut(patient.conditional_age_years, [3, 5, 7, 10], right=False)
    stats, pairs, overlap = [], [], []
    for disease, cohort in patient.groupby('disease', sort=True):
        raw_counts = cohort.canonical_race.value_counts()
        cats = [c for c in common.RACES if raw_counts.get(c, 0)]
        for a, b in itertools.combinations(cats, 2):
            key = dict(zip(PAIR, [disease, a, b]))
            meta = key | {'total_a': int(raw_counts[a]), 'total_b': int(raw_counts[b])}
            if (disease, a) not in sizes or (disease, b) not in sizes:
                pairs.append(meta | {'status': 'below_primary_cohort_minimum'})
                continue
            complete = cohort.loc[cohort.sex_label.isin(['Female', 'Male']) & cohort.age_band.notna()]
            shared = strata_for(complete, a, b)
            n_a, n_b = sum(len(x) for _, _, x, _ in shared), sum(len(y) for _, _, _, y in shared)
            meta |= {'matched_a': n_a, 'matched_b': n_b, 'shared_strata': len(shared)}
            for age, sex, x, y in shared:
                overlap.append(key | {'age_band': age, 'sex': sex, 'n_a': len(x), 'n_b': len(y)})
            if min(n_a, n_b) < 2:
                pairs.append(meta | {'status': 'too_few_after_stratification'})
                continue
            arrays = [(x[features].to_numpy(float), y[features].to_numpy(float)) for _, _, x, y in shared]
            if not all(np.isfinite(x).all() and np.isfinite(y).all() for x, y in arrays):
                raise ValueError('Nonfinite input measurement')
            rng = np.random.default_rng(np.random.SeedSequence([SEED, len(pairs)]))
            p, p_any, z, delta, exact, draws, space, hits = van_elteren(arrays, rng)
            meta |= {'status': 'tested', 'permutation_method': 'exact' if exact else 'Monte Carlo',
                     'permutations': draws, 'assignment_space': space, 'p_any_120': p_any}
            pairs.append(meta)
            med_a, med_b = (np.median(np.concatenate([ab[i] for ab in arrays]), axis=0) for i in [0, 1])
            for i, feature in enumerate(features):
                stats.append(key | {'feature': feature, 'p': p[i], 'z': z[i], 'rank_delta_a_minus_b': delta[i],
                                    'median_a_shared': med_a[i], 'median_b_shared': med_b[i],
                                    'tail_permutations': hits[i]})
    pair = pd.DataFrame(pairs)
    tests = pd.DataFrame(stats).merge(mapping, on='feature', validate='many_to_one')
    assert not tests.duplicated(PAIR + ['feature']).any()
    tested = pair.status.eq('tested')
    assert len(tests) == 120 * tested.sum()
    tests['q_global_BH'] = core.bh(tests.p)
    np.testing.assert_allclose(tests.q_global_BH, multipletests(tests.p, method='fdr_bh')[1])
    tests['q_global_BY'] = multipletests(tests.p, method='fdr_by')[1]
    tests['discovery'] = tests.q_global_BH.lt(.05)
    pair.loc[tested, 'q_any_120_across_pairs'] = core.bh(pair.loc[tested, 'p_any_120'])
    counts_per_pair = tests.groupby(PAIR).discovery.sum().rename('significant_pair_features')
    pair = pair.merge(counts_per_pair.reset_index(), on=PAIR, how='left', validate='one_to_one')
    genes = make_ranking(eligible, pair, tests)
    selected = list(dict.fromkeys([*JSHS, *genes.loc[genes['rank'].notna(), 'disease'].head(10)]))[:10]
    tests.to_csv(out / 'all_feature_tests.csv', index=False)
    tests.loc[tests.discovery].sort_values('q_global_BH').to_csv(out / 'significant_feature_tests.csv', index=False)
    pair.to_csv(out / 'pair_coverage.csv', index=False)
    pd.DataFrame(overlap).to_csv(out / 'shared_strata.csv', index=False)
    genes.to_csv(out / 'syndrome_rankings.csv', index=False)
    grouped(tests, ['group']).to_csv(out / 'group_summary.csv', index=False)
    grouped(tests.loc[tests.disease.isin(selected)], PAIR + ['group']).to_csv(out / 'example_group_summary.csv', index=False)
    tests.loc[tests.disease.isin(selected)].to_csv(out / 'example_all_120.csv', index=False)
    primary_jshs = []
    for name, (category, feature) in JSHS.items():
        exact = baseline.loc[baseline.disease.eq(name) & baseline.canonical_race.eq(category) & baseline.feature.eq(feature)]
        assert len(exact) == 1
        primary_jshs.append(exact.iloc[0][['disease', 'canonical_race', 'feature', 'case_n', 'hedges_g', 'q']].to_dict())
    pd.DataFrame(primary_jshs).to_csv(out / 'jshs_original_associations.csv', index=False)
    report(out, mapping, pair, tests, genes, selected, primary_jshs)
    common.write_json(out / 'provenance.json', {
        'seed': SEED, 'monte_carlo_draws': DRAWS, 'exact_limit': EXACT_LIMIT,
        'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
        'scipy': scipy.__version__, 'statsmodels': statsmodels.__version__,
        'files': core.source_signature([*sources, Path(__file__).resolve()]),
        'outputs_sha256': {p.name: common.sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'provenance.json'},
    })


def grouped(tests, keys):
    return tests.groupby(keys, sort=True).agg(
        feature_tests=('feature', 'size'), discoveries=('discovery', 'sum'),
        unique_discovered_features=('feature', lambda f: f[tests.loc[f.index, 'discovery']].nunique()),
        min_global_q=('q_global_BH', 'min')).reset_index()


def make_ranking(eligible, pair, tests):
    result = []
    for syndrome, cells in eligible.groupby('disease', sort=True):
        stat = tests.loc[tests.disease.eq(syndrome)]
        tested = pair.loc[pair.disease.eq(syndrome) & pair.status.eq('tested')]
        result.append({'disease': syndrome, 'eligible_cohorts': len(cells), 'pairs_tested': len(tested),
                       'total_eligible_cases': int(cells.n_current_gmdb.sum()), 'unique_significant_features':
                       stat.loc[stat.discovery, 'feature'].nunique() if len(tested) else np.nan,
                       'significant_pair_feature_tests': int(stat.discovery.sum()) if len(tested) else np.nan,
                       'minimum_feature_q': stat.q_global_BH.min(),
                       'p_any_120_across_pairs': min(1., len(tested)*tested.p_any_120.min()) if len(tested) else np.nan})
    frame = pd.DataFrame(result).sort_values(
        ['unique_significant_features', 'significant_pair_feature_tests', 'minimum_feature_q', 'disease'],
        ascending=[False, False, True, True]).reset_index(drop=True)
    mask = frame.pairs_tested.gt(0)
    frame.loc[mask, 'rank'] = np.arange(1, mask.sum()+1)
    frame.loc[mask, 'q_any_120_across_syndromes'] = core.bh(frame.loc[mask, 'p_any_120_across_pairs'])
    return frame


def label(disease):
    if disease == 'Hyperphosphatasia with mental retardation syndrome__adb3373e':
        return 'Mabry syndrome (hyperphosphatasia–intellectual disability)'
    return disease.split('__')[0].split(';')[0]


def report(out, mapping, pair, tests, genes, selected, jshs):
    tested = pair.loc[pair.status.eq('tested')]
    lines = ['# Within-syndrome demographic cohort comparisons', '',
             f'Tested {len(tests):,} feature comparisons across {len(tested)} pairs and {tested.disease.nunique()} syndromes. '
             f'{int(tested.permutation_method.eq("exact").sum())} pairs used exact enumeration. '
             f'The other {int(tested.permutation_method.eq("Monte Carlo").sum())} used Monte Carlo permutations. '
             f'Global BH q < 0.05 in **{tests.discovery.sum()}** tests. '
             f'The conservative BY adjustment retained **{tests.q_global_BY.lt(.05).sum()}**. '
             f'The joint 120-feature test identified **{genes.q_any_120_across_syndromes.lt(.05).sum()}** syndromes after BH.',
             f'Nominal p < 0.05 occurred in {tests.p.lt(.05).sum()} comparisons. '
             f'The smallest feature q was {tests.q_global_BH.min():.4g}.',
             '', '## Design', '',
             'Compare GMDB patients within the same syndrome, with one photograph per patient and the frozen primary '
             'QC and five-patient minimum per recorded category. The common strata are age 3–4, 5–6, or 7–9 years '
             'crossed with recorded female or male sex. Missing sex and strata containing only one category do not '
             'contribute. A pair needs at least two patients per category across shared strata. '
             'The pair audit also lists observed category pairs that failed the primary cohort minimum.', '',
             'The two-sided van Elteren statistic sums centered within-stratum Wilcoxon ranks with weights '
             '1/(stratum size + 1). Pooled midranks handle ties and the conditional permutation distribution uses '
             'the observed group counts. It is enumerated for up to 200,000 assignments, otherwise estimated '
             'with 199,999 seeded permutations and the plus-one correction. Positive rank delta means category A '
             'tends to have higher measurements than B in shared strata. Shared-cohort medians are descriptive.',
             '', 'The feature analysis controls BH across all tested pair × feature rows. Counts rank syndromes by distinct '
             'significant measurements, then significant pair × feature rows, smallest feature q and syndrome key. '
             'A separate joint test compares the largest absolute standardized rank statistic across the 120 features '
             'with the same maximum in each synchronized permutation. The syndrome-level joint p uses Bonferroni over '
             'its tested pairs, then BH across testable syndromes. This asks whether at least one feature differs, '
             'rather than whether all 120 differ.', '',
             '## Seven anatomical groups', '']
    lines += [f'- {group}: {n}' for group, n in mapping.groupby('group').size().items()]
    lines += ['', '## Ranked results', '',
              '| Rank | Syndrome | Pairs | Distinct significant features (of 120) | Significant pair × feature tests | Joint q |',
              '|---:|---|---:|---:|---:|---:|']
    for r in genes.loc[genes['rank'].notna()].itertuples():
        lines.append(f'| {int(r.rank)} | {label(r.disease)} | {r.pairs_tested} | {int(r.unique_significant_features)} | '
                     f'{int(r.significant_pair_feature_tests)} | {r.q_any_120_across_syndromes:.4g} |')
    if tests.discovery.sum() == 0:
        lines += ['', 'All tested syndromes tied at zero discoveries. The displayed order follows the prespecified '
                  'tie-breakers and serves only to select examples.']
    lines += ['', '## Ten examples including three JSHS syndromes', '',
              'The examples include the three prespecified JSHS syndromes and the seven highest-ranked remaining syndromes. '
              'The example CSVs provide all 120 results per tested pair and the regional counts.', '']
    for syndrome in selected:
        lines += [f'### {label(syndrome)}', '']
        local = tested.loc[tested.disease.eq(syndrome)]
        original = next((i for i in jshs if i['disease'] == syndrome), None)
        if original:
            lines += [f'JSHS case–reference feature: `{original["feature"]}`, {original["canonical_race"]}, '
                      f'g = {original["hedges_g"]:.3f}, q = {original["q"]:.4g}.', '']
        if local.empty:
            unavailable = pair.loc[pair.disease.eq(syndrome)]
            cohorts = {cat: n for p in unavailable.itertuples()
                       for cat, n in [(p.category_a, p.total_a), (p.category_b, p.total_b)]}
            sizes = ', '.join(f'{cat} {cohorts[cat]}' for cat in common.RACES if cat in cohorts)
            note = f' Patients by observed category: {sizes}.' if sizes else ''
            lines += ['No eligible cross-category comparison.' + note, '']
        for p in local.itertuples():
            subset = tests.loc[tests.disease.eq(syndrome) & tests.category_a.eq(p.category_a) &
                               tests.category_b.eq(p.category_b)]
            counts = subset.groupby('group').discovery.sum()
            regions = ', '.join(f'{group} ({n})' for group, n in counts.items() if n) or 'none'
            lines += [f'- {p.category_a} vs {p.category_b}. {int(p.matched_a)}/{p.total_a} and '
                      f'{int(p.matched_b)}/{p.total_b} patients contribute across {int(p.shared_strata)} shared strata. '
                      f'{int(p.significant_pair_features)}/120 features pass global BH (groups: {regions}). '
                      f'Joint pair p = {p.p_any_120:.4g}.']
            for row in subset.sort_values(['q_global_BH', 'p', 'feature']).head(3).itertuples():
                lines.append(f'  - `{row.feature}`: p = {row.p:.4g}, q = {row.q_global_BH:.4g}, '
                             f'rank delta A − B = {row.rank_delta_a_minus_b:+.3f}.')
            if original:
                row = subset.loc[subset.feature.eq(original['feature'])].iloc[0]
                lines.append(f'  - JSHS feature `{row.feature}`: cross-category p = {row.p:.4g}, '
                             f'q = {row.q_global_BH:.4g}, rank delta A − B = {row.rank_delta_a_minus_b:+.3f}.')
        lines.append('')
    lines += ['## Interpretation', '',
              'These are case-to-case comparisons of measured facial traits in recorded demographic categories. '
              'They can reflect demographic background, recruitment or acquisition differences, as well as '
              'syndrome-associated variation. Establishing a difference in syndrome effects across categories would '
              'require a case–reference interaction analysis. Cohort overlap can be limited, so nonsignificant '
              'results do not establish similarity. Overlapping and correlated features can contribute multiple discoveries.', '',
              'Method reference: [Stratified Wilcoxon–Mann–Whitney test](https://doi.org/10.1002/sim.2441).', '',
              'Reproduce from the repository root: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B '
              'research/within_syndrome_van_elteren/run.py`.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:5]))
    print(genes.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
