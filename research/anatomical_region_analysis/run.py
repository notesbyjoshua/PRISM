import argparse
import importlib.metadata
import itertools
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.stratified_case_reference_van_elteren.run import JSHS, OUTPUT as FEATURE_RESULTS, common, core

OUTPUT = ROOT / 'local_review/anatomical_region_analysis_20261213'
REGIONS = {
    'Eyes and gaze': (45, ['eyes / orbital dimensions', 'ocular position / iris / gaze']),
    'Eyebrows': (20, ['eyebrows']),
    'Nose': (17, ['nose']),
    'Mouth and philtrum': (15, ['philtrum / mouth / lips']),
    'Face and forehead': (10, ['global face shape / proportions', 'forehead']),
    'Cheeks and midface': (8, ['cheeks / malar region']),
    'Chin and jaw': (5, ['chin / jaw']),
}
KEYS = ['disease', 'anatomical_region']
SEED = 20261213
EXACT_LIMIT = 100_000
BATCH = 2048
SHORTLIST = ROOT / 'local_review/van_elteren_discovery_review_20261206/shortlist.csv'


def region_mapping(definitions, features):
    source_to_region = {source: region for region, (_, sources) in REGIONS.items() for source in sources}
    indexed = definitions.set_index('feature')
    assert indexed.index.is_unique
    mapping = indexed.loc[features].reset_index()
    assert len(mapping) == len(definitions) == len(set(features)) == 120
    mapping = mapping.rename(columns={'anatomical_region': 'source_region'})
    mapping['anatomical_region'] = mapping.source_region.map(source_to_region)
    assert mapping.anatomical_region.value_counts().to_dict() == {r: n for r, (n, _) in REGIONS.items()}
    mapping = mapping.sort_values('anatomical_region', key=lambda s: s.map(list(REGIONS).index), kind='stable')
    return mapping.reset_index(drop=True)


def rank_strata(strata, feature_count):
    ranks, variance = [], np.zeros(feature_count)
    for x, y in strata:
        a, b = len(x), len(y)
        n = a + b
        assert a and b and np.isfinite(x).all() and np.isfinite(y).all()
        weighted = (rankdata(np.vstack([x, y]), axis=0) - (n + 1)/2) / (n + 1)
        variance += a*b/(n*(n-1)) * np.square(weighted).sum(axis=0)
        ranks.append((weighted, a))
    scale = np.divide(1, np.sqrt(variance), out=np.zeros_like(variance), where=variance > 0)
    observed = sum((r[:a].sum(axis=0) for r, a in ranks), np.zeros(feature_count)) * scale
    return [(np.ascontiguousarray(r*scale), a) for r, a in ranks], observed, variance


def sample_mask(rng, rows, n, a):
    k = min(a, n-a)
    mask = np.zeros((rows, n), dtype=bool)
    row = np.arange(rows)
    for j in range(n-k, n):
        draw = rng.integers(j+1, size=rows)
        mask[row, np.where(mask[row, draw], j, draw)] = True
    return ~mask if a > k else mask


def statistics(z, sizes):
    squared = np.square(z)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    mean = np.add.reduceat(squared, starts, axis=-1) / sizes
    maximum = np.sqrt(np.maximum.reduceat(squared, starts, axis=-1))
    return np.stack([mean, maximum], axis=-2)


def exact_scores(ranks):
    choices = [np.array([r[list(ids)].sum(axis=0) for ids in itertools.combinations(range(len(r)), a)])
               for r, a in ranks]
    scores = choices[0]
    for other in choices[1:]:
        scores = (scores[:, None, :] + other[None, :, :]).reshape(-1, scores.shape[1])
    return scores


def permutation_counts(ranks, observed, sizes, rng, draws, exact=False):
    threshold = statistics(observed, sizes)
    threshold -= 1e-12 * np.maximum(1, threshold)
    hits = np.zeros_like(threshold, dtype=np.int64)
    if exact:
        scores = exact_scores(ranks)
        return (statistics(scores, sizes) >= threshold).sum(axis=0)
    for start in range(0, draws, BATCH):
        rows = min(BATCH, draws-start)
        scores = np.zeros((rows, len(observed)))
        for r, a in ranks:
            mask = sample_mask(rng, rows, len(r), a)
            scores += mask.astype(float) @ r
        hits += (statistics(scores, sizes) >= threshold).sum(axis=0)
    return hits


def tail_interval(hits, draws):
    low = beta.ppf(.025, np.maximum(hits, 1), draws-hits+1)
    high = beta.ppf(.975, hits+1, np.maximum(draws-hits, 1))
    return np.where(hits == 0, 0, low), np.where(hits == draws, 1, high)


def adjust(frame):
    frame = frame.copy()
    for method in ('bh', 'by'):
        frame[f'q_{method}'] = multipletests(frame.p, method=f'fdr_{method}')[1]
        low = multipletests(frame.mc_p_low, method=f'fdr_{method}')[1]
        high = multipletests(frame.mc_p_high, method=f'fdr_{method}')[1]
        frame[f'mc_{method}_borderline'] = (low < .05) & (high >= .05)
    np.testing.assert_allclose(frame.q_bh, core.bh(frame.p), atol=1e-15, rtol=1e-12)
    return frame


def build_strata(cases, refs, cells, mode, features):
    for disease, disease_cells in cells.groupby('disease', sort=True):
        coverage, strata = [], []
        for cell in disease_cells.itertuples():
            group = cell.canonical_race
            a = cases.loc[cases.disease.eq(disease) & cases.canonical_race.eq(group)]
            b = refs.loc[refs.canonical_race.eq(group)]
            assert len(a) == cell.n_current_gmdb and len(a) >= 5
            for sex in (['Female', 'Male'] if mode == 'sex' else ['all']):
                x, y = (a, b) if sex == 'all' else (a.loc[a.sex_label.eq(sex)], b.loc[b.sex_label.eq(sex)])
                used = bool(len(x) and len(y))
                coverage.append(dict(mode=mode, disease=disease, canonical_race=group, sex=sex,
                                     age_band='3–9', case_n=len(x), reference_n=len(y), contributes=used))
                if used:
                    strata.append((x[features].to_numpy(float), y[features].to_numpy(float)))
        yield disease, len(disease_cells), coverage, strata


def evaluate(disease, mode, group_count, strata, observed_feature, sizes, draws, seed):
    ranks, z, variance = rank_strata(strata, sum(sizes))
    np.testing.assert_allclose(z, observed_feature.z, atol=3e-12, rtol=1e-12)
    np.testing.assert_allclose(variance, observed_feature.null_variance, atol=3e-12, rtol=1e-12)
    assignments = math.prod(math.comb(len(r), a) for r, a in ranks)
    exact = bool(strata) and assignments <= EXACT_LIMIT
    b = assignments if exact else draws
    observed = statistics(z, sizes)
    hits = permutation_counts(ranks, z, sizes, np.random.default_rng(seed), b, exact) if strata else np.zeros_like(observed, dtype=int)
    supported = np.add.reduceat(variance > 0, np.r_[0, np.cumsum(sizes)[:-1]]) > 0
    p = hits/b if exact else (hits+1)/(b+1)
    low, high = (p.copy(), p.copy()) if exact else tail_interval(hits, b)
    for values in [p, low, high]:
        values[:, ~supported] = 1.
    rows = []
    for i, statistic in enumerate(['mean_square', 'max_abs']):
        for j, region in enumerate(REGIONS):
            method = ('exact' if exact else 'monte_carlo') if supported[j] else 'unsupported'
            rows.append(dict(mode=mode, statistic=statistic, disease=disease, anatomical_region=region,
                             eligibility_scope='single' if group_count == 1 else 'multi',
                             supported=bool(supported[j]), features=int(sizes[j]), observed=observed[i, j],
                             p=p[i, j], mc_p_low=low[i, j], mc_p_high=high[i, j], method=method,
                             permutations=int(b) if supported[j] else 0, extreme=int(hits[i, j]),
                             seed=int(seed), zero_variance_features=int((variance[np.repeat(np.arange(len(sizes)), sizes) == j] == 0).sum())))
    return rows


def load_inputs():
    cases, pool, features, definitions, _, counts, original, sampling, sources = core.load_baseline()
    refs = common.sample_reference(pool, sampling['quotas'], sampling['seed'])
    cells = counts.loc[counts.eligible].copy()
    eligible = cases.merge(cells[['disease', 'canonical_race']], on=['disease', 'canonical_race'], validate='many_to_one')
    assert (len(eligible), eligible.patient_id.nunique(), cells.disease.nunique(), len(refs),
            refs.file.nunique(), len(features), len(cells), len(original)) == (736, 736, 67, 889, 889, 120, 80, 9600)
    assert refs.age.eq('3-9').all() and eligible.conditional_age_years.between(3, 10, inclusive='left').all()
    mapping = region_mapping(definitions, features)
    fe = {}
    for mode, name in [('primary', 'primary'), ('sex', 'sensitivity')]:
        path = FEATURE_RESULTS / f'{name}_all_tests.csv'
        frame = pd.read_csv(path, float_precision='round_trip')
        assert len(frame) == 8040 and not frame.duplicated(['disease', 'feature']).any()
        fe[mode] = frame.merge(mapping[['feature', 'anatomical_region']], on='feature',
                               validate='many_to_one', suffixes=('_source', ''))
        assert fe[mode].anatomical_region_source.eq(fe[mode].feature.map(mapping.set_index('feature').source_region)).all()
        sources.append(path)
    shortlist = pd.read_csv(SHORTLIST)[['disease', 'feature']]
    candidates = pd.concat([pd.DataFrame(JSHS, columns=['disease', 'feature', 'recorded_category', 'label']),
                            shortlist.assign(recorded_category='Combined', label='Discovery review shortlist')])
    assert len(candidates) == 6 and not candidates.duplicated(['disease', 'feature']).any()
    sources += [SHORTLIST, common.ROOT / 'local_review/race_stratified_20261115/exact_120_feature_definitions.csv']
    return eligible, refs, cells, mapping, fe, candidates, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--draws', type=int, default=100_000)
    parser.add_argument('--diagnostic-draws', type=int, default=500_000)
    args = parser.parse_args()
    if args.draws < 100_000 or args.diagnostic_draws < args.draws:
        parser.error('Use at least 100,000 fixed draws and at least as many independent diagnostic draws')
    start = time.perf_counter()
    out = common.private_output(args.output_dir)
    cases, refs, cells, mapping, feature_results, candidates, sources = load_inputs()
    features = mapping.feature.tolist()
    sizes = np.array([n for n, _ in REGIONS.values()])
    rows, coverage, jobs = [], [], {}
    for i, (mode, frame) in enumerate(feature_results.items()):
        groups = {disease: subset.set_index('feature').loc[features] for disease, subset in frame.groupby('disease')}
        for j, (disease, n, audit, strata) in enumerate(build_strata(cases, refs, cells, mode, features)):
            seed = SEED + 1000*i + j
            job = (disease, mode, n, strata, groups[disease], sizes)
            jobs[mode, disease] = (job, seed)
            coverage.extend(audit)
            rows.extend(evaluate(*job, args.draws, seed))
            if (j+1) % 10 == 0 or j == 66:
                print(f'{mode}: {j+1}/67 syndromes in {time.perf_counter()-start:.1f}s', flush=True)
    tests = pd.concat([adjust(frame) for _, frame in pd.DataFrame(rows).groupby(['mode', 'statistic'])], ignore_index=True)
    assert tests.groupby(['mode', 'statistic']).size().eq(469).all()
    flagged = tests.loc[tests.mc_bh_borderline | tests.mc_by_borderline, ['mode', 'disease']].drop_duplicates()
    diagnostics = []
    for mode, disease in flagged.itertuples(index=False, name=None):
        job, seed = jobs[mode, disease]
        diagnostics.extend(evaluate(*job, args.diagnostic_draws, seed + 10_000))
    print(f'Independent uncertainty checks: {len(flagged)} syndrome/design combinations', flush=True)
    diagnostic = pd.DataFrame(diagnostics, columns=pd.DataFrame(rows).columns)
    if len(diagnostic):
        columns = ['mode', 'statistic', *KEYS]
        replacement = tests.drop(columns=['q_bh', 'q_by', 'mc_bh_borderline', 'mc_by_borderline']).set_index(columns)
        replacement.update(diagnostic.set_index(columns))
        updated = pd.concat([adjust(frame) for _, frame in replacement.reset_index().groupby(['mode', 'statistic'])])
        comparison = updated[columns + ['q_bh', 'q_by', 'mc_bh_borderline', 'mc_by_borderline']].merge(
            tests[columns + ['q_bh', 'q_by', 'mc_bh_borderline', 'mc_by_borderline']], on=columns,
            suffixes=('_diagnostic', '_fixed'), validate='one_to_one')
    else:
        comparison = pd.DataFrame()
    metadata = dict(seed=SEED, fixed_draws=args.draws, diagnostic_draws=args.diagnostic_draws,
                    exact_assignment_limit=EXACT_LIMIT, runtime_seconds=round(time.perf_counter()-start, 2),
                    input_sha256=core.source_signature(sources), python=platform.python_version(),
                    versions={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'statsmodels', 'matplotlib']})
    from report import write_report
    write_report(out, tests, diagnostic, comparison, pd.DataFrame(coverage), mapping, feature_results,
                 candidates, metadata, REGIONS, common)


if __name__ == '__main__':
    main()
