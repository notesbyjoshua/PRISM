import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from run import OUTPUT, REGIONS, adjust, common, exact_scores, permutation_counts, rank_strata, sample_mask, statistics


def independent_z(strata):
    scores = np.zeros(strata[0][0].shape[1])
    var = np.zeros_like(scores)
    for x, y in strata:
        a, b = len(x), len(y)
        n = a + b
        win = (x[:, None] > y).sum(axis=(0, 1))
        tie = (x[:, None] == y).sum(axis=(0, 1))
        scores += (win + .5*tie - a*b/2)/(n+1)
        for j, values in enumerate(np.vstack([x, y]).T):
            counts = np.unique(values, return_counts=True)[1]
            var[j] += a*b/12 * (n+1 - (counts**3-counts).sum()/(n*(n-1))) / (n+1)**2
    return np.divide(scores, np.sqrt(var), out=np.zeros_like(scores), where=var > 0)


def brute_force(strata):
    pools = [np.vstack([a, b]) for a, b in strata]
    permutations = [list(itertools.combinations(range(len(pool)), len(x))) for pool, (x, _) in zip(pools, strata)]
    for assignment in itertools.product(*permutations):
        groups = []
        for pool, indices in zip(pools, assignment):
            mask = np.isin(np.arange(len(pool)), indices)
            groups.append((pool[mask], pool[~mask]))
        yield independent_z(groups)


def synthetic():
    rng = np.random.default_rng(863)
    a = np.array([[1, 3, 3], [2, 7, 3], [2, 6, 3], [4, 2, 3], [6, 5, 3]], float)
    b = np.array([[1, 4, 3], [1, 7, 3], [3, 2, 3], [4, 3, 3]], float)
    strata = [(a[:2], a[2:]), (b[:1], b[1:])]
    ranks, observed, variance = rank_strata(strata, 3)
    exact = np.array(list(brute_force(strata)))
    np.testing.assert_allclose(observed, independent_z(strata), atol=1e-13)
    np.testing.assert_allclose(exact_scores(ranks), exact, atol=1e-13)
    assert variance[-1] == observed[-1] == 0
    z = rank_strata(strata[:1], 3)[1]
    u = mannwhitneyu(*strata[0], axis=0).statistic
    single_var = rank_strata(strata[:1], 3)[2][:2] * (len(a)+1)**2
    np.testing.assert_allclose(z[:2], (u[:2]-3)/np.sqrt(single_var))
    sizes = np.array([2, 1])
    expected = (statistics(exact, sizes) >= statistics(observed, sizes)-1e-12).sum(axis=0)
    np.testing.assert_array_equal(permutation_counts(ranks, observed, sizes, rng, len(exact), exact=True), expected)
    mc_n = 40_000
    actual = permutation_counts(ranks, observed, sizes, rng, mc_n)
    np.testing.assert_allclose(actual/mc_n, expected/len(exact), atol=.012)
    for a_count in [1, 2, 4]:
        masks = sample_mask(rng, 20_000, 5, a_count)
        assert np.all(masks.sum(axis=1) == a_count)
        _, counts = np.unique(masks, axis=0, return_counts=True)
        np.testing.assert_allclose(counts/len(masks), np.repeat(1/len(counts), len(counts)), atol=.012)
    latent = rng.normal(size=(14, 1))
    correlated = np.round(.85*latent + rng.normal(scale=.35, size=(14, 4)), 1)
    groups = [(correlated[:3], correlated[3:7]), (correlated[7:10], correlated[10:])]
    ranked, _, _ = rank_strata(groups, 4)
    null_scores = exact_scores(ranked)
    null_stat = statistics(null_scores, np.array([4]))
    null_p = (null_stat[None, :, :, :] >= null_stat[:, None, :, :]-1e-12).mean(axis=1)
    for alpha in [.01, .05, .1]:
        assert np.all((null_p <= alpha).mean(axis=0) <= alpha)
    single, _, _ = rank_strata([(x[:, :1], y[:, :1]) for x, y in groups], 1)
    dup, _, _ = rank_strata([(np.repeat(x[:, :1], 7, axis=1), np.repeat(y[:, :1], 7, axis=1)) for x, y in groups], 7)
    np.testing.assert_allclose(statistics(exact_scores(single), np.array([1])),
                               statistics(exact_scores(dup), np.array([7])), atol=1e-13)
    z = rank_strata([], 3)
    assert z[0] == [] and not z[1].any() and not z[2].any()
    return dict(independent_exact_assignments=len(exact), correlated_null_assignments=len(null_scores),
                checks=['ties', 'constant and unsupported features', 'single-stratum U', 'exact tails',
                        'Monte Carlo tails', 'fixed stratum counts and uniform subsets',
                        'synchronized correlated ranks', 'duplicate invariance', 'conditional null calibration'])


def verify_outputs(out):
    frame = pd.read_csv(out / 'all_region_tests.csv', float_precision='round_trip')
    mapping = pd.read_csv(out / 'feature_region_mapping.csv')
    expected = {region: n for region, (n, _) in REGIONS.items()}
    assert len(mapping) == mapping.feature.nunique() == 120
    assert mapping.anatomical_region.value_counts().to_dict() == expected
    assert len(frame) == 1876 and not frame.duplicated(['mode', 'statistic', 'disease', 'anatomical_region']).any()
    for _, part in frame.groupby(['mode', 'statistic']):
        assert len(part) == 469 and part.disease.nunique() == 67
        for method in ['bh', 'by']:
            np.testing.assert_allclose(part[f'q_{method}'], multipletests(part.p, method=f'fdr_{method}')[1], atol=1e-14)
        mc = part.loc[part.method.eq('monte_carlo')]
        np.testing.assert_allclose(mc.p, (mc.extreme+1)/(mc.permutations+1))
        assert mc.permutations.ge(100_000).all() and mc.p.gt(0).all()
        exact = part.loc[part.method.eq('exact')]
        np.testing.assert_allclose(exact.p, exact.extreme/exact.permutations)
        assert part.loc[~part.supported, 'p'].eq(1).all()
        rebuilt = adjust(part)
        assert rebuilt.mc_bh_borderline.equals(part.mc_bh_borderline)
    exact_count = int(frame.method.eq('exact').sum())
    for mode in ['primary', 'sex']:
        feature = pd.read_csv(out / f'{mode}_feature_contributions.csv')
        assert len(feature) == 8040
        summary = feature.groupby(['disease', 'anatomical_region']).agg(q_stat=('z_squared', 'mean'),
                      shares=('contribution_share', 'sum'))
        observed = frame.loc[frame['mode'].eq(mode) & frame.statistic.eq('mean_square')].set_index(summary.index.names)
        np.testing.assert_allclose(summary.q_stat, observed.loc[summary.index].observed, atol=1e-13)
        np.testing.assert_allclose(summary.shares, summary.q_stat.gt(0), atol=1e-13)
    provenance = json.loads((out / 'provenance.json').read_text())
    for name, sha in provenance['output_sha256'].items():
        assert common.sha(out / name) == sha, name
    for name, sha in provenance['input_sha256'].items():
        assert common.sha(common.ROOT / name) == sha, name
    return dict(planned_region_tests=len(frame), exact_region_tests=exact_count,
                verified_artifacts=len(provenance['output_sha256']), correction_families=4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    checks = synthetic()
    if args.results:
        checks.update(verify_outputs(args.results))
    print(json.dumps(checks, indent=2))
