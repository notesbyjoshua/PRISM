import argparse
import itertools
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from plan import TARGETS
from run import BASE, KEYS, OUTPUT, VARIANTS, common, joint_counts, regional

def brute_force(strata):
    pools = [np.vstack([x, y]) for x, y in strata]
    assignments = [itertools.combinations(range(len(pool)), len(x)) for pool, (x, _) in zip(pools, strata)]
    for assignment in itertools.product(*assignments):
        score, variance = np.zeros(pools[0].shape[1]), np.zeros(pools[0].shape[1])
        for pool, subset in zip(pools, assignment):
            mask = np.isin(np.arange(len(pool)), subset)
            a, b = mask.sum(), (~mask).sum()
            n = a + b
            x, y = pool[mask], pool[~mask]
            wins = (x[:, None] > y).sum(axis=(0, 1)) + .5*(x[:, None] == y).sum(axis=(0, 1))
            score += (wins-a*b/2)/(n+1)
            for i, column in enumerate(pool.T):
                ties = np.unique(column, return_counts=True)[1]
                variance[i] += a*b/12*(n+1-(ties**3-ties).sum()/(n*(n-1)))/(n+1)**2
        yield np.divide(score, np.sqrt(variance), out=np.zeros_like(score), where=variance > 0)


def synthetic():
    x = np.array([[1, 1, 4, 2], [2, 2, 1, 2], [2, 2, 5, 2], [3, 3, 2, 2]], float)
    y = np.array([[1, 1, 3, 2], [2, 2, 5, 2], [4, 4, 1, 2]], float)
    strata = [(x[:2], x[2:]), (y[:1], y[1:])]
    ranks, z, variance = regional.rank_strata(strata, 4)
    exact = np.array(list(brute_force(strata)))
    choices = [np.array(v, int) for v in [[0, 1, 2, 3], [1, 2, 3], [2, 3], [0, 1], [0], []]]
    observed, counts = joint_counts(ranks, z, choices, 20, [len(exact)], exact=True)
    np.testing.assert_array_equal(variance == 0, [False, False, False, True])
    for i, cols in enumerate(choices):
        expected_obs = np.mean(z[cols]**2) if len(cols) else 0.
        expected = np.mean(exact[:, cols]**2, axis=1) if len(cols) else np.zeros(len(exact))
        np.testing.assert_allclose(observed[i], expected_obs, atol=1e-13)
        assert counts[0][i] == (expected >= expected_obs-1e-12).sum()
    assert counts[0][3] == counts[0][4]
    _, draws = joint_counts(ranks, z, choices, 33, [10_000, 30_000])
    _, first = joint_counts(ranks, z, choices, 33, [10_000])
    np.testing.assert_array_equal(draws[0], first[0])
    np.testing.assert_allclose(draws[1]/30_000, counts[0]/len(exact), atol=.012)
    assert draws[1][3] == draws[1][4]
    for (_, a), (case, ref) in zip(ranks, strata):
        mask = regional.sample_mask(np.random.default_rng(20), 1000, len(case)+len(ref), a)
        assert np.all(mask.sum(axis=1) == len(case))
    return len(exact)


def verify(out):
    tests = pd.read_csv(out / 'region_tests.csv', float_precision='round_trip')
    original = pd.read_csv(BASE / 'all_region_tests.csv', float_precision='round_trip')
    cov = pd.read_csv(out / 'strata.csv')
    pd.testing.assert_frame_equal(cov, pd.read_csv(BASE / 'stratum_coverage.csv'))
    details = pd.read_csv(out / 'feature_contributions.csv')
    assert len(tests) == 36 and not tests.duplicated(['mode', 'variant', *KEYS]).any()
    for (mode, variant), part in tests.groupby(['mode', 'variant']):
        old = original.loc[original['mode'].eq(mode) & original.statistic.eq('mean_square')].set_index(KEYS)
        assert len(part) == 6 and len(old) == 469
        mc = part.loc[part.method.eq('monte_carlo')]
        np.testing.assert_allclose(mc.p, (mc.extreme+1)/(mc.permutations+1))
        assert part.loc[~part.supported, 'p'].eq(1.).all()
        np.testing.assert_allclose(part.p_locked, old.loc[pd.MultiIndex.from_frame(part[KEYS]), 'p'])
        replaced = old.p.copy()
        replaced.update(part.set_index(KEYS).p)
        for method in ['bh', 'by']:
            np.testing.assert_allclose(part[f'q_{method}_six'], multipletests(part.p, method=f'fdr_{method}')[1])
            q = pd.Series(multipletests(replaced, method=f'fdr_{method}')[1], index=replaced.index)
            np.testing.assert_allclose(part[f'q_{method}_469'], q.loc[pd.MultiIndex.from_frame(part[KEYS])])
        for row in part.itertuples():
            match = details.loc[details['mode'].eq(mode) & details.disease.eq(row.disease) & details.feature.eq(row.feature)]
            if variant != 'full':
                match = match.loc[~match['removed_single' if variant == 'single_out' else 'removed_related']]
            assert row.features == len(match)
            if len(match):
                np.testing.assert_allclose(row.statistic, match.z.pow(2).mean(), atol=1e-12)
            assert (row.case_n, row.reference_n, row.contributing_strata) == tuple(
                cov.loc[cov['mode'].eq(mode) & cov.disease.eq(row.disease) & cov.contributes,
                        ['case_n', 'reference_n', 'contributes']].sum())
    assert tests.loc[~tests.supported].features.eq(0).all()
    assert len(tests.loc[~tests.supported]) == 2
    assert set(tests.variant) == set(VARIANTS)
    replacements = pd.read_csv(out / 'all_469_replacement_tests.csv', float_precision='round_trip')
    assert len(replacements) == 1876
    for _, group in replacements.groupby(['mode', 'variant']):
        assert len(group) == 469 and group.replaced.sum() == 6
        np.testing.assert_array_equal(group.loc[~group.replaced, 'p'], group.loc[~group.replaced, 'p_locked'])
        for method in ['bh', 'by']:
            np.testing.assert_allclose(group[f'q_{method}'], multipletests(group.p, method=f'fdr_{method}')[1])
    plan = pd.read_csv(out / 'removal_plan.csv')
    assert set(zip(plan.disease, plan.feature)) == {(d, f) for d, f, *_ in TARGETS}
    normalization = pd.read_csv(out / 'normalization_tests.csv', float_precision='round_trip')
    for mode, group in normalization.groupby('mode'):
        assert len(group) == 18
        for method in ['bh', 'by']:
            np.testing.assert_allclose(group[f'q_{method}'], multipletests(group.p, method=f'fdr_{method}')[1])
    metadata = json.loads((out / 'provenance.json').read_text())
    for label, base in [('input_sha256', common.ROOT), ('output_sha256', out),
                        ('code_sha256', common.ROOT / 'research/regional_candidate_followup')]:
        for name, sha in metadata[label].items():
            assert common.sha(base / name) == sha, name
    return dict(region_tests=len(tests), normalization_tests=len(normalization), verified_artifacts=len(metadata['output_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=type(OUTPUT))
    args = parser.parse_args()
    result = dict(independent_tied_assignments=synthetic(), status='PASS')
    if args.results:
        result.update(verify(args.results))
    print(json.dumps(result, indent=2))
