import itertools
import math

import numpy as np
from scipy.stats import chi2, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from run import van_elteren


def independent(strata):
    s, v, d = 0., 0., 0.
    for x, y in strata:
        if not len(x) or not len(y):
            continue
        a, b = len(x), len(y)
        n = a + b
        u = (x[:, None] > y).sum() + .5 * (x[:, None] == y).sum()
        ties = np.unique(np.r_[x, y], return_counts=True)[1]
        s += (u - a*b/2) / (n+1)
        v += a*b/12 * (n+1 - sum(int(t)**3-int(t) for t in ties)/(n*(n-1))) / (n+1)**2
        d += a*b/(n+1)
    z = s / math.sqrt(v) if v else 0.
    return s, v, z, 2*s/d if d else np.nan, chi2.sf(z*z, 1)


def verify_real(cases, refs, features, cells, original, results, details):
    single_checks = 0
    for mode, frame in results.items():
        for method, column in [('fdr_bh', 'q_bh'), ('fdr_by', 'q_by')]:
            np.testing.assert_allclose(frame[column], multipletests(frame.p, method=method)[1], rtol=1e-12)
        assert len(frame) == 8040 and frame.p.between(0, 1).all() and frame.rank_delta.dropna().abs().le(1+1e-12).all()
        assert frame.loc[frame.contributing_strata.eq(0), 'p'].eq(1).all()
    primary = results['primary']
    assert primary.groupby('disease').case_n.first().sum() == 736
    exact = primary.loc[primary.contributing_groups.eq(1), ['disease', 'feature', 'p']]
    original_single = original.loc[original.disease.isin(exact.disease), ['disease', 'feature', 'p']]
    same = exact.merge(original_single, on=['disease', 'feature'], validate='one_to_one')
    np.testing.assert_allclose(same.p_x, same.p_y, atol=0, rtol=1e-12)
    single_checks += len(same)
    demo = details['primary']
    assert len(demo) == 9600
    np.testing.assert_allclose(demo.hedges_g, demo.hedges_g_original, equal_nan=True, rtol=1e-11, atol=1e-13)
    spot_checks = 0
    spot_features = list(dict.fromkeys([*features[::12], 'chin_height', 'chin_width', 'eb_thickness_mean']))
    for syndrome, groups in cells.groupby('disease'):
        case = cases.loc[cases.disease.eq(syndrome)]
        for mode, frame in results.items():
            target = frame.loc[frame.disease.eq(syndrome)].set_index('feature')
            for feature in spot_features:
                strata = []
                for race in groups.canonical_race:
                    a, b = case.loc[case.canonical_race.eq(race)], refs.loc[refs.canonical_race.eq(race)]
                    for sex in ['Female', 'Male'] if mode == 'sensitivity' else [None]:
                        x, y = (a, b) if sex is None else (a.loc[a.sex_label.eq(sex)], b.loc[b.sex_label.eq(sex)])
                        if len(x) and len(y):
                            strata.append((x[feature].to_numpy(float), y[feature].to_numpy(float)))
                s, v, z, d, p = independent(strata)
                if len(strata) == 1:
                    p = mannwhitneyu(*strata[0], method='auto').pvalue
                row = target.loc[feature]
                np.testing.assert_allclose([row.score, row.null_variance, row.z, row.rank_delta, row.p],
                                           [s, v, z, d, p], rtol=2e-11, atol=2e-13, equal_nan=True)
                spot_checks += 1
    return {'status': 'PASS', 'primary_single_group_mann_whitney_equivalences': single_checks,
            'primary_demographic_hedges_g_replays': len(demo), 'independent_real_feature_checks': spot_checks,
            'bh_by_families_verified': 4}


def synthetic():
    def col(x):
        return np.array(x, float)[:, None]

    tied = (col([1, 3, 3, 5]), col([2, 3, 4, 5, 6]))
    untied = (col([6, 7, 9]), col([1, 2, 3, 4]))
    constant = (col([2, 2]), col([2, 2, 2]))
    empty = (col([]), col([1, 2]))
    for x, y in [tied, untied, constant]:
        out = van_elteren([(x, y), empty], 1)
        np.testing.assert_allclose(out[0], mannwhitneyu(x[:, 0], y[:, 0], method='auto').pvalue)
    for strata in [[tied, untied, empty], [constant, constant], [empty]]:
        r = van_elteren(strata, 1)
        expected = independent([(x[:, 0], y[:, 0]) for x, y in strata])
        np.testing.assert_allclose([r[i][0] for i in [3, 4, 1, 2, 0]], expected, atol=1e-14, equal_nan=True)
    exact_scores = []
    for x, y in [tied, untied]:
        pool = np.r_[x[:, 0], y[:, 0]]
        a, b = len(x), len(y)
        values = []
        for indices in itertools.combinations(range(len(pool)), a):
            keep = np.isin(np.arange(len(pool)), indices)
            u = mannwhitneyu(pool[keep], pool[~keep], method='asymptotic').statistic
            values.append((u-a*b/2)/(len(pool)+1))
        exact_scores.append(np.array(values))
    enumerated = np.add.outer(*exact_scores).ravel()
    np.testing.assert_allclose(enumerated.mean(), 0, atol=1e-14)
    np.testing.assert_allclose(enumerated.var(), van_elteren([tied, untied], 1)[4][0])
    p = [0.001, .03, .04, .9]
    np.testing.assert_allclose(multipletests(p, method='fdr_bh')[1], [.004, .053333333333333, .053333333333333, .9])
    np.testing.assert_allclose(multipletests(p, method='fdr_by')[1], [.008333333333333, .111111111111111, .111111111111111, 1])
    print('Synthetic verification passed: single strata, ties, constant and missing strata, enumerated null variance, BH and BY.')


if __name__ == '__main__':
    synthetic()
