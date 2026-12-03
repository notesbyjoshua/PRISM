import numpy as np
import pytest
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from research.selected_five_loo_20261120.run import baseline_target_status, bh_replace, direct_p_g, resolve_one


def test_tied_mann_whitney_matches_scipy_asymptotic_semantics():
    case = np.array([1., 1., 2., 3.])
    reference = np.array([1., 2., 2., 4., 5.])
    p, _ = direct_p_g(case, reference, 'x')
    expected = mannwhitneyu(case, reference, alternative='two-sided', method='auto').pvalue
    assert p == expected


def test_single_replacement_bh_matches_statsmodels_and_crosses_threshold():
    original = np.full(9600, 1.)
    original[0] = .04
    q, perturbed = bh_replace(original, 0, .04)
    expected = multipletests(perturbed, method='fdr_bh')[1]
    np.testing.assert_allclose(q, expected, rtol=1e-13, atol=1e-15)
    assert q[0] >= .05
    q, _ = bh_replace(original, 0, .000001)
    assert q[0] < .05


def test_missing_or_ambiguous_target_is_blocked():
    assert resolve_one(['jaw_bigonial_width'], 'jaw_width') == (None, 'BLOCKED: exact identifier missing or ambiguous')
    assert resolve_one(['disease-a', 'disease-a'], 'disease-a') == (None, 'BLOCKED: exact identifier missing or ambiguous')


def test_non_significant_target_is_not_eligible_for_analysis():
    assert baseline_target_status(False, .01).startswith('BLOCKED')
    assert baseline_target_status(True, .05).startswith('BLOCKED')
    assert baseline_target_status(True, .049) == 'READY'


def test_invalid_family_or_nonfinite_replacement_fails():
    with pytest.raises(ValueError):
        bh_replace(np.array([.01, .02]), 0, .01)
    with pytest.raises(ValueError):
        bh_replace(np.r_[.01, np.full(9599, .2)], 0, np.nan)
