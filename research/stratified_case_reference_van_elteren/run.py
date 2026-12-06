import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, rankdata
from scipy.special import gammaln
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.race_stratified_sensitivity import core
from revision_results.race_stratified_20261115 import common

OUTPUT = ROOT / 'local_review/stratified_case_reference_van_elteren_20261206'
KEYS = ['disease', 'feature']
JSHS = [
    ('Coffin-Siris syndrome__46fda5b4', 'chin_height', 'European', 'Coffin–Siris · Chin height'),
    ('Kabuki syndrome__fa463433', 'chin_width', 'Asian', 'Kabuki · Chin width'),
    ('DOWN SYNDROME__9402613d', 'eb_thickness_mean', 'African', 'Down syndrome · Eyebrow area'),
]


def van_elteren(strata, feature_count):
    strata = [(x, y) for x, y in strata if len(x) and len(y)]
    score, variance = np.zeros(feature_count), np.zeros(feature_count)
    pair_weight = 0.
    tiny_variance = np.zeros(feature_count)
    informative = np.zeros(feature_count, int)
    for x, y in strata:
        a, b = len(x), len(y)
        n = a + b
        ranked = rankdata(np.concatenate((x, y)), axis=0) - (n + 1) / 2
        weighted = ranked / (n + 1)
        score += weighted[:a].sum(axis=0)
        component = a * b / (n * (n - 1)) * np.square(weighted).sum(axis=0)
        variance += component
        if min(a, b) < 5:
            tiny_variance += component
        informative += component > 0
        pair_weight += a * b / (n + 1)
    z = np.divide(score, np.sqrt(variance), out=np.zeros_like(score), where=variance > 0)
    p = 2 * norm.sf(np.abs(z))
    if len(strata) == 1:
        x, y = strata[0]
        try:
            p = np.array([mannwhitneyu(a, b, method='auto', alternative='two-sided').pvalue for a, b in zip(x.T, y.T)])
        except ValueError as error:
            raise ValueError('Invalid single-stratum measurements') from error
    delta = np.full_like(score, np.nan) if not pair_weight else 2 * score / pair_weight
    tiny_share = np.divide(tiny_variance, variance, out=np.zeros_like(score), where=variance > 0)
    return p, z, delta, score, variance, tiny_share, informative


def analyze(cases, refs, features, counts, mode):
    rows, subgroup, strata_audit = [], [], []
    sex_groups = ['Female', 'Male'] if mode == 'sensitivity' else ['all']
    for disease, cells in counts.groupby('disease', sort=True):
        original_groups = tuple(sorted(cells.canonical_race))
        eligible_cases = cases.loc[cases.disease.eq(disease)]
        strata, demo = [], []
        for category in original_groups:
            a = eligible_cases.loc[eligible_cases.canonical_race.eq(category)]
            b = refs.loc[refs.canonical_race.eq(category)]
            used_a, used_b = [], []
            for sex in sex_groups:
                x, y = (a, b) if sex == 'all' else (a.loc[a.sex_label.eq(sex)], b.loc[b.sex_label.eq(sex)])
                use = bool(len(x) and len(y))
                strata_audit.append(dict(disease=disease, canonical_race=category, sex=sex, age_band='3–9',
                                        case_n=len(x), reference_n=len(y), contributes=use))
                if use:
                    x, y = x[features].to_numpy(float), y[features].to_numpy(float)
                    strata.append((x, y))
                    used_a.append(x)
                    used_b.append(y)
            if used_a:
                x, y = np.concatenate(used_a), np.concatenate(used_b)
                g = core.effect(x, y) if min(len(x), len(y)) >= 2 else np.full(len(features), np.nan)
                if mode == 'sensitivity':
                    subgroup_p, _, delta, *_ = van_elteren(list(zip(used_a, used_b)), len(features))
                else:
                    subgroup_p = np.full(len(features), np.nan)
                    delta = 2 * mannwhitneyu(x, y, axis=0, method='asymptotic').statistic / (len(x) * len(y)) - 1
                method = 'demographic stratum' if mode == 'primary' else 'pooled over contributing sex strata'
                df = len(x) + len(y) - 2
                j = np.exp(gammaln(df / 2) - .5 * np.log(df / 2) - gammaln((df - 1) / 2)) if df > 1 else np.nan
                se = np.sqrt(j*j*(1/len(x) + 1/len(y)) + g*g/(2*df)) if df > 1 else np.full(len(features), np.nan)
                demo.append(pd.DataFrame(dict(disease=disease, canonical_race=category, feature=features,
                                              case_n=len(x), reference_n=len(y), hedges_g=g, g_ci_low=g-1.96*se,
                                              g_ci_high=g+1.96*se, g_scope=method, rank_delta=delta,
                                              demographic_p=subgroup_p)))
        detail = pd.concat(demo, ignore_index=True) if demo else pd.DataFrame()
        if demo:
            subgroup.append(detail)
            signs = np.sign(np.stack([part.hedges_g for part in demo]))
        else:
            signs = np.empty((0, len(features)))
        positive, negative = (signs > 0).sum(axis=0), (signs < 0).sum(axis=0)
        pattern = np.select(
            [~np.isfinite(signs).any(axis=0), len(demo) == 1 and np.ones(len(features), bool),
             (positive > 0) & (negative > 0), positive == len(demo), negative == len(demo)],
            ['undefined', 'single_group', 'mixed_signs', 'all_positive', 'all_negative'], default='zero_or_undefined')
        p, z, delta, score, variance, tiny_share, informative = van_elteren(strata, len(features))
        rows.append(pd.DataFrame(dict(disease=disease, feature=features, p=p, z=z, rank_delta=delta, score=score,
                                      null_variance=variance, small_stratum_variance_share=tiny_share,
                                      informative_strata=informative,
                                      eligible_demographic_groups=len(original_groups), contributing_groups=len(demo),
                                      contributing_strata=len(strata),
                                      categories='|'.join(part.canonical_race.iloc[0] for part in demo),
                                      case_n=sum(len(x) for x, _ in strata), reference_n=sum(len(y) for _, y in strata),
                                      direction_pattern=pattern, method='weighted_normal' if len(strata)>1 else
                                      ('mann_whitney_auto' if strata else 'unsupported'))))
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows['q_bh'] = core.bh(all_rows.p)
    all_rows['q_by'] = multipletests(all_rows.p, method='fdr_by')[1]
    np.testing.assert_allclose(all_rows.q_bh, multipletests(all_rows.p, method='fdr_bh')[1], rtol=1e-12, atol=1e-15)
    return all_rows, pd.concat(subgroup, ignore_index=True), pd.DataFrame(strata_audit)


def overlaps(frame, original, correction):
    original_significant = original.loc[original['q_'+correction].lt(.05)]
    reference = original_significant.groupby(KEYS).agg(
        original_discovery_groups=('canonical_race', 'size'),
        original_positive_groups=('hedges_g', lambda g: g.gt(0).sum()),
        original_negative_groups=('hedges_g', lambda g: g.lt(0).sum())).reset_index()
    table = frame.merge(reference, on=KEYS, how='left', validate='one_to_one')
    table['original_discovery_groups'] = table.original_discovery_groups.fillna(0).astype(int)
    before = table.original_discovery_groups.gt(0)
    after = table['q_'+correction].lt(.05)
    table['overlap'] = np.select([before & after, before, after], ['both', 'original_only', 'combined_only'], 'neither')
    return table


def summary(frame, table_bh, table_by):
    result = {}
    for label, selected in [('all', frame), ('single_group', frame.loc[frame.contributing_groups.eq(1)]),
                            ('multi_group', frame.loc[frame.contributing_groups.gt(1)]),
                            ('unsupported', frame.loc[frame.contributing_groups.eq(0)])]:
        row = {'tests': len(selected), 'syndromes': selected.disease.nunique(), 'raw_p_lt_005': int(selected.p.lt(.05).sum()),
               'bh_q_lt_005': int(selected.q_bh.lt(.05).sum()), 'by_q_lt_005': int(selected.q_by.lt(.05).sum()),
               'direction_patterns': selected.direction_pattern.value_counts().to_dict()}
        for correction, table in [('bh', table_bh), ('by', table_by)]:
            vc = table.loc[selected.index, 'overlap'].value_counts()
            row[correction+'_overlap'] = {name: int(vc.get(name, 0)) for name in
                                         ['both', 'original_only', 'combined_only', 'neither']}
        result[label] = row
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = common.private_output(args.output_dir)
    cases, pool, features, definitions, _, counts, original, sampling, sources = core.load_baseline()
    refs = common.sample_reference(pool, sampling['quotas'], sampling['seed'])
    cells = counts.loc[counts.eligible]
    assert (cells.n_current_gmdb.sum(), cells.disease.nunique(), len(refs), len(features), len(original)) == (736, 67, 889, 120, 9600)
    assert refs.age.eq('3-9').all() and cases.conditional_age_years.between(3, 10, inclusive='left').all()
    original = original.rename(columns={'q': 'q_bh'})
    original['q_by'] = multipletests(original.p, method='fdr_by')[1]
    metadata = definitions[['feature', 'anatomical_region']]
    result, detail, aggregate = {}, {}, {}
    from verify import verify_real
    from report import write_outputs
    for mode in ['primary', 'sensitivity']:
        frame, demo, audit = analyze(cases, refs, features, cells, mode)
        assert len(frame) == 8040 and not frame.duplicated(KEYS).any()
        frame = frame.merge(metadata, on='feature', validate='many_to_one')
        demo = demo.merge(original[['disease', 'canonical_race', 'feature', 'p', 'q_bh', 'q_by', 'hedges_g']],
                          on=['disease', 'canonical_race', 'feature'], validate='one_to_one',
                          suffixes=('', '_original'))
        if mode == 'primary':
            demo['demographic_p'] = demo.p
        result[mode], detail[mode] = frame, demo
        aggregate[mode] = summary(frame, overlaps(frame, original, 'bh'), overlaps(frame, original, 'by'))
        frame.to_csv(out / f'{mode}_all_tests.csv', index=False)
        demo.to_csv(out / f'{mode}_demographic_effects.csv', index=False)
        audit.to_csv(out / f'{mode}_stratum_coverage.csv', index=False)
        for tag in ['bh', 'by']:
            overlaps(frame, original, tag).to_csv(out / f'{mode}_{tag}_overlap.csv', index=False)
    verification = verify_real(cases, refs, features, cells, original, result, detail)
    common.write_json(out / 'verification.json', verification)
    common.write_json(out / 'aggregate_results.json', {
        'baseline': 'PRISM_RACE_STRATIFIED_20261115', 'cases': 736, 'syndromes': 67, 'references': 889,
        'features': 120, 'original_bh_demographic_discoveries': int(original.q_bh.lt(.05).sum()),
        'original_unique_bh_discoveries': len(original.loc[original.q_bh.lt(.05), KEYS].drop_duplicates()),
        'original_by_demographic_discoveries': int(original.q_by.lt(.05).sum()),
        'original_unique_by_discoveries': len(original.loc[original.q_by.lt(.05), KEYS].drop_duplicates()),
        'sensitivity_age_resolution': 'One common broad age band (3–9); no finer age adjustment',
        **aggregate,
    })
    write_outputs(out, result, detail, aggregate)
    common.write_json(out / 'provenance.json', {
        'source_sha256': core.source_signature(sources),
        'code_sha256': core.source_signature(list(Path(__file__).resolve().parent.glob('*.py'))),
        'versions': {name: importlib.metadata.version(name) for name in ['numpy','pandas','scipy','statsmodels','matplotlib']},
        'output_sha256': {str(p.relative_to(out)): common.sha(p) for p in sorted(out.rglob('*'))
                          if p.is_file() and p.name != 'provenance.json'},
    })
    print(json.dumps({k: v['all'] for k, v in aggregate.items()}, indent=2))


if __name__ == '__main__':
    main()
