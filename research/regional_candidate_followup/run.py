import argparse
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.anatomical_region_analysis import run as regional
from research.stratified_case_reference_van_elteren.run import van_elteren
from plan import NORMALIZERS, TARGETS

common, core = regional.common, regional.core
BASE = regional.OUTPUT
OUTPUT = ROOT / 'local_review/regional_candidate_followup_20261214'
BASE_DRAWS = 100_000
DRAWS = 1_000_000
CHECK_DRAWS = 3_000_000
VARIANTS = ('full', 'single_out', 'related_out')
METHODS = ('bh', 'by')
KEYS = ['disease', 'anatomical_region']


def confirm_hashes(folder):
    provenance = json.loads((folder / 'provenance.json').read_text())
    for field, base in [('input_sha256', ROOT), ('output_sha256', folder)]:
        for name, digest in provenance[field].items():
            if common.sha(base / name) != digest:
                raise ValueError(f'Locked input differs from provenance: {name}')
    return provenance


def load_inputs(out):
    provenance = confirm_hashes(BASE)
    assert provenance['fixed_draws'] == BASE_DRAWS and provenance['seed'] == regional.SEED
    assert provenance['exact_assignment_limit'] == regional.EXACT_LIMIT
    for name in ['run.py', 'verify.py']:
        assert common.sha(ROOT / 'research/anatomical_region_analysis' / name) == provenance['code_sha256'][name]
    cases, refs, cells, mapping, feature, candidates, sources = regional.load_inputs()
    locked = pd.read_csv(BASE / 'all_region_tests.csv', float_precision='round_trip')
    coverage = pd.read_csv(BASE / 'stratum_coverage.csv')
    expected = pd.read_csv(BASE / 'clinical_candidate_regions.csv', float_precision='round_trip')
    plan = pd.DataFrame(TARGETS, columns=['disease', 'feature', 'label', 'anatomical_region', 'scale_power',
                                         'related_features', 'geometry_rationale'])
    assert set(map(tuple, plan[['disease', 'feature']].to_numpy())) == set(map(tuple, candidates[['disease', 'feature']].to_numpy()))
    assert not plan.duplicated(KEYS).any()
    plan = plan.merge(expected[['disease', 'feature', 'anatomical_region', 'contribution_share', 'q_bh_region']],
                      on=['disease', 'feature', 'anatomical_region'], validate='one_to_one')
    assert len(plan) == 6
    definitions = mapping.set_index('feature')
    for row in plan.itertuples():
        region = set(mapping.loc[mapping.anatomical_region.eq(row.anatomical_region), 'feature'])
        assert row.feature in row.related_features and set(row.related_features) <= region
        assert len(set(row.related_features)) == len(row.related_features)
    for name in NORMALIZERS:
        assert '/ bizygomatic_width' in definitions.loc[name, 'formula']
    extractor_path = 'src/facekit/core/geometric/extractor.py'
    commit = definitions.source_commit.unique().item()
    extractor = subprocess.check_output(['git', '-C', str(ROOT / 'FaceKit'), 'show', f'{commit}:{extractor_path}'])
    import hashlib
    assert hashlib.sha256(extractor).hexdigest() == definitions.extractor_sha256.unique().item()
    plan.to_csv(out / 'removal_plan.csv', index=False)
    sources += [BASE / name for name in ['provenance.json', 'all_region_tests.csv', 'stratum_coverage.csv',
                                        'clinical_candidate_regions.csv', 'feature_region_mapping.csv']]
    return cases, refs, cells, mapping, feature, plan, locked, coverage, sources


def projection(selections, features):
    weights = np.zeros((features, len(selections)))
    for j, selection in enumerate(selections):
        if len(selection):
            weights[selection, j] = 1/len(selection)
    return weights


def joint_counts(ranks, z, selections, seed, budgets, exact=False):
    weights = projection(selections, len(z))
    observed = np.square(z) @ weights
    threshold = observed - 1e-12 * np.maximum(1, observed)
    if exact:
        scores = regional.exact_scores(ranks)
        hits = (np.square(scores) @ weights >= threshold).sum(axis=0)
        return observed, [hits]
    rng = np.random.default_rng(seed)
    counts = []
    hits = np.zeros(len(selections), dtype=np.int64)
    previous = 0
    for budget in budgets:
        for start in range(previous, budget, regional.BATCH):
            rows = min(regional.BATCH, budget-start)
            scores = np.zeros((rows, len(z)))
            for ranked, n_case in ranks:
                scores += regional.sample_mask(rng, rows, len(ranked), n_case).astype(float) @ ranked
            hits += (np.square(scores) @ weights >= threshold).sum(axis=0)
        counts.append(hits.copy())
        previous = budget
    return observed, counts


def evaluate(job, draws, seed, replay=False):
    rows, ranks, z, variance, selections, counts = job
    assignments = math.prod(math.comb(len(r), n) for r, n in ranks)
    exact = bool(ranks) and assignments <= regional.EXACT_LIMIT
    b = assignments if exact else draws
    budgets = [BASE_DRAWS, b] if replay and b > BASE_DRAWS and not exact else [b]
    observed, hits = joint_counts(ranks, z, selections, seed, budgets, exact)
    p = hits[-1]/b if exact else (hits[-1]+1)/(b+1)
    low, high = (p, p) if exact else regional.tail_interval(hits[-1], b)
    output = []
    for i, (item, variant) in enumerate(rows):
        selected = selections[i]
        supported = bool((variance[selected] > 0).any())
        output.append(dict(disease=item.disease, feature=item.feature, label=item.label,
                           anatomical_region=item.anatomical_region, variant=variant, case_n=counts[0],
                           reference_n=counts[1], contributing_strata=counts[2], features=len(selected),
                           informative_features=int((variance[selected] > 0).sum()), supported=supported,
                           statistic=float(observed[i]) if len(selected) else np.nan,
                           p=p[i] if supported else 1., mc_p_low=low[i] if supported else 1.,
                           mc_p_high=high[i] if supported else 1., permutations=b if supported else 0,
                           extreme=int(hits[-1][i]) if supported else 0, seed=seed,
                           method=('exact' if exact else 'monte_carlo') if supported else 'unsupported',
                           locked_budget_extreme=int(hits[0][i]) if replay and supported else np.nan))
    return output


def jobs_for_mode(cases, refs, cells, mapping, plan, mode):
    names = mapping.feature.tolist()
    for j, (disease, groups, audit, strata) in enumerate(regional.build_strata(cases, refs, cells, mode, names)):
        items = plan.loc[plan.disease.eq(disease)]
        seed = regional.SEED + (1000 if mode == 'sex' else 0) + j
        yield disease, groups, audit, strata, seed, items


def baseline_replay(cases, refs, cells, mapping, feature, locked, coverage, plan, draws, check_draws):
    sizes = np.array([v[0] for v in regional.REGIONS.values()])
    names = mapping.feature.tolist()
    replay, audit, jobs, tests, correlations, norm, denominator = [], [], {}, [], [], [], []
    for mode, frame in feature.items():
        old = locked.loc[locked['mode'].eq(mode) & locked.statistic.eq('mean_square')].set_index(KEYS)
        for disease, groups, strata_coverage, strata, seed, items in jobs_for_mode(
                cases, refs, cells, mapping, plan, mode):
            audit.extend(strata_coverage)
            observed_feature = frame.loc[frame.disease.eq(disease)].set_index('feature').loc[names]
            replay.extend(regional.evaluate(disease, mode, groups, strata, observed_feature, sizes, BASE_DRAWS, seed))
            if items.empty:
                continue
            ranks, z, var = regional.rank_strata(strata, len(names))
            count = sum(len(x) for x, _ in strata), sum(len(y) for _, y in strata), len(strata)
            rows, selections = [], []
            for item in items.itertuples():
                mask = mapping.anatomical_region.eq(item.anatomical_region)
                for variant, drop in zip(VARIANTS, [[], [item.feature], item.related_features]):
                    rows.append((item, variant))
                    selections.append(np.flatnonzero(mask & ~mapping.feature.isin(drop)))
                share = z[names.index(item.feature)]**2 / np.square(z[mask]).sum()
                if mode == 'primary':
                    np.testing.assert_allclose(share, item.contribution_share, atol=1e-12)
                included = [row for row in strata_coverage if row['contributes']]
                new_norm, new_den = normalization(item, mode, names, strata, included, observed_feature.loc[item.feature])
                norm.extend(new_norm)
                denominator.extend(new_den)
                correlations.extend(feature_correlations(item, names, strata, included, mapping.loc[mask, 'feature']))
            job = (rows, ranks, z, var, selections, count)
            new = evaluate(job, draws, seed, replay=True)
            for row in new:
                if row['variant'] == 'full':
                    prior = old.loc[(disease, row['anatomical_region'])]
                    assert row['locked_budget_extreme'] == prior.extreme
                    np.testing.assert_allclose(row['statistic'], prior.observed, atol=1e-12)
                row['mode'] = mode
            tests.extend(new)
            jobs[mode, disease] = (job, seed)
        print(f'{mode}: completed baseline replay and paired reduced tests', flush=True)
    audit = pd.DataFrame(audit)
    pd.testing.assert_frame_equal(audit, coverage, check_dtype=False)
    replay = pd.DataFrame(replay)
    keys = ['mode', 'statistic', *KEYS]
    joined = replay.set_index(keys).sort_index()
    original = locked.set_index(keys).sort_index()
    for name in ['p', 'extreme', 'observed', 'permutations', 'seed']:
        np.testing.assert_allclose(joined[name], original[name], atol=1e-12, rtol=1e-12)
    families = {'primary': (234, 118), 'sex': (231, 115)}
    for mode, expected in families.items():
        check = regional.adjust(replay.loc[replay['mode'].eq(mode) & replay.statistic.eq('mean_square')])
        assert len(check) == 469 and tuple(int(check[f'q_{m}'].lt(.05).sum()) for m in METHODS) == expected
    tests = corrected(pd.DataFrame(tests), locked)
    flags = [f'mc_{method}_borderline_{family}' for family in ['six', '469'] for method in METHODS]
    targets = tests.loc[tests.variant.ne('full') & tests[flags].any(axis=1), ['mode', 'disease']].drop_duplicates()
    diagnostic = []
    for mode, disease in targets.itertuples(index=False, name=None):
        job, seed = jobs[mode, disease]
        diagnostic.extend(dict(row, mode=mode) for row in evaluate(job, check_draws, seed + 20_000))
    keys = ['mode', 'variant', *KEYS]
    if diagnostic:
        repl = pd.DataFrame(tests).set_index(keys)
        repl.update(pd.DataFrame(diagnostic).set_index(keys))
        diagnostic_family = corrected(repl.reset_index(), locked)
    else:
        diagnostic_family = pd.DataFrame()
    return tests, audit, pd.DataFrame(correlations), pd.DataFrame(norm), pd.DataFrame(denominator), diagnostic_family


def corrected(tests, locked):
    locked = locked.loc[locked.statistic.eq('mean_square')]
    results = []
    for (mode, variant), part in tests.groupby(['mode', 'variant'], sort=False):
        assert len(part) == 6
        adjusted = ['q_bh', 'q_by', 'mc_bh_borderline', 'mc_by_borderline']
        derived = [k+'_'+suffix for suffix in ['six', '469'] for k in adjusted]
        derived += ['p_locked', 'q_bh_locked', 'q_by_locked']
        six = regional.adjust(part.drop(columns=derived, errors='ignore').reset_index(drop=True))
        six = six.rename(columns={k: k+'_six' for k in adjusted})
        old = locked.loc[locked['mode'].eq(mode)].set_index(KEYS)
        fields = ['p', 'mc_p_low', 'mc_p_high']
        replaced = old[fields].copy()
        replaced.update(six.set_index(KEYS)[fields])
        assert len(replaced) == 469
        changed = regional.adjust(replaced)[adjusted].add_suffix('_469').reset_index()
        prior = old[['p', 'q_bh', 'q_by']].add_suffix('_locked').reset_index()
        six = six.merge(changed, on=KEYS, validate='one_to_one').merge(prior, on=KEYS, validate='one_to_one')
        results.append(six)
    return pd.concat(results, ignore_index=True)


def normalization(item, mode, names, strata, coverage, observed):
    j = names.index(item.feature)
    cols = [names.index(v) for v in NORMALIZERS]
    variants = ['original_bizygomatic', *NORMALIZERS]
    valid, denom_rows = [], []
    case_excluded = ref_excluded = 0
    for (x, y), audit in zip(strata, coverage):
        a, b = [part[np.isfinite(part[:, cols]).all(axis=1) & (part[:, cols] > 0).all(axis=1)] for part in (x, y)]
        case_excluded += len(x)-len(a)
        ref_excluded += len(y)-len(b)
        if not len(a) or not len(b):
            continue
        valid.append(tuple(np.column_stack([part[:, j], part[:, j, None]/part[:, cols]**item.scale_power])
                           for part in (a, b)))
        for k, name in zip(cols, NORMALIZERS):
            med_a, med_b = np.median(a[:, k]), np.median(b[:, k])
            denom_rows.append(dict(**audit, feature=item.feature, alternative=name, case_expanded_n=len(a),
                                   reference_expanded_n=len(b), case_median_scale_ratio=med_a,
                                   reference_median_scale_ratio=med_b, case_scale_p25=np.quantile(a[:, k], .25),
                                   case_scale_p75=np.quantile(a[:, k], .75), reference_scale_p25=np.quantile(b[:, k], .25),
                                   reference_scale_p75=np.quantile(b[:, k], .75)))
    p, z, delta, *_ = van_elteren(valid, len(variants))
    if not (case_excluded or ref_excluded):
        np.testing.assert_allclose([p[0], z[0], delta[0]], [observed.p, observed.z, observed.rank_delta], atol=2e-12)
    subgroup = np.array([van_elteren([cell], len(variants))[2] for cell in valid]).reshape(-1, len(variants))
    test_rows = []
    for i, variant in enumerate(variants):
        test_rows.append(dict(mode=mode, disease=item.disease, feature=item.feature, label=item.label, variant=variant,
                              p=p[i], z=z[i], rank_delta=delta[i], denominator_power=item.scale_power,
                              case_n=sum(len(a) for a, _ in valid), reference_n=sum(len(b) for _, b in valid),
                              case_excluded=case_excluded, reference_excluded=ref_excluded,
                              sign_matches_original=bool(np.sign(delta[i]) == np.sign(delta[0])),
                              positive_strata=int((subgroup[:, i] > 0).sum()),
                              negative_strata=int((subgroup[:, i] < 0).sum())))
    return test_rows, denom_rows


def feature_correlations(item, names, strata, coverage, region):
    rows = []
    cols = [names.index(f) for f in region]
    target = names.index(item.feature)
    for (a, b), audit in zip(strata, coverage):
        for source, frame in [('case', a), ('reference', b)]:
            for feature, j in zip(region, cols):
                if j == target:
                    continue
                x, y = frame[:, target], frame[:, j]
                r = spearmanr(x, y).statistic if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
                rows.append(dict(**audit, feature=item.feature, compared_feature=feature, source=source,
                                 n=len(frame), spearman_r=r, shared_set=feature in item.related_features))
    return rows


def components_audit(cases, refs, sources):
    paths = [p for p in sources if p.suffix == '.parquet']
    paths += list(common.EXTRACTION.glob('*/*measurements.parquet'))
    pattern = re.compile(r'landmark(?!_count$)|coordinates?|bizygomatic_width|raw_numerator|raw_denominator|raw_component', re.I)
    columns = {str(p.relative_to(ROOT)): [n for n in read_schema(p).names if pattern.search(n)] for p in sorted(set(paths))}
    columns['loaded_case_columns'] = [n for n in cases if pattern.search(n)]
    columns['loaded_reference_columns'] = [n for n in refs if pattern.search(n)]
    missing = ['row-matched FaceKit aligned landmark coordinates for the frozen GMDB and FairFace selections',
               'separate aligned bizygomatic widths and candidate numerators for those same photographs']
    if any(columns.values()):
        raise ValueError('A component-like field was found. Inspect schema and authorization before proceeding.')
    return dict(raw_components_available=False, audited_columns=columns, missing_inputs=missing), paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--draws', type=int, default=DRAWS)
    parser.add_argument('--diagnostic-draws', type=int, default=CHECK_DRAWS)
    args = parser.parse_args()
    if args.draws < BASE_DRAWS or args.diagnostic_draws <= args.draws:
        parser.error('Use at least 100,000 fixed draws and a larger diagnostic budget')
    start = time.perf_counter()
    out = common.private_output(args.output_dir)
    cases, refs, cells, mapping, feature, plan, locked, coverage, sources = load_inputs(out)
    audit, component_paths = components_audit(cases, refs, sources)
    ratio_path = regional.SHORTLIST.parent / 'normalization_check.json'
    audit['prior_mabry_ratio'] = json.loads(ratio_path.read_text())
    test, strata, corr, norm, den, diagnostic = baseline_replay(
        cases, refs, cells, mapping, feature, locked, coverage, plan, args.draws, args.diagnostic_draws)
    from report import deliver
    metadata = dict(input_sha256=core.source_signature(sources + component_paths + [ratio_path]),
                    versions={name: importlib.metadata.version(name) for name in
                              ['numpy', 'pandas', 'scipy', 'statsmodels', 'matplotlib', 'pyarrow']},
                    python=platform.python_version(), seed_origin=regional.SEED, fixed_draws=args.draws,
                    replay_draws=BASE_DRAWS, diagnostic_draws=args.diagnostic_draws,
                    runtime_seconds=round(time.perf_counter()-start, 2))
    deliver(out, test, strata, corr, norm, den, diagnostic, audit, mapping, feature, plan, metadata)


if __name__ == '__main__':
    main()
