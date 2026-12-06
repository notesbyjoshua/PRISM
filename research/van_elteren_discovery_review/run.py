import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/race_stratified_literature_20261115'))
from research.race_stratified_sensitivity import core
from research.stratified_case_reference_van_elteren.run import JSHS, van_elteren
from revision_results.race_stratified_20261115 import common
from sources import annotation_tables, ontology
from narrative import source_registry, supplementary_annotations

BASE = ROOT / 'local_review/stratified_case_reference_van_elteren_20261206'
AUDIT = ROOT / 'local_review/race_stratified_literature_20261115'
OUTPUT = ROOT / 'local_review/van_elteren_discovery_review_20261206'
PUBLIC = ROOT / 'research/van_elteren_discovery_review/aggregate_results.json'
KEYS = ['disease', 'feature']
SEED = 20261206
TARGETED = {
    ('Hyperphosphatasia with mental retardation syndrome__adb3373e', 'nose_base_width'):
        ('Broader or indirectly documented', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5759841/',
         'Mabry descriptions include a broad nasal bridge and tip, but these do not establish alar-base width or its normalized direction.'),
    ('Hyperphosphatasia with mental retardation syndrome__adb3373e', 'chin_height'):
        ('Broader or indirectly documented', 'https://pmc.ncbi.nlm.nih.gov/articles/pmid/28794914/',
         'A PGAP3 case report describes a small chin; this does not directly validate menton-to-mentolabial height.'),
}


def read_results():
    p = pd.read_csv(BASE / 'primary_bh_overlap.csv', float_precision='round_trip')
    s = pd.read_csv(BASE / 'sensitivity_all_tests.csv', float_precision='round_trip')
    d = pd.read_csv(BASE / 'primary_demographic_effects.csv', float_precision='round_trip')
    ds = pd.read_csv(BASE / 'sensitivity_demographic_effects.csv', float_precision='round_trip')
    original = pd.read_csv(ROOT / 'local_review/race_stratified_20261115/primary_all_tests.csv', float_precision='round_trip')
    assert len(p) == len(s) == 8040 and len(original) == 9600
    assert (p.q_bh.lt(.05).sum(), p.q_by.lt(.05).sum()) == (960, 299)
    assert len(original.loc[original.q.lt(.05), KEYS].drop_duplicates()) == 891
    assert p.overlap.value_counts().to_dict()['both'] == 812
    assert p.overlap.value_counts().to_dict()['combined_only'] == 148
    assert p.overlap.value_counts().to_dict()['original_only'] == 79
    subset = p.loc[p.overlap.eq('combined_only')]
    assert (subset.contributing_groups.gt(1).sum(), subset.contributing_groups.eq(1).sum()) == (95, 53)
    candidates = subset.loc[subset.contributing_groups.gt(1)].copy()
    candidates = candidates.merge(s[KEYS + ['p', 'q_bh', 'q_by', 'rank_delta', 'direction_pattern']],
                                  on=KEYS, validate='one_to_one', suffixes=('', '_sex'))
    original_min = d.groupby(KEYS, as_index=False).agg(original_min_group_p=('p', 'min'),
                                                       original_min_group_q_bh=('q_bh', 'min'))
    candidates = candidates.merge(original_min, on=KEYS, validate='one_to_one')
    candidates['original_group_bh_cutoff'] = .05 * original.q.lt(.05).sum() / len(original)
    candidates['combined_bh_cutoff'] = .05 * p.q_bh.lt(.05).sum() / len(p)
    candidates['direction_consistent'] = candidates.direction_pattern.isin(['all_positive', 'all_negative'])
    candidates['primary_by'] = candidates.q_by.lt(.05)
    candidates['sex_bh'] = candidates.q_bh_sex.lt(.05)
    candidates['sex_by'] = candidates.q_by_sex.lt(.05)
    assert len(candidates) == 95 and not candidates.duplicated(KEYS).any()
    return p, s, d, ds, original, candidates


def stratum_evidence(candidates, cases, refs, features, cells, original):
    rows, loo = [], []
    original_lookup = original.set_index(['disease', 'canonical_race', 'feature'])
    for item in candidates.itertuples():
        groups = cells.loc[cells.disease.eq(item.disease), 'canonical_race'].tolist()
        total_score = item.score
        strata = []
        for group in groups:
            x = cases.loc[cases.disease.eq(item.disease) & cases.canonical_race.eq(group), item.feature].to_numpy(float)
            y = refs.loc[refs.canonical_race.eq(group), item.feature].to_numpy(float)
            a, b = len(x), len(y)
            u = mannwhitneyu(x, y, method='asymptotic').statistic
            score = (u - a*b/2) / (a+b+1)
            source = original_lookup.loc[(item.disease, group, item.feature)]
            rows.append(dict(disease=item.disease, feature=item.feature, canonical_race=group,
                             case_n=a, reference_n=b, weighted_score=score,
                             signed_score_share=score/total_score if total_score else np.nan,
                             original_p=source.p, original_q_bh=source.q))
            strata.append((group, x[:, None], y[:, None]))
        for omit, _, _ in strata:
            remaining = [(x, y) for group, x, y in strata if group != omit]
            p, _, delta, *_ = van_elteren(remaining, 1)
            loo.append(dict(disease=item.disease, feature=item.feature, omitted_group=omit,
                            remaining_groups=len(remaining), p=float(p[0]), rank_delta=float(delta[0])))
    frame = pd.DataFrame(rows)
    frame['absolute_score_share'] = frame.groupby(KEYS).weighted_score.transform(lambda x: x.abs()/x.abs().sum())
    assert np.allclose(frame.groupby(KEYS).weighted_score.sum().to_numpy(),
                       candidates.set_index(KEYS).loc[frame.groupby(KEYS).size().index, 'score'].to_numpy())
    return frame, pd.DataFrame(loo)


def clinical_review(candidates):
    mapping = pd.read_csv(AUDIT / 'feature_to_clinical_trait_mapping.csv').set_index('feature')
    diseases = pd.read_csv(AUDIT / 'disease_identity_and_source_coverage.csv').fillna('').set_index('disease')
    source_dir = AUDIT / 'public_sources'
    manifest = json.loads((source_dir / 'download_manifest.json').read_text())
    for name, entry in manifest.items():
        assert common.sha(source_dir / name) == entry['sha256']
    terms, _, ancestors = ontology(source_dir / 'hp.obo')
    annotations = pd.concat([annotation_tables(source_dir), supplementary_annotations()], ignore_index=True).fillna('')
    registry = source_registry().set_index('source_id')
    rows, evidence = [], []
    for item in candidates.itertuples():
        mapping_row, disease_row = mapping.loc[item.feature], diseases.loc[item.disease]
        expected = json.loads(mapping_row.expected_trait_directions)
        related = set(str(mapping_row.related_nondirectional_terms).split('|')) - {''}
        ids = set(str(disease_row.disease_ids).split('|')) - {''}
        records = annotations.loc[annotations.disease_id.map(lambda value: bool(ids & set(str(value).split('|'))))]
        matches = []
        for record in records.itertuples():
            term_parents = ancestors(record.term_id)
            for key in set(expected) | related:
                if key not in term_parents:
                    continue
                direction = expected.get(key, 0)
                matching = direction == np.sign(item.rank_delta) if direction else False
                kind = 'directional' if key in expected else 'related'
                evidence.append(dict(disease=item.disease, feature=item.feature, annotated_term_id=record.term_id,
                                     annotated_term=terms.get(record.term_id, {}).get('name', ''), mapped_trait_id=key,
                                     mapped_trait=terms[key]['name'], kind=kind, expected_direction=direction,
                                     matches_observed_direction=matching, negated=record.negated,
                                     frequency=record.frequency, source=record.source,
                                     source_url=record.source_url if hasattr(record, 'source_url') and record.source_url else
                                     ('https://www.orphadata.com/data/xml/en_product4.xml' if 'Orphadata' in record.source else
                                      'https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa'),
                                     reference=record.reference))
                if not record.negated:
                    matches.append((kind, matching, record))
        directional = any(kind == 'directional' and match for kind, match, _ in matches)
        broader = bool(matches)
        targeted = [r for r in registry.itertuples() if ids & set(r.disease_ids.split('|'))]
        if disease_row.scope_unresolved or not ids:
            category = 'Uncertain'
        elif directional and mapping_row.relation != 'not_directionally_comparable':
            category = 'Quantitative extension of a known phenotype'
        elif broader:
            category = 'Broader or indirectly documented'
        else:
            category = 'Uncertain'
        targeted_result = TARGETED.get((item.disease, item.feature))
        if targeted_result:
            category = targeted_result[0]
        rows.append(dict(disease=item.disease, feature=item.feature, clinical_class=category,
                         phenotype_ids='|'.join(sorted({e['mapped_trait_id'] for e in evidence if
                             e['disease'] == item.disease and e['feature'] == item.feature})),
                         disease_ids='|'.join(sorted(ids)), annotation_rows=len(records),
                         targeted_sources='|'.join(r.Index for r in targeted),
                         targeted_urls='|'.join([*(r.url for r in targeted), *([targeted_result[1]] if targeted_result else [])]),
                         clinical_comparability=mapping_row.relation,
                         comparability_note=mapping_row.clinical_comparability_note,
                         interpretation=(targeted_result[2] if targeted_result else
                            'No exact FaceKit measurement equivalence established; absence from frozen annotations does not establish novelty.')))
    return pd.DataFrame(rows), pd.DataFrame(evidence)


def conditional_permutation(candidates, cases, refs, B=100000):
    rng = np.random.default_rng(SEED)
    results = []
    for item in candidates.itertuples():
        groups = item.categories.split('|')
        components = []
        for group in groups:
            x = cases.loc[cases.disease.eq(item.disease) & cases.canonical_race.eq(group), item.feature].to_numpy(float)
            y = refs.loc[refs.canonical_race.eq(group), item.feature].to_numpy(float)
            ranks = rankdata(np.r_[x, y]) - (len(x)+len(y)+1)/2
            components.append((ranks/(len(ranks)+1), len(x)))
        extreme = 0
        for start in range(0, B, 2000):
            n = min(2000, B-start)
            score = np.zeros(n)
            for ranks, case_n in components:
                selections = np.argsort(rng.random((n, len(ranks))), axis=1)[:, :case_n]
                score += ranks[selections].sum(axis=1)
            extreme += int(np.count_nonzero(np.abs(score) >= abs(item.score)-1e-12))
        results.append(dict(disease=item.disease, feature=item.feature, permutations=B,
                            extreme=extreme, conditional_p=(extreme+1)/(B+1), asymptotic_p=item.p))
    return pd.DataFrame(results)


def resample_and_loo(shortlist, cases, pool, refs, features, cells, primary, sampling, draws=30):
    rng = np.random.default_rng(SEED + 1)
    lookup = {tuple(row[KEYS]): i for i, row in primary[KEYS].iterrows()}
    reference_rows, patient_rows = [], []
    ref_selections = set()
    for draw in range(draws):
        seed = int(rng.integers(0, 2**31-1))
        selected = common.sample_reference(pool, sampling['quotas'], seed)
        ref_selections.add(common.sha_bytes('|'.join(sorted(selected.file)).encode()) if hasattr(common, 'sha_bytes') else
                           '|'.join(sorted(selected.file)))
        pvals = np.empty(len(primary))
        effects = {}
        for disease, groups in cells.groupby('disease'):
            available = cases.loc[cases.disease.eq(disease)]
            strata = [(available.loc[available.canonical_race.eq(group), features].to_numpy(float),
                       selected.loc[selected.canonical_race.eq(group), features].to_numpy(float))
                      for group in groups.canonical_race]
            p, _, delta, *_ = van_elteren(strata, len(features))
            for feature, pv, effect in zip(features, p, delta):
                pvals[lookup[(disease, feature)]] = pv
                if (disease, feature) in shortlist:
                    effects[(disease, feature)] = effect
        q = core.bh(pvals)
        for key in shortlist:
            index = lookup[key]
            reference_rows.append(dict(disease=key[0], feature=key[1], draw=draw, seed=seed,
                                       p=pvals[index], q_bh=q[index], rank_delta=effects[key],
                                       reference_selection_varied=True))
    for key in shortlist:
        disease, feature = key
        groups = cells.loc[cells.disease.eq(disease), 'canonical_race']
        selected_cases = cases.loc[cases.disease.eq(disease) & cases.canonical_race.isin(groups)]
        if not selected_cases.index.is_unique:
            raise ValueError('Patient index must be unique for leave-one-out')
        for omission, index in enumerate(selected_cases.index):
            remaining = cases.drop(index=index)
            strata = [(remaining.loc[remaining.disease.eq(disease) & remaining.canonical_race.eq(group), features].to_numpy(float),
                       refs.loc[refs.canonical_race.eq(group), features].to_numpy(float)) for group in groups]
            p, _, delta, *_ = van_elteren(strata, len(features))
            pvals = primary.p.to_numpy(copy=True)
            for f, pv in zip(features, p):
                pvals[lookup[(disease, f)]] = pv
            target = features.index(feature)
            patient_rows.append(dict(disease=disease, feature=feature, omission=omission,
                                     omitted_group=cases.loc[index, 'canonical_race'],
                                     p=p[target], q_bh=core.bh(pvals)[lookup[key]], rank_delta=delta[target]))
    assert len(ref_selections) > 1
    return pd.DataFrame(reference_rows), pd.DataFrame(patient_rows), len(ref_selections)


def figures(out, candidates, demographics, shortlist, reference, patient):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    figures_dir = out / 'figures'
    figures_dir.mkdir(exist_ok=True)
    counts = [148, 95, int(candidates.direction_consistent.sum()), int(candidates.primary_by.sum()),
              int(candidates.sex_bh.sum()), len(shortlist)]
    labels = ['Combined-only', 'Multi-group', 'Consistent sign', 'Primary BY', 'Sex BH', 'Shortlist']
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(labels[::-1], counts[::-1], color='#376885')
    for i, value in enumerate(counts[::-1]):
        ax.text(value+2, i, str(value), va='center')
    ax.set_xlim(0, 165)
    ax.set_xlabel('Syndrome–feature associations')
    ax.set_title('Criterion counts (not sequential)', fontsize=10)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(figures_dir / f'candidate_counts.{suffix}', dpi=300)
    plt.close(fig)
    forest = demographics.merge(shortlist[KEYS], on=KEYS)
    names = {'Hyperphosphatasia with mental retardation syndrome__adb3373e': 'Mabry syndrome',
             'Kabuki syndrome__fa463433': 'Kabuki syndrome'}
    forest['label'] = forest.disease.map(names).fillna(forest.disease.str.split('__').str[0]) + ' · ' + forest.feature.str.replace('_', ' ') + ' · ' + forest.canonical_race
    forest = forest.sort_values(['disease', 'feature', 'canonical_race'])
    fig, ax = plt.subplots(figsize=(8, max(3.8, len(forest)*.32)))
    y = np.arange(len(forest))
    ax.errorbar(forest.hedges_g, y, xerr=[forest.hedges_g-forest.g_ci_low, forest.g_ci_high-forest.hedges_g],
                fmt='o', color='#275e7a', capsize=2)
    ax.axvline(0, color='#777', linewidth=.8)
    ax.set_yticks(y, forest.label, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Demographic-specific Hedges' g (descriptive 95% CI)")
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(figures_dir / f'shortlist_forest.{suffix}', dpi=300)
    plt.close(fig)
    merged = reference.groupby(KEYS).agg(reference_bh_retention=('q_bh', lambda x: x.lt(.05).mean()),
                                         reference_sign_retention=('rank_delta', lambda x: np.sign(x).eq(np.sign(x.iloc[0])).mean()))
    merged = merged.join(patient.groupby(KEYS).agg(patient_bh_retention=('q_bh', lambda x: x.lt(.05).mean()),
                                                    patient_sign_retention=('rank_delta', lambda x: np.sign(x).eq(np.sign(x.iloc[0])).mean())))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = [names.get(name, name.split('__')[0]) + ' · ' + feature.replace('_', ' ') for name, feature in merged.index]
    pos = np.arange(len(merged))
    ax.barh(pos-.18, merged.reference_bh_retention, height=.35, label='Reference resampling', color='#376885')
    ax.barh(pos+.18, merged.patient_bh_retention, height=.35, label='Patient leave-one-out', color='#ad7645')
    ax.set_yticks(pos, labels, fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Fraction retaining global BH significance')
    ax.legend(fontsize=7)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(figures_dir / f'robustness.{suffix}', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--reference-draws', type=int, default=30)
    parser.add_argument('--permutations', type=int, default=100000)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    primary, sex, demo, demo_sex, original, candidates = read_results()
    cases, pool, features, _, _, counts, _, sampling, sources = core.load_baseline()
    refs = common.sample_reference(pool, sampling['quotas'], sampling['seed'])
    cells = counts.loc[counts.eligible]
    stratum, removed = stratum_evidence(candidates, cases, refs, features, cells, original)
    clinical, clinical_evidence = clinical_review(candidates)
    min_g = demo.merge(candidates[KEYS], on=KEYS).groupby(KEYS).hedges_g.agg(lambda x: x.abs().min()).rename('min_abs_g')
    min_n = demo.merge(candidates[KEYS], on=KEYS).groupby(KEYS).case_n.min().rename('min_group_case_n')
    dominance = stratum.groupby(KEYS).absolute_score_share.max().rename('max_score_share')
    candidates = candidates.join(min_g, on=KEYS).join(min_n, on=KEYS).join(dominance, on=KEYS)
    candidates = candidates.merge(clinical, on=KEYS, validate='one_to_one')
    candidates['passes_shortlist_rule'] = (candidates.direction_consistent & candidates.sex_bh &
        candidates.min_abs_g.ge(.4) & candidates.min_group_case_n.ge(6) &
        (candidates.primary_by | candidates.sex_by) & candidates.max_score_share.le(.75) &
        candidates.clinical_class.ne('Uncertain') &
        ~candidates.feature.str.contains('iris_offset|eye_area|gaze'))
    shortlist = candidates.loc[candidates.passes_shortlist_rule].sort_values(['q_bh', 'disease', 'feature']).head(5)
    keys = set(map(tuple, shortlist[KEYS].to_numpy()))
    permutations = conditional_permutation(shortlist, cases, refs, args.permutations)
    reference, patient, selections = resample_and_loo(keys, cases, pool, refs, features, cells, primary,
                                                       sampling, args.reference_draws)
    candidates = candidates.sort_values(['q_bh', 'disease', 'feature'])
    candidates.to_csv(out / 'all_95_candidates.csv', index=False)
    demo.merge(candidates[KEYS], on=KEYS).to_csv(out / 'candidate_demographic_effects.csv', index=False)
    demo_sex.merge(candidates[KEYS], on=KEYS).to_csv(out / 'candidate_sex_demographic_effects.csv', index=False)
    stratum.to_csv(out / 'signed_stratum_contributions.csv', index=False)
    removed.to_csv(out / 'leave_one_demographic_group_out.csv', index=False)
    clinical_evidence.to_csv(out / 'clinical_annotation_evidence.csv', index=False)
    shortlist.to_csv(out / 'shortlist.csv', index=False)
    permutations.to_csv(out / 'conditional_permutation.csv', index=False)
    reference.to_csv(out / 'reference_resampling.csv', index=False)
    patient.to_csv(out / 'patient_leave_one_out.csv', index=False)
    mabry = 'Hyperphosphatasia with mental retardation syndrome__adb3373e'
    ratio_strata = []
    for group in cells.loc[cells.disease.eq(mabry), 'canonical_race']:
        a = cases.loc[cases.disease.eq(mabry) & cases.canonical_race.eq(group)]
        b = refs.loc[refs.canonical_race.eq(group)]
        ratio_strata.append(((a.nose_base_width/a.chin_height).to_numpy(float)[:, None],
                             (b.nose_base_width/b.chin_height).to_numpy(float)[:, None]))
    ratio_p, _, ratio_delta, *_ = van_elteren(ratio_strata, 1)
    common.write_json(out / 'normalization_check.json', {'shared_denominator': 'bizygomatic_width',
        'metric_ratio': 'nose_base_width/chin_height', 'ratio_p': float(ratio_p[0]),
        'ratio_rank_delta': float(ratio_delta[0]),
        'interpretation': 'The shared denominator cancels from this ratio, but a nonsignificant ratio cannot distinguish denominator variation from coupled numerator changes. Raw numerator and denominator values are unavailable in the frozen feature table.'})
    jshs = primary.merge(sex[KEYS + ['p', 'q_bh', 'q_by', 'rank_delta']], on=KEYS,
                         suffixes=('', '_sex'))
    jshs = jshs.merge(pd.DataFrame(JSHS, columns=['disease', 'feature', 'demographic', 'label'])[KEYS+['label']], on=KEYS)
    jshs.to_csv(out / 'jshs_combined_comparison.csv', index=False)
    figures(out, candidates, demo, shortlist, reference, patient)
    intersection = candidates.groupby(['direction_consistent', 'primary_by', 'sex_bh', 'sex_by', 'clinical_class']).size()
    aggregate = {'baseline': 'PRISM_RACE_STRATIFIED_20261115', 'combined_tests': 8040,
                 'primary_bh': 960, 'primary_by': 299, 'original_unique_bh': 891,
                 'overlap': {'both': 812, 'combined_only': 148, 'original_only': 79},
                 'combined_only_multi_group': 95, 'combined_only_single_group': 53,
                 'candidate_counts': {'consistent_direction': int(candidates.direction_consistent.sum()),
                                      'primary_by': int(candidates.primary_by.sum()),
                                      'sex_bh': int(candidates.sex_bh.sum()),
                                      'sex_by': int(candidates.sex_by.sum()),
                                      'potentially_undocumented_after_targeted_review': int(candidates.clinical_class.eq('Potentially undocumented after targeted review').sum()),
                                      'shortlisted': len(shortlist)},
                 'combined_p_below_original_min_group_p': int(candidates.p.lt(candidates.original_min_group_p).sum()),
                 'combined_p_below_original_global_bh_threshold': int(candidates.p.lt(candidates.original_group_bh_cutoff).sum()),
                 'original_global_bh_threshold': float(candidates.original_group_bh_cutoff.iloc[0]),
                 'combined_global_bh_threshold': float(candidates.combined_bh_cutoff.iloc[0]),
                 'clinical_class_counts': {str(k): int(v) for k, v in candidates.clinical_class.value_counts().items()},
                 'criterion_intersections': [{'direction_consistent': bool(k[0]), 'primary_by': bool(k[1]),
                    'sex_bh': bool(k[2]), 'sex_by': bool(k[3]), 'clinical_class': k[4], 'count': int(v)}
                    for k, v in intersection.items()],
                 'shortlist': [{'syndrome': row.disease.split('__')[0], 'feature': row.feature,
                                'p': row.p, 'q_bh': row.q_bh, 'q_by': row.q_by,
                                'sex_q_bh': row.q_bh_sex, 'clinical_class': row.clinical_class}
                               for row in shortlist.itertuples()],
                 'reference_draws': args.reference_draws, 'distinct_reference_samples': selections,
                 'conditional_permutations_per_shortlisted_candidate': args.permutations,
                 'seed': SEED,
                 'clinical_scope': 'Frozen HPO/Orphadata annotations and previously targeted narrative sources; no literature-wide absence claim'}
    common.write_json(out / 'aggregate_results.json', aggregate)
    common.write_json(PUBLIC, {key: value for key, value in aggregate.items() if key != 'shortlist'})
    input_files = [BASE / name for name in ['primary_bh_overlap.csv', 'sensitivity_all_tests.csv',
                   'primary_demographic_effects.csv', 'sensitivity_demographic_effects.csv']]
    input_files += [AUDIT / name for name in ['feature_to_clinical_trait_mapping.csv',
                    'disease_identity_and_source_coverage.csv', 'public_sources/download_manifest.json']]
    input_files += sources
    lines = ['# Van Elteren discovery review', '', 'The primary analysis produced 95 multi-demographic combined-only BH discoveries.',
             f"{aggregate['candidate_counts']['consistent_direction']} had consistent demographic Hedges’ g signs; "
             f"{aggregate['candidate_counts']['primary_by']} passed primary BY; "
             f"{aggregate['candidate_counts']['sex_bh']} passed sex-stratified BH. "
             f"{aggregate['candidate_counts']['sex_by']} passed sex-stratified BY.", '',
             f"All {aggregate['combined_p_below_original_min_group_p']} multi-group candidates had a combined p below their smallest original group p; "
             f"{aggregate['combined_p_below_original_global_bh_threshold']} were also below the original family’s final BH p threshold "
             f"({aggregate['original_global_bh_threshold']:.6g}; combined-family threshold {aggregate['combined_global_bh_threshold']:.6g}). "
             'This supports a contribution from combined rank evidence, while the changed correction family also matters. '
             'The 53 single-group combined-only findings have unchanged raw p-values and arise from the smaller correction family.', '',
             f"Clinical screen: {aggregate['clinical_class_counts'].get('Broader or indirectly documented', 0)} broader or indirectly documented, "
             f"{aggregate['clinical_class_counts'].get('Quantitative extension of a known phenotype', 0)} quantitative extensions, "
             f"{aggregate['clinical_class_counts'].get('Uncertain', 0)} uncertain, and zero supportable potentially undocumented claims. "
             'Targeted narrative review was not completed independently for all 95, so the uncertain category remains open.', '',
             'The complete intersections, exact identifiers, stratum statistics, annotation evidence and internal sensitivity results are in the adjacent tables.', '',
             '## Shortlist', '']
    for row in shortlist.itertuples():
        subset = reference.loc[reference.disease.eq(row.disease) & reference.feature.eq(row.feature)]
        leave = patient.loc[patient.disease.eq(row.disease) & patient.feature.eq(row.feature)]
        perm = permutations.loc[permutations.disease.eq(row.disease) & permutations.feature.eq(row.feature)].iloc[0]
        name = 'Mabry syndrome' if row.disease == mabry else row.disease.split('__')[0]
        lines += [f"- {name} / {row.feature}: rank delta {row.rank_delta:+.3f}, "
                  f"BH q={row.q_bh:.4g}, BY q={row.q_by:.4g}, sex BH q={row.q_bh_sex:.4g}; "
                  f"conditional permutation p={perm.conditional_p:.4g} ({perm.permutations:,} draws); "
                  f"reference BH retention {subset.q_bh.lt(.05).sum()}/{len(subset)}, "
                  f"patient LOO BH retention {leave.q_bh.lt(.05).sum()}/{len(leave)}; "
                  f"reference rank-delta range {subset.rank_delta.min():+.3f} to {subset.rank_delta.max():+.3f}, "
                  f"patient LOO range {leave.rank_delta.min():+.3f} to {leave.rank_delta.max():+.3f}; "
                  f"sign retention {int((np.sign(subset.rank_delta) == np.sign(row.rank_delta)).sum())}/{len(subset)} "
                  f"and {int((np.sign(leave.rank_delta) == np.sign(row.rank_delta)).sum())}/{len(leave)}. "
                  f"Clinical class: {row.clinical_class}."]
    lines += ['', '## Previous JSHS findings', '',
              '| Finding | Groups | Primary p | Primary BH q | Primary BY q | Sex-stratified BH q | Sex-stratified BY q | Rank delta |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in jshs.itertuples():
        lines.append(f'| {row.label} ({row.categories}) | {row.contributing_groups} | {row.p:.3g} | {row.q_bh:.3g} | {row.q_by:.3g} | {row.q_bh_sex:.3g} | {row.q_by_sex:.3g} | {row.rank_delta:+.3f} |')
    lines += ['', '## Interpretation', '', 'These are post hoc internal checks, not independent validation. The conditional permutation p-values are raw diagnostics; global BH/BY q-values remain the prespecified analytic 8,040-test results.',
              'Hedges’ g describes a standardized mean difference, whereas rank delta describes the combined rank contrast; their scales are distinct.',
              'FairFace has only a broad 3–9 age band. Sex-stratified results use recorded sex and do not provide finer age adjustment.',
              'GMDB case status remains confounded with image source. Recorded demographic categories are not genetically verified ancestry, and coverage is limited to eligible groups.',
              'The clinical screen reuses frozen HPO/Orphadata and prior targeted narrative sources. An unmatched term remains uncertain; no claim of a novel phenotype or absence from all literature is made.',
              f'The Mabry nose-base-width/chin-height ratio cancels their shared bizygomatic denominator (raw stratified p={ratio_p[0]:.3g}, rank delta={ratio_delta[0]:+.3f}). This does not rule out a shared denominator effect because raw numerator and denominator values are unavailable in the frozen feature table. Direct landmark checks are needed before anatomic attribution.',
              'Targeted clinical context: a [Mabry syndrome series](https://pmc.ncbi.nlm.nih.gov/articles/PMC5759841/) describes a broad nasal bridge and tip, and a [PGAP3 case report](https://pmc.ncbi.nlm.nih.gov/articles/pmid/28794914/) describes a small chin. Neither is equivalent to the PRISM metrics. [Kabuki GeneReviews](https://www.ncbi.nlm.nih.gov/books/NBK62111/) describes long palpebral fissures, consistent with a related quantitative feature.',
              '', '## Figures', '', '![Filtering counts](figures/candidate_counts.png)', '',
              '![Demographic effects](figures/shortlist_forest.png)', '', '![Internal robustness](figures/robustness.png)', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))
    common.write_json(out / 'provenance.json', {'seed': SEED, 'input_sha256': core.source_signature(input_files),
        'code_sha256': common.sha(Path(__file__)),
        'versions': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'pandas', 'scipy', 'statsmodels', 'matplotlib']},
        'output_sha256': {str(file.relative_to(out)): common.sha(file) for file in sorted(out.rglob('*'))
                          if file.is_file() and file.name != 'provenance.json'}})
    print(json.dumps(aggregate, indent=2))


if __name__ == '__main__':
    main()
