import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.race_stratified_sensitivity import core
from revision_results.race_stratified_20261115 import common

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'local_review/selected_five_loo_20261120'
os.umask(0o077)

TARGETS = [
    {'display_syndrome': 'Coffin–Siris syndrome', 'disease_match': 'Coffin-Siris syndrome__46fda5b4',
     'source_internal_name': 'Coffin-Siris syndrome',
     'race': 'European', 'measurement': 'Reduced normalized chin height', 'feature': 'chin_height'},
    {'display_syndrome': 'Mabry syndrome / hyperphosphatasia–intellectual disability syndrome',
     'disease_match': 'Hyperphosphatasia with mental retardation syndrome__adb3373e',
     'source_internal_name': 'Hyperphosphatasia with mental retardation syndrome',
     'race': 'African', 'measurement': 'Reduced normalized chin width', 'feature': 'chin_width'},
    {'display_syndrome': 'Kabuki syndrome', 'disease_match': 'Kabuki syndrome__fa463433',
     'source_internal_name': 'Kabuki syndrome',
     'race': 'Asian', 'measurement': 'Reduced normalized chin width', 'feature': 'chin_width'},
    {'display_syndrome': 'KBG syndrome', 'disease_match': 'KBG SYNDROME; KBGS__4b10cf71',
     'source_internal_name': 'KBG SYNDROME; KBGS',
     'race': 'European', 'measurement': 'Increased normalized mid-forehead width',
     'feature': 'forehead_width_mid'},
    {'display_syndrome': 'KBG syndrome', 'disease_match': 'KBG SYNDROME; KBGS__4b10cf71',
     'source_internal_name': 'KBG SYNDROME; KBGS',
     'race': 'European', 'measurement': 'Reduced normalized jaw width', 'feature': 'jaw_width'},
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def resolve_one(values, requested):
    matches = [value for value in values if value == requested]
    if len(matches) != 1:
        return None, 'BLOCKED: exact identifier missing or ambiguous'
    return matches[0], 'RESOLVED'


def baseline_target_status(significant, q):
    if not significant or not np.isfinite(q) or q >= .05:
        return 'BLOCKED: target is not globally BH-significant at baseline'
    return 'READY'


def bh_replace(original_p, index, replacement_p):
    values = np.asarray(original_p, float).copy()
    if values.ndim != 1 or len(values) != 9600 or not np.isfinite(values).all():
        raise ValueError('Expected the fixed 9,600-test primary p-value family')
    if index < 0 or index >= len(values) or not 0 <= replacement_p <= 1:
        raise ValueError('Invalid target index or replacement p-value')
    values[index] = replacement_p
    return core.bh(values), values


def direct_p_g(case, reference, feature):
    case, reference = np.asarray(case, float), np.asarray(reference, float)
    if len(case) < 2 or len(reference) < 2 or not np.isfinite(case).all() or not np.isfinite(reference).all():
        raise ValueError('Invalid omission leaves fewer than two finite observations')
    p = float(mannwhitneyu(case, reference, alternative='two-sided', method='auto').pvalue)
    g = float(core.effect(case[:, None], reference[:, None])[0])
    return p, g


def target_plan(target, disease_frame, reference, features, primary):
    result = dict(target)
    disease, status = resolve_one(sorted(disease_frame.disease.unique()), target['disease_match'])
    if status != 'RESOLVED':
        return result | {'status': status}
    result['disease'] = disease
    names = sorted(disease_frame.loc[disease_frame.disease.eq(disease), 'internal_syndrome_name'].dropna().unique())
    if names != [target['source_internal_name']]:
        return result | {'status': 'BLOCKED: exact disease-name mapping missing or ambiguous'}
    feature, status = resolve_one(features, target['feature'])
    if status != 'RESOLVED':
        if target['feature'] == 'jaw_width' and 'jaw_bigonial_width' in features:
            status = 'BLOCKED: exact feature jaw_width is absent; jaw_bigonial_width is present but was not substituted'
        return result | {'status': status}
    result['feature'] = feature
    key = (disease, target['race'], feature)
    rows = primary.loc[(primary.disease == key[0]) & (primary.canonical_race == key[1])
                       & (primary.feature == key[2])]
    if len(rows) != 1:
        return result | {'status': 'BLOCKED: target missing or ambiguous in primary family'}
    original = rows.iloc[0]
    status = baseline_target_status(bool(original.significant), float(original.q))
    if status != 'READY':
        return result | {'status': status, 'original_q': float(original.q)}
    if int(original.case_n) < 5 or int(original.reference_n) < 2:
        return result | {'status': 'BLOCKED: target is ineligible at baseline'}
    return result | {'status': 'READY', 'primary_row': int(rows.index[0]),
                     'original_case_n': int(original.case_n),
                     'original_reference_n': int(original.reference_n),
                     'original_g': float(original.hedges_g), 'original_p': float(original.p),
                     'original_q': float(original.q)}


def frozen_plan(loaded, output):
    disease, reference, features, definitions, audit, counts, primary, sampling, sources = loaded
    targets = [target_plan(item, disease, reference, features, primary) for item in TARGETS]
    task_document = Path('/Users/joshua/Downloads/CODEX_FIVE_ASSOCIATIONS_LOO_ONLY.md')
    plan = {'study_id': 'PRISM_RACE_STRATIFIED_20261115',
            'analysis_id': 'PRISM_SELECTED_FIVE_PATIENT_LOO_20261120',
            'task_document_sha256': sha(task_document),
            'method': 'For each single omission, replace only its original raw p in the fixed 9,600-vector, recompute global BH; all other tests/patients and selected FairFace references remain fixed.',
            'primary_tests': len(primary), 'baseline_significant': int(primary.significant.sum()),
            'targets_locked_in_order': [{k: v for k, v in t.items() if k != 'primary_row'} for t in targets],
            'omission_order': 'Cases sorted by patient_id in memory; output contains only 1-based omission ordinals, no patient identifiers.',
            'reference': 'Original selected FairFace rows replayed unchanged from frozen sampling seed and quotas.',
            'statistics': 'SciPy two-sided Mann–Whitney U method=auto (exact iff smaller group <=8 and no ties; otherwise asymptotic with tie correction and continuity correction); Hedges g pooled-SD estimator and correction from validated sensitivity core.',
            'relative_change_flag': 'exceeds 25 percent of absolute original g; undefined if original g is zero.',
            'privacy': 'No patient IDs, images or patient-level measurements written to output.',
            'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(sources))},
            'code_sha256': {str(path.relative_to(ROOT)): sha(path) for path in [HERE / 'run.py', HERE / 'test_loo.py', ROOT / 'research/race_stratified_sensitivity/core.py', ROOT / 'revision_results/race_stratified_20261115/common.py']},
            'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'versions': {'python': sys.version, **{name: importlib.metadata.version(name) for name in
                         ['numpy', 'pandas', 'scipy', 'statsmodels']}}}
    write_json(output / 'ANALYSIS_PLAN.json', plan)
    return targets, plan


def run(output=OUTPUT):
    output = common.private_output(output)
    loaded = core.load_baseline()
    disease, reference, features, definitions, audit, counts, primary, sampling, sources = loaded
    if len(primary) != 9600 or len(features) != 120 or int(primary.significant.sum()) != 982:
        raise ValueError('Baseline dimensions/discovery count differ from the frozen task specification')
    targets, plan = frozen_plan(loaded, output)
    selected = common.sample_reference(reference, sampling['quotas'], sampling['seed'])
    reference_hash_before = hashlib.sha256(pd.util.hash_pandas_object(
        selected[['image_id', 'file', 'canonical_race']].astype(str), index=False).values.tobytes()).hexdigest()
    summaries, repetitions = [], []
    for index, target in enumerate(targets):
        base = {k: target.get(k) for k in ['display_syndrome', 'race', 'measurement', 'feature', 'disease']}
        if target['status'] != 'READY':
            summaries.append(base | {'status': target['status']})
            continue
        syndrome = target['disease']
        cases = disease.loc[(disease.disease == syndrome) & (disease.canonical_race == target['race'])].sort_values('patient_id')
        controls = selected.loc[selected.canonical_race == target['race']]
        if cases.patient_id.isna().any() or cases.patient_id.duplicated().any() or cases.image_id.duplicated().any():
            raise ValueError('Patient/image identity duplication or missing identity; stop for audit')
        if len(cases) != target['original_case_n'] or cases.patient_id.nunique() != len(cases):
            raise ValueError('Case count differs from eligible unique patients')
        if len(controls) != target['original_reference_n']:
            raise ValueError('Locked reference count changed')
        feature_index = features.index(target['feature'])
        all_case = cases[target['feature']].to_numpy(float)
        all_reference = controls[target['feature']].to_numpy(float)
        original_p, original_g = direct_p_g(all_case, all_reference, target['feature'])
        np.testing.assert_allclose(original_p, target['original_p'], rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(original_g, target['original_g'], rtol=1e-11, atol=1e-12)
        family_index = target['primary_row']
        if primary.iloc[family_index].disease != syndrome or primary.iloc[family_index].canonical_race != target['race'] or primary.iloc[family_index].feature != features[feature_index]:
            raise ValueError('Baseline ordered-family target index mismatch')
        gs, qs = [], []
        for omission, patient_position in enumerate(range(len(cases)), 1):
            loo_case = np.delete(all_case, patient_position)
            p, g = direct_p_g(loo_case, all_reference, target['feature'])
            q_all, perturbed = bh_replace(primary.p.to_numpy(float), family_index, p)
            q = float(q_all[family_index])
            # Independent direct SciPy p/g checks at fixed, reproducible positions.
            if omission in {1, max(1, len(cases) // 2), len(cases)}:
                scipy_p = float(mannwhitneyu(loo_case, all_reference, alternative='two-sided', method='auto').pvalue)
                scipy_g = float(core.effect(loo_case[:, None], all_reference[:, None])[0])
                _, core_p, core_g = core.tests_direct(loo_case[:, None], all_reference[:, None])
                df = len(loo_case) + len(all_reference) - 2
                pooled = (((len(loo_case) - 1) * np.var(loo_case, ddof=1)
                           + (len(all_reference) - 1) * np.var(all_reference, ddof=1)) / df) ** .5
                correction = np.exp(math.lgamma(df / 2) - .5 * np.log(df / 2) - math.lgamma((df - 1) / 2))
                numpy_g = correction * (np.mean(loo_case) - np.mean(all_reference)) / pooled
                from statsmodels.stats.multitest import multipletests
                statsmodels_q = multipletests(perturbed, method='fdr_bh')[1]
                np.testing.assert_allclose(p, scipy_p, rtol=0, atol=0)
                np.testing.assert_allclose(g, scipy_g, rtol=0, atol=0)
                np.testing.assert_allclose(p, core_p[0], rtol=1e-13, atol=1e-15)
                np.testing.assert_allclose(g, core_g[0], rtol=1e-13, atol=1e-15)
                np.testing.assert_allclose(g, numpy_g, rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(q_all, statsmodels_q, rtol=1e-12, atol=1e-15)
            repetitions.append({'target_order': index + 1, 'syndrome': target['display_syndrome'],
                                'recorded_category': target['race'], 'measurement': target['feature'],
                                'omission_ordinal': omission, 'case_n_after_omission': len(loo_case),
                                'raw_p': p, 'hedges_g': g, 'single_target_perturbation_global_q': q,
                                'direction_retained': bool(np.sign(g) == np.sign(original_g)),
                                'global_significance_retained': bool(q < .05)})
            gs.append(g)
            qs.append(q)
        gs, qs = np.asarray(gs), np.asarray(qs)
        abs_change = float(np.max(np.abs(gs - original_g)))
        relative = abs_change / abs(original_g) * 100 if original_g != 0 else np.nan
        direction_count = int(np.sum(np.sign(gs) == np.sign(original_g)))
        significant_count = int(np.sum(qs < .05))
        summaries.append(base | {
            'status': 'COMPLETED', 'n_patients': len(cases), 'n_reference': len(controls),
            'original_g': original_g, 'original_raw_p': original_p,
            'original_global_q': target['original_q'], 'omissions_n': len(cases),
            'direction_retained_x_n': f'{direction_count}/{len(cases)}',
            'global_significance_retained_x_n': f'{significant_count}/{len(cases)}',
            'loo_g_min': float(gs.min()), 'loo_g_max': float(gs.max()),
            'loo_global_q_min': float(qs.min()), 'loo_global_q_max': float(qs.max()),
            'max_abs_g_change': abs_change, 'largest_relative_g_change_percent': relative,
            'relative_change_exceeds_25_percent': bool(relative > 25) if np.isfinite(relative) else None,
            'stability_flag': 'STABLE' if direction_count == len(cases) and significant_count == len(cases) else 'UNSTABLE',
            'interpretation': interpret(direction_count, significant_count, len(cases), relative)})
    reference_hash_after = hashlib.sha256(pd.util.hash_pandas_object(
        selected[['image_id', 'file', 'canonical_race']].astype(str), index=False).values.tobytes()).hexdigest()
    if reference_hash_before != reference_hash_after:
        raise ValueError('Selected FairFace reference rows changed during omissions')
    summary = pd.DataFrame(summaries)
    private = pd.DataFrame(repetitions)
    if private.duplicated(['target_order', 'omission_ordinal']).any():
        raise ValueError('Duplicate omission records')
    private.to_csv(output / 'loo_repetitions_private.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    completed = summary.loc[summary.status.eq('COMPLETED')]
    perfect = sum(row.direction_retained_x_n == f'{int(row.omissions_n)}/{int(row.omissions_n)}'
                  and row.global_significance_retained_x_n == f'{int(row.omissions_n)}/{int(row.omissions_n)}'
                  for row in completed.itertuples())
    write_report(output / 'RESULTS_AND_LIMITATIONS.md', summary, perfect)
    validation = {'status': 'PASS', 'baseline_tests': len(primary), 'baseline_features': len(features),
                  'baseline_discoveries': int(primary.significant.sum()),
                  'baseline_bh_reproduced_by_validated_loader': True,
                  'baseline_source_and_output_hashes_verified_by_validated_loader': True,
                  'locked_reference_allocation_replayed': True, 'reference_rows_hash_unchanged': reference_hash_before == reference_hash_after,
                  'completed_targets': int(summary.status.eq('COMPLETED').sum()),
                  'blocked_targets': int(summary.status.str.startswith('BLOCKED').sum()),
                  'completed_with_100_percent_direction_and_global_significance_retention': perfect,
                  'omission_records': len(private), 'all_omissions_match_unique_case_counts': bool(
                      all(row.omissions_n == row.n_patients for row in completed.itertuples())),
                  'q_family_size_each_omission': 9600, 'patient_identifiers_written': False,
                  'tests_performed': 'Synthetic unit tests plus reproducible selected direct SciPy/NumPy checks; no other sensitivity analysis.'}
    write_json(output / 'validation_report.json', validation)
    manifest = {'analysis_id': plan['analysis_id'], 'source_sha256': plan['source_sha256'],
                'task_document_sha256': plan['task_document_sha256'],
                'code_sha256': plan['code_sha256'], 'outputs_sha256': {},
                'private_output': str(output.relative_to(ROOT)), 'public_export': 'none'}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != 'provenance_manifest.json':
            manifest['outputs_sha256'][path.name] = sha(path)
    write_json(output / 'provenance_manifest.json', manifest)
    return summary, validation


def interpret(direction, significance, n, relative):
    direction_full = direction == n
    sig_full = significance == n
    if direction_full and sig_full:
        result = 'Stable in this LOO check: every omission retained direction and global significance.'
    elif not direction_full:
        result = 'Direction changed in at least one omission; this association is unstable to a single patient.'
    elif not sig_full:
        result = 'Direction held, but global significance was lost in at least one omission; this is not proof of an outlier because each omission also reduces n.'
    else:
        result = 'See omission counts for stability.'
    if np.isfinite(relative) and relative > 25:
        result += ' Relative g change exceeded the predefined 25% influence flag.'
    return result


def write_report(path, summary, perfect):
    lines = ['# Selected-five patient leave-one-out results', '',
             'The LOO p-values were recalculated one omission at a time. Each omitted patient changes only that target raw p-value; the remaining 9,599 primary p-values stay fixed before global Benjamini–Hochberg correction. This is a **single-target perturbation global q-value**, not deletion of the patient from every test.', '',
             'Demographic groups are recorded dataset categories, not genetically verified ancestry. LOO assesses dependence on individual patients in this dataset; it is not independent validation, evidence of clinical utility, or proof that a finding is novel. Significance loss may reflect reduced sample size and power and does not establish an outlier.', '',
             '## Copyable summary', '',
             '| Syndrome | Recorded category | Measurement | n cases | n reference | n omissions | Original g | Original raw p | Original global q | Direction retained | Global significance retained | LOO g range | LOO global q range | Max absolute Δg | Max relative g change | Status |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in summary.itertuples():
        if row.status != 'COMPLETED':
            lines.append(f'| {row.display_syndrome} | {row.race} | {row.feature} | — | — | — | — | — | — | — | — | — | — | — | — | {row.status} |')
            continue
        rel = 'undefined' if pd.isna(row.largest_relative_g_change_percent) else f'{row.largest_relative_g_change_percent:.1f}%'
        influence = ' (exceeds 25%)' if row.relative_change_exceeds_25_percent else ''
        lines.append(f'| {row.display_syndrome} | {row.race} | {row.feature} | {int(row.n_patients)} | {int(row.n_reference)} | {int(row.omissions_n)} | {row.original_g:.3f} | {row.original_raw_p:.4g} | {row.original_global_q:.4g} | {row.direction_retained_x_n} | {row.global_significance_retained_x_n} | [{row.loo_g_min:.3f}, {row.loo_g_max:.3f}] | [{row.loo_global_q_min:.4g}, {row.loo_global_q_max:.4g}] | {row.max_abs_g_change:.3f} | {rel}{influence} | {row.stability_flag} |')
    lines += ['', f'Among the completed associations, **{perfect}** had both 100% direction retention and 100% global-significance retention.', '', '## Association interpretations', '']
    for row in summary.itertuples():
        if row.status == 'COMPLETED':
            lines.append(f'- **{row.display_syndrome}, {row.race}, {row.feature}:** {row.interpretation}')
        else:
            lines.append(f'- **{row.display_syndrome}, {row.race}, {row.feature}:** {row.status}. No substitute feature or syndrome was analyzed.')
    lines += ['', '## Method and limits', '',
              '- Cases are the unique eligible GMDB patients in the target recorded category; one distinct case is omitted in each of exactly n repetitions. The original race-matched FairFace references are held fixed.',
              '- Raw p-values use two-sided SciPy Mann–Whitney U `method="auto"`, matching the primary exact/asymptotic and tie semantics. Hedges g uses the primary pooled-SD estimator and small-sample correction; sign is syndrome minus reference.',
              '- For each omission, global BH is recomputed across all 9,600 tests after replacing only the one target raw p-value. A target is globally significant when its resulting q is below 0.05.',
              '- The 25% flag compares maximum absolute g change with absolute original g. Relative change is undefined when original g is zero.',
              '- The repetition file is private and contains omission ordinals only; it has no patient identifiers, photographs, or patient-level facial measurements. No manuscript, primary output, active-analysis selector, or sensitivity configuration was changed.', '']
    path.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    summary, validation = run(args.output_dir)
    print(summary.to_string(index=False))
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
