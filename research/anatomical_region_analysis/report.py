from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS = ['disease', 'anatomical_region']


def display(disease):
    name = disease.split('__')[0].split(';')[0]
    if name.startswith('Hyperphosphatasia'):
        return 'Mabry syndrome'
    return name.title() if name.isupper() else name


def save(fig, path):
    for suffix in ['png', 'pdf']:
        fig.savefig(path.with_suffix('.' + suffix), dpi=300, bbox_inches='tight')
    plt.close(fig)


def figures(out, primary, by_region, feature, candidates, regions):
    folder = out / 'figures'
    folder.mkdir(exist_ok=True, mode=0o700)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    grid = primary.pivot(index='disease', columns='anatomical_region', values='q_bh')[regions]
    order = (grid.lt(.05).sum(axis=1).rename('count').to_frame().assign(best=grid.min(axis=1))
             .sort_values(['count', 'best'], ascending=[False, True]).index)
    grid = grid.loc[order]
    fig, ax = plt.subplots(figsize=(9, 15))
    colors = ax.imshow(-np.log10(grid), aspect='auto', cmap='viridis', interpolation='none')
    ax.set_xticks(range(len(regions)), regions, rotation=27, ha='right')
    ax.set_yticks(range(len(grid)), [display(s) for s in grid.index], fontsize=7)
    y, x = np.where(grid.lt(.05))
    ax.scatter(x, y, s=6, c='white', edgecolor='#333333', linewidth=.2)
    ax.set_title('Primary syndrome–region associations')
    fig.colorbar(colors, ax=ax, label='−log₁₀(global BH q)', shrink=.55, pad=.025)
    save(fig, folder / 'syndrome_region_heatmap')
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout='constrained')
    order = by_region.set_index('anatomical_region').loc[regions].iloc[::-1]
    y = np.arange(len(order))
    ax.barh(y-.17, order.bh, height=.32, color='#286383', label='BH')
    ax.barh(y+.17, order.by, height=.32, color='#bc7744', label='BY')
    ax.set_yticks(y, order.index)
    ax.set_xlim(0, 67)
    ax.set_xlabel('Syndromes with significant region associations (of 67)')
    ax.legend(frameon=False)
    save(fig, folder / 'regional_discovery_counts')
    chosen = candidates[['disease', 'feature']].drop_duplicates().assign(candidate=True)
    for disease, group in candidates.groupby('disease'):
        subset = feature.loc[feature.disease.eq(disease)]
        panels = [(region, subset.loc[subset.anatomical_region.eq(region)].sort_values('contribution_share'))
                  for region in group.anatomical_region.unique()]
        fig, axes = plt.subplots(1, len(panels), figsize=(5.5*len(panels), max(3, max(len(x) for _, x in panels)*.23+1.1)),
                                 squeeze=False, layout='constrained')
        for ax, (region, frame) in zip(axes.flat, panels):
            frame = frame.merge(chosen, on=['disease', 'feature'], how='left')
            ax.barh(frame.feature.str.replace('_', ' '), 100*frame.contribution_share,
                    color=np.where(frame.candidate.eq(True), '#bc7744', '#286383'))
            ax.set_title(region)
            ax.set_xlabel('Share of region sum of squared Z scores (%)')
        fig.suptitle(f'{display(disease)} — clinical candidate features in orange')
        save(fig, folder / ('contributions_' + display(disease).lower().replace(' ', '_').replace('–', '-')))


def overlap(left, right, index=KEYS):
    table = left[index + ['q_bh', 'q_by']].merge(
        right[index + ['q_bh', 'q_by']], on=index, suffixes=('_left', '_right'), validate='one_to_one')
    results = {}
    for method in ['bh', 'by']:
        a, b = (table[f'q_{method}_{side}'].lt(.05) for side in ['left', 'right'])
        results[method] = dict(both=int((a & b).sum()), left_only=int((a & ~b).sum()),
                               right_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))
        table[f'{method}_overlap'] = np.select([a & b, a, b], ['both', 'left_only', 'right_only'], default='neither')
    return results, table


def write_report(out, tests, diagnostic, comparison, coverage, mapping, feature_results, candidates, metadata, regions, common):
    tables, families = {}, {}
    for (mode, stat), frame in tests.groupby(['mode', 'statistic']):
        name = f'{mode}_{stat}'
        tables[name] = frame
        summaries = {}
        for label, subset in [('all', frame), *frame.groupby('eligibility_scope')]:
            summaries[label] = dict(tests=len(subset), supported=int(subset.supported.sum()),
                                    bh=int(subset.q_bh.lt(.05).sum()), by=int(subset.q_by.lt(.05).sum()),
                                    syndromes_bh=int(subset.loc[subset.q_bh.lt(.05), 'disease'].nunique()),
                                    syndromes_by=int(subset.loc[subset.q_by.lt(.05), 'disease'].nunique()))
        families[name] = summaries
    primary = tables['primary_mean_square']
    sex = tables['sex_mean_square']
    primary_sex, sex_overlap = overlap(primary, sex)
    mean_max, stat_overlap = overlap(primary, tables['primary_max_abs'])
    sex_mean_max, sex_stat_overlap = overlap(sex, tables['sex_max_abs'])
    by_region = (tests.assign(bh=tests.q_bh.lt(.05), by=tests.q_by.lt(.05))
                 .groupby(['mode', 'statistic', 'anatomical_region'], as_index=False)
                 .agg(eligible=('supported', 'sum'), bh=('bh', 'sum'), by=('by', 'sum')))
    for method in ['bh', 'by']:
        by_region[f'{method}_fraction_all'] = by_region[method]/67
        by_region[f'{method}_fraction_eligible'] = by_region[method]/by_region.eligible.replace(0, np.nan)
    by_syndrome = (tests.assign(bh=tests.q_bh.lt(.05), by=tests.q_by.lt(.05))
                   .groupby(['mode', 'statistic', 'disease', 'eligibility_scope'], as_index=False)
                   .agg(eligible_regions=('supported', 'sum'), bh=('bh', 'sum'), by=('by', 'sum')))
    contributions = {}
    for mode, frame in feature_results.items():
        region = tables[f'{mode}_mean_square']
        part = frame.merge(region[KEYS + ['q_bh', 'q_by']], on=KEYS, suffixes=('_feature', '_region'), validate='many_to_one')
        part['z_squared'] = part.z.pow(2)
        total = part.groupby(KEYS).z_squared.transform('sum')
        part['contribution_share'] = part.z_squared.div(total.where(total.gt(0))).fillna(0)
        part['zero_variance'] = part.null_variance.eq(0)
        part['region_bh_significant'] = part.q_bh_region.lt(.05)
        contributions[mode] = part
    feature = contributions['primary']
    feat_region = (feature.assign(feature_signal=feature.q_bh_feature.lt(.05), feature_by=feature.q_by_feature.lt(.05))
                   .groupby(KEYS, as_index=False).agg(feature_bh_count=('feature_signal', 'sum'),
                                                     feature_by_count=('feature_by', 'sum'),
                                                     largest_feature_share=('contribution_share', 'max')))
    top_feature = feature.loc[feature.groupby(KEYS).contribution_share.idxmax(), KEYS+['feature']].rename(
        columns={'feature': 'largest_feature'})
    feat_region = feat_region.merge(top_feature, on=KEYS, validate='one_to_one')
    feat_region['single_feature_over_half'] = feat_region.largest_feature_share.gt(.5)
    feat_region = primary.merge(feat_region, on=KEYS, validate='one_to_one')
    any_feature = feat_region.assign(q_bh=np.where(feat_region.feature_bh_count.gt(0), 0., 1.),
                                     q_by=np.where(feat_region.feature_by_count.gt(0), 0., 1.))
    region_feature, feature_overlap = overlap(primary, any_feature)
    candidates = candidates.merge(feature[['disease', 'feature', 'anatomical_region', 'rank_delta', 'q_bh_feature',
                                           'q_by_feature', 'q_bh_region', 'q_by_region', 'contribution_share']],
                                  on=['disease', 'feature'], validate='one_to_one')
    sex_candidate = contributions['sex'][['disease', 'feature', 'rank_delta', 'q_bh_feature', 'q_by_feature',
                                          'q_bh_region', 'q_by_region']].rename(columns=lambda x: x if x in
                                          ('disease', 'feature') else 'sex_' + x)
    candidates = candidates.merge(sex_candidate, on=['disease', 'feature'], validate='one_to_one')
    for mode in ['primary', 'sex']:
        max_stats = tables[f'{mode}_max_abs'][KEYS+['q_bh', 'q_by']].rename(
            columns={f'q_{m}': f'{mode}_max_q_{m}' for m in ['bh', 'by']})
        candidates = candidates.merge(max_stats, on=KEYS, validate='many_to_one')
    candidates = candidates.merge(mapping[['feature', 'formula', 'feature_family']], on='feature', validate='many_to_one')
    candidates['bh_feature_region_alignment'] = np.select(
        [candidates.q_bh_feature.lt(.05) & candidates.q_bh_region.lt(.05),
         candidates.q_bh_feature.lt(.05), candidates.q_bh_region.lt(.05)],
        ['both', 'feature_only', 'region_only'], default='neither')
    coverage_summary = (coverage.assign(case_used=coverage.case_n.where(coverage.contributes, 0))
                        .groupby('mode')[['contributes', 'case_used']].sum())
    supported_test_summary = {mode: dict(contributing_strata=int(row.contributes), case_observations=int(row.case_used))
                              for mode, row in coverage_summary.iterrows()}
    uncertainty = {}
    for (mode, stat), frame in tests.groupby(['mode', 'statistic']):
        entry = {}
        for method in ['bh', 'by']:
            row = dict(pointwise_envelope_crossings=int(frame[f'mc_{method}_borderline'].sum()))
            if len(comparison):
                checks = comparison.loc[comparison['mode'].eq(mode) & comparison.statistic.eq(stat)]
                row['diagnostic_decision_changes'] = int((checks[f'q_{method}_fixed'].lt(.05) !=
                                                          checks[f'q_{method}_diagnostic'].lt(.05)).sum())
                row['diagnostic_envelope_crossings'] = int(checks[f'mc_{method}_borderline_diagnostic'].sum())
            entry[method] = row
        uncertainty[f'{mode}_{stat}'] = entry
    result = dict(baseline='PRISM_RACE_STRATIFIED_20261115', patients=736, syndromes=67, references=889,
                  eligible_demographic_cells=80, region_feature_counts={r: n for r, (n, _) in regions.items()},
                  families=families, primary_vs_sex=primary_sex, primary_mean_vs_max=mean_max,
                  sex_mean_vs_max=sex_mean_max, primary_region_vs_any_feature=region_feature,
                  primary_bh_regions_with_one_feature_over_half=int(
                      (feat_region.q_bh.lt(.05) & feat_region.single_feature_over_half).sum()),
                  coverage=supported_test_summary, monte_carlo=uncertainty,
                  diagnostic_syndrome_designs=len(diagnostic[['mode', 'disease']].drop_duplicates()),
                  fixed_permutations_per_syndrome=metadata['fixed_draws'],
                  extra_permutations_per_flagged_syndrome=metadata['diagnostic_draws'])
    result['primary_counts_by_region'] = {
        row.anatomical_region: dict(bh=int(row.bh), by=int(row.by), eligible=int(row.eligible))
        for row in by_region.loc[by_region['mode'].eq('primary') & by_region.statistic.eq('mean_square')].itertuples()
    }
    frames = {'all_region_tests': tests, 'monte_carlo_refinement': diagnostic, 'monte_carlo_decisions': comparison,
              'stratum_coverage': coverage, 'feature_region_mapping': mapping, 'regional_counts': by_region,
              'syndrome_counts': by_syndrome, 'primary_sex_overlap': sex_overlap,
              'primary_mean_max_overlap': stat_overlap, 'sex_mean_max_overlap': sex_stat_overlap,
              'region_feature_overlap': feature_overlap, 'region_feature_summary': feat_region,
              'clinical_candidate_regions': candidates}
    for mode, frame in contributions.items():
        frames[f'{mode}_feature_contributions'] = frame
    for name, frame in frames.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    common.write_json(out / 'aggregate_results.json', result)
    common.write_json(Path(__file__).with_name('aggregate_results.json'), result)
    figures(out, primary, by_region.loc[by_region['mode'].eq('primary') & by_region.statistic.eq('mean_square')],
            feature, candidates, list(regions))
    previous_ratio = common.ROOT / 'local_review/van_elteren_discovery_review_20261206/normalization_check.json'
    normalization = None
    if previous_ratio.is_file():
        import json
        normalization = json.loads(previous_ratio.read_text())
        metadata['input_sha256'][str(previous_ratio.relative_to(common.ROOT))] = common.sha(previous_ratio)
    report(out, result, candidates, metadata, normalization)
    metadata['code_sha256'] = {p.name: common.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    metadata['output_sha256'] = {str(p.relative_to(out)): common.sha(p) for p in sorted(out.rglob('*'))
                                 if p.is_file() and p.name != 'provenance.json'}
    common.write_json(out / 'provenance.json', metadata)


def report(out, result, candidates, metadata, normalization):
    main = result['families']['primary_mean_square']['all']
    sensitivity = result['families']['sex_mean_square']['all']
    both = result['primary_vs_sex']['bh']['both']
    feature = result['primary_region_vs_any_feature']['bh']
    lines = ['# PRISM anatomical region analysis', '', '## Paper results', '',
             f'We assessed 469 syndrome–region associations across 67 syndromes and seven regions. The primary '
             f'demographically stratified permutation test identified **{main["bh"]} associations in '
             f'{main["syndromes_bh"]} syndromes** at global BH q < 0.05. **{main["by"]} associations** passed global BY. '
             f'With recorded sex included in the strata, {sensitivity["bh"]} associations passed BH and '
             f'{sensitivity["by"]} passed BY. The two mean-square analyses shared {both} BH discoveries.', '',
             f'At the feature level, {feature["both"]} syndrome–region pairs had both an omnibus BH discovery and at least '
             f'one existing feature BH discovery. There were {feature["left_only"]} region-only and '
             f'{feature["right_only"]} feature-only pairs. These counts compare separately corrected families. '
             f'One feature supplied more than half of the squared Z sum in '
             f'{result["primary_bh_regions_with_one_feature_over_half"]} primary BH regions.', '',
             '| Primary region | Features | BH n / 67 (%) | BY n / 67 (%) | Eligible syndromes |',
             '|---|---:|---:|---:|---:|']
    for region, row in result['primary_counts_by_region'].items():
        lines.append(f'| {region} | {result["region_feature_counts"][region]} | {row["bh"]} ({row["bh"]/67:.1%}) | '
                     f'{row["by"]} ({row["by"]/67:.1%}) | {row["eligible"]} |')
    lines += ['', '## Sensitivity analyses', '',
              '| Design and statistic | BH / 469 | BY / 469 | Single-group BH / BY | Multi-group BH / BY | Unsupported |',
              '|---|---:|---:|---:|---:|---:|']
    for name, stat in result['families'].items():
        all_, one, multi = (stat[label] for label in ['all', 'single', 'multi'])
        lines.append(f'| {name.replace("_", " ")} | {all_["bh"]} | {all_["by"]} | {one["bh"]} / {one["by"]} | '
                     f'{multi["bh"]} / {multi["by"]} | {469-all_["supported"]} |')
    max_overlap = result['primary_mean_vs_max']['bh']
    uncertainty = result['monte_carlo']['primary_mean_square']
    lines += ['', f'The primary mean-square and max-|Z| tests shared {max_overlap["both"]} BH discoveries, '
              f'with {max_overlap["left_only"]} mean-square-only and {max_overlap["right_only"]} max-only.',
              '', f'The fixed analysis used {metadata["fixed_draws"]:,} joint draws per syndrome when exact enumeration '
              f'exceeded {metadata["exact_assignment_limit"]:,} assignments. The output includes pointwise 95% binomial '
              'intervals for the permutation tails. Recomputing BH and BY at the interval endpoints provides a descriptive '
              f'uncertainty check. It flagged {uncertainty["bh"]["pointwise_envelope_crossings"]} primary BH and '
              f'{uncertainty["by"]["pointwise_envelope_crossings"]} primary BY decisions. '
              f'Independent runs of {metadata["diagnostic_draws"]:,} draws covered '
              f'{result["diagnostic_syndrome_designs"]} flagged syndrome/design combinations across the four families. '
              f'Recalculating the families after substituting those diagnostic p-values changed '
              f'{uncertainty["bh"].get("diagnostic_decision_changes", 0)} primary BH and '
              f'{uncertainty["by"].get("diagnostic_decision_changes", 0)} primary BY calls. '
              'The fixed-run q-values are the reported inference. Diagnostic values characterize Monte Carlo sensitivity.',
              '', '## Clinical candidates', '',
              'Feature q-values below come from the combined van Elteren families. The JSHS category column identifies the '
              'original clinical candidate. Region tests pool all eligible categories for the syndrome.', '',
              '| Syndrome | Feature | JSHS category or shortlist | Region | Rank delta | Feature BH q | Region BH q | '
              'Region BY q | Sex region BH q | Z² share |',
              '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in candidates.itertuples():
        lines.append(f'| {display(row.disease)} | {row.feature} | {row.recorded_category} | {row.anatomical_region} | '
                     f'{row.rank_delta:+.3f} | {row.q_bh_feature:.3g} | {row.q_bh_region:.3g} | {row.q_by_region:.3g} | '
                     f'{row.sex_q_bh_region:.3g} | {row.contribution_share:.1%} |')
    lines += ['', 'Mabry nasal base width is the frontal distance between the alar landmarks. Chin height uses the vertical '
              'distance from menton to mentolabial. Both divide by bizygomatic width, so the nose and chin results can share '
              'scale variation even though the numerators use different landmarks. Kabuki right fissure length also divides '
              'by bizygomatic width. Down eyebrow area uses its square as the denominator. Left, right, mean and asymmetry '
              'features can reuse landmarks and derived measurements. The synchronized label permutations preserve these '
              'dependencies in the observed data.', '']
    if normalization:
        lines += [f'The prior Mabry follow-up divided normalized nasal base width by normalized chin height, '
                  f'which cancels their shared denominator (raw stratified p = {normalization["ratio_p"]:.3f}). '
                  'That ratio leaves shared denominator variation and coupled numerator changes unresolved.', '']
    lines += [
              '## Interpretation and presentation', '',
              f'**Slide result.** {main["bh"]} of 469 syndrome–region associations passed BH. '
              f'{main["by"]} also passed BY and {both} of the primary BH discoveries recurred with sex stratification.',
              '', 'The statistic averages squared feature Z scores within each region. Its permutation null uses the same '
              'complete-vector assignments across all 120 features. This tests rank-location associations. A significant '
              'region can contain several modest signals or a few larger ones. Differences in feature counts, correlations, '
              'measurement reliability and sample sizes affect power and limit comparisons between regions.', '',
              'GMDB and FairFace image source is confounded with case status. Interpretation depends on conditional '
              'exchangeability within the recorded strata. FairFace supplies a shared age band of 3–9 years, and the sex '
              'analysis uses recorded sex within that band. Demographic interaction and independent clinical replication '
              'were outside the scope of this analysis. Reference reuse across syndromes motivates the conservative BY check.',
              '', '**Further work.** Separate numerator and denominator effects with aligned landmark components, assess pose '
              'and source differences, and seek replication in an independently collected, comparably imaged cohort.', '',
              '![Syndrome–region heatmap](figures/syndrome_region_heatmap.png)', '',
              '![Regional discovery counts](figures/regional_discovery_counts.png)', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))
