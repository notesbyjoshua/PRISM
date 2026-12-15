from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from run import BASE, KEYS, METHODS, ROOT, VARIANTS, common

PLAN_KEYS = ['disease', 'feature']
TITLES = {'full': 'Full region', 'single_out': 'One feature omitted', 'related_out': 'Related set omitted'}


def contributions(mapping, feature, plan):
    rows = []
    for mode, frame in feature.items():
        for item in plan.itertuples():
            part = frame.loc[frame.disease.eq(item.disease) & frame.anatomical_region.eq(item.anatomical_region)]
            part = part[['feature', 'z', 'rank_delta', 'p', 'q_bh', 'q_by']].rename(columns={
                'feature': 'region_feature', 'p': 'p_feature', 'q_bh': 'q_bh_feature', 'q_by': 'q_by_feature'})
            part['mode'], part['disease'], part['feature'], part['label'] = mode, item.disease, item.feature, item.label
            part['removed_single'] = part.region_feature.eq(item.feature)
            part['removed_related'] = part.region_feature.isin(item.related_features)
            for variant, include in zip(VARIANTS, [np.ones(len(part), bool), ~part.removed_single, ~part.removed_related]):
                squared = part.z.pow(2).where(include, 0.)
                part[f'share_{variant}'] = squared/squared.sum() if squared.sum() > 0 else 0.
            rows.append(part)
    result = pd.concat(rows, ignore_index=True)
    formulas = mapping[['feature', 'formula']].rename(columns={'feature': 'region_feature'})
    return result.merge(formulas, on='region_feature', validate='many_to_one')


def save(fig, folder, name):
    for extension in ['png', 'pdf']:
        fig.savefig(folder / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def figures(out, tests, detail, plan):
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    colors = ['#245e7a', '#3c867b', '#b36c3d']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True, layout='constrained')
    for axis, mode, title in zip(axes, ['primary', 'sex'], ['Demographic strata', 'Demographic × recorded sex']):
        for i, item in enumerate(plan.itertuples()):
            part = tests.loc[tests['mode'].eq(mode) & tests.label.eq(item.label)].set_index('variant').loc[list(VARIANTS)]
            q = part.q_bh_469.to_numpy(copy=True)
            q[0] = part.loc['full', 'q_bh_locked']
            values = -np.log10(q)
            values[~part.supported.to_numpy()] = np.nan
            axis.plot(values, i+np.array([-.18, 0, .18]), color='#999999', linewidth=.8)
            for j, (value, offset, color) in enumerate(zip(values, [-.18, 0, .18], colors)):
                if np.isfinite(value):
                    axis.scatter(value, i+offset, color=color, zorder=3, s=26,
                                 label=TITLES[VARIANTS[j]] if i == 0 else None)
                else:
                    axis.text(.07, i+offset, 'Unsupported', transform=axis.get_yaxis_transform(),
                              ha='left', va='center', fontsize=7, color=color)
        axis.axvline(-np.log10(.05), color='#555555', linestyle=':', linewidth=1)
        axis.set_title(title)
        axis.set_xlabel('−log₁₀(global BH q, 469-test family)')
        axis.grid(axis='y', alpha=.17)
    axes[0].set_yticks(np.arange(len(plan)), plan.label)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower right', frameon=False, fontsize=8)
    save(fig, folder, 'paired_region_q')
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), layout='constrained')
    for axis, item in zip(axes.flat, plan.itertuples()):
        part = detail.loc[detail['mode'].eq('primary') & detail.label.eq(item.label)]
        top = part.sort_values('share_full', ascending=False).head(10)
        if not top.removed_single.any():
            top = pd.concat([top, part.loc[part.removed_single]])
        values, names = top.share_full.to_list(), top.region_feature.str.replace('_', ' ').to_list()
        palette = np.select([top.removed_single, top.removed_related], [colors[2], colors[1]], default=colors[0]).tolist()
        if len(top) < len(part):
            values.append(1-sum(values))
            names.append('Other features combined')
            palette.append('#a9a9a9')
        axis.barh(names[::-1], np.array(values[::-1])*100, color=palette[::-1])
        axis.set_title(item.label)
        axis.set_xlabel('Share of full-region Z² (%)')
        axis.tick_params(axis='y', labelsize=7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=label) for c, label in zip([colors[2], colors[1], colors[0]],
               ['Highlighted feature', 'Other related feature', 'Feature retained in set-out test'])],
               loc='outside lower center', ncol=3, frameon=False)
    save(fig, folder, 'candidate_feature_contributions')


def summary_counts(tests, diagnostic, norm, metadata):
    results = {}
    keys = ['mode', 'variant', 'disease', 'anatomical_region']
    for (mode, variant), part in tests.groupby(['mode', 'variant']):
        entry = dict(planned=len(part), supported=int(part.supported.sum()))
        for family in ['six', '469']:
            for method in METHODS:
                col = f'q_{method}_{family}'
                entry[f'{method}_{family}'] = int(part[col].lt(.05).sum())
                entry[f'borderline_{method}_{family}'] = int(part[f'mc_{method}_borderline_{family}'].sum())
                if len(diagnostic):
                    check = part[keys+[col]].merge(diagnostic[keys+[col]], on=keys, validate='one_to_one')
                    entry[f'diagnostic_changes_{method}_{family}'] = int(
                        check[col+'_x'].lt(.05).ne(check[col+'_y'].lt(.05)).sum())
        results.setdefault(mode, {})[variant] = entry
    norm_summary = {}
    for (mode, variant), part in norm.groupby(['mode', 'variant']):
        norm_summary.setdefault(mode, {})[variant] = dict(
            tested=len(part), sign_matches_original=int(part.sign_matches_original.sum()),
            bh=int(part.q_bh.lt(.05).sum()), by=int(part.q_by.lt(.05).sum()))
    return dict(baseline='PRISM_RACE_STRATIFIED_20261115', targets=6,
                locked_region_bh_by={'primary': [234, 118], 'sex': [231, 115]},
                fixed_draws=metadata['fixed_draws'], diagnostic_draws=metadata['diagnostic_draws'],
                regional=results, normalization=norm_summary, raw_component_analysis='unavailable')


def replaced_families(tests):
    locked = pd.read_csv(BASE / 'all_region_tests.csv', float_precision='round_trip')
    families = []
    for (mode, variant), changes in tests.loc[tests.variant.ne('full')].groupby(['mode', 'variant']):
        baseline = locked.loc[locked['mode'].eq(mode) & locked.statistic.eq('mean_square')].set_index(KEYS)
        p = baseline.p.copy()
        replacement = changes.set_index(KEYS).p
        p.update(replacement)
        frame = pd.DataFrame(dict(p=p, p_locked=baseline.p, q_bh_locked=baseline.q_bh, q_by_locked=baseline.q_by))
        for method in METHODS:
            frame[f'q_{method}'] = multipletests(p, method=f'fdr_{method}')[1]
            np.testing.assert_allclose(frame.loc[replacement.index, f'q_{method}'], changes[f'q_{method}_469'])
        families.append(frame.assign(mode=mode, variant=variant,
                                     replaced=frame.index.isin(replacement.index)).reset_index())
    return pd.concat(families, ignore_index=True)


def report(out, tests, diagnostic, norm, plan, aggregate, audit, metadata):
    lines = ['# PRISM regional candidate follow-up', '',
             '## Regional results', '',
             'The baseline replay reproduced 234 of 469 BH and 118 BY discoveries with demographic strata, '
             'and 231 BH and 115 BY with demographic × recorded sex strata. The new tests kept the same '
             'cohorts and compared full and reduced statistics on synchronized permutation draws.', '',
             'The tables show global BH q-values. Full uses the original 469-test correction. Each omission '
             'column substitutes its six new raw p-values into that same family before correction. The '
             'separate six-test BH and BY values and full-family BY values are in the detailed results.', '']
    for mode, title in [('primary', 'Demographic strata'), ('sex', 'Demographic × recorded sex')]:
        lines += [f'### {title}', '', '| Candidate | Full | One omitted | Related set omitted | Features remaining |',
                  '|---|---:|---:|---:|---:|']
        for item in plan.itertuples():
            part = tests.loc[tests['mode'].eq(mode) & tests.label.eq(item.label)].set_index('variant')
            full, single, related = (part.loc[key] for key in VARIANTS)
            related_cell = f'{related.q_bh_469:.4g}' if related.supported else 'Unsupported'
            lines.append(f'| {item.label} | {full.q_bh_locked:.4g} | {single.q_bh_469:.4g} | '
                         f'{related_cell} | {single.features} / {related.features} |')
        lines.append('')
        entry = aggregate['regional'][mode]
        lines += [f'Among the six targets, {entry["single_out"]["bh_six"]} passed six-test BH after one omission '
                  f'and {entry["related_out"]["bh_six"]} passed after the set omission. The corresponding '
                  f'469-test replacement counts were {entry["single_out"]["bh_469"]} and '
                  f'{entry["related_out"]["bh_469"]}.', '']
    for variant, description in [('single_out', 'removing the highlighted feature'),
                                 ('related_out', 'removing the related set')]:
        part = tests.loc[tests['mode'].eq('primary') & tests.variant.eq(variant)]
        lost = part.loc[part.supported & part.q_bh_469.ge(.05), 'label'].tolist()
        if lost:
            lines.append(f'After {description}, the primary regional q-value exceeded 0.05 for '
                         + ', '.join(lost) + '.')
        else:
            lines.append(f'All supported primary associations passed global BH after {description}.')
    lines += ['', 'The Down syndrome eyebrow set uses the same upper and lower brow landmarks throughout. Its set-out '
              'test was unsupported and contributed p = 1 to both correction families. The remaining-feature table '
              'reports signed rank deltas, squared Z contributions and existing feature-level q-values. '
              'The correlation table gives descriptive Spearman coefficients within each stratum and cohort.', '',
              '## Monte Carlo uncertainty', '',
              f'The fixed follow-up used {metadata["fixed_draws"]:,} draws per syndrome and design. An independent '
              f'{metadata["diagnostic_draws"]:,}-draw check was scheduled for any syndrome/design combination whose '
              'adjusted interval crossed the discovery threshold. The output records hit counts and pointwise '
              '95% binomial intervals. Adjusted endpoint envelopes are descriptive.', '']
    if len(diagnostic):
        changes = diagnostic.merge(tests[['mode', 'variant', 'label', 'q_bh_six', 'q_by_six', 'q_bh_469', 'q_by_469']],
                                   on=['mode', 'variant', 'label'], suffixes=('_check', '_fixed'), validate='one_to_one')
        for row in changes.loc[changes.variant.ne('full')].itertuples():
            fields = [f'q_{method}_{family}' for method in METHODS for family in ['six', '469']]
            revised = [field for field in fields if (getattr(row, field+'_check') < .05) !=
                       (getattr(row, field+'_fixed') < .05)]
            if revised:
                lines.append(f'- {row.label}, {row.mode}, {TITLES[row.variant].lower()}. Changed calls: {", ".join(revised)}.')
    else:
        lines.append('No reduced test met the diagnostic rerun rule.')
    lines += ['', '## Normalization', '',
              'The frozen inputs store normalized features. The aligned coordinates and separately saved raw numerators '
              'and bizygomatic widths for the selected images are missing. Reprocessing would require approved access '
              'to the exact selected images, the pinned FaceKit extractor and model, and a private export of the '
              'aligned landmark components under the original quality and selection rules.', '',
              'The verified formulas divide both Mabry linear measurements by bizygomatic width. The same scale '
              'normalizes chin width and right fissure length. Down eyebrow area averages two projected polygon '
              'areas divided by squared bizygomatic width. The prior Mabry ratio cancels the shared scale '
              f'(p = {audit["prior_mabry_ratio"]["ratio_p"]:.3f}), leaving denominator variation unresolved.', '',
              'Two algebraic sensitivities used maxillary width and mouth commissure width as alternative scales. '
              'Both widths are available as ratios to bizygomatic width in the frozen inputs. Dividing by those '
              'ratios, squared for eyebrow area, changes the effective denominator without using pixels as physical '
              'units. Candidate numerators and these scale landmarks are distinct. Mouth width may reflect expression. '
              'Each design corrects across all 18 planned normalization tests, including the original ratios. '
              'The output also gives within-stratum summaries of each alternative scale relative to bizygomatic width.', '',
              '| Design and normalization | Same sign / 6 | BH / 6 | BY / 6 |', '|---|---:|---:|---:|']
    for mode, variants in aggregate['normalization'].items():
        for variant, row in variants.items():
            lines.append(f'| {mode} · {variant} | {row["sign_matches_original"]} | {row["bh"]} | {row["by"]} |')
    lines += ['', '## Interpretation', '',
              'The candidate selection was post hoc. Retained evidence can reflect correlated measurements, shared '
              'normalization or broader differences within the regional feature set. A change in significance can '
              'also reflect reduced power. GMDB and FairFace image source remains linked to case status. The '
              'recorded-sex analysis uses the shared FairFace 3–9 age band. Independent cohorts with comparable '
              'imaging and direct landmark validation are needed for clinical or anatomical interpretation.', '',
              '![Paired regional q-values](figures/paired_region_q.png)', '',
              '![Feature contributions](figures/candidate_feature_contributions.png)', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def deliver(out, tests, strata, corr, norm, den, diagnostic, audit, mapping, feature, plan, metadata):
    for mode, group in norm.groupby('mode'):
        assert len(group) == 18
        for method in METHODS:
            norm.loc[group.index, f'q_{method}'] = multipletests(group.p, method=f'fdr_{method}')[1]
    detail = contributions(mapping, feature, plan)
    aggregate = summary_counts(tests, diagnostic, norm, metadata)
    replaced = replaced_families(tests)
    aggregate['whole_replacement_families'] = {}
    for (mode, variant), family in replaced.groupby(['mode', 'variant']):
        aggregate['whole_replacement_families'].setdefault(mode, {})[variant] = {
            method: int(family[f'q_{method}'].lt(.05).sum()) for method in METHODS}
    frames = {'region_tests': tests, 'strata': strata, 'feature_contributions': detail, 'feature_correlations': corr,
              'normalization_tests': norm, 'relative_denominator_summary': den, 'all_469_replacement_tests': replaced}
    if len(diagnostic):
        frames['monte_carlo_diagnostics'] = diagnostic
    for name, frame in frames.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    common.write_json(out / 'normalization_input_audit.json', audit)
    common.write_json(out / 'aggregate_results.json', aggregate)
    figures(out, tests, detail, plan)
    report(out, tests, diagnostic, norm, plan, aggregate, audit, metadata)
    metadata['code_sha256'] = {p.name: common.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    metadata['output_sha256'] = {str(p.relative_to(out)): common.sha(p) for p in sorted(out.rglob('*'))
                                 if p.is_file() and p.name != 'provenance.json'}
    common.write_json(out / 'provenance.json', metadata)
    common.write_json(ROOT / 'research/regional_candidate_followup/aggregate_results.json', aggregate)
