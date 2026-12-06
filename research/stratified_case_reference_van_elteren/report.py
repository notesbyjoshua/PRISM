import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from run import JSHS


def label(name):
    return name.split('__')[0].split(';')[0]


def save(fig, out, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(out / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def rankings(frame, field):
    frame = frame.assign(raw=frame.p.lt(.05), bh=frame.q_bh.lt(.05), by=frame.q_by.lt(.05))
    table = frame.groupby(field, sort=True).agg(tests=('p', 'size'), raw=('raw', 'sum'),
                                               bh=('bh', 'sum'), by=('by', 'sum')).reset_index()
    return table.sort_values(['bh', 'by', field], ascending=[False, False, True])


def write_outputs(out, result, detail, aggregate):
    plotdir = out / 'figures'
    plotdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white'})
    order = rankings(result['primary'], 'disease').disease
    features = (result['primary'][['feature', 'anatomical_region']].drop_duplicates()
                .sort_values('anatomical_region', kind='stable'))
    fig, axes = plt.subplots(1, 2, figsize=(15, 13), sharey=True, layout='constrained')
    for ax, (mode, frame) in zip(axes, result.items()):
        a = frame.pivot(index='disease', columns='feature', values='rank_delta').reindex(index=order, columns=features.feature)
        im = ax.imshow(a, cmap='RdBu_r', norm=Normalize(-1, 1), aspect='auto', interpolation='nearest')
        regions = features.groupby('anatomical_region', sort=True).size()
        edges = np.r_[0, regions.cumsum()]
        ax.set_xticks((edges[:-1] + edges[1:] - 1)/2, regions.index, rotation=60, ha='right', fontsize=7)
        ax.set_yticks(range(len(order)), [label(s) for s in order], fontsize=6)
        for edge in edges[1:-1]:
            ax.axvline(edge-.5, color='white', lw=.55)
        sig = frame.loc[frame.q_bh.lt(.05)]
        ax.scatter(a.columns.get_indexer(sig.feature), a.index.get_indexer(sig.disease), s=1.1, color='#172331')
        ax.set_title(mode.title())
    fig.suptitle('Combined case–reference rank effects · dots mark global BH q < 0.05')
    fig.colorbar(im, ax=axes, shrink=.45, label='Weighted rank delta · GMDB minus FairFace')
    save(fig, plotdir, 'cross_syndrome_effect_heatmap')
    fig, ax = plt.subplots(figsize=(7.5, 3.3), layout='constrained')
    names = ['Original only', 'Both', 'Combined only']
    y = np.arange(3)
    for i, (mode, values) in enumerate(aggregate.items()):
        count = [values['all']['bh_overlap'][k] for k in ['original_only','both','combined_only']]
        bars = ax.barh(y + .20*i, count, .2, label=mode.title(), color=['#166777','#d17b48'][i])
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_yticks(y + .10, names)
    ax.set_xlabel('Unique syndrome–feature associations')
    ax.set_title('Original and combined discoveries at global BH q < 0.05')
    ax.legend(frameon=False)
    ax.margins(x=.14)
    save(fig, plotdir, 'original_vs_combined_overlap')
    for field, filename in [('disease', 'syndrome_significance_counts'), ('anatomical_region', 'region_significance_counts')]:
        tables = {mode: rankings(frame, field) for mode, frame in result.items()}
        for mode, table in tables.items():
            table.to_csv(out / f'{mode}_{filename}.csv', index=False)
        axes_rows = 2 if field == 'disease' else 1
        fig, axgrid = plt.subplots(axes_rows, 2, figsize=(13, 13 if axes_rows == 2 else 4.5), layout='constrained',
                                  squeeze=False, sharex=True)
        for col, (mode, table) in enumerate(tables.items()):
            for row, sub in enumerate(np.array_split(np.arange(len(table)), axes_rows)):
                ax = axgrid[row, col]
                tab = table.iloc[sub[::-1]]
                pos = np.arange(len(tab))
                for key, color, marker in [('raw','#b5c8d1','o'),('bh','#166777','o'),('by','#a95032','D')]:
                    ax.scatter(tab[key], pos, color=color, marker=marker, s=14, label=key.upper())
                ax.set_yticks(pos, [label(x) for x in tab[field]], fontsize=6 if axes_rows == 2 else 8)
                ax.set_title(mode.title())
                ax.set_xlabel('Significant measurements')
        axgrid[0, 0].legend(frameon=False, ncols=3, fontsize=7)
        save(fig, plotdir, filename)
    jshs_combined = []
    jshs_demo = []
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.9), layout='constrained', squeeze=False)
    for i, (syndrome, feature, focus, title) in enumerate(JSHS):
        for j, (mode, frame) in enumerate(result.items()):
            r = frame.loc[frame.disease.eq(syndrome) & frame.feature.eq(feature)].iloc[0]
            sub = detail[mode].loc[detail[mode].disease.eq(syndrome) & detail[mode].feature.eq(feature)]
            jshs_combined.append(r.to_dict() | {'analysis': mode, 'jshs_category': focus})
            jshs_demo.extend(sub.assign(analysis=mode, jshs_category=focus).to_dict('records'))
            ax = axes[i, j]
            ax.axvline(0, color='#a4aab0', lw=.7)
            for k, item in enumerate(sub.itertuples()):
                color = '#166777' if item.canonical_race == focus else '#647987'
                if np.isfinite(item.hedges_g):
                    ax.errorbar(item.hedges_g, k, xerr=[[item.hedges_g-item.g_ci_low],
                                [item.g_ci_high-item.hedges_g]], fmt='o', color=color, capsize=3)
            ax.set_yticks(range(len(sub)), [f'{r.canonical_race} ({r.case_n}/{r.reference_n})' for r in sub.itertuples()])
            ax.set_title(f'{title} · {mode}\nCombined δ={r.rank_delta:+.2f}, BH q={r.q_bh:.3g}', fontsize=9)
            ax.set_xlabel('Hedges’ g · approximate 95% CI')
    save(fig, plotdir, 'jshs_forest_plots')
    pd.DataFrame(jshs_combined).to_csv(out / 'jshs_combined.csv', index=False)
    pd.DataFrame(jshs_demo).to_csv(out / 'jshs_demographic_effects.csv', index=False)
    write_report(out, result, aggregate, jshs_combined, jshs_demo)


def write_report(out, result, aggregate, combined, demo):
    lines = ['# Stratified case–reference van Elteren analysis', '',
             'The frozen November 15 baseline supplies 736 GMDB patients across 67 syndromes and 889 FairFace '
             'reference images. Each analysis tests 120 features per syndrome (8,040 tests), including single-category '
             'syndromes. Comparisons use recorded dataset categories.', '',
             '| Analysis | Group scope | Syndromes | Tests | Raw p < .05 | BH q < .05 | BY q < .05 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for mode, scopes in aggregate.items():
        for scope in ['all', 'single_group', 'multi_group', 'unsupported']:
            r = scopes[scope]
            if r['tests']:
                lines.append(f'| {mode} | {scope} | {r["syndromes"]} | {r["tests"]:,} | {r["raw_p_lt_005"]:,} | '
                             f'{r["bh_q_lt_005"]:,} | {r["by_q_lt_005"]:,} |')
    lines += ['', '## Overlap at the syndrome–feature level', '',
              'The original analysis counts an association once if any eligible demographic test passed the named '
              'correction across its 9,600 tests. The original BY calculation is new and uses the frozen p-values. '
              'Each combined analysis corrects its own 8,040 tests.', '',
              '| Analysis | Correction | Both | Original only | Combined only | Neither |',
              '|---|---|---:|---:|---:|---:|']
    for mode, groups in aggregate.items():
        for correction in ['bh','by']:
            o = groups['all'][correction+'_overlap']
            lines.append(f'| {mode} | {correction.upper()} | {o["both"]} | {o["original_only"]} | '
                         f'{o["combined_only"]} | {o["neither"]} |')
    lines += ['', '### Direction across categories', '']
    for mode, frame in result.items():
        m = frame.loc[frame.contributing_groups.gt(1)]
        discovery = m.loc[m.q_bh.lt(.05)]
        for title, t in [('all multi-category tests', m), ('BH discoveries', discovery)]:
            same = t.direction_pattern.isin(['all_positive', 'all_negative']).sum()
            mixed = t.direction_pattern.eq('mixed_signs').sum()
            lines.append(f'- {mode.title()}, {title}. {same:,}/{len(t):,} agree in sign, {mixed:,} have mixed signs, '
                         f'and {len(t)-same-mixed:,} include zero or undefined directions without mixed signs.')
        lines.append(f'- {mode.title()} retained {int(frame.groupby("disease").case_n.first().sum())} patients across '
                     'the syndrome analyses. Reference images are reused across syndromes.')
    matched = result['primary'].merge(result['sensitivity'], on=['disease', 'feature'], validate='one_to_one',
                                      suffixes=('_primary', '_sensitivity'))
    for correction in ['bh', 'by']:
        primary = matched[f'q_{correction}_primary'].lt(.05)
        sensitivity = matched[f'q_{correction}_sensitivity'].lt(.05)
        lines.append(f'- Across primary and sensitivity at {correction.upper()} q < 0.05, '
                     f'{(primary & sensitivity).sum()} passed both, {(primary & ~sensitivity).sum()} passed '
                     f'primary only and {(~primary & sensitivity).sum()} passed sensitivity only.')
    lines += ['', '## JSHS findings', '',
              '| Syndrome · feature | Analysis | Contributing categories | Cases / references | Strata | Rank δ | p | BH q | BY q |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in combined:
        lines.append(f'| {label(r["disease"])} · {r["feature"]} | {r["analysis"]} | {r["categories"].replace("|", ", ")} | '
                     f'{r["case_n"]} / {r["reference_n"]} | {r["contributing_strata"]} | {r["rank_delta"]:+.3f} | '
                     f'{r["p"]:.4g} | {r["q_bh"]:.4g} | {r["q_by"]:.4g} |')
    lines += ['', '| Syndrome | Analysis | Category | Cases / references | Hedges’ g | Within-category p | Original BH q |',
              '|---|---|---|---:|---:|---:|---:|']
    for r in demo:
        lines.append(f'| {label(r["disease"])} | {r["analysis"]} | {r["canonical_race"]} | '
                     f'{r["case_n"]} / {r["reference_n"]} | {r["hedges_g"]:+.3f} | {r["demographic_p"]:.4g} | {r["q_bh"]:.4g} |')
    lines += ['', 'Demographic p-values are descriptive comparisons within each category. Sensitivity p-values '
              'combine that category’s sex strata. The displayed demographic q-values come from the original analysis. '
              'Sensitivity demographic g pools patients and references from contributing sex strata within each '
              'category. Forest intervals are approximate, descriptive and unadjusted for multiplicity.', '',
              '## Methods and interpretation', '',
              'The rank statistic sums weighted centered Mann–Whitney U statistics with weight 1/(stratum size + 1). '
              'The two-sided normal tail uses the conditional tie-adjusted null variance and no continuity correction '
              'when combining multiple strata. Single strata use SciPy’s original two-sided Mann–Whitney auto method. '
              'Missing case/reference strata contribute no ranks. Unsupported hypotheses remain in the planned family at p = 1.', '',
              'Rank delta is twice the weighted within-stratum case-win probability minus one, using weights '
              'proportional to comparable case–reference pairs divided by stratum size plus one. Signs and demographic '
              'Hedges’ g describe direction and magnitude. Mixed directions can cancel in the combined statistic. '
              'Sign agreement is descriptive and supplies no interaction test.', '',
              'The sensitivity analysis matches within recorded category, recorded sex and the common 3–9 age band. '
              'FairFace provides no finer ages, so age differences within that band remain possible. Missing or '
              'unmatched sex strata are excluded without changing the original cohort eligibility. The normal approximation '
              'may be imperfect for small strata. The output records their fraction of the null variance.', '',
              'The separate global BH and BY analyses have different dependence assumptions. Shared reference images '
              'and correlated facial features induce dependence across hypotheses. Dataset and case status remain linked, '
              'and the comparison provides no independent clinical validation.', '',
              '## Outputs', '',
              'Full test tables, demographic effects and stratum counts are provided separately for both analyses. '
              'The significance count tables include every syndrome and region. Figures are available as PNG and PDF '
              'in the figures folder. The provenance and verification files record the input hashes and numerical checks.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
