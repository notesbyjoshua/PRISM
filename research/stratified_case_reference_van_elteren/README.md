# Stratified case–reference van Elteren analysis

This workflow replaces the earlier tracked within-syndrome patient-to-patient van Elteren analysis. It combines GMDB versus FairFace contrasts across matched strata to produce one two-sided p-value per syndrome and feature.

The frozen November 15, 2026 baseline supplies 736 patients, 67 syndromes, 889 reference images, and 120 features. The original case eligibility, quality control, feature schema, and selected FairFace sample carry forward. Both analysis families contain 8,040 hypotheses.

- **Primary** combines eligible recorded demographic groups within each syndrome. Single-group syndromes reproduce the original Mann–Whitney p-values before the new global correction.
- **Sensitivity** uses recorded demographic group, recorded sex, and the shared FairFace age band of 3–9 years. The band provides no finer age adjustment. A sex stratum contributes only when both datasets have observations. Initial demographic eligibility remains fixed.

For each stratum, the statistic centers the Mann–Whitney U and weights it by 1/(total stratum size + 1). The multistratum test combines scores and tie-adjusted null variances, then uses a two-sided normal tail without a continuity correction. The single-stratum path uses the original SciPy Mann–Whitney auto method. This is an analytic test with no simulation resolution floor. Small strata can still limit the accuracy of the normal approximation, and the detailed tables record their share of null variance. All-tied and unsupported tests receive p = 1.

The signed rank delta is twice the weighted case-win probability minus one. Each stratum’s probability is weighted by its number of case–reference pairs divided by its total size plus one. Demographic Hedges’ g estimates describe mean differences. Sensitivity g is pooled over the contributing sex strata within each category, while sensitivity p-values use within-stratum ranks. The forest plots show approximate descriptive 95% intervals for g. Mixed signs across demographic groups can attenuate the combined score.

BH and BY are applied globally within each analysis. In the overlap tables, an original discovery means at least one original demographic test passed the specified global correction across its 9,600 tests. Original BY uses the locked original p-values. These analyses combine contrasts across observed strata and do not test an interaction. Case status and image source remain linked.

## Results and reproduction

[Aggregate results](aggregate_results.json) include counts by analysis, group scope, and overlap with the original analysis. Detailed syndrome and feature results, demographic effects, all five figure sets, and provenance are stored in the ignored local review directory. See `REPORT.md` there for the JSHS comparisons.

Run from the repository root with the existing PRISM environment and frozen private inputs:

```sh
.venv/bin/python -B research/stratified_case_reference_van_elteren/verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B research/stratified_case_reference_van_elteren/run.py
```

The default results directory is `local_review/stratified_case_reference_van_elteren_20261206/`. The run verifies the primary single-group p-values and demographic g estimates against the frozen results, independently checks selected real feature calculations in every syndrome, and validates the correction families. The synthetic verifier checks tied ranks, exact and asymptotic single-stratum equivalence, missing strata, enumerated null variance, and both adjustment methods.

Method reference: [Sample size estimation for the van Elteren test](https://doi.org/10.1002/sim.2441).
