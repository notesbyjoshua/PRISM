# Within-syndrome van Elteren analysis

This analysis compares measured facial traits between recorded demographic cohorts of GMDB patients with the same syndrome. It uses the frozen November 15, 2026 PRISM baseline and one photograph per patient.

## Aggregate results

| Outcome | Result |
|---|---:|
| Syndromes with a testable cohort pair | 10 |
| Cohort pairs tested | 16 |
| Feature tests | 1,920 |
| Feature tests with nominal p < 0.05 | 217 |
| Feature discoveries at global BH q < 0.05 | 0 |
| Feature discoveries at global BY q < 0.05 | 0 |
| Smallest global feature BH q | 0.200 |
| Syndrome joint discoveries at BH q < 0.05 | 0 |
| Smallest syndrome joint BH q | 0.6283 |

All testable syndromes tied at zero significant measurements. The private report reviews ten examples, including the three prespecified JSHS syndromes. Of those three, only Kabuki met eligibility for a direct cohort comparison.

The [aggregate results JSON](aggregate_results.json) includes counts for seven anatomical groups: eyes and gaze (45), eyebrows (20), nose (17), mouth and philtrum (15), face shape and forehead (10), cheeks and midface (8), and chin and jaw (5).

## Methods

Pairs use the primary eligibility threshold of five patients per cohort. The two-sided van Elteren statistic combines centered within-stratum midranks, weighted by the inverse of stratum size plus one. Strata cross age bands (3–4, 5–6 and 7–9 years) with recorded sex. Only strata containing both groups contribute, and a tested pair needs at least two contributing patients per cohort. Fourteen pairs used exact enumeration and two used 199,999 seeded label permutations.

Feature-level p-values are adjusted globally across the 1,920 tests. A joint permutation test uses the largest absolute standardized statistic across 120 measurements for each pair. The syndrome-level result applies Bonferroni across its tested pairs, then BH across testable syndromes. See the [stratified Wilcoxon–Mann–Whitney method](https://doi.org/10.1002/sim.2441).

Small cohorts and limited overlap reduce sensitivity to differences. The direct patient-cohort comparisons can reflect background anatomy or recruitment and acquisition differences. A case–reference interaction analysis would be needed to assess whether a syndrome's effect differs across categories.

## Reproduce

Run from the repository root with the authorized private baseline and cohort inputs available:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B research/within_syndrome_van_elteren/run.py
```

The script writes the full report, feature tests, syndrome rankings, example tables, cohort coverage and provenance to the Git-ignored `local_review/within_syndrome_van_elteren_20261206/` directory. The tracked results contain study-wide and anatomical-group counts.
