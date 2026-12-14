# PRISM anatomical region analysis

This exploratory workflow tests GMDB case versus FairFace reference rank-location associations in seven facial regions. It uses the frozen November 15 reference selection, one photograph per patient, original quality controls and 80 eligible syndrome–demographic cells. The 67 syndromes contain 736 eligible patients. FairFace contributes 889 distinct reference photographs across strata.

## Region mapping

The locked feature dictionary uses nine labels. The workflow combines orbital and iris/gaze labels into Eyes and gaze (29 + 16). It combines global shape and forehead labels into Face and forehead (6 + 4). The five remaining labels map one to one. All 120 features must map uniquely, with counts of 45, 20, 17, 15, 10, 8 and 5 for the seven requested regions. The full crosswalk, formulas and feature definitions are included in the local outputs.

## Inference

Within each contributing stratum, pool the feature values, calculate midranks and center the case rank sum. Weight each stratum by 1/(N + 1), then divide the combined score by its tie-adjusted null standard deviation. Features with zero variance have Z = 0. The primary omnibus statistic is the mean of Z² in each region. A secondary statistic takes the maximum absolute Z within the region.

Each joint draw independently samples a uniform case subset of fixed size within each stratum. The same subset labels are used across all features. The exact tail fraction is used when the product of stratum assignment counts is at most 100,000. Otherwise the default fixed analysis draws 100,000 permutations and uses the plus-one tail estimate. [Permutation p-values should never be zero](https://pubmed.ncbi.nlm.nih.gov/21044043/).

The sex sensitivity keeps demographic eligibility fixed and uses demographic group × recorded sex strata with case and reference overlap. The shared FairFace age band is 3–9 years. Each of the four design/statistic combinations defines its own 469-test BH and BY families. A planned region with no informative feature receives p = 1. Only mean-square with demographic strata is primary.

Pointwise Clopper–Pearson intervals quantify simulation uncertainty. Applying the two adjustments to the lower and upper endpoints gives a descriptive decision envelope. Flagged syndrome/design pairs receive 500,000 independent draws, with both statistics recalculated using the same labels. Substitution diagnostics show which calls change. The fixed-run estimates define the reported family to avoid selecting inference based on the first estimates. The envelopes are descriptive and use pointwise intervals.

## Reproduction

Run from the repository root using the existing environment and frozen local data.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B research/anatomical_region_analysis/run.py
.venv/bin/python -B research/anatomical_region_analysis/verify.py --results local_review/anatomical_region_analysis_20261213
```

The Git-ignored result directory contains the report, private tables, six figure sets and SHA-256 provenance. The repository aggregate contains study-wide counts. The verifier independently enumerates small tied examples using pairwise wins, checks single-stratum U equivalence, tests synchronized permutations and duplicate features, and verifies conditional null calibration and corrections.

The test depends on exchangeability within the recorded strata. Case status and image source coincide, and region rankings can reflect differences in feature correlations, reliability and power. Feature contributions and the clinical candidate comparisons describe the observed data. Clinical and external validation require independent evidence.
