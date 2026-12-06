# Follow-up review of combined-only van Elteren discoveries

`run.py` reviews the 95 additional BH-significant syndrome–feature associations from the ten multi-demographic syndromes in the December 6 case–reference analysis. It verifies the locked 8,040-test and overlap totals before extracting exact identifiers. It does not change the primary or sex-stratified correction families.

The full candidate table reports the original minimum demographic p, combined p, global BH/BY q, sex-stratified results, demographic Hedges' g and descriptive confidence intervals, signed weighted-rank contributions, and leave-one-demographic-group-out results. The last check is descriptive and does not constitute independent replication. Conditional permutations for shortlisted features compare raw p-values with the normal approximation; no permutation q-values are reported.

The clinical screen reuses the frozen HPO 2026-09-01 ontology, HPO 2026-09-02 annotations, Orphadata 2026-06-23 annotations, curated syndrome mappings, and previously verified narrative sources. Two additional targeted Mabry sources are recorded in code and the private table. The categories describe clinical trait relationships, not exact measurement equivalence. An absent catalog annotation is classified as uncertain. Neither demographic interactions nor novel phenotypes can be inferred from combined significance.

The shortlist requires consistent demographic signs, at least six cases per demographic group, minimum absolute Hedges' g of 0.4, primary or sex-stratified BY support, sex-stratified BH support, no group providing over 75% of the absolute weighted rank score, and an interpretable clinical mapping. Gaze and projected eye-area features are excluded because these are especially sensitive to image capture and are less directly linked to a clinical trait. The rule is a transparent post hoc prioritization, not a new statistical testing family.

Reference resampling draws a new FairFace sample for every repetition and recomputes all 8,040 p-values and global BH q-values. Patient leave-one-out recomputes all 120 syndrome features and recalculates the full 8,040-test BH family; all other syndromes' p-values remain fixed because they use no patient from the omitted syndrome. These are internal perturbations of post hoc selected results.

Run from the repository root with the private frozen inputs and existing environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B research/van_elteren_discovery_review/run.py
```

Detailed CSVs, the report, figures, and checksummed provenance go to the Git-ignored `local_review/van_elteren_discovery_review_20261206/`. Only `aggregate_results.json`, which contains no small-cell table, is committed. The private report documents limitations including shared GMDB/FairFace image-source confounding, broad recorded demographic categories, the common FairFace 3–9 age band, and normalized-metric denominator ambiguity.
