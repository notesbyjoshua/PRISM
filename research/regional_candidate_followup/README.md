# PRISM regional candidate follow-up

This exploratory analysis checks six highlighted syndrome–feature associations from the anatomical region, JSHS and van Elteren discovery reviews. It reuses the locked November 15 cohort and December 13 region definitions. The program checks prior file hashes, reproduces both designs and both original regional statistics across the entire baseline, and checks the unchanged stratum coverage.

## Removal rules

The fixed geometry plan is in [plan.py](plan.py). It was written from the exact feature definitions and the pinned FaceKit extractor before any reduced permutation results were examined. It removes the highlighted feature alone, then removes its entire related set within the same region.

- Coffin–Siris and Mabry chin height each share menton with chin pointedness. Kabuki chin width shares both lateral chin anchors with chin pointedness.
- Down eyebrow area uses both brow polygons. The entire eyebrow region uses those anchors or derived measures, so the set-out test has zero remaining features.
- Mabry nasal base width shares alar anchors with alar height, flare, columella offset and nasal area features.
- Kabuki right fissure length is tested with a bilateral canthal removal set that includes shared contour landmarks and downstream gaze, shape and width measures. Height and iris-to-lid features with separate anchors remain.

Features with merely a common scale denominator remain unless one of these rules also applies. The contributing features, their squared Z shares and their within-stratum, within-cohort Spearman correlations are in the ignored study output.

## Permutation and correction

The exact tied ranks, fixed counts and uniform label sampling come from the original analysis. The paired full and reduced statistics use the same labels. The first 100,000 draws reproduce the locked regional tail counts. The follow-up uses a fixed one million draws with plus-one p-values when exact enumeration exceeds the original feasibility limit. Pointwise 95% permutation tail intervals and adjusted endpoint envelopes flag uncertain decisions. Flagged syndrome/design jobs can receive three million independent diagnostic draws. The fixed results define the reported inference.

Each reduced variant and design has a planned six-test BH/BY family. Each also has a 469-test sensitivity family formed by substituting six reduced p-values into the original family and adjusting all 469 again. The paired full rerun has its own raw result and correction fields for reference. For a direct comparison with the original paper result, the report and figure use the locked full-region q. Unsupported tests contribute p = 1. All follow-up targets were selected from prior results.

## Normalization

The audited private exports lack aligned coordinates and separate numerator and denominator measurements. The code checks the exact formulas and evaluates two algebraic scale changes using the saved midface and mouth widths, both originally divided by bizygomatic width. Dividing by either width ratio, squared for eyebrow area, gives the alternative normalized feature on an identical subset. The associated raw p-values and rank deltas come from the existing stratified van Elteren implementation. Original and alternative ratios occupy their own 18-test BH/BY family per design. Relative scale distributions are descriptive. Absolute component isolation would require approved, pinned reprocessing of the exact selected GMDB and FairFace photos with an aligned-component export.

## Run and verify

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B research/regional_candidate_followup/run.py
.venv/bin/python -B research/regional_candidate_followup/verify.py --results local_review/regional_candidate_followup_20261214
```

The detailed tables, paired figure, contribution figure, and report are saved under the ignored output directory. The repository aggregate contains study-level counts. Image source remains confounded with case status, and the recorded-sex design shares FairFace's broad 3–9 age bin. Retention after feature omission can reflect correlated measurements or common normalization. Clinical and anatomical interpretation requires independent validation.
