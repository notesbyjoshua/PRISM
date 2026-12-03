# Supplementary European finite-pool subset sensitivity

Run from PRISM root with the restored pinned environment:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python research/european_reference_subsampling/run.py
.venv/bin/python research/european_reference_subsampling/run.py --resume
.venv/bin/python -m pytest research/european_reference_subsampling/test_subsampling.py -q
```

The verified November 15 baseline, all cases, original non-European references and 9,600-test global BH family remain fixed. One European subset is shared across all European cells per draw. Sizes 300/450/550 each receive 1,000 draws with independent SeedSequence([2026112001,size,repetition]) streams. Full n=647 reproduces the original baseline and is never plotted as a resampled condition. The existing verified diagnostic Bank supplies reusable rank/tie/moment calculations, tested against direct comparisons.

Outputs stay under guarded, ignored local_review/european_reference_subsampling_20261120. Plans and numerical code/source hashes freeze before outcomes. Checksummed contiguous 25-draw chunks permit explicit resume with matching plan. Original non-European p-values are explicitly reset to the baseline before each global BH calculation. Independent Statsmodels BH checks cover every draw; direct checks cover every European cell in repetitions 0/1/999 per size, with selected individual features checked against SciPy exact/asymptotic tests. Source and protected-original hashes must remain unchanged.

These are smaller subsets of the same finite 647-photo pool, combining size/power and composition sensitivity. They are distinct from the existing with-replacement European bootstrap and African/Asian draws from larger pools. No original stability figure, manuscript, selector or inference result is replaced; no combined revised stability metric is calculated. Association-level and clinical-example outputs remain private. No commit or push is performed.
