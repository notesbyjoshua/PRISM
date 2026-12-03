# PRISM synthetic measurement schematics

The three panels illustrate where the FaceKit measurements are taken. The finding labels follow the direction in the frozen November 15, 2026 PRISM primary analysis. Recorded demographic groups identify the analyzed cohorts. Each panel uses a neutral frontal template, with small illustrative chin contour changes in A and B and shaded brow outlines in C. Coordinates are schematic and were not calibrated to patient or reference measurements. The drawings provide no clinical validation or depiction of a representative case.

## Provenance and use

The locally audited PDIDB release (revision `d0907a56525dc3b25712d360f9ce3031150eb535`) contains synthetic images. Its [taxonomy crosswalk](../../revision_results/rebuild_120_20261028/local_only/run_20261028/PDIDB/taxonomy_crosswalk.csv) lists Kabuki syndrome (161 images), with no Coffin–Siris or Down syndrome entries. The [aggregate metadata audit](../../publication/synthetic_consistency/metadata_audit.csv) records missing demographic category for all 161 Kabuki images. The live [PDIDB browser](http://pdidb-dev.wglab.org/) and [dataset page](https://huggingface.co/datasets/GestaltGANwglabshare/PDIDB) were inaccessible to the web check. Permission to reuse individual images from the audited release could not be verified.

[FaceKit documents a StyleGAN3 pipeline](../../FaceKit/docs/SYNTHETIC.md), but no usable, authorized checkpoint for these cohort combinations was located. All panels use original deterministic Matplotlib paths and hand-specified schematic coordinates from the accompanying AI-assisted code. No patient photograph, generated patient likeness, dataset image, or private landmark coordinates were used as a source. The assets are intended for anatomical illustration. They incorporate no third-party image assets.

## FaceKit geometry

Verified against the [FaceKit extractor](../../FaceKit/src/facekit/core/geometric/extractor.py) at commit `5764bdd4af9360b55a046a16579fb5a890a8182f` (constants near lines 60–119, width at line 514, eyebrows at lines 554–556, chin at lines 858–859). The shared denominator *W* is the aligned 2D Euclidean distance between right and left zygomatic landmarks `R_ZYGO` (234) and `L_ZYGO` (454).

| Panel | Feature | Numerator geometry | Denominator |
|---|---|---|---|
| A · Coffin–Siris, European | `chin_height` | Absolute vertical coordinate difference between the mentolabial crease below the lower lip (`MENTOLABIAL`, 18) and the bottom point of the chin (`MENTON`, 152). | *W* |
| B · Kabuki, Asian | `chin_width` | Aligned 2D Euclidean distance between the lateral chin points `R_CHIN` (176) and `L_CHIN` (400). The schematic places them at the same height, so the horizontal bracket shows that distance. | *W* |
| C · Down syndrome, African | `eb_thickness_mean` | Mean area of two polygons. Right brow upper/lower: 70, 63, 105, 66, 107 / 46, 53, 52, 65, 55. Left brow upper/lower: 300, 293, 334, 296, 336 / 276, 283, 282, 295, 285. Each polygon uses FaceKit's centroid-angle ordering and shoelace area. | *W*² |

The dashed line in C marks *W*. A larger normalized area can result from a larger brow polygon, smaller cheekbone width, or both. The ratio alone does not establish larger absolute eyebrow area, hair thickness, or hair density.

## Venue check and suggested caption

The [2026–2027 JSHS Core Rules, section IX](https://www.jshs.org/wp-content/uploads/2026/08/JSHS-Core-Rules-of-Competition-2026-27.pdf) permit AI-generated graphics when disclosed, clearly identified, and presented without misrepresenting research findings. If submitting to JSHS, include the figure's AI-assisted code and illustration workflow in the AI Use Statement. The figure is supplied as a standalone asset.

Suggested caption: **Synthetic schematics of three normalized FaceKit measurements.** (A) Vertical chin height from the mentolabial crease to the menton for the Coffin–Siris association in the recorded European group. (B) Distance between lateral chin landmarks for the Kabuki association in the recorded Asian group. (C) Mean eyebrow polygon area divided by squared cheekbone width for the Down syndrome association in the recorded African group. Shading marks the two eyebrow polygons and the dashed line marks cheekbone width. These AI-assisted anatomical schematics illustrate measurement geometry and provide no clinical validation.

## Reproduce

From the PRISM root, run:

```sh
.venv/bin/python figures/synthetic_feature_examples/draw.py
```

The script uses NumPy and Matplotlib and reads no study data or images. It exports three 2.5 × 3.18 in panels and a horizontal 7.5 × 3.18 in combined figure at 300 DPI. The combined PDF is vector.
