# Frozen LR tube inference specification

The release reports one LR positive-class probability per eligible clinical tube.
It does not aggregate specimens, fit models, or calculate clinical performance.
Positive class is label 1; the probability column is selected from `classes_`.
The deployed pipeline has a fitted StandardScaler (centering and unit-variance
scaling) followed by LogisticRegression. Missing eligible secondary inputs use
saved training medians in the exact order below. New clinical labels are not used.

## Required measurements and controls

Assign a no-target control (NTC) and positive standard on each strip. The stored
positive-standard role is `Strong Positive Control`. Clinical tubes are `Clinical
Sample`; `Standard / Calibration` does not substitute for the positive-standard
role. Excluded/unreviewed controls cannot be used. Accepted review is necessary
but does not override missing measurement checks.

Every inferred tube needs nonempty tube-body, hydrogel, and valid-liquid regions,
finite liquid Lab means and liquid/hydrogel blue densities. Infinite LR inputs
are rejected. A structurally invalid clinical tube is exported with a blank
probability, `Invalid`, and a reason; other valid clinical tubes can complete.
Each assigned control must also have finite normalization components. Invalid
controls block their strip. A control pair with no contrast in any component is
rejected. These are technical eligibility checks, not validated clinical QC limits.
Advisory upper/lower-band geometry flags remain visible.

## Three different normalization operations

Optional image correction scales RGB channels toward the user-selected reference
RGB and clips image intensities; it is not LR preprocessing. Its current UI default
is (128, 128, 128), while the supplied Methods draft describes (255, 255, 255).
Use the study's acquisition settings explicitly. Tubes are resized to 256 by 512.
Pixel segmentation includes within-image relative color/spread features; it does
not learn new classifier parameters from a clinical cohort.

Within each strip, the mean of assigned NTC measurements centers each component:
`z_j = (x_j - mean_NTC_j) / (mean_positive_j - mean_NTC_j)` for a finite control
range whose absolute value exceeds 1e-12. Otherwise the existing per-component
fallback is `z_j = x_j - mean_NTC_j`. No contrast across all components blocks
inference. `normalization_fallback_features` identifies individual fallback
components; the legacy strip-level label alone does not guarantee all components
were scaled. Only assigned NTC roles define prospective inference anchors.

The seven liquid-only components are `valid_liquid_blue_density`, `liquid_B_ratio`,
`liquid_blue_area_fraction`, `liquid_deltaE_vs_NTC`, `liquid_blue_p50`,
`liquid_blue_p75`, and `liquid_blue_p90`. The ten hydrogel-referenced components
are `hydrogel_blue_density`, `release_retention_ratio`, `log_release_retention_ratio`,
`liquid_blue_fraction`, `area_matched_liquid_blue_density`,
`area_matched_liquid_hydrogel_blue_ratio`, `area_matched_liquid_B_ratio`,
`hydrogel_B_ratio`, `area_matched_liquid_minus_hydrogel_B_ratio`, and
`deltaE_area_matched_liquid_vs_hydrogel`. Their normalized values have suffix
`_mask_norm`. Each component family is averaged over its available components;
`combined_liquid_release_score` averages the two family scores.

Finally, the frozen LR scaler transforms its 41 ordered raw/normalized/composite
inputs. It is never refitted at inference. The separately retained training-time
composite specifications in the bundle are not a replacement for these live
same-strip anchors on the mask-based LR inference path.

## Feature definitions

Blue excess is `max(0, B - (R + G)/2)` in image digital units. Blue density is
its sum divided by region area. The blue-channel ratio is mean B divided by the
sum of mean R, G and B (missing if the sum is not positive). Blue-positive liquid
pixels exceed `max(8, median(blue_excess) + population_std(blue_excess))`; their
fraction divides by valid-liquid area. Liquid p50/p75/p90 are percentiles of
valid-liquid blue excess. `mask_valid_blue_area_fraction` duplicates the liquid
blue-positive fraction for historical feature compatibility.

`release_retention_ratio` is liquid blue density divided by hydrogel blue density
plus 1e-9. Its log variant is log10 of `(liquid_density + 1e-9)/(hydrogel_density +
1e-9)`. `liquid_blue_fraction` divides liquid integrated signal by liquid plus
hydrogel integrated signal plus 1e-9. Area-matched liquid uses up to the smaller
of valid-liquid and hydrogel pixel counts, selected spatially by the original
mask geometry. Its density, channel ratio, hydrogel density ratio (denominator
plus 1e-9), ratio difference, and Lab distance follow the same region definitions.

`liquid_deltaE_vs_NTC` is Euclidean distance between the liquid mean Lab vector
and the same-strip NTC mean vector. The area-matched distance compares that liquid
region with hydrogel. Both use OpenCV's uint8 Lab encoding, not CIEDE2000 or
conventional CIE Lab units. Incomplete vectors remain missing. The correction does
not change distances for complete vectors.

## Decision and specimen interpretation

The CSV `final_call` is a tube-level interpretation: Negative for p < 0.40,
Indeterminate for 0.40 <= p <= 0.60, Positive for p > 0.60. Invalid probabilities
are separate. Do not round before classification.

For the manuscript's clinical evaluation, users identify three independent
hydrogel reactions and separately calculate `(P1 + P2 + P3)/3`, then interpret
that specimen mean with the same bounds. No grouping, averaging, specimen
validation, or final specimen diagnosis is performed by this release. Historical
clinical handling of incomplete replicates and Indeterminate results must be
specified by the authors; this software cannot establish those methods.

## Ordered LR inputs

1. `area_matched_liquid_B_ratio`
2. `area_matched_liquid_B_ratio_mask_norm`
3. `area_matched_liquid_blue_density`
4. `area_matched_liquid_blue_density_mask_norm`
5. `area_matched_liquid_hydrogel_blue_ratio`
6. `area_matched_liquid_hydrogel_blue_ratio_mask_norm`
7. `area_matched_liquid_minus_hydrogel_B_ratio`
8. `area_matched_liquid_minus_hydrogel_B_ratio_mask_norm`
9. `combined_liquid_release_score`
10. `deltaE_area_matched_liquid_vs_hydrogel`
11. `deltaE_area_matched_liquid_vs_hydrogel_mask_norm`
12. `hydrogel_B_ratio`
13. `hydrogel_B_ratio_mask_norm`
14. `hydrogel_blue_density`
15. `hydrogel_blue_density_mask_norm`
16. `hydrogel_referenced_release_score`
17. `liquid_B_ratio`
18. `liquid_B_ratio_mask_norm`
19. `liquid_LAB_A_mean`
20. `liquid_LAB_B_mean`
21. `liquid_LAB_L_mean`
22. `liquid_blue_area_fraction`
23. `liquid_blue_area_fraction_mask_norm`
24. `liquid_blue_fraction`
25. `liquid_blue_fraction_mask_norm`
26. `liquid_blue_p50`
27. `liquid_blue_p50_mask_norm`
28. `liquid_blue_p75`
29. `liquid_blue_p75_mask_norm`
30. `liquid_blue_p90`
31. `liquid_blue_p90_mask_norm`
32. `liquid_deltaE_vs_NTC`
33. `liquid_deltaE_vs_NTC_mask_norm`
34. `liquid_only_composite_score`
35. `log_release_retention_ratio`
36. `log_release_retention_ratio_mask_norm`
37. `mask_valid_blue_area_fraction`
38. `release_retention_ratio`
39. `release_retention_ratio_mask_norm`
40. `valid_liquid_blue_density`
41. `valid_liquid_blue_density_mask_norm`

## Fitted model and development provenance

The released classifier has 41 inputs, C=1.0, solver=lbfgs, max_iter=2000,
class_weight=balanced, fit_intercept=True, tol=1e-4 and l1_ratio=0.0 (L2 behavior
in the verified scikit-learn environment). Its serialized penalty parameter is
`deprecated`, the scikit-learn 1.8 API sentinel; no parameter was changed.
The fitted StandardScaler has with_mean=True and with_std=True.

The retained final-run record describes 103 tubes, 13 strips, and five-fold
GroupKFold by strip_uid. Full-table median imputation preceded cross-validation;
the scaler/classifier pipeline was fitted within each training fold, then on the
full development table. The final 41-feature run did not perform top-k supervised
selection. Earlier 12-feature runs exist but are not the deployed artifact.
Full-table preparation and model-selection limitations are documented in
METHODS_AND_LIMITATIONS.md; this is not fully nested pipeline validation.

The verified loading environment is Python 3.12.14, OpenCV 4.13.0
(opencv-python distribution 4.13.0.92), and scikit-learn 1.8.0. These versions do
not establish the original historical training environment. Synthetic tests
confirm implementation behavior and fitted-state continuity, not clinical accuracy.
