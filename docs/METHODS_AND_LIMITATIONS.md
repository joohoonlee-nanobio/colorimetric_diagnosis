# Implementation notes for manuscript preparation

These notes describe the submitted code snapshot. They are not experimental
results or a replacement for the study's validation protocol.

## Image and mask measurements

- Public image arrays use RGB order. OpenCV I/O converts between RGB and BGR.
- Segmentation is a pixel random forest over color, normalized position, relative
  color, and gradient features. It is separate from the feature-based target
  classifier. Accepted or manually corrected masks supply training labels.
- The valid-liquid mask is the tube-body mask minus the dilated hydrogel mask.
  Central upper/lower bands and optional equal-area sampling define additional
  scoring regions. The hydrogel exclusion kernel size remains the original
  implementation's `hydrogel_dilation_px` value; it is not a radius parameter.
- Blue excess is `max(0, B - (R + G) / 2)`. Density divides its summed signal by
  the selected area. Release/retention features compare liquid with hydrogel.
- Fields containing `deltaE` currently use Euclidean distances in OpenCV's
  stored Lab representation. With the uint8 analysis images used here, the
  channels are not converted back to conventional CIE L*, a*, b* units before
  distance calculation. Do not describe those values as calibrated CIEDE2000
  or standard-unit Delta E measurements. This behavior was preserved.
- Mask-composite normalization operates within `strip_uid`. The public inference adapter uses only
  explicitly assigned no-target control (NTC) roles as negative anchors. The
  retained historical core also accepts target-label-zero rows for development. Strong-positive scaling falls
  back to centering separately for features with invalid or degenerate ranges.
  The strip-level normalization label may still say `NTC_to_StrongPositive`
  when an individual feature used that fallback.

## Classifier training and validation order

`src/training.py::train_feature_models` retains the following order:

1. Select binary-labeled, non-excluded, non-clinical rows.
2. Fit composite anchors on the entire selected table.
3. Optionally rank features using logistic coefficients fitted on that table.
4. Compute feature medians on that table and fill missing values.
5. Obtain grouped held-out classifier probabilities using up to five GroupKFold
   splits; refit each final estimator on all selected rows.
6. Select the model by validation ROC AUC unless logistic regression is forced,
   then export the fitted models, medians, feature order, and decision settings.

The grouped estimator split keeps the selected group together. However, full-table
imputation, optional supervised feature ranking, and fitted composite anchors
precede those folds. Consequently, these results are **not fully nested validation
of the entire preprocessing/selection pipeline**. Their evaluation can be
optimistic when those fitted operations use information from held-out rows.
Model selection uses the same validation results rather than an independent
final test set. The cleanup did not silently change this scientific behavior.

Score-threshold baselines refit their cutoff within each training fold when
multiple groups exist. Any score components prepared before that fold retain
their earlier anchors. Without multiple groups the reported cutoff metrics use
the training table. The original no-valid-prediction fallback in
`_classification_metrics_from_predictions` evaluates available ranking scores at
the supplied cutoff; this also remains unchanged.

Automatic feature discovery excludes the listed metadata and geometry/QC fields.
Explicit `preferred_columns` passed through the Python API are honored if they
contain numeric values; the exclusion list is not re-applied in that branch.
Retain the actual selected feature list when documenting a model.

## Interpretation and reproducibility

- Segmentation uses pixel-level out-of-bag scoring. Pixels from the same image
  can occur across in-bag and out-of-bag samples; this is not image-level external
  segmentation validation.
- Threshold prediction modes encode decisions as 0/1 in the shared probability
  output column. These values are not estimated calibrated probabilities.
- The saved feature medians and column order are reused at prediction time.
  Missing model inputs can therefore be imputed rather than causing an error.
- Synthetic refactor tests establish software behavior only. No new assay
  performance, clinical performance, or detection-limit estimate was produced.
- The model-only release includes fitted estimators, required feature lists,
  normalization anchors, medians, and thresholds. Real image sets, reviewed masks,
  cohort/group assignments, and sample-level outcomes are excluded. Those
  private study data remain necessary to reproduce the empirical results.


## Inference control assignment

The submission UI requires explicit same-strip NTC and strong positive-control
roles before analysis. Its normalization adapter masks test-sample target labels
before invoking the historical core, preventing the core's target_label=0 fallback
from treating known-negative test samples as extra NTCs. The original labels are
restored in the output. Batch processing groups by strip_uid; a control in one
strip cannot normalize another strip. Core training/validation code is unchanged.

Per-feature zero or unavailable control contrast still falls back to an NTC delta.
The presence of two assigned control roles therefore does not establish usable
contrast for every feature, nor guarantee diagnostic accuracy. Results retain QC
flags and include the count of median-imputed inputs used by the classifier.

## Public release endpoint and validity corrections (2026-10-19)

The release reports tube-level LR positive-class probabilities, not automatic
specimen diagnoses. Triplicate specimen means are calculated separately by users.
Negative uses p < 0.40, Indeterminate includes 0.40 and 0.60, and Positive uses
p > 0.60. Missing or non-finite probabilities are Invalid, never Indeterminate.

Required empty regions or unavailable primary measurements prevent inference.
Required controls must have finite normalization components and cannot have zero
contrast in every component. Existing individual zero-contrast centering remains
unchanged and is explicitly reported. Missing Lab vectors now remain missing
instead of becoming zero distance. The fitted model and complete-vector feature
calculations are unchanged. Current prediction records and exports are invalidated
with their inputs. See LR_INFERENCE_SPECIFICATION.md for the exact 41-input schema.
