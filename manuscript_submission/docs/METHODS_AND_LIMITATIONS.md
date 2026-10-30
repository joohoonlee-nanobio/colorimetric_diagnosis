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
- The frozen historical LR uses same-strip NTC centering for all 17 normalized
  component counterparts and three historical mean composites. Positive controls
  are optional QC references and do not scale classifier inputs. Only explicit
  NTC roles define prospective anchors; diagnostic labels are not used.
- The shared historical inference entry point regenerates these components on
  every classification. Missing NTCs or required raw columns are errors;
  invalid unknown-tube primary measurements produce Invalid results.

## Classifier training and validation order

The historical development routine `src/training.py::train_feature_models`
(at the repository root, outside this inference-only package) used the following order:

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

The submission UI requires explicit same-strip NTC roles before analysis.
Synthetic positive controls are optional analytical references and do not scale
LR inputs. Its normalization adapter masks test-sample target labels
before invoking the historical core, preventing the core's target_label=0 fallback
from treating known-negative test samples as extra NTCs. The original labels are
restored in the output. Batch processing groups by strip_uid; a control in one
strip cannot normalize another strip. Historical development code is separate
from the inference package.

All 17 normalized counterparts use NTC subtraction without a PC denominator or
PC-based rejection threshold. Results retain advisory QC
flags and include the count of median-imputed inputs used by the classifier.

## Public release endpoint and validity corrections (2026-10-19)

The release reports tube-level LR positive-class probabilities, not automatic
specimen diagnoses. Triplicate specimen means are calculated separately by users.
Negative uses p < 0.40, Indeterminate includes 0.40 and 0.60, and Positive uses
p > 0.60. Missing or non-finite probabilities are Invalid, never Indeterminate.

Required empty regions or unavailable primary measurements prevent inference.
Required NTCs must have finite normalization components. Positive-control
contrast is not an eligibility criterion. Missing Lab vectors remain missing
instead of becoming zero distance. The fitted model and complete-vector feature
calculations are unchanged. Current prediction records and exports are invalidated
with their inputs. See LR_INFERENCE_SPECIFICATION.md for the exact 41-input schema.

## Restored historical model and clinical interpretation

The deployed final run used 41 inputs without top-k ranking and contained no
missing final feature values. The development set comprises 13 NTC, 13 synthetic
positive-control and 77 other target-positive reactions. The historical general
training utilities described above are excluded from the inference package. The
three mask composites are within-strip component means, not the separate
class-fitted composite utilities retained in training code.

Model A was restored without retraining. All 225 clinical reaction probabilities
were reproduced within 8.88e-16, and all 75 specimen classes agreed. This tests
implementation reproducibility. Clinical results informed model selection;
segmentation training also overlaps 72 clinical reactions. Therefore neither
this reproduction nor the existing clinical performance is independent validation.
Historical control concentrations and the timing of threshold selection remain
unverified. Two corrected strip images are unavailable, although retained crops
and masks support exact feature reconstruction. No PC-based rejection rule was
introduced. See LR_INFERENCE_SPECIFICATION.md for stage-specific results.
