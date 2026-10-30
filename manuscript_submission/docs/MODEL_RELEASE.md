# Model-only manuscript release

## Current historical LR restoration 2026-10-29

The release now uses the original frozen 41-input Model A with 17 same-strip
NTC-centered component counterparts and three historical mean composites.
The fitted scaler, classifier, medians, feature order and interpretation bounds
are unchanged. Positive controls are optional QC references and never scale LR
inputs or trigger unvalidated rejection criteria. Required NTCs and unknowns
still require usable images, reviewed primary masks and valid measurements.
Cached classifications and cached normalized columns are not inference inputs.

The corrected shared API reproduced 225 historical reaction probabilities and
75 specimen means within 8.88e-16, with exact feature and scaler reconstruction
and complete classification agreement. This is retrospective reproduction, not
independent validation. Clinical results informed model selection and 72 clinical
reactions overlapped segmentation training. Complete raw-image verification is
limited by missing historical corrected images and incomplete settings linkage.

The dated entries below document earlier release states. Their descriptions of
mandatory positive controls and positive-control normalization are superseded
by this restoration. See LR_INFERENCE_SPECIFICATION.md for current behavior.

Launcher update (2026-09-09): `app.py` now selects a Python environment containing
the application dependencies instead of assuming the Windows `.py` association
already has Streamlit installed. Windows setup/run batch files are included.
The Windows-associated Python was used to verify interpreter selection and to
start a server on a temporary port; its Streamlit health endpoint returned `ok`.
The first-run email prompt is explicitly disabled with `server.showEmailPrompt`,
including normal browser-opening launches. Usage statistics remain disabled.

Prepared on 2026-09-08 from the currently active development models. The original
source and model files were read without modification. No model was refitted.

## Included fitted estimators

| Component | Original active identifier | Inputs | Compressed size |
| --- | --- | --- | --- |
| Diagnostic classifier | `model_20260831_100536` | 41 ordered mask-based features | 4,694 bytes |
| Tube crop regressor | `crop_rf_20260528_145241` | 3 geometry features plus learned aggregate edge template | 3.50 MB |
| Pixel segmentation forest | `pixel_rf_segmentation_20260529_130423` | 11 pixel features | 1,278.83 MB |

The diagnostic model is the active **logistic-regression-only** bundle registered
in the source database. Its fitted `StandardScaler`, logistic coefficients,
feature medians/order, control-normalization specifications, score thresholds,
and probability bounds (0.4 and 0.6) are retained inside the bundle.

The crop regressor retains its fitted trees, geometry parameters, and learned
aggregate edge template. The template is part of inference; individual source
crop images are not included. Segmentation retains the fitted tree structures,
thresholds, leaf statistics, class mapping, feature names, and 256 × 512 analysis
image dimensions.

## Excluded material

- Raw/corrected images, tube crops, masks, overlays, and annotation datasets.
- Original SQLite/CSV/Excel experiment records and sample/group identifiers.
- Per-sample predictions, original training reports/logs, and historical models.
- `per_image_pixel_counts` from segmentation metadata and the forest's
  `oob_decision_function_` array of per-training-pixel predictions.
- Original machine paths and unnecessary report/feature-selection file pointers.

Public metadata is rebuilt from an allowlist. Model serialization uses lossless
joblib zlib compression; fitted parameters are not quantized, pruned, or retrained.
The segmentation artifact decreased from approximately 4,892.57 MB to 1,278.83 MB.
Its in-memory tree representation remains large.
Aggregate training counts and model dates are retained as model provenance. Individual sample identifiers and per-image training counts are not.

## Verification

- Exported predictions exactly matched the source estimators on 64 synthetic
  diagnostic rows, 24 synthetic crop-geometry rows, and 256 synthetic pixel rows.
- Comparison uses one prediction thread to fix random-forest summation order.
  Normal parallel inference can differ at floating-point roundoff level.
- Original and exported artifact SHA-256 digests are recorded in
  `pretrained_models/manifest.json`. Original model hashes were unchanged after
  export. Exported hashes differ because metadata was sanitized and serialization
  was compressed.
- The reference inputs and outputs in `synthetic_reference.npz` are generated
  synthetic values, not study samples. They establish serialization/inference
  continuity, not assay performance or external validation.
- The public verification command checks hashes, metadata, absent per-row OOB
  outputs, and predictions without calling `fit`.
- Installation tests check an empty sample/result database, correct mask-based
  model registration, preservation of existing models, checksum rejection, path
  containment, and portable crop-model paths.
- Historical pre-consolidation verification: all ten then-existing workflow screens opened successfully with the released models installed.
  The working database contained one active mask-based model record and zero
  source sample, training-run, mask, feature, score, or prediction rows.
- An additional eight-tube synthetic-image integration check completed pretrained
  cropping, segmentation, saved-mask creation, feature extraction, same-strip
  normalization, and final diagnostic prediction. All 41 required feature columns
  were produced; all eight final probabilities were finite. Calls to estimator
  `fit` were explicitly blocked during the check.
- The synthetic geometry produced QC flags for small upper/area-balanced scoring
  regions and lower-region hydrogel overlap. These remained visible; this test
  verifies execution and interface continuity, not the segmentation quality of
  real assay images or the study's diagnostic accuracy.

The loading/verification environment is scikit-learn 1.8.0, joblib 1.5.3,
NumPy 2.4.6, SciPy 1.17.1, and pandas 3.0.3 on Python 3.12.14/Windows.
These are the verified loading versions; the original artifacts do not supply
a complete historical training environment lock.

## Public artifact and local working data

Use `dist/manuscript_submission_models.zip` and its `.sha256` sidecar for the
manuscript upload. `tools/build_release.py` includes only explicitly selected
code, documentation, tests, and manifest-listed model artifacts. It never adds
the original checkout or local `project_data/`, even after private analysis.

At first launch, released models are copied into a fresh local project, and the
diagnostic model is registered as active. No source database, study samples,
training history, or prediction records are imported. Existing local model
projects are preserved. Users can supply their own images and use the standard
Image Preparation → Segmentation → Quantitative Analysis workflow without retraining.

This folder preparation does not upload to any external repository. Repository
destination, access settings, license, manuscript DOI, and any formal data-access
statement remain publication decisions; no license or clinical-performance claim
has been invented by this packaging step.


## Consolidated analysis interface (2026-09-09)

The application now has three stages. Image registration, reference correction,
crop review, and assay-role assignment share one preparation page. Segmentation
and mask verification share a second page. A single result-calculation action
performs feature extraction and control normalization; pretrained logistic
regression results and CSV export appear on the same analysis page.

Training, model-management, snapshot, database/server administration, legacy ROI,
and repeated prediction-preparation screens have been removed. Mask geometry
retains the previous defaults, all 41 classifier feature columns are retained,
and the original saved probability bounds are used. Models were not retrained.
Changes to control assignments or masks invalidate all scores for the strip;
changes to image crops also require fresh segmentation. Unreviewed primary masks
and excluded tubes cannot silently enter the result calculation.

Synthetic UI checks exercised all three empty/nonempty stages, eight-tube score
calculation, six test-sample predictions, CSV persistence, review decisions,
exclusion, and crop-change invalidation. The resulting classifier output matched
the existing `src.prediction.predict_with_model` implementation exactly.
The real pretrained segmentation button also processed a synthetic tube with
estimator fitting prohibited. These checks verify application behavior, not
diagnostic accuracy on new samples.


## Batch processing and explicit controls (2026-09-09)

All three stages now support a shared multi-strip selection. Multiple images can
be registered and automatically cropped together; segmentation loads the forest
once per batch and reports per-strip outcomes. Ready strips can be analyzed in
one action and exported in a combined CSV, with separate per-strip files retained.

The analysis page exposes NTC and positive-control assignments per strip, control
replicates, and a shared-position assignment action for identical assay layouts.
Both control types must be present, reviewed, and non-excluded before that strip
can be analyzed. Missing controls block that strip instead of silently invoking
the classifier with imputed normalized features. Only explicit NTC roles define
the inference baseline; test-sample target labels are not used as controls.
The core per-feature normalization formula, zero-contrast fallback, estimator,
feature order, saved imputation values, and probability bounds remain unchanged.

Two synthetic eight-tube strips produced the same measurements and probabilities
when processed together or separately (CSV comparison tolerance 1e-12). Tests
covered 16 measured tubes and 12 test-sample predictions, missing-control blocking,
overlap/cross-strip/empty assignment rejection, per-strip invalidation, and
control reassignment effects. The released crop model prepared two uploaded
synthetic images, and the released segmentation forest processed tubes from two
strips with a single model load. Estimator fitting was prohibited during those
model-action checks. These results verify software behavior, not clinical accuracy.

## Tube-level release correction (2026-10-19)

The finalized diagnostic release exposes only frozen LR tube probabilities.
Diagnostic RF/SVM deployment and automated triplicate aggregation are out of scope.
The classification boundaries include both 0.40 and 0.60 in Indeterminate.
Required measurement/control validation and persisted-result invalidation have
been added; missing Lab vectors retain missingness. Fitted artifacts are unchanged.
The release includes focused inference and adverse-input tests. Synthetic checks
verify software behavior, not clinical accuracy.
