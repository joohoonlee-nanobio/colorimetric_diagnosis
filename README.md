# ML-Assisted Cas12a Colorimetric Strip Analysis

Repository: `colorimetric_diagnosis`

## Frozen LR inference release 2026.10.30

The public inference application is in [manuscript_submission](manuscript_submission/README.md).
Launch that application to use the original frozen 41-feature LR model with
historical same-strip NTC centering. The 17 centered components and three
historical composites are recomputed for each inference; positive controls are
optional analytical references and do not scale LR inputs. The fitted scaler,
coefficients, feature order and 0.40/0.60 interpretation bounds are unchanged.
All 225 historical reaction predictions and all 75 specimen classifications were
reproduced to floating-point precision. This is retrospective reproducibility,
not independent clinical validation. No clinical records or study images are
included. The segmentation artifact uses Git LFS; run `git lfs install` before
cloning and `git lfs pull` after cloning.

The root application and development workflow described below are separate from
this frozen inference package. Model development is not part of the public
inference workflow.

This Streamlit app analyzes colorimetric microtube-strip images from a Cas12a hydrogel/dye-release assay. The main workflow is now mask-based tube/hydrogel/liquid segmentation followed by interpretable feature extraction and feature-based ML. It is not a CNN diagnostic classifier.

## What This App Does

- Uploads strip images containing 8 microtubes.
- Preserves raw images and saves corrected images separately.
- Supports optional manual color/brightness correction from a reference or background ROI.
- Detects/crops tubes, including an optional ML-assisted rectangular crop box model trained from reviewed crop boxes.
- Supports mask-based tube-body, hydrogel, and valid-liquid segmentation.
- Lets the user review, accept, exclude, or manually correct predicted masks.
- Saves corrected masks as reusable annotation labels for the segmentation model.
- Extracts interpretable mask-based liquid-only and hydrogel-referenced color features.
- Calculates Target On/Off image scores using same-strip NTC and optional Strong Positive Control normalization.
- Plots score by concentration for calibration review.
- Trains feature-based ML models for Positive/Negative Target On/Off classification when enough data are available.
- Predicts Clinical Sample tubes as Positive, Negative, or Borderline using the active mask-based model by default.
- Keeps the older rectangular Liquid/Pellet ROI workflow as a legacy baseline for comparison.

## Installation

### Windows

Install Python 3.10 or 3.11.

Open PowerShell or Command Prompt in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Mac/Linux

Install Python 3.10 or 3.11.

Open a terminal in the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How To Run

Option A, launcher:

```bash
python app.py
```

This opens a small desktop launcher with Start App, Stop App, Open Browser, Show App Status, and Exit Launcher.

Option B, Streamlit directly:

```bash
streamlit run streamlit_app.py
```

Windows helper:

```bat
run_app.bat
```

Mac/Linux helper:

```bash
sh run_app.sh
```

## Required Python Packages

The main packages are listed in `requirements.txt`:

- streamlit
- streamlit-drawable-canvas
- opencv-python
- numpy
- pandas
- scikit-learn
- matplotlib
- plotly
- pillow
- joblib
- scipy
- openpyxl

## Portable Project Structure

The app stores portable project data in `project_data/` by default:

```text
project_data/
  app.db
  assets/
    raw_images/
    corrected_images/
    cropped_tubes/
    analysis_crops/
    masks/
    mask_overlays/
    roi_qc/
  models/
  outputs/
    metadata/
    image_features/
    image_scores/
    plots/
    reports/
  config/
```

Large files such as images, overlays, plots, reports, and model files stay on disk. The SQLite database stores metadata, relative file paths, ROI coordinates, image features, image scores, training run records, model registry records, and clinical prediction records.

Do not manually edit `app.db`. Use the app UI.

## Typical Workflow

1. Create or open a project.
2. Upload image-set or strip images.
3. Use Crop to apply optional color correction and save fixed-size tube crops. If needed, train/apply the ML-assisted crop box model and choose the rectangle size manually.
4. Use Masking for ML-based tube, hydrogel, and liquid detection.
5. Use Review to accept, correct, or exclude masks.
6. Annotate tubes.
7. Use Score to compute mask-based features and plots.
8. Use Models to train a Target On/Off feature-based ML model after enough strips are collected.
9. Use Predict for Clinical Sample strips with the active mask-based model.
10. Export the project bundle from Settings.

## Legacy ROI

The old rectangular Liquid ROI and Pellet ROI workflow is still available under Settings -> Legacy. It is kept for backward compatibility and method comparison, but the default scientific pipeline is the mask-based workflow.

## Moving To Another Computer

On the old computer:

1. Open the app.
2. Go to Settings.
3. Click Export Project Bundle.
4. Save the zip file.

On the new computer:

1. Install Python and dependencies.
2. Launch the app.
3. Go to Settings.
4. Import Project Bundle.
5. Select the zip file and import it into a project folder.
6. Open the imported project and continue feature extraction, scoring, training, or prediction.

The database stores relative paths so the project can move between computers.

## CSV Exports

SQLite is the main project storage. CSV files are optional exports for review or reporting:

- `manifest.csv`
- `image_features.csv`
- `image_scores.csv`
- `prediction_results.csv`

Use Settings -> Export CSV Tables.

## Troubleshooting

`streamlit` command not found:

- Activate the virtual environment first.
- Or run `python -m streamlit run streamlit_app.py`.

Python version issue:

- Use Python 3.10 or 3.11.
- Recreate the virtual environment after changing Python versions.

Missing packages:

- Run `pip install -r requirements.txt` inside the activated environment.

OpenCV install issue:

- Upgrade pip with `python -m pip install --upgrade pip`.
- Reinstall with `pip install opencv-python`.

File path issue after moving computers:

- Import the project zip through Settings.
- Do not move only `app.db`; move the full project bundle.

Model file missing:

- Go to Settings -> Models and verify model file paths.
- Re-export/import the full bundle if needed.

Database file missing:

- Confirm that `project_data/app.db` exists.
- Use Settings -> Open Existing Project Database.

Browser does not open automatically:

- Open `http://localhost:8501` manually after starting Streamlit.

## Notes

- Raw images are preserved.
- Corrected images are saved separately.
- Clinical prediction should use the same preprocessing, mask logic, scoring, and model feature columns as training.
- Hydrogel geometry such as size, position, compactness, and shape is treated as QC/context, not as a diagnostic classifier input.
- The hydrogel mask is used to exclude hydrogel pixels from liquid scoring and can serve as an internal color reference.
- Concentration response is secondary for image analysis; the main image-based task is Target On/Off classification.
- LOD estimation can be performed separately using DPV data.
