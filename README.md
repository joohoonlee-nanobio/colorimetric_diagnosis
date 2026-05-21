# ML-Assisted Cas12a Colorimetric Strip Analysis

Repository: `Malraria_Diagnosis_ML`

This Streamlit app analyzes colorimetric microtube-strip images from a Cas12a hydrogel/dye-release assay. It is a reproducible image-processing and feature-based ML workflow, not a CNN or deep-learning workflow.

## What This App Does

- Uploads strip images containing 8 microtubes.
- Preserves raw images and saves corrected images separately.
- Supports optional manual color/brightness correction from a reference or background ROI.
- Detects and crops tubes.
- Lets the user annotate Liquid ROI, Pellet ROI, and optional Background ROI.
- Saves tube annotations and ROI metadata.
- Extracts interpretable image features from user-defined ROIs.
- Calculates Target On/Off image scores using NTC and optional Strong Positive Control normalization.
- Plots score by concentration for calibration review.
- Trains feature-based ML models for Positive/Negative Target On/Off classification when enough data are available.
- Predicts Clinical Sample tubes as Positive, Negative, or Borderline.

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
2. Upload/Register a strip image.
3. Apply optional color/brightness correction.
4. Review tube crop boxes.
5. Draw Liquid ROI and Pellet ROI.
6. Annotate tubes.
7. Extract features.
8. Review Target On/Off scoring and score by concentration.
9. Train a Target On/Off feature-based ML model after enough strips are collected.
10. Predict Clinical Sample strips.
11. Export the project bundle.

## Moving To Another Computer

On the old computer:

1. Open the app.
2. Go to Settings / Project.
3. Click Export Project Bundle.
4. Save the zip file.

On the new computer:

1. Install Python and dependencies.
2. Launch the app.
3. Go to Settings / Project.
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

Use Settings / Project -> Export CSV Tables.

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

- Import the project zip through Settings / Project.
- Do not move only `app.db`; move the full project bundle.

Model file missing:

- Go to Settings / Project -> Model and verify model file paths.
- Re-export/import the full bundle if needed.

Database file missing:

- Confirm that `project_data/app.db` exists.
- Use Settings / Project -> Open Existing Project Database.

Browser does not open automatically:

- Open `http://localhost:8501` manually after starting Streamlit.

## Notes

- Raw images are preserved.
- Corrected images are saved separately.
- Clinical prediction should use the same preprocessing, ROI logic, scoring, and model feature columns as training.
- Concentration response is secondary for image analysis; the main image-based task is Target On/Off classification.
- LOD estimation can be performed separately using DPV data.
