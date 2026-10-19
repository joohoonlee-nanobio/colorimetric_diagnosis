"""Exercise released models from a synthetic strip image through final prediction.

No study image or experiment table is read. All generated crops, masks, and
overlays live in a temporary directory and are removed when the check finishes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from src.crop_model import predict_crop_boxes
from src.crop_tubes import crop_all_tubes
from src.mask_model import predict_masks_for_row
from src.mask_scoring import apply_mask_composite_scores
from src.prediction import predict_with_model
from src.inference_validation import measurement_issues, validate_control_measurements


def main():
    """Run crop, segmentation, features, control normalization, and inference without fitting."""
    release = ROOT / 'pretrained_models'
    manifest = json.loads((release / 'manifest.json').read_text(encoding='utf-8'))
    models = manifest['models']
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory)
        image = Image.new('RGB', (1280, 256), (235, 235, 235))
        draw = ImageDraw.Draw(image)
        for position in range(8):
            center = 80 + position * 160
            draw.polygon([(center - 45, 30), (center + 45, 30), (center + 34, 180),
                          (center, 226), (center - 34, 180)], fill=(180 - position * 7, 190 - position * 5, 220), outline=(110, 110, 130))
            draw.ellipse((center - 20, 176, center + 20, 208), fill=(40, 55, 150))
        path = project / 'synthetic_strip.png'
        image.save(path)
        forbid = AssertionError('This integration check must not call fit')
        with patch.object(RandomForestRegressor, 'fit', side_effect=forbid), \
             patch.object(RandomForestClassifier, 'fit', side_effect=forbid), \
             patch.object(LogisticRegression, 'fit', side_effect=forbid):
            boxes = predict_crop_boxes(path, release / models['cropping']['path'], rectangle_size_px=(90, 205))
            assert len(boxes) == 8
            crops = crop_all_tubes(path, pd.DataFrame(boxes), project / 'crops', 'synthetic', 'set', 'strip', strip_uid='synthetic_strip')
            assert len(crops) == 8 and all(Path(value).is_file() for value in crops.crop_image_path)
            print('PASS pretrained cropping: 8 saved synthetic tube crops.', flush=True)
            segmentation = joblib.load(release / models['segmentation']['path'])
            features = []
            for position, (_, crop) in enumerate(crops.iterrows()):
                sample_id = f'synthetic_tube_{position + 1}'
                output = predict_masks_for_row({'sample_id': sample_id, 'crop_image_path': crop['crop_image_path']}, project, model_bundle=segmentation)
                assert Path(output['tube_body_path']).is_file()
                assert Path(output['hydrogel_path']).is_file()
                features.append({
                    **output['features'], 'sample_id': sample_id, 'strip_uid': 'synthetic_strip',
                    'role': 'NTC' if position == 0 else ('Strong Positive Control' if position == 1 else 'Clinical Sample'),
                    'target_label': 0 if position == 0 else (1 if position == 1 else np.nan),
                })
                print(f'PASS segmentation and feature extraction: synthetic tube {position + 1}.', flush=True)
            scores = apply_mask_composite_scores(pd.DataFrame(features))
            diagnostic = joblib.load(release / models['diagnostic']['path'])
            issues = measurement_issues(scores, diagnostic['feature_columns'])
            validate_control_measurements(scores, issues)
            assert issues.eq('').all(), issues
            results = predict_with_model(scores[scores.role.eq('Clinical Sample')], diagnostic)
            assert len(results) == 6
            assert np.isfinite(results.positive_probability).all()
            assert results.final_call.isin(['Negative', 'Indeterminate', 'Positive']).all()
            expected_columns = diagnostic['feature_columns']
            missing = [name for name in expected_columns if name not in scores]
            print('PASS final inference: valid controls and 6 finite clinical-tube probabilities; no specimen aggregation.', flush=True)
            print(json.dumps({'pipeline_completed': True, 'training_performed': False,
                              'source_assay_data_read': False, 'diagnostic_features': len(expected_columns),
                              'missing_columns_imputed': missing,
                              'synthetic_qc_flags': sorted({row['mask_qc_flags'] for row in features})}, indent=2), flush=True)


if __name__ == '__main__':
    main()
