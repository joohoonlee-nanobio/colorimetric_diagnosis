"""Scientific inference regressions using synthetic measurements and the frozen LR."""

from pathlib import Path
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd

from src.mask_analysis import derive_scoring_masks, compute_mask_features
from src.mask_scoring import _delta_e_to_anchor
from src.prediction import final_call, predict_with_model
from ui.controls import normalize_with_assigned_controls
from ui.quantification import classify_samples


def synthetic_measurements():
    """Create two controls and two clinical tubes with measurable compartment masks."""
    rows = []
    tube = np.zeros((512, 256), bool)
    tube[5:-5, 5:-5] = True
    gel = np.zeros_like(tube)
    gel[350:410, 90:160] = True
    masks, flags = derive_scoring_masks(tube, gel)
    for i, role in enumerate(['NTC', 'Strong Positive Control', 'Clinical Sample', 'Clinical Sample']):
        image = np.full((512, 256, 3), [100, 110, 130 + i * 20], np.uint8)
        rows.append({**compute_mask_features(image, masks, flags), 'sample_id': f'synthetic_{i}',
                     'strip_uid': 'synthetic', 'role': role, 'tube_position': i + 1,
                     'sample_name': 'synthetic', 'target_label': np.nan})
    return normalize_with_assigned_controls(pd.DataFrame(rows))


class InferenceTests(unittest.TestCase):
    """Check decision boundaries, control validity, missingness, and frozen-model predictions."""

    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(Path(__file__).resolve().parents[1] / 'pretrained_models/models/model.joblib')

    def test_boundaries(self):
        for probability, expected in [(0, 'Negative'), (.399999, 'Negative'), (.4, 'Indeterminate'),
                                      (.5, 'Indeterminate'), (.6, 'Indeterminate'), (.600001, 'Positive'), (1, 'Positive'),
                                      (None, 'Invalid'), (np.nan, 'Invalid'), (np.inf, 'Invalid'), (-.1, 'Invalid'), (1.1, 'Invalid')]:
            self.assertEqual(final_call(probability), expected)

    def test_missing_lab(self):
        table = pd.DataFrame({'liquid_LAB_L_mean': [np.nan, 4, 4, np.inf],
                              'liquid_LAB_A_mean': [np.nan, np.nan, 6, 6],
                              'liquid_LAB_B_mean': [np.nan, 3, 3, 3]})
        actual = _delta_e_to_anchor(table, 1, 2, 3)
        self.assertTrue(actual.iloc[[0, 1, 3]].isna().all())
        self.assertEqual(actual.iloc[2], 5)

    def test_valid_frozen_prediction_and_label_independence(self):
        table = synthetic_measurements()
        with (patch('sklearn.linear_model.LogisticRegression.fit', side_effect=AssertionError('No fitting')),
              patch('sklearn.preprocessing.StandardScaler.fit', side_effect=AssertionError('No fitting'))):
            actual = classify_samples(table, self.bundle)
        expected = predict_with_model(table.iloc[2:], self.bundle, prediction_mode='logistic_regression')
        np.testing.assert_array_equal(actual.positive_probability, expected.positive_probability)
        table.loc[2:, 'target_label'] = 0
        relabeled = normalize_with_assigned_controls(table)
        np.testing.assert_array_equal(classify_samples(relabeled, self.bundle).positive_probability, actual.positive_probability)

    def test_invalid_tube_is_not_imputed_into_a_prediction(self):
        for column, value in [('tube_body_area', 0), ('hydrogel_area', 0), ('valid_liquid_area', 0),
                              ('liquid_LAB_A_mean', np.nan), ('liquid_blue_p90', np.inf)]:
            table = synthetic_measurements()
            table.loc[2, column] = value
            result = classify_samples(table, self.bundle)
            self.assertTrue(pd.isna(result.loc[2, 'positive_probability']))
            self.assertEqual(result.loc[2, 'final_call'], 'Invalid')
            self.assertTrue(np.isfinite(result.loc[3, 'positive_probability']))

    def test_controls_missing_invalid_or_without_contrast(self):
        table = synthetic_measurements()
        for index in [0, 1]:
            with self.assertRaises(ValueError):
                classify_samples(table.drop(index), self.bundle)
            broken = table.copy()
            broken.loc[index, 'hydrogel_area'] = 0
            with self.assertRaises(ValueError):
                classify_samples(broken, self.bundle)
            broken = table.copy()
            broken.loc[index, 'liquid_blue_p90'] = np.nan
            with self.assertRaises(ValueError):
                classify_samples(broken, self.bundle)
        from src.mask_scoring import MASK_DIAGNOSTIC_FEATURES
        table.loc[1, MASK_DIAGNOSTIC_FEATURES] = table.loc[0, MASK_DIAGNOSTIC_FEATURES].values
        with self.assertRaisesRegex(ValueError, 'no measurable contrast'):
            classify_samples(table, self.bundle)

    def test_individual_zero_contrast_fallback_is_retained_and_reported(self):
        table = synthetic_measurements()
        table.loc[1, 'liquid_blue_p90'] = table.loc[0, 'liquid_blue_p90']
        normalized = normalize_with_assigned_controls(table)
        self.assertIn('liquid_blue_p90', normalized.iloc[0].normalization_fallback_features)
        np.testing.assert_allclose(normalized.liquid_blue_p90_mask_norm, table.liquid_blue_p90 - table.iloc[0].liquid_blue_p90)
        self.assertTrue(np.isfinite(classify_samples(normalized, self.bundle).positive_probability).all())

    def test_positive_class_index(self):
        class ReversedClasses:
            classes_ = np.array([1, 0])
            def predict_proba(self, x):
                return np.tile([.8, .2], (len(x), 1))
        bundle = {**self.bundle, 'models': {'logistic_regression': ReversedClasses()}}
        result = predict_with_model(synthetic_measurements().iloc[2:], bundle, prediction_mode='logistic_regression')
        self.assertTrue(result.positive_probability.eq(.8).all())


if __name__ == '__main__':
    unittest.main()
