"""Prospective Model A tests independent of clinical truth and saved predictions."""
from pathlib import Path
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from test_inference import synthetic_measurements
from src.historical_inference import (HISTORICAL_FEATURES, normalize_with_assigned_controls,
                                     classify_samples, aggregate_specimens)
from src.mask_scoring import MASK_DIAGNOSTIC_FEATURES, LIQUID_ONLY_FEATURES, HYDROGEL_REFERENCED_FEATURES
from src.prediction import final_call
from ui.correction import recorded_target_rgb, saved_correction_target, apply_manual_channel_correction


class HistoricalInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(Path(__file__).resolve().parents[1] / 'pretrained_models/models/model.joblib')

    def test_all_41_inputs_and_composites(self):
        table = synthetic_measurements()
        actual = normalize_with_assigned_controls(table)
        self.assertEqual(self.bundle['feature_columns'], HISTORICAL_FEATURES)
        self.assertEqual(len(HISTORICAL_FEATURES), 41)
        for name in MASK_DIAGNOSTIC_FEATURES:
            np.testing.assert_array_equal(actual[name + '_mask_norm'], table[name] - table.loc[0, name])
        liquid = actual[[x + '_mask_norm' for x in LIQUID_ONLY_FEATURES]].mean(axis=1)
        gel = actual[[x + '_mask_norm' for x in HYDROGEL_REFERENCED_FEATURES]].mean(axis=1)
        np.testing.assert_array_equal(actual.liquid_only_composite_score, liquid)
        np.testing.assert_array_equal(actual.hydrogel_referenced_release_score, gel)
        np.testing.assert_array_equal(actual.combined_liquid_release_score, pd.concat([liquid, gel], axis=1).mean(axis=1))

    def test_multiple_ntcs_and_strip_isolation(self):
        a = synthetic_measurements()
        a.loc[1, 'role'] = 'NTC'
        b = a.copy()
        b['strip_uid'] = 'second'
        b['sample_id'] += '_second'
        for name in MASK_DIAGNOSTIC_FEATURES:
            if name != 'liquid_deltaE_vs_NTC':
                b[name] += 17
        combined = pd.concat([a, b], ignore_index=True)
        actual = normalize_with_assigned_controls(combined)
        for name in MASK_DIAGNOSTIC_FEATURES:
            for _, group in actual.groupby('strip_uid'):
                expected = group[name] - group.loc[group.role.eq('NTC'), name].mean()
                np.testing.assert_array_equal(group[name + '_mask_norm'], expected)
        combined.loc[combined.strip_uid.eq('second'), 'role'] = 'Clinical Sample'
        with self.assertRaisesRegex(ValueError, 'same-strip NTC'):
            classify_samples(combined, self.bundle)

    def test_cached_predictions_and_features_are_overwritten(self):
        table = synthetic_measurements()
        expected = classify_samples(table, self.bundle).positive_probability
        table['positive_probability'], table['final_call'], table['target_label'] = .12345, 'Cached', 0
        for name in [c for c in HISTORICAL_FEATURES if c.endswith('_mask_norm') or 'score' in c]:
            table[name] = 1e9
        with patch.object(self.bundle['models']['logistic_regression'], 'predict_proba',
                          wraps=self.bundle['models']['logistic_regression'].predict_proba) as predict:
            actual = classify_samples(table, self.bundle)
        self.assertEqual(predict.call_count, 1)
        np.testing.assert_array_equal(actual.positive_probability, expected)

    def test_unknown_labels_absent_and_schema_errors(self):
        table = synthetic_measurements().drop(columns='target_label')
        self.assertEqual(len(classify_samples(table, self.bundle)), 2)
        for column in ['strip_uid', 'sample_id', 'role', 'liquid_blue_p90']:
            with self.assertRaises(ValueError):
                classify_samples(table.drop(columns=column), self.bundle)
        with self.assertRaises(ValueError):
            classify_samples(table, {**self.bundle, 'feature_columns': HISTORICAL_FEATURES[::-1]})
        with self.assertRaises(ValueError):
            classify_samples(table, {**self.bundle, 'upper_probability_threshold': .7})

    def test_saved_scaler_and_lr_on_synthetic_reference(self):
        reference = np.load(Path(__file__).resolve().parents[1] / 'pretrained_models/synthetic_reference.npz')
        x = pd.DataFrame(reference['diagnostic_inputs'], columns=HISTORICAL_FEATURES)
        model = self.bundle['models']['logistic_regression']
        before = [model[0].mean_.copy(), model[0].scale_.copy(), model[1].coef_.copy(), model[1].intercept_.copy()]
        with (patch('sklearn.preprocessing.StandardScaler.fit', side_effect=AssertionError('No fit')),
              patch('sklearn.linear_model.LogisticRegression.fit', side_effect=AssertionError('No fit'))):
            z = model[0].transform(x)
            np.testing.assert_array_equal(z, (x.to_numpy() - model[0].mean_) / model[0].scale_)
            np.testing.assert_allclose(model.predict_proba(x), reference['diagnostic_expected'], atol=2e-14, rtol=0)
        for a, b in zip(before, [model[0].mean_, model[0].scale_, model[1].coef_, model[1].intercept_]):
            np.testing.assert_array_equal(a, b)

    def test_specimen_aggregation_and_boundaries(self):
        for p in [.39999, .4, .6, .60001]:
            frame = pd.DataFrame({'specimen_id': ['new'] * 3, 'sample_id': ['r1', 'r2', 'r3'], 'positive_probability': [p] * 3})
            result = aggregate_specimens(frame).iloc[0]
            self.assertEqual(result.final_call, final_call(result.mean_probability))
        for probabilities in [[.2, .3], [.2, np.nan, .3], [.2, 2, .3]]:
            frame = pd.DataFrame({'specimen_id': ['new'] * len(probabilities), 'sample_id': list('abc')[:len(probabilities)], 'positive_probability': probabilities})
            with self.assertRaises(ValueError):
                aggregate_specimens(frame)

    def test_rgb_targets_remain_configurable_and_saved_targets_restore(self):
        self.assertEqual(recorded_target_rgb('[255, 255, 255]'), (255, 255, 255))
        self.assertEqual(recorded_target_rgb('[225, 225, 225]'), (225, 225, 225))
        self.assertEqual(recorded_target_rgb(None), (128, 128, 128))
        image = np.array([[[80, 100, 120], [255, 180, 200]]], dtype=np.uint8)
        for target in [(128, 128, 128), (225, 225, 225), (255, 255, 255), (80, 90, 100)]:
            actual, gains = apply_manual_channel_correction(image, np.array([80, 100, 120]), target)
            expected_gains = np.array(target, np.float32) / np.array([80, 100, 120], np.float32)
            np.testing.assert_array_equal(gains, expected_gains)
            np.testing.assert_array_equal(actual, np.clip(image.astype(np.float32) * expected_gains, 0, 255).astype(np.uint8))

    def test_legacy_saved_rgb_identity(self):
        records = pd.DataFrame({'strip_uid': [None, 'current'], 'date': ['2026-05-21'] * 2,
            'set_id': ['set01'] * 2, 'strip_id': ['strip01'] * 2,
            'target_rgb': ['[255,255,255]', '[225,225,225]']})
        self.assertEqual(saved_correction_target(records, 'current', '2026-05-21', '', '01', '01'), (225, 225, 225))
        self.assertEqual(saved_correction_target(records, 'legacy', '2026-05-21', '', '01', '01'), (255, 255, 255))
        self.assertEqual(saved_correction_target(records, 'new', '2026-10-29', '', '01', '01'), (128, 128, 128))

    def test_optional_pc_missing_crop_does_not_block_required_rows(self):
        from ui.masking import strip_analysis_rows
        rows = pd.DataFrame({'sample_id': ['ntc', 'pc', 'unknown'], 'tube_position': [1, 2, 3],
            'role': ['NTC', 'Strong Positive Control', 'Clinical Sample'], 'qc_status': ['ok'] * 3})
        crops = pd.DataFrame({'tube_position': [1, 2, 3], 'crop_image_path': ['exists', 'missing', 'exists']})
        with (patch('ui.masking.crop_rows_for_strip', return_value=crops),
              patch('ui.masking.manifest_rows_for_strip', return_value=rows),
              patch('ui.masking.is_existing_path', side_effect=lambda p: p == 'exists')):
            _, actual = strip_analysis_rows({'strip_uid': 'new'}, allow_missing_optional_pc=True)
            self.assertEqual(len(actual), 3)
            _, strict = strip_analysis_rows({'strip_uid': 'new'})
            self.assertTrue(strict.empty)


if __name__ == '__main__':
    unittest.main()
