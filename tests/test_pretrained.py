"""Check model-only installation with synthetic bytes and temporary databases.

No fitted estimator is created and no original assay data is read.
"""

from pathlib import Path
import json
import tempfile
import unittest

from src.database import get_connection
from src.pretrained import install_pretrained_models, sha256
from src.crop_model import list_crop_models


class PretrainedInstallationTests(unittest.TestCase):
    """Check fresh installation, repeatability, isolation, and integrity failures."""

    def setUp(self):
        """Prepare a tiny synthetic release that tests copying without deserialization."""
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.release = self.root / 'release'
        self.project = self.root / 'project'
        model = self.release / 'models/model.joblib'
        model.parent.mkdir(parents=True)
        model.write_bytes(b'synthetic installation bytes; not an estimator')
        features = self.release / 'models/selected_features.json'
        features.write_text('["feature_a"]', encoding='utf-8')
        self.manifest = {
            'model_only_release': True, 'contains_original_assay_data': False,
            'files': {p.relative_to(self.release).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in [model, features]},
            'models': {'diagnostic': {'path': 'models/model.joblib', 'metadata': {
                'model_id': 'released_model', 'model_type': 'logistic_regression',
                'workflow_type': 'mask_based', 'feature_set_name': 'synthetic', 'feature_columns': ['feature_a'],
            }}},
        }
        self.write_manifest()

    def write_manifest(self):
        """Persist the synthetic release manifest after a test-specific change."""
        (self.release / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')

    def tearDown(self):
        """Remove only the test's temporary source and destination directories."""
        self.directory.cleanup()

    def test_install_contains_no_assay_rows(self):
        """Installing a model creates only its registry entry and leaves sample/result tables empty."""
        result = install_pretrained_models(self.project, self.release)
        self.assertEqual(result['status'], 'installed')
        self.assertFalse(result['training_performed'])
        with get_connection(self.project / 'app.db') as connection:
            for table in ['strips', 'tubes', 'training_runs', 'predictions', 'mask_records', 'mask_features', 'mask_scores']:
                self.assertEqual(connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0)
            row = connection.execute('SELECT workflow_type, training_id FROM model_registry').fetchone()
            self.assertEqual(row['workflow_type'], 'mask_based')
            self.assertIsNone(row['training_id'])
        self.assertEqual(install_pretrained_models(self.project, self.release)['status'], 'already_installed')

    def test_existing_model_is_preserved(self):
        """An existing user's model prevents automatic installation or activation changes."""
        path = self.project / 'models/custom.joblib'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'existing model')
        self.assertEqual(install_pretrained_models(self.project, self.release)['status'], 'existing_models_preserved')
        self.assertEqual(path.read_bytes(), b'existing model')
        self.assertFalse((self.project / 'models/model.joblib').exists())

    def test_checksum_failure_does_not_copy_models(self):
        """A corrupted source fails before any model file is copied."""
        (self.release / 'models/model.joblib').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            install_pretrained_models(self.project, self.release)
        self.assertFalse((self.project / 'models/model.joblib').exists())

    def test_path_traversal_is_rejected(self):
        """Manifest paths cannot escape the release or destination model directory."""
        self.manifest['files'] = {'models/../../escape.joblib': {'sha256': 'invalid'}}
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'unsafe path'):
            install_pretrained_models(self.project, self.release)

    def test_portable_crop_metadata(self):
        """A released relative crop-model path resolves against the recipient's project."""
        folder = self.project / 'models/cropping'
        folder.mkdir(parents=True)
        (folder / 'crop.json').write_text(json.dumps({'model_id': 'crop', 'model_path': 'models/cropping/crop.joblib'}))
        row = list_crop_models(self.project).iloc[0]
        self.assertEqual(Path(row['model_path']), folder / 'crop.joblib')


if __name__ == '__main__':
    unittest.main()
