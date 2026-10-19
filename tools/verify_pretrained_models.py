"""Verify the public models with synthetic inputs; never call fit or load assay data."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from src.pretrained import sha256


def check_metadata(value):
    """Reject local filesystem paths and per-sample fields in public bundle metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {'per_image_pixel_counts', 'sample_id', 'sample_ids', 'selected_sample_ids', 'selected_strip_uids', 'training_samples'}:
                raise AssertionError(f'Private metadata field: {key}')
            check_metadata(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_metadata(item)
    elif isinstance(value, str):
        if re.search(r'[A-Za-z]:[\\/]|/Users/|/home/', value):
            raise AssertionError('Public metadata contains an absolute local path')


def main():
    """Validate artifact checksums, inference-only estimator state, and saved synthetic predictions."""
    release = ROOT / 'pretrained_models'
    manifest = json.loads((release / 'manifest.json').read_text(encoding='utf-8'))
    check_metadata(manifest)
    for relative, details in manifest['files'].items():
        path = (release / relative).resolve()
        assert path.is_relative_to(release.resolve()), relative
        assert sha256(path) == details['sha256'], relative
        if path.suffix == '.json':
            check_metadata(json.loads(path.read_text(encoding='utf-8')))
    reference = np.load(release / 'synthetic_reference.npz', allow_pickle=False)
    for kind, item in manifest['models'].items():
        print(f'Checking {kind} model.', flush=True)
        bundle = joblib.load(release / item['path'])
        check_metadata(bundle)
        inputs = reference[kind + '_inputs']
        expected = reference[kind + '_expected']
        model = bundle['models']['logistic_regression'] if kind == 'diagnostic' else bundle['model']
        assert not hasattr(model, 'oob_decision_function_')
        assert not hasattr(model, 'oob_prediction_')
        # Forest accumulation order can differ at floating-point roundoff under
        # parallel prediction. Fix it only for this exact comparison.
        if hasattr(model, 'n_jobs'):
            model.n_jobs = 1
        if kind != 'segmentation':
            inputs = pd.DataFrame(inputs, columns=item['feature_names'])
        with patch.object(type(model), 'fit', side_effect=AssertionError('Verification must not train')):
            actual = model.predict(inputs) if kind == 'cropping' else model.predict_proba(inputs)
        np.testing.assert_array_equal(actual, expected)
        print(f'PASS {kind}: {len(inputs)} synthetic inputs match the original; no training.', flush=True)
        del model, bundle
        gc.collect()
    print('PASS release hashes and metadata checks.', flush=True)


if __name__ == '__main__':
    main()
