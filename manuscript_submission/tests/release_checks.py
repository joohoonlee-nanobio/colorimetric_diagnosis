"""Adverse-input and persistence checks inside the smoke test's isolated project."""

from unittest.mock import patch
import numpy as np
import pandas as pd


def verify_release_failures(config, first_uid, second_uid, bundle):
    """Exercise valid, blocked, failed, empty-mask, and recovered analysis with real storage."""
    from src import database, mask_analysis
    from ui.analysis_state import invalidate_strip_analysis
    from ui.cache import load_manifest, clear_cached_project_tables
    from ui.metadata import strip_options_from_crop_metadata
    from ui.quantification import calculate_strip_batch
    from ui.mask_storage import _update_existing_mask_status

    strips = strip_options_from_crop_metadata()
    both = strips[strips.strip_uid.isin([first_uid, second_uid])]
    first = both[both.strip_uid.eq(first_uid)]
    manifest = load_manifest(config.MANIFEST_PATH)
    rows = manifest[manifest.strip_uid.eq(first_uid)]
    clinical_id = str(rows[rows.role.eq('Clinical Sample')].iloc[0].sample_id)
    ntc_id = str(rows[rows.role.eq('NTC')].iloc[0].sample_id)
    first_report = config.REPORT_DIR / f'{first_uid}_results.csv'
    second_report = config.REPORT_DIR / f'{second_uid}_results.csv'

    def predictions(uid):
        """Read only the test strip's current persisted predictions."""
        with database.get_connection(config.DB_PATH) as conn:
            return conn.execute('SELECT sample_id, positive_probability FROM predictions WHERE strip_uid = ?', (uid,)).fetchall()

    _, status = calculate_strip_batch(both, bundle)
    assert status.Status.str.startswith('Calculated').all(), status
    untouched = second_report.read_bytes(), predictions(second_uid)
    invalidate_strip_analysis(first_uid)
    assert not first_report.exists() and not predictions(first_uid)
    assert (second_report.read_bytes(), predictions(second_uid)) == untouched
    assert first_uid not in set(pd.read_csv(config.REPORT_DIR / 'batch_results.csv').strip_uid)
    assert pd.read_csv(config.MASK_FEATURE_CSV).query('feature_status == "outdated"').shape[0] >= len(rows)
    print('PASS persisted predictions, per-strip/batch exports and feature status invalidated; unrelated strip preserved')

    pc_id = str(rows[rows.role.eq('Strong Positive Control')].iloc[0].sample_id)
    _update_existing_mask_status(pc_id, first_uid, 'needs_manual_correction', 'needs_manual_correction')
    clear_cached_project_tables()
    optional_result, optional_status = calculate_strip_batch(first, bundle)
    assert optional_status.iloc[0].Status.startswith('Calculated'), optional_status
    assert len(optional_result) == 7 and optional_result.positive_probability.notna().sum() == 6
    assert pc_id not in set(optional_result.sample_id)
    _update_existing_mask_status(pc_id, first_uid, 'accepted', 'accepted')
    clear_cached_project_tables()
    print('PASS optional unreviewed positive-control mask does not block six unknown-tube predictions')

    extract = mask_analysis.compute_features_for_saved_masks
    def missing_optional_pc(project, sample_id, **kwargs):
        if sample_id == pc_id:
            raise OSError('Synthetic optional PC image read failure')
        return extract(project, sample_id, **kwargs)
    with patch('src.mask_analysis.compute_features_for_saved_masks', side_effect=missing_optional_pc):
        optional_result, optional_status = calculate_strip_batch(first, bundle)
    assert optional_status.iloc[0].Status.startswith('Calculated'), optional_status
    assert 'optional positive-control measurement unavailable' in optional_status.iloc[0].Status
    assert optional_result.positive_probability.notna().sum() == 6
    print('PASS optional positive-control extraction failure is reported without blocking LR')

    calculate_strip_batch(first, bundle)
    count = len(predictions(first_uid))
    calculate_strip_batch(first, bundle)
    assert len(predictions(first_uid)) == count == 6
    _update_existing_mask_status(clinical_id, first_uid, 'needs_manual_correction', 'needs_manual_correction')
    clear_cached_project_tables()
    _, status = calculate_strip_batch(first, bundle)
    assert status.iloc[0].Status.startswith('Blocked')
    assert not first_report.exists() and not predictions(first_uid)
    _update_existing_mask_status(clinical_id, first_uid, 'accepted', 'accepted')
    clear_cached_project_tables()
    calculate_strip_batch(first, bundle)
    with patch('ui.quantification.compute_mask_features_and_scores_for_rows', side_effect=OSError('Synthetic extraction failure')):
        _, status = calculate_strip_batch(first, bundle)
    assert status.iloc[0].Status.startswith('Failed')
    assert not first_report.exists() and not predictions(first_uid)
    print('PASS successful recalculation replaces predictions; blocked/failed runs cannot leave current exports')

    for sample_id, is_control in [(clinical_id, False), (ntc_id, True)]:
        paths = [mask_analysis.mask_path(config.PROJECT_DATA, sample_id, kind) for kind in ['tube_body', 'hydrogel']]
        originals = [path.read_bytes() for path in paths]
        try:
            for path in paths:
                mask_analysis.save_mask_png(np.zeros_like(mask_analysis.load_mask_png(path)), path)
            result, status = calculate_strip_batch(first, bundle)
            if is_control:
                assert status.iloc[0].Status.startswith('Failed') and result.empty
                assert not first_report.exists() and not predictions(first_uid)
            else:
                invalid = result[result.sample_id.eq(sample_id)].iloc[0]
                assert pd.isna(invalid.positive_probability) and invalid.final_call == 'Invalid'
                assert len(predictions(first_uid)) == 5
                assert result.positive_probability.notna().sum() == 5
        finally:
            for path, original in zip(paths, originals):
                path.write_bytes(original)
    result, status = calculate_strip_batch(first, bundle)
    assert status.iloc[0].Status.startswith('Calculated') and result.positive_probability.notna().sum() == 6
    print('PASS accepted empty clinical masks produce no probability; empty controls block strip; restored masks recover')
