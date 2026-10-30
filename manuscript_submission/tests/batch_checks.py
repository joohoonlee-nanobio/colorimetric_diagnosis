"""Exercise multi-strip processing and explicit control assignment on synthetic data."""

from io import BytesIO
from unittest.mock import patch
import numpy as np
import pandas as pd
from PIL import Image


def verify_batch_actions(app, config, root, first_manifest, first_crops, full_image):
    """Check real batch preprocessing, control edits, isolation, and batch/single equivalence."""
    from src import database, mask_analysis
    from src.image_io import write_rgb
    from src.metadata_manager import strip_uid_for
    from src.prediction import load_model_bundle
    from ui.cache import load_manifest, clear_cached_project_tables
    from ui.controls import normalize_with_assigned_controls, save_control_assignments
    from ui.cropping import prepare_strip_batch
    from ui.home import register_strip_image
    from ui.metadata import upsert_crop_metadata, save_initial_manifest_from_crops, strip_options_from_crop_metadata
    from ui.quantification import calculate_strip_batch, current_analysis_table, SCORE_LABELS
    import shutil

    def click(label):
        """Submit a rendered application action and surface all runtime failures."""
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, [error.message for error in app.exception]

    first_uid = str(first_manifest.iloc[0]['strip_uid'])
    second_uid = strip_uid_for('2026-09-08', 'synthetic', '1', '2')
    second_image = full_image.copy()
    second_image[:, :, 2] += 20
    raw = config.RAW_DIR / 'synthetic_second.png'
    write_rgb(raw, second_image)
    second_crops = first_crops.copy()
    second_crops['strip_uid'] = second_uid
    second_crops['strip_id'] = '2'
    second_crops['raw_image_path'] = str(raw)
    second_crops['corrected_image_path'] = str(raw)
    for index, row in second_crops.iterrows():
        crop = config.CROPS_DIR / f'second_{index}.png'
        write_rgb(crop, second_image[:, index * 80:(index + 1) * 80])
        second_crops.loc[index, 'crop_image_path'] = str(crop)
    upsert_crop_metadata(second_crops)
    save_initial_manifest_from_crops(second_crops)
    second = load_manifest(config.MANIFEST_PATH)
    second = second[second['strip_uid'].eq(second_uid)].copy()
    for row in second.itertuples():
        _, image = mask_analysis.prepare_analysis_crop(row.crop_image_path, config.PROJECT_DATA, row.sample_id)
        h, w = image.shape[:2]
        tube, gel = np.zeros((h, w), bool), np.zeros((h, w), bool)
        tube[5:-5, 5:-5] = True
        gel[h * 2 // 3:h * 4 // 5, w // 3:w * 2 // 3] = True
        for kind, mask in [('tube_body', tube), ('hydrogel', gel)]:
            path = mask_analysis.mask_path(config.PROJECT_DATA, row.sample_id, kind)
            mask_analysis.save_mask_png(mask, path)
            database.save_mask_record(config.DB_PATH, sample_id=row.sample_id, strip_uid=second_uid,
                                      mask_type=kind, mask_path=path, mask_status='accepted',
                                      annotation_status='accepted', project_root=config.PROJECT_DATA)
    clear_cached_project_tables()
    app.run()
    app.multiselect(key='selected_strip_batch').set_value([first_uid, second_uid]).run()
    strips = strip_options_from_crop_metadata()
    bundle = load_model_bundle(config.MODEL_PATH)
    blocked_results, status = calculate_strip_batch(strips, bundle)
    assert set(blocked_results['strip_uid']) == {first_uid}
    assert status['Status'].str.contains('Blocked').sum() == 1
    assert current_analysis_table(second).empty
    print('PASS strip with missing controls is blocked while the ready strip completes')

    ntc, positive = str(second.iloc[2]['sample_id']), str(second.iloc[3]['sample_id'])
    next(item for item in app.multiselect if item.label == 'NTC tubes' and second_uid in item.key).set_value([ntc])
    next(item for item in app.multiselect if item.label == 'Optional positive-control tubes' and second_uid in item.key).set_value([positive])
    click('Save control assignments')
    saved = load_manifest(config.MANIFEST_PATH)
    second = saved[saved['strip_uid'].eq(second_uid)].copy()
    assert second.loc[second['sample_id'].eq(ntc), 'role'].iloc[0] == 'NTC'
    assert second.loc[second['sample_id'].eq(positive), 'role'].iloc[0] == 'Strong Positive Control'
    click('Calculate selected strips')
    batch = pd.read_csv(config.REPORT_DIR / 'batch_results.csv')
    assert len(batch) == 16 and batch['positive_probability'].notna().sum() == 12
    separate = [calculate_strip_batch(strips[strips['strip_uid'].eq(uid)], bundle)[0] for uid in [first_uid, second_uid]]
    columns = ['sample_id', *SCORE_LABELS, 'positive_probability']
    expected = pd.concat(separate).sort_values('sample_id')[columns].reset_index(drop=True)
    actual = batch.sort_values('sample_id')[columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    print('PASS two-strip UI analysis equals separate runs; 16 tubes and 12 model predictions')

    # Invalid assignments must leave every strip unchanged.
    snapshot = load_manifest(config.MANIFEST_PATH)
    for assignments in [
        {second_uid: ([ntc], [ntc])},
        {second_uid: ([str(first_manifest.iloc[0]['sample_id'])], [positive])},
        {second_uid: ([], [positive])},
    ]:
        try:
            save_control_assignments(assignments)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid controls were accepted')
        pd.testing.assert_frame_equal(snapshot, load_manifest(config.MANIFEST_PATH))
    unchanged_first = current_analysis_table(first_manifest)
    before_second = current_analysis_table(second)
    new_ntc = str(second.iloc[4]['sample_id'])
    save_control_assignments({second_uid: ([new_ntc], [positive])})
    pd.testing.assert_frame_equal(unchanged_first, current_analysis_table(first_manifest))
    assert current_analysis_table(second).empty
    result, _ = calculate_strip_batch(strips[strips['strip_uid'].eq(second_uid)], bundle)
    assert not np.allclose(before_second['valid_liquid_blue_density_mask_norm'], result['valid_liquid_blue_density_mask_norm'])
    print('PASS control reassignment changes only that strip and invalidates its prior results')

    # A known-negative test label is not permission to use that tube as an NTC.
    relabeled = unchanged_first.copy()
    relabeled.loc[relabeled['role'].eq('Clinical Sample'), 'target_label'] = '0'
    normalized = normalize_with_assigned_controls(relabeled)
    np.testing.assert_allclose(normalized['valid_liquid_blue_density_mask_norm'], unchanged_first['valid_liquid_blue_density_mask_norm'])
    print('PASS test-sample ground truth cannot alter the NTC baseline')

    app.run()
    app.multiselect(key='batch_ntc_positions').set_value([1])
    app.multiselect(key='batch_positive_positions').set_value([2])
    click('Apply control positions to selected strips')
    assigned = load_manifest(config.MANIFEST_PATH)
    for uid in [first_uid, second_uid]:
        group = assigned[assigned['strip_uid'].eq(uid)]
        assert group.loc[group['role'].eq('NTC'), 'tube_position'].astype(int).tolist() == [1]
        assert group.loc[group['role'].eq('Strong Positive Control'), 'tube_position'].astype(int).tolist() == [2]
    print('PASS same-position control assignment across a batch through the analysis UI')

    # Use the released crop regressor on two newly registered in-memory images.
    for path in (root / 'pretrained_models/models/cropping').iterdir():
        shutil.copy2(path, config.CROP_MODEL_DIR / path.name)
    prepared_ids = []
    for name in ['batch_prep_a', 'batch_prep_b']:
        upload = BytesIO()
        Image.fromarray(full_image).save(upload, format='PNG')
        upload.seek(0)
        upload.name = name + '.png'
        prepared_ids.append(register_strip_image(upload, '2026-09-08', 'synthetic', '1', name, 30.0, 8))
    all_strips = strip_options_from_crop_metadata()
    prepare = all_strips[all_strips['strip_uid'].isin(prepared_ids)]
    with patch('sklearn.ensemble.RandomForestRegressor.fit', side_effect=AssertionError('No fitting allowed')):
        prepared = prepare_strip_batch(prepare)
    assert prepared['Status'].str.startswith('Prepared 8').all(), prepared
    assert prepare_strip_batch(prepare)['Status'].eq('Existing crops preserved').all()
    print('PASS two-image registration and real pretrained batch cropping; existing crops are preserved')

    # Restore the first strip as the focus for the remaining single-strip checks.
    app.multiselect(key='selected_strip_batch').set_value([first_uid]).run()
    assert not app.exception
    return second_uid
