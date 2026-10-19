"""Render every workflow against temporary empty and synthetic project storage.

Run in a fresh process: python -B tests/smoke_ui.py
The interactive canvas itself still requires browser-based manual review.
"""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def main():
    """Rebase configuration before importing screens, then visit all workflow routes."""
    from ui import config
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as directory:
        temporary_root = Path(directory)

        def rebase(value):
            """Move configured paths and path lists into the temporary test project."""
            if isinstance(value, Path) and value.is_relative_to(ROOT):
                return temporary_root / value.relative_to(ROOT)
            if isinstance(value, list):
                return [rebase(item) for item in value]
            return value

        for name, value in list(vars(config).items()):
            if name.isupper():
                setattr(config, name, rebase(value))
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=120)
        app.run()
        if app.exception:
            raise AssertionError([error.message for error in app.exception])
        for page in config.PAGE_NAMES:
            app.sidebar.radio[0].set_value(page).run()
            if app.exception:
                raise AssertionError(f'{page}: {[error.message for error in app.exception]}')
            print(f'PASS empty project: {page}')

        # A synthetic eight-tube strip exercises selectors and image/canvas setup.
        # Real experiment images and development database paths are never used.
        import numpy as np
        import pandas as pd
        import shutil
        from unittest.mock import patch
        from src.image_io import write_rgb
        from src.metadata_manager import strip_uid_for
        from src import database, mask_analysis
        from ui.metadata import upsert_crop_metadata, save_initial_manifest_from_crops
        from ui.cache import load_manifest, clear_cached_project_tables
        from ui.persistence import save_manifest

        date, group, set_id, strip = '2026-09-08', 'synthetic', '1', '1'
        uid = strip_uid_for(date, group, set_id, strip)
        full_image = np.full((240, 640, 3), [100, 110, 170], dtype=np.uint8)
        for position in range(8):
            full_image[:, position * 80:(position + 1) * 80, 2] = 125 + 12 * position
        raw = config.RAW_DIR / 'synthetic.png'
        write_rgb(raw, full_image)
        rows = []
        for position in range(1, 9):
            crop = config.CROPS_DIR / f'synthetic_{position}.png'
            write_rgb(crop, full_image[:, (position - 1) * 80:position * 80])
            rows.append({
                'strip_uid': uid, 'date': date, 'group_id': group, 'set_id': set_id,
                'strip_id': strip, 'tube_position': position, 'raw_image_path': str(raw),
                'corrected_image_path': str(raw), 'crop_image_path': str(crop),
                'x': (position - 1) * 80, 'y': 0, 'w': 80, 'h': 240,
                'exclude': False, 'reaction_time_min': 30, 'reference_used': False,
                'reference_roi': '', 'bottom_trim_fraction': 0.0, 'source': 'synthetic_test',
            })
        crop_table = pd.DataFrame(rows)
        upsert_crop_metadata(crop_table)
        save_initial_manifest_from_crops(crop_table)
        manifest = load_manifest(config.MANIFEST_PATH)
        for index, row in manifest.iterrows():
            role = 'NTC' if index == 0 else ('Strong Positive Control' if index == 1 else 'Clinical Sample')
            manifest.loc[index, 'role'] = role
            manifest.loc[index, 'concentration_M'] = 0.0 if index == 0 else 1e-9
            manifest.loc[index, 'target_label'] = str(int(index != 0))
            sample_id = str(row['sample_id'])
            _, image = mask_analysis.prepare_analysis_crop(row['crop_image_path'], config.PROJECT_DATA, sample_id)
            height, width = image.shape[:2]
            tube_mask = np.zeros((height, width), dtype=bool)
            tube_mask[5:-5, 5:-5] = True
            gel_mask = np.zeros_like(tube_mask)
            gel_mask[height * 2 // 3:height * 4 // 5, width // 3:width * 2 // 3] = True
            for kind, mask in [('tube_body', tube_mask), ('hydrogel', gel_mask)]:
                path = mask_analysis.mask_path(config.PROJECT_DATA, sample_id, kind)
                mask_analysis.save_mask_png(mask, path)
                database.save_mask_record(
                    config.DB_PATH, sample_id=sample_id, strip_uid=uid, mask_type=kind,
                    mask_path=path, mask_status='accepted', annotation_status='accepted',
                    project_root=config.PROJECT_DATA,
                )
        save_manifest(manifest, config.MANIFEST_PATH)
        # Use only the small released classifier; never fit an estimator or copy assay data.
        shutil.copy2(ROOT / 'pretrained_models/models/model.joblib', config.MODEL_PATH)
        clear_cached_project_tables()
        for page in config.PAGE_NAMES:
            app.sidebar.radio[0].set_value(page).run()
            if app.exception:
                raise AssertionError(f'{page}: {[error.message for error in app.exception]}')
            print(f'PASS synthetic project: {page}')
            labels = [item.label for kind in ('button', 'radio', 'selectbox', 'expander') for item in getattr(app, kind)]
            assert not any(word in label.lower() for label in labels for word in ('train ', 'snapshot', 'legacy', 'server', 'reset all'))

        def click(label):
            """Exercise a visible user action and fail on any Streamlit exception."""
            next(button for button in app.button if button.label == label).click().run()
            assert not app.exception, [error.message for error in app.exception]

        with patch('sklearn.linear_model.LogisticRegression.fit', side_effect=AssertionError('No fitting allowed')):
            click('Calculate selected strips')
        from ui.quantification import current_analysis_table, classify_samples
        from src.prediction import load_model_bundle, predict_with_model
        from ui.analysis_state import invalidate_strip_analysis
        from ui.masking import primary_mask_state
        from ui.cache import load_mask_records
        table = current_analysis_table(manifest)
        assert len(table) == 8
        bundle = load_model_bundle(config.MODEL_PATH)
        assert set(bundle['feature_columns']) <= set(table)
        expected = predict_with_model(table[table['role'].eq('Clinical Sample')], bundle, prediction_mode='logistic_regression')
        actual = classify_samples(table, bundle)
        pd.testing.assert_frame_equal(actual.drop(columns="inference_issue"), expected)
        assert len(actual) == 6 and np.isfinite(actual['positive_probability']).all()
        assert (config.REPORT_DIR / f'{uid}_results.csv').exists()
        print('PASS one-click feature extraction, scoring, six pretrained classifications, and CSV persistence')

        from batch_checks import verify_batch_actions
        second_uid = verify_batch_actions(app, config, ROOT, manifest, crop_table, full_image)
        from release_checks import verify_release_failures
        verify_release_failures(config, uid, second_uid, bundle)

        if '--segmentation' in sys.argv:
            # Exercise the real generation button on one synthetic tube. The large
            # released forest is read in place; no original model or assay is used.
            import json
            from ui.mask_storage import _update_existing_mask_status
            sample_id = str(manifest.iloc[2]['sample_id'])
            _update_existing_mask_status(sample_id, uid, 'model_predicted', 'model_predicted')
            second_rows = load_manifest(config.MANIFEST_PATH)
            second_sample = str(second_rows[second_rows['strip_uid'].eq(second_uid)].iloc[0]['sample_id'])
            _update_existing_mask_status(second_sample, second_uid, 'model_predicted', 'model_predicted')
            folder = config.MODEL_DIR / 'segmentation'
            folder.mkdir(exist_ok=True)
            released = ROOT / 'pretrained_models/models/segmentation/pixel_rf_segmentation_20260529_130423.joblib'
            pointer = {'model_id': released.stem, 'model_path': str(released), 'metadata_path': 'config/absent.json'}
            (folder / 'active_segmentation_model.json').write_text(json.dumps(pointer), encoding='utf-8')
            app.sidebar.radio[0].set_value('Segmentation').run()
            app.multiselect(key='selected_strip_batch').set_value([uid, second_uid]).run()
            from ui.masking import load_segmentation_model
            with patch('sklearn.ensemble.RandomForestClassifier.fit', side_effect=AssertionError('No fitting allowed')), patch('ui.masking.load_segmentation_model', wraps=load_segmentation_model) as loader:
                click('Segment unreviewed tubes')
            assert loader.call_count == 1
            assert primary_mask_state(load_mask_records(config.DB_PATH), sample_id) == 'Pending review'
            assert primary_mask_state(load_mask_records(config.DB_PATH), second_sample) == 'Pending review'
            app.selectbox(key=f'mask_decision_{sample_id}').set_value('Accept').run()
            app.selectbox(key=f'mask_decision_{second_sample}').set_value('Accept').run()
            click('Save mask review')
            assert primary_mask_state(load_mask_records(config.DB_PATH), sample_id) == 'Reviewed'
            assert primary_mask_state(load_mask_records(config.DB_PATH), second_sample) == 'Reviewed'
            app.multiselect(key='selected_strip_batch').set_value([uid]).run()
            print('PASS real two-strip segmentation and review; pretrained forest loaded once without fitting')

        app.sidebar.radio[0].set_value('Segmentation').run()
        excluded_id = str(manifest.iloc[-1]['sample_id'])
        app.selectbox(key=f'mask_decision_{excluded_id}').set_value('Exclude').run()
        click('Save mask review')
        assert primary_mask_state(load_mask_records(config.DB_PATH), excluded_id) == 'Excluded'
        assert current_analysis_table(manifest).empty
        app.sidebar.radio[0].set_value('Quantitative Analysis').run()
        click('Calculate selected strips')
        assert len(pd.read_csv(config.REPORT_DIR / f'{uid}_results.csv')) == 7
        print('PASS mask-review save/reset, exclusion, and whole-strip result invalidation')

        app.sidebar.radio[0].set_value('Image Preparation').run()
        click('Save sample assignments')
        click('Save fixed-size tube crops')
        assert primary_mask_state(load_mask_records(config.DB_PATH), str(manifest.iloc[0]['sample_id'])) == 'Source changed'
        app.sidebar.radio[0].set_value('Quantitative Analysis').run()
        assert not app.exception
        assert next(button for button in app.button if button.label == 'Calculate selected strips').disabled
        assert current_analysis_table(manifest).empty
        print('PASS crop changes require new segmentation and cannot reuse stale results')
        assert config.DB_PATH.is_relative_to(temporary_root)
        assert config.DB_PATH.exists()
        print('PASS all test writes were configured inside temporary storage')


if __name__ == '__main__':
    main()
