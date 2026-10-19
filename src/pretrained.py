"""Install a model-only release into a fresh local project without training.

Only files listed beneath models/ in the release manifest are copied. The
destination database receives a model registry record, not original samples or
training results. Existing model projects are left unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from src.database import get_connection, init_db, save_model_record


def sha256(path: Path) -> str:
    """Read a model artifact in chunks and return its SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def install_pretrained_models(project_root: str | Path, release_root: str | Path) -> dict:
    """Verify and copy released models once, preserving any existing local model selection."""
    project = Path(project_root).resolve()
    release = Path(release_root).resolve()
    manifest_path = release / 'manifest.json'
    marker = project / 'config/.pretrained_import.json'
    if not manifest_path.exists():
        return {'status': 'no_release'}
    if marker.exists():
        return {'status': 'already_installed'}
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest.get('model_only_release') or manifest.get('contains_original_assay_data') is not False:
        raise ValueError('Expected a verified model-only release manifest.')
    db_path = project / 'app.db'
    init_db(db_path)
    with get_connection(db_path) as connection:
        existing = connection.execute('SELECT COUNT(*) FROM model_registry').fetchone()[0]
    if existing or any((project / 'models').rglob('*.joblib')):
        return {'status': 'existing_models_preserved'}

    planned = []
    for relative, details in manifest['files'].items():
        if not relative.startswith('models/'):
            continue
        source = (release / relative).resolve()
        destination = (project / relative).resolve()
        if not source.is_relative_to(release / 'models') or not destination.is_relative_to(project / 'models'):
            raise ValueError('Model manifest contains an unsafe path.')
        if destination.exists():
            return {'status': 'existing_models_preserved'}
        if sha256(source) != details['sha256']:
            raise ValueError(f'Release checksum failed: {relative}')
        planned.append((source, destination, details['sha256']))
    copied = []
    try:
        for source, destination, expected in planned:
            destination.parent.mkdir(parents=True, exist_ok=True)
            copied.append(destination)
            shutil.copy2(source, destination)
            if sha256(destination) != expected:
                raise ValueError(f'Installed model checksum failed: {destination.name}')
        diagnostic = manifest['models']['diagnostic']
        metadata = diagnostic['metadata']
        # This is a reference to a released estimator, not a newly fitted run.
        save_model_record(
            db_path, model_id=metadata['model_id'], training_id=None,
            model_type=metadata['model_type'], workflow_type=metadata['workflow_type'],
            feature_set_name=metadata['feature_set_name'], selected_features=metadata['feature_columns'],
            model_path=project / diagnostic['path'],
            selected_features_path=project / 'models/selected_features.json',
            training_report_path='', project_root=project, is_active=True,
        )
    except Exception:
        # Roll back only files created by this installation attempt.
        for path in copied:
            path.unlink(missing_ok=True)
        raise
    marker.parent.mkdir(parents=True, exist_ok=True)
    result = {'status': 'installed', 'model_id': metadata['model_id'],
              'files': len(copied), 'release_manifest_sha256': sha256(manifest_path), 'training_performed': False}
    marker.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result
