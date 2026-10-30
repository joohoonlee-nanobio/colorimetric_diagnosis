"""Build a public source-and-model ZIP from an explicit file allowlist.

Local project_data, original checkout files, assay images, masks, experiment
tables, prediction outputs, virtual environments, logs, and development export
utilities are excluded regardless of what is present in the working folder.
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def release_files() -> list[Path]:
    """List reviewed code/docs plus exactly the pretrained files in the signed-off manifest."""
    relative = [
        'app.py', 'streamlit_app.py', 'setup.bat', 'run_app.bat', 'config.json', 'requirements.txt',
        'requirements-tested.txt', 'README.md', 'VERSION', '.gitignore', '.streamlit/config.toml',
        'docs/METHODS_AND_LIMITATIONS.md', 'docs/MODEL_RELEASE.md',
        'tools/install_pretrained_models.py', 'tools/verify_pretrained_models.py',
        'tools/build_release.py', 'tests/test_pretrained.py', 'tests/smoke_ui.py', 'tests/batch_checks.py',
        'tools/check_inference_pipeline.py',
        'tests/test_inference.py', 'tests/test_historical_inference.py', 'tests/release_checks.py',
        'docs/LR_INFERENCE_SPECIFICATION.md',
    ]
    paths = [ROOT / name for name in relative]
    for folder in ('src', 'ui'):
        paths.extend(path for path in sorted((ROOT / folder).glob('*.py'))
                     if path.relative_to(ROOT).as_posix() not in
                     {'src/training.py', 'src/evaluation.py', 'src/plotting.py'})
    paths.append(ROOT / 'src/schema.sql')
    manifest_path = ROOT / 'pretrained_models/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths.append(manifest_path)
    for name in manifest['files']:
        candidate = (manifest_path.parent / name).resolve()
        if not candidate.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError('Unsafe release manifest path')
        paths.append(candidate)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return sorted(set(paths))


def main(output_path=None):
    """Package the allowlisted release without adding any runtime project directory."""
    files = release_files()
    from src.pretrained import sha256

    manifest = json.loads((ROOT / 'pretrained_models/manifest.json').read_text(encoding='utf-8'))
    for relative, details in manifest['files'].items():
        if sha256(ROOT / 'pretrained_models' / relative) != details['sha256']:
            raise ValueError(f'Model release checksum mismatch: {relative}')
    output = Path(output_path).resolve() if output_path else ROOT / 'dist/manuscript_submission_models.zip'
    output.parent.mkdir(exist_ok=True)
    # Models and synthetic references already use lossless compression.
    with zipfile.ZipFile(output, 'w', allowZip64=True) as archive:
        for path in files:
            compression = zipfile.ZIP_STORED if path.suffix in {'.joblib', '.npz'} else zipfile.ZIP_DEFLATED
            archive.write(path, Path('manuscript_submission') / path.relative_to(ROOT), compress_type=compression)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert len(names) == len(files)
        assert not any('/project_data/' in name or '/assets/' in name or name.endswith('.db') for name in names)
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f'Archive integrity check failed: {bad_member}')
    (output.with_suffix('.zip.sha256')).write_text(sha256(output) + '  ' + output.name + '\n', encoding='ascii')
    print(f'Public release: {output.name}; {len(files)} files; {output.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT))
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='New output archive path; use a versioned name to preserve earlier releases.')
    main(parser.parse_args().output)
