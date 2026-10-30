"""Launch the submission's Streamlit app in its own working directory.

Usage: python app.py [--port 8502] [--headless]
The child process shares this terminal; Ctrl+C stops the server.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def find_python() -> Path | None:
    """Prefer the submission environment, then the caller and a local development environment."""
    candidates = [
        ROOT / '.venv/Scripts/python.exe', ROOT / '.venv/bin/python',
        Path(sys.executable),
    ]
    # A neighboring development environment supplies libraries only; the child
    # still executes this submission's source with this folder as its cwd.
    if (ROOT.parent / 'src/mask_analysis.py').is_file():
        candidates.extend([ROOT.parent / '.venv/Scripts/python.exe', ROOT.parent / '.venv/bin/python'])
    modules = ['streamlit', 'streamlit_drawable_canvas', 'cv2', 'numpy', 'pandas',
               'sklearn', 'matplotlib', 'skimage', 'plotly', 'PIL', 'joblib', 'scipy', 'openpyxl']
    probe = (
        'import importlib.util, sys; '
        f'sys.exit(not all(importlib.util.find_spec(name) is not None for name in {modules!r}))'
    )
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            result = subprocess.run(
                [str(candidate), '-I', '-c', probe], capture_output=True, timeout=15,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    return None


def main() -> int:
    """Parse launch options and run only the Streamlit entry point beside this file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8502)
    parser.add_argument('--headless', action='store_true', help='Do not open a browser.')
    parser.add_argument('--check', action='store_true', help='Check the selected Python environment without starting a server.')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    python = find_python()
    if python is None:
        print(
            'Application dependencies were not found. On Windows, run setup.bat once.\n'
            'Alternatively, create .venv and install requirements.txt as described in README.md.',
            file=sys.stderr,
        )
        return 1
    print(f'Using Python: {python}', flush=True)
    if args.check:
        print(f'Application: {ROOT / "streamlit_app.py"}')
        return 0
    command = [
        str(python), '-m', 'streamlit', 'run', str(ROOT / 'streamlit_app.py'),
        '--server.port', str(args.port),
        '--server.address', '127.0.0.1',
        '--server.headless', str(args.headless).lower(),
        '--server.showEmailPrompt', 'false',
        '--browser.gatherUsageStats', 'false',
    ]
    try:
        return subprocess.call(command, cwd=ROOT, env={**os.environ, 'PYTHONUTF8': '1'})
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
