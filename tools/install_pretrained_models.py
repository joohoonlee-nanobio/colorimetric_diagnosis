"""Install the public fitted models into the submission's own project directory."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    """Install verified pretrained artifacts; no original source checkout is needed."""
    from src.pretrained import install_pretrained_models
    from ui.config import PROJECT_DATA

    print(json.dumps(install_pretrained_models(PROJECT_DATA, ROOT / 'pretrained_models'), indent=2))


if __name__ == '__main__':
    main()
