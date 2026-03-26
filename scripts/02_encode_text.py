from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from src.features.encode_text import run_text_encoding
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to data yaml')
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_text_encoding(cfg)
    print('Text embeddings saved to data/features/text/.')


if __name__ == '__main__':
    main()
