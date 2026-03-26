from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train.train_pamsrec import run_pamsrec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/model/pamsrec_base_real.yaml', help='Path to model config yaml')
    parser.add_argument('--data-config', default=None, help='Optional override for data config yaml')
    parser.add_argument('--device', default=None, help='Optional device override, e.g. cuda or cpu')
    args = parser.parse_args()
    result = run_pamsrec(args.config, data_config_override=args.data_config, device=args.device)
    print(result)


if __name__ == '__main__':
    main()
