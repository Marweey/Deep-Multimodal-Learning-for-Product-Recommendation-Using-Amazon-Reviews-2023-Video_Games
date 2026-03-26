from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train.train_pamsrec import run_pamsrec

DEFAULT_CONFIGS = [
    'configs/ablation/w_o_text_real.yaml',
    'configs/ablation/w_o_image_real.yaml',
    'configs/ablation/w_o_gate_real.yaml',
    'configs/ablation/w_o_graph_real.yaml',
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--configs', nargs='*', default=DEFAULT_CONFIGS, help='One or more ablation config yaml files')
    parser.add_argument('--data-config', default=None, help='Optional override for data config yaml')
    parser.add_argument('--device', default=None, help='Optional device override, e.g. cuda or cpu')
    args = parser.parse_args()
    results = []
    for cfg in args.configs:
        print(f'===== Running ablation: {cfg} =====')
        results.append(run_pamsrec(cfg, data_config_override=args.data_config, device=args.device))
    print(results)


if __name__ == '__main__':
    main()
