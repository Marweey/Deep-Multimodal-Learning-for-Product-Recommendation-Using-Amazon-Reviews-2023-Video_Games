from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


MODEL_PATTERNS = [
    ('pamsrec_base', 'PAMSRec-Base'),
    ('pamsrec_full', 'PAMSRec-Full'),
    ('pamsrec_w_o_graph', 'PAMSRec w/o graph'),
    ('pamsrec_w_o_gate', 'PAMSRec w/o adaptive gate'),
    ('pamsrec_w_o_text', 'PAMSRec w/o text'),
    ('pamsrec_w_o_image', 'PAMSRec w/o image'),
    ('sasrec_text_image', 'SASRec+Text+Image'),
    ('sasrec_text', 'SASRec+Text'),
    ('sasrec_id', 'SASRec(ID)'),
    ('gru4rec', 'GRU4Rec'),
    ('mostpop', 'MostPop'),
]

MODEL_ORDER = [
    'MostPop',
    'GRU4Rec',
    'SASRec(ID)',
    'SASRec+Text',
    'SASRec+Text+Image',
    'PAMSRec-Base',
    'PAMSRec-Full',
    'PAMSRec w/o text',
    'PAMSRec w/o image',
    'PAMSRec w/o adaptive gate',
    'PAMSRec w/o graph',
]


def friendly_name(path: Path) -> str:
    stem = path.stem.lower()
    for pattern, name in MODEL_PATTERNS:
        if pattern in stem:
            return name
    return path.stem


_RUN_TS_RE = re.compile(r"_20\d{6}_\d{6}$")


def normalize_run_id(path: Path) -> str:
    stem = path.stem
    stem = stem.replace('_test', '').replace('_valid_best', '').replace('_history', '')
    stem = _RUN_TS_RE.sub('', stem)
    return stem


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)



def main() -> None:
    parser = argparse.ArgumentParser(description='Collect overall valid/test results into CSV and Markdown tables.')
    parser.add_argument('--metrics-dir', default='outputs/video_games_dev/metrics', help='Directory containing *_test.json and *_valid_best.json files')
    parser.add_argument('--output-csv', default=None, help='Optional output CSV path; defaults to <metrics-dir-parent>/analysis/overall_results.csv')
    parser.add_argument('--output-md', default=None, help='Optional output Markdown path; defaults to <metrics-dir-parent>/analysis/overall_results.md')
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    analysis_dir = metrics_dir.parent / 'analysis'
    out_csv = Path(args.output_csv) if args.output_csv else analysis_dir / 'overall_results.csv'
    out_md = Path(args.output_md) if args.output_md else analysis_dir / 'overall_results.md'
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    tests = sorted(metrics_dir.glob('*_test.json'))
    valids = {normalize_run_id(p): p for p in metrics_dir.glob('*_valid_best.json')}

    rows: list[dict[str, Any]] = []
    for test_path in tests:
        run_id = normalize_run_id(test_path)
        test_payload = load_json(test_path)
        valid_payload = load_json(valids[run_id]) if run_id in valids else {}

        rows.append(
            {
                'model': friendly_name(test_path),
                'run_id': run_id,
                'valid_recall@10': valid_payload.get('recall@10'),
                'valid_ndcg@10': valid_payload.get('ndcg@10'),
                'test_recall@10': test_payload.get('recall@10'),
                'test_ndcg@10': test_payload.get('ndcg@10'),
                'best_epoch': test_payload.get('best_epoch', valid_payload.get('best_epoch')),
                'num_users': test_payload.get('num_users'),
            }
        )

    if not rows:
        raise FileNotFoundError(f'No *_test.json files found in {metrics_dir}')

    df = pd.DataFrame(rows)
    df['model_order'] = df['model'].map({name: i for i, name in enumerate(MODEL_ORDER)}).fillna(999)
    df = df.sort_values(['model_order', 'model', 'run_id']).drop(columns=['model_order'])
    df.to_csv(out_csv, index=False)

    md = [
        '# Overall Results',
        '',
        '| Model | Valid Recall@10 | Valid NDCG@10 | Test Recall@10 | Test NDCG@10 | Best Epoch |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for _, row in df.iterrows():
        md.append(
            '| {model} | {vr:.4f} | {vn:.4f} | {tr:.4f} | {tn:.4f} | {be} |'.format(
                model=row['model'],
                vr=float(row['valid_recall@10']) if pd.notna(row['valid_recall@10']) else float('nan'),
                vn=float(row['valid_ndcg@10']) if pd.notna(row['valid_ndcg@10']) else float('nan'),
                tr=float(row['test_recall@10']) if pd.notna(row['test_recall@10']) else float('nan'),
                tn=float(row['test_ndcg@10']) if pd.notna(row['test_ndcg@10']) else float('nan'),
                be=int(row['best_epoch']) if pd.notna(row['best_epoch']) else -1,
            )
        )
    out_md.write_text('\n'.join(md), encoding='utf-8')

    print(f'Saved CSV: {out_csv}')
    print(f'Saved Markdown: {out_md}')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
