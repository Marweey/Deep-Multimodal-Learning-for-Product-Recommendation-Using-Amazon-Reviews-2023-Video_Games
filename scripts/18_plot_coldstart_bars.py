#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def load_one(path: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize expected column names
    cols = {c.lower(): c for c in df.columns}
    bucket_col = cols.get('bucket', 'bucket')
    recall_col = None
    ndcg_col = None
    count_col = None
    for c in df.columns:
        cl = c.lower()
        if 'recall' in cl:
            recall_col = c
        if 'ndcg' in cl:
            ndcg_col = c
        if cl in ('count', 'count_items', 'num_items', 'num_rows'):
            count_col = c
    out = pd.DataFrame({
        'bucket': df[bucket_col].astype(str),
        'recall@10': df[recall_col].astype(float),
        'ndcg@10': df[ndcg_col].astype(float),
        'model': label,
    })
    if count_col:
        out['count'] = df[count_col]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', action='append', required=True,
                    help='format: LABEL=path/to/file.csv ; repeat this arg')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--title-prefix', default='Cold-start buckets')
    args = ap.parse_args()

    frames = []
    for spec in args.csv:
        if '=' not in spec:
            raise ValueError(f'Bad --csv spec: {spec}')
        label, path = spec.split('=', 1)
        frames.append(load_one(path, label))
    df = pd.concat(frames, ignore_index=True)

    # bucket order
    def bucket_key(x: str):
        x = str(x)
        if x.startswith('0'):
            return 0
        if x == '1-3':
            return 1
        if x == '4-10':
            return 2
        if x == '11+':
            return 3
        return 99
    bucket_order = sorted(df['bucket'].unique(), key=bucket_key)
    model_order = list(dict.fromkeys(df['model'].tolist()))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    merged_csv = outdir / 'coldstart_bucket_merged.csv'
    df.to_csv(merged_csv, index=False)

    # Recall plot
    plt.figure(figsize=(10, 5))
    x = range(len(bucket_order))
    width = 0.8 / max(len(model_order), 1)
    for i, model in enumerate(model_order):
        sub = df[df['model'] == model].set_index('bucket').reindex(bucket_order)
        xs = [j - 0.4 + width/2 + i*width for j in x]
        plt.bar(xs, sub['recall@10'].fillna(0), width=width, label=model)
    plt.xticks(list(x), bucket_order)
    plt.xlabel('Train-frequency bucket')
    plt.ylabel('Recall@10')
    plt.title(f'{args.title_prefix} - Recall@10')
    plt.legend()
    plt.tight_layout()
    recall_png = outdir / 'coldstart_bucket_recall10.png'
    plt.savefig(recall_png, dpi=200)
    plt.close()

    # NDCG plot
    plt.figure(figsize=(10, 5))
    for i, model in enumerate(model_order):
        sub = df[df['model'] == model].set_index('bucket').reindex(bucket_order)
        xs = [j - 0.4 + width/2 + i*width for j in x]
        plt.bar(xs, sub['ndcg@10'].fillna(0), width=width, label=model)
    plt.xticks(list(x), bucket_order)
    plt.xlabel('Train-frequency bucket')
    plt.ylabel('NDCG@10')
    plt.title(f'{args.title_prefix} - NDCG@10')
    plt.legend()
    plt.tight_layout()
    ndcg_png = outdir / 'coldstart_bucket_ndcg10.png'
    plt.savefig(ndcg_png, dpi=200)
    plt.close()

    print(f'Saved merged CSV: {merged_csv}')
    print(f'Saved figure: {recall_png}')
    print(f'Saved figure: {ndcg_png}')

if __name__ == '__main__':
    main()
