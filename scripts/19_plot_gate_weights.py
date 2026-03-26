#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--title', default='Gate weights by bucket')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    bucket_order = []
    for b in ['0(zero_shot_items)', '1-3', '4-10', '11+']:
        if b in df['bucket'].astype(str).tolist():
            bucket_order.append(b)
    for b in df['bucket'].astype(str).tolist():
        if b not in bucket_order:
            bucket_order.append(b)
    df['bucket'] = df['bucket'].astype(str)
    df = df.set_index('bucket').reindex(bucket_order).reset_index()

    # Stacked bar
    plt.figure(figsize=(9, 5))
    x = range(len(df))
    a = df['alpha_mean'].astype(float)
    b = df['beta_mean'].astype(float)
    g = df['gamma_mean'].astype(float)
    plt.bar(x, a, label='alpha (ID)')
    plt.bar(x, b, bottom=a, label='beta (Text)')
    plt.bar(x, g, bottom=a+b, label='gamma (Image)')
    plt.xticks(list(x), df['bucket'].tolist())
    plt.xlabel('Bucket')
    plt.ylabel('Mean gate weight')
    plt.title(args.title)
    plt.legend()
    plt.tight_layout()
    out_png = outdir / 'gate_weights_stacked.png'
    plt.savefig(out_png, dpi=200)
    plt.close()

    print(f'Saved figure: {out_png}')

if __name__ == '__main__':
    main()
