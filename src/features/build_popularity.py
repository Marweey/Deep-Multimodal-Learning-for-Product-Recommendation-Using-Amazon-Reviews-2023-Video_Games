from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_popularity_from_train_csv(train_csv: str | Path, item_col: str = 'item_raw') -> pd.DataFrame:
    df = pd.read_csv(train_csv)
    return df.groupby(item_col).size().reset_index(name='train_freq').sort_values('train_freq', ascending=False)
