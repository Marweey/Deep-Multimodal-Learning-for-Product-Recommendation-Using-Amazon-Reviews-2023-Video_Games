from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, parquet_path: str | Path, max_seq_len: int) -> None:
        from src.utils.io import load_dataframe
        self.df = load_dataframe(parquet_path)
        self.max_seq_len = max_seq_len

    @staticmethod
    def _parse_list(value: Any) -> list[int]:
        if isinstance(value, list):
            return [int(x) for x in value]
        if isinstance(value, str):
            return [int(x) for x in json.loads(value)]
        return []

    def _right_pad(self, values: list[int], pad_value: int = 0) -> list[int]:
        values = values[-self.max_seq_len :]
        if len(values) < self.max_seq_len:
            values = values + [pad_value] * (self.max_seq_len - len(values))
        return values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        items = self._right_pad(self._parse_list(row['prefix_item_ids']), 0)
        ratings = self._right_pad(self._parse_list(row['prefix_ratings']), 0)
        gaps = self._right_pad(self._parse_list(row['prefix_timegap_bucket_ids']), 0)
        seq_len = int(min(int(row['seq_len']), self.max_seq_len))
        return {
            'user_id': torch.tensor(int(row['user_id']), dtype=torch.long),
            'prefix_item_ids': torch.tensor(items, dtype=torch.long),
            'prefix_ratings': torch.tensor(ratings, dtype=torch.long),
            'prefix_timegap_bucket_ids': torch.tensor(gaps, dtype=torch.long),
            'seq_len': torch.tensor(seq_len, dtype=torch.long),
            'target_item_id': torch.tensor(int(row['target_item_id']), dtype=torch.long),
        }
