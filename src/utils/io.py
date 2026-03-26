from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import pickle
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Any:
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def save_pickle(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    with Path(path).open('rb') as f:
        return pickle.load(f)


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    items: list[dict] = []
    with Path(path).open('r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            items.append(json.loads(line))
            if limit is not None and idx + 1 >= limit:
                break
    return items


def save_dataframe(df: pd.DataFrame, preferred_path: str | Path) -> Path:
    preferred_path = Path(preferred_path)
    preferred_path.parent.mkdir(parents=True, exist_ok=True)
    if preferred_path.suffix not in {'.parquet', '.csv'}:
        preferred_path = preferred_path.with_suffix('.parquet')
    if preferred_path.suffix == '.parquet':
        try:
            df.to_parquet(preferred_path, index=False)
            return preferred_path
        except Exception:
            fallback = preferred_path.with_suffix('.csv')
            df.to_csv(fallback, index=False)
            return fallback
    df.to_csv(preferred_path, index=False)
    return preferred_path


def load_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    candidates = [path]
    if path.suffix == '.parquet':
        candidates.append(path.with_suffix('.csv'))
    elif path.suffix == '.csv':
        candidates.append(path.with_suffix('.parquet'))
    for candidate in candidates:
        if candidate.exists():
            if candidate.suffix == '.parquet':
                try:
                    return pd.read_parquet(candidate)
                except Exception:
                    continue
            if candidate.suffix == '.csv':
                return pd.read_csv(candidate)
    raise FileNotFoundError(f'Cannot find readable dataframe file near: {path}')
