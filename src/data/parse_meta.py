from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import pandas as pd


ITEM_KEYS = ['parent_asin', 'asin', 'item_id', 'parentAsin']


def first_non_empty(record: dict, keys: list[str]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, '', [], {}):
            return record[key]
    return None


def flatten_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, dict):
        texts: list[str] = []
        for v in value.values():
            texts.extend(flatten_strings(v))
        return texts
    if isinstance(value, list):
        texts: list[str] = []
        for v in value:
            texts.extend(flatten_strings(v))
        return texts
    return []


def extract_image_ref(record: dict) -> str | None:
    image_candidates = [
        'main_image',
        'images',
        'image',
        'imageURLHighRes',
        'imageURL',
        'large',
        'hi_res',
    ]
    for key in image_candidates:
        if key not in record:
            continue
        values = flatten_strings(record[key])
        for v in values:
            if v:
                return v
    return None


def parse_meta_jsonl(meta_path: str | Path, item2id: dict[str, int] | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    meta_path = Path(meta_path)
    with meta_path.open('r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            item_raw = first_non_empty(record, ITEM_KEYS)
            if item_raw is None:
                continue
            item_raw = str(item_raw)
            if item2id is not None and item_raw not in item2id:
                continue

            title = ' '.join(flatten_strings(record.get('title')))
            features = ' '.join(flatten_strings(record.get('features')))
            description = ' '.join(flatten_strings(record.get('description')))
            text_parts = [p.strip() for p in [title, features, description] if p and str(p).strip()]
            text = ' [SEP] '.join(text_parts)
            image_ref = extract_image_ref(record)

            rows.append({
                'item_raw': item_raw,
                'item_id': item2id.get(item_raw) if item2id else None,
                'title': title,
                'features': features,
                'description': description,
                'text': text,
                'image_ref': image_ref,
                'has_text': int(bool(text)),
                'has_image': int(bool(image_ref)),
                'text_length': len(text.split()) if text else 0,
            })

    df = pd.DataFrame(rows)
    if not df.empty and 'item_id' in df.columns:
        df = df.sort_values(['item_id', 'item_raw'], na_position='last').drop_duplicates('item_raw', keep='first')
    return df
