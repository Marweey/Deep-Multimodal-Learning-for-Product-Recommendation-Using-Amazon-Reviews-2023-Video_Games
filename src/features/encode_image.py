from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, ImageFile
from tqdm.auto import tqdm

from src.utils.io import ensure_dir, load_dataframe, save_dataframe, save_json

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
DEFAULT_PRETRAINED_BY_MODEL = {
    'ViT-B-32': ['laion2b_s34b_b79k', 'openai'],
    'ViT-B-16': ['laion2b_s34b_b88k', 'openai'],
    'RN50': ['openai'],
}


def _deduplicate_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _looks_like_remote_image(ref: str) -> bool:
    try:
        parsed = urlparse(str(ref).strip())
    except Exception:
        return False
    return parsed.scheme in {'http', 'https'} and bool(parsed.netloc)


def _looks_like_local_image(ref: str) -> bool:
    value = str(ref).strip()
    if not value:
        return False
    if value.startswith('file://'):
        return True
    suffix = Path(value).suffix.lower()
    return suffix in IMAGE_EXTENSIONS


def _is_image_reference(ref: str) -> bool:
    return _looks_like_remote_image(ref) or _looks_like_local_image(ref)


def _iter_image_refs(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        return [value] if _is_image_reference(value) else []
    if isinstance(value, (int, float)):
        return []
    if isinstance(value, dict):
        priority_keys = ['hi_res', 'large', 'thumb', 'image', 'url', 'link', 'imageURLHighRes', 'imageURL']
        refs: list[str] = []
        for key in priority_keys:
            if key in value:
                refs.extend(_iter_image_refs(value[key]))
        for key, nested in value.items():
            if key in priority_keys:
                continue
            refs.extend(_iter_image_refs(nested))
        return _deduplicate_keep_order(refs)
    if isinstance(value, list):
        refs: list[str] = []
        ordered = value
        if all(isinstance(x, dict) for x in value):
            def rank_image_dict(d: dict[str, Any]) -> tuple[int, int]:
                variant = str(d.get('variant') or d.get('image_variant') or '').strip().lower()
                is_main = 0 if 'main' in variant else 1
                has_hi_res = 0 if any(k in d for k in ('hi_res', 'large', 'imageURLHighRes')) else 1
                return is_main, has_hi_res
            ordered = sorted(value, key=rank_image_dict)
        for nested in ordered:
            refs.extend(_iter_image_refs(nested))
        return _deduplicate_keep_order(refs)
    return []


def _extract_best_image_ref_from_record(record: dict[str, Any]) -> str | None:
    if 'main_image' in record:
        refs = _iter_image_refs(record.get('main_image'))
        if refs:
            return refs[0]
    if 'images' in record:
        refs = _iter_image_refs(record.get('images'))
        if refs:
            return refs[0]
    for key in ['image', 'imageURLHighRes', 'imageURL', 'large', 'hi_res']:
        refs = _iter_image_refs(record.get(key))
        if refs:
            return refs[0]
    return None


def _load_item2id(path: Path) -> dict[str, int]:
    with path.open('r', encoding='utf-8') as f:
        raw = json.load(f)
    return {str(k): int(v) for k, v in raw.items()}


def _build_image_ref_table(cfg: dict[str, Any], item2id: dict[str, int]) -> pd.DataFrame:
    data_cfg = cfg['data']
    interim_dir = Path(data_cfg['interim_dir'])
    meta_jsonl = Path(data_cfg['meta_jsonl'])
    meta_path = interim_dir / 'item_meta_clean.parquet'

    rows: dict[int, dict[str, Any]] = {}
    if meta_path.exists():
        meta_df = load_dataframe(meta_path)
        if not meta_df.empty and {'item_id', 'item_raw'}.issubset(meta_df.columns):
            for _, row in meta_df.iterrows():
                item_id = int(row.get('item_id') or 0)
                if item_id <= 0:
                    continue
                image_ref = str(row.get('image_ref') or '').strip()
                if image_ref and _is_image_reference(image_ref):
                    rows[item_id] = {
                        'item_id': item_id,
                        'item_raw': str(row.get('item_raw')),
                        'image_ref': image_ref,
                        'ref_source': 'item_meta_clean',
                    }

    missing_item_raws = {item_raw for item_raw, item_id in item2id.items() if item_id not in rows}
    if missing_item_raws and meta_jsonl.exists():
        with meta_jsonl.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                item_raw = None
                for key in ('parent_asin', 'asin', 'item_id', 'parentAsin'):
                    value = record.get(key)
                    if value not in (None, '', [], {}):
                        item_raw = str(value)
                        break
                if not item_raw or item_raw not in missing_item_raws:
                    continue
                image_ref = _extract_best_image_ref_from_record(record)
                if image_ref:
                    item_id = item2id[item_raw]
                    rows[item_id] = {
                        'item_id': item_id,
                        'item_raw': item_raw,
                        'image_ref': image_ref,
                        'ref_source': 'raw_meta_jsonl',
                    }
                    missing_item_raws.remove(item_raw)
                if not missing_item_raws:
                    break

    ref_df = pd.DataFrame(rows.values())
    if ref_df.empty:
        return pd.DataFrame(columns=['item_id', 'item_raw', 'image_ref', 'ref_source'])
    return ref_df.sort_values('item_id').reset_index(drop=True)


def _resolve_cache_path(cache_dir: Path, item_id: int, image_ref: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(image_ref.encode('utf-8')).hexdigest()[:12]
    suffix = Path(urlparse(image_ref).path).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        suffix = '.img'
    return cache_dir / f'{item_id}_{digest}{suffix}'


def _download_or_locate_image(
    item_id: int,
    image_ref: str,
    cache_dir: Path,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        'item_id': int(item_id),
        'image_ref': image_ref,
        'cache_path': None,
        'download_ok': False,
        'download_status': 'missing',
        'download_error': None,
        'used_cached_file': False,
    }
    image_ref = str(image_ref).strip()
    if not image_ref:
        result['download_status'] = 'missing_ref'
        return result

    if image_ref.startswith('file://'):
        local_path = Path(image_ref.replace('file://', '', 1))
        if local_path.exists():
            result['cache_path'] = str(local_path.resolve())
            result['download_ok'] = True
            result['download_status'] = 'local_file'
        else:
            result['download_status'] = 'local_missing'
            result['download_error'] = f'Local file not found: {local_path}'
        return result

    local_path = Path(image_ref)
    if local_path.exists() and local_path.is_file():
        result['cache_path'] = str(local_path.resolve())
        result['download_ok'] = True
        result['download_status'] = 'local_file'
        return result

    if not _looks_like_remote_image(image_ref):
        result['download_status'] = 'unsupported_ref'
        result['download_error'] = f'Unsupported image reference: {image_ref}'
        return result

    cache_path = _resolve_cache_path(cache_dir, item_id=item_id, image_ref=image_ref)
    result['cache_path'] = str(cache_path)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        result['download_ok'] = True
        result['download_status'] = 'cached'
        result['used_cached_file'] = True
        return result

    headers = {'User-Agent': 'Mozilla/5.0 (PAMSRec image encoder)'}
    last_error: str | None = None
    for attempt in range(1, retries + 2):
        try:
            response = requests.get(image_ref, timeout=timeout, headers=headers)
            response.raise_for_status()
            image_bytes = response.content
            with Image.open(BytesIO(image_bytes)) as image:
                image.convert('RGB')
            cache_path.write_bytes(image_bytes)
            result['download_ok'] = True
            result['download_status'] = 'downloaded'
            result['download_error'] = None
            return result
        except Exception as exc:  # pragma: no cover - depends on network
            last_error = f'attempt {attempt}: {exc}'
    result['download_status'] = 'download_failed'
    result['download_error'] = last_error
    return result


def _load_openclip_encoder(model_name: str, preferred_pretrained: str | None, device: torch.device):
    try:
        import open_clip
    except Exception as exc:  # pragma: no cover
        raise RuntimeError('open_clip_torch 未安装或导入失败。') from exc

    candidates: list[str] = []
    if preferred_pretrained:
        candidates.append(preferred_pretrained)
    candidates.extend(DEFAULT_PRETRAINED_BY_MODEL.get(model_name, ['openai']))
    candidates = _deduplicate_keep_order([c for c in candidates if c])

    last_exc: Exception | None = None
    for pretrained_tag in candidates:
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_tag)
            model = model.to(device)
            model.eval()
            emb_dim = int(getattr(model.visual, 'output_dim', 512))
            return model, preprocess, pretrained_tag, emb_dim
        except Exception as exc:  # pragma: no cover - depends on local env and weights
            last_exc = exc
    raise RuntimeError(
        f'无法加载 open_clip 图像编码器: model={model_name}, tried_pretrained={candidates}'
    ) from last_exc


def _encode_images(
    model: Any,
    preprocess: Any,
    device: torch.device,
    batch_size: int,
    mixed_precision: bool,
    manifest_df: pd.DataFrame,
    num_items: int,
    emb_dim: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    emb = np.zeros((num_items + 1, emb_dim), dtype=np.float32)
    mask = np.zeros((num_items + 1,), dtype=np.int64)
    manifest_df = manifest_df.copy()
    manifest_df['encoded_ok'] = False
    manifest_df['encode_error'] = None

    ready_df = manifest_df[manifest_df['download_ok']].copy()
    if ready_df.empty:
        return emb, mask, manifest_df

    amp_enabled = bool(mixed_precision) and device.type == 'cuda'
    ready_df = ready_df.sort_values('item_id').reset_index(drop=True)

    for start in tqdm(range(0, len(ready_df), batch_size), desc='Encoding image batches'):
        batch_rows = ready_df.iloc[start : start + batch_size]
        batch_tensors: list[torch.Tensor] = []
        batch_indices: list[int] = []
        batch_item_ids: list[int] = []

        for idx, row in batch_rows.iterrows():
            cache_path = Path(str(row['cache_path']))
            try:
                with Image.open(cache_path) as image:
                    image = image.convert('RGB')
                    tensor = preprocess(image)
                batch_tensors.append(tensor)
                batch_indices.append(int(idx))
                batch_item_ids.append(int(row['item_id']))
            except Exception as exc:
                manifest_df.at[idx, 'encode_error'] = str(exc)

        if not batch_tensors:
            continue

        inputs = torch.stack(batch_tensors, dim=0).to(device)
        with torch.no_grad():
            with torch.autocast(device_type='cuda', enabled=amp_enabled):
                image_features = model.encode_image(inputs)
            image_features = image_features.float()
            image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        vectors = image_features.detach().cpu().numpy().astype(np.float32, copy=False)
        for manifest_idx, item_id, vec in zip(batch_indices, batch_item_ids, vectors):
            emb[item_id] = vec
            mask[item_id] = 1
            manifest_df.at[manifest_idx, 'encoded_ok'] = True
            manifest_df.at[manifest_idx, 'encode_error'] = None

    return emb, mask, manifest_df


def run_image_encoding(cfg: dict[str, Any]) -> None:
    data_cfg = cfg['data']
    feat_cfg = cfg['features']
    processed_dir = Path(data_cfg['processed_dir'])
    interim_dir = ensure_dir(Path(data_cfg['interim_dir']))
    out_dir = ensure_dir(Path(data_cfg['features_dir']) / 'image')
    cache_dir = ensure_dir(Path(data_cfg['image_cache_dir']))

    item2id_path = processed_dir / 'item2id.json'
    if not item2id_path.exists():
        raise FileNotFoundError(f'请先运行 01_build_processed_data.py，缺少: {item2id_path}')
    item2id = _load_item2id(item2id_path)
    num_items = max(item2id.values()) if item2id else 0

    ref_df = _build_image_ref_table(cfg, item2id=item2id)
    if ref_df.empty:
        raise RuntimeError('没有找到可用的图片引用。请检查 meta 文件或 image_ref 解析逻辑。')

    max_items = feat_cfg.get('image_max_items')
    if max_items:
        ref_df = ref_df.head(int(max_items)).copy()

    timeout = int(feat_cfg.get('image_download_timeout', 20))
    retries = int(feat_cfg.get('image_download_retries', 2))
    download_workers = max(1, int(feat_cfg.get('image_download_workers', 8)))

    download_rows: list[dict[str, Any]] = []
    futures = []
    with ThreadPoolExecutor(max_workers=download_workers) as executor:
        for _, row in ref_df.iterrows():
            futures.append(
                executor.submit(
                    _download_or_locate_image,
                    int(row['item_id']),
                    str(row['image_ref']),
                    cache_dir,
                    timeout,
                    retries,
                )
            )
        for future in tqdm(as_completed(futures), total=len(futures), desc='Downloading/caching images'):
            download_rows.append(future.result())

    manifest_df = ref_df.merge(pd.DataFrame(download_rows), on=['item_id', 'image_ref'], how='left')
    manifest_df = manifest_df.sort_values('item_id').reset_index(drop=True)

    device_name = feat_cfg.get('image_device', 'auto')
    if device_name == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_name)

    model_name = str(feat_cfg.get('image_encoder', 'ViT-B-32'))
    preferred_pretrained = feat_cfg.get('image_encoder_pretrained')
    model, preprocess, used_pretrained, emb_dim = _load_openclip_encoder(
        model_name=model_name,
        preferred_pretrained=preferred_pretrained,
        device=device,
    )

    batch_size = int(feat_cfg.get('image_batch_size', 32))
    mixed_precision = bool(feat_cfg.get('image_mixed_precision', True))
    emb, mask, manifest_df = _encode_images(
        model=model,
        preprocess=preprocess,
        device=device,
        batch_size=batch_size,
        mixed_precision=mixed_precision,
        manifest_df=manifest_df,
        num_items=num_items,
        emb_dim=emb_dim,
    )

    np.save(out_dir / 'item_image_emb.npy', emb)
    np.save(out_dir / 'item_image_mask.npy', mask)

    manifest_path = save_dataframe(manifest_df, interim_dir / 'image_manifest.parquet')
    stats = {
        'encoder_name': model_name,
        'pretrained_tag': used_pretrained,
        'device': str(device),
        'embedding_dim': int(emb_dim),
        'num_items_plus_pad': int(num_items + 1),
        'num_items_with_image_ref': int(len(ref_df)),
        'num_download_ok': int(manifest_df['download_ok'].fillna(False).sum()),
        'num_encoded_ok': int(mask.sum()),
        'image_ref_coverage_over_items': float(len(ref_df) / max(num_items, 1)),
        'encoded_coverage_over_items': float(mask.sum() / max(num_items, 1)),
        'manifest_path': str(manifest_path),
        'note': '正式版 image cache：使用 CLIP/open_clip 对 MAIN/first available image 做离线编码。',
    }
    save_json(stats, out_dir / 'image_encoder_info.json')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
