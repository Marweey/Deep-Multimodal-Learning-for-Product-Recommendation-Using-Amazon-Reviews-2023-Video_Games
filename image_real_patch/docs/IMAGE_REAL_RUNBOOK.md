# Real image experiment runbook (formal/report-ready)

This patch upgrades the image branch from placeholder zero vectors to real CLIP image embeddings.

## Files to replace / add

- `src/features/encode_image.py`
- `src/data/feature_store.py`
- `src/models/fusion.py`
- `scripts/03_encode_image.py`
- `configs/data/video_games_dev_image_real.yaml`
- `configs/model/sasrec_text_real.yaml`
- `configs/model/sasrec_text_image_real.yaml`

## Why this patch matters

- Uses `MAIN / first available image` from Amazon metadata.
- Downloads images to `data/raw/image_cache/Video_Games/` and reuses cache on reruns.
- Encodes images with `open_clip` (`ViT-B-32`) and saves real `item_image_emb.npy`.
- Saves `image_manifest.parquet` and `image_encoder_info.json` so you can report image coverage.
- Prevents missing text/image from contributing a constant bias vector in the fusion layer.

## Exact commands

From the project root:

```bash
python scripts/03_encode_image.py --config configs/data/video_games_dev_image_real.yaml
```

After the image cache finishes, rerun the text baseline and the text+image baseline under the same patched codebase for a fair table:

```bash
python scripts/08_run_sasrec_text.py --config configs/model/sasrec_text_real.yaml
python scripts/09_run_sasrec_text_image.py --config configs/model/sasrec_text_image_real.yaml
```

## Files you should check afterwards

- `data/features/video_games_dev/image/item_image_emb.npy`
- `data/features/video_games_dev/image/item_image_mask.npy`
- `data/features/video_games_dev/image/image_encoder_info.json`
- `data/interim/video_games_dev/image_manifest.parquet`

## Report-ready sanity checks

1. `image_encoder_info.json` should show a non-zero `num_encoded_ok`.
2. `encoded_coverage_over_items` should be clearly above zero.
3. `SASRec+Text+Image` should run without `NaN` and produce checkpoint / history / test metrics.
4. For the final table, compare the rerun `SASRec+Text` and `SASRec+Text+Image` results under this patched codebase.
