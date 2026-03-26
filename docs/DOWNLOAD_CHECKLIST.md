# Download Checklist

## Canonical dataset choice
Use the **Amazon Reviews 2023 Video_Games 5-core split** so that the rerun remains comparable to the finished dev experiments.

## Required raw files
Place these files under `data/raw/`:
- `Video_Games.train.csv`
- `Video_Games.valid.csv`
- `Video_Games.test.csv`
- `meta_Video_Games.jsonl`

## Optional raw file
- `review_Video_Games.jsonl`

The main pipeline does not require `review_Video_Games.jsonl`, but it is useful for EDA and writing the report.

## File naming must match exactly
Do not rename the files unless you also edit the YAML config paths.

## Image cache
Real-image experiments will download/cache image files under:
- `data/raw/image_cache/Video_Games/`

## Full rerun docs
After placing the raw files, follow:
- `docs/HANDOFF_L40_FULL_RUN.md`
