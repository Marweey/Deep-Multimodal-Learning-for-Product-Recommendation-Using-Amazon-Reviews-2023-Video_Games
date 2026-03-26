# Week 4 Evaluation Runbook

## 1) Collect the overall performance table

```bash
python scripts/13_collect_results_table.py --metrics-dir outputs/video_games_dev/metrics
```

Outputs:
- `outputs/video_games_dev/analysis/overall_results.csv`
- `outputs/video_games_dev/analysis/overall_results.md`

## 2) Frequency-bucket evaluation on the current dev-subset checkpoints

Recommended buckets:
- `1-3`
- `4-10`
- `11+`

Example commands:

```bash
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_dev/checkpoints/vg_dev_8gb_Video_Games_dev_sasrec_id_20260319_195245.pt --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_dev/checkpoints/vg_dev_8gb_Video_Games_dev_sasrec_text_20260319_215002.pt --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_dev/checkpoints/vg_dev_realimg_Video_Games_dev_sasrec_text_image_20260320_022607.pt --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_dev/checkpoints/vg_dev_realimg_Video_Games_dev_pamsrec_base_20260320_165435.pt --buckets 1-3,4-10,11+
```

Outputs go to:
- `outputs/video_games_dev/analysis/*_freq_buckets.csv`
- `outputs/video_games_dev/analysis/*_freq_buckets.json`

## 3) Build the synthetic zero-shot split

```bash
python scripts/15_make_synthetic_cold_start_split.py \
  --base-data-config configs/data/video_games_dev_image_real.yaml \
  --output-data-config configs/data/video_games_dev_zero_shot.yaml \
  --zero-shot-items 500 \
  --max-train-freq 3 \
  --seed 42
```

This creates:
- `data/processed/video_games_dev_zero_shot/`
- `data/interim/video_games_dev_zero_shot/`
- `configs/data/video_games_dev_zero_shot.yaml`

No need to rerun text/image encoding. The split intentionally reuses the same feature cache.

## 4) Train selected models on the zero-shot split

Use the new data config override:

```bash
python scripts/07_run_sasrec_id.py --config configs/model/sasrec_id_safe.yaml --data-config configs/data/video_games_dev_zero_shot.yaml
python scripts/08_run_sasrec_text.py --config configs/model/sasrec_text_real.yaml --data-config configs/data/video_games_dev_zero_shot.yaml
python scripts/09_run_sasrec_text_image.py --config configs/model/sasrec_text_image_real.yaml --data-config configs/data/video_games_dev_zero_shot.yaml
python scripts/10_run_pamsrec_base.py --config configs/model/pamsrec_base_real.yaml --data-config configs/data/video_games_dev_zero_shot.yaml
```

Do **not** prioritize `PAMSRec-Full` here; the graph term did not help on the dev subset and the zero-shot story is cleaner with `PAMSRec-Base`.

## 5) Evaluate the zero-shot bucket only

After the zero-shot training runs finish, run bucket evaluation with bucket `0` on the new checkpoints:

```bash
python scripts/14_eval_frequency_buckets.py --checkpoint <new_zero_shot_checkpoint>.pt --data-config configs/data/video_games_dev_zero_shot.yaml --buckets 0
```

Repeat for:
- SASRec(ID)
- SASRec+Text
- SASRec+Text+Image
- PAMSRec-Base

## 6) Analyze gate weights by frequency bucket

```bash
python scripts/16_analyze_gate_weights.py --checkpoint outputs/video_games_dev/checkpoints/vg_dev_realimg_Video_Games_dev_pamsrec_base_20260320_165435.pt --buckets 1-3,4-10,11+
```

Outputs:
- `outputs/video_games_dev/analysis/*_gate_weights.csv`
- `outputs/video_games_dev/analysis/*_gate_weights.json`

## 7) Export case-study candidates

Example: items where `PAMSRec-Base` ranks the target in top-10, but `SASRec(ID)` ranks it below 50.

```bash
python scripts/17_make_case_study_candidates.py \
  --checkpoint-a outputs/video_games_dev/checkpoints/vg_dev_realimg_Video_Games_dev_pamsrec_base_20260320_165435.pt \
  --label-a PAMSRecBase \
  --checkpoint-b outputs/video_games_dev/checkpoints/vg_dev_8gb_Video_Games_dev_sasrec_id_20260319_195245.pt \
  --label-b SASRecID \
  --bucket 1-3 \
  --good-rank-threshold 10 \
  --bad-rank-threshold 50
```

## Expected narrative

- `PAMSRec-Base` should remain the main model.
- `PAMSRec-Full` can be reported as a negative graph-regularization result.
- Low-frequency buckets should show larger multimodal gains than high-frequency buckets.
- On synthetic zero-shot (`bucket 0`), multimodal models should degrade less than `SASRec(ID)`.
- Gate analysis should show stronger text/image weights on lower-frequency items.
