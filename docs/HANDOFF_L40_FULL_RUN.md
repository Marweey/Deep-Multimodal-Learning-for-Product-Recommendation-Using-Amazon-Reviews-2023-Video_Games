# Full Video_Games Rerun Guide (NVIDIA L40 46GB)

This guide is written for handing the project to a teammate who will rerun the experiment on a larger GPU platform using the **full Amazon Reviews 2023 Video_Games 5-core split**.

The goal is **not** to improvise new code. The goal is to rerun the exact project logic already validated on the dev subset, then stop at specific checkpoints so results can be checked quickly.

---

## 0. Before starting
Use **this audited repo**, not the old starter zip.

### Data files required
Put the following files under `data/raw/`:
- `Video_Games.train.csv`
- `Video_Games.valid.csv`
- `Video_Games.test.csv`
- `meta_Video_Games.jsonl`
- `review_Video_Games.jsonl` (optional; not required by the main pipeline)

### Hardware assumption
- GPU: NVIDIA L40 (~46 GB available)
- Enough disk space for:
  - raw CSV/JSONL
  - image cache download directory
  - encoded `.npy` feature files
  - checkpoints / logs / metrics

---

## 1. Environment setup

### 1.1 Create a clean environment
```bash
python -m venv .venv
source .venv/bin/activate   # Linux / bash
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

### 1.2 Install CUDA-enabled PyTorch
Use the platform-approved CUDA build of PyTorch. The exact install command may vary by cluster image. After installing, verify it: 
```bash
python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
PY
```

### 1.3 Install runtime dependencies
Preferred:
```bash
pip install -r requirements_runtime_min.txt
```
If the platform can reproduce the original environment exactly, you may also use:
```bash
pip install -r requirements.txt
```

### 1.4 Run environment check
```bash
python scripts/00_env_check.py
```

### STOP-AND-FEEDBACK checkpoint A
Send back the full output of `00_env_check.py` if:
- `torch.cuda.is_available()` is `False`
- `sentence_transformers`, `open_clip`, or `transformers` fail to import
- GPU memory reported is much smaller than expected

---

## 2. Verify raw data placement
```bash
python scripts/00_check_raw_data.py --config configs/data/video_games_full_l40.yaml
```

### Expected
You should see:
- train / valid / test row counts
- user and item counts for each split
- meta preview
- text coverage / image coverage close to what the website provides

### STOP-AND-FEEDBACK checkpoint B
Send back:
- the 3 split row counts
- `meta rows`
- `text coverage`
- `image coverage`

Stop immediately if:
- any split file is empty
- the script cannot infer the user/item/timestamp columns
- meta coverage looks absurdly low

---

## 3. Build processed data on the full dataset
```bash
python scripts/01_build_processed_data.py --config configs/data/video_games_full_l40.yaml
```

### Expected files
Under `data/processed/video_games_full/` you should get at least:
- `train_samples.parquet`
- `valid_samples.parquet`
- `test_samples.parquet`
- `user2id.json` / `item2id.json`
- `id2user.json` / `id2item.json`
- `item_popularity.csv`
- `item_modality_flags.csv`
- `user_seen_items.pkl`
- `eda_summary.json`

### What to inspect
Open `data/processed/video_games_full/eda_summary.json`.
Check:
- `num_train_rows`
- `num_valid_rows`
- `num_test_rows`
- `num_users`
- `num_items_train`
- `avg_train_seq_len`
- `text_coverage`
- `image_coverage`

### STOP-AND-FEEDBACK checkpoint C
Send back the full `eda_summary.json`.
Stop immediately if:
- any of the three sample parquet files is missing
- `num_train_rows` is unexpectedly tiny
- `avg_train_seq_len` is suspiciously close to 1
- `text_coverage` / `image_coverage` is near 0

---

## 4. Encode text features
```bash
python scripts/02_encode_text.py --config configs/data/video_games_full_l40.yaml
```

### Expected files
Under `data/features/video_games_full/text/`:
- `item_text_emb.npy`
- `item_text_mask.npy`
- `text_encoder_info.json`

### STOP-AND-FEEDBACK checkpoint D
Send back `text_encoder_info.json`.
Stop if:
- output files are missing
- embedding dimension is unexpected
- encoding aborts due to out-of-memory or model download failures

---

## 5. Encode real image features
This can be the slowest preprocessing step because it may download and cache images before CLIP encoding.

```bash
python scripts/03_encode_image.py --config configs/data/video_games_full_l40.yaml
```

### Expected files
Under `data/features/video_games_full/image/`:
- `item_image_emb.npy`
- `item_image_mask.npy`
- `image_encoder_info.json`

Under `data/interim/video_games_full/` you should also see an image manifest parquet.

### Important note
This step should use **real images**, not zero vectors, because the final full rerun is supposed to be the formal image experiment.

### STOP-AND-FEEDBACK checkpoint E
Send back the full `image_encoder_info.json`.
Stop if:
- coverage is far lower than expected
- downloads fail massively
- CLIP encoding repeatedly OOMs

If needed, the first adjustment is usually:
- reduce `image_batch_size` from `64` to `32` in `configs/data/video_games_full_l40.yaml`

---

## 6. Build graph neighbors
```bash
python scripts/04_build_graph.py --config configs/data/video_games_full_l40.yaml
```

### Expected files
Under `data/features/video_games_full/graph/`:
- `item_neighbors.npy`
- `item_neighbor_weights.npy`
- `graph_stats.json`

### STOP-AND-FEEDBACK checkpoint F
Send back `graph_stats.json`.
Stop if:
- graph files are missing
- all neighbor weights are effectively zero

---

## 7. Run the baseline ladder
Run these in order. Do **not** skip ahead before checking outputs.

### 7.1 MostPop
```bash
python scripts/05_run_mostpop.py --config configs/data/video_games_full_l40.yaml --split test
```
Expected: one JSON under `outputs/video_games_full/metrics/mostpop_test.json`.

### 7.2 GRU4Rec
```bash
python scripts/06_run_gru4rec.py --config configs/model/gru4rec_full_l40.yaml
```

### 7.3 SASRec(ID)
```bash
python scripts/07_run_sasrec_id.py --config configs/model/sasrec_id_full_l40.yaml
```

### STOP-AND-FEEDBACK checkpoint G
After these three runs, send back:
- `mostpop_test.json`
- the final `Test metrics` block from GRU4Rec
- the final `Test metrics` block from SASRec(ID)

Stop immediately if:
- SASRec(ID) shows NaN
- SASRec(ID) gives absurd near-perfect metrics
- checkpoints are not being saved

---

## 8. Run multimodal baselines
### 8.1 SASRec + Text
```bash
python scripts/08_run_sasrec_text.py --config configs/model/sasrec_text_full_l40.yaml
```

### 8.2 SASRec + Text + Image
```bash
python scripts/09_run_sasrec_text_image.py --config configs/model/sasrec_text_image_full_l40.yaml
```

### STOP-AND-FEEDBACK checkpoint H
Send back both final `Test metrics` blocks.
Expected qualitative trend:
- `SASRec+Text` should usually improve over `SASRec(ID)`
- `SASRec+Text+Image` may be close to or slightly above `SASRec+Text`; exact ordering can vary

Stop if:
- either run crashes due to missing text/image features
- image model performs worse because image features were not actually encoded

---

## 9. Run PAMSRec
### 9.1 PAMSRec-Base (main model)
```bash
python scripts/10_run_pamsrec_base.py --config configs/model/pamsrec_base_full_l40.yaml
```

### 9.2 PAMSRec-Full (graph regularization on)
```bash
python scripts/11_run_pamsrec_full.py --config configs/model/pamsrec_full_l40.yaml
```

### STOP-AND-FEEDBACK checkpoint I
Send back the final `Test metrics` blocks for both models.
Interpretation rule:
- `PAMSRec-Base` is the main result
- if `PAMSRec-Full` does not beat Base, that is acceptable and should be reported as a negative graph result

---

## 10. Run ablations
```bash
python scripts/12_run_ablations.py --configs \
  configs/ablation/w_o_text_full_l40.yaml \
  configs/ablation/w_o_image_full_l40.yaml \
  configs/ablation/w_o_gate_full_l40.yaml \
  configs/ablation/w_o_graph_full_l40.yaml
```

### STOP-AND-FEEDBACK checkpoint J
Send back the 4 ablation `Test metrics` blocks.
Expected interpretation:
- `w/o text`, `w/o image`, `w/o gate` should ideally all be worse than `PAMSRec-Base`
- `w/o graph` may match or even beat `PAMSRec-Full`

---

## 11. Collect overall result tables
Always specify outputs explicitly so dev and zero-shot tables do not overwrite one another.

```bash
python scripts/13_collect_results_table.py \
  --metrics-dir outputs/video_games_full/metrics \
  --output-csv outputs/video_games_full/analysis/overall_results_full.csv \
  --output-md outputs/video_games_full/analysis/overall_results_full.md
```

### STOP-AND-FEEDBACK checkpoint K
Send back `overall_results_full.csv`.

---

## 12. Natural cold-start bucket evaluation
Use the four key models only:
- SASRec(ID)
- SASRec+Text
- SASRec+Text+Image
- PAMSRec-Base

Example commands:
```bash
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_full/checkpoints/<sasrec_id_checkpoint>.pt --data-config configs/data/video_games_full_l40.yaml --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_full/checkpoints/<sasrec_text_checkpoint>.pt --data-config configs/data/video_games_full_l40.yaml --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_full/checkpoints/<sasrec_text_image_checkpoint>.pt --data-config configs/data/video_games_full_l40.yaml --buckets 1-3,4-10,11+
python scripts/14_eval_frequency_buckets.py --checkpoint outputs/video_games_full/checkpoints/<pamsrec_base_checkpoint>.pt --data-config configs/data/video_games_full_l40.yaml --buckets 1-3,4-10,11+
```

### STOP-AND-FEEDBACK checkpoint L
Send back the 4 bucket CSV files.

---

## 13. Natural gate-weight analysis
```bash
python scripts/16_analyze_gate_weights.py --checkpoint outputs/video_games_full/checkpoints/<pamsrec_base_checkpoint>.pt --data-config configs/data/video_games_full_l40.yaml --buckets 1-3,4-10,11+
```

### STOP-AND-FEEDBACK checkpoint M
Send back the gate CSV file.

---

## 14. Synthetic zero-shot split
This will create a new processed directory and new data config. The script now derives the output name dynamically from the base config.

```bash
python scripts/15_make_synthetic_cold_start_split.py \
  --base-data-config configs/data/video_games_full_l40.yaml \
  --zero-shot-items 500 \
  --max-train-freq 3 \
  --seed 42
```

Expected new config path:
- `configs/data/video_games_full_l40_zero_shot.yaml`

Expected new processed/output roots:
- `data/processed/video_games_full_zero_shot/`
- `outputs/video_games_full_zero_shot/`

### STOP-AND-FEEDBACK checkpoint N
Send back:
- the console summary from the script
- the new `eda_summary.json` under the zero-shot processed directory

---

## 15. Re-run four key models on the synthetic zero-shot split
```bash
python scripts/07_run_sasrec_id.py --config configs/model/sasrec_id_full_l40.yaml --data-config configs/data/video_games_full_l40_zero_shot.yaml
python scripts/08_run_sasrec_text.py --config configs/model/sasrec_text_full_l40.yaml --data-config configs/data/video_games_full_l40_zero_shot.yaml
python scripts/09_run_sasrec_text_image.py --config configs/model/sasrec_text_image_full_l40.yaml --data-config configs/data/video_games_full_l40_zero_shot.yaml
python scripts/10_run_pamsrec_base.py --config configs/model/pamsrec_base_full_l40.yaml --data-config configs/data/video_games_full_l40_zero_shot.yaml
```

### STOP-AND-FEEDBACK checkpoint O
Send back the four final `Test metrics` blocks.
We want to confirm that overall zero-shot split ordering is still:
- SASRec(ID) lowest
- multimodal models clearly above it
- PAMSRec-Base best

---

## 16. Strict synthetic bucket-0 evaluation
Use the fixed script, not the natural one.

```bash
python scripts/14_eval_frequency_buckets_zero_shot_fixed.py --checkpoint outputs/video_games_full_zero_shot/checkpoints/<sasrec_id_zero_shot_ckpt>.pt --data-config configs/data/video_games_full_l40_zero_shot.yaml --buckets 0 --bucket-mode synthetic_zero_shot
python scripts/14_eval_frequency_buckets_zero_shot_fixed.py --checkpoint outputs/video_games_full_zero_shot/checkpoints/<sasrec_text_zero_shot_ckpt>.pt --data-config configs/data/video_games_full_l40_zero_shot.yaml --buckets 0 --bucket-mode synthetic_zero_shot
python scripts/14_eval_frequency_buckets_zero_shot_fixed.py --checkpoint outputs/video_games_full_zero_shot/checkpoints/<sasrec_text_image_zero_shot_ckpt>.pt --data-config configs/data/video_games_full_l40_zero_shot.yaml --buckets 0 --bucket-mode synthetic_zero_shot
python scripts/14_eval_frequency_buckets_zero_shot_fixed.py --checkpoint outputs/video_games_full_zero_shot/checkpoints/<pamsrec_base_zero_shot_ckpt>.pt --data-config configs/data/video_games_full_l40_zero_shot.yaml --buckets 0 --bucket-mode synthetic_zero_shot
```

### STOP-AND-FEEDBACK checkpoint P
Send back all 4 strict synthetic bucket-0 CSV files.
Important: the `count` should match the synthetic zero-shot test-row count reported by the split builder, not a mixed natural `train_freq==0` bucket.

---

## 17. Synthetic zero-shot gate analysis
```bash
python scripts/16_analyze_gate_weights_zero_shot_fixed.py --checkpoint outputs/video_games_full_zero_shot/checkpoints/<pamsrec_base_zero_shot_ckpt>.pt --data-config configs/data/video_games_full_l40_zero_shot.yaml --buckets 0,1-3,4-10,11+ --bucket-mode synthetic_zero_shot
```

### STOP-AND-FEEDBACK checkpoint Q
Send back the synthetic gate CSV.

---

## 18. Case study and figures
### Case study
```bash
python scripts/17_make_case_study_candidates.py --checkpoint-a outputs/video_games_full/checkpoints/<pamsrec_base_ckpt>.pt --label-a PAMSRecBase --checkpoint-b outputs/video_games_full/checkpoints/<sasrec_id_ckpt>.pt --label-b SASRecID --data-config configs/data/video_games_full_l40.yaml --bucket 1-3 --good-rank-threshold 10 --bad-rank-threshold 50
```

### Cold-start bars
```bash
python scripts/18_plot_coldstart_bars.py \
  --csv SASRecID=outputs/video_games_full/analysis/<sasrec_id_bucket_csv>.csv \
  --csv SASRecText=outputs/video_games_full/analysis/<sasrec_text_bucket_csv>.csv \
  --csv SASRecTextImage=outputs/video_games_full/analysis/<sasrec_text_image_bucket_csv>.csv \
  --csv PAMSRecBase=outputs/video_games_full/analysis/<pamsrec_base_bucket_csv>.csv \
  --outdir outputs/video_games_full/figures/coldstart \
  --title-prefix "Video_Games full"
```

### Gate plots
```bash
python scripts/19_plot_gate_weights.py --csv outputs/video_games_full/analysis/<pamsrec_base_gate_csv>.csv --outdir outputs/video_games_full/figures/gate --title "PAMSRec gate weights by bucket (full)"
python scripts/19_plot_gate_weights.py --csv outputs/video_games_full_zero_shot/analysis/<pamsrec_base_zero_shot_gate_csv>.csv --outdir outputs/video_games_full_zero_shot/figures/gate --title "PAMSRec gate weights by bucket (synthetic zero-shot full)"
```

### STOP-AND-FEEDBACK checkpoint R
Send back:
- overall result table
- bucket result tables
- gate CSVs
- case-study CSV
- 2 final figure PNGs

At this point the rerun is complete and the next job is report writing, not further training.

---

## 19. Quick troubleshooting rules
### If image encoding is too slow or unstable
- reduce `image_batch_size` from `64` to `32`
- reduce `image_download_workers` from `16` to `8`
- never switch back to zero-image placeholders for the formal image experiment

### If training OOMs
Change only one thing first: lower `batch_size` from `128` to `64` in the model config you are running.

### If results look suspiciously perfect
Stop and send the full log immediately. Near-perfect ranking on this project usually indicates leakage or a padding/evaluation bug.

### If zero-shot bucket 0 count looks wrong
Do not use the natural bucket script. Use `14_eval_frequency_buckets_zero_shot_fixed.py --bucket-mode synthetic_zero_shot`.
