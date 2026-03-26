# Canonical File Map

## Root
- `README.md`: final orientation doc for the handoff repo
- `requirements.txt`: original full environment export
- `requirements_runtime_min.txt`: recommended lightweight runtime install list
- `run_manifest.csv`: append-only run summary produced by the unified trainer

## Configs
### Starter / legacy configs
- `configs/data/all_beauty_debug_8gb.yaml`
- `configs/data/video_games_main.yaml`
- `configs/data/video_games_zero_shot.yaml`
- `configs/model/*.yaml` without `_real` / `_safe` / `_full_l40`
- `configs/ablation/*.yaml` without `_real` / `_full_l40`

These are kept for history and quick debugging, not for the final full rerun.

### Dev-subset canonical configs
- `configs/data/video_games_dev_8gb.yaml`
- `configs/data/video_games_dev_image_real.yaml`
- `configs/model/sasrec_id_safe.yaml`
- `configs/model/sasrec_text_real.yaml`
- `configs/model/sasrec_text_image_real.yaml`
- `configs/model/pamsrec_base_real.yaml`
- `configs/model/pamsrec_full_real.yaml`
- `configs/ablation/*_real.yaml`

### Full rerun canonical configs
- `configs/data/video_games_full_l40.yaml`
- `configs/model/*_full_l40.yaml`
- `configs/ablation/*_full_l40.yaml`

## Scripts
### Stage 0: setup
- `scripts/00_env_check.py`
- `scripts/00_check_raw_data.py`

### Stage 1: preprocess / feature cache
- `scripts/01_build_processed_data.py`
- `scripts/02_encode_text.py`
- `scripts/03_encode_image.py`
- `scripts/04_build_graph.py`

### Stage 2: baseline / main model training
- `scripts/05_run_mostpop.py`
- `scripts/06_run_gru4rec.py`
- `scripts/07_run_sasrec_id.py`
- `scripts/08_run_sasrec_text.py`
- `scripts/09_run_sasrec_text_image.py`
- `scripts/10_run_pamsrec_base.py`
- `scripts/11_run_pamsrec_full.py`
- `scripts/12_run_ablations.py`

### Stage 3: analysis
- `scripts/13_collect_results_table.py`
- `scripts/14_eval_frequency_buckets.py`
- `scripts/14_eval_frequency_buckets_zero_shot_fixed.py`
- `scripts/15_make_synthetic_cold_start_split.py`
- `scripts/16_analyze_gate_weights.py`
- `scripts/16_analyze_gate_weights_zero_shot_fixed.py`
- `scripts/17_make_case_study_candidates.py`
- `scripts/18_plot_coldstart_bars.py`
- `scripts/19_plot_gate_weights.py`

## Source modules
### Core modules actively used
- `src/data/build_processed_data.py`
- `src/data/dataset.py`
- `src/data/collate.py`
- `src/data/feature_store.py`
- `src/data/parse_meta.py`
- `src/features/encode_text.py`
- `src/features/encode_image.py`
- `src/features/build_graph.py`
- `src/models/seqrec.py`
- `src/models/gru4rec.py`
- `src/models/sasrec.py`
- `src/models/fusion.py`
- `src/models/layers.py`
- `src/models/losses.py`
- `src/train/trainer.py`
- `src/train/train_gru4rec.py`
- `src/train/train_sasrec.py`
- `src/train/train_pamsrec.py`
- `src/eval/evaluate_ranking.py`

### Legacy placeholder modules
- `src/eval/evaluate_buckets.py`
- `src/eval/evaluate_zero_shot.py`
- `src/eval/case_study.py`

## Notebooks
The notebooks are exploratory only and are **not** required for reproduction.
