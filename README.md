# PAMSRec Video_Games Experiment Repo (audited handoff edition)

This repository is the **audited, runnable handoff version** of the PAMSRec project after all mid-project patches.

## What this repo is for
- Reproduce the **Video_Games dev-subset** experiments that were already completed.
- Re-run the full pipeline on a larger GPU platform (for example NVIDIA L40 46GB) using the **full Amazon Reviews 2023 Video_Games 5-core split**.
- Keep the same modeling logic used in the dev experiments: MostPop -> GRU4Rec -> SASRec(ID) -> SASRec+Text -> SASRec+Text+Image -> PAMSRec -> ablation -> cold-start -> synthetic zero-shot -> gate analysis -> case study.

## Important warning
The originally uploaded `PAMSRec_Project_Starter.zip` is **not** the final runnable snapshot. It still contains starter placeholders and stale files. Use this audited handoff pack instead. See `docs/REPO_AUDIT.md` for the exact findings.

## Canonical entrypoints
### Preprocessing
- `scripts/00_env_check.py`
- `scripts/00_check_raw_data.py`
- `scripts/01_build_processed_data.py`
- `scripts/02_encode_text.py`
- `scripts/03_encode_image.py`
- `scripts/04_build_graph.py`

### Training
- `scripts/05_run_mostpop.py`
- `scripts/06_run_gru4rec.py`
- `scripts/07_run_sasrec_id.py`
- `scripts/08_run_sasrec_text.py`
- `scripts/09_run_sasrec_text_image.py`
- `scripts/10_run_pamsrec_base.py`
- `scripts/11_run_pamsrec_full.py`
- `scripts/12_run_ablations.py`

### Analysis
- `scripts/13_collect_results_table.py`
- `scripts/14_eval_frequency_buckets.py`
- `scripts/14_eval_frequency_buckets_zero_shot_fixed.py`
- `scripts/15_make_synthetic_cold_start_split.py`
- `scripts/16_analyze_gate_weights.py`
- `scripts/16_analyze_gate_weights_zero_shot_fixed.py`
- `scripts/17_make_case_study_candidates.py`
- `scripts/18_plot_coldstart_bars.py`
- `scripts/19_plot_gate_weights.py`

## Files that are legacy / placeholders
Do **not** use these as the main pipeline entrypoints:
- `scripts/13_run_zero_shot.py`
- `scripts/14_make_tables_and_figures.py`
- `src/eval/evaluate_buckets.py`
- `src/eval/evaluate_zero_shot.py`
- `src/eval/case_study.py`

They are starter leftovers kept only for reference.

## Canonical configs to use
### Dev-subset reproduction
- `configs/data/video_games_dev_image_real.yaml`
- `configs/model/sasrec_text_real.yaml`
- `configs/model/sasrec_text_image_real.yaml`
- `configs/model/pamsrec_base_real.yaml`
- `configs/model/pamsrec_full_real.yaml`
- `configs/ablation/*_real.yaml`

### Full rerun on L40
- `configs/data/video_games_full_l40.yaml`
- `configs/model/*_full_l40.yaml`
- `configs/ablation/*_full_l40.yaml`

## Documents to read first
- `docs/REPO_AUDIT.md`
- `docs/HANDOFF_L40_FULL_RUN.md`
- `docs/CANONICAL_FILE_MAP.md`

## Minimal installation
If `requirements.txt` is too strict for the target platform, use:
1. install a CUDA-enabled PyTorch build first
2. then `pip install -r requirements_runtime_min.txt`

## Design caveat preserved on purpose
`src/data/build_processed_data.py` builds `user2id` and `item2id` from **train + valid + test**. This is a transductive mapping choice kept unchanged so that the current dev results remain reproducible. Do not silently change it in the handoff rerun unless you also re-baseline everything.
