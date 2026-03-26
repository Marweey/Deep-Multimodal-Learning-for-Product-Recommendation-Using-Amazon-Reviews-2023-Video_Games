# Repo Audit Report

## Audit scope
This audit covers the non-data, non-output files that define the runnable experiment:
- root docs and requirements
- `configs/`
- `scripts/`
- `src/`
- notebooks as exploratory artifacts

It intentionally excludes generated data caches and training outputs.

## Executive summary
The uploaded `PAMSRec_Project_Starter.zip` is **not** the final runnable experiment snapshot. It contains:
- stale starter README/docs
- placeholder training entrypoints in the original starter snapshot
- placeholder modules under `src/eval/`
- environment / IDE junk in the raw archive (`.venv`, `.idea`)

The actual runnable experiment is the combination of:
1. `PAMSRec_Project_Starter_unified_trainer.zip`
2. `image_real_patch_pack.zip`
3. `pamsrec_next_patch_pack.zip`
4. `week4_eval_patch_pack.zip`
5. `sasrec_fix_pack`
6. the later fixed scripts for synthetic zero-shot and plotting

This audited handoff repo already merges those pieces into one place.

## Sanity checks performed
- Python source in `src/` and `scripts/` successfully passes `python -m compileall`.
- Entry scripts 00-12 import into the unified trainer stack correctly.
- Real-image encoding patch is connected to `scripts/03_encode_image.py`.
- PAMSRec training patch is connected to `scripts/10_run_pamsrec_base.py`, `11_run_pamsrec_full.py`, and `12_run_ablations.py`.
- Week-4 analysis scripts are present and connected.
- Right-padding / `gather_last_valid(seq_len-1)` compatibility is preserved.
- Safety check for non-finite scores was re-added to ranking evaluation.

## Canonical files
Use these files as the real pipeline:
- preprocessing: `scripts/00_env_check.py` to `scripts/04_build_graph.py`
- training: `scripts/05_run_mostpop.py` to `scripts/12_run_ablations.py`
- analysis: `scripts/13_collect_results_table.py` to `scripts/19_plot_gate_weights.py`

## Legacy / deprecated files
These are intentionally kept but should not be treated as primary pipeline code:
- `scripts/13_run_zero_shot.py`
- `scripts/14_make_tables_and_figures.py`
- `src/eval/evaluate_buckets.py`
- `src/eval/evaluate_zero_shot.py`
- `src/eval/case_study.py`

## Important logic caveats
### 1. Transductive item mapping
`src/data/build_processed_data.py` builds `item2id` from train + valid + test. This is not a strict inductive protocol. It is preserved to stay consistent with the dev results that were already reported.

### 2. Natural bucket 0 vs synthetic bucket 0
Use:
- `scripts/14_eval_frequency_buckets.py` for natural train-frequency buckets such as `1-3,4-10,11+`
- `scripts/14_eval_frequency_buckets_zero_shot_fixed.py --bucket-mode synthetic_zero_shot` for the strict held-out zero-shot items

### 3. Dynamic zero-shot naming
The synthetic split builder was patched so the output paths are derived from the base config instead of being hardcoded to `video_games_dev_zero_shot`.

### 4. `requirements.txt` may be too strict for another machine
The repository-level `requirements.txt` mirrors the original environment, including very specific Torch pins. For a clean handoff, prefer `requirements_runtime_min.txt` plus a separately installed CUDA-enabled PyTorch build.

## Recommended cleanup before handoff
- Do not hand off `.venv/`, `.idea/`, or generated `__pycache__/` directories.
- Do not hand off old experiment zips as the canonical codebase.
- Hand off this audited repo plus the two main docs:
  - `docs/REPO_AUDIT.md`
  - `docs/HANDOFF_L40_FULL_RUN.md`

## Bottom line
The code logic is coherent **once the final patches are merged**. The biggest risk was not modeling logic but repository drift: stale starter files versus later working patches. This handoff pack resolves that by documenting the canonical file set and full rerun procedure.
