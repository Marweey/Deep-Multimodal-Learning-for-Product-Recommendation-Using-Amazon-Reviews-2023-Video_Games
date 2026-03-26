# Deprecated / Legacy Files

These files remain in the repo for history only and should not be used as the main pipeline:

- `scripts/13_run_zero_shot.py`
- `scripts/14_make_tables_and_figures.py`
- `src/eval/evaluate_buckets.py`
- `src/eval/evaluate_zero_shot.py`
- `src/eval/case_study.py`

The canonical replacements are:
- `scripts/13_collect_results_table.py`
- `scripts/14_eval_frequency_buckets.py`
- `scripts/14_eval_frequency_buckets_zero_shot_fixed.py`
- `scripts/15_make_synthetic_cold_start_split.py`
- `scripts/16_analyze_gate_weights.py`
- `scripts/16_analyze_gate_weights_zero_shot_fixed.py`
- `scripts/17_make_case_study_candidates.py`
- `scripts/18_plot_coldstart_bars.py`
- `scripts/19_plot_gate_weights.py`
