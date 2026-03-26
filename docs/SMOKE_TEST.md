# Local Smoke Test Notes

A tiny synthetic dataset smoke test was run on the audited repo to verify that the merged code is not just syntactically valid but also executes end-to-end on CPU.

## Steps executed
- `scripts/00_check_raw_data.py`
- `scripts/01_build_processed_data.py`
- `scripts/04_build_graph.py`
- `scripts/05_run_mostpop.py`
- `scripts/06_run_gru4rec.py`
- `scripts/07_run_sasrec_id.py`

## Result
The tiny test completed successfully after the right-padding dataset fix and the unified trainer merge.

## Why this matters
It does **not** prove the full experiment will match the final metrics on a new machine, but it confirms that:
- preprocessing scripts are connected correctly
- the unified trainer can train and evaluate at least GRU4Rec and SASRec(ID)
- checkpoints / logs / metrics are produced
- the merged handoff repo is materially more reliable than the stale starter zip
