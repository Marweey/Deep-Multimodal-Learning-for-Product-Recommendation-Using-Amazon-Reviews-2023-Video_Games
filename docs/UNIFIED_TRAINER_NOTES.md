# Unified Trainer Notes (final merged state)

The repository now uses a single trainer stack for:
- GRU4Rec
- SASRec(ID / Text / Text+Image)
- PAMSRec(Base / Full)

## Shared behavior
- YAML config merge (`model config` over `data config`)
- DataLoader construction
- sampled-softmax training
- Recall@10 / NDCG@10 evaluation
- early stopping on validation metric
- checkpoint / history CSV / valid JSON / test JSON / manifest logging

## Key implementation files
- `src/train/trainer.py`
- `src/models/seqrec.py`
- `src/data/feature_store.py`
- `src/eval/evaluate_ranking.py`

## Important fixes merged after the initial trainer
- right-padding sequence dataset + `seq_len - 1` last-state gather
- real image encoding with cached CLIP embeddings
- full PAMSRec training wrappers
- frequency bucket evaluation
- synthetic zero-shot split builder
- zero-shot-specific fixed bucket and gate scripts
- plotting and case-study scripts

## Caveat
Some legacy placeholder files from the starter remain in the repo for history. See `docs/DEPRECATED_FILES.md`.
