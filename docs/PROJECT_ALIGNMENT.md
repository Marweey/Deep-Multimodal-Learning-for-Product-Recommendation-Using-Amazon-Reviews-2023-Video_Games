# Project Alignment

## Research task
- Task: next-item recommendation
- Domain: Amazon Reviews 2023 / `Video_Games`
- Target challenge: cold-start / low-frequency items

## Final experiment ladder
1. MostPop
2. GRU4Rec
3. SASRec(ID)
4. SASRec+Text
5. SASRec+Text+Image
6. PAMSRec-Base
7. PAMSRec-Full
8. Ablations (`w/o text`, `w/o image`, `w/o gate`, `w/o graph`)
9. Natural frequency-bucket analysis
10. Synthetic zero-shot split
11. Gate-weight analysis
12. Case study

## What the finished dev results already showed
- Multimodal models beat ID-only baselines.
- `PAMSRec-Base` was the strongest overall model on the dev subset.
- Text, image, and adaptive gate all contributed.
- Graph regularization did not provide a stable gain on the dev subset.

## Handoff rule
The full rerun should preserve the same modeling logic and evaluation order. Do not introduce architecture changes before reproducing the baseline/full tables once on the larger platform.
