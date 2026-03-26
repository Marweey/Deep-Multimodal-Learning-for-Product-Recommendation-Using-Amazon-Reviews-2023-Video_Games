# Overall Results

| Model | Valid Recall@10 | Valid NDCG@10 | Test Recall@10 | Test NDCG@10 | Best Epoch |
|---|---:|---:|---:|---:|---:|
| MostPop | nan | nan | 0.0249 | 0.0126 | -1 |
| GRU4Rec | 0.0614 | 0.0322 | 0.0532 | 0.0279 | 11 |
| SASRec(ID) | 0.0542 | 0.0280 | 0.0504 | 0.0260 | 20 |
| SASRec(ID) | 0.0542 | 0.0280 | 0.0673 | 0.0359 | 40 |
| SASRec(ID) | 0.0542 | 0.0280 | 0.0783 | 0.0422 | 80 |
| SASRec+Text | 0.1045 | 0.0558 | 0.0878 | 0.0471 | 67 |
| SASRec+Text+Image | 0.1055 | 0.0562 | 0.0908 | 0.0487 | 51 |
| PAMSRec-Base | 0.1107 | 0.0596 | 0.0954 | 0.0511 | 38 |
| PAMSRec-Full | 0.1089 | 0.0586 | 0.0938 | 0.0506 | 38 |
| PAMSRec w/o text | 0.1009 | 0.0540 | 0.0875 | 0.0471 | 47 |
| PAMSRec w/o image | 0.1083 | 0.0585 | 0.0935 | 0.0504 | 47 |
| PAMSRec w/o adaptive gate | 0.1056 | 0.0566 | 0.0908 | 0.0491 | 58 |
| PAMSRec w/o graph | 0.1107 | 0.0596 | 0.0954 | 0.0511 | 38 |