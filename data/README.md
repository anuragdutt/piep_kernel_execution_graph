# Raw measurements

| Folder | What it is | Used for the predictors |
|---|---|---|
| `pilot/` | First trial, 25 and 26 December 2026: engine comparison and Vicuna-7B with TP on 2 GPUs. No warm-up, and NCCL chose the AllReduce algorithm. The two `compare-engines` runs read only one of the two power meters. | never |
| `spot_tests/` | Seconds-long checks that a program works | never |
| `collection/` | The full data collection | yes |

The dataset builder reads `collection/` only.
