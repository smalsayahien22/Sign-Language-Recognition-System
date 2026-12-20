# Results v2 (split v2_time_block, flip augmentation, seed 0)

Leave-one-signer-out: the test set is the held-out signer (never seen in training). Val = last 15% per (signer, word) by recording time, so val accuracy is optimistic; the test column is the real generalization number. Max 100 epochs, early stopping on val top-1, `--workers 0`, MLflow experiment `sujood-ksl`, tag `split_version=v2_time_block`, `stage=selection`.

| Model | Held-out signer | Best epoch | Val top-1 | Test top-1 | Test top-5 | Test macro-F1 | MLflow run ID |
|---|---|---|---|---|---|---|---|
| cnn_transformer | 01 | 54 | 99.6 | 78.7 | 94.2 | 76.5 | `f9d89a64440c49e6b14200a89406dd2f` |
| cnn_transformer | 02 | 23 | 99.7 | 64.2 | 86.5 | 62.7 | `01c8ef453ed0448e8c1b9bd9146953cb` |
| cnn_transformer | 03 | 1 | 0.0 | 0.0 | 0.0 | 0.0 | `c1d615f11acd455493ba6f8662e30b8a` |
| gru | 01 | 39 | 98.6 | 72.2 | 90.4 | 68.4 | `a35a168617924128956fee610820dda0` |
| gru | 02 | 56 | 99.9 | 60.9 | 84.1 | 58.5 | `4d8fc3a9376a4498b9a84c12bf1ffd63` |
| gru | 03 | 1 | 0.0 | 0.0 | 0.0 | 0.0 | `a225d595d738483abbf954aa3e7f1d09` |

## Mean ± std over the 3 folds (sample std, ddof=1)

| Model | Test top-1 | Test top-5 | Test macro-F1 |
|---|---|---|---|
| cnn_transformer | 47.7 ± 41.9 | 60.3 ± 52.3 | 46.4 ± 40.8 |
| gru | 44.4 ± 38.9 | 58.2 ± 50.5 | 42.3 ± 37.0 |

## Notes

- The cnn_transformer is ~3 points better in top-1 and ~4 in macro-F1 on average; the gap is smaller than the fold-to-fold std, so it is not conclusive with 3 folds and one seed.
- Signer 02 is the hardest held-out signer for both models.
- Process exit code 127 for the GRU runs: the Python process crashes natively at interpreter shutdown (after `main()` returns, reproduced with a wrapper that prints after main). It happens only for GRU on CUDA (not with `--device cpu`, not for the CNN-Transformer). All results, artifacts and the model were written before the crash; the three MLflow runs are FINISHED and contain test metrics, 6 artifacts and a logged model. The cause was not investigated further.
- Earlier runs on split v1 (day-based) are not comparable: the old analysis was moved out of the repo to a local archive (git history keeps it).

## Reproducibility (same config, same seed, run twice)

By mistake, the cnn_transformer + flip runs were executed a second time with identical settings (the no-flip chain was started without `--no-flip`, and flip is the default). The second runs are kept in MLflow with tag `purpose=reproducibility_check` (and `reproduces_run=<original run ID>`). Top-1, best epoch and test loss are identical, i.e. training is repeatable with a fixed seed on this machine (same GPU, same software).

| Fold | Original run | Re-run | Top-1 original | Top-1 re-run | Best epoch original | Best epoch re-run |
|---|---|---|---|---|---|---|
| holdout_01 | `f9d89a64440c49e6b14200a89406dd2f` | `34a46e578e3f4d9092d716819971a8d3` | 78.74 | 78.74 | 54 | 54 |
| holdout_02 | `01c8ef453ed0448e8c1b9bd9146953cb` | `52dbb01a873344369764f591ab211d90` | 64.22 | 64.22 | 23 | 23 |
| holdout_03 | `c1d615f11acd455493ba6f8662e30b8a` | `e2375d518cef4006a373314470a03387` | 72.45 | 72.45 | 12 | 12 |

## Without flip (the default from now on): cnn_transformer vs gru

Same split (v2_time_block), same settings (max 100 epochs, early stopping on val top-1, seed 0), `--no-flip`. Test = held-out signer. Full per-run list with all run IDs: `experiments_log.md`.

| Model | Held-out signer | Best epoch | Test top-1 | Test top-5 | Test macro-F1 | MLflow run ID |
|---|---|---|---|---|---|---|
| cnn_transformer | 01 | 16 | 78.7 | 93.0 | 76.8 | `406810290f50479aa362e4a478c6cc47` |
| cnn_transformer | 02 | 23 | 73.6 | 89.3 | 71.7 | `773b3e6d1fc2490bba9e18b1c2f2a366` |
| cnn_transformer | 03 | 32 | 77.2 | 93.3 | 69.3 | `313f03f4b67c46a0baed003473b0cb66` |
| gru | 01 | 25 | 71.9 | 88.9 | 68.4 | `cafa183551114c6193e51cefada9e3e3` |
| gru | 02 | 24 | 64.3 | 84.1 | 61.2 | `9216211b12954d63aae6f611ecd00d5c` |
| gru | 03 | 24 | 67.7 | 93.9 | 61.2 | `1c7b034a93a04888aa3e8252b5383b5c` |

| Model (no flip) | Test top-1 | Test top-5 | Test macro-F1 |
|---|---|---|---|
| cnn_transformer | 76.5 ± 2.6 | 91.9 ± 2.2 | 72.6 ± 3.8 |
| gru | 68.0 ± 3.8 | 89.0 ± 4.9 | 63.6 ± 4.1 |

- The cnn_transformer beats the gru in every fold (top-1 difference per fold: +6.7, +9.3, +9.5 points; mean +8.5), a gap larger than the fold-to-fold std of either model (2.6 and 3.8). With flip the gap was only about 3 points, so the cnn_transformer profits more from dropping the flip than the gru does.
- GRU runs end with exit code 127 (native crash at interpreter shutdown, after everything was written); all 3 MLflow runs are FINISHED with test metrics, artifacts and model.
