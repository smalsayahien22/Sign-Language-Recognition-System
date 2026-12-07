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
- Earlier runs on split v1 (day-based) are not comparable: see `error_analysis_v1.md`.

## Reproducibility (same config, same seed, run twice)

By mistake, the cnn_transformer + flip runs were executed a second time with identical settings (the no-flip chain was started without `--no-flip`, and flip is the default). The second runs are kept in MLflow with tag `purpose=reproducibility_check` (and `reproduces_run=<original run ID>`). Top-1, best epoch and test loss are identical, i.e. training is repeatable with a fixed seed on this machine (same GPU, same software).

| Fold | Original run | Re-run | Top-1 original | Top-1 re-run | Best epoch original | Best epoch re-run |
|---|---|---|---|---|---|---|
| holdout_01 | `f9d89a64440c49e6b14200a89406dd2f` | `34a46e578e3f4d9092d716819971a8d3` | 78.74 | 78.74 | 54 | 54 |
| holdout_02 | `01c8ef453ed0448e8c1b9bd9146953cb` | `52dbb01a873344369764f591ab211d90` | 64.22 | 64.22 | 23 | 23 |
| holdout_03 | `c1d615f11acd455493ba6f8662e30b8a` | `e2375d518cef4006a373314470a03387` | 72.45 | 72.45 | 12 | 12 |
