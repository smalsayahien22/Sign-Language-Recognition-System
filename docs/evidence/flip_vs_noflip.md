# Flip vs no-flip (cnn_transformer, split v2_time_block, seed 0)

Same settings except `--flip` / `--no-flip`. Test = held-out signer. One seed per cell, so differences of a few points are within noise; the left/right result is large and consistent.

## Overall (test)

| Fold | flip top-1 | no-flip top-1 | flip top-5 | no-flip top-5 | flip macro-F1 | no-flip macro-F1 | best epoch flip / no-flip | no-flip MLflow run |
|---|---|---|---|---|---|---|---|---|
| holdout_01 | 78.7 | 78.7 | 94.2 | 93.0 | 76.5 | 76.8 | 54 / 16 | `406810290f50479aa362e4a478c6cc47` |
| holdout_02 | 64.2 | 73.6 | 86.5 | 89.3 | 62.7 | 71.7 | 23 / 23 | `773b3e6d1fc2490bba9e18b1c2f2a366` |
| holdout_03 | 72.4 | 77.2 | 91.3 | 93.3 | 64.8 | 69.3 | 12 / 32 | `313f03f4b67c46a0baed003473b0cb66` |
| **mean ± std** | 71.8 ± 7.3 | 76.5 ± 2.6 | 90.7 ± 3.9 | 91.9 ± 2.2 | 68.0 ± 7.5 | 72.6 ± 3.8 | | |

## Side-dependent words: test accuracy % (flip / no-flip)

Fold 03 has only 8 test videos per word, so its numbers are very noisy.

| Word | Meaning | holdout_01 (n=50) | holdout_02 (n=50) | holdout_03 (n=8) | mean |
|---|---|---|---|---|---|
| 0287 | left | 49 / 63 | 29 / 100 | 0 / 100 | 26.1 / 87.6 |
| 0288 | right | 76 / 100 | 70 / 84 | 0 / 100 | 48.7 / 94.7 |
| 0259 | light | 42 / 88 | 26 / 70 | 100 / 100 | 56.0 / 86.0 |
| 0260 | heavy | 100 / 90 | 82 / 58 | 0 / 0 | 60.7 / 49.3 |
| 0285 | here | 80 / 98 | 82 / 36 | 0 / 0 | 54.0 / 44.7 |
| 0286 | there | 100 / 100 | 62 / 82 | 0 / 0 | 54.0 / 60.7 |

Pooled over the 3 folds (all test videos of the words):

| Group | flip | no-flip |
|---|---|---|
| left / right | 51.8 | 87.6 |
| light / heavy | 61.6 | 74.5 |
| here / there | 75.0 | 73.1 |
| all 6 | 62.8 | 78.5 |

Left (0287) predicted as right (0288), number of videos: holdout_01: flip 26 / no-flip 0, holdout_02: flip 35 / no-flip 0, holdout_03: flip 0 / no-flip 0.

## Reading

- Flip augmentation mirrors the hands, so left/right signs become each other; the data show exactly this: with flip, left was classified as right in 26 (fold 01) and 35 (fold 02) videos, without flip in 0. Left/right accuracy goes from 52% to 88%.
- Light/heavy also improves without flip; here/there is mixed (no clear effect).
- Overall top-1 is higher without flip (76.5 vs 71.8 on average), but with one seed and 3 folds this part is less certain than the side-word effect.
- Flip was a hypothesis from the v1 error analysis; this is the first direct test.

## Implication for the application

The final model is trained without flip, so it learned the signs as performed with the dominant hand of the people in the dataset (mostly the left hand, according to our visual check on 30 videos; that check is not stored in this repository). Therefore the application will offer the user a "dominant hand" option. If the user signs with the other hand, the application mirrors each frame horizontally before it enters the model. This keeps the side-dependent words (left / right) correct, which is exactly what flip augmentation during training broke (see the table above).
