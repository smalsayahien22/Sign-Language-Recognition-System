# Error analysis, split v2_time_block, cnn_transformer without flip (3 folds)

Runs `holdout_0X_cnn_transformer_noflip_s0` (MLflow `sujood-ksl`; artifacts also logged under `analysis` of each run).
Made with `scripts/analyze_confusion.py` (folders `holdout_01/`, `holdout_02/`, `holdout_03/`: `weak_words.{csv,md}`, `confusion_worst15.png`, `analysis_summary.json`).
The automatic `verdict` column is a coarse heuristic (see the caveat in each `weak_words.md`); it was wrong for 0189/0237 in the v1 analysis.
Earlier analysis on the flawed v1 split with flip: `../error_analysis_v1.md` (historical, not comparable).

| held-out person | words at 0% | words < 50% | median word accuracy |
|---|---|---|---|
| 01 | 6 | 26 | 96% |
| 02 | 4 | 34 | 86% |
| 03 | 21 | 35 | 100% |

(Fold 03: most words have only 8 test videos, so word accuracy moves in steps of 12.5%.)

- Words below 50% in all three folds: 0176 grill, 0220 engagement, 0223 child, 0227 short. Words below 50% in at least two folds: 19.
- Most weak words are weak for one signer only (e.g. 0186 call: 0% / 2% / 100%; 0285 here: 98% / 36% / 0%), which points to signer style rather than the word.
- Recurring confusions: 0237 afraid -> 0189 stand in all three folds (25 / 15 / 8 videos), and 0189 -> 0237 in fold 03 (44); 0223 child <-> 0227 short (46 in fold 02, 30 in fold 01); 0176 grill -> 0177 plow (33 / 29 in folds 02 / 03); 0214 nephew -> 0217 daughter (50 videos, fold 01).
- Words absorbing most wrong predictions: fold 01: 0251 selfish (130), 0217 daughter (92); fold 02: 0160 eat (119), 0302 door (85); fold 03: 0189 stand (52), 0196 mother (49). Reason not investigated.
