| split | part | videos | classes | missing classes |
|---|---|---|---|---|
| holdout_01 | train | 8504 | 151 | 0 |
| holdout_01 | val | 1563 | 151 | 0 |
| holdout_01 | test | 7502 | 151 | 0 |
| holdout_01 | val fraction per person | {'02': 0.159, '03': 0.145} | | |
| holdout_02 | train | 8412 | 151 | 0 |
| holdout_02 | val | 1547 | 151 | 0 |
| holdout_02 | test | 7610 | 151 | 0 |
| holdout_02 | val fraction per person | {'01': 0.159, '03': 0.145} | | |
| holdout_03 | train | 12714 | 151 | 0 |
| holdout_03 | val | 2398 | 151 | 0 |
| holdout_03 | test | 2457 | 151 | 0 |
| holdout_03 | val fraction per person | {'01': 0.159, '02': 0.159} | | |
| official_dedup | train | 15065 | 151 | 0 |
| official_dedup | test | 2504 | 151 | 0 |

### Minimum number of train videos per (person, word)

| fold | training person | min train videos | words with 0 | min val videos | words with 0 val |
|---|---|---|---|---|---|
| holdout_01 | 02 | 41 | 0 | 7 | 0 |
| holdout_01 | 03 | 7 | 0 | 1 | 0 |
| holdout_02 | 01 | 7 | 0 | 1 | 0 |
| holdout_02 | 03 | 7 | 0 | 1 | 0 |
| holdout_03 | 01 | 7 | 0 | 1 | 0 |
| holdout_03 | 02 | 41 | 0 | 7 | 0 |

split_version: v2_time_block (val = last 15% per (person, word) by recording time)