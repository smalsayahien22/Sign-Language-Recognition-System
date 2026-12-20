# Live recordings vs dataset (8 recordings, 2 word(s))

Dataset cells: median [p10 - p90] over all unique videos of the same word (all persons). `frames at 30 fps` = frames after the resampling by the timestamps (live) / unchanged (dataset). Recordings of the game: only the cut sign is compared (`--whole` = everything).

## Word 0290 السلام عليكم (greeting): 7 recording(s) vs 117 dataset videos

| | frames (raw) | fps | duration s | frames at 30 fps | left hand found % | right hand found % | shoulder width px | shoulder width % of frame | wrist range x (sw) | wrist range y (sw) | wrist path (sw) | wrist path per s (sw/s) | moving hand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **dataset** | 35 [29 - 51] | 30.0 [30.0 - 30.0] | 1.13 [0.93 - 1.67] | 35 [29 - 51] | 88 [77 - 97] | 86 [73 - 100] | 246 [231 - 286] | 12.8 [12.0 - 14.9] | 0.18 [0.08 - 0.48] | 1.53 [0.54 - 1.75] | 2.08 [1.78 - 2.32] | 1.59 [1.08 - 2.21] | left in 38% of videos |
| 20261208_201048_0290_fail.npz | 141 | 28.3 | 4.94 | 149 | 90 | 93 | 120 | 18.8 | 0.32 | 1.43 | 4.02 | 0.81 | left |
| 20261208_201112_0290_fail.npz | 97 | 28.2 | 3.41 | 103 | 91 | 85 | 118 | 18.5 | 0.24 | 1.38 | 2.27 | 0.66 | left |
| 20261208_201124_0290_fail.npz | 136 | 28.4 | 4.75 | 143 | 90 | 97 | 120 | 18.7 | 0.36 | 1.34 | 4.57 | 0.96 | left |
| 20261208_201152_0290_fail.npz | 87 | 25.9 | 3.32 | 100 | 71 | 84 | 116 | 18.1 | 0.28 | 1.43 | 2.32 | 0.70 | left |
| 20261208_201204_0290_fail.npz | 126 | 26.7 | 4.69 | 141 | 83 | 80 | 117 | 18.3 | 0.35 | 0.71 | 4.46 | 0.95 | right |
| 20261208_201215_0290_ok.npz | 76 | 25.6 | 2.93 | 88 | 56 | 66 | 119 | 18.6 | 0.46 | 1.67 | 4.16 | 1.42 | right |
| 20261208_201314_0290_ok.npz | 124 | 27.9 | 4.42 | 133 | 77 | 89 | 130 | 20.3 | 0.50 | 1.52 | 5.14 | 1.16 | right |

## Word 0291 تفضل (here you are): 1 recording(s) vs 117 dataset videos

| | frames (raw) | fps | duration s | frames at 30 fps | left hand found % | right hand found % | shoulder width px | shoulder width % of frame | wrist range x (sw) | wrist range y (sw) | wrist path (sw) | wrist path per s (sw/s) | moving hand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **dataset** | 29 [27 - 35] | 30.0 [30.0 - 30.0] | 0.93 [0.85 - 1.13] | 29 [27 - 35] | 90 [64 - 97] | 100 [100 - 100] | 250 [240 - 278] | 13.0 [12.5 - 14.5] | 1.00 [0.85 - 1.18] | 0.75 [0.37 - 1.07] | 2.26 [1.66 - 3.11] | 2.15 [1.65 - 3.26] | left in 100% of videos |
| 20261208_201243_0291_fail.npz | 81 | 27.1 | 2.95 | 89 | 81 | 79 | 130 | 20.4 | 0.32 | 1.40 | 3.36 | 1.13 | right |

## What differs most between the recordings and the dataset (all recordings, each against its own word)

| measure | recordings outside the dataset p10-p90 | of those: below / above | median recording / median dataset |
|---|---|---|---|
| fps | 8 of 8 | 8 / 0 | 0.92 |
| duration s | 8 of 8 | 0 / 8 | 3.53 |
| frames at 30 fps | 8 of 8 | 0 / 8 | 3.43 |
| left hand found % | 2 of 8 | 2 / 0 | 0.92 |
| right hand found % | 2 of 8 | 2 / 0 | 0.98 |
| shoulder width px | 8 of 8 | 8 / 0 | 0.48 |
| shoulder width % of frame | 8 of 8 | 0 / 8 | 1.45 |
| wrist range x (sw) | 2 of 8 | 1 / 1 | 1.81 |
| wrist range y (sw) | 1 of 8 | 0 / 1 | 0.94 |
| wrist path (sw) | 7 of 8 | 0 / 7 | 1.97 |
| wrist path per s (sw/s) | 6 of 8 | 6 / 0 | 0.56 |

Moving hand: the hand that moves in the dataset (majority) is also the one that moves in 3 of 8 recordings (5 differ).

## Model output (final_all_persons_cnn_transformer_noflip_n23)

| recording | without resampling | with resampling to 30 fps | probability of the true word (without / with) |
|---|---|---|---|
| `20261208_201048_0290_fail.npz` | long 29%, proud 4%, thanks 3% | long 39%, proud 4%, welcome 2% | 0.4% / 0.3% |
| `20261208_201112_0290_fail.npz` | long 48%, proud 4%, welcome 4% | long 49%, proud 4%, welcome 4% | 0.3% / 0.3% |
| `20261208_201124_0290_fail.npz` | thanks 7%, welcome 5%, long 4% | welcome 8%, thanks 6%, long 5% | 0.4% / 0.4% |
| `20261208_201152_0290_fail.npz` | long 36%, welcome 9%, bathe 4% | long 33%, welcome 9%, bathe 4% | 0.4% / 0.5% |
| `20261208_201204_0290_fail.npz` | welcome 29%, long 9%, call 3% | long 18%, welcome 17%, call 2% | 0.4% / 0.4% |
| `20261208_201215_0290_ok.npz` | greeting 96%, bedsheet 0%, proud 0% | greeting 94%, under 0%, bedsheet 0% | 95.5% / 94.4% |
| `20261208_201314_0290_ok.npz` | greeting 85%, choose 1%, bedsheet 0% | greeting 87%, choose 1%, bedsheet 0% | 85.1% / 87.3% |
| `20261208_201243_0291_fail.npz` | greeting 92%, under 0%, choose 0% | greeting 92%, under 0%, choose 0% | 0.0% / 0.0% |
