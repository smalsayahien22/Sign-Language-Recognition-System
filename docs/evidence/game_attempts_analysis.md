# Analysis of the first game attempts (8 attempts of one player) against the dataset

Made with `scripts/compare_live_vs_dataset.py --recordings game_attempts` (every attempt is compared with all unique KArSL videos of the SAME word, only the cut
sign is used) and `scripts/mirror_attempts_check.py`. Camera of these attempts: 640x480 (shoulders ~120 px). **8 attempts of one person: 7 of word 0290
(greeting) and 1 of 0291 (here you are); this shows what differs, it is not a statistic.** The raw attempts are not in the repository (`game_attempts/` is ignored).

## What differs between the attempts and the dataset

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

(The table counts each attempt against the dataset p10-p90 of its own word; "median recording / median dataset" is the ratio of the medians.)

Per attempt (word 0290, dataset: left hand moves in 38% of the videos, i.e. the right hand in 62%; duration 1.13 s, wrist path 1.6 sw/s):

| attempt | result | moving hand | duration of the cut sign | wrist path per s | left / right hand found |
|---|---|---|---|---|---|
| 201048 | fail | left | 4.9 s | 0.81 | 90% / 93% |
| 201112 | fail | left | 3.4 s | 0.66 | 91% / 85% |
| 201124 | fail | left | 4.8 s | 0.96 | 90% / 97% |
| 201152 | fail | left | 3.3 s | 0.70 | 71% / 84% |
| 201204 | fail | right | 4.7 s | 0.95 | 83% / 80% |
| 201215 | **ok** | right | 2.9 s | 1.42 | 56% / 66% |
| 201314 | **ok** | right | 4.4 s | 1.16 | 77% / 89% |

0291 (dataset: the LEFT hand moves in 100% of the videos, 2.15 sw/s): the attempt moved the RIGHT hand at 1.13 sw/s, the model answered "greeting" with 92% (the probability of the requested word was 0.0%).

## Same attempts, mirrored left-right (what `--dominant-hand right` / a player of the other hand would give)

| attempt | word | as played: top-1 (probability of the word) | mirrored: top-1 (probability of the word) | more confident orientation |
|---|---|---|---|---|
| `20261208_201048_0290_fail.npz` | 0290 greeting | long 39% (0.3%) | greeting 86% (86.4%) | mirrored |
| `20261208_201112_0290_fail.npz` | 0290 greeting | long 49% (0.3%) | greeting 94% (94.0%) | mirrored |
| `20261208_201124_0290_fail.npz` | 0290 greeting | welcome 8% (0.4%) | greeting 95% (94.6%) | mirrored |
| `20261208_201152_0290_fail.npz` | 0290 greeting | long 33% (0.5%) | greeting 96% (96.1%) | mirrored |
| `20261208_201204_0290_fail.npz` | 0290 greeting | long 18% (0.4%) | greeting 93% (92.5%) | mirrored |
| `20261208_201215_0290_ok.npz` | 0290 greeting | greeting 94% (94.4%) | proud 38% (0.4%) | as played |
| `20261208_201243_0291_fail.npz` | 0291 here you are | greeting 92% (0.0%) | aunt 16% (0.7%) | as played |
| `20261208_201314_0290_ok.npz` | 0290 greeting | greeting 87% (87.3%) | engagement 32% (0.2%) | as played |

## Reading

1. **Which hand moves is the largest difference.** 4 of the 5 failed attempts of 0290 moved the left hand and both successful ones the right hand; mirrored, **all 5 failed attempts become correct (86-96%)** and the two successful ones become wrong. The dataset signers perform "السلام عليكم" mostly with the right hand (62%), and for 0291 always with the left hand: a word is tied to a side. The attempt of 0291 used the other hand than all signers, and mirrored it is still not recognised (16% for another word), so something else is also different there.
2. **The cut sign is about 3.5 times longer than a dataset sign** (3-5 s against 1.1 s; 8 of 8 outside the dataset range) and the wrist path 2 times longer: the automatic cut keeps most of the 5 s window, so the model receives much more than the sign (extra movements before / after, a slow performance), and the wrist speed is 0.56 times the dataset speed (6 of 8 below the p10).
3. **Hand detection** is at the low end of the dataset in 2 of 8 attempts (56% and 71% left hand found), the others are normal; the frame rate (25.6-28.4 fps, resampled to 30) is not the problem.
4. The shoulder width in pixels is half of the dataset (120 px against 246 px) because of the 640x480 camera; relative to the frame height it is inside the dataset range.

Not done (proposals): choose the orientation (as played / mirrored) by the confidence of the model for every attempt; cut a window of about 1-2 s around the strongest movement instead of the longest segment.
Limits: 8 attempts of one player; the orientation test uses the final model, which has seen every dataset video.

## Automatic orientation (a) and duration normalisation (b): measured; (a') strict is ON by default, (b) OFF

Code: `src/game/variants.py` (+ `prepare_data.mirror_sample / warp_sample`), settings in `src/game/game_config.json` (`orientation.auto`, `orientation.strict`, `duration.normalize`), median lengths in
`src/game/word_lengths.json` (`scripts/make_word_lengths.py`: median frames of all videos of each word; overall median 36 frames = 1.2 s; the player's cut signs here were 88-149 frames).
The diagnostics panel shows which orientation was chosen (probability of the word as played / mirrored) and the warp length.
Measurement: `scripts/orientation_duration_eval.py`, full output in `docs/evidence/orientation_duration.md`.

- **(a) loose:** the cut sign is classified as played and mirrored; the orientation with the higher probability of the REQUESTED word is used.
- **(a') strict (the config default of `orientation.strict`):** the mirrored orientation is taken only if it gives the requested word the higher probability AND the requested word is its top-1; otherwise the result as played is used.
- Side words 0259, 0260, 0273-0288 are never mirrored.
- **(b)** the cut sign is time-warped to the median length of the requested word before the model.
- Acceptance = at least 1 star (the requested word in the top 3). Correct acceptance: the requested word is the true word. False acceptance: exact mean over the 150 wrong words taken as the requested word, and over the wrong words of the same world.
- Dataset: the three leave-one-signer-out `cnn_transformer` runs without flip, **every 3rd test video** of the held-out person (5,857 videos; the full 17.5k took too long). The word medians use all persons: a small leak for the held-out person (a median length only).

| | none | (a) loose | (a') strict | (b) duration | (a')+(b) |
|---|---|---|---|---|---|
| **8 game attempts**: correct acceptance | 25.0% (2/8) | 87.5% (7/8) | **87.5% (7/8)** | 25.0% | 87.5% |
| 8 attempts: false acceptance (all wrong words) | 1.8% | 2.4% | 2.1% | 2.1% | 2.3% |
| **dataset**: correct acceptance | 88.6% | 89.2% | 89.3% | 88.8% | 89.6% |
| dataset: top-1 | 76.3% | 77.5% | 77.5% | 76.8% | 78.1% |
| dataset: false acceptance, all wrong words | 1.4% | 2.5% | **1.8%** | 1.5% | 1.9% |
| dataset: false acceptance, wrong words of the same world | 2.4% | 4.0% | **3.2%** | 2.6% | 3.4% |
| dataset: videos where the mirrored orientation was chosen (true word) | 0% | 9.8% | 6.7% | 0% | 6.7% |

Same-world false acceptance of (a') strict per held-out person: 3.4% / 3.1% / 2.8%.

Reading:
- The strict rule keeps the whole gain on the attempts (the 5 failed attempts of "0290" are accepted as top-1 mirrored; "0291" stays rejected) and the gain on held-out signers (+0.7 points of correct acceptance, +1.2 top-1), with less false acceptance than the loose rule (all wrong words 1.8% instead of 2.5%, same world 3.2% instead of 4.0%).
- The condition for enabling it by default was a same-world false acceptance of at most 3%. It is **3.2%** (3.4 / 3.1 / 2.8 per person), so it was a knowing decision to **turn `orientation.auto` ON** anyway (see the section "Decision" in `docs/evidence/orientation_duration.md`): the learner's acceptance goes from 25% to 87.5%, which is worth it for a learning game. `"auto": false` switches it off.
- (b) alone does not help (+0.2 points on the dataset, 0 of 8 attempts): the model already sees a time-normalised sign (a long cut sign is subsampled to 64 frames); the wrong hand is what makes the attempts fail, not the duration. It stays off.
