# Demo validation: automatic segmentation on 20 new videos of person 03

Made by `scripts/validate_demo.py` (the demo code `live_demo.run` with its default thresholds, `--min-conf 0` so every segment is classified).

## Honest note about the thresholds
- The auto-segmentation thresholds (finger-aware motion signal, `raise_level` 0.7, `move_thr` 0.01, `still_frames` 20) were **fixed after a failure on one video, the sign "brother" (0198, `03/train/0198/03_03_0198_(18_12_17_15_56_42)_c.mp4`)**, where only the fingers move; they were then calibrated on statistics of stored KArSL features (a few hundred videos of all persons).
- The 20 videos below are **separate from that video and from every video used for the calibration or for the earlier manual checks** (the code asserts this; the exclusion rules are the `USED` selection in the script). One video per word, 20 different words, person 03.
- Recognition numbers use the **holdout_03 model** (trained on persons 01 and 02 only, so person 03 is unseen). The final model has seen every video of person 03 in training, so its numbers are only a sanity check of the pipeline.
- KArSL clips contain only the sign (no resting phase before or after), so this is an easier segmentation task than a live camera; it was not tested with a live camera.

## Result

| | count (of 20) |
|---|---|
| signs detected correctly (exactly one segment) | **18** |
| missed (no segment) | 0 |
| split into two or more segments | 2 |
| words recognised correctly, **auto** mode (one segment and top-1 = true word), holdout_03 model | **13** |
| words recognised correctly, **whole** video, holdout_03 model | **15** |
| both correct | 13 |
| (sanity) final model: auto / whole | 18 / 20 (person 03 was in its training data) |

Segment coverage (frames of the segment / frames of the video) over the 20 videos with a segment: min 0.48, median 1.00, max 1.00. Whole video = 1.00 by definition.

## Reading

- Detection: 18 of 20 signs were found as exactly one segment, none missed, 2 split (0217 daughter into 10 + 43 frames, 0180 harvest into 11 + 30 frames).
- "Exactly one segment" does not mean the whole sign: in 4 of the 18 the single segment covers only part of the video (#4: 15 of 31 frames, #8: 18 of 34, #20: 17 of 35, #9: 30 of 39). The sign was still recognised in #4 and #9.
- Recognition: auto 13/20 vs whole 15/20 (holdout_03 model, person 03 unseen). The 2-word difference comes exactly from the 2 split signs (the whole video recognised both: daughter 51%, harvest 95%). The other 5 wrong words (coward, truth, wall, here, far) are wrong in **both** modes, i.e. a model error, not a segmentation error; 0275 far and 0285 here were already weak words in the error analysis.
- Whole-video accuracy on these 20 words is 15/20 = 75%, in line with the leave-one-signer-out top-1 of the cnn_transformer without flip on person 03 (77.2%); with only 20 videos the uncertainty is large (roughly +-19 points at 95%).
- Not covered: a live camera, resting phases before/after the sign, other people, the manual mode.

## Per video (holdout_03 model)

| # | word | video | frames | segmentation | segment frames | auto top-1 | whole top-1 |
|---|---|---|---|---|---|---|---|
| 1 | 0190 bathe | `03_03_0190_(01_05_17_16_57_10)_c.mp4` | 56 | correct | 56 | bathe 93% (OK) | bathe 93% (OK) |
| 2 | 0241 coward | `03_03_0241_(22_11_17_21_44_03)_c.mp4` | 61 | correct | 61 | fat 19% (wrong) | fat 19% (wrong) |
| 3 | 0288 right | `03_03_0288_(22_11_17_23_57_58)_c.mp4` | 40 | correct | 40 | right 94% (OK) | right 94% (OK) |
| 4 | 0291 here you are | `03_03_0291_(14_02_18_16_03_09)_c.mp4` | 31 | correct | 15 | here you are 93% (OK) | here you are 94% (OK) |
| 5 | 0186 call | `03_03_0186_(25_04_17_18_08_25)_c.mp4` | 43 | correct | 43 | call 93% (OK) | call 93% (OK) |
| 6 | 0217 daughter | `03_03_0217_(14_02_18_12_54_42)_c.mp4` | 59 | split (2) | 10, 43 | son 68% (wrong) | daughter 51% (OK) |
| 7 | 0302 door | `03_03_0302_(23_11_17_21_52_47)_c.mp4` | 67 | correct | 67 | door 65% (OK) | door 65% (OK) |
| 8 | 0267 truth | `03_03_0267_(22_11_17_23_12_10)_c.mp4` | 34 | correct | 18 | help 79% (wrong) | help 77% (wrong) |
| 9 | 0306 bed | `03_03_0306_(23_11_17_22_04_43)_c.mp4` | 39 | correct | 30 | bed 32% (OK) | bed 76% (OK) |
| 10 | 0300 wall | `03_03_0300_(14_02_18_16_19_04)_c.mp4` | 36 | correct | 36 | left 82% (wrong) | left 82% (wrong) |
| 11 | 0285 here | `03_03_0285_(22_11_17_23_53_13)_c.mp4` | 35 | correct | 35 | brother 62% (wrong) | brother 62% (wrong) |
| 12 | 0310 clothes rail | `03_03_0310_(15_02_18_14_32_30)_c.mp4` | 38 | correct | 38 | clothes rail 94% (OK) | clothes rail 94% (OK) |
| 13 | 0272 intelligent | `03_03_0272_(14_02_18_15_06_10)_c.mp4` | 37 | correct | 37 | intelligent 90% (OK) | intelligent 90% (OK) |
| 14 | 0221 party | `03_03_0221_(22_11_17_20_52_03)_c.mp4` | 41 | correct | 41 | party 90% (OK) | party 90% (OK) |
| 15 | 0160 eat | `03_03_0160_(21_03_17_21_35_06)_c.mp4` | 39 | correct | 39 | eat 77% (OK) | eat 77% (OK) |
| 16 | 0180 harvest | `03_03_0180_(18_04_17_18_02_22)_c.mp4` | 74 | split (2) | 11, 30 | harvest 36% (wrong) | harvest 95% (OK) |
| 17 | 0188 dye | `03_03_0188_(25_04_17_18_42_01)_c.mp4` | 75 | correct | 75 | dye 95% (OK) | dye 95% (OK) |
| 18 | 0233 disgusted | `03_03_0233_(22_11_17_21_26_30)_c.mp4` | 51 | correct | 51 | disgusted 51% (OK) | disgusted 51% (OK) |
| 19 | 0185 choose | `03_03_0185_(18_12_17_15_24_24)_c.mp4` | 67 | correct | 67 | choose 92% (OK) | choose 92% (OK) |
| 20 | 0275 far | `03_03_0275_(22_11_17_23_28_03)_c.mp4` | 35 | correct | 17 | greeting 65% (wrong) | happy 87% (wrong) |
