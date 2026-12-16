# Picture convention of the KArSL videos (normal or mirrored?)

Made by `scripts/dataset_handedness_check.py`. Pose slots: 'L' = the pose points on the RIGHT half of the picture for a person facing the camera (checked: the preprocessed x of the 'L' shoulder is +0.50 and of the 'R' shoulder -0.50 shoulder widths in the dataset).

## The signs 'right' and 'left'

Both are made toward the signer's own side. Most extreme x of the moving wrist, in shoulder widths from the middle of the shoulders (+ = right half of the picture):

| word | person | videos | mean extreme x | videos toward the right half |
|---|---|---|---|---|
| 0288 يمين (right) | 01 | 25 | +1.39 | 100% |
| 0288 يمين (right) | 02 | 25 | +1.33 | 100% |
| 0288 يمين (right) | 03 | 8 | +0.93 | 100% |
| 0287 يسار (left) | 01 | 26 | -1.00 | 0% |
| 0287 يسار (left) | 02 | 26 | -0.63 | 0% |
| 0287 يسار (left) | 03 | 8 | -0.74 | 0% |
| **0288 يمين** | all | 58 | **+1.30** | **100%** |
| **0287 يسار** | all | 60 | **-0.80** | **0%** |

## Which wrist moves

Share of videos (a sample of words) in which the pose 'L' wrist (right half of the picture) is the moving one:

| person | videos | 'L' wrist moves |
|---|---|---|
| 01 | 280 | 88% |
| 02 | 278 | 84% |
| 03 | 136 | 88% |

## Reading

- 'right' (يمين) goes toward the RIGHT half of the picture and 'left' (يسار) toward the LEFT half, for every signer.
- If the signs are made toward the signer's own side, the signer's right hand is on the RIGHT half of the picture: **the dataset pictures are MIRRORED (selfie view)** and the signers move mostly their RIGHT hand (the usual handedness), not the left one as first assumed.
- Consequence (src/game/calibration.py): the frames of a normal camera (right hand on the left half) must be flipped before MediaPipe to look like the dataset; the picture of a camera whose driver mirrors it already looks like the dataset. `calibration.dataset_view` = "mirrored".
- Limit: this assumes the signs are made toward the signer's own side. It cannot be proven from the pictures alone; if a player on a normal camera does the sign 'right' toward her own right hand side and the game shows 'left', set `calibration.dataset_view` to "normal" (one line) and calibrate again.
- Check passed in this run: yes.
