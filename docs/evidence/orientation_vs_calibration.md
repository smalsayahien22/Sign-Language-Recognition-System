# Orientation of the attempts against the camera calibration

Made by `scripts/orientation_vs_calibration.py` from the 67 word attempts in `game_attempts/` (final model). First calibration of a camera in `game_data/settings.json`: **2026-12-17 10:30:39**.

`flip` = the flip before MediaPipe that the game used in that attempt (camera calibration xor the dominant hand of the profile). Columns: the requested word is the top-1 only **as played**, in **both** orientations, only **mirrored**, or in **neither**.

|                                                 |   as played |   both |   mirror |   neither |
|:------------------------------------------------|------------:|-------:|---------:|----------:|
| ('after the calibration', False, 'right')       |           2 |      1 |       12 |        12 |
| ('after the calibration', True, 'no profile')   |           2 |      3 |        1 |         2 |
| ('before the calibration', False, 'no profile') |           1 |      2 |        2 |        19 |
| ('before the calibration', True, 'no profile')  |           2 |      0 |        5 |         1 |

After the calibration, among the attempts where one orientation gives the word: with flip = True the mirrored sign was needed in 1 of 6, with flip = False in 12 of 15 (Fisher exact p = 0.014).

## What the new rule of the hand would have given on these attempts

Judged as the game judges (requested word within the top 3). 'old' = the rule that was used, 'new' = right: no extra flip, left: one extra flip, nobody: right. 'with the automatic try' = the mirrored sign is tried as well (strict, never for side words), as in the game; 'alone' = only the sign as the model gets it.

| group                                                   |   attempts |   stored result |   old (recomputed) |   new |   old, alone |   new, alone |   flip changes |
|:--------------------------------------------------------|-----------:|----------------:|-------------------:|------:|-------------:|-------------:|---------------:|
| all attempts                                            |         67 |              32 |                 37 |    43 |           18 |           34 |             27 |
| profile 'right' (flip was cancelled by the calibration) |         27 |              15 |                 15 |    21 |            3 |           19 |             27 |
| no profile (unchanged)                                  |         40 |              17 |                 22 |    22 |           15 |           15 |              0 |

## Free translation: the requested word is the written word (>= 50%)

- as played only (before): 11 of 67 attempts
- the clearer of as played / mirrored (now): 27 of 67 attempts

## Per attempt

| time           |   word | flip   | hand       | period                 | needs     |
|:---------------|-------:|:-------|:-----------|:-----------------------|:----------|
| 12-08 20:10:48 |   0290 | True   | no profile | before the calibration | mirror    |
| 12-08 20:11:12 |   0290 | True   | no profile | before the calibration | mirror    |
| 12-08 20:11:24 |   0290 | True   | no profile | before the calibration | mirror    |
| 12-08 20:11:52 |   0290 | True   | no profile | before the calibration | mirror    |
| 12-08 20:12:04 |   0290 | True   | no profile | before the calibration | mirror    |
| 12-08 20:12:15 |   0290 | True   | no profile | before the calibration | as played |
| 12-08 20:12:43 |   0291 | True   | no profile | before the calibration | neither   |
| 12-08 20:13:14 |   0290 | True   | no profile | before the calibration | as played |
| 12-09 21:19:16 |   0290 | False  | no profile | before the calibration | as played |
| 12-09 21:19:30 |   0291 | False  | no profile | before the calibration | neither   |
| 12-09 21:19:45 |   0291 | False  | no profile | before the calibration | neither   |
| 12-09 21:19:59 |   0289 | False  | no profile | before the calibration | neither   |
| 12-09 21:20:35 |   0289 | False  | no profile | before the calibration | mirror    |
| 12-09 21:21:00 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:21:14 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:23:02 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:23:15 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:23:26 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:23:57 |   0290 | False  | no profile | before the calibration | mirror    |
| 12-09 21:24:09 |   0291 | False  | no profile | before the calibration | neither   |
| 12-09 21:24:20 |   0291 | False  | no profile | before the calibration | neither   |
| 12-09 21:24:30 |   0289 | False  | no profile | before the calibration | neither   |
| 12-09 21:24:49 |   0293 | False  | no profile | before the calibration | neither   |
| 12-09 21:25:19 |   0192 | False  | no profile | before the calibration | both      |
| 12-09 22:18:31 |   0192 | False  | no profile | before the calibration | both      |
| 12-09 22:18:45 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:19:00 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:19:13 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:19:33 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:19:44 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:19:54 |   0207 | False  | no profile | before the calibration | neither   |
| 12-09 22:20:17 |   0207 | False  | no profile | before the calibration | neither   |
| 12-17 10:44:24 |   0192 | True   | no profile | after the calibration  | neither   |
| 12-17 10:44:53 |   0192 | True   | no profile | after the calibration  | mirror    |
| 12-17 10:45:07 |   0207 | True   | no profile | after the calibration  | both      |
| 12-17 10:45:39 |   0221 | True   | no profile | after the calibration  | both      |
| 12-17 10:47:06 |   0195 | True   | no profile | after the calibration  | as played |
| 12-17 10:47:23 |   0202 | True   | no profile | after the calibration  | neither   |
| 12-17 10:48:32 |   0202 | True   | no profile | after the calibration  | as played |
| 12-17 11:27:04 |   0192 | True   | no profile | after the calibration  | both      |
| 12-17 14:32:37 |   0290 | False  | right      | after the calibration  | neither   |
| 12-17 14:33:13 |   0290 | False  | right      | after the calibration  | mirror    |
| 12-17 14:33:30 |   0291 | False  | right      | after the calibration  | neither   |
| 12-17 14:33:45 |   0291 | False  | right      | after the calibration  | mirror    |
| 12-17 17:38:32 |   0290 | False  | right      | after the calibration  | mirror    |
| 12-17 17:39:15 |   0292 | False  | right      | after the calibration  | as played |
| 12-17 17:39:31 |   0294 | False  | right      | after the calibration  | neither   |
| 12-17 17:39:47 |   0294 | False  | right      | after the calibration  | neither   |
| 12-17 17:40:16 |   0294 | False  | right      | after the calibration  | neither   |
| 12-17 17:40:33 |   0294 | False  | right      | after the calibration  | mirror    |
| 12-17 17:40:42 |   0291 | False  | right      | after the calibration  | mirror    |
| 12-21 15:57:18 |   0290 | False  | right      | after the calibration  | mirror    |
| 12-21 15:57:27 |   0292 | False  | right      | after the calibration  | neither   |
| 12-21 15:57:39 |   0292 | False  | right      | after the calibration  | neither   |
| 12-21 15:57:51 |   0292 | False  | right      | after the calibration  | mirror    |
| 12-21 15:58:04 |   0294 | False  | right      | after the calibration  | mirror    |
| 12-21 15:58:18 |   0291 | False  | right      | after the calibration  | mirror    |
| 12-21 15:58:34 |   0298 | False  | right      | after the calibration  | both      |
| 12-21 15:58:53 |   0289 | False  | right      | after the calibration  | mirror    |
| 12-21 15:59:05 |   0295 | False  | right      | after the calibration  | neither   |
| 12-21 15:59:17 |   0295 | False  | right      | after the calibration  | neither   |
| 12-21 15:59:34 |   0295 | False  | right      | after the calibration  | mirror    |
| 12-21 15:59:51 |   0293 | False  | right      | after the calibration  | as played |
| 12-21 16:00:12 |   0296 | False  | right      | after the calibration  | neither   |
| 12-21 16:00:23 |   0296 | False  | right      | after the calibration  | neither   |
| 12-21 16:00:33 |   0296 | False  | right      | after the calibration  | mirror    |
| 12-21 16:00:49 |   0297 | False  | right      | after the calibration  | neither   |
