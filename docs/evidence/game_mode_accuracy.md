# Game mode accuracy (no training): how the star rule behaves on the dataset

Made by `scripts/game_mode_accuracy.py`. Models: the three leave-one-signer-out `cnn_transformer` runs **without flip** (`holdout_0X_cnn_transformer_noflip_s0`); every test video of the HELD-OUT person is classified as a whole video (no live segmentation, no camera). Rule (`src/game/game_config.json`): 3 stars = requested word first and >= 50%, 2 stars = first, 1 star = within the top 3, otherwise fail.

## The requested word is the right one

| held-out person | videos | top-1 | within top-2 | within top-3 (= accepted) | 3 stars | 2 stars | 1 star | fail |
|---|---|---|---|---|---|---|---|---|
| 01 | 7502 | 78.7% | 87.0% | 90.0% | 70.6% | 8.1% | 11.3% | 10.0% |
| 02 | 7610 | 73.6% | 82.9% | 86.5% | 68.9% | 4.7% | 12.9% | 13.5% |
| 03 | 2457 | 77.2% | 88.4% | 91.5% | 73.8% | 3.4% | 14.3% | 8.5% |
| **all 3 folds** | 17569 | 76.3% | 85.4% | 88.7% | 70.3% | 5.9% | 12.4% | 11.3% |

## A WRONG word is accepted (false acceptance)

For every video a wrong word is treated as if it were the requested one, and the same star rule is applied. 'Exact' = the expectation over all 150 wrong words (= wrong words inside the model's top 3 / 150); 'random draw' = one seeded random wrong word per video. 'Same world' draws the wrong word from the world of the true word (more confusable words, what a game round would show).

| held-out person | accepted, any wrong word (exact) | random draw | accepted, wrong word of the same world (exact) | random draw | wrongly given 3 / 2 / 1 stars (exact) |
|---|---|---|---|---|---|
| 01 | 1.4% | 1.2% | 2.4% | 2.2% | 0.1% / 0.1% / 1.3% |
| 02 | 1.4% | 1.5% | 2.3% | 2.0% | 0.1% / 0.1% / 1.2% |
| 03 | 1.4% | 1.1% | 2.4% | 2.3% | 0.1% / 0.0% / 1.2% |
| **all 3 folds** | 1.4% | 1.5% | 2.4% | 2.4% | 0.1% / 0.1% / 1.3% |

## Per world (all 3 folds)

| world | videos | top-1 | 3 stars | accepted (top-3) |
|---|---|---|---|---|
| التحيات | 434 | 90.6% | 81.3% | 95.6% |
| العائلة | 3466 | 69.3% | 65.2% | 81.7% |
| الأفعال | 4664 | 74.8% | 70.2% | 88.9% |
| العلاقات | 652 | 81.1% | 71.0% | 89.6% |
| الأماكن والاتجاهات | 1735 | 78.2% | 72.6% | 88.2% |
| البيت | 1304 | 87.3% | 84.0% | 93.6% |
| الصفات والمشاعر | 5314 | 77.0% | 68.8% | 91.4% |

Challenge words (mean accuracy < 65%) vs the others:

| words | videos | top-1 | accepted (top-3) |
|---|---|---|---|
| challenge words | 4815 | 50.1% | 72.0% |
| other words | 12754 | 86.2% | 95.0% |

## Reading

- A player who signs like the dataset signers (whole-video, held-out person) is accepted for the right word 88.7% of the time, with 3 stars 70.3%; a WRONG word is accepted 1.4% of the time (within the top 3 of the model), 2.4% when it comes from the same world.
- Because of the 'top 3 = 1 star' rule one star is cheap (the model has 3 guesses): a wrong word of the same world is accepted a little more often than a random wrong word. Two and three stars need the requested word to be the first guess, and a wrong word almost never gets them.
- Not covered: the live camera (different framing and speed), the automatic cutting of the sign, a player who signs with the right hand, and the final model (trained on all three persons; its accuracy on a new person is expected to be similar or a little better, not measured).
