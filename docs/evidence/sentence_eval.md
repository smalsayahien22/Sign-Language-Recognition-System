# Sentences: segmentation, words, whole sentences and WER

Made by `scripts/sentence_eval.py` (the code of the game replayed without a camera). Model: `holdout_03_cnn_transformer_noflip_s0/best.pt` (holdout_03: trained on persons 01 and 02, so person 03 is unseen). No training happens here.

Definitions: **signs found = words**: the automatic cutting found exactly as many signs as the sentence has words. **Word accepted**: the star rule of the game (the word is within the top 3 of its sign; the signs are matched to the words in order, `sentences.align`). **Sentence passed**: at least half of the words accepted. **All accepted**: every word accepted. **Free translation**: the top-1 of every sign, written only when its probability is >= the threshold of the game (`free_min_conf`, 40%; it was 50%); **exact** = the written sentence is the right one; **WER** = (substitutions + deletions + insertions) / words of the reference. Intervals: 95% Wilson.

## 1. Real recordings (sentence_recordings/)

No recording yet in `sentence_recordings`. Record sentences in the game (map of the sentences world -> "وضع التسجيل للقياس" -> tap a sentence), then run this script again: the table below is filled by the real numbers. **Until then the numbers of this file come from the simulation of section 2 only.**

## 1b. The sentence attempts of the player (game_attempts/): before / after the trim and the 40% threshold

12 attempts, 34 words, one player, the final model (`final_all_persons_cnn_transformer_noflip_n23`); the signs are the windows the game cut (`signs_untrimmed` of the file; older files have only `signs`, which were not trimmed). The numbers are small: one word is 3% of the table.

| | before (no trim, 50%) | trim only (50%) | threshold only (no trim, 40%) | after (trim + 40%) |
|---|---|---|---|---|
| word: top-1 in its place | 88.2% (30/34; 73-95%) | 94.1% (32/34; 81-98%) | 88.2% (30/34; 73-95%) | 94.1% (32/34; 81-98%) |
| word accepted (game rule, top 3) | 91.2% (31/34; 77-97%) | 94.1% (32/34; 81-98%) | 91.2% (31/34; 77-97%) | 94.1% (32/34; 81-98%) |
| sentence: all words accepted | 75.0% (9/12; 47-91%) | 83.3% (10/12; 55-95%) | 75.0% (9/12; 47-91%) | 83.3% (10/12; 55-95%) |
| free translation: exact sentence | 50.0% (6/12; 25-75%) | 58.3% (7/12; 32-81%) | 58.3% (7/12; 32-81%) | 58.3% (7/12; 32-81%) |
| free translation: WER | 23.5% | 17.6% | 17.6% | 14.7% |
| mean length of a sign | 3.4 s | 2.9 s | 3.4 s | 2.9 s |

The free translation is replayed on the signs of the sentence windows (not on a continuous recording): it is optimistic. Free translation sessions are saved from now on (`game_attempts/free_translation/`), so a real number can be measured from them.

### Does the trim hurt clean dataset signs?

168 clips of person 03 (unseen by holdout_03), the words of the 15 sentences, with and without the trim: top-1 167/168 -> 167/168, accepted 168/168 -> 168/168; the trim cut 74 clips; mean length 45 -> 41 frames.

## 1c. Free translation sessions of the player (game_attempts/free_translation/): the real continuous cutting

7 sessions, 22 signs found by the continuous cutting in 106 s of recording; 20 written by the game (top-1 >= the threshold), 2 left as unsure; mean top-1 confidence 0.77; length of a sign (after the trim) mean 1.8 s, median 1.5 s, 3 of them shorter than 0.8 s (the first versions measured 3.4 s per sign in the sentence windows, the dataset 1.1-1.5 s); 10 signs were read mirrored.

| session | seconds | signs | written | unsure | the game wrote on its own | the text at the end (after the player's edits) |
|---|---|---|---|---|---|---|
| 20261231_153714 | 6 | 1 | 1 | 0 | 0290 | - |
| 20261231_153728 | 12 | 5 | 3 | 2 | 0195 0229 0162 | 0195 0229 0162 |
| 20261231_153749 | 10 | 2 | 2 | 0 | 0169 0304 | 0195 0169 0304 |
| 20261231_153805 | 6 | 1 | 1 | 0 | 0303 | 0195 0169 0303 |
| 20261231_154037 | 13 | 3 | 3 | 0 | 0202 0191 0304 | 0202 0191 0304 |
| 20261231_154109 | 17 | 2 | 2 | 0 | 0165 0162 | 0162 |
| 20261231_154132 | 41 | 8 | 8 | 0 | 0162 0290 0162 0228 0162 0290 0294 0246 | 0294 0246 |

With a reference: 4 sessions, 11 words.

| | the game on its own | with the player's edits |
|---|---|---|
| exact sentence | 25.0% (1/4; 5-70%) | 75.0% (3/4; 30-95%) |
| WER | 90.9% (S 1, D 3, I 6) | 9.1% (S 1, D 0, I 0) |
| signs found = words | 25.0% (1/4; 5-70%) | |
| words right (N - substitutions - deletions, aligned) | 63.6% (7/11; 35-85%) | 90.9% (10/11; 62-98%) |

Without the sessions that found MORE signs than the sentence has words (the player was preparing / moving the hands before): 3 sessions, 9 words, the game on its own: exact 33.3% (1/3; 6-79%), WER 44.4% (S 1, D 3, I 0).

For comparison (section 1b, the same player, the signs are the windows of the word-by-word sentences, not a continuous recording): exact sentences 6/12 -> 7/12 and WER 23.5% -> 14.7% before / after the trim and the 40% threshold. The free translation here is the continuous cutting of a real camera, one session per sentence, so the two are not the same measurement: the sessions are few (the references are what the player said was meant).

## 2. Simulation from the dataset (person 03, unseen by the model)

6 simulated recordings of each of the 15 sentences per gap: the clips of person 03 of its words one after the other, 20 frames of hands down before the first and `gap` frames between the signs and after the last. **This is easier than a camera**: the clips are clean, the resting frames perfect and the pause exactly as long as asked. The gap is the time the player keeps the hands down between two words (the game cuts a sign after 6 frames = 0.2 s with both hands low).

| | gap 4 frames (0.13 s) | gap 8 frames (0.27 s) | gap 12 frames (0.40 s) | gap 24 frames (0.80 s) |
|---|---|---|---|---|
| sentences | 90 | 90 | 90 | 90 |
| words | 228 | 228 | 228 | 228 |
| signs found = words | 20.0% (18/90; 13-29%) | 95.6% (86/90; 89-98%) | 95.6% (86/90; 89-98%) | 95.6% (86/90; 89-98%) |
| every word covered by a sign (IoU >= 0.5) | 22.8% (52/228; 18-29%) | 91.7% (209/228; 87-95%) | 91.7% (209/228; 87-95%) | 91.7% (209/228; 87-95%) |
| stray signs (no word) | 3 | 1 | 1 | 1 |
| word: top-1 in its place | 36.8% (84/228; 31-43%) | 83.8% (191/228; 78-88%) | 83.8% (191/228; 78-88%) | 83.8% (191/228; 78-88%) |
| word accepted (game rule) | 46.9% (107/228; 41-53%) | 96.9% (221/228; 94-99%) | 96.9% (221/228; 94-99%) | 96.9% (221/228; 94-99%) |
| sentence passed | 54.4% (49/90; 44-64%) | 100.0% (90/90; 96-100%) | 100.0% (90/90; 96-100%) | 100.0% (90/90; 96-100%) |
| sentence: all words accepted | 18.9% (17/90; 12-28%) | 92.2% (83/90; 85-96%) | 92.2% (83/90; 85-96%) | 92.2% (83/90; 85-96%) |
| free: exact sentence (threshold 40%) | 12.2% (11/90; 7-21%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) |
| free: WER (threshold 40%) | 75.9% (S 32, D 141, I 0) | 32.0% (S 64, D 8, I 1) | 32.0% (S 64, D 8, I 1) | 32.0% (S 64, D 8, I 1) |
| free: exact sentence (old threshold 50%) | 12.2% (11/90; 7-21%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) |
| free: WER (old threshold 50%) | 77.2% (S 27, D 149, I 0) | 32.9% (S 58, D 16, I 1) | 32.9% (S 58, D 16, I 1) | 32.9% (S 58, D 16, I 1) |
| free: exact sentence (no threshold) | 12.2% (11/90; 7-21%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) | 42.2% (38/90; 33-53%) |
| free: WER (no threshold) | 73.7% (S 58, D 110, I 0) | 32.0% (S 69, D 3, I 1) | 32.0% (S 69, D 3, I 1) | 32.0% (S 69, D 3, I 1) |

### Oracle: the signs are the true clips (no cutting)

| | oracle |
|---|---|
| word: top-1 | 99.6% (227/228; 98-100%) |
| word accepted (game rule) | 100.0% (228/228; 98-100%) |
| sentence: all words top-1 (free translation, no threshold) | 98.9% (89/90; 94-100%) |
| sentence: all words accepted | 100.0% (90/90; 96-100%) |
| product of the isolated top-1 of the words of a sentence (prediction) | 98.9% |

## Findings of this run (simulation)

- Signs found = words: gap 4 frames: 20.0%; gap 8 frames: 95.6%; gap 12 frames: 95.6%; gap 24 frames: 95.6%. A pause of 4 frames (0.13 s) is shorter than the 6 frames the cutting needs to end a sign, so the words are joined.
- From a pause of 8 frames (0.27 s) the numbers do not change any more: the cutting needs only a short pause when the hands really go down.
- The cutting costs recognition: with the true signs (oracle) the top-1 of the words is 99.6%, with the signs found it is 83.8% (the word accepted by the game rule: 96.9%, because within the top 3 is forgiving). The signs found cover the true sign (IoU >= 0.5) for 91.7% of the words: the cut is sometimes shorter than the sign.
- Free translation (written when >= 40% sure): exact sentence 42.2%, WER 32.0%; most errors are deletions (a sign under the threshold is not written).

## What changed since the first version of this file

- **The trim** (cutting the hands rising / the wait with the hands up / the hands going down off every sign of a word window and of the free translation) and **the free translation threshold 50% -> 40%**: measured on the player's own attempts in section 1b (the table there has all four combinations). The simulation of this section is a continuous recording: the trim does not touch it, only the threshold does (rows "threshold 40%" and "old threshold 50%").
- **The free translation of the simulation now picks the clearer of the two orientations (as played / mirrored), like the game does** (Engine._free_sign), where the first version of this file used the sign as played. On clean dataset clips no mirroring is needed, so a mirrored guess that is only more confident costs accuracy here (free exact sentence 62.2% and WER 20.6% in the first version at the same gaps, 8 frames and more). These numbers are therefore not comparable with the first version; the player's attempts (section 1b) are the ones that matter, and there the clearer orientation helps (6/12 against 5/12 exact sentences).

## Reading

- The words of the 15 sentences are the ones the model knows best (84-100% in the three folds), so their accuracy is higher than the 76% top-1 of all 151 words on a new person.
- The simulation separates two errors: the cutting (rows "signs found", "covered", "stray") and the recognition (the oracle). The gap between the oracle and a gap column is the cost of the automatic cutting.
- A pause shorter than the 6 frames the cutting needs to end a sign joins two words into one sign (fewer signs than words); the table shows how this changes with the pause.
- Not covered by the simulation: a live camera (3.5x longer signs than the dataset, see `game_attempts_analysis.md`), extra movements between the words, the position of the hands at rest, other people, the hand side of the player. The real recordings are the numbers to quote.
