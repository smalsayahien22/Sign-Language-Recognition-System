# Sentences: segmentation, words, whole sentences and WER

Made by `scripts/sentence_eval.py` (the code of the game replayed without a camera). Model: `holdout_03_cnn_transformer_noflip_s0/best.pt` (holdout_03: trained on persons 01 and 02, so person 03 is unseen). No training happens here.

Definitions: **signs found = words**: the automatic cutting found exactly as many signs as the sentence has words. **Word accepted**: the star rule of the game (the word is within the top 3 of its sign; the signs are matched to the words in order, `sentences.align`). **Sentence passed**: at least half of the words accepted. **All accepted**: every word accepted. **Free translation**: the top-1 of every sign, written only when its probability is >= 50%; **exact** = the written sentence is the right one; **WER** = (substitutions + deletions + insertions) / words of the reference. Intervals: 95% Wilson.

## 1. Real recordings (sentence_recordings/)

No recording yet in `sentence_recordings`. Record sentences in the game (map of the sentences world -> "وضع التسجيل للقياس" -> tap a sentence), then run this script again: the table below is filled by the real numbers. **Until then the numbers of this file come from the simulation of section 2 only.**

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
| free: exact sentence (>= 50%) | 13.3% (12/90; 8-22%) | 62.2% (56/90; 52-72%) | 62.2% (56/90; 52-72%) | 62.2% (56/90; 52-72%) |
| free: WER (>= 50%) | 75.9% (S 5, D 168, I 0) | 20.6% (S 19, D 27, I 1) | 20.6% (S 19, D 27, I 1) | 20.6% (S 19, D 27, I 1) |
| free: exact sentence (no threshold) | 17.8% (16/90; 11-27%) | 67.8% (61/90; 58-77%) | 67.8% (61/90; 58-77%) | 67.8% (61/90; 58-77%) |
| free: WER (no threshold) | 64.9% (S 38, D 110, I 0) | 17.5% (S 36, D 3, I 1) | 17.5% (S 36, D 3, I 1) | 17.5% (S 36, D 3, I 1) |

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
- Free translation (written when >= 50% sure): exact sentence 62.2%, WER 20.6%; most errors are deletions (a sign under 50% is not written).

## Reading

- The words of the 15 sentences are the ones the model knows best (84-100% in the three folds), so their accuracy is higher than the 76% top-1 of all 151 words on a new person.
- The simulation separates two errors: the cutting (rows "signs found", "covered", "stray") and the recognition (the oracle). The gap between the oracle and a gap column is the cost of the automatic cutting.
- A pause shorter than the 6 frames the cutting needs to end a sign joins two words into one sign (fewer signs than words); the table shows how this changes with the pause.
- Not covered by the simulation: a live camera (3.5x longer signs than the dataset, see `game_attempts_analysis.md`), extra movements between the words, the position of the hands at rest, other people, the hand side of the player. The real recordings are the numbers to quote.
