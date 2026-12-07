# Error analysis of run 84552f6f (split v1_day_based)

Run: `holdout_03_cnn_transformer_flip_s0`, MLflow run `84552f6f7e614fe498700fa02e0629af` (experiment `sujood-ksl`, tag `split_version=v1_day_based`).
Model: cnn_transformer + flip, held-out person 03, best epoch 43. Test top-1 0.671, top-5 0.858, macro-F1 0.586 (2457 videos).
This run is kept only as the **reference that motivated the move to split v2_time_block** (see "What this showed about the split").
Files next to this one: `error_analysis_v1/weak_words.{csv,md}`, `confusion_worst15.png`, `analysis_summary.json` (made by `scripts/analyze_confusion.py`).
The frame comparisons mentioned below show people's faces; the images are kept local (not in git).

## 1. Accuracy is bimodal

35 of 151 words have **0%** test accuracy, 83 words have >= 80%. By word block:

| words | count | mean acc | words at 0% |
|---|---|---|---|
| 160-189 | 30 | 70% | 4 |
| 190-226 | 37 | 83% | 1 |
| 227-261 | 35 | 56% | 10 |
| 262-310 | 49 | 52% | 20 |

30 of the 35 zero-accuracy words are in 0227-0310 (adjectives, feelings, objects, places). Training-set size is not the cause (median 100 train+val videos per word, 50 per person, for zero-acc and good words alike), and capture is not either (all 1920x1080, 30 fps, similar shoulder width in pixels). 120 words have only 8 test videos, 30 words ~50.

## 2. Where each zero-accuracy word goes (most frequent wrong prediction)

| word id | word | English | n test | predicted as (most) | share | partner's own acc | reverse share |
|---|---|---|---|---|---|---|---|
| 0165 | يسكت | silence | 51 | أم (0196) | 90% | 62% | 0% |
| 0183 | يدخن | smoke | 51 | يشم (0166) | 37% | 67% | 0% |
| 0186 | ينادي | call | 50 | خطوبة (0220) | 94% | 50% | 0% |
| 0189 | يقف | stand | 51 | خائف (0237) | 100% | 0% | 100% |
| 0216 | ابن | son | 8 | حفيد (0205) | 100% | 100% | 0% |
| 0227 | قصير | short | 8 | طفل (0223) | 88% | 12% | 0% |
| 0228 | نحيف | thin | 8 | شابة (0204) | 75% | 100% | 0% |
| 0229 | سمين | fat | 8 | سعيد (مسرور) (0238) | 100% | 100% | 0% |
| 0236 | مشوش | deranged | 8 | سقف (0301) | 100% | 100% | 0% |
| 0237 | خائف | afraid | 8 | يقف (0189) | 100% | 0% | 100% |
| 0241 | جبان | coward | 8 | خفيف (0259) | 38% | 100% | 0% |
| 0252 | متكبر | proud | 8 | يستيقظ (0163) | 75% | 100% | 0% |
| 0253 | متواضع | humble | 8 | يسقي (0179) | 100% | 100% | 0% |
| 0257 | احتقار | contempt | 8 | يختار (0185) | 50% | 100% | 0% |
| 0260 | ثقيل | heavy | 8 | خفيف (0259) | 100% | 100% | 0% |
| 0262 | حسد | envy | 8 | ذكي (0272) | 75% | 100% | 0% |
| 0264 | غدر | betrayal | 8 | يدعم (0184) | 50% | 96% | 0% |
| 0266 | لوم | blame | 8 | أخ (0198) | 100% | 62% | 0% |
| 0275 | بعيد | far | 8 | حفيد (0205) | 50% | 100% | 0% |
| 0277 | تحت | under | 8 | طموح (0242) | 62% | 100% | 0% |
| 0283 | قريب | near | 8 | غائر على (0245) | 100% | 88% | 0% |
| 0284 | من خلال | through | 8 | يحب (0174) | 100% | 100% | 0% |
| 0285 | هنا | here | 8 | أخ (0198) | 88% | 62% | 0% |
| 0286 | هناك | there | 8 | يمشي (0173) | 75% | 100% | 0% |
| 0287 | يسار | left | 8 | خائف (0237) | 100% | 0% | 0% |
| 0288 | يمين | right | 8 | يسار (0287) | 88% | 0% | 0% |
| 0289 | أهلا وسهلاً | welcome | 8 | شابة (0204) | 100% | 100% | 0% |
| 0290 | السلام عليكم | greeting | 8 | شابة (0204) | 88% | 100% | 0% |
| 0293 | شكراً | thanks | 8 | مشمئز (0233) | 75% | 100% | 0% |
| 0294 | صديق | friend | 8 | يحب (0174) | 100% | 100% | 0% |
| 0296 | عدو | enemy | 8 | يدخل (0191) | 100% | 100% | 0% |
| 0299 | بيت | house | 8 | جدار (0300) | 50% | 0% | 0% |
| 0300 | جدار | wall | 8 | خلف (0280) | 88% | 100% | 0% |
| 0303 | شباك | window | 8 | يدعم (0184) | 62% | 96% | 0% |
| 0310 | شماعة ( مشجب) | clothes rail | 8 | غائر على (0245) | 62% | 88% | 0% |

Patterns:
- **No shift in the id numbers**: offsets partner-word range from -120 to +65; only 3 of 35 are +-1 (0260->0259 heavy->light, 0288->0287 right->left, 0299->0300 house->wall).
- **Regular swaps**: only one mutual pair, **0189 stand <-> 0237 afraid** (100% both ways); 0287 left also falls into 0237.
- **Mostly many-to-one absorption** by words that themselves work (acc 100%): 0204 (absorbs 0228, 0289, 0290), 0205, 0259, 0184, 0198, 0245, 0174 (2 each).
- Two antonym pairs (heavy->light, right->left) fall into each other's direction. Possible influence of the flip augmentation on side-dependent signs (not tested).

## 3. Frame comparison (person 03 test video vs person 01 train video, frames at 20/40/60/80% of the video; one video each)

| word | what the frames show | reading |
|---|---|---|
| 0189 stand | same hand shape (fingers "standing" on the other palm) for both persons | the sign itself is near-identical to 0237 afraid -> **similar signs** (my automatic verdict "person-specific" was wrong here: the motion descriptor is too coarse) |
| 0237 afraid | same as above, person 01 and 03 alike | similar to 0189 |
| 0227 short | same flat-hand sign; person 03 holds the hand clearly **lower**; the confusion partner "child" is also a low flat hand | style (hand height) |
| 0252 proud | same sequence (hand to face, then finger up); person 01 tilts head and looks up, person 03 keeps the head still | style (head posture) |
| 0229 fat | same idea (fists moving outwards); person 03 uses much **wider, horizontal** arms | style (amplitude) |
| 0216 son | **different**: person 01 starts with a finger at the chin, person 03 moves the hand at chest/waist | probably a different variant of the sign |

So "person-specific style" holds for 4 of the 6 words looked at (0227, 0252, 0229, 0216); 0189/0237 are a genuinely similar pair. One video per person: indicative, not proof.

## 4. 0183 (smoke) and 0186 (call): person 01 vs person 02

Both persons perform the same sign (finger to mouth for smoke, cupped hand at the mouth for call) - **labels are consistent**. Person 01 tilts his head up while person 02 faces the camera.

## 5. What this showed about the split (reason for v2_time_block)

In holdout_03, the words 0160-0189 were recorded by each person in **one single day** (person 01: 2017-09-13, person 02: 2017-11-16). The v1 split took whole recording days into validation, so **all of person 01's videos of 29 words went to val** and train contained only person 02 for them (e.g. 0183: train {02: 51}, val {01: 50}; 0165: person 01 had 2 train videos). Consequences:
- val accuracy for these words (0% for 0183/0186, 17% for 0165) measured cross-person generalisation, not label noise;
- early stopping was driven partly by an unseen-person val set;
- the 4 zero-accuracy words with ~50 test videos (0165, 0183, 0186, 0189) were learned from one signer only.

Split v2 (val = last 15% of each (person, word) by recording time) guarantees train videos for both training persons for every word (min 7 per (person, word), see `splits/report.md`). Runs of the v1 split are not compared with v2 runs.

## Weak-word table (15 lowest, auto-generated)

# Weakest 15 words — holdout_03_cnn_transformer_flip_s0_v1_day_based

Held-out person(s): ['03'] · test videos: 2457 · overall top-1: 0.671

| # | word | English | n | acc | most confused with | share | reverse | partner motion rank | val acc | template acc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | يسكت (0165) | silence | 51 | 0% | أم (0196) | 90% | 0% | 1 | 17% | 0% | similar-motion |
| 2 | يدخن (0183) | smoke | 51 | 0% | يشم (0166) | 37% | 0% | 2 | 0% | 0% | similar-motion |
| 3 | يقف (0189) | stand | 51 | 0% | خائف (0237) | 100% | 100% | 50 | 84% | 0% | person-specific |
| 4 | ينادي (0186) | call | 50 | 0% | خطوبة (0220) | 94% | 0% | 6 | 0% | 0% | unclear |
| 5 | ابن (0216) | son | 8 | 0% | حفيد (0205) | 100% | 0% | 5 | 66% | 100% | unclear |
| 6 | قصير (0227) | short | 8 | 0% | طفل (0223) | 88% | 0% | 5 | 96% | 0% | person-specific |
| 7 | نحيف (0228) | thin | 8 | 0% | شابة (0204) | 75% | 0% | 1 | 96% | 38% | both |
| 8 | سمين (0229) | fat | 8 | 0% | سعيد (مسرور) (0238) | 100% | 0% | 11 | 100% | 100% | unclear |
| 9 | مشوش (0236) | deranged | 8 | 0% | سقف (0301) | 100% | 0% | 2 | 100% | 0% | both |
| 10 | خائف (0237) | afraid | 8 | 0% | يقف (0189) | 100% | 100% | 23 | 100% | 100% | unclear |
| 11 | جبان (0241) | coward | 8 | 0% | خفيف (0259) | 38% | 0% | 38 | 56% | 0% | unclear |
| 12 | متكبر (0252) | proud | 8 | 0% | يستيقظ (0163) | 75% | 0% | 14 | 100% | 0% | person-specific |
| 13 | متواضع (0253) | humble | 8 | 0% | يسقي (0179) | 100% | 0% | 33 | 100% | 0% | person-specific |
| 14 | احتقار (0257) | contempt | 8 | 0% | يختار (0185) | 50% | 0% | 13 | 85% | 0% | person-specific |
| 15 | ثقيل (0260) | heavy | 8 | 0% | خفيف (0259) | 100% | 0% | 1 | 100% | 25% | both |

verdicts (worst 15 printed): {'similar-motion': 2, 'person-specific': 5, 'unclear': 5, 'both': 3}
verdicts for ALL 35 words with 0% test accuracy: {'similar-motion': 2, 'unclear': 9, 'person-specific': 19, 'both': 5}

Columns: *share* = fraction of this word's test videos predicted as the partner; *reverse* = fraction of the partner's videos predicted as this word; *partner motion rank* = rank of the partner among the nearest words to this one in motion space measured on the training persons only (1 = nearest); *val acc* = the model's accuracy for this word on the validation videos (persons seen in training, other days); *template acc* = accuracy of a model-free nearest-class-mean matcher (training persons' means) on the held-out person. Verdict: similar-motion = partner rank <= 3; person-specific = val acc >= 70% and template acc < 50% (recognised for seen persons, but the held-out person's version does not match); both = both conditions; unclear = neither.

Caveat on the automatic verdict column: the "partner motion rank" uses a coarse descriptor (16 time steps of the 142 features, class means over persons 01/02) and the template-matching accuracy is a crude reference; the verdicts are heuristics. Section 3 (looking at frames) overrides them where they disagree.
