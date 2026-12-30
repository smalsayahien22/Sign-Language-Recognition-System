# Arranging the signs into a sentence with a small language model (optional)

Written by `scripts/qwen_eval.py` on SUJOOD (Windows 11); model `qwen3:1.7b` in Ollama, `think: false`, `temperature: 0`, time limit 8 s, `keep_alive` 30 min. The model is only used to **show and speak** the sentence: the evaluation of the signs never uses it.

## Summary

| | |
|---|---|
| combinations | 35 (15 sentences of the game + 20 other combinations of the 151 words) |
| answer passed the check of the program (shown to the player) | **29 / 35** (83%) |
| fell back to the signs as they are | 6 (6 failed the check, 0 no answer / too slow) |
| passed the check and equal to the reference | 27 / 29 |
| passed the check but different from the reference (to review by a person) | **2** |
| time per request, median / p90 (answers received) | **2.48 s / 2.59 s** |
| first request of the run, before the 35 (if the model is not loaded yet Ollama has to read it from the disk: 8.5 s on the very first try on this computer, more than the time limit, which is why the game warms the model up when it starts) | 2.8 s |

The time is the time of the whole request on this computer; with the model already loaded (the game loads it when it starts, and keeps it 30 minutes). A request is made only after a result or when the free translation is stopped, never while the player records, and it never blocks the page.

## Before and after (the same 35 combinations)

> **Important: the examples of the prompt were chosen on these same 35 combinations** (several versions of the examples were tried on them and the best one was kept; the examples themselves are never one of the 35). So the numbers of v2 and v3 are a little optimistic: on new sentences expect a bit less.

- **v1**: a prompt with 2 examples; the check looked only for the signs and for added words.
- **v2**: 8 examples; two more checks: the first noun comes before the second (the one who acts before the object), and the verb starts with ت for a woman (أم أخت بنت جدة خالة عمة شابة ابنة) and with ي for a man. A failed check = the signs as they are.
- **v3** (the final one): one more check, the nouns have ال (not the greetings, not an expression of two words like ابن الأخت, not adjectives / verbs / places); and when the subject is a woman and the verb starts with ي, the program changes only that first letter to ت and runs ALL the checks again.

| | v1: first prompt | v2: 8 examples + order and gender checks | v3: + ال check and automatic gender fix (now) |
|---|---|---|---|
| answers shown to the player (passed all checks) | 28 / 35 | 29 / 35 | 29 / 35 |
| equal to the reference | 18 | 26 | 27 |
| shown but different from the reference | 10 | 3 | 2 |
| of these, wrong Arabic (a person's decision: `qwen_judgement.json`) | **10** | **3** | **2** |
| went back to the signs | 7 | 6 | 6 |
| answers corrected by the program (ي→ت) | - | - | 3 |
| time per request, median | 2.49 s | 2.47 s | 2.48 s |

The checks of v3 alone, applied to the answers of v1, would have stopped 9 of the 10 answers of v1 that differ from the reference.

## Rule of the check (ordering.validate)

One line of Arabic letters; the first noun comes before the second; a woman as the first noun = the verb starts with ت, a man = ي; every sign is in the sentence (itself, with ال, with a joined preposition و ف ب ل ك, the verb turned feminine ي→ت, a tanween alef); the nouns have ال; any other word must be one of: في على إلى من أن و. Anything else (a new noun, verb, adjective, pronoun, a second line, Latin letters) = the signs are shown as they are, without any error.

## Every combination

| # | signs | answer | check | time | reference (same rule) | |
|---|---|---|---|---|---|---|
| game s01 | السلام عليكم + جار | *(signs as they are)* new words: يسلم | failed | 2.54 s | السلام عليكم الجار |  |
| game s02 | السلام عليكم + صديق | *(signs as they are)* the sign 'السلام عليكم' is not in the sentence | failed | 2.50 s | السلام عليكم الصديق |  |
| game s03 | تفضل + صديق | تفضل الصديق | passed | 2.43 s | تفضل الصديق |  |
| game s04 | أب + يفتح + باب | يفتح الأب الباب | passed | 2.48 s | يفتح الأب الباب |  |
| game s05 | رجل + يدخل + غرفة | يدخل الرجل الغرفة | passed | 2.48 s | يدخل الرجل الغرفة |  |
| game s06 | رجل + يحب + أسرة | يحب الرجل الأسرة | passed | 2.50 s | يحب الرجل الأسرة |  |
| game s07 | أب + يبني + بيت | يبني الأب البيت | passed | 2.42 s | يبني الأب البيت |  |
| game s08 | رضيع + ينام | ينام الرضيع | passed | 2.53 s | ينام الرضيع |  |
| game s09 | صديق + يقفل + شباك | يقفل الصديق على الشباك | passed | 2.63 s | يقفل الصديق الشباك | REVIEW |
| game s10 | جار + كريم | *(signs as they are)* new words: تبني | failed | 2.57 s | الجار كريم |  |
| game s11 | رضيع + يستحم | يستحم الرضيع | passed | 2.49 s | يستحم الرضيع |  |
| game s12 | أب + يدخل + بيت | يدخل الأب البيت | passed | 2.44 s | يدخل الأب البيت |  |
| game s13 | أب + يأكل | يأكل الأب | passed | 2.37 s | يأكل الأب |  |
| game s14 | رجل + يفتح + شباك | يفتح الرجل الشباك | passed | 2.45 s | يفتح الرجل الشباك |  |
| game s15 | جار + يدخل + بيت | يدخل الجار البيت | passed | 2.47 s | يدخل الجار البيت |  |
| extra 01 | أم + يشرب | تشرب الأم | passed | 2.42 s | تشرب الأم |  |
| extra 02 | طفل + يأكل | يأكل الطفل | passed | 2.37 s | يأكل الطفل |  |
| extra 03 | أخت + يدخل + غرفة | تدخل الأخت الغرفة | passed | 2.58 s | تدخل الأخت الغرفة |  |
| extra 04 | جدة + يحب + طفل | تحب الجدة الطفل | passed | 2.48 s | تحب الجدة الطفل |  |
| extra 05 | شاب + يكسر + شباك | يكسر الشاب الشباك | passed | 2.51 s | يكسر الشاب الشباك |  |
| extra 06 | أم + يفتح + باب | تفتح الأم الباب | passed | 2.47 s | تفتح الأم الباب |  |
| extra 07 | جد + يستيقظ | يستيقظ الجد | passed | 2.54 s | يستيقظ الجد |  |
| extra 08 | بنت + يمشي | تمشي البنت | passed | 2.47 s | تمشي البنت |  |
| extra 09 | أب + يساعد + ابن | *(signs as they are)* definite: the noun 'ابن' must have ال | failed | 2.54 s | يساعد الأب الابن |  |
| extra 10 | ضيف + يدخل + بيت | يدخل الضيف البيت | passed | 2.46 s | يدخل الضيف البيت |  |
| extra 11 | رجل + يزرع | يزرع الرجل | passed | 2.48 s | يزرع الرجل |  |
| extra 12 | صديق + يسمع + أم | *(signs as they are)* definite: the noun 'أم' must have ال | failed | 2.51 s | يسمع الصديق الأم |  |
| extra 13 | أخ + يصعد | يصعد الأخ | passed | 2.36 s | يصعد الأخ |  |
| extra 14 | شابة + يسقي | تسقي الشابة | passed | 2.44 s | تسقي الشابة |  |
| extra 15 | جار + يبني + غرفة | يبني الجار الغرفة | passed | 2.59 s | يبني الجار الغرفة |  |
| extra 16 | أم + يحب + رضيع | تحب الأم الرضيع | passed | 2.52 s | تحب الأم الرضيع |  |
| extra 17 | طفل + ينام + سرير | ينام الطفل على السرير | passed | 2.65 s | ينام الطفل على السرير |  |
| extra 18 | رجل + يشرب | يشرب الرجل | passed | 2.39 s | يشرب الرجل |  |
| extra 19 | أب + يكره + كذاب | يكره الأب كذاب | passed | 2.60 s | يكره الأب الكذاب | REVIEW |
| extra 20 | أخت + يختار + هدية | *(signs as they are)* definite: the noun 'أخت' must have ال | failed | 2.53 s | تختار الأخت الهدية |  |

## The sentences world

The 15 sentences are known, so they are arranged once in `src/game/ordering_fixed.json` (reviewed by a person) and the game reads them from there: no model is asked, instant, always right. The language model is used by the free translation only.

| # | signs | arranged sentence |
|---|---|---|
| s01 | السلام عليكم + جار | السلام عليكم يا جار |
| s02 | السلام عليكم + صديق | السلام عليكم يا صديق |
| s03 | تفضل + صديق | تفضّل يا صديق |
| s04 | أب + يفتح + باب | يفتح الأب الباب |
| s05 | رجل + يدخل + غرفة | يدخل الرجل الغرفة |
| s06 | رجل + يحب + أسرة | يحب الرجل الأسرة |
| s07 | أب + يبني + بيت | يبني الأب البيت |
| s08 | رضيع + ينام | ينام الرضيع |
| s09 | صديق + يقفل + شباك | يقفل الصديق الشباك |
| s10 | جار + كريم | الجار كريم |
| s11 | رضيع + يستحم | يستحم الرضيع |
| s12 | أب + يدخل + بيت | يدخل الأب البيت |
| s13 | أب + يأكل | يأكل الأب |
| s14 | رجل + يفتح + شباك | يفتح الرجل الشباك |
| s15 | جار + يدخل + بيت | يدخل الجار البيت |

## To review by a person

These answers passed the check (no new word) but differ from the reference. The order of the words can be a valid choice; mark each one:

| # | signs | model | reference |
|---|---|---|---|
| game s09 | صديق + يقفل + شباك | يقفل الصديق على الشباك | يقفل الصديق الشباك |
| extra 19 | أب + يكره + كذاب | يكره الأب كذاب | يكره الأب الكذاب |

Answers that failed the check (the player would see the signs only):

| # | signs | raw answer | why |
|---|---|---|---|
| game s01 | السلام عليكم + جار | يسلم السلام عليكم الجار | new words: يسلم |
| game s02 | السلام عليكم + صديق | سلام عليكم الصديق | the sign 'السلام عليكم' is not in the sentence |
| game s10 | جار + كريم | تبنّي الجار الكريم | new words: تبني |
| extra 09 | أب + يساعد + ابن | يساعد الأب ابن | definite: the noun 'ابن' must have ال |
| extra 12 | صديق + يسمع + أم | يسمع الصديق أم | definite: the noun 'أم' must have ال |
| extra 20 | أخت + يختار + هدية | يختار أخت الهدية | definite: the noun 'أخت' must have ال |

## Limits

- One run, `temperature: 0` (the same answer each time on the same model and the same computer); 35 combinations are a small sample.
- The references are written by one person with the rule above; a different word order can be correct Arabic.
- The check guarantees that no word is invented; it does not guarantee that the sentence means what the signer meant.
