# Arranging the signs into a sentence with a small language model (optional)

Written by `scripts/qwen_eval.py` on SUJOOD (Windows 11); model `qwen3:1.7b` in Ollama, `think: false`, `temperature: 0`, time limit 8 s, `keep_alive` 30 min. The model is only used to **show and speak** the sentence: the evaluation of the signs never uses it.

## Summary

| | |
|---|---|
| combinations | 35 (15 sentences of the game + 20 other combinations of the 151 words) |
| answer passed the check of the program (shown to the player) | **28 / 35** (80%) |
| fell back to the signs as they are | 7 (7 failed the check, 0 no answer / too slow) |
| passed the check and equal to the reference | 18 / 28 |
| passed the check but different from the reference (to review by a person) | **10** |
| time per request, median / p90 (answers received) | **2.49 s / 2.93 s** |
| first request of the run, before the 35 (if the model is not loaded yet Ollama has to read it from the disk: 8.5 s on the very first try on this computer, more than the time limit, which is why the game warms the model up when it starts) | 2.8 s |

The time is the time of the whole request on this computer; with the model already loaded (the game loads it when it starts, and keeps it 30 minutes). A request is made only after a result or when the free translation is stopped, never while the player records, and it never blocks the page.

## Rule of the check (ordering.validate)

One line of Arabic letters; every sign is in the sentence (itself, with ال, with a joined preposition و ف ب ل ك, the verb turned feminine ي→ت, a tanween alef); any other word must be one of: في على إلى من أن و. Anything else (a new noun, verb, adjective, pronoun, a second line, Latin letters) = the signs are shown as they are, without any error.

## Every combination

| # | signs | answer | check | time | reference (same rule) | |
|---|---|---|---|---|---|---|
| game s01 | السلام عليكم + جار | *(signs as they are)* the sign 'السلام عليكم' is not in the sentence | failed | 2.44 s | السلام عليكم الجار |  |
| game s02 | السلام عليكم + صديق | *(signs as they are)* the sign 'السلام عليكم' is not in the sentence | failed | 2.47 s | السلام عليكم الصديق |  |
| game s03 | تفضل + صديق | تفضل الصديق | passed | 2.43 s | تفضل الصديق |  |
| game s04 | أب + يفتح + باب | يفتح الأب الباب | passed | 2.47 s | يفتح الأب الباب |  |
| game s05 | رجل + يدخل + غرفة | يدخل الرجل الغرفة | passed | 2.50 s | يدخل الرجل الغرفة |  |
| game s06 | رجل + يحب + أسرة | يحب الرجل الأسرة | passed | 2.92 s | يحب الرجل الأسرة |  |
| game s07 | أب + يبني + بيت | يبني الاب البيت | passed | 2.77 s | يبني الأب البيت |  |
| game s08 | رضيع + ينام | ينام الرضيع | passed | 2.45 s | ينام الرضيع |  |
| game s09 | صديق + يقفل + شباك | يقفل الصديق الشباك | passed | 3.02 s | يقفل الصديق الشباك |  |
| game s10 | جار + كريم | كريم الجار | passed | 2.58 s | الجار كريم | REVIEW |
| game s11 | رضيع + يستحم | *(signs as they are)* the sign 'يستحم' is not in the sentence | failed | 2.43 s | يستحم الرضيع |  |
| game s12 | أب + يدخل + بيت | يدخل الأب البيت | passed | 2.78 s | يدخل الأب البيت |  |
| game s13 | أب + يأكل | يأكل الأب | passed | 2.56 s | يأكل الأب |  |
| game s14 | رجل + يفتح + شباك | يفتح الرجل الشباك | passed | 2.48 s | يفتح الرجل الشباك |  |
| game s15 | جار + يدخل + بيت | يدخل الجار البيت | passed | 2.78 s | يدخل الجار البيت |  |
| extra 01 | أم + يشرب | يشرب الأم | passed | 2.42 s | تشرب الأم | REVIEW |
| extra 02 | طفل + يأكل | يأكل الطفل | passed | 2.35 s | يأكل الطفل |  |
| extra 03 | أخت + يدخل + غرفة | *(signs as they are)* the sign 'اخت' is not in the sentence | failed | 2.99 s | تدخل الأخت الغرفة |  |
| extra 04 | جدة + يحب + طفل | يحب الجدة الطفل | passed | 2.46 s | تحب الجدة الطفل | REVIEW |
| extra 05 | شاب + يكسر + شباك | يكسر الشاب الشباك | passed | 2.53 s | يكسر الشاب الشباك |  |
| extra 06 | أم + يفتح + باب | يفتح الأم الباب | passed | 2.48 s | تفتح الأم الباب | REVIEW |
| extra 07 | جد + يستيقظ | *(signs as they are)* the sign 'جد' is not in the sentence | failed | 2.41 s | يستيقظ الجد |  |
| extra 08 | بنت + يمشي | يمشي البنت | passed | 2.47 s | تمشي البنت | REVIEW |
| extra 09 | أب + يساعد + ابن | يساعد الابن أب | passed | 2.92 s | يساعد الأب الابن | REVIEW |
| extra 10 | ضيف + يدخل + بيت | يدخل الضيف البيت | passed | 2.83 s | يدخل الضيف البيت |  |
| extra 11 | رجل + يزرع | *(signs as they are)* the sign 'يزرع' is not in the sentence | failed | 2.47 s | يزرع الرجل |  |
| extra 12 | صديق + يسمع + أم | يسمع الصديق الأم | passed | 2.85 s | يسمع الصديق الأم |  |
| extra 13 | أخ + يصعد | يصعد الأخ | passed | 2.68 s | يصعد الأخ |  |
| extra 14 | شابة + يسقي | يسقي الشابة | passed | 2.43 s | تسقي الشابة | REVIEW |
| extra 15 | جار + يبني + غرفة | يبني الجار الغرفة | passed | 2.93 s | يبني الجار الغرفة |  |
| extra 16 | أم + يحب + رضيع | يحب الأم الرضيع | passed | 2.89 s | تحب الأم الرضيع | REVIEW |
| extra 17 | طفل + ينام + سرير | تنام الطفل سرير | passed | 2.47 s | ينام الطفل على السرير | REVIEW |
| extra 18 | رجل + يشرب | يشرب الرجل | passed | 2.40 s | يشرب الرجل |  |
| extra 19 | أب + يكره + كذاب | يكره الاب كذاب | passed | 3.02 s | يكره الأب الكذاب | REVIEW |
| extra 20 | أخت + يختار + هدية | *(signs as they are)* the sign 'يختار' is not in the sentence | failed | 2.49 s | تختار الأخت الهدية |  |

## To review by a person

These answers passed the check (no new word) but differ from the reference. The order of the words can be a valid choice; mark each one:

| # | signs | model | reference |
|---|---|---|---|
| game s10 | جار + كريم | كريم الجار | الجار كريم |
| extra 01 | أم + يشرب | يشرب الأم | تشرب الأم |
| extra 04 | جدة + يحب + طفل | يحب الجدة الطفل | تحب الجدة الطفل |
| extra 06 | أم + يفتح + باب | يفتح الأم الباب | تفتح الأم الباب |
| extra 08 | بنت + يمشي | يمشي البنت | تمشي البنت |
| extra 09 | أب + يساعد + ابن | يساعد الابن أب | يساعد الأب الابن |
| extra 14 | شابة + يسقي | يسقي الشابة | تسقي الشابة |
| extra 16 | أم + يحب + رضيع | يحب الأم الرضيع | تحب الأم الرضيع |
| extra 17 | طفل + ينام + سرير | تنام الطفل سرير | ينام الطفل على السرير |
| extra 19 | أب + يكره + كذاب | يكره الاب كذاب | يكره الأب الكذاب |

Answers that failed the check (the player would see the signs only):

| # | signs | raw answer | why |
|---|---|---|---|
| game s01 | السلام عليكم + جار | سلام عليكم الجار | the sign 'السلام عليكم' is not in the sentence |
| game s02 | السلام عليكم + صديق | سلام عليكم الصديق | the sign 'السلام عليكم' is not in the sentence |
| game s11 | رضيع + يستحم | استحم الرضيع | the sign 'يستحم' is not in the sentence |
| extra 03 | أخت + يدخل + غرفة | أخت + يدخل + غرفة -> يدخل الأخوة الغرفة | the sign 'اخت' is not in the sentence |
| extra 07 | جد + يستيقظ | يجد الولد | the sign 'جد' is not in the sentence |
| extra 11 | رجل + يزرع | يرعّم الرجل | the sign 'يزرع' is not in the sentence |
| extra 20 | أخت + يختار + هدية | اخت أختي هدية | the sign 'يختار' is not in the sentence |

## Limits

- One run, `temperature: 0` (the same answer each time on the same model and the same computer); 35 combinations are a small sample.
- The references are written by one person with the rule above; a different word order can be correct Arabic.
- The check guarantees that no word is invented; it does not guarantee that the sentence means what the signer meant.
