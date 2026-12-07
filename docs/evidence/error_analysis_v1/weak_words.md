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
