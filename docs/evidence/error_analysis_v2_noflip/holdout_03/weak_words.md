# Weakest 15 words — holdout_03_cnn_transformer_noflip_s0

Held-out person(s): ['03'] · test videos: 2457 · overall top-1: 0.772

| # | word | English | n | acc | most confused with | share | reverse | partner motion rank | val acc | template acc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | يحرث (0177) | plow | 50 | 0% | يقف (0189) | 88% | 0% | 8 | 81% | 92% | unclear |
| 2 | طفل (0223) | child | 8 | 0% | سمين (0229) | 88% | 0% | 69 | 100% | 0% | person-specific |
| 3 | قصير (0227) | short | 8 | 0% | طفل (0223) | 75% | 0% | 5 | 100% | 0% | person-specific |
| 4 | غني (0230) | rich | 8 | 0% | يختار (0185) | 75% | 0% | 52 | 100% | 0% | person-specific |
| 5 | خائف (0237) | afraid | 8 | 0% | يقف (0189) | 100% | 86% | 23 | 100% | 100% | unclear |
| 6 | جبان (0241) | coward | 8 | 0% | غائر من (0244) | 50% | 0% | 29 | 100% | 0% | person-specific |
| 7 | ثقيل (0260) | heavy | 8 | 0% | خفيف (0259) | 100% | 0% | 1 | 100% | 25% | both |
| 8 | حسد (0262) | envy | 8 | 0% | ذكي (0272) | 100% | 0% | 5 | 100% | 0% | person-specific |
| 9 | غدر (0264) | betrayal | 8 | 0% | بيت (0299) | 50% | 0% | 15 | 100% | 0% | person-specific |
| 10 | خيانة (0268) | treason | 8 | 0% | تعب (0255) | 88% | 0% | 49 | 94% | 0% | person-specific |
| 11 | بعيد (0275) | far | 8 | 0% | سعيد (مسرور) (0238) | 50% | 0% | 6 | 100% | 0% | person-specific |
| 12 | تحت (0277) | under | 8 | 0% | يدخل (0191) | 62% | 0% | 36 | 100% | 0% | person-specific |
| 13 | قريب (0283) | near | 8 | 0% | أسرة (0192) | 50% | 0% | 16 | 100% | 0% | person-specific |
| 14 | من خلال (0284) | through | 8 | 0% | قريب (0283) | 75% | 0% | 2 | 100% | 0% | both |
| 15 | هنا (0285) | here | 8 | 0% | يمشي (0173) | 62% | 0% | 70 | 100% | 0% | person-specific |

verdicts (worst 15 printed): {'unclear': 2, 'person-specific': 11, 'both': 2}
verdicts for ALL 21 words with 0% test accuracy: {'unclear': 2, 'person-specific': 17, 'both': 2}

Columns: *share* = fraction of this word's test videos predicted as the partner; *reverse* = fraction of the partner's videos predicted as this word; *partner motion rank* = rank of the partner among the nearest words to this one in motion space measured on the training persons only (1 = nearest); *val acc* = the model's accuracy for this word on the validation videos (persons seen in training, other days); *template acc* = accuracy of a model-free nearest-class-mean matcher (training persons' means) on the held-out person. Verdict: similar-motion = partner rank <= 3; person-specific = val acc >= 70% and template acc < 50% (recognised for seen persons, but the held-out person's version does not match); both = both conditions; unclear = neither.
