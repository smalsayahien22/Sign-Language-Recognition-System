# Weakest 15 words — holdout_02_cnn_transformer_noflip_s0

Held-out person(s): ['02'] · test videos: 7610 · overall top-1: 0.736

| # | word | English | n | acc | most confused with | share | reverse | partner motion rank | val acc | template acc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | يدخن (0183) | smoke | 51 | 0% | يأكل (0160) | 45% | 0% | 9 | 100% | 0% | person-specific |
| 2 | طفل (0223) | child | 51 | 0% | قصير (0227) | 90% | 0% | 19 | 100% | 0% | person-specific |
| 3 | يشوي (0176) | grill | 50 | 0% | يحرث (0177) | 66% | 0% | 1 | 100% | 0% | both |
| 4 | بنت (0199) | girl | 50 | 0% | يأكل (0160) | 100% | 0% | 5 | 100% | 62% | unclear |
| 5 | ينادي (0186) | call | 50 | 2% | باب (0302) | 58% | 0% | 121 | 100% | 0% | person-specific |
| 6 | يقف (0189) | stand | 52 | 4% | يحرث (0177) | 52% | 0% | 135 | 100% | 0% | person-specific |
| 7 | عيب (0297) | fault | 51 | 4% | يأكل (0160) | 45% | 0% | 49 | 100% | 0% | person-specific |
| 8 | يسكت (0165) | silence | 50 | 6% | يدخن (0183) | 42% | 0% | 6 | 100% | 0% | person-specific |
| 9 | إيثار (0269) | preference | 52 | 10% | ذكي (0272) | 37% | 0% | 4 | 100% | 27% | person-specific |
| 10 | ابنة (0217) | daughter | 50 | 12% | عمة (0210) | 42% | 0% | 81 | 100% | 6% | person-specific |
| 11 | أناني (0251) | selfish | 52 | 15% | شعور (0254) | 60% | 0% | 1 | 100% | 29% | both |
| 12 | يسمع (0164) | hear | 51 | 16% | ينادي (0186) | 82% | 0% | 10 | 100% | 0% | person-specific |
| 13 | شابة (0204) | young woman | 53 | 17% | شكراً (0293) | 38% | 0% | 24 | 100% | 30% | person-specific |
| 14 | خطوبة (0220) | engagement | 50 | 24% | سرير (0306) | 50% | 0% | 106 | 100% | 0% | person-specific |
| 15 | غائر من (0244) | to be jealous of | 50 | 24% | غائر على (0245) | 26% | 0% | 12 | 89% | 42% | person-specific |

verdicts (worst 15 printed): {'person-specific': 12, 'both': 2, 'unclear': 1}
verdicts for ALL 4 words with 0% test accuracy: {'both': 1, 'person-specific': 2, 'unclear': 1}

Columns: *share* = fraction of this word's test videos predicted as the partner; *reverse* = fraction of the partner's videos predicted as this word; *partner motion rank* = rank of the partner among the nearest words to this one in motion space measured on the training persons only (1 = nearest); *val acc* = the model's accuracy for this word on the validation videos (persons seen in training, other days); *template acc* = accuracy of a model-free nearest-class-mean matcher (training persons' means) on the held-out person. Verdict: similar-motion = partner rank <= 3; person-specific = val acc >= 70% and template acc < 50% (recognised for seen persons, but the held-out person's version does not match); both = both conditions; unclear = neither.
