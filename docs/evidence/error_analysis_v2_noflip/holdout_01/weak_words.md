# Weakest 15 words — holdout_01_cnn_transformer_noflip_s0

Held-out person(s): ['01'] · test videos: 7502 · overall top-1: 0.787

| # | word | English | n | acc | most confused with | share | reverse | partner motion rank | val acc | template acc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | يشم (0166) | inhale | 50 | 0% | يأكل (0160) | 100% | 0% | 3 | 100% | 0% | both |
| 2 | ينادي (0186) | call | 50 | 0% | يسمع (0164) | 98% | 0% | 17 | 100% | 0% | person-specific |
| 3 | أخ (0198) | brother | 50 | 0% | هنا (0285) | 40% | 0% | 11 | 100% | 0% | person-specific |
| 4 | ابن الأخت (0214) | nephew | 50 | 0% | ابنة (0217) | 100% | 0% | 37 | 100% | 2% | person-specific |
| 5 | طفل (0223) | child | 50 | 0% | صبر (0265) | 32% | 0% | 60 | 100% | 0% | person-specific |
| 6 | ودود (0246) | affectionate | 50 | 0% | قلق (0235) | 56% | 0% | 33 | 100% | 32% | person-specific |
| 7 | يشوي (0176) | grill | 50 | 2% | يقف (0189) | 78% | 0% | 25 | 100% | 0% | person-specific |
| 8 | ابن الأخ (0213) | nephew | 50 | 2% | ابن (0216) | 96% | 0% | 58 | 100% | 0% | person-specific |
| 9 | ذكي (0272) | intelligent | 50 | 6% | يسمع (0164) | 40% | 0% | 10 | 100% | 0% | person-specific |
| 10 | بخيل (0248) | miserly | 50 | 14% | أناني (0251) | 84% | 0% | 35 | 100% | 0% | person-specific |
| 11 | يستيقظ (0163) | wake up | 50 | 16% | يفكر (0181) | 84% | 0% | 13 | 100% | 30% | person-specific |
| 12 | جد (0194) | grandfather | 50 | 20% | أناني (0251) | 80% | 0% | 8 | 100% | 34% | person-specific |
| 13 | أخت (0197) | sister | 50 | 20% | ابنة (0217) | 78% | 0% | 47 | 100% | 0% | person-specific |
| 14 | يسقي (0179) | irrigate | 50 | 22% | الحق (0267) | 78% | 0% | 39 | 100% | 16% | person-specific |
| 15 | بنت (0199) | girl | 50 | 24% | يأكل (0160) | 34% | 26% | 3 | 100% | 0% | both |

verdicts (worst 15 printed): {'both': 2, 'person-specific': 13}
verdicts for ALL 6 words with 0% test accuracy: {'both': 1, 'person-specific': 5}

Columns: *share* = fraction of this word's test videos predicted as the partner; *reverse* = fraction of the partner's videos predicted as this word; *partner motion rank* = rank of the partner among the nearest words to this one in motion space measured on the training persons only (1 = nearest); *val acc* = the model's accuracy for this word on the validation videos (persons seen in training, other days); *template acc* = accuracy of a model-free nearest-class-mean matcher (training persons' means) on the held-out person. Verdict: similar-motion = partner rank <= 3; person-specific = val acc >= 70% and template acc < 50% (recognised for seen persons, but the held-out person's version does not match); both = both conditions; unclear = neither.
