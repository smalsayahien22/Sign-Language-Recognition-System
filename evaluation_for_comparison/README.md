# تقييم ConvTransformer (بدون flip) للمقارنة مع Conv1D+BiGRU وSiFormer

كل شي هون **تقييم** لـ checkpoints موجودة، بدون أي تدريب جديد: `outputs/runs/holdout_01/02/03_cnn_transformer_noflip_s0/best.pt`.
بيتولّد بالأمر `python scripts/evaluate_for_comparison.py` (والتوقيت بـ `scripts/time_inference.py`).

| الملف | شو فيه |
|---|---|
| `summary.json` | كل الأرقام: الموديل، البروتوكول، الـ 3 folds، المتوسط ± الانحراف، الكلستر، محاولات اللعبة |
| `per_fold.csv` | نفس أرقام الـ folds بجدول واحد |
| `clustering.json` | الكلستر على الـ embeddings (نفس الموجود بـ summary) |
| `game_attempts.json` / `game_attempts.csv` | محاولات اللاعبة الحقيقية: ملخص + سطر لكل محاولة وموديل |
| **`split_and_exclusions.json`** | **التقسيم + الفيديوهات المستبعدة، ملف واحد للزملاء** |

## للزملاء: قيّموا مودلاتكم على نفس الداتا بالضبط
افتحوا `split_and_exclusions.json`. المسارات نسبية لمجلد `KArSLn/` (`<person>/<train|test>/<sign>/<file>.mp4`، واسم مجلد الإشارة هو الكلمة 0160..0310).

```python
import json
d = json.load(open("split_and_exclusions.json", encoding="utf-8"))
fold = d["folds"]["holdout_01"]          # holdout_01 / holdout_02 / holdout_03
train, val, test = fold["train"], fold["val"], fold["test"]       # قوائم مسارات
classes = [c["id"] for c in d["classes"]]                         # 151 كلمة بالترتيب
```

- **leave-one-signer-out:** `holdout_0X` الـ **test = كل فيديوهات الشخص X** (الفريدة)، والـ train/val من الشخصين الباقيين. الـ val = آخر 15% بالزمن من كل (شخص، كلمة). كل fold: train / val / test **ما بينهم تقاطع**.
- **المستبعد (ما بيدخل بأي قائمة):** `left_out.mislabeled` = **42** فيديو اسم الملف بقول إشارة غير المجلد المخزّن فيه (تسمية متضاربة)، و`left_out.duplicates` = **1,120** فيديو مكرر (md5 متطابق)، بنتركه واحد (نفضّل train على test، بعدين أقل رقم شخص) وبنشيل الباقي، كلهم من اختبار الشخص 03 وهم نسخ من فيديوهات موجودة بتدريبه. بالنتيجة: 18,731 فيديو خام ← **17,569** فريد.
- `official_dedup` = تقسيم KArSL الرسمي بعد شيل المكرر والمستبعد (مش المستعمل بنتائج leave-one-signer-out).
- ما تقيّموا على أي فيديو من `left_out`، وما تستعملوا فيديو بالـ train والـ test بنفس الـ fold.

تحقق سريع:
```python
tr, va, te = map(set, (fold["train"], fold["val"], fold["test"]))
assert not (tr & te) and not (tr & va) and not (va & te)
used = set(d["official_dedup"]["train"]) | set(d["official_dedup"]["test"])
assert len(used) == d["counts"]["unique_videos_used"] == 17569
assert not used & {x["path"] for x in d["left_out"]["mislabeled"]["videos"]}
```
(الـ sha256 للملف مسجّل بـ `summary.json` تحت `split_file`.)

## التعريفات (نفس المستعمل بـ summary.json)
- **Train / Val** loss و accuracy عند **أفضل epoch** = القيم اللي سجّلها التدريب بذاك الـ epoch (الـ train بتكبير بيانات وdropout، ولوسّه بـ label smoothing 0.1؛ الـ val من نفس أشخاص التدريب فهي سهلة، ~99%). الـ **Test** على الشخص اللي ما شافه الموديل.
- **Top-1 / Top-5 / Test loss** (cross-entropy عادي)، **Macro Precision / Recall / F1** (متوسط على الكلاسات الموجودة بالـ labels أو التنبؤات)، **Weighted F1** (وزن كل كلاس بعدد فيديوهاته)، `zero_division = 0`.
- **mean_confidence** = متوسط أعلى احتمال softmax للتنبؤ (ومعها للصح وللغلط).
- **± الانحراف** = الانحراف المعياري للعينة (ddof = 1) على الـ 3 folds. **weighted_accuracy** = مجموع الصح ÷ مجموع الـ test (17,569).
- **generalization gap** = دقة الـ train (أو الـ val) − Top-1 على الشخص الجديد. الـ val من نفس الأشخاص فهو صغير بالتصميم.
- **زمن الـ inference** = تمرير عينة وحدة (batch 1) بالموديل فقط، متوسط 300 مرة بعد 30 إحماء، على CPU (4 threads) وعلى GPU (MX330). **ما فيه** تجهيز الداتا ولا MediaPipe.
- **الكلستر:** embedding = الـ vector (192) قبل طبقة التصنيف (pooled)، لكل فيديو فريد للكلمات `261, 288, 264, 178, 305, 218, 200, 291, 289, 231` للأشخاص الثلاثة (1,126 فيديو) ← StandardScaler ← PCA(50) ← K-Means(k=10, `n_init=10`) بـ seed `20261209`، وARI / NMI مع الكلمة ومع الشخص، لكل fold (أي checkpoint) ثم المتوسط. (`unseen_person_only` = نفس الشي على فيديوهات الشخص اللي ما شافه ذاك الموديل بس.)
- **محاولات اللعبة:** `game_attempts/` (الإشارة المقصوصة من كل محاولة، شخص ما شافته الموديلات). "recorded" = الفريم زي ما اللعبة غذّته وقتها، "current_rule" = زي ما بتغذّيه اللعبة هلأ (قاعدة اليد تغيّرت: ملف "يمين" ما بيعكس فوق المعايرة)، "played" = الإشارة لحالها، "auto" = بنجرّب المعكوس كمان (بصرامة، وكلمات الجهة ما بتنعكس) زي اللعبة. Top-3 = الكلمة المطلوبة ضمن أول 3.

## ملاحظات صادقة
- الـ val **مش** معزول بالشخص (نفس أشخاص التدريب): لا تقارنوا الـ val accuracy بين مودلات تقسيمها مختلف. الرقم الصادق هو Test على الشخص الجديد.
- الـ 3 folds بأحجام مختلفة (الشخص 03 عنده 2,457 فيديو بس: 8 للكلمة)، فالـ weighted accuracy بتميل للشخصين 01 و02.
- تجربة وحدة لكل fold (seed 0)، فالفرق بين مودلين بنقطتين أو ثلاث ضمن الضجيج.
- هالتقييم fp32 على CPU، والتدريب قيّم على GPU بـ mixed precision: فرق فيديو أو اتنين (≤ 0.03%) عن أرقام سجل التدريب طبيعي (`agrees_with_training_log`).
