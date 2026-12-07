# دليل الكود (GP2) - للتحضير لمناقشة المشروع

موجّه لأعضاء الفريق. لكل ملف: **شو بيعمل**، **أهم الدوال**، **كيف تجرّبه**، **3 أسئلة محتملة بأجوبتها**، و**تعديل صغير** ممكن ينطلب بالفحص العملي.

ملاحظة: الأرقام (عدد الكلاسات 151، 3 أشخاص، 142 ميزة لكل فريم، 64 فريم، 1.40M parameter) مأخوذة من الكود نفسه. لا توجد حتى الآن نتائج دقة نهائية للتدريب في هذا الدليل، فلا تذكروا رقمًا بالمناقشة إلا من تشغيل حقيقي مسجّل في MLflow.

## الصورة الكبيرة (احفظوها)

```
فيديو mp4 --extract_keypoints--> npz (نقاط اليدين + 7 نقاط جسم لكل فريم)
        --build_splits--> splits.json (تقسيم بدون تسرّب: leave-one-signer-out)
        --prepare_data--> تنسيق وتطبيع: (64 فريم x 142 ميزة) + frame_mask
        --models--> ConvTransformer (أو GRU للمقارنة) --> 151 كلاس
        --train--> best.pt + MLflow      --evaluate--> JSON (top-1, top-5, macro-F1, دقة لكل شخص)
```

أوامر الفحص السريع (بدون داتا حقيقية):
```
pip install -r requirements-gp2.txt
python -m pytest tests -q
```

---

# src/

## src/extract_keypoints.py
**شو بيعمل:** يأخذ فيديو (أو مجلد صور jpg) ويطلّع ملف `.npz` فيه نقاط MediaPipe الخام لكل فريم: اليدين (HandLandmarker، حتى يدين، 21 نقطة x,y,z) ونقاط الجسم العلوي (PoseLandmarker، 7 نقاط: الأنف والكتفين والمرفقين والرسغين). يحفظ اليدين **بترتيب الاكتشاف** مع تسمية MediaPipe (Left/Right) والـ score، ولا يقرّر هو أي يد يمين أو يسار (هذا لاحقًا بـ prepare_data).

**أهم الدوال/الثوابت:**
- `make_landmarkers(hand_cfg)`: يبني HandLandmarker و PoseLandmarker بوضع `RunningMode.VIDEO`، و`num_hands=2`.
- `extract(video_path, size=None, hand_cfg=None)`: يرجّع قاموس المصفوفات: `pose (T,7,4)`، `hands (T,2,21,3)`، `hand_label`، `hand_score`، `hand_found`، `pose_found`، `frame_wh`، `fps`، `settings`.
- `POSE_IDS = [0, 11, 12, 13, 14, 15, 16]`، `SLOT = {"Left": 0, "Right": 1}`.

**كيف تجرّبه** (يحتاج بيئة فيها mediapipe و opencv، وملفا `models/*.task`):
```
python -c "import sys; sys.path.insert(0,'src'); from extract_keypoints import extract; d=extract('path/to/video.mp4'); print({k: getattr(v,'shape',v) for k,v in d.items()})"
```

**3 أسئلة:**
1. *ليش نقاط (keypoints) وليس الفيديو الخام؟* — أخف بكثير (142 رقم لكل فريم)، ما تتأثر بالخلفية والإضاءة ولون الملابس، وتتدرّب على كرت 2GB. والثمن: أي خطأ باكتشاف MediaPipe يصير خطأ بالمدخلات.
2. *ليش ما حذفتم الوجه؟* — قررنا نأخذ اليدين ونقاط الجسم العلوي فقط. الوجه يضيف أبعادًا كثيرة ويكشف هوية الشخص، وإشارات KArSL تعتمد أساسًا على اليدين وموضعهما بالنسبة للجسم.
3. *ليش حفظتم اليدين بترتيب الاكتشاف وليس Left/Right؟* — لأن تسمية MediaPipe غير موثوقة، خصوصًا لما تظهر يد واحدة. النسخة الأولى كانت تحذف اليد الثانية لو تكررت التسمية (3.8% من الفريمات ذات اليدين). الآن نحفظ الاثنتين ونحدد اليمين/اليسار بأقرب رسغ.

**تعديل صغير ممكن ينطلب:** "خفّضوا حدّ الثقة لاكتشاف اليد". الحدود (`det`, `pres`, `trk`) تُمرَّر من `CFG` بملف `run_extraction.py` (حاليًا 0.3 للثلاثة)، وتُحوَّل إلى `min_hand_detection_confidence` وغيرها داخل `make_landmarkers`. غيّروا القيمة هناك. تنبيه: الاستخراج يتخطى الملفات الصالحة الموجودة، فاستخدموا مجلد إخراج جديد (غيّروا `OUT`) وإلا لن يتغير شيء.

## src/run_extraction.py
**شو بيعمل:** يشغّل الاستخراج على كل الفيديوهات بشكل دفعة: 18,571 mp4 + 160 مجلد صور (في `02/test`). يكتب `features_v2/<person>/<split>/<sign>/<name>.npz` بنفس بنية مجلد الداتا.

**أهم الدوال:** `list_items()` (يجمع الفيديوهات ومجلدات الصور)، `out_path(p)`، `is_valid(f)` (يتأكد أن ملف npz سليم ويحوي المفاتيح المطلوبة)، `work(p)` (يستخرج ويكتب)، `main()`.
- **كتابة ذرّية:** يكتب لملف مؤقت ثم `os.replace`، فلا يبقى ملف نصف مكتوب لو انقطع التشغيل.
- **استئناف:** أي ملف صالح موجود يُتخطّى.
- **سجل الأخطاء:** `failed.log`. وأقصى عدد عمال 3 (`--workers`)، و`--limit N` للتجربة.

**كيف تجرّبه:** `python src/run_extraction.py --limit 10 --workers 1` (يحتاج mediapipe + الداتا).

**3 أسئلة:**
1. *شو يصير لو انقطع الكمبيوتر بنص الاستخراج؟* — نعيد التشغيل فيكمل من حيث توقف: الملفات الصالحة تُتخطّى، والكتابة الذرّية تمنع الملفات التالفة.
2. *ليش 3 عمال فقط؟* — MediaPipe يستهلك المعالج بقوة والفيديوهات 1920x1080؛ أكثر من ذلك ما يزيد السرعة على هذا الجهاز (حوالي 50 فيديو بالدقيقة) ويضغط الذاكرة والقرص.
3. *شو سبب إعادة الاستخراج (features_v2)؟* — النسخة الأولى (features/) كانت تحذف اليد الثانية عند تكرار تسمية Left/Right، ففقدنا بيانات. النسخة 2 تحفظ كل اليدين المكتشفة.

**تعديل صغير:** "غيّروا تكرار طباعة التقدم من كل 25 فيديو إلى كل 100": الشرط `if n % 25 == 0 or n == len(items)` داخل `main()`؛ غيّروا 25 إلى 100.

## src/build_splits.py
**شو بيعمل:** يبني التقسيمات بدون تسرّب. يحسب md5 لكل فيديو، يستبعد الملفات المسمّاة خطأً، يزيل النسخ المطابقة، يفحص النسخ شبه المتطابقة على النقاط، ثم يكتب `splits/splits.json` وتقرير `report.md`.

**الخطوات داخل `main()`:**
1. hash لكل العناصر (مخزّن مؤقتًا في `hashes.json`).
2. `excluded.txt`: ملفات اسم الإشارة فيها (بالاسم) لا يطابق مجلدها. مثلًا في `01/train/0165` 42 ملفًا أسماؤها 0164 (نسخ من 0164)، فيُستبعد ولا يبقى لكلاس 0165 عينات تدريب للشخص 01.
3. إزالة التكرار: الأصل (canonical) هو الأفضل ترتيبًا: train قبل test، ثم أقل رقم شخص. الشخص 03 فيه 1,120 من 1,208 ملف test نسخ مطابقة لملفات train، وهذا هو التسرّب.
4. `near_duplicates(unique, tol=1e-4)`: نفس عدد الفريمات ومتوسط فرق النقاط أقل من 1e-4؛ يُسجَّل في `near_duplicates.json` ولا يُستبعد.
5. بناء 3 folds (`holdout_01/02/03`) بمبدأ leave-one-signer-out، والـ val = **آخر 15% من فيديوهات كل (شخص، كلمة)** حسب وقت التسجيل (من اسم الملف) للشخصين المتبقيين (`split_version = v2_time_block`). هكذا يبقى لكل شخص تدريب فيديوهات تدريب لكل كلمة (التقسيم القديم v1 بالأيام الكاملة أزال شخصًا كاملًا من 29 كلمة في holdout_03). وتقرير `splits/report.md` يتحقق من ذلك، بالإضافة إلى `official_dedup`.

**كيف تجرّبه:** بعد انتهاء الاستخراج: `python src/build_splits.py` (يقرأ الداتا الأصلية لحساب الـ hash، ولا يدرّب شيئًا).

**3 أسئلة:**
1. *ليش leave-one-signer-out وليس تقسيمًا عشوائيًا؟* — الهدف يشتغل مع شخص جديد. التقسيم العشوائي يضع نفس الشخص ونفس يوم التسجيل في train و test فيعطي دقة متفائلة. LOSO يقيس التعميم على signer لم يُرَ.
2. *ليش val أيام كاملة؟* — كل أيام التسجيل موجودة في train و test الرسميين؛ لو أخذنا فيديوهات عشوائية من نفس اليوم لتسرّبت ظروف الجلسة (إضاءة، موضع الكاميرا) بين train و val. فنعزل أيامًا كاملة.
3. *ليش لا نستبعد near-duplicates؟* — لأنها قد تكون تسجيلات مختلفة بتحرّك متطابق تقريبًا؛ نسجّلها للتحليل ولا نحذفها بدون دليل.

**تعديل صغير:** "خلّوا الـ validation 20%": غيّروا `VAL_TARGET = 0.15` إلى `0.20` في أعلى الملف وأعيدوا التشغيل. (النسبة الفعلية بعد التقريب لكل (شخص، كلمة) تجدونها في `val_fraction` بالـ splits.)

## src/prepare_data.py
**شو بيعمل:** يحوّل ملف npz الخام إلى مدخل الموديل: `x` بحجم (64, 142) و`frame_mask` (64) و`hand_mask`. هذا أهم ملف لشرح "كيف جهّزتم الداتا".

**الخطوات في `preprocess_sample(npz_path)`:**
1. تحويل الإحداثيات إلى بكسل، حذف z الخاص بالجسم.
2. **التطبيع:** المركز = منتصف الكتفين، المقياس = عرض الكتفين. فريمات الكتف غير الموثوقة تأخذ أقرب فريم صالح (`nearest_fill`). z لليد يُقسَم على عرض الكتفين فقط.
3. **إسناد اليدين:** `assign_hands` يحدد يسار/يمين بأقرب رسغ من الجسم (وليس بتسمية MediaPipe)، ويرجع لتسمية MediaPipe فقط لو رسغ الجسم غير موثوق.
4. **فلتر الرسغ:** اليد البعيدة أكثر من `WRIST_MAX_SW = 0.7` عرض كتف (معايَر على كل features_v2: انظر `docs/evidence/wrist_threshold/`) عن رسغ الجسم تُعتبر غائبة (حماية من اكتشاف خاطئ)، ولا يُطبَّق لو visibility الرسغ أقل من 0.5.
5. **`interpolate_gaps`:** فجوات حتى `MAX_GAP = 5` فريمات تُملأ خطيًا، والأطول تبقى فارغة.
- **`augment`** (للتدريب فقط): قص زمني، قلب أفقي مع تبديل اليدين ونقاط الجسم اليمين/اليسار، تكبير/تصغير، دوران بسيط.
- **`fix_length`:** طول 64: أقصر ⟵ padding بأصفار مع `frame_mask`؛ أطول ⟵ أخذ عينات منتظمة. الميزات: 14 (pose xy) + 126 (يدان xyz) + 2 (أقنعة اليدين) = 142.
- **`KeypointDataset`:** يخزّن النتائج بالذاكرة ويتخطى العينات التي بلا أكتاف موثوقة.

**كيف تجرّبه:** `python -m pytest tests/test_prepare_data.py -q` (بيانات مولّدة)، أو:
`python -c "import sys; sys.path.insert(0,'src'); from prepare_data import *; s=preprocess_sample('features_v2/01/train/0160/<file>.npz'); print(fix_length(s)['x'].shape)"`

**3 أسئلة:**
1. *ليش التطبيع بالكتفين؟* — يزيل أثر بعد الشخص عن الكاميرا وموضعه بالإطار، فيصير الموديل يقارن حركة اليدين بالنسبة للجسم وبوحدة "عرض كتف".
2. *ليش قلب أفقي (flip) وهل هو آمن؟* — القلب يحاكي أن الشخص أعسر. لازم نبدّل اليدين ونقاط الجسم اليمين/اليسار مع عكس x، وإلا تتشوّه الإشارة. لكن بعض الإشارات قد تعتمد على اتجاه اليد، وقد أثبتت التجربة ذلك (`docs/evidence/flip_vs_noflip.md`): مع القلب صارت «يسار» تُصنَّف «يمين» وانخفضت دقة يسار/يمين من 88% إلى 52%. لذلك القلب **مطفأ افتراضياً** ويُفعَّل بـ `--flip`.
3. *ليش 64 فريمًا والـ padding مع mask؟* — متوسط الإشارة ~41 فريمًا (22 إلى 118). نثبّت الطول للـ batching ونحتفظ بالسرعة الحقيقية للقصيرة (padding بدل التمديد)، والـ mask يمنع الموديل من اعتبار الأصفار حركة.

**تعديل صغير:** "خلّوا فلتر الرسغ أكثر تساهلًا": غيّروا `WRIST_MAX_SW = 0.7` إلى `1.0`، ثم شغّلوا `pytest tests/test_prepare_data.py` (اختبار `test_wrist_filter_drops_far_hand` يجب أن يبقى ناجحًا لأن اليد في الاختبار تبعد ~1.8 عرض كتف).

## src/models.py
**شو بيعمل:** يعرّف موديلين يأخذان `x (B,64,142)` و`frame_mask (B,64)` ويرجّعان logits بعدد الكلاسات.
- **`ConvTransformer`** (الأساسي، 1,402,803 parameter بالإعدادات الافتراضية): LayerNorm للمدخل ⟵ كتلتا Conv1d على الزمن ⟵ positional embedding متعلَّم ⟵ 3 طبقات Transformer encoder (`d_model=192`، 4 heads، `ff_dim=512`) مع `key_padding_mask` ⟵ `masked_mean` ⟵ طبقة خطية.
- **`GRUBaseline`** (544,435 parameter): GRU ثنائي الاتجاه بتسلسلات معبّأة (packed) ⟵ `masked_mean`. للمقارنة فقط.
- **`masked_mean`:** متوسط على الفريمات الحقيقية فقط. **`build_model(name, n_classes, **kw)`** و`count_params`.

**كيف تجرّبه:** `python -m pytest tests/test_models.py -q`.

**3 أسئلة:**
1. *ليش CNN قبل الـ Transformer؟* — الـ Conv1d يلتقط الأنماط المحلية القصيرة (حركة بين فريمات متجاورة) بتكلفة قليلة، والـ Transformer يربط بين أجزاء بعيدة من الإشارة. الدمج أخف من Transformer على 64 فريم خام.
2. *ليش LayerNorm وليس BatchNorm؟* — الفريمات المبطَّنة (padding) تلوّث إحصائيات BatchNorm. LayerNorm يحسب لكل فريم لوحده فلا يتأثر.
3. *كيف تتأكدون أن الـ padding ما يؤثر على النتيجة؟* — الـ mask مطبَّق في الـ conv (ضرب بالـ mask)، وفي الانتباه (`src_key_padding_mask`)، وفي التجميع (`masked_mean`). عندنا اختبار `test_padding_frames_do_not_change_output` يضع قيمًا ضخمة عشوائية بالفريمات المبطَّنة ويتأكد أن الخرج لا يتغير.

**تعديل صغير:** "غيّروا عدد الـ heads": الموديل يقبل `n_heads` لكن `train.py` لا يمرّره. أضيفوا في `train.py`: `a.add_argument("--heads", type=int, default=4)`، ثم في بناء `kw` أضيفوا `n_heads=args.heads` للـ cnn_transformer. شرط: `d_model` يقبل القسمة على `heads` (192 يقبل 4 و6 و8). جرّبوا: `python src/train.py --fold holdout_03 --limit 60 --epochs 1 --heads 6`.

## src/train.py
**شو بيعمل:** يدرّب موديلًا على fold واحد ويسجّل كل شيء في MLflow.
- **التدريب:** AdamW (lr 1e-3، weight decay 0.05)، warmup 3 epochs ثم cosine، label smoothing 0.1، قص gradient بالقيمة 1.0، AMP على الكرت فقط، early stopping (`--patience 10`) على `--monitor` (val_acc افتراضيًا). أفضل checkpoint بحسب val يُحفظ `best.pt`، ثم يُقيَّم test به.
- **`--limit N`:** فحص سريع على N ملفًا جاهزًا بتقسيم عشوائي 70/15/15، ويُسجَّل في experiment اسمه `sujood-smoke`. التشغيل الحقيقي في `sujood-ksl`.
- **حماية:** التشغيل الحقيقي يرفض العمل لو في تعديلات غير مُلتزمة (`git_state()`)، حتى يكون كل run قابلًا لإعادة الإنتاج من commit. والـ tag `git_dirty` يُسجَّل دائمًا.
- **المقاييس** مستوردة من `evaluate.py` (تنفيذ واحد): `evaluate_loader` و`per_person_accuracy`.
- **MLflow:** params، مقاييس لكل epoch (train/val loss و acc، top5، macro-F1)، مقاييس test النهائية والدقة لكل شخص، artifacts (config.json، log.csv، confusion matrix، per_person_test.json)، والموديل (`mlflow.pytorch.log_model`). الـ run ID يُطبع ويُحفظ في `outputs/runs/<name>/mlflow_run_id.txt`.
- **أهم الدوال:** `parse_args`, `make_data`, `carve_val`, `smoke_split`, `_train`, `save_confusion`.

**كيف تجرّبه:**
```
python src/train.py --fold holdout_03 --limit 200 --epochs 1 --batch-size 32      # فحص (بعد الاستخراج)
python -m pytest tests/test_train_smoke.py -q                                       # على بيانات مولّدة
```

**3 أسئلة:**
1. *كيف تتجنبون overfitting؟* — dropout 0.2، weight decay 0.05، label smoothing، augmentation (قص زمني، قلب، تكبير، دوران)، early stopping على val، وتقسيم بالأيام والأشخاص حتى يكون val مقياسًا حقيقيًا.
2. *ليش اخترتم early stopping على val_acc وليس test؟* — لو اخترنا بحسب test نكون "نغشّ" بالتقييم. test يُستخدم مرة واحدة بالنهاية على أفضل checkpoint بحسب val.
3. *ليش MLflow؟ وشو يضمن إعادة الإنتاج؟* — متطلب GP2؛ يسجّل الإعدادات والمقاييس والموديل لكل تجربة. وإعادة الإنتاج مضمونة بـ git commit hash + seed + منع التشغيل الحقيقي مع تعديلات غير مُلتزمة.

**تعديل صغير:** "خلّوا قصّ الـ gradient قابلًا للتغيير": أضيفوا `a.add_argument("--clip-grad", type=float, default=1.0)` في `parse_args`، وفي حلقة التدريب بدّلوا `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` بـ `nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)`. ثم جرّبوا `--limit 60 --epochs 1 --clip-grad 0.5`، وتجدون القيمة تلقائيًا بين الـ params في MLflow لأن كل `args` تُسجَّل.

## src/evaluate.py
**شو بيعمل:** يقيّم checkpoint على split ويطبع JSON واحدًا على stdout: `top1`, `top5`, `macro_f1`, `loss`, `per_person` (مع عدد الفيديوهات)، `n_videos`، `n_skipped_bad`. السجلات تذهب لـ stderr. وهو مصدر دوال المقاييس التي يستوردها `train.py`.

**أهم الدوال:** `predict` (logits)، `compute_metrics(logits, y, n_classes)`، `evaluate_loader`، `per_person_accuracy(rels, y, pred)`، `load_checkpoint` (يبني الموديل من الإعدادات المخزّنة داخل الـ checkpoint)، `get_rels`، `main`.

**كيف تجرّبه:**
```
python src/evaluate.py --ckpt outputs/runs/<name>/best.pt --features features_v2 --split test --out res.json
python tests/synthetic.py --out /tmp/synth   # ثم قيّموا الـ ckpt العشوائي على البيانات المولّدة
python src/evaluate.py --ckpt /tmp/synth/ckpt.pt --features /tmp/synth/features_v2 --splits /tmp/synth/splits.json
```

**3 أسئلة:**
1. *ليش macro-F1 مع top-1؟* — top-1 يتأثر بالكلاسات الأكثر عينات؛ macro-F1 يعطي كل كلاس نفس الوزن، فيكشف الكلاسات الضعيفة. وtop-5 يوضح لو الجواب الصحيح قريب.
2. *ليش دقة لكل شخص؟* — لأن التقييم leave-one-signer-out؛ تباين الدقة بين الأشخاص يوضح قدرة التعميم لشخص جديد.
3. *ليش `torch.load(..., weights_only=True)`؟* — لأن ملفات pickle قد تنفّذ كودًا عند الفتح. الـ checkpoint يحوي فقط tensors وقواميس عادية، فنستخدم الوضع الآمن.

**تعديل صغير:** "اطبعوا أسوأ 5 كلاسات": في `main()` بعد `m = evaluate_loader(...)` وقبل `res = dict(...)` أضيفوا:
```python
y, pred = m["y"], m["pred"]
acc_c = {classes[c]: float((pred[y == c] == c).mean()) for c in np.unique(y)}
worst5 = [{"class": k, "top1": v} for k, v in sorted(acc_c.items(), key=lambda kv: kv[1])[:5]]
```
ثم أضيفوا `worst5_classes=worst5` داخل `dict(...)` لـ `res`. (جرّبناه على بيانات مولّدة ويعمل.)

## src/data_analysis.py
**شو بيعمل:** تحليل الداتا للتقرير: جداول قبل/بعد إزالة التكرار، توزيع أطوال الفيديوهات، نسب اكتشاف اليدين، **clustermap** لتشابه الكلاسات (cosine بين متوسطات الكلاسات بعد إعادة العينة لـ 32 فريمًا)، **t-SNE** مرتين (حسب الشخص وحسب 10 كلاسات)، وأعلى 10 أزواج متشابهة. المخرجات في `outputs/analysis/`.

**أهم الدوال/الثوابت:** `resample(arr, n=N_RES)` (`N_RES = 32`)، `load_names()` (أسماء الكلمات من Excel)، `save_table`، `main`، `TSNE_N = 3000`. خيار `--lang ar|en` لتسميات الرسوم، و`--smoke` للملفات الجاهزة فقط.

**كيف تجرّبه:** `python src/data_analysis.py --smoke` أو بعد الاستخراج و`build_splits.py`: `python src/data_analysis.py --lang ar`.

**3 أسئلة:**
1. *شو يفيدنا الـ clustermap؟* — يبيّن أي كلمات متشابهة بالحركة (أزواج الالتباس المتوقعة) قبل التدريب، فنفسّر أخطاء الموديل لاحقًا.
2. *ليش cosine "centered" مع الخام؟* — الـ cosine الخام عالٍ (~0.9 إلى 0.98) لكل الأزواج لأن الحركات تشترك بنفس الوضعية العامة، فهو غير مميِّز. نطرح المتوسط العام فيظهر الفرق الحقيقي.
3. *شو يقول الـ t-SNE بحسب الشخص؟* — لو العينات تتجمّع بحسب الشخص بدل الكلمة، فهذا دليل على فرق بين الأشخاص (signer shift) يفسّر صعوبة التعميم.

**تعديل صغير:** "قلّلوا عينات الـ t-SNE إلى 1000 لتسريعه": غيّروا `TSNE_N = 3000` إلى `1000`.

---

# tests/
تُشغَّل كلها بـ `python -m pytest tests -q` على **بيانات مولّدة** (بدون KArSL ولا mediapipe)، وكل اختبار فيه سطر `# why:` يشرح غايته.

## tests/synthetic.py
**شو بيعمل:** يولّد ملفات npz بنفس صيغة الاستخراج (الصيغة 2) مع `splits.json` و**checkpoint بأوزان عشوائية**. الإشارة بسيطة: كل كلاس يحرّك الرسغ الأيمن بنمط مختلف. بعض العينات تُحفظ بترتيب يدين معكوس لاختبار الإسناد.
**الدوال:** `make_sample`، `make_dataset(out, n_classes=4, ...)`، `make_random_checkpoint(path, classes, fold)`.
**كيف تجرّبه:** `python tests/synthetic.py --out /tmp/synth`.
**3 أسئلة:** (1) *ليش بيانات مولّدة؟* — حتى يعمل الـ CI والفريق بدون الداتا (حجمها كبير وفيها وجوه والريبو عام). (2) *هل تثبت أن الموديل دقيق؟* — لا؛ تثبت أن **الخط كله يعمل** (قراءة، تهيئة، تدريب، حفظ، تقييم). الدقة الحقيقية من التشغيل الحقيقي. (3) *ليش checkpoint عشوائي بالـ CI؟* — لأنه لا يوجد checkpoint حقيقي بالريبو؛ نختبر فقط أن حاوية التقييم تُنتج JSON صحيحًا.
**تعديل صغير:** "ولّدوا 6 كلاسات": `make_dataset(out, n_classes=6)` (أو غيّروا القيمة الافتراضية). الاختبار `test_evaluate_cli_outputs_json` يفترض 4 كلاسات (24 فيديو للشخص 03: 4 x (4+2))؛ حدّثوا الرقم إلى 36 لو غيّرتم.

## tests/conftest.py
**شو بيعمل:** يضيف `src/` و`tests/` إلى مسار الاستيراد، ويعرّف الـ fixture `synth` (جلسة واحدة): بيانات مولّدة + checkpoint عشوائي، تُستخدم بكل الاختبارات.
**كيف تجرّبه:** أي `pytest`. **سؤال:** *ليش scope=session؟* — توليد الملفات يأخذ ثواني، فنولّدها مرة واحدة. **تعديل صغير:** لزيادة حجم البيانات غيّروا استدعاء `make_dataset(d)` بالـ fixture.

## tests/test_prepare_data.py
**شو بيفحص:** التطبيع على الكتفين، رفض العينة بلا أكتاف، فلتر الرسغ، إسناد اليدين بالرسغ وليس بالتسمية، الاستيفاء للفجوات القصيرة فقط، الـ padding/subsampling بـ `fix_length`، والقلب (mirror + تبديل اليدين).
**أسئلة:** (1) *كيف تتأكدون أن الإسناد يصحّح تسمية MediaPipe الخاطئة؟* — `test_assign_hands_uses_wrist_not_mediapipe_label`: نضع يدًا عند الرسغ الأيمن وتسميتها Left ونتأكد أنها تذهب للخانة اليمنى. (2) *كيف تتأكدون أن القلب صحيح؟* — نتأكد أن الكتف اليسار الجديد = سالب الكتف اليمين القديم وأن اليدين تبدّلتا. (3) *لماذا اختبار الفجوات الطويلة؟* — حتى لا نخترع حركة؛ فجوة 8 فريمات يجب أن تبقى فارغة.
**تعديل صغير:** "أضيفوا اختبارًا أن `fix_length` يعطي `frame_mask` كله صفرًا بعد الفريم 10 لعينة من 10 فريمات": نسخة من `test_fix_length_pads_and_subsamples` مع `assert short["frame_mask"][10:].sum() == 0`.

## tests/test_models.py
**شو بيفحص:** شكل الخرج للموديلين، حجم الموديل (بين 1.3M و1.5M)، أن الفريمات المبطَّنة لا تغيّر الخرج، وأن كل parameter يستقبل gradient.
**أسئلة:** (1) *ليش اختبار حجم الموديل؟* — لأن التقرير يذكر ~1.4M، فأي تغيير صامت بالمعمارية يفشل الاختبار فيلفت الانتباه. (2) *ليش اختبار الـ gradients؟* — يكشف طبقة "ميتة" أو رسمًا بيانيًا مقطوعًا. (3) *الـ GRU يمر بنفس اختبار الـ padding؟* — نعم، بفضل `pack_padded_sequence` و`masked_mean`.
**تعديل صغير:** "أضيفوا اختبارًا لـ `masked_mean`": `h = torch.ones(1,4,2); fm = torch.tensor([[1,1,0,0.]])` ثم `assert torch.allclose(masked_mean(h, fm), torch.ones(1,2))` (الاستيراد `from models import masked_mean`).

## tests/test_evaluate.py
**شو بيفحص:** قيم المقاييس على أمثلة محسوبة يدويًا، top-5 يقبل الخيار الثاني، الدقة لكل شخص، تشغيل `evaluate.py` كـ CLI وكسكربت من مجلد آخر، ورسالة خطأ واضحة لما يكون الـ split غير موجود.
**أسئلة:** (1) *كيف تتأكدون أن top-5 صحيح؟* — `test_top5_counts_second_choice`. (2) *ليش تشغّلون السكربت من مجلد آخر؟* — لأن الحاوية تستدعيه هكذا؛ الـ imports لازم تعمل بغض النظر عن مجلد التشغيل. (3) *ليش رسالة الخطأ؟* — `official_dedup` ما فيه val، والمستخدم يجب أن يحصل رسالة مفهومة بدل KeyError.
**تعديل صغير:** "اختبروا أن `macro_f1 == 1.0` لما كل التوقعات صحيحة": logits قطرية و `y = arange`، ثم `assert compute_metrics(logits, y, n)["macro_f1"] == 1.0`.

## tests/test_train_smoke.py
**شو بيفحص:** أن `train.py` يستورد المقاييس من `evaluate.py` (نفس الكائن)، وتشغيل تدريب مصغّر كامل على بيانات مولّدة (epoch=2): الملفات المتوقعة موجودة، المقاييس موجودة، الـ checkpoint قابل للتحميل بـ `evaluate.py`، وتجربة smoke تذهب للـ experiment `sujood-smoke`. يُتخطّى لو mlflow غير مثبّت.
**أسئلة:** (1) *ليش اختبار end-to-end؟* — الاختبارات الجزئية قد تنجح وتفشل الوصلة بينها (مثلًا صيغة checkpoint). (2) *هل يلوّث mlruns الحقيقي؟* — لا: `--runs-dir` و`--mlflow-dir` يوجّهان كل شيء لمجلد مؤقت. (3) *ليش `--limit` وليس تقسيمًا حقيقيًا؟* — لا يحتاج Excel ولا splits حقيقية، وهو مستثنى من فحص "git dirty".
**تعديل صغير:** "تأكدوا أن tag `git_dirty` مسجَّل": بعد التدريب افتحوا `mlflow.MlflowClient()` على قاعدة `tmp_path/ml/mlflow.db` وتحققوا أن `run.data.tags["git_dirty"] in ("true","false")`.

---

# docker/

## docker/Dockerfile.eval
**شو بيعمل:** صورة تقييم صغيرة: `python:3.12-slim` + torch (نسخة CPU) + numpy + scikit-learn، ونسخ `src/` فقط. الـ `ENTRYPOINT` هو `python src/evaluate.py` فتمرّرون له الوسائط مباشرة. **الداتا والـ checkpoint لا تدخل الصورة**؛ تُركَّب كـ volume (`-v`).
**كيف تجرّبه:**
```
docker build -f docker/Dockerfile.eval -t gp2-eval .
docker run --rm -v /path/to/data:/data gp2-eval --ckpt /data/best.pt --features /data/features_v2 --splits /data/splits.json --split test
```
**3 أسئلة:** (1) *ليش الداتا خارج الصورة؟* — حجمها كبير، وفيها وجوه أشخاص والريبو عام، وهكذا نغيّر الداتا بدون إعادة البناء. (2) *ليش torch CPU؟* — صورة التقييم لا تحتاج CUDA، والصورة أصغر بكثير. (3) *الفرق بين هذه الصورة وصورة GP1؟* — GP1 تشغّل الكاميرا (`phase1_asl/Dockerfile`)؛ هذه تقيّم ملفات نقاط بدون mediapipe.
**تعديل صغير:** "غيّروا القيمة الافتراضية لـ split إلى val": لا حاجة لتعديل الصورة؛ مرّروا `--split val` عند التشغيل. أو لتغيير الإعداد الافتراضي ضعوا `CMD ["--split", "val"]` بعد `ENTRYPOINT`.

## requirements-gp2.txt و .dockerignore (بالجذر)
- `requirements-gp2.txt`: تبعيات الاختبار والتقييم فقط (torch CPU عبر `--extra-index-url`، numpy، scikit-learn، matplotlib، mlflow، pytest)، **بدون mediapipe/opencv**. أما تبعيات الاستخراج والتدريب الكامل (mediapipe، opencv، torch بالـ CUDA) فتُثبَّت بشكل منفصل (انظروا README).
- `.dockerignore`: يمنع دخول `KArSLn/` و`features*/` و`mlruns/` و`outputs/` و`phase1_asl/` وغيرها إلى سياق البناء.
- **سؤال:** *ليش ملف requirements منفصل لـ GP2؟* — GP1 (mediapipe 0.10.21 + protobuf 4.25) وGP2 لهما بيئتان مختلفتان؛ دمجهما بملف واحد يسبب تعارض إصدارات.

---

# .github/workflows/

## .github/workflows/gp2.yml
**شو بيعمل:** CI لـ GP2 بعملين: **`test`** (Python 3.12، يثبّت `requirements-gp2.txt`، ويشغّل `pytest`)، و**`docker-eval`** (يعتمد على `test`: يبني صورة التقييم، يولّد بيانات مولّدة + checkpoint عشوائي داخل الصورة، يشغّل التقييم بحاوية مع volume، ويتأكد أن JSON فيه الحقول المطلوبة). **الدفع إلى Docker Hub فقط عند push على `main`** (الشرط `github.ref == 'refs/heads/main'`)، وعلى `gp2` يبني ويفحص بدون دفع.
- `concurrency` بمفتاح `gp2-${{ github.ref }}` و`cancel-in-progress` لإلغاء التشغيل القديم لنفس الفرع.
- `paths` يقتصر على `src/ tests/ docker/ requirements-gp2.txt`، فتعديلات GP1 لا تشغّله.
**كيف تجرّبه:** push على `gp2` وراقبوا تبويب Actions، أو شغّلوا الخطوات بنفس الأوامر محليًا (انظروا README).
**3 أسئلة:** (1) *شو يثبت الـ CI أن الصورة تشتغل؟* — يشغّل الحاوية فعليًا على بيانات مولّدة ويتحقق من JSON، لكنه لا يقيس الدقة (الأوزان عشوائية). (2) *ليش الدفع لـ main فقط؟* — حتى لا تُنشر صور من فروع تجريبية؛ `gp2` للتطوير. (3) *ليش `needs: test`؟* — لا نبني الصورة إذا الاختبارات فاشلة، توفيرًا للوقت.
**تعديل صغير:** "شغّلوا الاختبارات على Python 3.11 بدل 3.12": غيّروا `python-version: "3.12"` بخطوة `setup-python` في عمل `test`.

## .github/workflows/ci.yml (GP1)
**شو بيعمل:** CI لمشروع المرحلة الأولى `phase1_asl/` (أبجدية ASL): يبني صورة Docker من `./phase1_asl`. يتشغّل عند التعديل على `phase1_asl/**`. تسجيل الدخول والدفع على Docker Hub (`sujood/sign-language-recognition-system:latest`) يتمان من `main` فقط.
**كيف تجرّبه:** push تعديل داخل `phase1_asl/` على `gp2` (يبني فقط).
**3 أسئلة:** (1) *ليش فشل البناء سابقًا؟* — `mediapipe==0.10.9` سُحب من PyPI؛ رفعناه إلى `0.10.21` (آخر إصدار فيه `mp.solutions`) ورفعنا protobuf إلى 4.25.8. (2) *ليش ما استخدمنا mediapipe أحدث؟* — من 0.10.30 فما بعد لا توجد `mp.solutions` وكود GP1 يعتمد عليها. (3) *الأسرار؟* — `DOCKER_USERNAME` و`DOCKER_TOKEN` من GitHub Secrets، لا تظهر بالكود.
**تعديل صغير:** "أضيفوا tag بـ commit sha": بخطوة البناء أضيفوا `-t sujood/sign-language-recognition-system:${{ github.sha }}` وادفعوه كذلك.
