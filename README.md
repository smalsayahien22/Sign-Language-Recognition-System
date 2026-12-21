# التعرف على لغة الإشارة العربية (KArSL) - مشروع التخرج

كلمات إشارة منفصلة (151 كلمة) من فيديو -> نقاط اليدين والجسم (MediaPipe) -> تصنيف بموديل 1D-CNN + Transformer.
تطبيق Desktop بالكاميرا (جملة + نطق) لسه ما انكتب.

## هيكل المشروع
```
KArSLn/            الداتا الأصلية (فيديو mp4 + KARSL-150_Labels.xlsx)      [خارج git]
features_v2/       نقاط مستخرجة، ملف npz لكل فيديو (صيغة 2)                [خارج git]
features/          استخراج قديم (صيغة 1)، لا يُستخدم                        [خارج git]
models/            hand_landmarker.task, pose_landmarker_full.task (MediaPipe)
splits/            splits.json, excluded.txt, duplicates.json, ...         (يُنتَج)
outputs/           analysis/ (جداول تحليل الداتا)، runs/ (تجارب التدريب)
archive/           سكربتات وملفات تجارب قديمة (غير مستخدمة)
docs/report_figures/  الصور النهائية للتقرير (إنجليزي وعربي) مع README، تتولّد بـ scripts/make_report_figures.py
src/               الكود
.venv_gpu/         بيئة بايثون فيها torch بدعم الكرت                         [خارج git]
```

## ملفات src/
| الملف | الوظيفة |
|---|---|
| `extract_keypoints.py` | يستخرج من فيديو (أو فولدر صور): نقاط pose (7 نقاط) ويدين (حتى 2). يحفظ كل يد مكتشفة بترتيب الكشف مع تسمية MediaPipe و score |
| `run_extraction.py` | يشغّل الاستخراج على كل الداتا (3 عمليات)، يستأنف من حيث توقف، يسجل الفشل في `features_v2/failed.log` |
| `build_splits.py` | hash لكل الفيديوهات وإزالة المكرر، استبعاد الملفات ذات التسمية الخاطئة (`excluded.txt`)، فحص near-duplicate، ويبني `splits.json` (3 folds leave-one-signer-out + official_dedup) |
| `prepare_data.py` | تحضير للتدريب: تطبيع على الكتفين، إسناد اليد يسار/يمين حسب أقرب رسغ pose، فلتر مسافة، استيفاء الفجوات، طول 64، augmentation، و`KeypointDataset` |
| `models.py` | `ConvTransformer` (~1.4M parameter) و`GRUBaseline` (~0.54M، للمقارنة) |
| `train.py` | تدريب وتقييم على fold واحد (top-1/top-5/macro-F1، confusion matrix، دقة لكل شخص)، يحفظ كل تجربة في `outputs/runs/<name>/` |
| `data_analysis.py` | جداول ورسومات الداتا، clustermap بين الكلاسات، t-SNE. `--lang ar` للعربي، `--smoke` للملفات الجاهزة فقط |
| `live_demo.py` | عرض مباشر بالكاميرا (أو `--video`): نفس استخراج MediaPipe ونفس التجهيز، تقطيع الإشارة (تلقائي/يدوي)، أعلى 3 كلمات، وجملة. يشتغل بـ **بايثون النظام** |
| `sign_logic.py` | منطق العرض المباشر بدون cv2/torch (تقطيع الإشارة، المعايرة، تكوين الجملة) ليُختبر على داتا مولّدة |

## ترتيب التشغيل
1. `python src/run_extraction.py --workers 3`  -> `features_v2/` (حوالي 6 ساعات)
2. `python src/build_splits.py`  -> `splits/` (بعد انتهاء الاستخراج)
3. `python src/data_analysis.py [--lang ar]`  (اختياري)
4. `python src/train.py --fold holdout_03 --model cnn_transformer [--flip]`  (القلب الأفقي مطفأ افتراضياً)

## أي بيئة لأي سكربت
| السكربت | البيئة |
|---|---|
| `extract_keypoints.py`، `run_extraction.py` | **بايثون النظام** (Python 3.14): فيه mediapipe وopencv. `.venv_gpu` ما فيهم |
| `build_splits.py`، `data_analysis.py` | أي بيئة من الاثنتين |
| `train.py` | **`.venv_gpu`** (torch 2.14.1+cu126، الكرت MX330). بايثون النظام فيه torch للمعالج فقط |

تشغيل بـ `.venv_gpu`: `.venv_gpu\Scripts\python.exe src\train.py ...`

## العرض المباشر (live_demo.py)
المودل النهائي للتطبيق: `cnn_transformer` بدون flip، مدرَّب على **كل** الفيديوهات الفريدة للأشخاص الثلاثة (23 epoch = وسيط أفضل epoch بالـ 3 folds). **ما إله رقم test** لأنه ما بقي شخص خارج التدريب؛ أرقام الأداء الرسمية هي من الـ 3 folds (`docs/evidence/experiments_log.md`).
```
python src/live_demo.py --checkpoint outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt --calibrate
python src/live_demo.py --checkpoint <best.pt> --mode manual            # SPACE = بداية/نهاية الإشارة
python src/live_demo.py --checkpoint <best.pt> --dominant-hand right    # لمن يأشّر بإيده اليمنى (يقلب الفريم قبل MediaPipe)
python src/live_demo.py --checkpoint <best.pt> --video clip.mp4 --mode whole --no-display
```
تشخيص الكاميرا: `--fps-test 4` يقيس الـ fps الحقيقي (بدون حفظ صور)؛ `--record DIR --label 0160` يحفظ كل إشارة كملف npz بصيغة `features_v2` مع الـ timestamps والـ fps الحقيقي؛ ثم `python scripts/compare_live_vs_dataset.py --recordings DIR --checkpoint <best.pt>` يقارنها بفيديوهات نفس الكلمة بالداتا (عدد الفريمات، الـ fps، كشف كل يد، اليد المتحركة، عرض الكتفين، مدى حركة الرسغ) ويطلّع تقرير. الإشارة تُعاد قياسها لـ 30 fps حسب الـ timestamps قبل التجهيز (`--no-resample` للمقارنة)، والتفاصيل بـ `docs/evidence/fps_resampling.md`. حد إضافة الكلمة للجملة افتراضياً 40% وبيتعدّل من الشريط بالنافذة أو بمفتاحي + و -.
أسماء الكلمات: `models/class_names.json` (من `scripts/export_class_names.py`). المفاتيح: SPACE، m (تبديل تلقائي/يدوي)، r (معايرة مستوى "اليد مرفوعة")، u (تراجع)، c (مسح)، q/ESC.
الفريم يدخل المودل **بدون عكس** مثل الداتا (الأشخاص يحرّكون يدهم اليسرى غالباً)؛ العرض على الشاشة معكوس كمرآة فقط.

## لعبة "إشارتي" (src/game/) — المرحلة الثانية
لعبة تعليمية: كلمة، واللاعب يقلّد إشارتها قدام الكاميرا، والمودل النهائي يقيّمه. 7 قلوب، عدّ تنازلي 3-2-1 ثم تسجيل 5 ثواني، نجوم ونقاط، و7 عوالم حسب الفئات.
- `src/game/logic.py`: منطق اللعبة بدون واجهة (العوالم، ترتيب الكلمات، التقييم، حالة الجولة، حفظ التقدّم). كل الحدود بـ `src/game/game_config.json`. الكلمة **تحدّي** إذا متوسط دقتها على الـ 3 folds أقل من 65%.
- `src/game/readiness.py` + `pose_targets.json`: **صندوق التموضع**: خيال راس وكتفين، وفحص لحظي: الكتفين ظاهرين، وعرضهم ليس أصغر من مدى KArSL وليس أكبر من 0.45 من ارتفاع الفريم (المسافة بحد ذاتها مش مهمة لأن النقاط بتتطبّع على عرض الكتفين)، والكوعين ظاهرين، وفي مسافة فوق الراس، والرسغين ضمن الصورة، ومنتصف الكتفين قريب من نص الصورة. أثناء التسجيل إذا يد طلعت برا الصورة من اليمين أو اليسار أو فوق (أكثر من 10% من الإشارة) ما بتنحسب المحاولة (بدون خسارة قلب). الحافة السفلية مستثناة لأنه بـ 23% من فيديوهات KArSL اليد المرتاحة مقطوعة منها طول الوقت. الإطار أحمر مع رسالة بالعربي أو أخضر، و"ابدأ" ما بيشتغل إلا والإطار أخضر. إذا ضاعت الوضعية أثناء العدّ التنازلي تنلغي المحاولة (بدون خسارة قلب).
- `src/game/server.py`: المحرّك + FastAPI (WebSocket `/ws`). يستورد الكاميرا والتجهيز وإعادة القياس لـ 30 fps من `live_demo.py` (بدون نسخ). كل محاولة تنحفظ بـ `game_attempts/*.npz` (خارج git) مع الكلمة والنتيجة.
- `src/game/reference.py` + `reference_clips.json`: **الإشارة المرجعية** جنب الكاميرا: (أ) فيديو KArSL الأكثر تمثيلاً للكلمة مع **تمويه الوجه تلقائياً** (MediaPipe face detection، `models/blaze_face_short_range.tflite`) من مسار `KArSLn` بـ `config.local.json` (ما بيتنسخ أي فيديو للريبو أو Docker)، أو (ب) هيكل نقاط متحرك من ملف الـ features (بدون وجه، وهو البديل التلقائي). أزرار: تبديل، إعادة، أبطأ ×0.5.
  **تحسين المرجع:** الفيديو هو الافتراضي والهيكل بديل (وبديل تلقائي)، صورة أوضح (960 بكسل، JPEG 90، بدل 360 و78؛ الفيديوهات الأصلية 1080p أصلاً بجودة عالية)، مساحة أكبر مع زر **تكبير** لملء الشاشة، سرعة **عادي / 0.5× / 0.25×** مع إيقاف وإعادة وتكرار تلقائي، **مربع تقريب اليدين** بيتبع الأيدي (الوجه بيتموّه قبل القص)، شريط تقدّم مع علامتي **بداية/نهاية** (بيضغط عليه للقفز)، والهيكل بخلفية غامقة وخطوط عريضة وكل الأصابع واليد اليمنى أصفر واليسرى سماوي. التفاصيل بـ `docs/evidence/reference_quality.md`. ما في أي فيديو أو وجه بالريبو.
- `src/game/web/`: **الواجهة بالتصميم المعتمد** (`docs/design/isharati_design/`، عربي RTL): 4 شاشات (الرئيسية، خريطة المستويات، اللعب، النتيجة)، خط Baloo Bhaijaan 2 محلي (`web/fonts/`) فاللعبة بتشتغل بدون إنترنت، أزرار ثلاثية الأبعاد، قلوب بتنكسر، قصاصات ملوّنة، دائرة العد التنازلي، وأصوات قصيرة (`web/sounds/`) مع زر كتم. لوحة التشخيص مخفية، وبتظهر بالمفتاح **Shift+D**. الحركات بتتعطّل مع إعداد `prefers-reduced-motion`. مصادر الخط والأصوات بـ `docs/design/CREDITS.md`، ولقطات الشاشات بـ `docs/design/screenshots/`. `src/game/app.py`: نافذة سطح مكتب (pywebview) أو المتصفح.
- `docs/game_word_order.md`: ترتيب الكلمات بكل عالم. `docs/evidence/game_mode_accuracy.md`: دقة قواعد اللعبة على الداتا (top-1/2/3 ونسبة قبول الكلمة الغلط).
```
pip install -r requirements-game.txt
run_game.bat                      # نافذة سطح مكتب
run_game.bat --browser            # بالمتصفح للتجربة
run_game.bat --video clip.mp4     # فيديو بدل الكاميرا (للفحص)
python scripts/game_selftest.py   # فحص الدورة كاملة بدون كاميرا
python scripts/ui_check.py        # فحص كود الصفحة بـ Edge بدون خادم (--screenshots: ولقطات الشاشات)
python scripts/make_sounds.py     # إعادة توليد الأصوات
```
الكاميرا: بتُطلب بدقة 1280×720 (وإذا ما انقبلت، أعلى دقة 16:9 بتدعمها) وبتنطبع الدقة الفعلية عند التشغيل؛ `--resolution 1920x1080` لغيرها. **اختيار الكاميرا:** الإعدادات (⚙) بتعرض الكاميرات الموصولة **بأسمائها** (مدمجة / خارجية)، واختيارك بيتحفظ **بالاسم** مش بالرقم (الرقم بيتغيّر لما تشيل الكاميرا وترجعها) بـ `game_data/settings.json`. الافتراضي: كاميرا خارجية إذا موصولة، وإلا الأولى. من الأمر: `--camera 1` (رقم) أو `--camera UGREEN` (اسم أو جزء منه) وبيغلب لهالتشغيلة. المعايرة مربوطة بالكاميرا (باسمها)، وكاميرا جديدة بتطلب معايرة جديدة. لوحة التشخيص بتعرض اسم الكاميرا ودقتها. الأسماء من مكتبة `cv2-enumerate-cameras` (بـ `requirements-game.txt`)، وصفة "مدمجة" من سياسة الإزالة بويندوز (`src/game/cameras.py`).
**عرض الكاميرا ومعايرتها:** `--preview mirror` (الافتراضي، مثل المرآة) أو `--preview normal` (بدون عكس)، وزر "العرض" على الكاميرا وبالإعدادات (⚙) بيبدّل ويتذكّر اختيارك (`game_data/settings.json`)؛ هاد للعرض بس وما بيغيّر الفريم اللي بيدخل المودل. عند أول تشغيل مع كاميرا جديدة اللعبة بتطلب "ارفع إيدك اليمين فوق راسك لثانيتين" وبتفحص من الـ pose إذا الصورة الخام معكوسة من الدرايفر، وبتقرر إذا لازم تنعكس قبل MediaPipe ليتطابق الفريم مع الداتا، وبتحفظ النتيجة لكل كاميرا (زر "أعد المعايرة" بالإعدادات). فحص الداتا اللي بيحدد اتجاهها (الداتا بصورة "مرآة": يد المُشير اليمنى على النصف الأيمن من الصورة) بـ `docs/evidence/camera_orientation.md`؛ وإذا بتحبي العكس: `calibration.dataset_view` بالـ config. لوحة التشخيص بتعرض "الكاميرا الخام: طبيعية / معكوسة".
**العوالم:** 11 عالم حسب المعنى وبأحجام متقاربة (10 إلى 18 كلمة، المجموع 151) بـ `src/game/game_config.json`، وترتيب كلمات كل عالم بـ `docs/game_word_order.md`. رسمة الـ clustering بتضل على الفئات السبع القديمة (ثابتة بـ `scripts/word_clustering.py`) عشان أرقام الاجتماع ما تتغيّر.
**الثيم:** `src/game/web/theme.css` (design tokens: ألوان وزوايا ومسافات وحركة) وكل المكوّنات بـ `style.css` بتستخدمه فقط؛ التفاصيل وقياس التباين (WCAG AA) بـ `docs/design/THEME.md` وبـ `python scripts/theme_contrast.py`.
**ملفات اللاعبين:** أول تشغيل بيطلب الاسم والفئة العمرية وسبب الاستخدام ومستوى لغة الإشارة واليد المفضّلة (`src/game/profiles.py`)، وبيتحفظوا محلياً بـ `game_data/profiles.json` (مع `progress_<id>.json` و`history_<id>.jsonl` لكل لاعب؛ كلها بـ `.gitignore`). اللاعب الراجع بيدخل مباشرة بآخر ملف، وشاشة "مين بيلعب؟" للتبديل والتعديل والحذف. اليد المفضّلة "يمين" = `--dominant-hand right` (والخيار بالأمر بيغلب لهالتشغيلة؛ `--no-profiles` للاعب واحد بدون تسجيل). كل محاولة بتنحفظ بـ `game_attempts/*.npz` مع رقم اللاعب وإجاباته (بدون الاسم) ونوعها (`play` أو `practice`)، وبسطر بسجل اللاعب. **صفحة التقدّم** (`src/game/stats.py`): السكور والنجوم والكلمات المتعلَّمة ونسبة الصح، جدول لكل كلمة، أصعب 5 كلمات (جرّبها مرتين على الأقل)، رسم الدقة اليومية، و**تصدير CSV** (بدون الاسم، UTF-8 مع BOM لـ Excel). **صفحة التعلّم:** الكلمات حسب العالم، والمرجع، وتدريب حر بدون قلوب ولا نقاط (ما بينحسب بالجدول ولا بنسبة الصح).
**الاتجاه التلقائي مفعّل افتراضياً** (`orientation.auto` بالـ config): كل محاولة بتتقيّم كما هي ومعكوسة، والمعكوس بيُقبل بس إذا الكلمة المطلوبة أول توقع فيه (كلمات الجهة مستثناة)؛ القرار والأرقام بـ `docs/evidence/orientation_duration.md`. توحيد المدة مطفأ. `--dominant-hand right` لسا بيعكس الفريم قبل MediaPipe (التحليل: `docs/evidence/game_attempts_analysis.md`).
التقييم: 3 نجوم إذا الكلمة أول توقع واحتمالها ≥ 50%، نجمتين إذا أول توقع، نجمة إذا ضمن أعلى 3، وغير هيك فشل (يخسر قلب). الإشارة تُقصّ من التسجيل بالتقطيع التلقائي (أطول مقطع) وإلا يُستخدم التسجيل كله.

### الجمل والترجمة الحرة (من كذا إشارة)
- **عالم "جمل" (العالم 12، مفتوح دايماً):** 15 جملة من 2 إلى 3 كلمات من الـ 151 (بدون ضمائر) بـ `src/game/game_config.json` (`sentences`). بتظهر الجملة، عدّ 3 ثواني، وتسجيل لحد زر **"خلصت"** (أو 15 ثانية كحد أقصى)، ومؤشر **"كلمة 1/3"** فوق الكاميرا. **قاعدة اللاعب: نزّل إيديك لحظة بين كل كلمة والثانية** (التقطيع بيعتبر الإشارة انتهت لما اليدين تنزلوا 0.2 ثانية، أو الحركة تتوقف 0.67 ثانية).
- **التقييم:** السيرفر بيرجّع **كل** الإشارات الموجودة بالتسجيل (الأطول بس بعالم الكلمات العادي، وما تغيّر)، وبيربط كلمات الجملة فيها **بالترتيب** (لو العدد مش مطابق: أفضل ربط بنفس الترتيب `sentences.align`، والكلمة بدون إشارة بتنحسب غلط). كل كلمة بتتقيّم بقاعدة النجوم نفسها، وبتظهر ✓ أو ✗ ومعها اللي فهمه الموديل. الجملة **نجحت** إذا نص كلماتها على الأقل مقبولة، نجومها = متوسط نجوم كلماتها، ونقاطها = نقاط كلماتها + **مكافأة 30** إذا كلها صح؛ النجاح بيفتح الجملة التالية، والفشل بيكسر قلب.
- **"كلمة كلمة" هو الافتراضي** (`sentences.mode` بالـ config): نافذة تسجيل منفصلة (5 ثواني) لكل كلمة بترتيبها، وكل كلمة بتنقصّ مثل عالم الكلمات. بين الكلمتين بتظهر **"الكلمة الجاية: ..."** مع عدّ 2 ثانية ومرجع الكلمة الجاية، وبعدها "ابدأ!". زر "خلصت الكلمة" بينهي النافذة بدري. **"المستمر"** (تسجيل واحد لكل الجملة) خيار بالإعدادات (⚙ ← طريقة تسجيل الجمل) وبينحفظ بـ `game_data/settings.json`.
- **كل محاولة جمل بتنحفظ:** حتى لو انلغت (الوضعية ضاعت)، أو طلعتِ من الشاشة، أو صار خطأ بالتقييم: بينحفظ التسجيل مع السبب (`..._cancelled.npz` و`..._abandoned.npz` و`..._error.npz` بجانب باقي المحاولات، وفيهم `status` و`reason` والـ traceback)، وبيتكتب سطر واضح بـ **`game_data/sentence_log.txt`** (الوقت، الحالة، الجملة، الطريقة، **اسم الكاميرا** وهل معايَرة وهل في عكس، والسبب، واسم الملف). الخطأ بيظهر للاعب كتحذير بدون خسارة قلب. اسم الكاميرا ظاهر تحت الكاميرا بشاشة الجمل وبالترجمة الحرة.
- **تصليح التقطيع المستمر (مجهّز وغير مفعّل):** `sentences.continuous_fix.enabled` بالـ config: مستوى "اليد مرفوعة" من إيدك المرتاحة (0.7 × ارتفاعها بدل 0.7 الثابت)، والأوقات بالثواني بدل الإطارات (حسب fps الكاميرا الحقيقي)، وحد حركة أعلى (0.015) وأقصى مدة للإشارة 8 ثواني. ما فعّلته لأنه على إشاراتك الحقيقية الوحيدة المتوفرة ما كان أفضل من العادي (انظر `docs/evidence/sentence_eval.md`).
- **وضع التسجيل للقياس:** بخريطة عالم "جمل" زر "وضع التسجيل للقياس"، وبعدها ضغطة على جملة بتسجّلها بدون قلوب ولا نقاط، وبتحفظ **نقاط الإيدين والجسم فقط (بدون صور)** مع الجملة الصح بـ `sentence_recordings/` (خارج git).
- **ترجمة حرة (زر بالرئيسية):** "ابدأ" (عدّ 3 ثواني) وتقطيع مستمر، وكل إشارة بتتصنّف **كما هي ومعكوسة** وبيُؤخذ الأوضح (الأعلى احتمالاً، والتعادل = كما هي، وكلمات الجهة ما بتنعكس أبداً، `variants.pick_free`)، وبتنكتب إذا ثقتها ≥ 50%؛ إذا أقل بتظهر أفضل 3 كلمات لتختار، وكل كلمة إلها بدائلها. تراجع، مسح، و**"انطق"**: `speechSynthesis` بصوت عربي من الجهاز (جهازنا فيه Microsoft Naayf)، وإذا ما في صوت عربي بتشتغل تسجيلات الكلمات الـ 151 (`src/game/web/words_audio/`، من `python scripts/make_word_audio.py`) وحدة ورا وحدة.
- **القياس:** `python scripts/sentence_eval.py` بيعيد تشغيل تسجيلات `sentence_recordings/` بنفس كود اللعبة وبيحسب دقة التقطيع ودقة الكلمة ودقة الجملة كاملة وWER، وبيكتب `docs/evidence/sentence_eval.md` (ومعها محاكاة من الداتا بأشخاص ما شافهم الموديل، لحين ما تتسجّل جمل حقيقية؛ الأرقام الحقيقية هي اللي تُنقل للتقرير).
- كل الإحصائيات وصفحة "تقدّمي" والـ CSV بتشمل الجمل (محاولة الجملة = محاولة، وبالـ CSV أعمدة `kind` و`words_correct` و`words_total` و`signs_found` و`per_word`).

## MLflow (متطلب GP2)
كل تشغيل لـ `train.py` يُسجَّل في MLflow: experiment باسم `sujood-ksl`، والـ metadata في `mlflow.db` والـ artifacts في `mlruns/` (كلاهما خارج git).
يُسجَّل: كل الإعدادات + git commit، وmetrics لكل epoch، ونتائج الـ test (top-1/top-5/macro-F1 ودقة كل شخص)،
وconfig.json وlog.csv وconfusion matrix وper_person_test.json، والموديل. الـ run ID يُطبع ويُحفظ في `outputs/runs/<name>/mlflow_run_id.txt`.
- الواجهة: `.venv_gpu\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns` ثم http://127.0.0.1:5000
- فحص سريع للخط كله بدون splits: `python src/train.py --fold holdout_03 --limit 200 --epochs 1`

## Data

- **الداتا:** KArSL (*Arabic Sign Language Database*). المرجع: A. H. A. Sidig, H. Luqman, S. Mahmoud, M. Mohandes, "KArSL: Arabic Sign Language Database", *ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)*, 2021. نستخدم جزء الكلمات المنفصلة (151 كلمة، 3 أشخاص).
- **غير مرفوعة على الريبو:** الفيديوهات الأصلية (`KArSLn/`) والنقاط المستخرجة (`features*/`)، لأن الفيديوهات تظهر فيها وجوه أشخاص حقيقيين، وحجمها كبير. كذلك صور التقرير (`outputs/report_figures/`) مستثناة لنفس السبب.
- **كيف تحصل عليها:**
  1. حصّل على KArSL من مؤلفيها (راجع البحث أعلاه لطريقة الطلب والترخيص)، وضعها في مجلد `KArSLn/` بجذر المشروع بنفس البنية (`01|02|03` / `train|test` / رقم الإشارة) مع `KARSL-150_Labels.xlsx`.
  2. ولّد النقاط: `python src/run_extraction.py` (يكتب `features_v2/`، ويحتاج بيئة فيها mediapipe و opencv، ويأخذ ساعات).
  3. ثم `python src/build_splits.py` لبناء `splits/`.

## How to run tests and evaluation

**الاختبارات** (بيانات مولّدة، بدون داتا حقيقية ولا mediapipe):
```
pip install -r requirements-gp2.txt          # torch نسخة CPU + pytest + mlflow + scikit-learn
python -m pytest tests -q
```
- `tests/synthetic.py` يولّد ملفات npz بنفس صيغة الاستخراج + `splits.json` + checkpoint بأوزان عشوائية (يُستخدم بالاختبارات وبالـ CI).

**التقييم** (checkpoint على split معيّن، يطبع JSON فيه top-1 و top-5 و macro-F1 والدقة لكل شخص):
```
python src/evaluate.py --ckpt outputs/runs/<name>/best.pt --features features_v2 --split test
# --split train|val|test ، --fold لتغيير الـ fold المخزّن بالـ checkpoint ، --out res.json لحفظ الناتج
```

**التقييم داخل Docker** (الـ features والـ checkpoint بتنركّب كـ volume، ما بتنحط بالصورة):
```
docker build -f docker/Dockerfile.eval -t gp2-eval .
docker run --rm -v /path/to/data:/data gp2-eval     --ckpt /data/best.pt --features /data/features_v2 --splits /data/splits.json --split test
```
- **CI** (`.github/workflows/gp2.yml`): بيشغّل pytest، ثم يبني الصورة ويجرّبها على بيانات مولّدة مع checkpoint عشوائي (فحص تشغيل فقط، مش دقة). دفع الصورة على Docker Hub من `main` فقط.
- `src/train.py` يستورد دوال المقاييس من `src/evaluate.py` (تنفيذ واحد للمقاييس).

## ملاحظات عن الداتا
- المجلدات 01/02/03 = ثلاثة أشخاص (signers) والأرقام 0160..0310 = الإشارة.
- في `02/test` يوجد 160 عينة على شكل فولدرات صور jpg بدل mp4 (تُعالج بنفس الصيغة).
- في الشخص 03، 1,120 من 1,208 ملف test نسخ مطابقة لملفات train (تسرّب)؛ يزيلها `build_splits.py`.
- `01/train/0165` فيه 42 ملف كلها نسخ من 0164 (اسمها 0164) فتُستبعد، فكلاس 0165 ما عنده train للشخص 01.
- تسمية Left/Right من MediaPipe غير موثوقة عند ظهور يد واحدة، لذلك الإسناد حسب أقرب رسغ.

## ملفات MediaPipe (إذا ضاعت من models/)
- https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
- https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
