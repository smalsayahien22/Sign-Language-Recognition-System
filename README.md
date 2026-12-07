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
outputs/           analysis/ (تحليل الداتا)، report_figures/ (صور للتقرير)، runs/ (تجارب التدريب)
archive/           سكربتات وملفات تجارب قديمة (غير مستخدمة)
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
