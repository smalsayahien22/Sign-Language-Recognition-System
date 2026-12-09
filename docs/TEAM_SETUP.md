# تشغيل لعبة "إشارتي" على جهازك (ويندوز)

الخطوات لجهاز ويندوز جديد (10 أو 11). الوقت الكلي حوالي 30 دقيقة، أغلبه تنزيل المكتبات. بتحتاج:
- كاميرا ويب، وإنترنت للتثبيت (حوالي 1.5 GB تنزيل و3 GB مساحة).
- ملف **Isharati_Team_Pack.zip** (بيجيك من سجود).

> كل أمر بالأسفل بتكتبه بـ **PowerShell** (ابحث عنه من قائمة ابدأ). هالتعليمات مجرّبة على Python 3.11.1.

## 1) نزّل Python 3.11.1
1. من https://www.python.org/downloads/release/python-3111/ نزّل **Windows installer (64-bit)**.
2. شغّله، و**علّم على "Add python.exe to PATH"** قبل ما تضغط Install Now.
3. تأكد (PowerShell جديد):
   ```
   py -3.11 --version
   ```
   لازم يطلع `Python 3.11.1`. (النسخ الثانية 3.12 أو 3.13 أو 3.14 **ما تستخدمها**: المكتبات مجرّبة على 3.11.)

## 2) نزّل Git
نزّل وثبّت Git for Windows من https://git-scm.com/download/win (كل الخيارات الافتراضية). تأكد:
```
git --version
```

## 3) نزّل المشروع (فرع game)
```
cd $HOME\Desktop
git clone --branch game --single-branch https://github.com/smalsayahien22/Sign-Language-Recognition-System.git Isharati
cd Isharati
```
(المشروع بيصير بمجلد `Isharati` على سطح المكتب. أي مكان ثاني بيصلح.)

## 4) ثبّت المكتبات
```
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-game.txt
```
الأمر الأخير بياخد 10 إلى 20 دقيقة (فيه torch وmediapipe). المكتبات بتنزل جوّا `.venv` ما بتأثر على باقي جهازك.

إذا ظهر خطأ `SSL: CERTIFICATE_VERIFY_FAILED` انظر قسم "مشاكل" بالأخير.

## 5) حطّ محتوى الـ zip
فك الضغط **جوّا مجلد المشروع** (`Isharati`)، ووافق على دمج المجلدات. أسهل طريقة بـ PowerShell (إذا الـ zip على سطح المكتب):
```
Expand-Archive -Path "$HOME\Desktop\Isharati_Team_Pack.zip" -DestinationPath . -Force
git checkout -- requirements-game.txt
```
(السطر الأخير بيرجّع `requirements-game.txt` لنسخة git، عشان `git status` يضل نظيف وما يتعارض مع `git pull` بعدين.)
بعدها لازم يصير عندك:
- `outputs\runs\final_all_persons_cnn_transformer_noflip_n23\best.pt`: المودل النهائي.
- `game_data\reference_skeletons\`: 151 ملف، لكل كلمة ملف فيه نقاط الهيكل بس (بدون فيديو ولا وجوه).
- `requirements-game.txt`: نفس الملف اللي بالمشروع (نسخة احتياطية).
- `game_data\README_PACK.txt`: ملاحظة صغيرة عن الـ zip.

## 6) تأكد إنه كل شي جاهز
```
.venv\Scripts\python.exe scripts\check_team_setup.py
```
لازم كل السطور تطلع `OK` وبالآخر `Everything is ready`. إذا في سطر `PROBLEM` شوف قسم "مشاكل".

## 7) شغّل اللعبة
```
.\run_game.bat
```
- بيفتح نافذة اللعبة. إذا ما انفتحت نافذة، جرّب `.\run_game.bat --browser` (بيفتحها بالمتصفح).
- أول مرة ويندوز ممكن يسألك سماح للكاميرا: وافق.
- لوقف اللعبة: سكّر النافذة (أو Ctrl+C بالمتصفح).

## 8) كيف تلعب
1. دوس **العب** ثم اختار عالم، وبالعالم دوس على الكلمة المضيئة (أو "ابدأ!").
2. اجلس قدام الكاميرا لحد ما يصير **الإطار أخضر** (كتفينك وكوعينك ظاهرين وفي مسافة فوق راسك). الرسالة فوق الكاميرا بتقلك شو تعدّل.
3. شوف الإشارة المرجعية على اليمين (الهيكل عندك، لأنه فيديوهات الداتا مش موجودة) ودوس **ابدأ**: عدّ تنازلي 3-2-1 ثم 5 ثواني قلّد فيهم الإشارة.
4. النجوم والنقاط حسب اقتراب الموديل من الكلمة. غلط = ينكسر قلب (عندك 7).
5. **Shift+D** بيظهر لوحة التشخيص (للمطوّر). زر الصوت بزاوية الشاشة.

اللعبة بتحفظ محاولاتك محلياً بمجلد `game_attempts\` (نقاط الهيكل بس، بدون صور ولا فيديو) وتقدّمك بـ `game_data\progress.json`. ما بيطلعوا من جهازك.

## مشاكل

| المشكلة | الحل |
|---|---|
| `SSL: CERTIFICATE_VERIFY_FAILED` وقت `pip install` | السبب غالباً برنامج الحماية (مثل Avast) بيفحص الاتصال. حدّث pip وفي إيدك ملف شهادة الحماية، مثلاً لـ Avast: `.venv\Scripts\python.exe -m pip install --upgrade pip --cert "C:\ProgramData\Avast Software\Avast\wscert.pem"` وبعدها كمّل الأمر العادي (pip الجديد بيستخدم شهادات ويندوز). مع برنامج حماية ثاني اسأل مين بيديره. |
| `py -3.11` مش معروف | ما اتثبّت Python 3.11 أو ما علّمت "Add python.exe to PATH". أعد التثبيت. |
| `check_team_setup.py` بيقول camera ما انفتحت | سكّر أي برنامج بيستخدم الكاميرا (Zoom, Teams, المتصفح)، أو جرّب `.\run_game.bat --camera 1`. |
| الصفحة تعرض "الإضاءة ضعيفة، زيّد الإضاءة" | الغرفة معتمة: زيد الإضاءة أو واجه الضوء (مش ظهرك للشباك). اللعبة بتفتّح الصورة شوي تلقائياً بس الإضاءة الحقيقية أحسن. |
| الإطار ما بيصير أخضر | اتبع الرسالة فوق الكاميرا (قرّب/ابعد، تحرّك يمين/يسار، خلّي إيديك ضمن الصورة). |
| الصورة ضعيفة الجودة أو بطيئة | للأوضح: `.\run_game.bat --preview-width 1280 --jpeg-quality 95`. للأسرع على جهاز ضعيف: `.\run_game.bat --preview-width 640 --jpeg-quality 80`. |
| اللعبة بتدور على كاميرا ثانية | `.\run_game.bat --camera 1` (أو 2). |
| `port already in use` | `.\run_game.bat --port 8766`. |
| بدّك تحدّث الكود | بمجلد المشروع: `git pull`. وإذا تغيّرت المكتبات أعد الأمر الأخير من الخطوة 4. |
| Isharati_Team_Pack.zip ما فيه الملفات المذكورة | اطلب نسخة جديدة من سجود. |

لو في مشكلة غير هيك، ابعت لسجود صورة الشاشة مع مخرجات `check_team_setup.py`.
