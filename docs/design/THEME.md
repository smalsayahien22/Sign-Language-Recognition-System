# ثيم اللعبة الموحّد (theme v2)

كل الألوان والأحجام بملف واحد: `src/game/web/theme.css` (متغيرات CSS). `style.css` ما فيه ولا لون مكتوب (بيفحصه `tests/test_game_theme.py`).

## الألوان (كل لون إله معنى)
| المتغير | القيمة | الاستخدام |
|---|---|---|
| `--bg` | `#EEF2F6` | خلفية الصفحة |
| `--card` / `--border` | `#FFFFFF` / `#DCE3EA` | البطاقات وحدودها الناعمة |
| `--primary` / `--primary-h` | `#4A6B8A` / `#3B5672` | الزر الأساسي، الروابط، حدود الأزرار الثانوية، الحالة الحالية، hover |
| `--text` / `--text-2` | `#1F2D3A` / `#606E7E` | النص الأساسي / الثانوي |
| `--accent` (+`-ink`, `-soft`) | `#E8B4A0` | النجوم والإنجازات |
| `--success` (+`-ink`, `-soft`) | `#4E9A7A` | الصح |
| `--error` (+`-ink`, `-soft`) | `#C8645A` | الغلط، والقلوب بنفس اللون |
| `--skeleton-right` / `--skeleton-left` | `#FFC93C` / `#7CF2D0` | الهيكل (ما تغيّر) |

## قواعد الشكل
- الخط Baloo Bhaijaan 2 (محلي). زوايا البطاقات 12px والأزرار 8px (الدوائر والأشرطة بس لها شكل ثاني). مسافات من `--sp-1..7` (4 إلى 48px). ظل خفيف واحد.
- **زر أساسي واحد بكل شاشة** (معبّأ)، والباقي ثانوي (حدود بدون تعبئة). الخيار المختار: خلفية `--primary-soft` مع حد أغمق. زر الحذف المؤكَّد بلون الغلط الغامق.
- بدون تدرّجات ولا إيموجي ملوّن (الأيقونات بلون النص). الأنيميشن: قصيرة (0.15 إلى 0.5 ثانية)، بدون اهتزاز ولا حركة مستمرة، وبتتوقف كلها مع `prefers-reduced-motion`. القلب المكسور: نزلة خفيفة بدل الاهتزاز. القصاصات: 8 قطع بألوان الثيم.
- الأصوات: نغمات جيب ناعمة وهادية (الذروة حوالي 0.15)، من `scripts/make_sounds.py`.

## التباين (WCAG AA) - `python scripts/theme_contrast.py`
النص العادي 4.5:1 على الأقل، والرسومات وحدود الأزرار 3:1.

| الزوج | النسبة | الأدنى | الاستخدام |
|---|---|---|---|
| text على bg | 12.49 | 4.5 | main text on the page |
| text على card | 14.05 | 4.5 | main text on cards |
| text-2 على bg | 4.63 | 4.5 | secondary text on the page |
| text-2 على card | 5.21 | 4.5 | secondary text on cards |
| text-2 على primary-soft | 4.54 | 4.5 | secondary text on a selected item |
| primary على bg | 4.96 | 4.5 | secondary buttons and links on the page |
| primary على card | 5.58 | 4.5 | secondary buttons and links on cards |
| white على primary | 5.58 | 4.5 | primary button text |
| white على primary-h | 7.61 | 4.5 | primary button hover |
| primary-h على primary-soft | 6.62 | 4.5 | selected item text |
| primary على primary-soft | 4.86 | 4.5 | tag and selected chip |
| success-ink على card | 5.55 | 4.5 | right: text on cards |
| success-ink على bg | 4.93 | 4.5 | right: text on the page |
| success-ink على success-soft | 4.74 | 4.5 | right: text on its tint |
| white على success-ink | 5.55 | 4.5 | right: solid badge / countdown go |
| error-ink على card | 5.62 | 4.5 | wrong: text on cards |
| error-ink على bg | 5.00 | 4.5 | wrong: text on the page |
| error-ink على error-soft | 4.65 | 4.5 | wrong: text on its tint |
| white على error-ink | 5.62 | 4.5 | wrong: solid badge, danger button, position message |
| text على accent-soft | 11.96 | 4.5 | text on the highlight tint |
| text على accent | 7.67 | 4.5 | initial letter on the avatar |
| white على cam | 16.46 | 4.5 | text over the camera |
| white على skeleton-bg | 17.70 | 4.5 | text over the reference picture |
| primary على card | 5.58 | 3.0 | control border (secondary button, input) on cards |
| primary على bg | 4.96 | 3.0 | control border on the page |
| accent-ink على card | 3.68 | 3.0 | stars and flame outline on cards |
| accent-ink على bg | 3.27 | 3.0 | star glyphs on the page |
| success على card | 3.37 | 3.0 | right: progress, done node, border |
| error على card | 3.87 | 3.0 | wrong: hearts, border |
| error على bg | 3.44 | 3.0 | wrong: border on the page |
| primary على card | 5.58 | 3.0 | chart bars |
| success على cam | 4.88 | 3.0 | camera frame: right |
| error على cam | 4.25 | 3.0 | camera frame: wrong |

## اختلافات عن القيم المطلوبة (بسبب التباين)
- **النص الثانوي** `#6B7B8C` بيعطي 3.9:1 على الخلفية و4.3:1 على الأبيض (الحد 4.5:1)، فاستخدمنا `#606E7E` (أغمق 10%): 4.6:1 و5.2:1.
- **الصح والغلط والمميّز كنص:** `#4E9A7A` و`#C8645A` و`#E8B4A0` بتعطي 3.4 و3.9 و1.8 على الأبيض. بقيت هي ألوان التعبئة والرسومات (القلوب، العقد المنجزة، النجوم)، وللنص والشارات المعبّأة استخدمنا درجة أغمق من نفس اللون: `--success-ink` و`--error-ink` و`--accent-ink`.
- **الخيار المختار** `--primary-soft: #EAF0F5` (مش أغمق) عشان النص الثانوي يضل فوقه بتباين 4.5:1.

## اللقطات
`docs/design/screenshots/theme_v2/before/` و`after/` (نفس الشاشات والبيانات الاصطناعية، بدون وجوه).
