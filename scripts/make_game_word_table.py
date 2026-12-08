"""docs/game_word_order.md: the words of every world in game order (easy -> hard, challenge words last) with their accuracy.

  python scripts/make_game_word_table.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from game import logic  # noqa: E402

cfg = logic.load_config()
L = ["# إشارتي: ترتيب الكلمات بكل عالم", "",
     "مولَّد بـ `scripts/make_game_word_table.py` من `src/game/word_difficulty.json` (دقة الـ test لـ cnn_transformer بدون flip على الشخص الغائب، "
     "fold 01 / 02 / 03) و`src/game/game_config.json`. الترتيب من الأسهل للأصعب حسب **متوسط** الدقة؛ الكلمة **تحدّي** إذا دقتها أقل من "
     f"{int(cfg.challenge_mean_acc_threshold * 100)}% (متوسط الـ 3 folds)، وتكون بآخر العالم. "
     "ملاحظة: fold 03 فيه 8 فيديوهات اختبار لأغلب الكلمات، فدقته بقفزات 12.5%.", ""]
for w in logic.build_worlds(cfg):
    n_ch = sum(x.challenge for x in w.words)
    L += [f"## {w.name_ar} ({w.name_en}): {len(w.words)} كلمة، منها {n_ch} تحدّي", "",
          "| # | الرقم | الكلمة | English | دقة fold 01 | fold 02 | fold 03 | المتوسط | تحدّي |", "|---|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(w.words, 1):
        a = " | ".join(f"{v * 100:.0f}%" for v in x.fold_acc)
        L.append(f"| {i} | {x.id} | {x.ar} | {x.en} | {a} | **{x.mean_acc * 100:.0f}%** | {'تحدّي' if x.challenge else ''} |")
    L.append("")
(ROOT / "docs" / "game_word_order.md").write_text("\n".join(L), encoding="utf-8")
print("docs/game_word_order.md written")
