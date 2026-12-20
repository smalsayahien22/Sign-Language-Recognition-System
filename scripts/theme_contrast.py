"""WCAG contrast check of the game theme (src/game/web/theme.css). Reads the colour tokens, checks every foreground / background pair that the
components use (style.css) and prints a table; exits 1 when a pair is below its minimum.

  normal text 4.5:1 (AA) | large text and graphics / control borders 3:1 (AA, WCAG 1.4.11)

  python scripts/theme_contrast.py
"""
import re
import sys
from pathlib import Path

THEME = Path(__file__).resolve().parents[1] / "src" / "game" / "web" / "theme.css"
WHITE = "#FFFFFF"


def tokens(path=THEME):
    return {k: v.upper() for k, v in re.findall(r"--([a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})\b", Path(path).read_text(encoding="utf-8"))}


def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(h):
    r, g, b = (int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def ratio(a, b):
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# (foreground, background, minimum, where it is used). A name is a token; "white" is #FFFFFF.
TEXT, GRAPHIC = 4.5, 3.0
PAIRS = [
    ("text", "bg", TEXT, "main text on the page"), ("text", "card", TEXT, "main text on cards"),
    ("text-2", "bg", TEXT, "secondary text on the page"), ("text-2", "card", TEXT, "secondary text on cards"),
    ("text-2", "primary-soft", TEXT, "secondary text on a selected item"),
    ("primary", "bg", TEXT, "secondary buttons and links on the page"), ("primary", "card", TEXT, "secondary buttons and links on cards"),
    ("white", "primary", TEXT, "primary button text"), ("white", "primary-h", TEXT, "primary button hover"),
    ("primary-h", "primary-soft", TEXT, "selected item text"), ("primary", "primary-soft", TEXT, "tag and selected chip"),
    ("success-ink", "card", TEXT, "right: text on cards"), ("success-ink", "bg", TEXT, "right: text on the page"),
    ("success-ink", "success-soft", TEXT, "right: text on its tint"), ("white", "success-ink", TEXT, "right: solid badge / countdown go"),
    ("error-ink", "card", TEXT, "wrong: text on cards"), ("error-ink", "bg", TEXT, "wrong: text on the page"),
    ("error-ink", "error-soft", TEXT, "wrong: text on its tint"), ("white", "error-ink", TEXT, "wrong: solid badge, danger button, position message"),
    ("text", "accent-soft", TEXT, "text on the highlight tint"), ("text", "accent", TEXT, "initial letter on the avatar"),
    ("white", "cam", TEXT, "text over the camera"), ("white", "skeleton-bg", TEXT, "text over the reference picture"),
    ("primary", "card", GRAPHIC, "control border (secondary button, input) on cards"), ("primary", "bg", GRAPHIC, "control border on the page"),
    ("accent-ink", "card", GRAPHIC, "stars and flame outline on cards"), ("accent-ink", "bg", GRAPHIC, "star glyphs on the page"),
    ("success", "card", GRAPHIC, "right: progress, done node, border"),
    ("error", "card", GRAPHIC, "wrong: hearts, border"), ("error", "bg", GRAPHIC, "wrong: border on the page"),
    ("text", "primary-soft", TEXT, "free translation: a word of the text"),
    ("white", "error", GRAPHIC, "sentences: number of a wrong word"),
    ("primary", "card", GRAPHIC, "chart bars"), ("success", "cam", GRAPHIC, "camera frame: right"), ("error", "cam", GRAPHIC, "camera frame: wrong"),
]


def check(path=THEME):
    t = tokens(path)
    t["white"] = t.get("on-fill", WHITE)
    rows = []
    for fg, bg, need, what in PAIRS:
        r = ratio(t[fg], t[bg])
        rows.append((fg, bg, r, need, what, r >= need))
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = check()
    for fg, bg, r, need, what, ok in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {r:5.2f} (min {need})  {fg:12s} on {bg:13s} {what}")
    bad = [x for x in rows if not x[5]]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} pairs pass WCAG AA")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
