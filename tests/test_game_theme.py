"""The game theme: design tokens in one file, no loose colours in the components, WCAG AA contrast."""
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "src" / "game" / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import theme_contrast as tc  # noqa: E402

HEX = re.compile(r"(?<![&\w])#[0-9A-Fa-f]{3,8}\b")


def test_tokens_are_the_agreed_palette():
    # why: the palette is a decision of the team; this fails when a colour is changed by accident
    t = tc.tokens()
    assert (t["bg"], t["card"], t["border"], t["text"]) == ("#EEF2F6", "#FFFFFF", "#DCE3EA", "#1F2D3A")
    assert (t["primary"], t["primary-h"], t["accent"], t["success"], t["error"]) == ("#4A6B8A", "#3B5672", "#E8B4A0", "#4E9A7A", "#C8645A")
    assert (t["skeleton-right"], t["skeleton-left"]) == ("#FFC93C", "#7CF2D0")          # the skeleton colours did not change
    css = (WEB / "theme.css").read_text(encoding="utf-8")
    assert "--radius-card: 12px" in css and "--radius-btn: 8px" in css and "Baloo Bhaijaan 2" in css


def test_no_loose_colours_outside_the_theme_file():
    # why: "every colour has a meaning": components use var(--token) only; the three files below have no hex or rgb() colour of their own
    for name in ("style.css", "index.html", "app.js"):
        text = (WEB / name).read_text(encoding="utf-8")
        assert not HEX.findall(text), (name, HEX.findall(text)[:5])
        if name == "style.css":
            assert "rgb(" not in text and "rgba(" not in text and "gradient" not in text, "colours and gradients belong to the tokens"


def test_the_pages_load_the_theme_before_the_components():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert html.index("/static/theme.css") < html.index("/static/style.css")


def test_contrast_meets_wcag_aa():
    bad = [(fg, bg, round(r, 2), need, what) for fg, bg, r, need, what, ok in tc.check() if not ok]
    assert not bad, bad


def test_no_infinite_animation_and_reduced_motion_is_respected():
    css = (WEB / "style.css").read_text(encoding="utf-8")
    assert "infinite" not in css and "prefers-reduced-motion: reduce" in css
    assert "shake" not in css and "shake" not in (WEB / "app.js").read_text(encoding="utf-8")


def test_one_primary_button_per_screen():
    # why: a filled button is the main action; everything else is an outline. Counted per screen / modal of index.html.
    html = (WEB / "index.html").read_text(encoding="utf-8")
    blocks = re.split(r'(?=<div id="(?:settings|confirm|calib|screen-\w+)")', html)
    for b in blocks:
        m = re.match(r'<div id="([\w-]+)"', b)
        if not m:
            continue
        n = len(re.findall(r'class="[^"]*\bbtn-(?:primary|danger)\b', b.split("<!-- ===")[0]))
        assert n <= 1, (m.group(1), n)


def test_no_colour_emoji_in_the_page():
    # why: an emoji brings its own colours (a blue magnifier, an orange lock); icons are drawn in the text colour
    for name in ("index.html", "app.js"):
        text = (WEB / name).read_text(encoding="utf-8")
        assert not re.findall("[\U0001F300-\U0001FAFF]", text), name
