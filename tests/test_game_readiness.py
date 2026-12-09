"""Position box of the game (src/game/readiness.py): pure logic."""
import pytest

from game import logic, readiness
from game.readiness import ReadinessChecker, load_targets

T = load_targets()
W50 = T["shoulder_width_rel_height"]["p50"]
Y50 = T["shoulder_mid_y"]["p50"]


def run(chk, n=12, **kw):
    r = None
    for _ in range(n):
        r = chk.update(**kw)
    return r


def good(**over):
    return dict(shoulders=True, width_h=W50, cx=0.5, cy=Y50, width_w=W50 * 0.75, **over)


def checker():
    return ReadinessChecker(T, logic.load_config().position)


def test_ok_inside_the_kar_sl_range_and_green():
    # why: the start button is only allowed when the player sits like the dataset signers
    r = run(checker(), **good())
    assert r.ok and r.code == "ok" and r.message == readiness.MESSAGES["ok"]


@pytest.mark.parametrize("kw, code, msg", [
    (dict(shoulders=False), "no_shoulders", "خلّي كتافك ظاهرين"),
    (dict(width_h=W50 * 0.6), "too_far", "قرّب شوي"),
    (dict(width_h=0.50), "too_close", "ارجع لورا"),
    (dict(elbows_ok=False), "no_elbows", "خلّي كوعينك ظاهرين"),
    (dict(headroom=0.0), "no_headroom", "اترك مسافة فوق راسك"),
    (dict(wrists_in=False), "wrists_out", "خلّي إيديك ضمن الصورة"),
    (dict(cx=0.2), "move_right", "تحرّك لليمين"),            # on the mirror screen the player is too far left
    (dict(cx=0.8), "move_left", "تحرّك لليسار"),
    (dict(cy=0.95), "too_low", "اجلس أعلى شوي"),
    (dict(cy=0.05), "too_high", "انزل شوي"),
])
def test_red_with_an_arabic_message(kw, code, msg):
    # why: the player must know what to change
    r = run(checker(), **{**good(), **kw})
    assert (r.ok, r.code, r.message) == (False, code, msg)


def test_being_close_is_fine_as_long_as_everything_is_in_the_picture():
    # why: the keypoints are normalised by the shoulder width, so distance alone does not matter: up to 45% of the frame height is accepted
    r = run(checker(), **{**good(), "width_h": 0.40})
    assert r.ok
    assert not run(checker(), **{**good(), "width_h": 0.40, "wrists_in": False}).ok
    assert run(checker(), **{**good(), "width_h": 0.46}).code == "too_close"


def test_shoulders_flicker_is_tolerated_but_losing_them_is_not():
    # why: one frame without shoulders must not flash red; losing them for good must
    chk = checker()
    run(chk, **good())
    assert chk.update(shoulders=False).ok                        # 1 of the last 10 frames: still ok (>= 80%)
    r = run(chk, n=6, shoulders=False)
    assert not r.ok and r.code == "no_shoulders"


def test_values_are_smoothed_so_one_bad_frame_does_not_change_the_message():
    chk = checker()
    run(chk, **good())
    assert chk.update(**{**good(), "width_h": W50 * 1.5}).ok       # a single outlier is averaged away
    assert not run(chk, n=10, **{**good(), "width_h": W50 * 2.0}).ok


def test_limits_come_from_the_dataset_and_the_config():
    # why: no limit is hard-coded: the width range is the KArSL p5-p95 widened by the margin of game_config.json
    w = T["shoulder_width_rel_height"]
    chk = checker()
    m = logic.load_config().position["width_margin"]
    assert chk.w_lo == pytest.approx(w["p5"] * (1 - m)) and chk.w_hi == logic.load_config().position["width_max_h"] == 0.45
    strict = ReadinessChecker(T, {**logic.load_config().position, "center_x_tol": 0.01})
    assert run(strict, **{**good(), "cx": 0.55}).code == "move_left"
    assert run(checker(), **{**good(), "cx": 0.55}).ok


def test_silhouette_for_the_page():
    s = checker().silhouette
    assert s["cx"] == 0.5 and s["shoulder_width_h"] == W50 and s["cy"] == Y50 and s["nose_dy_sw"] < 0
    assert s["width_range_h"][0] < W50 < s["width_range_h"][1]


def test_challenge_rule_and_config_are_consistent():
    cfg = logic.load_config()
    assert cfg.countdown_seconds == 3 and cfg.position["cancel_after_seconds"] > 0


def test_low_light_warning_first_with_hysteresis_and_no_check_without_luma():
    # why: in a dark room the shoulders are lost and the sign is not seen, so the player must hear "light" first, and the message must not flicker
    chk = checker()
    assert run(chk, **good(luma=130)).ok                                      # dataset-like light: fine
    r = run(chk, n=60, **good(luma=40))
    assert r.code == "low_light" and not r.ok and r.message == readiness.MESSAGES["low_light"] and r.luma < 70
    assert run(chk, n=60, **good(luma=75)).code == "low_light"                  # between 70 and 80: still warned (hysteresis)
    assert run(chk, n=60, **good(luma=130)).ok                                  # bright again: cleared
    assert run(checker(), **good()).ok                                          # luma not measured (video / tests): no light check
    assert run(checker(), n=60, shoulders=False, luma=30).code == "low_light"   # even when no shoulders are seen
