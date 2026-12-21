"""Player profiles, attempt history, progress statistics, CSV export and free practice (no camera, no model)."""
import json
import threading

import pytest

from game import logic, profiles as prof, stats

GOOD = dict(name="سجود", age_group="18-30", reason="learn", sign_level="beginner", dominant_hand="right")


def store(tmp_path, **kw):
    return prof.ProfileStore(tmp_path / "profiles.json", **kw)


# ----------------------------------------------------------------------------- the form and the store
def test_the_form_is_validated_and_the_name_cleaned():
    # why: every answer is required and comes from a fixed list; the id of a profile ends in a file name
    ok = prof.clean_fields(dict(GOOD, name="  سجود   أحمد "))
    assert ok["name"] == "سجود أحمد" and ok["dominant_hand"] == "right"
    for bad in (dict(GOOD, name="   "), dict(GOOD, name="x" * 31), dict(GOOD, age_group="40"), dict(GOOD, reason=None),
                dict(GOOD, sign_level="expert"), dict(GOOD, dominant_hand="both"), "not a dict"):
        with pytest.raises(prof.ProfileError):
            prof.clean_fields(bad)
    with pytest.raises(prof.ProfileError, match="بنفس الاسم"):
        prof.clean_fields(GOOD, name_taken=lambda n: True)
    assert set(prof.AGE_GROUPS) == {"lt12", "12-17", "18-30", "31-50", "gt50"} and len(prof.REASONS) == 6 and len(prof.SIGN_LEVELS) == 3


def test_profiles_are_saved_and_the_last_player_comes_back(tmp_path):
    s = store(tmp_path)
    assert s.active() is None and s.list() == []
    a = s.create(GOOD)
    b = s.create(dict(GOOD, name="ليلى", dominant_hand="left"))
    s2 = store(tmp_path)                                               # a new run of the game
    assert [p["name"] for p in s2.list()] == ["سجود", "ليلى"] and s2.active_id() == b["id"]       # the last one enters directly
    s2.select(a["id"])
    assert store(tmp_path).active()["name"] == "سجود"
    with pytest.raises(prof.ProfileError):
        s2.create(dict(GOOD, name="ليلى"))                              # the same name twice would confuse the "who plays" screen
    assert s2.update(b["id"], dict(GOOD, name="ليلى", dominant_hand="right"))["dominant_hand"] == "right"
    with pytest.raises(prof.ProfileError):
        s2.update(b["id"], dict(GOOD, name="سجود"))
    with pytest.raises(prof.ProfileError):
        s2.select("deadbeef")


def test_delete_removes_the_profile_its_progress_and_history(tmp_path):
    s = store(tmp_path)
    a = s.create(GOOD)
    s.progress_path(a["id"]).write_text("{}", encoding="utf-8")
    s.append_history(a["id"], dict(word="0160"))
    s.delete(a["id"])
    assert s.list() == [] and s.active_id() is None
    assert not s.progress_path(a["id"]).exists() and not s.history_path(a["id"]).exists()
    assert store(tmp_path).list() == []


def test_the_first_profile_adopts_the_old_single_player_progress_once(tmp_path):
    # why: the points earned before profiles existed must not be lost; a second profile starts from zero
    (tmp_path / "progress.json").write_text(json.dumps(dict(total_points=250, best_stars={"0160": 3})), encoding="utf-8")
    s = store(tmp_path)
    a = s.create(GOOD)
    assert logic.Progress(s.progress_path(a["id"])).data["total_points"] == 250
    b = s.create(dict(GOOD, name="ليلى"))
    assert not s.progress_path(b["id"]).exists()
    s.delete(a["id"])
    s.delete(b["id"])
    c = store(tmp_path).create(dict(GOOD, name="ثالث"))                 # not adopted again after all were deleted
    assert not store(tmp_path).progress_path(c["id"]).exists()


def test_a_broken_file_and_a_bad_id_are_safe(tmp_path):
    (tmp_path / "profiles.json").write_text("{not json", encoding="utf-8")
    assert store(tmp_path).list() == []
    for bad in ("../x", "x", "GGGGGGGG", ""):
        with pytest.raises(prof.ProfileError):
            store(tmp_path).progress_path(bad)                          # an id never becomes a path outside the folder


def test_history_skips_a_half_written_line(tmp_path):
    s = store(tmp_path)
    a = s.create(GOOD)
    s.append_history(a["id"], dict(word="0160", success=True))
    with open(s.history_path(a["id"]), "a", encoding="utf-8") as f:
        f.write('{"word": "01')                                         # a crash in the middle of a write
    assert [r["word"] for r in s.read_history(a["id"])] == ["0160"]


# ----------------------------------------------------------------------------- statistics and CSV
@pytest.fixture(scope="module")
def worlds():
    return logic.build_worlds(logic.load_config())


def row(word, ok, t, mode="play", valid=True, stars=None, world="greetings"):
    return dict(t=t, mode=mode, world=world, word=word, success=ok, stars=(3 if ok else 0) if stars is None else stars, points=30 if ok else 0,
                target_prob=0.6, target_rank=1 if ok else 4, predicted=word if ok else "0161", valid=valid, saved_as="a.npz")


def test_statistics_count_only_valid_real_attempts(worlds):
    w1, w2, w3 = (worlds[0].words[i].id for i in range(3))
    rows = [row(w1, False, "2026-03-01 10:00:00"), row(w1, False, "2026-03-01 10:01:00"), row(w1, True, "2026-03-02 09:00:00"),
            row(w2, True, "2026-03-02 09:05:00", stars=2),
            row(w3, True, "2026-03-02 09:10:00", mode="practice"),                       # practice: not counted
            row(w3, False, "2026-03-02 09:11:00", valid=False)]                          # a hand left the picture: not counted
    st = stats.compute(rows, worlds, best_stars={w1: 1}, total_points=50)
    m = st["summary"]
    assert (m["attempts"], m["correct"], m["wrong"], m["accuracy"], m["practice_attempts"], m["days"]) == (4, 2, 2, 0.5, 1, 2)
    assert m["total_points"] == 50 and m["words_total"] == 151 and m["max_stars"] == 453
    by = {x["id"]: x for x in st["words"]}
    assert (by[w1]["attempts"], by[w1]["correct"], by[w1]["wrong"], by[w1]["best_stars"]) == (3, 1, 2, 3)
    assert by[w2]["best_stars"] == 2 and by[w3]["attempts"] == 0 and by[w3]["practice"] == 1
    assert st["words"][0]["id"] in (w2, w3) and by[w1]["last_t"] == "2026-03-02 09:00:00" and by[w1]["last_ok"] is True
    assert m["words_learned"] == 2 and m["stars"] == 5
    assert st["daily"] == [dict(day="2026-03-01", attempts=2, correct=0, accuracy=0.0), dict(day="2026-03-02", attempts=2, correct=2, accuracy=1.0)]


def test_hardest_words_need_two_attempts_and_a_mistake(worlds):
    ids = [worlds[0].words[i].id for i in range(4)]
    rows = [row(ids[0], False, "2026-03-01 10:00:00"),                                  # tried once: not "hard"
            row(ids[1], False, "2026-03-01 10:01:00"), row(ids[1], False, "2026-03-01 10:02:00"), row(ids[1], True, "2026-03-01 10:03:00"),
            row(ids[2], False, "2026-03-01 10:04:00"), row(ids[2], False, "2026-03-01 10:05:00"),
            row(ids[3], True, "2026-03-01 10:06:00"), row(ids[3], True, "2026-03-01 10:07:00")]      # never wrong
    hard = stats.compute(rows, worlds)["hardest"]
    assert [h["id"] for h in hard] == [ids[2], ids[1]] and hard[0]["fail_rate"] == 1.0 and hard[1]["fail_rate"] == pytest.approx(0.667, abs=1e-3)
    many = [row(worlds[1].words[i].id, False, f"2026-03-01 10:{i:02d}:00") for i in range(8) for _ in (0, 1)]
    assert len(stats.compute(many, worlds)["hardest"]) == 5                                # at most five


def test_statistics_of_a_new_player_are_empty_not_an_error(worlds):
    st = stats.compute([], worlds)
    assert st["summary"]["accuracy"] is None and st["words"] == [] and st["hardest"] == [] and st["daily"] == []


def test_the_days_shown_are_the_last_fourteen(worlds):
    rows = [row(worlds[0].words[0].id, True, f"2026-03-{d:02d} 10:00:00") for d in range(1, 21)]
    d = stats.compute(rows, worlds)["daily"]
    assert len(d) == 14 and d[0]["day"] == "2026-03-07" and d[-1]["day"] == "2026-03-20"


def test_csv_has_the_answers_but_not_the_name_and_opens_in_excel(worlds):
    p = dict(GOOD, id="abcd1234")
    text = stats.csv_text(p, [row(worlds[0].words[0].id, True, "2026-03-01 10:00:00"), row(worlds[0].words[1].id, False, "2026-03-01 10:01:00", valid=False, mode="practice")], worlds)
    assert text.startswith("﻿")                                    # BOM: Excel reads the Arabic as UTF-8
    lines = text.lstrip("﻿").splitlines()
    assert lines[0].split(",") == stats.CSV_COLUMNS and len(lines) == 3
    assert "سجود" not in text and "abcd1234" in lines[1] and "18-30" in lines[1] and "right" in lines[1]
    first = dict(zip(stats.CSV_COLUMNS, lines[1].split(",")))
    second = dict(zip(stats.CSV_COLUMNS, lines[2].split(",")))
    assert first["correct"] == "1" and first["valid"] == "1" and first["mode"] == "play" and first["word_ar"] == worlds[0].words[0].ar
    assert second["valid"] == "0" and second["mode"] == "practice"


# ----------------------------------------------------------------------------- free practice (logic.Round)
def test_practice_never_costs_a_heart_or_gives_points(worlds):
    cfg = logic.load_config()
    w = worlds[0].words[0]
    r = logic.Round(worlds[0], cfg, practice_word=w)
    fail = logic.evaluate([("0999", 0.9)], w.id, cfg)
    ok = logic.evaluate([(w.id, 0.9)], w.id, cfg)
    for res in (fail, fail, fail, ok, ok):
        assert r.submit(res) == "playing"
    assert r.hearts == cfg.hearts and r.points == 0 and r.stars == {} and r.current_word.id == w.id and r.progress == (0, 1)
    assert r.attempts == 5 and r.to_dict()["practice"] is True
    assert logic.Round(worlds[0], cfg).to_dict()["practice"] is False
    with pytest.raises(ValueError):
        r.submit(logic.evaluate([("0161", 0.9)], "0161", cfg))          # a result for another word is still refused


def test_progress_can_start_empty_without_reading_the_old_file(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(dict(total_points=99)), encoding="utf-8")
    assert logic.Progress(f).data["total_points"] == 99 and logic.Progress(f, load=False).data["total_points"] == 0


# ----------------------------------------------------------------------------- the engine: players, hand, practice, history
def engine(tmp_path, hand_cli=None, profiles=True):
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from game import server
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.phase, e.notice, e.video = logic.load_config(), threading.RLock(), "idle", None, None
    e.worlds = logic.build_worlds(e.cfg)
    e.progress = logic.Progress(tmp_path / "legacy.json")
    e.cal_flip, e.cli_flip, e.flipped, e.hand_cli = False, False, False, hand_cli
    e.round, e._recorded, e._attempt, e.last_result = None, False, None, None
    e.profiles, e.profile = (store(tmp_path) if profiles else None), None
    e._activate_profile()
    return e


def test_the_hand_of_the_profile_is_the_extra_flip_of_a_left_handed_player(tmp_path):
    # why: the camera calibration already puts a right hand on the right half of the picture (the side where the dataset signers move their hand): "right" = no extra flip,
    # "left" = one extra flip, nobody yet = right. A hand given on the command line wins for the run. (The old rule flipped the right hand again and cancelled the calibration.)
    e = engine(tmp_path)
    assert e.cli_flip is False and e.flipped is False                   # nobody yet: right
    e.create_profile(dict(GOOD, dominant_hand="right"))
    assert e.cli_flip is False and e.flipped is False
    e.create_profile(dict(GOOD, name="ليلى", dominant_hand="left"))
    assert e.cli_flip is True and e.flipped is True
    e.cal_flip = True
    e._apply_hand()
    assert e.flipped is False                                          # the camera calibration still combines (xor) with the hand
    e.update_profile(e.profile["id"], dict(GOOD, name="ليلى", dominant_hand="right"))
    assert e.cli_flip is False and e.flipped is True
    (tmp_path / "x").mkdir()
    forced = engine(tmp_path / "x", hand_cli="left")
    forced.create_profile(dict(GOOD, dominant_hand="right"))
    assert forced.cli_flip is True                                     # --dominant-hand left wins over the profile


@pytest.mark.parametrize("hand, raw_mirrored, flipped", [("right", False, True), ("right", True, False), ("left", False, False), ("left", True, True)])
def test_the_flip_of_every_combination_of_hand_and_camera(tmp_path, hand, raw_mirrored, flipped):
    # why: normal camera (the calibration says: flip) / mirror camera (no flip) x right / left hand. And the point of all of it: in every combination the signing hand of the
    # player ends on the RIGHT half of the picture the model gets (the side where the dataset signers' moving hand is: 'L' slot, 88% of the videos; position only)
    from game import calibration as cal
    e = engine(tmp_path)
    e.create_profile(dict(GOOD, dominant_hand=hand))
    e.cal_flip = cal.needs_flip(raw_mirrored)                          # what the calibration of this camera decides
    e._apply_hand()
    assert e.flipped is flipped
    # raw picture: a normal camera shows the player's RIGHT hand on the left of the picture, a mirror camera on the right (the left hand the opposite)
    x_raw = {("right", False): 0.3, ("right", True): 0.7, ("left", False): 0.7, ("left", True): 0.3}[(hand, raw_mirrored)]
    x_model = 1.0 - x_raw if e.flipped else x_raw
    assert x_model == pytest.approx(0.7)


def test_a_hand_given_on_the_command_line_wins_in_every_camera(tmp_path):
    from game import calibration as cal
    for cli, raw_mirrored, flipped in [("right", False, True), ("right", True, False), ("left", False, False), ("left", True, True)]:
        e = engine(tmp_path / f"{cli}{raw_mirrored}", hand_cli=cli)
        (tmp_path / f"{cli}{raw_mirrored}").mkdir(exist_ok=True)
        e.create_profile(dict(GOOD, dominant_hand="left" if cli == "right" else "right"))      # the profile says the opposite: the command line wins
        e.cal_flip = cal.needs_flip(raw_mirrored)
        e._apply_hand()
        assert e.flipped is flipped


def test_the_orientation_helper_stays_on_as_a_protection(tmp_path):
    # why: the automatic try of the mirrored sign (strict) is kept on top of the new rule, for the words a player signs with the other hand
    from game import variants
    cfg = logic.load_config()
    assert cfg.orientation["auto"] is True and cfg.orientation["strict"] is True
    v = variants.Variants(cfg.orientation, cfg.duration)
    assert v.orientations("0290") == ("asis", "mirror") and v.orientations("0287") == ("asis",)


def test_every_player_has_his_own_progress_and_an_open_round_is_saved_for_the_right_one(tmp_path):
    e = engine(tmp_path)
    a = e.create_profile(GOOD)
    e.select_world(e.worlds[0].id)
    w = e.round.current_word
    e.round.submit(logic.evaluate([(w.id, 0.9)], w.id, e.cfg))
    e.create_profile(dict(GOOD, name="ليلى"))                           # another player sits down: A's round is saved into A's file
    assert e.round is None and e.progress.data["total_points"] == 0
    assert logic.Progress(e.profiles.progress_path(a["id"])).data["total_points"] == 30
    e.select_profile(a["id"])
    assert e.progress.data["total_points"] == 30 and e.profile["name"] == "سجود"


def test_nothing_is_played_before_a_player_is_chosen_and_never_during_an_attempt(tmp_path):
    e = engine(tmp_path)
    with pytest.raises(RuntimeError, match="اللاعب"):
        e.select_world(e.worlds[0].id)
    with pytest.raises(RuntimeError, match="اللاعب"):
        e.start_practice(e.worlds[0].words[0].id)
    a = e.create_profile(GOOD)
    e.phase = "recording"
    for call in (lambda: e.create_profile(dict(GOOD, name="x")), lambda: e.select_profile(a["id"]), lambda: e.delete_profile(a["id"])):
        with pytest.raises(RuntimeError):
            call()
    e.phase = "idle"
    e.delete_profile(a["id"])
    assert e.profile is None and e.profiles.list() == []


def test_without_profiles_the_engine_is_the_old_single_player(tmp_path):
    e = engine(tmp_path, profiles=False)
    e.select_world(e.worlds[0].id)                                      # no profile needed
    assert e.round is not None
    with pytest.raises(RuntimeError):
        e.create_profile(GOOD)


def test_practice_does_not_touch_the_progress_and_any_word_can_be_practised(tmp_path):
    e = engine(tmp_path)
    a = e.create_profile(GOOD)
    last_world, w = e.worlds[-1], e.worlds[-1].words[0]                  # a world that is still locked
    e.start_practice(w.id)
    assert e.round.practice and e.round.current_word.id == w.id and e.round.world.id == last_world.id
    e.round.submit(logic.evaluate([("0999", 0.9)], w.id, e.cfg))
    e.round.submit(logic.evaluate([(w.id, 0.9)], w.id, e.cfg))
    e.restart()                                                         # "try again" stays on the same word, still practice
    assert e.round.practice and e.round.current_word.id == w.id and e.round.attempts == 0
    e.abandon()
    assert e.progress.data["total_points"] == 0 and e.progress.data["rounds_played"] == 0 and e.progress.data["best_stars"] == {}
    assert not e.profiles.progress_path(a["id"]).exists()
    with pytest.raises(ValueError):
        e.start_practice("9999")


def test_every_attempt_goes_into_the_history_of_its_player(tmp_path):
    e = engine(tmp_path)
    a = e.create_profile(GOOD)
    e.select_world(e.worlds[0].id)
    w = e.round.current_word
    res = logic.evaluate([(w.id, 0.9)], w.id, e.cfg)
    e.round.submit(res)
    rd = dict(success=True, stars=3, points=30, target_prob=0.9, target_rank=1, predicted=dict(id=w.id), saved_as="x.npz")
    e._log_attempt(w, rd)
    e.start_practice(w.id)
    e._log_attempt(w, dict(rd, points=0, success=False, stars=0, invalid=True))
    rows = e.profiles.read_history(a["id"])
    assert [(r["mode"], r["word"], r["success"], r["valid"], r["points"]) for r in rows] == [("play", w.id, True, True, 30), ("practice", w.id, False, False, 0)]
    assert rows[0]["world"] == e.worlds[0].id and rows[0]["saved_as"] == "x.npz"
    st = e.profile_stats(a["id"])
    assert st["summary"]["attempts"] == 1 and st["summary"]["practice_attempts"] == 1
    assert "سجود" not in e.profile_csv(a["id"]) and a["id"] in e.profile_csv(a["id"])


def test_the_recording_of_an_attempt_carries_the_profile_but_not_the_name(tmp_path):
    e = engine(tmp_path)
    e.create_profile(GOOD)
    tag = e._profile_tag()
    assert tag["id"] == e.profile["id"] and tag["dominant_hand"] == "right" and "name" not in tag
    assert e._profile_tag(public=True)["name"] == "سجود"
    (tmp_path / "none").mkdir()
    assert engine(tmp_path / "none", profiles=False)._profile_tag() is None


# ----------------------------------------------------------------------------- HTTP
def test_http_profile_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from game import server
    e = engine(tmp_path)
    e.start, e.stop = (lambda: None), (lambda: None)
    with TestClient(server.create_app(e)) as c:
        d = c.get("/api/profiles").json()
        assert d["enabled"] and d["profiles"] == [] and d["active_id"] is None
        assert [o["key"] for o in d["options"]["age_group"]] == ["lt12", "12-17", "18-30", "31-50", "gt50"]
        bad = c.post("/api/profiles", json=dict(GOOD, name=""))
        assert bad.status_code == 400 and "الاسم" in bad.json()["detail"]
        assert c.post("/api/profiles", content=b"{oops", headers={"Content-Type": "application/json"}).status_code == 400
        a = c.post("/api/profiles", json=GOOD).json()
        b = c.post("/api/profiles", json=dict(GOOD, name="ليلى", dominant_hand="left")).json()
        assert c.get("/api/profiles").json()["active_id"] == b["id"]
        assert c.post(f"/api/profiles/{a['id']}/select").json() == dict(ok=True) and e.profile["id"] == a["id"]
        assert c.put(f"/api/profiles/{a['id']}", json=dict(GOOD, name="سجود2")).json()["name"] == "سجود2"
        assert c.put("/api/profiles/deadbeef", json=GOOD).status_code == 400
        s = c.get(f"/api/profiles/{a['id']}/stats").json()
        assert s["summary"]["attempts"] == 0 and s["words"] == []
        csv = c.get(f"/api/profiles/{a['id']}/export.csv")
        assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv") and csv.content.startswith("﻿".encode("utf-8"))
        assert "attachment" in csv.headers["content-disposition"]
        ex = c.post(f"/api/profiles/{a['id']}/export").json()
        assert ex["rows"] == 0 and (tmp_path / "exports").exists() and ex["path"].endswith(".csv")
        e.phase = "countdown"
        assert c.post(f"/api/profiles/{b['id']}/select").status_code == 409
        assert c.delete(f"/api/profiles/{b['id']}").status_code == 409
        e.phase = "idle"
        assert c.delete(f"/api/profiles/{b['id']}").json() == dict(ok=True)
        assert [p["id"] for p in c.get("/api/profiles").json()["profiles"]] == [a["id"]]
        assert c.get("/api/profiles/zzzzzzzz/stats").status_code == 400


# ----------------------------------------------------------------------------- privacy
def test_the_players_data_is_not_tracked_by_git():
    # why: the repository is public; profiles.json, the history, the progress and the exports hold personal answers
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    lines = {ln.strip() for ln in (root / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert "game_data/" in lines and "game_attempts/" in lines
    assert prof.DEFAULT_PROFILES.parent == root / "game_data"           # the default place of profiles.json is inside the ignored folder
    import subprocess
    try:
        out = subprocess.run(["git", "check-ignore", "game_data/profiles.json", "game_data/history_abcd1234.jsonl", "game_data/progress_abcd1234.json",
                              "game_data/exports/x.csv"], cwd=root, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return                                                          # no git here: the .gitignore lines above are the check
    assert out.stdout.split() == ["game_data/profiles.json", "game_data/history_abcd1234.jsonl", "game_data/progress_abcd1234.json", "game_data/exports/x.csv"]


# ----------------------------------------------------------------------------- the "last attempt" mark and the words of a world
def test_a_word_with_only_right_attempts_has_a_right_last_attempt(worlds):
    # why: the progress table once showed a cross for words whose attempts were all right (a wrong placeholder in the screenshot, but the rule is checked here)
    ids = [worlds[2].words[i].id for i in range(3)]
    rows = [row(ids[0], True, "2026-12-03 10:00:00"), row(ids[0], True, "2026-12-03 10:01:00"), row(ids[0], True, "2026-12-04 09:00:00"),
            row(ids[1], True, "2026-12-03 10:02:00"), row(ids[1], False, "2026-12-03 10:03:00"),
            row(ids[2], False, "2026-12-03 10:04:00"), row(ids[2], True, "2026-12-03 10:05:00"), row(ids[2], False, "2026-12-03 10:06:00", mode="practice")]
    by = {x["id"]: x for x in stats.compute(rows, worlds)["words"]}
    assert (by[ids[0]]["wrong"], by[ids[0]]["last_ok"], by[ids[0]]["last_t"]) == (0, True, "2026-12-04 09:00:00")
    assert by[ids[1]]["last_ok"] is False and by[ids[1]]["last_t"] == "2026-12-03 10:03:00"
    assert by[ids[2]]["last_ok"] is True                                  # the practice attempt after it does not count


def test_every_world_lists_only_its_own_words():
    # why: the learning tab of a world must show the words of that world (ranges of game_config.json), each word in one world only
    cfg = logic.load_config()
    worlds = logic.build_worlds(cfg)
    seen = set()
    for wd, conf in zip(worlds, cfg.worlds):
        assert wd.id == conf["id"] and sorted(wd.word_ids()) == sorted(logic._ids_in(conf["ranges"]))
        assert not seen & set(wd.word_ids())
        seen |= set(wd.word_ids())
    assert len(seen) == 151
