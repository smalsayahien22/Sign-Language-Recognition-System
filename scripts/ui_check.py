"""Runtime check of the game page (src/game/web/app.js) in headless Microsoft Edge, with mocked WebSocket / fetch (no server, no camera).
Also writes screenshots of the four screens (with a synthetic camera picture, no real faces).

  python scripts/ui_check.py                 # DOM checks
  python scripts/ui_check.py --screenshots   # + PNGs into docs/design/screenshots/
"""
import base64
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "game" / "web"
SHOTS = ROOT / "docs" / "design" / "screenshots"
EDGES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

sys.path.insert(0, str(ROOT / "src"))
from game import logic, sentences as sent, stats as gstats  # noqa: E402

REAL = logic.build_worlds(logic.load_config())          # the real worlds of game_config.json: the screenshots show real words, sizes and names
SW = sent.build_world(logic.load_config(), {w.id: w for wd in REAL for w in wd.words})        # the sentences world (the 15 sentences of game_config.json)
S3 = next(x for x in SW.words if len(x.word_ids) == 3)                                         # the sentence of the mock play screens (3 words)
SENT_STARS = [3, 2, 3]                                                                          # the first three sentences are done in the mock
VERBS = REAL[3]                                         # the world of the play screens: daily verbs (4th world, 14 words)
DONE_VERBS = 7                                          # words of that world that are done in the mock (half)
PLAY, PRAC = VERBS.words[DONE_VERBS], VERBS.words[2]    # its current word; the word of the practice screens
NUM = REAL.index(VERBS) + 1                             # the number of the world (4)
NW = len(VERBS.words)


def mock_stars(i, j):
    return [3, 3, 2, 3][j % 4] if i == 0 else [3, 3, 2, 3, 1][j % 5] if i < 3 else ([3, 2, 3, 1] * 5)[j] if i == 3 and j < DONE_VERBS else 0


STARS_TOTAL = sum(mock_stars(i, j) for i, wd in enumerate(REAL) for j in range(len(wd.words))) + sum(SENT_STARS)
ALLSTARS = {x.id: 3 - (k % 3) for k, x in enumerate(VERBS.words)}          # the result screen of a finished verbs world: 10/10 words right but not always 3 stars
WON_SCORE = int(100 * sum(ALLSTARS.values()) / (3 * len(VERBS.words)) + 0.5)


def ar_count(n, kind):
    """The Arabic counting rule of the page (app.js count()), as the reference of the check."""
    one, two, many = {"word": ("كلمة", "كلمتان", "كلمات"), "attempt": ("محاولة", "محاولتان", "محاولات"), "point": ("نقطة", "نقطتان", "نقاط"), "star": ("نجمة", "نجمتان", "نجوم"),
                      "heart": ("قلب", "قلبان", "قلوب"), "second": ("ثانية", "ثانيتان", "ثوانٍ"), "day": ("يوم", "يومان", "أيام")}[kind]
    return one if n == 1 else two if n == 2 else f"{n} {many}" if 0 <= n <= 10 else f"{n} {one}"


def synthetic_frame(w, h, skeleton_only=False):
    """A stand-in picture: a stick figure, so no real face is ever in the screenshots."""
    im = Image.new("RGB", (w, h), (18, 10, 51) if not skeleton_only else (22, 22, 45))
    d = ImageDraw.Draw(im)
    s, cx = h * 0.24, w * 0.5
    c1, c2 = ((124, 242, 208), (255, 201, 60))                   # cyan body / yellow hand (the skeleton colours)
    y = h * 0.55
    d.line([(cx - .5 * s, y), (cx + .5 * s, y)], fill=c1, width=5)
    d.line([(cx - .5 * s, y), (cx - .7 * s, y + 1.2 * s)], fill=c1, width=5)
    d.line([(cx + .5 * s, y), (cx + .8 * s, y - .5 * s), (cx + .35 * s, y - .8 * s)], fill=c1, width=5)
    d.ellipse([cx - .3 * s, y - 1.5 * s, cx + .3 * s, y - .8 * s], outline=c1, width=4)
    for dx, dy in [(0, 0), (-.05, -.1), (-.12, -.16), (.03, -.14), (.1, -.1)]:
        d.ellipse([cx + .35 * s + dx * s - 5, y - .8 * s + dy * s - 5, cx + .35 * s + dx * s + 5, y - .8 * s + dy * s + 5], fill=c2)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def synthetic_video(n=14, W=960, H=540):
    """A cartoon 'video' of a signer (no real person, no real face): green backdrop, a blurred head, a moving arm and hand; plus the hands inset frames."""
    import cv2
    import numpy as np
    frames, zooms = [], []
    for i in range(n):
        t = i / (n - 1)
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (120 + 25 * np.linspace(0, 1, W)[None, :, None]).astype(np.uint8) * np.array([0.6, 1.0, 0.5], np.float32)
        cv2.rectangle(img, (560, 300), (780, 540), (200, 160, 130), -1)                        # body (shirt)
        cv2.circle(img, (670, 230), 55, (150, 175, 215), -1)                                    # head ...
        x0, y0, x1, y1 = 600, 170, 740, 290
        img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 18)                      # ... blurred like the real reference
        hand = (int(560 - 120 * t), int(360 - 70 * np.sin(np.pi * t)))
        cv2.line(img, (585, 330), hand, (150, 175, 215), 26, cv2.LINE_AA)                        # the moving arm
        cv2.circle(img, hand, 26, (140, 165, 205), -1, cv2.LINE_AA)
        for k in range(4):
            cv2.line(img, (hand[0] - 14 + 9 * k, hand[1] - 18), (hand[0] - 20 + 12 * k, hand[1] - 52), (140, 165, 205), 9, cv2.LINE_AA)
        frames.append(img)
        cw, ch = 280, 210
        cx0, cy0 = int(np.clip(hand[0] - cw // 2, 0, W - cw)), int(np.clip(hand[1] - ch // 2 - 20, 0, H - ch))
        zooms.append(cv2.resize(img[cy0:cy0 + ch, cx0:cx0 + cw], (400, 300), interpolation=cv2.INTER_CUBIC))
    enc = lambda a: "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()
    return [enc(f) for f in frames], [enc(z) for z in zooms]


def rich_refs():
    """The reference as the page gets it: the skeleton drawn by the REAL renderer from the keypoints of a dataset clip (numbers only, no face),
    and a cartoon video. For the screenshots."""
    sys.path.insert(0, str(ROOT / "src"))
    import prepare_data as pp
    from game import reference
    clips = json.loads((ROOT / "src" / "game" / "reference_clips.json").read_text(encoding="utf-8"))
    f = pp.feat_path(clips["0288"])
    smp = pp.preprocess_sample(f)
    skel = reference.draw_skeleton_frames(smp, mirror=False)[::2]
    skz = reference.draw_skeleton_frames(smp, mirror=False, zoom=True)[::2]
    b64 = lambda L: ["data:image/jpeg;base64," + base64.b64encode(x).decode() for x in L]            # the page gets URLs; here data URLs
    vf, vz = synthetic_video()
    return dict(skeleton=dict(mode="skeleton", fps=15, fallback=False, video_available=True, skeleton_available=True, frames=b64(skel), zoom_frames=b64(skz)),
                video=dict(mode="video", fps=15, fallback=False, video_available=True, skeleton_available=True, frames=vf, zoom_frames=vz))


def mocks(rich=False):
    cam, ref = synthetic_frame(1280, 720), synthetic_frame(480, 360, True)
    refs = rich_refs() if rich else None
    worlds = [dict(id=wd.id, number=i + 1, name_ar=wd.name_ar, name_en=wd.name_en, unlocked=i < 4, completion=1.0 if i < 3 else round(DONE_VERBS / len(wd.words), 3) if i == 3 else 0.0,
                   words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=x.challenge, acc=round(x.mean_acc, 3), best_stars=mock_stars(i, j)) for j, x in enumerate(wd.words)]) for i, wd in enumerate(REAL)]
    worlds.append(dict(id=SW.id, number=len(worlds) + 1, kind="sentences", name_ar=SW.name_ar, name_en=SW.name_en, unlocked=True, mode="continuous",
                       completion=round(len(SENT_STARS) / len(SW.words), 3),
                       words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=False, acc=round(x.mean_acc, 3), parts=[dict(p) for p in x.parts],
                                   best_stars=SENT_STARS[j] if j < len(SENT_STARS) else 0) for j, x in enumerate(SW.words)]))
    refs_js = ("(u.includes('mode=video') ? window.__refs.video : window.__refs.skeleton)" if rich else
               "{{ mode: 'skeleton', fps: 30, fallback: false, video_available: true, skeleton_available: true, frames: ['{0}', '{0}', '{0}'], zoom_frames: ['{0}', '{0}', '{0}'] }}".format("data:image/jpeg;base64," + ref).replace("{{", "{").replace("}}", "}"))
    return f"""<script>
class FakeWS {{ constructor() {{ this.readyState = 1; setTimeout(() => this.onopen && this.onopen(), 0); }} send(m) {{ (window.__sent = window.__sent || []).push(m); }} }}
window.WebSocket = FakeWS;
window.__cam = "{cam}";
window.__refs = {json.dumps(refs) if rich else "null"};
window.fetch = async (u) => ({{ json: async () => (u.includes('/api/config') ? {{ silhouette: {{ cx: .5, cy: .55, shoulder_width_h: .24, nose_dx_sw: 0, nose_dy_sw: -.45 }} }}
  : u.includes('/api/worlds') ? {json.dumps(worlds, ensure_ascii=False)}
  : u.includes('/meta') ? {refs_js}
  : {{}}) }});
</script>""" + profile_mock()


def fake_rows():
    """Attempts of a player over eight days in December (play mode), in the order they happened: the page gets them through the REAL stats.compute."""
    outcomes = [[1, 1, 1], [0, 1], [0, 1, 0, 1, 0], [1, 1, 1, 1], [1], [0, 1, 1, 0, 1, 1], [0, 0], [1, 1, 0, 1], [1, 0], [0, 1, 1]]        # per word, oldest first
    seq = [(k, o) for k, outs in enumerate(outcomes) for o in outs]                       # word after word
    rows, t = [], 0
    days = [3, 4, 5, 7, 8, 10, 11, 12]
    for n, (k, o) in enumerate(seq):
        day = days[min(len(days) - 1, n * len(days) // len(seq))]
        t += 1
        rows.append(dict(t=f"2026-12-{day:02d} {9 + t // 60:02d}:{t % 60:02d}:00", mode="play", world=VERBS.id, word=VERBS.words[k].id, success=bool(o), stars=2 if o else 0,
                         points=20 if o else 0, target_prob=0.6, target_rank=1 if o else 4, predicted="", valid=True, saved_as=None))
    rows += [dict(t="2026-12-12 12:00:00", mode="practice", world=VERBS.id, word=VERBS.words[0].id, success=True, stars=3, points=0, valid=True)] * 7
    # sentences (played on the 11th and 12th): the words inside, which word breaks the sentences
    for k, (day, ok_list) in enumerate([(11, [1, 1, 1]), (11, [1, 0, 1]), (12, [1, 1, 0]), (12, [0, 0, 1]), (12, [1, 1, 1])]):
        it = SW.words[k % len(SW.words)]
        ids = list(it.word_ids)[:len(ok_list)] if len(it.word_ids) >= len(ok_list) else list(it.word_ids)
        ids += [ids[-1]] * (len(ok_list) - len(ids))
        ok_n = sum(ok_list)
        rows.append(dict(t=f"2026-12-{day:02d} 13:{k:02d}:00", mode="play", world="sentences", word=it.id, kind="sentence", success=ok_n * 2 >= len(ok_list), stars=3 if ok_n == len(ok_list) else 2 if ok_n * 2 >= len(ok_list) else 0,
                         points=0, valid=True, saved_as=None, words_total=len(ok_list), words_correct=ok_n, segments=len(ok_list), all_ok=ok_n == len(ok_list),
                         per_word=[dict(id=w, ok=bool(o), stars=3 if o else 0, pred="") for w, o in zip(ids, ok_list)]))
    return rows


def fake_stats(empty=False):
    if empty:
        return gstats.compute([], REAL, {}, 0, sentences=SW)
    return gstats.compute(fake_rows(), REAL, {**{w.id: 2 for w in VERBS.words[:10]}, **{SW.words[j].id: st for j, st in enumerate(SENT_STARS)}}, 320, sentences=SW)


def profile_mock():
    """A tiny fake of the /api/profiles* endpoints (a list of players that the page changes), so the registration, who-plays, edit/delete, learning and progress screens run."""
    sys.path.insert(0, str(ROOT / "src"))
    from game import profiles as prof
    opts = {k: [dict(key=a, label=b) for a, b in o.items()] for k, o in prof.OPTIONS.items()}
    return """<script>
(() => {
  const old = window.fetch, J = (x, ok = true) => ({ ok, json: async () => x });
  window.__calls = [];
  window.__P = [{ id: 'p1', name: 'سجود', age_group: '18-30', reason: 'learn', sign_level: 'beginner', dominant_hand: 'right' },
                { id: 'p2', name: 'ليلى', age_group: '12-17', reason: 'family', sign_level: 'some', dominant_hand: 'left' }];
  window.__active = 'p1'; window.__emptyStats = false;
  const OPT = %s, STATS = %s, EMPTY = %s;
  window.fetch = async (u, o) => {
    if (!u.startsWith('/api/profiles')) { const r = await old(u, o); return { ok: true, json: r.json }; }
    const m = (o && o.method) || 'GET', body = o && o.body ? JSON.parse(o.body) : null;
    window.__calls.push([m, u, body]);
    const id = (u.split('/')[3] || '').split('?')[0], tail = u.split('/')[4];
    if (u === '/api/profiles' && m === 'GET') return J({ enabled: true, active_id: window.__active, profiles: window.__P, options: OPT, labels: {}, name_max: 30 });
    if (u === '/api/profiles' && m === 'POST') {
      if (!body.name.trim()) return J({ detail: 'اكتب الاسم' }, false);
      const p = { id: 'n' + window.__P.length, ...body }; window.__P.push(p); window.__active = p.id; return J(p);
    }
    if (tail === 'select') { window.__active = id; return J({ ok: true }); }
    if (tail === 'stats') return J(window.__emptyStats ? EMPTY : STATS);
    if (tail === 'export') return J({ path: 'C:\\game_data\\exports\\ishartee_p1.csv', rows: 57 });
    if (m === 'PUT') { Object.assign(window.__P.find((p) => p.id === id), body); return J({}); }
    if (m === 'DELETE') { window.__P = window.__P.filter((p) => p.id !== id); if (window.__active === id) window.__active = null; return J({ ok: true }); }
    return J({}, false);
  };
})();
</script>""" % (json.dumps(opts, ensure_ascii=False), json.dumps(fake_stats(), ensure_ascii=False), json.dumps(fake_stats(empty=True), ensure_ascii=False))


# runs after app.js: feeds states to render() / showResult()
COMMON = """
const rnd = (o) => ({ world: '__WORLD_ID__', status: 'playing', hearts: 5, max_hearts: 7, points: 120, progress: [__DONE__, __N__], attempts: 24, stars: {},
  word: { id: '__PLAY_ID__', ar: '__PLAY_AR__', en: '__PLAY_EN__', challenge: false }, ...o });
const base = (o) => ({ phase: 'idle', time_left: 0, attempt_seconds: 5, countdown_seconds: 3, notice: null, total_points: 320, camera_fps: 29.5, camera: '1280x720', error: null,
  ready: { ok: true, message: 'تمام، ابقَ هيك' }, round: rnd({}), profiles_enabled: true, profile: { id: 'p1', name: 'سجود', age_group: '18-30', dominant_hand: 'right' }, preview: 'mirror', ref_flip: false, camera_name: 'UGREEN Camera', camera_reason: 'external',
  camera_list: [{ name: 'USB2.0 HD UVC WebCam', builtin: true, active: false }, { name: 'UGREEN Camera', builtin: false, active: true }],
  calibration: { show: false, active: false, stage: 'waiting', progress: 0, message: '' }, camera_profile: { known: true, calibrated: true, raw_mirrored: false, input_flipped: true }, ...o });
const sample = { success: true, stars: 3, points: 30, challenge: false, top3: [{ ar: 'يسمع', prob: .74 }, { ar: 'يشم', prob: .1 }], nearest_wrong: { ar: 'يشم' }, sign_found: true, saved_as: 'x.npz',
  diagnostics: { hands_out_pct: 3.2, segment_frames: 33, frames_recorded: 150, fps: 28.5, camera_fps: 30.1, hand_detection_left: 87.9, hand_detection_right: 72.7,
                 shoulders_stayed_visible: true, shoulders_visible_pct: 100, sign_found: true, raise_level: 0.7,
                 orientation_auto: true, orientation: 'mirror', p_as_played: 0.02, p_mirrored: 0.74, duration_normalize: true, warped_to: 35,
                 raw_camera: 'normal', input_flipped: true, camera_name: 'UGREEN Camera', camera_size: '1280x720' }, round: rnd({}) };
const prac = (o = {}) => base({ round: rnd({ practice: true, hearts: 7, points: 0, progress: [0, 1], stars: {}, word: { id: '__PRAC_ID__', ar: '__PRAC_AR__', en: '__PRAC_EN__', challenge: false } }), ...o });
const sround = (o = {}) => ({ world: 'sentences', kind: 'sentences', record: false, practice: false, status: 'playing', hearts: 6, max_hearts: 7, points: 60, progress: [3, 15], attempts: 5, stars: {},
  word: { id: '__S_ID__', ar: '__S_TEXT__', en: '__S_EN__', challenge: false }, sentence: { id: '__S_ID__', text: '__S_TEXT__', words: __S_PARTS__ }, ...o });
const sbase = (o = {}) => base({ round: sround({}), attempt_seconds: 15, sentence_live: null, sentence_mode: 'continuous', ...o });
const live = (o = {}) => ({ mode: 'continuous', n: 3, found: 0, current: 1, recording: false, gap: false, gap_left: 0, stage: 'recording', can_finish: true, ...o });
const sdet = (oks, o = {}) => { const W = __S_PARTS__; return { n: 3, n_ok: oks.filter(Boolean).length, need: 2, passed: oks.filter(Boolean).length >= 2, all_ok: oks.every(Boolean), bonus: oks.every(Boolean) ? 30 : 0, n_segments: 3, mode: 'continuous', signs: [],
  words: W.map((w, i) => ({ id: w.id, ar: w.ar, en: w.en, ok: oks[i], stars: oks[i] ? 3 : 0, points: oks[i] ? 30 : 0, found: true, prob: oks[i] ? .9 : .02, rank: oks[i] ? 1 : 0,
    predicted: oks[i] ? { id: w.id, ar: w.ar } : { id: '0160', ar: 'يأكل' }, segment: [i * 40, i * 40 + 30], top3: [] })), ...o }; };
const sres = (oks, o = {}) => ({ success: oks.filter(Boolean).length >= 2, stars: oks.every(Boolean) ? 3 : 2, points: oks.every(Boolean) ? 120 : 60, practice: false, record: false, challenge: false, target: { id: '__S_ID__', ar: '__S_TEXT__', en: '__S_EN__' },
  predicted: null, top3: [], nearest_wrong: null, sign_found: true, saved_as: 'x.npz', sentence: sdet(oks), diagnostics: sample.diagnostics, round: sround({}), ...o });
const fstate = (f = {}, o = {}) => base({ round: null, free: { words: [], pending: null, active: false, stage: 'off', time_left: 0, recording: false, text: '', signs: 0, min_conf: .5, ...f }, ...o });
const fw = (id, ar, prob, alts, manual = false) => ({ id, ar, en: ar, prob, manual, alts: alts.map(([i, a, p]) => ({ id: i, ar: a, en: a, prob: p })) });
const FREE_W = [fw('0195', 'أب', .93, [['0195', 'أب', .93], ['0196', 'أم', .04], ['0198', 'أخ', .02]]), fw('0169', 'يفتح', .71, [['0169', 'يفتح', .71], ['0170', 'يقفل', .2], ['0171', 'يبني', .05]])];
const FREE_PEND = { prob: .38, alts: [{ id: '0302', ar: 'باب', en: 'باب', prob: .38 }, { id: '0303', ar: 'شباك', en: 'شباك', prob: .31 }, { id: '0304', ar: 'غرفة', en: 'غرفة', prob: .12 }] };
const tick = (s) => { $('cam').src = 'data:image/jpeg;base64,' + window.__cam; render(s); };
"""

TESTS = COMMON + """
setTimeout(() => {
  const out = {};
  tick(base({ round: null }));
  out.home = { homeVisible: !$('screen-home').hidden, points: $('home-points').parentElement.textContent.trim(), stars: $('home-stars').parentElement.textContent.trim() };
  $('go-levels').click();
  setTimeout(() => {
    out.levels = { visible: !$('screen-levels').hidden, chips: $('world-chips').children.length, nodes: document.querySelectorAll('.node').length,
      done: document.querySelectorAll('.node.done').length, cur: document.querySelectorAll('.node.cur').length, flames: document.querySelectorAll('.flame-s').length,
      banner: $('world-banner').textContent.replace(/\\s+/g, ' '),
      flameTitle: (document.querySelector('.flame-s title') || {}).textContent, levelsBottom: Math.round($('screen-levels').getBoundingClientRect().bottom), dockTop: Math.round(document.querySelector('.dock').getBoundingClientRect().top) };
    const lineD = () => ($('path').querySelector('.path-line') || { getAttribute: () => '' }).getAttribute('d') || '';
    const mapInfo = () => { const P = $('path'), cur = P.querySelector('.node.cur'), pr = P.getBoundingClientRect(), cr = cur ? cur.querySelector('.circ').getBoundingClientRect() : null;
      return { nodes: P.querySelectorAll('.node').length, rows: P.querySelectorAll('.prow').length, curves: (lineD().match(/C/g) || []).length, lines: (lineD().match(/L/g) || []).length,
               overflowY: getComputedStyle(P).overflowY, scrollable: P.scrollHeight > P.clientHeight + 5, scrollTop: Math.round(P.scrollTop), curVisible: !!cr && cr.top >= pr.top && cr.bottom <= pr.bottom,
               svgBox: P.querySelector('.path-svg').getBoundingClientRect().height > 100, banner: $('world-banner').textContent.replace(/\s+/g, ' ') }; };
    drawPathLine(); focusCurrentNode();
    out.mapBig = mapInfo();                                                                                // the verbs world: 32 words
    document.querySelectorAll('.wchip')[0].click(); drawPathLine(); focusCurrentNode();                    // greetings: the smallest world (10 words)
    out.mapSmall = mapInfo();
    document.querySelectorAll('.wchip')[3].click(); drawPathLine(); focusCurrentNode();
    tick(base({}));
    out.green = { play: !$('screen-play').hidden, startDisabled: $('start').disabled, boxOk: $('cam-box').classList.contains('ok'), msg: $('pos-msg').textContent,
      silhouette: $('silhouette').innerHTML.length > 50, hearts: $('hearts').querySelectorAll('svg').length, word: $('word').textContent, segs: $('segments').children.length, label: $('start').textContent };
    tick(base({ ready: { ok: false, message: 'قرّب شوي' } }));
    out.red = { startDisabled: $('start').disabled, boxBad: $('cam-box').classList.contains('bad'), msg: $('pos-msg').textContent };
    tick(base({ phase: 'countdown', time_left: 2.3 }));
    out.countdown = { overlayHidden: $('overlay').hidden, text: $('overlay').textContent, startDisabled: $('start').disabled };
    tick(base({ phase: 'recording', time_left: 3.0 }));
    out.recording = { recHidden: $('rec').hidden, left: $('rec-left').textContent, barHidden: $('bar').hidden, fill: $('bar-fill').style.width, overlay: $('overlay').textContent };
    const hit = (a, b) => { const x = a.getBoundingClientRect(), y = b.getBoundingClientRect(); return !(x.right <= y.left || y.right <= x.left || x.bottom <= y.top || y.bottom <= x.top); };
    out.recLayout = { boxClass: $('cam-box').className, boxPos: getComputedStyle($('cam-box')).position, boxWidth: Math.round($('cam-box').getBoundingClientRect().width), colWidth: Math.round($('cam-box').parentElement.getBoundingClientRect().width),
                      coversWord: hit($('word'), $('cam-box')), coversStart: hit($('start'), $('cam-box')), recLabel: getComputedStyle($('rec')).position };
    tick(base({ phase: 'idle' }));
    out.posMsg = { insideFrame: $('cam-box').contains($('pos-msg')), nextIsFrame: $('pos-msg').nextElementSibling.id === 'cam-box', coversFrame: hit($('pos-msg'), $('cam-box')), text: $('pos-msg').textContent, cls: $('pos-msg').className };
    tick(base({ phase: 'recording', time_left: 3.0 }));
    out.dock = { pos: getComputedStyle(document.querySelector('.dock')).position, mute: getComputedStyle($('mute')).position, gear: getComputedStyle($('gear')).position, padBottom: getComputedStyle(document.body).paddingBottom,
                 coversStart: hit($('start'), document.querySelector('.dock')) };
    tick(base({ phase: 'recording', time_left: 3.0, hand_out: true }));
    out.handout = { msg: $('pos-msg').textContent, boxClass: $('cam-box').classList.contains('handout') };
    tick(base({ phase: 'evaluating' }));
    out.evaluating = { judge: !$('judge').hidden, recHidden: $('rec').hidden };
    tick(base({ phase: 'result' })); showResult(sample); tick(base({ phase: 'result' }));
    out.correct = { banner: $('banner').textContent.replace(/\\s+/g, ' '), cls: $('banner').className, confetti: $('confetti').children.length, label: $('start').textContent,
      panelHidden: $('diag-panel').hidden, diagLineHidden: $('diag').hidden, diagRows: $('diag-table').rows.length, diagText: $('diag-table').textContent };
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'D', shiftKey: true }));
    out.dev = { panelHidden: $('diag-panel').hidden, diagLineHidden: $('diag').hidden };
    showResult({ ...sample, success: false, stars: 0, points: 0 });
    out.wrong = { banner: $('banner').textContent.replace(/\\s+/g, ' '), cls: $('banner').className };
    showResult({ invalid: true, message: 'يدك طلعت برا الصورة', success: false, stars: 0, points: 0, top3: [], diagnostics: sample.diagnostics });
    out.invalid = { banner: $('banner').textContent.replace(/\\s+/g, ' '), cls: $('banner').className };
    tick(base({ notice: 'انلغت المحاولة: قرّب شوي' }));
    out.notice = { hidden: $('notice').hidden, text: $('notice').textContent };
    tick(base({ preview: 'normal', camera_profile: { known: true, calibrated: true, raw_mirrored: true, input_flipped: false } }));
    out.settings = { toggleGone: !document.getElementById('preview-toggle'), pvNormalOn: $('pv-normal').classList.contains('on'), pvMirrorOn: $('pv-mirror').classList.contains('on'), status: $('cal-status').textContent };
    out.layout = { headings: [...document.querySelectorAll('#settings .set-sec > h3, #settings .set-sec > summary > h3')].map((h) => h.textContent), advOpen: document.querySelector('.set-adv').open,
      advHas: ['sm-word', 'sm-cont', 'recal', 'rec-mode'].every((i) => !!$(i).closest('.set-adv')), notes: [...document.querySelectorAll('#settings .set-note')].map((n) => n.textContent.trim().length),
      rules: [...document.querySelectorAll('.sent-rule')].map((n) => n.textContent.trim().length), home: document.querySelector('.home-text p').textContent.trim().length };
    out.cams = { items: document.querySelectorAll('.cam-item').length, active: [...document.querySelectorAll('.cam-item.on')].map((b) => b.textContent), badges: [...document.querySelectorAll('.cam-item .badge')].map((b) => b.textContent),
                 note: $('cam-note').textContent, calibName: $('calib-camname').textContent };
    document.querySelectorAll('.cam-item')[0].click(); document.querySelectorAll('.cam-item')[1].click(); $('cam-refresh').click();
    $('pv-normal').click(); $('pv-mirror').click(); $('recal').click();
    tick(base({ calibration: { show: true, active: true, stage: 'holding', progress: 0.5, message: 'ممتاز، خلّيها فوق…' } }));
    out.calib = { visible: !$('calib').hidden, fill: $('calib-fill').style.width, msg: $('calib-msg').textContent, skipShown: !$('calib-skip').hidden, okShown: !$('calib-ok').hidden };
    $('calib-skip').click();
    tick(base({ calibration: { show: true, active: false, stage: 'done', progress: 1, message: 'الكاميرا الخام: طبيعية ← رح نعكسها قبل المودل' } }));
    out.calibDone = { visible: !$('calib').hidden, okShown: !$('calib-ok').hidden, skipShown: !$('calib-skip').hidden };
    tick(base({ calibration: { show: false, active: false, stage: 'done', progress: 1, message: '' } }));
    out.calibClosed = $('calib').hidden;
    out.sent = (window.__sent || []).map((m) => JSON.parse(m)).filter((m) => m.cmd !== 'state');
    out.diagRaw = $('diag-table').textContent.includes('الكاميرا الخام');
    tick(base({ round: rnd({ status: 'won', progress: [__N__, __N__], attempts: 41, word: null, stars: __ALLSTARS__ }) }));
    setTimeout(() => {
      drawResult(rnd({ status: 'lost', progress: [4, __N__], word: null, hearts: 0, stars: {} }));
      out.lost = $('res-world').textContent.replace(/\s+/g, ' ');
      drawResult(rnd({ status: 'won', progress: [__N__, __N__], attempts: 41, word: null, stars: __ALLSTARS__ }));
      out.result = { world: $('res-world').textContent.replace(/\s+/g, ' '), pill: ($('res-world').querySelector('.wpill') || {}).textContent, visible: !$('screen-result').hidden, playHidden: $('screen-play').hidden, score: $('res-score').textContent, words: $('st-words').textContent,
        hearts: $('st-hearts').textContent, note: $('res-score-note').textContent, bar: $('xp-fill').style.width, pts: $('res-points').textContent, attempts: $('st-attempts').textContent, listed: $('res-words').children.length, title: $('res-title').textContent };
      out.reference = { info: $('ref-info').textContent, src: $('ref').src.slice(0, 30), modeBtn: $('ref-mode').textContent };
      show('play'); $('ref-restart').click();                                   // the player screen is hidden at this point of the check: show it (the bar needs a size)
      const R = {};
      R.start = { badge: $('ref-badge').textContent, startHit: $('ref-start').classList.contains('hit'), zoomShown: !$('ref-zoombox').hidden, legend: !$('ref-legend').hidden };
      $('sp-025').click(); R.speed = [ref.speed, $('sp-025').classList.contains('on'), $('sp-1').classList.contains('on')];
      $('sp-1').click(); R.speed1 = ref.speed;
      R.visible = [...document.querySelectorAll('.ref-controls > button, .ref-controls > .ref-opts-wrap > button')].map((b) => b.id);
      R.hiddenInMenu = ['sp-1', 'sp-025', 'ref-restart', 'ref-loop', 'ref-zoomtoggle', 'ref-mode'].every((i) => !!$(i).closest('#ref-opts')); R.menuClosed = $('ref-opts').hidden;
      R.sw0 = [$('sp-05').textContent, $('sp-05').classList.contains('on'), $('sp-05').getAttribute('aria-pressed')];
      $('sp-05').click(); R.sw1 = [ref.speed, $('sp-05').textContent, $('sp-05').classList.contains('on'), $('sp-05').getAttribute('aria-pressed')];
      $('sp-025').click(); R.sw25 = [ref.speed, $('sp-05').textContent]; $('sp-05').click(); R.sw2 = [ref.speed, $('sp-05').textContent, $('sp-05').classList.contains('on')];
      $('ref-opts-btn').click(); R.menuOpen = [!$('ref-opts').hidden, $('ref-opts-btn').getAttribute('aria-expanded'), $('ref-opts').querySelectorAll('button').length];
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); R.menuEsc = $('ref-opts').hidden;
      $('ref-opts-btn').click(); document.body.click(); R.menuOutside = $('ref-opts').hidden;
      $('ref-play').click(); R.paused = [ref.playing, $('ref-play').textContent];
      const bar = $('ref-bar').getBoundingClientRect();
      $('ref-bar').dispatchEvent(new MouseEvent('click', { clientX: bar.left + 1, bubbles: true }));         // the left end of the bar = the end of the sign (RTL)
      R.seekEnd = [ref.i, $('ref-badge').textContent, $('ref-end').classList.contains('hit'), $('ref-fill').style.width];
      $('ref-bar').dispatchEvent(new MouseEvent('click', { clientX: bar.right - 1, bubbles: true }));
      R.seekStart = [ref.i, $('ref-badge').textContent];
      $('ref-play').click(); R.played = [ref.playing, $('ref-play').textContent];
      $('ref-restart').click(); R.restart = [ref.i, ref.playing];
      $('ref-loop').click(); R.loopOff = [ref.loop, $('ref-loop').classList.contains('on')]; $('ref-loop').click();
      $('ref-zoomtoggle').click(); R.zoomOff = $('ref-zoombox').hidden; $('ref-zoomtoggle').click(); R.zoomOn = !$('ref-zoombox').hidden;
      $('ref-full').click(); R.expanded = [$('ref-card').classList.contains('ref-expanded'), $('ref-full').textContent];
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); R.collapsed = !$('ref-card').classList.contains('ref-expanded');
      R.word = $('ref-word').textContent;
      out.ref = R;
      out.fonts = [...document.fonts].filter((f) => f.status === 'loaded').length;
      (async () => {
        const wait = (ms) => new Promise((r) => setTimeout(r, ms)), vis = (id) => !$(id).hidden, txt = (id) => $(id).textContent.replace(/\s+/g, ' ').trim();
        const P = {};
        // --- first run: nobody is registered -> the registration form (not the home page)
        window.__P.length = 0; window.__active = null; await loadProfiles();
        tick(base({ round: null, profile: null }));
        P.first = { form: vis('screen-profile'), home: vis('screen-home'), title: txt('pf-title'), back: vis('pf-back'), ages: $('pf-age').options.length, reasons: $('pf-reason').options.length,
                    levels: [...$('pf-level').children].map((b) => b.textContent), hands: [...$('pf-hand').children].map((b) => b.textContent), save: txt('pf-save') };
        $('pf-form').dispatchEvent(new Event('submit', { cancelable: true })); await wait(50);
        P.empty = { error: vis('pf-error'), text: txt('pf-error'), stillForm: vis('screen-profile') };
        $('pf-name').value = 'منى'; $('pf-age').value = '31-50'; $('pf-reason').value = 'teacher';
        $('pf-level').children[2].click(); $('pf-hand').children[1].click();
        P.picked = [$('pf-level').children[2].classList.contains('on'), $('pf-hand').children[1].classList.contains('on'), $('pf-hand').children[0].classList.contains('on')];
        $('pf-form').dispatchEvent(new Event('submit', { cancelable: true })); await wait(100);
        tick(base({ round: null, profile: { id: 'n0', name: 'منى', age_group: '31-50', dominant_hand: 'left' } }));
        const created = window.__calls.filter((c) => c[0] === 'POST' && c[1] === '/api/profiles' && c[2].name === 'منى')[0];
        P.created = { body: created ? created[2] : null, home: vis('screen-home'), chip: vis('who-chip'), name: txt('who-name') };
        // --- who plays: two players, the last one is marked; delete asks first; edit is filled in
        window.__P.push({ id: 'p2', name: 'ليلى', age_group: '12-17', reason: 'family', sign_level: 'some', dominant_hand: 'left' });
        await loadProfiles(); openWho();
        P.who = { visible: vis('screen-who'), cards: document.querySelectorAll('.who-card').length, current: document.querySelectorAll('.who-card.cur').length, back: vis('who-back'),
                  sub: document.querySelector('.who-card .who-sub').textContent, ageDir: (document.querySelector('.who-card .w-age bdi') || { getAttribute: () => null }).getAttribute('dir'), ageText: document.querySelector('.who-card .w-age').textContent, levelText: document.querySelector('.who-card .w-level').textContent,
                  names: [...document.querySelectorAll('.who-name')].map((x) => x.textContent) };
        document.querySelectorAll('.who-card')[1].querySelectorAll('.icon-btn')[1].click();
        P.confirmOpen = [vis('confirm'), txt('confirm-text').includes('ليلى')];
        $('confirm-no').click(); await wait(20);
        P.kept = [window.__P.length, vis('confirm'), window.__calls.some((c) => c[0] === 'DELETE')];
        document.querySelectorAll('.who-card')[0].querySelectorAll('.icon-btn')[0].click();
        P.edit = { form: vis('screen-profile'), title: txt('pf-title'), name: $('pf-name').value, age: $('pf-age').value, hand: [...$('pf-hand').children].find((b) => b.classList.contains('on')).textContent, del: vis('pf-delete'), back: vis('pf-back') };
        openWho();
        document.querySelectorAll('.who-card')[1].querySelectorAll('.icon-btn')[1].click(); $('confirm-yes').click(); await wait(100);
        P.deleted = { left: window.__P.map((p) => p.name), call: window.__calls.some((c) => c[0] === 'DELETE' && c[1] === '/api/profiles/p2'), who: vis('screen-who') };
        window.__P.length = 0; window.__P.push({ id: 'p1', name: 'سجود', age_group: '18-30', reason: 'learn', sign_level: 'beginner', dominant_hand: 'right' },
                                                { id: 'p2', name: 'ليلى', age_group: '12-17', reason: 'family', sign_level: 'some', dominant_hand: 'left' });
        window.__active = 'p1'; await loadProfiles(); openWho();
        document.querySelectorAll('.who-pick')[1].click(); await wait(100);
        P.picked2 = { select: window.__calls.some((c) => c[1] === '/api/profiles/p2/select'), home: vis('screen-home') };
        window.__active = 'p1'; await loadProfiles();
        // --- learning page
        $('go-learn').click(); await wait(100);
        P.learn = { visible: vis('screen-learn'), chips: $('learn-chips').children.length, words: $('learn-words').children.length, refSlotHidden: $('learn-ref-slot').hidden, practiceDisabled: $('learn-practice').disabled };
        $('learn-words').children[2].click(); await wait(50);
        P.learnPick = { sel: document.querySelectorAll('.lw.sel').length, title: txt('learn-pick'), refInSlot: $('ref-card').parentElement.id, refShown: !$('learn-ref-slot').hidden, practiceDisabled: $('learn-practice').disabled, refWord: txt('ref-word') };
        $('learn-practice').click();
        P.practiceCmd = window.__sent.map((m) => JSON.parse(m)).filter((m) => m.cmd === 'start_practice');
        tick(prac({})); await wait(30);
        P.practice = { play: vis('screen-play'), cls: $('screen-play').classList.contains('practice'), tag: vis('practice-tag'), heartsShown: getComputedStyle($('hearts')).display !== 'none', ptsShown: getComputedStyle(document.querySelector('.big-chip')).display !== 'none',
                       nav: vis('practice-nav'), prevOff: $('prac-prev').disabled, nextOff: $('prac-next').disabled, refInStage: $('ref-card').parentElement.className, word: txt('word'), label: txt('start') };
        showResult({ ...sample, practice: true, points: 0, round: prac({}).round });
        P.pracOk = { banner: txt('banner'), cls: $('banner').className, confetti: $('confetti').children.length };
        showResult({ ...sample, practice: true, success: false, stars: 0, points: 0, round: prac({}).round });
        P.pracBad = { banner: txt('banner'), cls: $('banner').className };
        tick(prac({ phase: 'result' }));
        P.pracAfter = { label: txt('start') };
        $('prac-next').click();
        P.pracNext = window.__sent.map((m) => JSON.parse(m)).filter((m) => m.cmd === 'start_practice').slice(-1)[0];
        $('back').click(); tick(base({ round: null })); await wait(30);
        P.pracBack = { sent: window.__sent.map((m) => JSON.parse(m)).some((m) => m.cmd === 'abandon'), learn: vis('screen-learn'), refInSlot: $('ref-card').parentElement.id, play: vis('screen-play') };
        // --- progress page
        $('prog-back').click(); $('go-progress').click(); await wait(100);
        const tiles = [...document.querySelectorAll('.ptile')];
        P.marks = [...$('prog-table').rows].slice(1).map((r) => [Number(r.cells[2].textContent), Number(r.cells[4].textContent), r.cells[6].textContent.includes('✓'), r.cells[6].textContent.includes('✗'), r.cells[6].textContent.trim()]);
        P.progress = { visible: vis('screen-progress'), tiles: tiles.map((t) => t.querySelector('b').textContent), tileLabels: tiles.map((t) => t.querySelector('span').textContent),
                       bars: document.querySelectorAll('#prog-chart .bar').length, svg: !!document.querySelector('#prog-chart svg'), dailyRows: $('prog-daily').rows.length,
                       hard: [...document.querySelectorAll('#prog-hard li')].map((l) => l.textContent.replace(/\s+/g, ' ')), tableRows: $('prog-table').rows.length, firstWord: $('prog-table').rows[1].cells[0].textContent,
                       best: $('prog-table').rows[1].cells[5].textContent, practice: txt('prog-practice'), chartLabel: $('prog-chart').getAttribute('aria-label'), sentBody: txt('prog-sent-body') };
        document.querySelector('#prog-chart .bar').dispatchEvent(new Event('mouseenter'));
        P.tip = { shown: !document.querySelector('#prog-chart .chart-tip').hidden, text: document.querySelector('#prog-chart .chart-tip').textContent };
        const xs = [...document.querySelectorAll('#prog-chart .bar')].map((g) => Number(g.dataset.x));
        P.order = xs[0] > xs[xs.length - 1];                                                   // the oldest day is the right-most bar
        $('prog-export').click(); await wait(100);
        P.export = { shown: vis('prog-export-msg'), text: txt('prog-export-msg'), href: document.querySelector('#prog-export-msg a').getAttribute('href'), call: window.__calls.some((c) => c[0] === 'POST' && c[1] === '/api/profiles/p1/export') };
        window.__emptyStats = true; $('prog-back').click(); $('go-progress').click(); await wait(100);
        P.progressEmpty = { tiles: [...document.querySelectorAll('.ptile b')].map((b) => b.textContent), chart: txt('prog-chart'), hard: txt('prog-hard'), table: txt('prog-table') };
        // --- counting rules and dates (the page against the Python reference)
        P.counts = []; for (const k of ['word', 'attempt', 'point', 'star', 'heart', 'second', 'day']) for (const n of [0, 1, 2, 3, 5, 10, 11, 12, 25, 100]) P.counts.push([k, n, count(n, k)]);
        P.dates = ['2026-12-03', '2026-01-15', '2026-09-30'].map(dmy);
        // --- the learning page shows the words of the tab that is open
        window.__active = 'p1'; await loadProfiles(); $('go-learn').click(); await wait(80);
        P.tabs = [];
        for (let i = 0; i < document.querySelectorAll('#learn-chips .wchip').length; i++) { document.querySelectorAll('#learn-chips .wchip')[i].click(); P.tabs.push({ sel: document.querySelector('#learn-chips .wchip.sel').textContent, words: [...document.querySelectorAll('#learn-words .lar')].map((x) => x.textContent), second: [...document.querySelectorAll('#learn-words .len')].map((x) => x.textContent), count: $('learn-count').parentElement.textContent.trim() }); }
        // --- sentences: the world on the map, the play screen with "word 2/3", the result of every word, the recording mode, the end screen
        const chipsOf = () => [...$('sent-words').querySelectorAll('.sw')];
        const S = {}, sentCmds = () => window.__sent.map((m) => JSON.parse(m)), lastCmd = (c) => sentCmds().filter((m) => m.cmd === c).slice(-1)[0];
        await loadWorlds(); tick(base({ round: null })); $('go-levels').click(); await wait(60);
        const sw = worlds.find((w) => w.kind === 'sentences'); selWorld = sw.id; drawLevels();
        S.map = { chips: $('world-chips').children.length, last: $('world-chips').lastChild.textContent, nodes: document.querySelectorAll('.node.sentence').length, tools: vis('sent-tools'), banner: txt('world-banner'),
                  done: document.querySelectorAll('.node.sentence.done').length, labels: [...document.querySelectorAll('.node.sentence .wlabel')].slice(0, 2).map((x) => x.textContent), nodeWidth: Math.round(document.querySelector('.node.sentence').getBoundingClientRect().width) };
        document.querySelector('.node.sentence').click(); S.cmdPlay = lastCmd('select_world');
        $('rec-mode').click(); S.rec = { on: $('rec-mode').classList.contains('on'), pressed: $('rec-mode').getAttribute('aria-pressed'), text: $('rec-mode').textContent, tag: vis('rec-mode-tag'), inAdvanced: !!$('rec-mode').closest('.set-adv') };
        document.querySelectorAll('.node.sentence')[3].click(); S.cmdRec = lastCmd('start_record');
        $('rec-mode').click(); selWorld = worlds[0].id; drawLevels(); S.toolsHidden = !vis('sent-tools');
        tick(sbase({})); await wait(40);
        S.play = { visible: vis('screen-play'), cls: $('screen-play').classList.contains('sentence'), label: txt('word-label'), word: txt('word'), chips: chipsOf().length, chipText: chipsOf().map((b) => b.textContent.replace(/\s+/g, ' ').trim()),
                   rule: vis('sent-rule'), ruleText: txt('sent-rule'), live: vis('sent-live'), result: vis('sent-result'), start: txt('start'), startOff: $('start').disabled, ref: txt('ref-word'), cur: chipsOf().map((b) => b.classList.contains('cur')), hearts: $('hearts').querySelectorAll('svg').length };
        chipsOf()[1].click(); await wait(20); S.refPick = { word: txt('ref-word'), cur: chipsOf().map((b) => b.classList.contains('cur')) };
        tick(sbase({ phase: 'countdown', time_left: 2.2 })); S.countdown = { chipsOff: chipsOf().every((b) => b.disabled), overlay: txt('overlay'), live: vis('sent-live') };
        tick(sbase({ phase: 'recording', time_left: 11, sentence_live: live({ found: 1, current: 2, recording: true }) })); await wait(20);
        S.rec1 = { live: vis('sent-live'), liveText: txt('sent-live'), dot: !!$('sent-live').querySelector('.lv-dot'), start: txt('start'), startOff: $('start').disabled, classes: chipsOf().map((b) => b.className.replace('sw', '').trim()), ref: txt('ref-word'),
                   fill: $('bar-fill').style.width, left: txt('rec-left') };
        $('start').click(); S.cmdFinish = lastCmd('finish_attempt');
        tick(sbase({ phase: 'recording', time_left: 6, sentence_live: live({ found: 3, current: 3, recording: false }) })); S.rec3 = { liveText: txt('sent-live'), classes: chipsOf().map((b) => b.className.replace('sw', '').trim()), start: txt('start') };
        tick(sbase({ phase: 'recording', time_left: 4, attempt_seconds: 5, sentence_live: live({ mode: 'word_by_word', found: 1, current: 2, gap: true }) })); S.gap = txt('sent-live');
        tick(sbase({ phase: 'evaluating', time_left: 0 }));
        S.noPrimaryDuringJudge = $('start').disabled;
        const oks = [true, false, true];
        showResult(sres(oks)); tick(sbase({ phase: 'result' })); await wait(20);
        S.good = { banner: txt('banner'), cls: $('banner').className, confetti: $('confetti').children.length, chips: chipsOf().map((b) => b.className.replace('sw', '').trim()), marks: [...$('sent-words').querySelectorAll('i')].map((i) => i.textContent),
                   panel: vis('sent-result'), items: [...$('sent-result').querySelectorAll('.sr')].map((x) => [x.className.replace('sr', '').trim(), x.querySelector('.sr-m').textContent, x.querySelector('small').textContent.replace(/\s+/g, ' ')]),
                   note: txt('sent-result').split(' ').slice(-12).join(' '), next: txt('start'), diag: $('diag-table').rows.length };
        showResult(sres([true, true, true])); tick(sbase({ phase: 'result' })); S.all = { banner: txt('banner'), bonus: txt('banner').includes('مكافأة') };
        showResult(sres([false, false, true])); tick(sbase({ phase: 'result' })); S.bad = { banner: txt('banner'), cls: $('banner').className, label: txt('start') };
        showResult(sres([true, true, true], { success: false, stars: 0, points: 0, sentence: sdet([true, true, true], { n_segments: 2, words: sdet([true, true, true]).words.map((w, i) => (i === 2 ? { ...w, ok: false, found: false, predicted: null } : w)) }) }));
        tick(sbase({ phase: 'result' })); S.missing = { items: [...$('sent-result').querySelectorAll('small')].map((x) => x.textContent.replace(/\s+/g, ' ')), note: txt('sent-result').includes('رتّبناها بالترتيب') };
        const rr = sround({ practice: true, record: true, hearts: 7, points: 0, progress: [0, 1] });
        tick(sbase({ round: rr, sentence_live: null })); await wait(20);
        showResult(sres([true, true, true], { practice: true, record: true, points: 0, round: rr })); tick(sbase({ round: rr, phase: 'result' })); await wait(20);
        S.record = { tag: txt('practice-tag'), tagShown: vis('practice-tag'), banner: txt('banner'), label: txt('start'), nav: vis('practice-nav'), heartsShown: getComputedStyle($('hearts')).display !== 'none' };
        $('prac-next').click(); S.cmdNav = lastCmd('start_record');
        tick(sbase({ round: sround({ status: 'won', progress: [15, 15], word: null, sentence: null, stars: Object.fromEntries(sw.words.map((x, k) => [x.id, 3 - (k % 3)])) }) }));
        await wait(2800);
        S.end = { visible: vis('screen-result'), h: txt('res-h'), label: txt('st-words-l'), listed: $('res-words').children.length, words: txt('st-words'), world: txt('res-world'), pts: txt('res-points') };
        tick(base({ round: null })); $('go-levels').click(); await wait(30);
        // --- the learning page does not list the sentences world (a sentence has no reference of its own)
        // --- free translation
        const F = {};
        tick(fstate({})); $('go-free').click(); await wait(40);
        F.idle = { cam: txt('free-cam-name'), visible: vis('screen-free'), start: txt('free-start'), startOff: $('free-start').disabled, undoOff: $('free-undo').disabled, clearOff: $('free-clear').disabled, speakOff: $('free-speak').disabled, msg: txt('free-pos-msg'),
                   box: $('free-box').className, empty: txt('free-text'), sil: $('free-silhouette').innerHTML.length > 50, recHidden: !vis('free-rec'), voice: txt('free-voice') };
        tick(fstate({}, { ready: { ok: false, message: 'قرّب شوي' } })); F.red = { startOff: $('free-start').disabled, box: $('free-box').className, msg: txt('free-pos-msg') };
        $('free-start').click();
        tick(fstate({ active: true, stage: 'countdown', time_left: 2.1 })); F.count = { overlay: txt('free-overlay'), shown: vis('free-overlay'), start: txt('free-start'), startOff: $('free-start').disabled, msg: txt('free-pos-msg') };
        const W = [fw('0195', 'أب', .93, [['0195', 'أب', .93], ['0196', 'أم', .04], ['0198', 'أخ', .02]]), fw('0169', 'يفتح', .71, [['0169', 'يفتح', .71], ['0170', 'يقفل', .2], ['0171', 'يبني', .05]])];
        const pend = { prob: .38, alts: [{ id: '0302', ar: 'باب', en: 'باب', prob: .38 }, { id: '0303', ar: 'شباك', en: 'شباك', prob: .31 }, { id: '0304', ar: 'غرفة', en: 'غرفة', prob: .12 }] };
        tick(fstate({ active: true, stage: 'running', words: W, pending: pend, recording: true, text: 'أب يفتح', signs: 3 })); await wait(20);
        F.run = { overlay: !vis('free-overlay'), rec: vis('free-rec'), start: txt('free-start'), startOff: $('free-start').disabled, chips: [...$('free-text').querySelectorAll('.fw')].map((b) => b.textContent.replace(/\s+/g, ' ').trim()),
                  pending: vis('free-pending'), pendText: txt('free-pending'), alts: [...$('free-pending').querySelectorAll('.alt')].length, altsBox: vis('free-alts'), undoOff: $('free-undo').disabled, speakOff: $('free-speak').disabled, box: $('free-box').className };
        $('free-pending').querySelectorAll('.alt')[1].click(); F.cmdAdd = lastCmd('free_add');
        $('free-text').querySelectorAll('.fw')[1].click(); await wait(20);
        F.sel = { altsBox: vis('free-alts'), alts: [...$('free-alts').querySelectorAll('.alt')].map((b) => b.textContent.replace(/\s+/g, ' ').trim()), sel: $('free-text').querySelectorAll('.fw.sel').length };
        $('free-alts').querySelectorAll('.alt')[0].click(); F.cmdReplace = lastCmd('free_replace');
        $('free-start').click(); F.cmdStop = lastCmd('free_stop');
        $('free-undo').click(); $('free-clear').click(); F.cmdUndo = lastCmd('free_undo'); F.cmdClear = lastCmd('free_clear');
        // speaking: the Arabic voice of the device when there is one, else the recorded words one after the other
        const played = []; window.Audio = function (src) { this.src = src; played.push(src); this.play = () => { setTimeout(() => this.onended && this.onended(), 0); return Promise.resolve(); }; };
        tick(fstate({ words: W, text: 'أب يفتح' }));                                         // (not listening: the speech is forbidden while it listens)
        speechSynthesis.getVoices = () => [];                                              // a device without an Arabic voice
        F.noVoice = Speech.speak('أب يفتح', ['0195', '0169']); await wait(60); F.files = played.map((x) => x.split('/').slice(-2).join('/'));
        const said = {}; window.SpeechSynthesisUtterance = function (t) { this.text = t; };
        const realVoices = speechSynthesis.getVoices;
        speechSynthesis.getVoices = () => [{ name: 'Microsoft Hoda', lang: 'en-US' }, { name: 'Microsoft Naayf - Arabic (Saudi)', lang: 'ar-SA' }]; speechSynthesis.speak = (u) => { said.text = u.text; said.lang = u.lang; said.voice = u.voice && u.voice.name; said.rate = u.rate; };
        F.voice = Speech.speak('أب يفتح', ['0195', '0169']); voiceNote(); F.said = said; F.voiceText = txt('free-voice');
        tick(fstate({ words: W, text: 'أب يفتح' })); F.speakOn = !$('free-speak').disabled; $('free-speak').click();
        F.back = (() => { $('free-back').click(); return { home: vis('screen-home') }; })();
        // --- word by word (the default): the next word between two words, the settings switch, the camera that is used, an error shown to the player
        const wsb = (o = {}) => sbase({ sentence_mode: 'word_by_word', attempt_seconds: 5, ...o });
        tick(wsb({})); await wait(30);
        S.wbw = { start: txt('start'), rule: txt('sent-rule'), cam: txt('sent-cam'), camShown: vis('sent-cam') };
        tick(wsb({ phase: 'recording', time_left: 4, sentence_live: live({ mode: 'word_by_word', found: 0, current: 1, recording: true }) })); await wait(20);
        S.wbwWin = { start: txt('start'), startOff: $('start').disabled, liveText: txt('sent-live') };
        tick(wsb({ phase: 'recording', time_left: 5, sentence_live: live({ mode: 'word_by_word', found: 1, current: 2, gap: true, gap_left: 1.4, can_finish: false }) })); await wait(20);
        S.wbwGap = { overlay: vis('overlay'), text: txt('overlay'), next: txt('overlay').includes('الكلمة الجاية: ' + JSON.parse('__S_PARTS__')[1].ar), number: $('overlay').querySelector('.cd').textContent, liveText: txt('sent-live'),
                     ref: txt('ref-word'), start: txt('start'), startOff: $('start').disabled, chips: chipsOf().map((b) => b.className.replace('sw', '').trim()) };
        tick(wsb({ phase: 'recording', time_left: 5, sentence_live: live({ mode: 'word_by_word', found: 1, current: 2, recording: true }) })); await wait(20);
        S.wbwGo = { overlay: txt('overlay'), start: txt('start'), startOff: $('start').disabled };
        tick(base({ round: null, sentence_mode: 'word_by_word' })); S.setWbw = [$('sm-word').classList.contains('on'), $('sm-cont').classList.contains('on')];
        tick(base({ round: null, sentence_mode: 'continuous' })); S.setCont = [$('sm-word').classList.contains('on'), $('sm-cont').classList.contains('on')];
        $('sm-word').click(); $('sm-cont').click(); S.cmdMode = sentCmds().filter((m) => m.cmd === 'set_sentence_mode').slice(-2);
        const lvl = worlds.find((w) => w.kind === 'sentences'); lvl.mode = 'word_by_word'; selWorld = lvl.id; view = 'levels'; show('levels'); drawLevels();
        S.levelsRule = $('sent-tools').querySelector('.sent-rule').textContent; lvl.mode = 'continuous'; drawLevels(); S.levelsRuleC = $('sent-tools').querySelector('.sent-rule').textContent; selWorld = worlds[0].id; drawLevels();
        tick(sbase({ phase: 'result' }));
        showResult({ invalid: true, error: 'ValueError: x', message: 'صار خطأ بتقييم الجملة: ما انخسر قلب. حاول مرة ثانية.', success: false, stars: 0, points: 0, top3: [], diagnostics: sample.diagnostics, round: sround({}) });
        S.errorBanner = { text: txt('banner'), cls: $('banner').className };
        tick(base({ round: null })); S.camHidden = !vis('sent-cam');

        // --- speaking: the speak buttons, nothing while recording, the voice or the recordings, the setting "speak the word when it appears" (off by default)
        const K = {}, spoke = [], files = [], cancels = [];
        let voices = [{ name: 'Microsoft Naayf', lang: 'ar-SA' }];
        class FakeUtter { constructor(t) { this.text = t; } }
        class FakeAudio { constructor(u) { this.src = u; files.push(u); } play() { setTimeout(() => this.onended && this.onended(), 0); return Promise.resolve(); } pause() {} }
        Speech.state.env = { synth: { getVoices: () => voices, speak: (u) => spoke.push(u.text), cancel: () => cancels.push(1) }, Utter: FakeUtter, Audio: FakeAudio };
        const lastSpoke = () => spoke[spoke.length - 1];
        tick(base({ round: null })); tick(base({}));
        K.btnWord = vis('word-speak') && $('word-speak').textContent.includes('استمع') && !!$('word-speak').querySelector('svg') && !$('word-speak').disabled;
        $('word-speak').click(); K.word = lastSpoke();
        tick(base({ phase: 'countdown', time_left: 2 })); K.cdDisabled = $('word-speak').disabled; const n0 = spoke.length; $('word-speak').click(); K.cdNothing = spoke.length === n0 && Speech.speakWord({ id: 'x', ar: 'س' }) === 'blocked';
        tick(base({ phase: 'recording', time_left: 3 })); K.recBlocked = Speech.blocked() && Speech.speak('كلمة', ['1']) === 'blocked';
        tick(base({ phase: 'idle' })); K.cancelledOnBlock = cancels.length > 0;
        tick(sbase({})); $('word-speak').click(); K.sentence = lastSpoke();
        const spk = () => [...$('sent-words').querySelectorAll('.spk-mini')]; K.sentBtns = spk().map((b) => b.getAttribute('aria-label')); K.sentIcons = spk().filter((b) => b.querySelector('svg')).length; K.sentShown = vis('sent-words') && chipsOf().length === spk().length; K.oneRow = !$('sent-speak');
        spk()[1].click(); K.sentWord = lastSpoke();
        tick(sbase({ phase: 'countdown', time_left: 2 })); K.sentOff = spk().every((b) => b.disabled);
        tick(sbase({})); K.sentOn = spk().every((b) => !b.disabled);
        tick(base({ round: null })); K.sentHidden = !vis('sent-words');
        voices = []; files.length = 0; const wsent = __S_PARTS__;
        K.noVoice = Speech.speakSentence(wsent, null); await wait(40); K.files = files.map((u) => u.split('/').slice(-2).join('/')); K.wantFiles = wsent.map((w) => 'words_audio/' + w.id + '.wav');
        voices = [{ name: 'v', lang: 'ar-SA' }]; Speech.speakSentence(wsent, 'جملة مرتّبة'); K.qwen = lastSpoke();
        tick(base({ round: null })); const n1 = spoke.length; tick(prac({})); K.autoOff = spoke.length === n1;
        tick(base({ round: null })); tick(prac({ auto_speak: true })); K.autoOn = lastSpoke();
        tick(sbase({ auto_speak: true, round: sround({ attempts: 9 }) })); K.autoSent = lastSpoke();
        tick(base({ round: null })); $('go-learn').click(); await wait(80); document.querySelector('#learn-words .lw').click(); await wait(20);
        K.learnBtn = vis('learn-speak') && !$('learn-speak').disabled; $('learn-speak').click(); K.learn = [lastSpoke(), document.querySelector('#learn-words .lw .lar').textContent];
        tick(base({ round: null })); drawResult(rnd({ status: 'won', stars: {} })); K.resBtns = document.querySelectorAll('#res-words .mini-speak').length; K.resWant = worldById('__WORLD_ID__').words.length;
        document.querySelector('#res-words .mini-speak').click(); K.res = [lastSpoke(), worldById('__WORLD_ID__').words[0].ar];
        tick(base({ round: null, auto_speak: true })); K.setOn = [$('as-on').classList.contains('on'), $('as-off').classList.contains('on')];
        tick(base({ round: null, auto_speak: false })); K.setOff = [$('as-on').classList.contains('on'), $('as-off').classList.contains('on')];
        $('as-on').click(); $('as-off').click(); K.cmds = sentCmds().filter((m) => m.cmd === 'set_auto_speak');
        out.speech = K;
        // --- the optional arrangement of the sentence by the local language model: the setting, the two lines of the free translation, the sentence after a result
        const A = {};
        const AI = (o) => ({ enabled: true, available: true, model: 'qwen3:1.7b', ...o });
        tick(base({ round: null, ai_order: AI({}) })); A.on = [$('ai-on').classList.contains('on'), $('ai-off').classList.contains('on')]; A.noteOn = txt('ai-note');
        tick(base({ round: null, ai_order: AI({ enabled: false, available: false }) })); A.off = [$('ai-on').classList.contains('on'), $('ai-off').classList.contains('on')]; A.noteOff = txt('ai-note');
        $('ai-on').click(); $('ai-off').click(); A.cmds = sentCmds().filter((m) => m.cmd === 'set_ai_order');
        const FW = FREE_W.map((w) => ({ id: w.id, ar: w.ar }));
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' } })); $('go-free').click(); await wait(30);
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' } }));
        A.free = { vis: vis('free-order'), rows: [...$('free-order').querySelectorAll('.order-row')].map((r) => r.textContent.replace(/\s+/g, ' ').trim()), btn: !!$('free-order').querySelector('.order-speak') };
        $('free-speak').click(); A.freeSpeak = lastSpoke();
        $('free-order').querySelector('.order-speak').click(); A.freeSpeak2 = lastSpoke();
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'pending', signs: 'أب + يفتح', text: '' } })); A.pending = txt('free-order');
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'fallback', signs: 'أب + يفتح', text: '' } })); A.fallback = { rows: $('free-order').querySelectorAll('.order-row').length, btn: !!$('free-order').querySelector('.order-speak'), text: txt('free-order') };
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'unavailable', signs: 'أب + يفتح', text: '' } })); A.unavail = $('free-order').querySelectorAll('.order-row').length;
        const n2 = spoke.length; $('free-speak').click(); A.fallbackSpeak = spoke[spoke.length - 1];                      // no arranged text: the signs in their order
        tick(fstate({ words: FREE_W, text: 'أب يفتح' })); A.none = !vis('free-order');
        tick(fstate({ active: true, stage: 'running', recording: true, words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' } })); A.whileListening = !vis('free-order');
        tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' } })); $('free-back').click();
        const SO = (o) => ({ id: '__S_ID__', status: 'ok', signs: 'رجل + يحب + أسرة', text: 'يحب الرجل الأسرة', ...o });
        tick(sbase({ phase: 'result', sentence_ordered: SO({}) })); showResult(sres([true, true, false])); tick(sbase({ phase: 'result', sentence_ordered: SO({}) }));
        A.sent = { vis: vis('sent-ordered'), rows: [...$('sent-ordered').querySelectorAll('.order-row')].map((r) => r.textContent.replace(/\s+/g, ' ').trim()) };
        $('sent-ordered').querySelector('.order-speak').click(); A.sentSpeak = lastSpoke();
        tick(sbase({ phase: 'result', sentence_ordered: SO({ status: 'fallback', text: '' }) })); A.sentFallback = $('sent-ordered').querySelectorAll('.order-row').length;
        tick(sbase({ phase: 'result' })); A.sentOff = !vis('sent-ordered');
        tick(sbase({ phase: 'idle', sentence_ordered: SO({}) })); A.sentNotYet = !vis('sent-ordered');
        out.ai = A;
        out.sentences = S; out.free = F;
        out.profiles = P;
        document.body.insertAdjacentHTML('beforeend', '<pre id="out">' + JSON.stringify(out) + '</pre>');
      })().catch((e) => document.body.insertAdjacentHTML('beforeend', '<pre id="out">' + JSON.stringify({ jsError: String(e && e.stack || e) }) + '</pre>'));
    }, 3000);
  }, 200);
}, 400);
"""

# screenshots: (file, script that puts the page into a state)
SCREENS = {
    "home": "tick(base({ round: null })); show('home');",
    "levels": "tick(base({ round: null })); $('go-levels').click();",
    "play_countdown": "tick(base({ phase: 'countdown', time_left: 2.3 }));",
    "play_correct": "tick(base({ phase: 'result' })); showResult(sample); tick(base({ phase: 'result' }));",
    "play_wrong": "tick(base({ phase: 'result', round: rnd({ hearts: 4 }) })); showResult({ ...sample, success: false, stars: 0, points: 0 }); tick(base({ phase: 'result', round: rnd({ hearts: 4 }) }));",
    "levels_big": "tick(base({ round: null })); $('go-levels').click();",
    "levels_small": "tick(base({ round: null })); $('go-levels').click(); setTimeout(() => document.querySelectorAll('.wchip')[0].click(), 300);",
    "ref_video": "tick(base({})); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 400);",
    "ref_skeleton": "tick(base({})); setTimeout(() => { $('ref-mode').click(); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(9); drawRefButtons(); }, 400); }, 300);",
    "ref_fullscreen": "tick(base({})); setTimeout(() => { $('ref-mode').click(); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(9); $('sp-05').click(); setRefExpanded(true); }, 400); }, 300);",
    "profile_form": "window.__P.length = 0; window.__active = null; loadProfiles().then(() => { tick(base({ round: null, profile: null })); $('pf-name').value = 'منى'; $('pf-age').value = '31-50'; $('pf-reason').value = 'learn'; $('pf-level').children[0].click(); $('pf-hand').children[0].click(); });",
    "who": "window.__P.push({ id: 'p3', name: 'أحمد', age_group: 'lt12', reason: 'family', sign_level: 'beginner', dominant_hand: 'right' }); loadProfiles().then(() => { tick(base({ round: null })); openWho(); });",
    "learn": "loadProfiles().then(() => { tick(base({ round: null })); $('go-learn').click(); setTimeout(() => { $('learn-words').children[2].click(); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500); }, 300); });",
    "practice": "loadProfiles().then(() => { backTo = 'learn'; tick(prac({ phase: 'result' })); showResult({ ...sample, practice: true, points: 0, round: prac({}).round }); tick(prac({ phase: 'result' })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500); });",
    "progress": "loadProfiles().then(() => { tick(base({ round: null })); $('go-progress').click(); });",
    "settings": "tick(base({ round: null })); $('gear').click();",
    "ref_options_open": "tick(base({})); setTimeout(() => { $('sp-05').click(); ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); $('ref-opts-btn').click(); }, 500);",
    "settings_advanced": "tick(base({ round: null, ai_order: { enabled: true, available: true, model: 'qwen3:1.7b' } })); $('gear').click(); document.querySelector('.set-adv').open = true;",
    "speak_settings": "tick(base({ round: null, auto_speak: true })); $('gear').click();",
    "ai_settings": "tick(base({ round: null, ai_order: { enabled: true, available: true, model: 'qwen3:1.7b' } })); $('gear').click();",
    "free_ordered": "tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' }, ...{} })); $('go-free').click(); $('free-cam').src = 'data:image/jpeg;base64,' + window.__cam; setTimeout(() => tick(fstate({ words: FREE_W, text: 'أب يفتح', ordered: { status: 'ok', signs: 'أب + يفتح', text: 'يفتح الأب' } })), 100);",
    "sentence_ordered": "const SOK = { id: '__S_ID__', status: 'ok', signs: 'رجل + يحب + أسرة', text: 'يحب الرجل الأسرة' }; tick(sbase({ phase: 'result', sentence_ordered: SOK })); showResult(sres([true, true, true])); tick(sbase({ phase: 'result', sentence_ordered: SOK })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "calibration": "tick(base({ round: null, calibration: { show: true, active: true, stage: 'holding', progress: 0.5, message: 'ممتاز، خلّيها فوق…' } }));",
    "confirm": "loadProfiles().then(() => { tick(base({ round: null })); openWho(); document.querySelectorAll('.who-card')[1].querySelectorAll('.icon-btn')[1].click(); });",
    "play_recording": "tick(base({ phase: 'recording', time_left: 3.0 }));",
    "levels_sentences": "tick(base({ round: null })); $('go-levels').click(); setTimeout(() => { selWorld = 'sentences'; drawLevels(); }, 300);",
    "sentence_play": "tick(sbase({})); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "sentence_next_word": "tick(sbase({ sentence_mode: 'word_by_word', attempt_seconds: 5, phase: 'recording', time_left: 5, sentence_live: live({ mode: 'word_by_word', found: 1, current: 2, gap: true, gap_left: 1.4, can_finish: false }) })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "sentence_word_window": "tick(sbase({ sentence_mode: 'word_by_word', attempt_seconds: 5, phase: 'recording', time_left: 3.2, sentence_live: live({ mode: 'word_by_word', found: 1, current: 2, recording: true }) })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "sentence_recording": "tick(sbase({ phase: 'recording', time_left: 9, sentence_live: live({ found: 1, current: 2, recording: true }) })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "sentence_result": "tick(sbase({ phase: 'result' })); showResult(sres([true, false, true])); tick(sbase({ phase: 'result' })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "sentence_record_mode": "const rr = sround({ practice: true, record: true, hearts: 7, points: 0, progress: [0, 1] }); tick(sbase({ round: rr })); showResult(sres([true, true, true], { practice: true, record: true, points: 0, round: rr })); tick(sbase({ round: rr, phase: 'result' })); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 500);",
    "free_translation": "tick(fstate({ active: true, stage: 'running', words: FREE_W, pending: FREE_PEND, recording: true, text: 'أب يفتح', signs: 3 })); $('go-free').click(); $('free-cam').src = 'data:image/jpeg;base64,' + window.__cam; setTimeout(() => $('free-text').querySelectorAll('.fw')[1].click(), 200);",
    "free_start": "tick(fstate({})); $('go-free').click(); $('free-cam').src = 'data:image/jpeg;base64,' + window.__cam;",
    "result": "tick(base({ round: rnd({ status: 'won', progress: [__N__, __N__], attempts: 41, word: null, stars: __ALLSTARS__ }) }));",
}



def fill(text):
    """The words of the mock states come from the real game_config.json (PLAY / PRAC / ALLSTARS)."""
    return (text.replace("__PLAY_ID__", PLAY.id).replace("__PLAY_AR__", PLAY.ar).replace("__PLAY_EN__", PLAY.en).replace("__PRAC_ID__", PRAC.id).replace("__PRAC_AR__", PRAC.ar)
            .replace("__PRAC_EN__", PRAC.en).replace("__WORLD_ID__", VERBS.id).replace("__DONE__", str(DONE_VERBS)).replace("__N__", str(NW)).replace("__ALLSTARS__", json.dumps(ALLSTARS)).replace("__S_ID__", S3.id).replace("__S_TEXT__", S3.ar).replace("__S_EN__", S3.en)
            .replace("__S_PARTS__", json.dumps([dict(p) for p in S3.parts], ensure_ascii=False)))


COMMON, TESTS = fill(COMMON), fill(TESTS)
SCREENS = {k: fill(v) for k, v in SCREENS.items()}


def run_edge(edge, args, out_file=None, timeout=120):
    """Starts headless Edge through PowerShell Start-Process: with a direct subprocess call this Edge version writes nothing to the pipe."""
    ps = "Start-Process -FilePath '%s' -ArgumentList %s -Wait -WindowStyle Hidden%s" % (
        edge, ",".join("'%s'" % a.replace("'", "''") for a in args), (" -RedirectStandardOutput '%s'" % out_file) if out_file else "")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=timeout)


def page(tests, mocks_html):
    html = (WEB / "index.html").read_text(encoding="utf-8")
    uri = WEB.as_uri() + "/"
    css = "".join((WEB / n).read_text(encoding="utf-8").replace("/static/", uri) for n in ("theme.css", "style.css"))
    html = html.replace('<link rel="stylesheet" href="/static/theme.css">\n', "").replace('<link rel="stylesheet" href="/static/style.css">', "<style>" + css + "</style>")
    js = (WEB / "app.js").read_text(encoding="utf-8").replace("/static/", uri)
    speech = (WEB / "speech.js").read_text(encoding="utf-8")
    return html.replace('<script src="/static/speech.js"></script>\n<script src="/static/app.js"></script>', mocks_html + "<script>" + speech + "</script><script>" + js + "</script><script>" + tests + "</script>")


def edge_path():
    edge = next((e for e in EDGES if Path(e).exists()), None)
    if not edge:
        sys.exit("Microsoft Edge not found: skipped")
    return edge


def screenshots(edge):
    SHOTS.mkdir(parents=True, exist_ok=True)
    for name, script in SCREENS.items():
        tests = COMMON + "setTimeout(() => {" + script + "}, 500);"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.html"
            f.write_text(page(tests, mocks(rich=name.startswith("ref_") or name.startswith("sentence") or name in ("learn", "practice"))), encoding="utf-8")
            out = SHOTS / f"{name}.png"
            run_edge(edge, ["--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--hide-scrollbars", f"--window-size=1280,{1500 if name in ('progress', 'sentence_ordered') else 860}",
                            "--virtual-time-budget=6000" if name == "result" else "--virtual-time-budget=2500", f"--screenshot={out}", f.as_uri()])
        print("screenshot:", out.name, out.exists())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    edge = edge_path()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.html"
        f.write_text(page(TESTS, mocks()), encoding="utf-8")
        dom_file = Path(d) / "dom.txt"
        run_edge(edge, ["--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--window-size=1280,700", "--dump-dom", "--virtual-time-budget=8000", f.as_uri()], dom_file)
        dom = dom_file.read_text(encoding="utf-8", errors="replace") if dom_file.exists() else ""
    m = re.search(r'<pre id="out">({.*?})</pre>', dom, re.S)
    if not m:
        sys.exit("the page code did not finish (JS error?)")
    import html as h
    out = json.loads(h.unescape(m.group(1)))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if "jsError" in out:
        sys.exit("JS error in the profile / learn / progress checks: " + out["jsError"])
    o = out
    p = o["profiles"]
    rows_lines = lambda n: (-(-n // 5), -(-n // 5) - 1, (n - 1) - (-(-n // 5) - 1))        # rows of 5 words; a curve between rows; straight lines inside rows
    ST = fake_stats()
    SM = ST["summary"]
    d0 = ST["daily"][0]
    TIP0 = f'{int(d0["day"][8:])} ديسمبر: {ar_count(d0["attempts"], "attempt")}، {d0["correct"]} صح ({int(d0["accuracy"] * 100 + .5)}%)'
    checks = {
        "home": o["home"]["homeVisible"] and o["home"]["points"] == "320 نقطة" and o["home"]["stars"] == ar_count(STARS_TOTAL, "star"),
        "levels": o["levels"]["visible"] and o["levels"]["chips"] == len(REAL) + 1 and o["levels"]["nodes"] == len(VERBS.words) and o["levels"]["done"] == DONE_VERBS and o["levels"]["cur"] == 1 and o["levels"]["flames"] == sum(1 for x in VERBS.words if x.challenge),
        "map line: straight in a row, a curve between rows": rows_lines(len(REAL[0].words)) == (o["mapSmall"]["rows"], o["mapSmall"]["curves"], o["mapSmall"]["lines"]) and rows_lines(NW) == (o["mapBig"]["rows"], o["mapBig"]["curves"], o["mapBig"]["lines"]) and o["mapBig"]["svgBox"],
        "big world scrolls inside the map and the current word is in view": o["mapBig"]["nodes"] == NW and o["mapBig"]["overflowY"] == "auto" and o["mapBig"]["scrollable"] and o["mapBig"]["scrollTop"] > 0 and o["mapBig"]["curVisible"],
        "small world (finished: no current word) and the current word of the play world in view": o["mapBig"]["curVisible"] and o["mapSmall"]["nodes"] == len(REAL[0].words) and "العالم 1" in o["mapSmall"]["banner"] and f"العالم {NUM}" in o["mapBig"]["banner"],
        "result screen shows the world number and name": o["result"]["pill"] == f"العالم {NUM}" and VERBS.name_ar in o["result"]["world"] and "خلّصت" in o["result"]["world"] and not any(c in o["result"]["world"] + o["lost"] for c in "٠·"),
        "result screen after the hearts are gone": "انتهت القلوب" in o["lost"] and f"العالم {NUM}" in o["lost"] and VERBS.name_ar in o["lost"],
        "play green": o["green"]["play"] and o["green"]["startDisabled"] is False and o["green"]["boxOk"] and o["green"]["msg"] == "تمام، ابقَ هيك" and o["green"]["hearts"] == 7
                      and o["green"]["segs"] == len(VERBS.words) and o["green"]["word"] == PLAY.ar and o["green"]["label"] == "ابدأ (5 ثوانٍ)",
        "play red": o["red"]["startDisabled"] and o["red"]["boxBad"] and o["red"]["msg"] == "قرّب شوي",
        "countdown": o["countdown"]["overlayHidden"] is False and o["countdown"]["text"] == "3" and o["countdown"]["startDisabled"],
        "recording": o["recording"]["recHidden"] is False and o["recording"]["fill"].startswith("4") and o["recording"]["overlay"] == "ابدأ!",
        "hand out": o["handout"]["msg"] == "يدك برا الصورة!" and o["handout"]["boxClass"],
        "judging": o["evaluating"]["judge"] and o["evaluating"]["recHidden"],
        "correct": "برافو" in o["correct"]["banner"] and "ok" in o["correct"]["cls"] and o["correct"]["confetti"] == 8 and o["correct"]["label"] == "الكلمة التالية" and o["correct"]["diagRows"] == 13 and "UGREEN Camera – 1280x720" in o["correct"]["diagText"] and "28.5" in o["correct"]["diagText"] and "معكوسة" in o["correct"]["diagText"],
        "diagnostics hidden by default, shown by Shift+D": o["correct"]["panelHidden"] and o["correct"]["diagLineHidden"] and o["dev"]["panelHidden"] is False and o["dev"]["diagLineHidden"] is False,
        "wrong": "انكسر قلب" in o["wrong"]["banner"] and "يشم" in o["wrong"]["banner"] and "bad" in o["wrong"]["cls"],
        "invalid": "برا الصورة" in o["invalid"]["banner"] and "warn" in o["invalid"]["cls"],
        "notice": o["notice"]["hidden"] is False,
        "settings: four sections (camera, sound and speech, AI, advanced); the advanced one is folded and has the sentence mode, the calibration and the recording mode": o["layout"]["headings"] == ["الكاميرا", "الصوت والنطق", "الذكاء الاصطناعي", "متقدّم"] and not o["layout"]["advOpen"] and o["layout"]["advHas"],
        "short texts: every note of the settings <= 100 letters, every instruction line <= 60, the home line <= 60": max(o["layout"]["notes"]) <= 100 and max(o["layout"]["rules"]) <= 60 and o["layout"]["home"] <= 60,
        "preview toggle + settings": o["settings"]["toggleGone"] and o["settings"]["pvNormalOn"] and not o["settings"]["pvMirrorOn"] and "معكوسة" in o["settings"]["status"],
        "preview/calibration commands": [m for m in o["sent"] if m["cmd"] != "select_world"] == [{"cmd": "select_camera", "name": "USB2.0 HD UVC WebCam"}, {"cmd": "refresh_cameras"}, {"cmd": "set_preview", "mode": "normal"}, {"cmd": "set_preview", "mode": "mirror"}, {"cmd": "start_calibration"}, {"cmd": "skip_calibration"}],
        "camera list by name": o["cams"]["items"] == 2 and len(o["cams"]["active"]) == 1 and o["cams"]["active"][0].startswith("✓ UGREEN Camera") and o["cams"]["badges"] == ["مدمجة", "خارجية"] and "خارجية" in o["cams"]["note"] and "UGREEN Camera" in o["cams"]["calibName"],
        "calibration overlay": o["calib"]["visible"] and o["calib"]["fill"] == "50%" and o["calib"]["skipShown"] and not o["calib"]["okShown"] and o["calibDone"]["visible"] and o["calibDone"]["okShown"] and not o["calibDone"]["skipShown"] and o["calibClosed"],
        "raw camera in the diagnostics": o["diagRaw"],
        "result": o["result"]["visible"] and o["result"]["playHidden"] and o["result"]["words"] == f"{NW}/{NW}" and o["result"]["listed"] == NW,
        "reference": "فيديو" in o["reference"]["info"] or "هيكل" in o["reference"]["info"],
        "reference player": o["ref"]["start"]["badge"] == "بداية" and o["ref"]["start"]["startHit"] and o["ref"]["start"]["zoomShown"] and o["ref"]["start"]["legend"] and o["ref"]["word"] == PLAY.ar,
        "reference: only play / stop and the speed switch are in view; the rest is in the menu (opens, closes with Esc and a click outside)": o["ref"]["visible"] == ["ref-play", "sp-05", "ref-opts-btn"] and o["ref"]["hiddenInMenu"] and o["ref"]["menuClosed"] and o["ref"]["menuOpen"] == [True, "true", 6] and o["ref"]["menuEsc"] and o["ref"]["menuOutside"],
        "speed switch says its state: عادي / بطيء, marked when slow, switches back": o["ref"]["sw0"] == ["السرعة: عادي", False, "false"] and o["ref"]["sw1"] == [0.5, "السرعة: بطيء 0.5×", True, "true"] and o["ref"]["sw25"] == [0.25, "السرعة: بطيء 0.25×"] and o["ref"]["sw2"] == [1, "السرعة: عادي", False],
        "reference speeds 1x / 0.5x / 0.25x": o["ref"]["speed"] == [0.25, True, False] and o["ref"]["speed1"] == 1,
        "reference pause / play / restart / loop": o["ref"]["paused"] == [False, "▶ شغّل"] and o["ref"]["played"][0] is True and o["ref"]["restart"] == [0, True] and o["ref"]["loopOff"] == [False, False],
        "reference timeline start and end marks": o["ref"]["seekEnd"] == [2, "نهاية", True, "100%"] and o["ref"]["seekStart"] == [0, "بداية"],
        "reference hands inset toggle": o["ref"]["zoomOff"] is True and o["ref"]["zoomOn"] is True,
        "first run: the registration form, not the home page": p["first"]["form"] and not p["first"]["home"] and p["first"]["title"] == "أهلاً فيك!" and not p["first"]["back"] and p["first"]["ages"] == 6 and p["first"]["reasons"] == 7
                      and p["first"]["levels"] == ["مبتدئ", "بعرف شوية", "متقدّم"] and p["first"]["hands"] == ["يمين", "يسار"],
        "registration: the message of the server, then the answers are sent and the player enters": p["empty"]["error"] and p["empty"]["text"] == "اكتب الاسم" and p["empty"]["stillForm"] and p["picked"] == [True, True, False]
                      and p["created"]["body"] == dict(name="منى", age_group="31-50", reason="teacher", sign_level="advanced", dominant_hand="left") and p["created"]["home"] and p["created"]["chip"] and p["created"]["name"] == "منى",
        "who plays: cards, the current one marked": p["who"]["visible"] and p["who"]["cards"] == 2 and p["who"]["current"] == 1 and p["who"]["back"] and p["who"]["names"] == ["منى", "ليلى"] and p["who"]["ageDir"] == "ltr" and p["who"]["ageText"] == "31–50" and p["who"]["levelText"] == "متقدّم" and not p["who"]["sub"].rstrip().endswith("–"),
        "delete asks first, then deletes": p["confirmOpen"] == [True, True] and p["kept"] == [2, False, False] and p["deleted"] == dict(left=["منى"], call=True, who=True),
        "edit is filled in": p["edit"]["form"] and p["edit"]["title"] == "تعديل الملف" and p["edit"]["name"] == "منى" and p["edit"]["age"] == "31-50" and p["edit"]["hand"] == "يسار" and p["edit"]["del"] and p["edit"]["back"],
        "picking a player enters the game": p["picked2"]["select"] and p["picked2"]["home"],
        "learning page: worlds, words, the reference moves in": p["learn"]["visible"] and p["learn"]["chips"] == len(REAL) and p["learn"]["words"] == len(REAL[0].words) and p["learn"]["refSlotHidden"] and p["learn"]["practiceDisabled"]
                      and p["learnPick"]["sel"] == 1 and p["learnPick"]["title"] == f"{REAL[0].words[2].ar} ({REAL[0].words[2].en})" and p["learnPick"]["refInSlot"] == "learn-ref-slot" and p["learnPick"]["refShown"] and not p["learnPick"]["practiceDisabled"] and p["learnPick"]["refWord"] == REAL[0].words[2].ar,
        "free practice: command, no hearts, no points, reference back in the play screen": p["practiceCmd"] == [{"cmd": "start_practice", "word": REAL[0].words[2].id}] and p["practice"]["play"] and p["practice"]["cls"] and p["practice"]["tag"]
                      and not p["practice"]["heartsShown"] and not p["practice"]["ptsShown"] and p["practice"]["nav"] and not p["practice"]["prevOff"] and not p["practice"]["nextOff"] and p["practice"]["refInStage"] == "stage"
                      and p["practice"]["word"] == PRAC.ar and p["practice"]["label"] == "ابدأ (5 ثوانٍ)",
        "practice results: no stars, no points, no broken heart": "تدريب حر: بدون نقاط" in p["pracOk"]["banner"] and "ok" in p["pracOk"]["cls"] and "نقطة" not in p["pracOk"]["banner"] and "★" not in p["pracOk"]["banner"]
                      and "warn" in p["pracBad"]["cls"] and "بدون قلوب" in p["pracBad"]["banner"] and "يشم" in p["pracBad"]["banner"] and "كراك" not in p["pracBad"]["banner"] and p["pracAfter"]["label"] == "جرّب مرة ثانية",
        "practice: next word and back to the learning page": p["pracNext"] == {"cmd": "start_practice", "word": VERBS.words[3].id} and p["pracBack"]["sent"] and p["pracBack"]["learn"] and p["pracBack"]["refInSlot"] == "learn-ref-slot" and not p["pracBack"]["play"],
        "progress page: numbers, chart, hardest, table": p["progress"]["visible"] and p["progress"]["tiles"] == [str(SM["total_points"]), f'{SM["stars"]}/{SM["max_stars"]}', f'{SM["words_learned"]}/{SM["words_total"]}', f'{SM["sentences_done"]}/{SM["sentences_total"]}', f'{int(SM["accuracy"] * 100 + .5)}%']
                      and p["progress"]["tileLabels"][4] == f'نسبة الصح ({SM["correct"]} من {ar_count(SM["attempts"], "attempt")})'
                      and p["progress"]["bars"] == len(ST["daily"]) and p["progress"]["svg"] and p["progress"]["dailyRows"] == len(ST["daily"]) + 1 and len(p["progress"]["hard"]) == len(ST["hardest"])
                      and p["progress"]["hard"][0].startswith(ST["hardest"][0]["ar"]) and p["progress"]["tableRows"] == len(ST["words"]) + 1 and ar_count(SM["practice_attempts"], "attempt") in p["progress"]["practice"]
                      and "الدقة اليومية" in p["progress"]["chartLabel"] and ar_count(len(ST["daily"]), "day") in p["progress"]["chartLabel"],
        "chart: tooltip, the oldest day on the right": p["tip"]["shown"] and p["tip"]["text"] == TIP0 and p["order"],
        "CSV export": p["export"]["shown"] and ar_count(57, "attempt") in p["export"]["text"] and "ishartee_p1.csv" in p["export"]["text"] and p["export"]["href"] == "/api/profiles/p1/export.csv" and p["export"]["call"],
        "progress page of a new player": p["progressEmpty"]["tiles"] == ["0", f"0/{3 * (151 + len(SW.words))}", "0/151", f"0/{len(SW.words)}", "—"] and "لسا ما في محاولات" in p["progressEmpty"]["chart"] and "لسا ما في كلمات صعبة" in p["progressEmpty"]["hard"] and "لسا ما في كلمات" in p["progressEmpty"]["table"],
        "the last-attempt mark follows the last attempt (all right = a tick)": len(p["marks"]) == len(ST["words"]) and sum(1 for m in p["marks"] if m[0] and m[1] == 0) >= 3
                      and all(m[2] and not m[3] for m in p["marks"] if m[0] and m[1] == 0)
                      and all((m[2] if w["last_ok"] else m[3]) for m, w in zip(p["marks"], ST["words"]) if w["last_t"]),
        "each learning tab shows the words of its own world": [t["words"] for t in p["tabs"]] == [[x.ar for x in wd.words] for wd in REAL] and [t["count"] for t in p["tabs"]] == [ar_count(len(wd.words), "word") for wd in REAL]
                      and all(("selected" in t["sel"] or t["sel"].endswith(REAL[i].name_ar)) for i, t in enumerate(p["tabs"])) and not any(t["second"] and t["second"] == t["words"] for t in p["tabs"]),
        "result screen: the score is the share of stars, explained, with the progress bar and the counts": o["result"]["score"] == str(WON_SCORE) and f'{sum(ALLSTARS.values())} من {3 * len(VERBS.words)} نجمة' in o["result"]["note"] and "السكور" in o["result"]["note"]
                      and o["result"]["bar"] == "100%" and o["result"]["pts"].startswith(f'{NW} من {ar_count(NW, "word")}') and o["result"]["attempts"] == "41",
        "counting rules (1 / 2 / 3-10 / 11+) and dates": all(got == ar_count(n, k) for k, n, got in p["counts"]) and p["dates"] == ["3 ديسمبر", "15 يناير", "30 سبتمبر"],
        "recording: the camera frame stays in its column (it did cover the word and the start button)": o["recLayout"]["boxPos"] == "relative" and "recording" in o["recLayout"]["boxClass"] and o["recLayout"]["boxWidth"] == o["recLayout"]["colWidth"]
                      and not o["recLayout"]["coversWord"] and not o["recLayout"]["coversStart"] and o["recLayout"]["recLabel"] == "absolute",
        "the position message is above the frame, not over the picture": not o["posMsg"]["insideFrame"] and o["posMsg"]["nextIsFrame"] and not o["posMsg"]["coversFrame"] and "ok" in o["posMsg"]["cls"],
        "sound / settings buttons have their own strip": o["dock"]["pos"] == "fixed" and o["dock"]["mute"] != "fixed" and o["dock"]["gear"] != "fixed" and o["dock"]["padBottom"] == "56px"
                      and o["levels"]["levelsBottom"] <= o["levels"]["dockTop"] + 1,
        "challenge flame has a tooltip": "تحدّي" in (o["levels"]["flameTitle"] or ""),
        "reference full screen": o["ref"]["expanded"] == [True, "✕ إغلاق"] and o["ref"]["collapsed"], "silhouette": o["green"]["silhouette"], "local font loaded": o["fonts"] >= 1,
    }

    S, F = o["sentences"], o["free"]
    SN = ST["sentences"]
    wd = [x["ar"] for x in S3.parts]
    nxt = SW.words[SW.words.index(S3) + 1].id
    checks.update({
        "sentences world on the map: 12th chip, 15 sentence nodes, the rule and the recording switch": S["map"]["chips"] == len(REAL) + 1 and "جمل" in S["map"]["last"] and S["map"]["nodes"] == len(SW.words) and S["map"]["tools"] and S["toolsHidden"]
                      and S["map"]["done"] == len(SENT_STARS) and f"العالم {len(REAL) + 1}" in S["map"]["banner"] and f"{len(SENT_STARS)}/{len(SW.words)}" in S["map"]["banner"] and S["map"]["labels"] == [SW.words[0].ar, SW.words[1].ar] and S["map"]["nodeWidth"] >= 140,
        "sentences: a tap plays the world, in the recording mode it records that sentence": S["cmdPlay"] == dict(cmd="select_world", world="sentences") and S["rec"] == dict(on=True, pressed="true", text="شغّال", tag=True, inAdvanced=True) and S["cmdRec"] == dict(cmd="start_record", sentence=SW.words[3].id),
        "sentence play screen: the sentence, a chip per word in order, the rule, the first word's reference": S["play"]["visible"] and S["play"]["cls"] and S["play"]["label"] == "اعمل الجملة" and S["play"]["word"] == S3.ar
                      and S["play"]["chipText"] == [f"{i + 1}{x}" for i, x in enumerate(wd)] and S["play"]["rule"] and "نزّل إيديك لحظة بين كل كلمة" in S["play"]["ruleText"] and not S["play"]["live"] and not S["play"]["result"]
                      and S["play"]["start"] == "ابدأ (لحد 15 ثانية)" and not S["play"]["startOff"] and S["play"]["ref"] == wd[0] and S["play"]["cur"] == [True, False, False] and S["play"]["hearts"] == 7,
        "sentence: a chip chooses the word of the reference": S["refPick"]["word"] == wd[1] and S["refPick"]["cur"] == [False, True, False],
        "sentence countdown: chips are fixed, no live badge yet": S["countdown"]["chipsOff"] and S["countdown"]["overlay"] == "3" and not S["countdown"]["live"],
        "sentence recording: 'word 2/3', a dot while a sign goes on, done / current chips, the reference follows, the button says خلصت and sends finish": S["rec1"]["live"] and "كلمة 2/3" in S["rec1"]["liveText"] and S["rec1"]["dot"]
                      and S["rec1"]["start"] == "خلصت" and not S["rec1"]["startOff"] and S["rec1"]["classes"] == ["done", "cur", ""] and S["rec1"]["ref"] == wd[1] and S["rec1"]["fill"].startswith("26") and S["rec1"]["left"] == "11 ث" and S["cmdFinish"] == dict(cmd="finish_attempt"),
        "sentence recording: every word found -> 'press خلصت'; plan B shows the gap between the windows": "خلصت" in S["rec3"]["liveText"] and S["rec3"]["classes"] == ["done", "done", "done"] and S["rec3"]["start"] == "خلصت" and S["gap"] == "جاهز للكلمة 2/3" and S["noPrimaryDuringJudge"],
        "sentence result: every word ✓ / ✗ with what the model understood, stars and points, the summary": "حلو" in S["good"]["banner"] and "2 من 3 كلمات صح" in S["good"]["banner"] and "ok" in S["good"]["cls"] and S["good"]["confetti"] == 8
                      and S["good"]["chips"] == ["ok", "no", "ok"] and S["good"]["marks"] == ["✓", "✗", "✓"] and S["good"]["panel"] and S["good"]["items"] == [["ok", "✓", "★★★ +30"], ["no", "✗", "فهمها: يأكل"], ["ok", "✓", "★★★ +30"]]
                      and "2 من 3 كلمات صح" in S["good"]["note"] and S["good"]["next"] == "الجملة التالية" and S["good"]["diag"] == 13,
        "sentence result: all words right gives the bonus; failing breaks a heart": "الجملة كلها صح" in S["all"]["banner"] and S["all"]["bonus"] and "انكسر قلب" in S["bad"]["banner"] and "1 من 3 كلمات صح" in S["bad"]["banner"] and "bad" in S["bad"]["cls"] and S["bad"]["label"] == "حاول مرة ثانية",
        "sentence result: a word without a sign says so, and the in-order matching is explained": S["missing"]["items"][2] == "ما انكشفت إشارة" and S["missing"]["note"],
        "recording mode: no hearts, its own tag and button, saved message, next sentence records too": S["record"]["tagShown"] and S["record"]["tag"] == "وضع التسجيل للقياس: بدون قلوب ولا نقاط" and "انحفظ التسجيل" in S["record"]["banner"] and "3 إشارات" in S["record"]["banner"]
                      and S["record"]["label"] == "سجّل مرة ثانية" and S["record"]["nav"] and not S["record"]["heartsShown"] and S["cmdNav"] == dict(cmd="start_record", sentence=nxt),
        "end of the sentences world: its own wording and the 15 sentences": S["end"]["visible"] and S["end"]["h"] == "جملك بهالعالم" and S["end"]["label"] == "جمل صح" and S["end"]["listed"] == len(SW.words) and S["end"]["words"] == f"{len(SW.words)}/{len(SW.words)}"
                      and "جمل" in S["end"]["world"] and f"{len(SW.words)} من {len(SW.words)} جملة" in S["end"]["pts"],
        "progress: the sentences card (attempts, passed, words inside the sentences) and the sentence rows": "الكلمات جوّا الجمل" in p["progress"]["sentBody"] and f'{int(SN["word_accuracy"] * 100 + .5)}%' in p["progress"]["sentBody"] and f'نجحت {SN["passed"]}' in p["progress"]["sentBody"],

        "word by word (default): the start label, the rule, the camera that is used is shown with its calibration": S["wbw"]["start"] == "ابدأ (5 ثوانٍ لكل كلمة)" and "الكلمة الجاية" in S["wbw"]["rule"] and "ابدأ!" in S["wbw"]["rule"] and S["wbw"]["camShown"]
                      and S["wbw"]["cam"] == "الكاميرا: UGREEN Camera (1280x720) – معايَرة" and S["camHidden"] and F["idle"]["cam"] == "الكاميرا: UGREEN Camera (1280x720) – معايَرة",
        "word by word: a window per word with خلصت الكلمة; between two words 'the next word' with a short count and its reference": S["wbwWin"]["start"] == "خلصت الكلمة" and not S["wbwWin"]["startOff"] and "كلمة 1/3" in S["wbwWin"]["liveText"]
                      and S["wbwGap"]["overlay"] and S["wbwGap"]["next"] and S["wbwGap"]["number"] == "2" and S["wbwGap"]["liveText"] == "جاهز للكلمة 2/3" and S["wbwGap"]["ref"] == wd[1] and S["wbwGap"]["startOff"] and S["wbwGap"]["start"] == "استنّى الكلمة الجاية"
                      and S["wbwGap"]["chips"] == ["done", "cur", ""] and S["wbwGo"]["overlay"] == "ابدأ!" and S["wbwGo"]["start"] == "خلصت الكلمة" and not S["wbwGo"]["startOff"],
        "AI arrangement setting: on / off marked, 'غير متوفر' when Ollama is not there, it sends the command": o["ai"]["on"] == [True, False] and o["ai"]["noteOn"] == "متوفر (qwen3:1.7b)" and o["ai"]["off"] == [False, True] and o["ai"]["noteOff"] == "غير متوفر" and o["ai"]["cmds"] == [{"cmd": "set_ai_order", "on": True}, {"cmd": "set_ai_order", "on": False}],
        "free translation: two lines (the signs, the sentence), the button speaks the arranged sentence": o["ai"]["free"]["vis"] and o["ai"]["free"]["rows"][0].startswith("الإشارات:") and "أب + يفتح" in o["ai"]["free"]["rows"][0] and o["ai"]["free"]["rows"][1].startswith("الجملة:") and "يفتح الأب" in o["ai"]["free"]["rows"][1] and o["ai"]["free"]["btn"] and o["ai"]["freeSpeak"] == "يفتح الأب" and o["ai"]["freeSpeak2"] == "يفتح الأب",
        "free translation: pending says so; no answer / not available = the signs only (no error, no second line), the speak button says the signs in order": "عم نرتّب" in o["ai"]["pending"] and o["ai"]["fallback"]["rows"] == 1 and not o["ai"]["fallback"]["btn"] and o["ai"]["unavail"] == 1 and o["ai"]["fallbackSpeak"] == "أب يفتح" and o["ai"]["none"] and o["ai"]["whileListening"],
        "sentences: the arranged sentence after the result (display + speech only); nothing without an answer, before the result or when it is off": o["ai"]["sent"]["vis"] and "يحب الرجل الأسرة" in o["ai"]["sent"]["rows"][1] and o["ai"]["sentSpeak"] == "يحب الرجل الأسرة" and o["ai"]["sentFallback"] == 1 and o["ai"]["sentOff"] and o["ai"]["sentNotYet"],
        "speak buttons: one beside the word; it speaks the word (the Arabic voice)": o["speech"]["btnWord"] and o["speech"]["word"] == PLAY.ar,
        "speaking is forbidden in the countdown and while recording (button off, nothing spoken, the speech is cancelled)": o["speech"]["cdDisabled"] and o["speech"]["cdNothing"] and o["speech"]["recBlocked"] and o["speech"]["cancelledOnBlock"],
        "sentences: the button speaks the whole sentence, a small button per word speaks that word, they are off while counting": o["speech"]["sentence"] == S3.ar and o["speech"]["sentShown"] and o["speech"]["sentBtns"] == ["استمع: " + w["ar"] for w in S3.parts] and o["speech"]["sentIcons"] == len(S3.parts) and o["speech"]["oneRow"] and o["speech"]["sentWord"] == S3.parts[1]["ar"] and o["speech"]["sentOff"] and o["speech"]["sentOn"] and o["speech"]["sentHidden"],
        "no Arabic voice: the recordings of the words in order; the optional ordered text (the place for Qwen) is spoken when given": o["speech"]["noVoice"] == "files" and o["speech"]["files"] == o["speech"]["wantFiles"] and o["speech"]["qwen"] == "جملة مرتّبة",
        "auto speak: off by default, on speaks the new word and the new sentence": o["speech"]["autoOff"] and o["speech"]["autoOn"] == PRAC.ar and o["speech"]["autoSent"] == S3.ar,
        "learning page and result screen have their speak button; the setting is marked and sends set_auto_speak": o["speech"]["learnBtn"] and o["speech"]["learn"][0] == o["speech"]["learn"][1] and o["speech"]["resBtns"] == o["speech"]["resWant"] and o["speech"]["res"][0] == o["speech"]["res"][1]
                      and o["speech"]["setOn"] == [True, False] and o["speech"]["setOff"] == [False, True] and o["speech"]["cmds"] == [{"cmd": "set_auto_speak", "on": True}, {"cmd": "set_auto_speak", "on": False}],
        "sentence mode in the settings: both choices, the one in use is marked, they send the command; the map rule follows the mode": S["setWbw"] == [True, False] and S["setCont"] == [False, True]
                      and S["cmdMode"] == [dict(cmd="set_sentence_mode", mode="word_by_word"), dict(cmd="set_sentence_mode", mode="continuous")] and "الكلمة الجاية" in S["levelsRule"] and "نزّل إيديك" in S["levelsRuleC"],
        "an error while judging a sentence is shown as a warning with the reason, not as a lost heart": "صار خطأ بتقييم الجملة" in S["errorBanner"]["text"] and "warn" in S["errorBanner"]["cls"] and "كراك" not in S["errorBanner"]["text"],
        "free translation page (idle): green frame, start enabled, nothing to undo / clear / speak, the voice line": F["idle"]["visible"] and F["idle"]["start"] == "ابدأ" and not F["idle"]["startOff"] and F["idle"]["undoOff"] and F["idle"]["clearOff"] and F["idle"]["speakOff"]
                      and F["idle"]["msg"] == "تمام، ابقَ هيك" and "ok" in F["idle"]["box"] and "ابدأ" in F["idle"]["empty"] and F["idle"]["sil"] and F["idle"]["recHidden"] and ("صوت" in F["idle"]["voice"]),
        "free translation: a red frame blocks start; the countdown shows the number and the button turns to وقّف": F["red"]["startOff"] and "bad" in F["red"]["box"] and F["red"]["msg"] == "قرّب شوي" and F["count"]["shown"] and F["count"]["overlay"] == "3"
                      and F["count"]["start"] == "وقّف" and not F["count"]["startOff"] and F["count"]["msg"] == "نزّل إيديك واستنّى…",
        "free translation running: the words with their confidence, the unsure sign with 3 choices, the recording dot": F["run"]["overlay"] and F["run"]["rec"] and F["run"]["start"] == "وقّف" and F["run"]["chips"] == ["أب93%", "يفتح71%"]
                      and F["run"]["pending"] and "38%" in F["run"]["pendText"] and F["run"]["alts"] == 3 and not F["run"]["altsBox"] and not F["run"]["undoOff"] and F["run"]["speakOff"] and "recording" in F["run"]["box"],
        "free translation: choosing a guess adds it, a word can be replaced by its other guesses": F["cmdAdd"] == dict(cmd="free_add", word="0303") and F["sel"]["altsBox"] and F["sel"]["alts"] == ["يقفل 20%", "يبني 5%"] and F["sel"]["sel"] == 1
                      and F["cmdReplace"] == dict(cmd="free_replace", index=1, word="0170"),
        "free translation: وقّف, تراجع, مسح send their commands": F["cmdStop"] == dict(cmd="free_stop") and F["cmdUndo"] == dict(cmd="free_undo") and F["cmdClear"] == dict(cmd="free_clear"),
        "speaking: the Arabic voice of the device if there is one, else the recorded words in order": F["noVoice"] == "files" and F["files"] == ["words_audio/0195.wav", "words_audio/0169.wav"] and F["voice"] == "voice"
                      and F["said"] == dict(text="أب يفتح", lang="ar-SA", voice="Microsoft Naayf - Arabic (Saudi)", rate=0.9) and F["voiceText"] == "الصوت: Microsoft Naayf - Arabic (Saudi)" and F["speakOn"] and F["back"]["home"],
    })
    for k, v in checks.items():
        print(("ok     " if v else "FAILED "), k)
    if "--screenshots" in sys.argv:
        screenshots(edge)
    print("UI CHECK:", "OK" if all(checks.values()) else "FAILED")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
