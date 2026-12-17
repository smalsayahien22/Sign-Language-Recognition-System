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
from game import logic, stats as gstats  # noqa: E402

REAL = logic.build_worlds(logic.load_config())          # the real worlds of game_config.json: the screenshots show real words, sizes and names
VERBS = REAL[3]                                         # the world of the play screens: daily verbs (4th world, 14 words)
DONE_VERBS = 7                                          # words of that world that are done in the mock (half)
PLAY, PRAC = VERBS.words[DONE_VERBS], VERBS.words[2]    # its current word; the word of the practice screens
NUM = REAL.index(VERBS) + 1                             # the number of the world (4)
NW = len(VERBS.words)


def mock_stars(i, j):
    return [3, 3, 2, 3][j % 4] if i == 0 else [3, 3, 2, 3, 1][j % 5] if i < 3 else ([3, 2, 3, 1] * 5)[j] if i == 3 and j < DONE_VERBS else 0


STARS_TOTAL = sum(mock_stars(i, j) for i, wd in enumerate(REAL) for j in range(len(wd.words)))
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
    return rows


def fake_stats(empty=False):
    if empty:
        return gstats.compute([], REAL, {}, 0)
    return gstats.compute(fake_rows(), REAL, {w.id: 2 for w in VERBS.words[:10]}, 320)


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
    out.settings = { toggle: $('preview-toggle').textContent, pvNormalOn: $('pv-normal').classList.contains('on'), pvMirrorOn: $('pv-mirror').classList.contains('on'), status: $('cal-status').textContent };
    out.cams = { items: document.querySelectorAll('.cam-item').length, active: [...document.querySelectorAll('.cam-item.on')].map((b) => b.textContent), badges: [...document.querySelectorAll('.cam-item .badge')].map((b) => b.textContent),
                 note: $('cam-note').textContent, calibName: $('calib-camname').textContent };
    document.querySelectorAll('.cam-item')[0].click(); document.querySelectorAll('.cam-item')[1].click(); $('cam-refresh').click();
    $('preview-toggle').click(); $('pv-mirror').click(); $('recal').click();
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
                       best: $('prog-table').rows[1].cells[5].textContent, practice: txt('prog-practice'), chartLabel: $('prog-chart').getAttribute('aria-label') };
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
    "calibration": "tick(base({ round: null, calibration: { show: true, active: true, stage: 'holding', progress: 0.5, message: 'ممتاز، خلّيها فوق…' } }));",
    "confirm": "loadProfiles().then(() => { tick(base({ round: null })); openWho(); document.querySelectorAll('.who-card')[1].querySelectorAll('.icon-btn')[1].click(); });",
    "play_recording": "tick(base({ phase: 'recording', time_left: 3.0 }));",
    "result": "tick(base({ round: rnd({ status: 'won', progress: [__N__, __N__], attempts: 41, word: null, stars: __ALLSTARS__ }) }));",
}



def fill(text):
    """The words of the mock states come from the real game_config.json (PLAY / PRAC / ALLSTARS)."""
    return (text.replace("__PLAY_ID__", PLAY.id).replace("__PLAY_AR__", PLAY.ar).replace("__PLAY_EN__", PLAY.en).replace("__PRAC_ID__", PRAC.id).replace("__PRAC_AR__", PRAC.ar)
            .replace("__PRAC_EN__", PRAC.en).replace("__WORLD_ID__", VERBS.id).replace("__DONE__", str(DONE_VERBS)).replace("__N__", str(NW)).replace("__ALLSTARS__", json.dumps(ALLSTARS)))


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
    return html.replace('<script src="/static/app.js"></script>', mocks_html + "<script>" + js + "</script><script>" + tests + "</script>")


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
            f.write_text(page(tests, mocks(rich=name.startswith("ref_") or name in ("learn", "practice"))), encoding="utf-8")
            out = SHOTS / f"{name}.png"
            run_edge(edge, ["--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--hide-scrollbars", f"--window-size=1280,{1500 if name == 'progress' else 860}",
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
        "levels": o["levels"]["visible"] and o["levels"]["chips"] == len(REAL) and o["levels"]["nodes"] == len(VERBS.words) and o["levels"]["done"] == DONE_VERBS and o["levels"]["cur"] == 1 and o["levels"]["flames"] == sum(1 for x in VERBS.words if x.challenge),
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
        "preview toggle + settings": o["settings"]["toggle"] == "العرض: عادي" and o["settings"]["pvNormalOn"] and not o["settings"]["pvMirrorOn"] and "معكوسة" in o["settings"]["status"],
        "preview/calibration commands": [m for m in o["sent"] if m["cmd"] != "select_world"] == [{"cmd": "select_camera", "name": "USB2.0 HD UVC WebCam"}, {"cmd": "refresh_cameras"}, {"cmd": "set_preview", "mode": "mirror"}, {"cmd": "set_preview", "mode": "mirror"}, {"cmd": "start_calibration"}, {"cmd": "skip_calibration"}],
        "camera list by name": o["cams"]["items"] == 2 and len(o["cams"]["active"]) == 1 and o["cams"]["active"][0].startswith("✓ UGREEN Camera") and o["cams"]["badges"] == ["مدمجة", "خارجية"] and "خارجية" in o["cams"]["note"] and "UGREEN Camera" in o["cams"]["calibName"],
        "calibration overlay": o["calib"]["visible"] and o["calib"]["fill"] == "50%" and o["calib"]["skipShown"] and not o["calib"]["okShown"] and o["calibDone"]["visible"] and o["calibDone"]["okShown"] and not o["calibDone"]["skipShown"] and o["calibClosed"],
        "raw camera in the diagnostics": o["diagRaw"],
        "result": o["result"]["visible"] and o["result"]["playHidden"] and o["result"]["words"] == f"{NW}/{NW}" and o["result"]["listed"] == NW,
        "reference": "فيديو" in o["reference"]["info"] or "هيكل" in o["reference"]["info"],
        "reference player": o["ref"]["start"]["badge"] == "بداية" and o["ref"]["start"]["startHit"] and o["ref"]["start"]["zoomShown"] and o["ref"]["start"]["legend"] and o["ref"]["word"] == PLAY.ar,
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
        "progress page: numbers, chart, hardest, table": p["progress"]["visible"] and p["progress"]["tiles"] == [str(SM["total_points"]), f'{SM["stars"]}/{SM["max_stars"]}', f'{SM["words_learned"]}/{SM["words_total"]}', f'{int(SM["accuracy"] * 100 + .5)}%']
                      and p["progress"]["tileLabels"][3] == f'نسبة الصح ({SM["correct"]} من {ar_count(SM["attempts"], "attempt")})'
                      and p["progress"]["bars"] == len(ST["daily"]) and p["progress"]["svg"] and p["progress"]["dailyRows"] == len(ST["daily"]) + 1 and len(p["progress"]["hard"]) == len(ST["hardest"])
                      and p["progress"]["hard"][0].startswith(ST["hardest"][0]["ar"]) and p["progress"]["tableRows"] == len(ST["words"]) + 1 and ar_count(SM["practice_attempts"], "attempt") in p["progress"]["practice"]
                      and "الدقة اليومية" in p["progress"]["chartLabel"] and ar_count(len(ST["daily"]), "day") in p["progress"]["chartLabel"],
        "chart: tooltip, the oldest day on the right": p["tip"]["shown"] and p["tip"]["text"] == TIP0 and p["order"],
        "CSV export": p["export"]["shown"] and ar_count(57, "attempt") in p["export"]["text"] and "ishartee_p1.csv" in p["export"]["text"] and p["export"]["href"] == "/api/profiles/p1/export.csv" and p["export"]["call"],
        "progress page of a new player": p["progressEmpty"]["tiles"] == ["0", "0/453", "0/151", "—"] and "لسا ما في محاولات" in p["progressEmpty"]["chart"] and "لسا ما في كلمات صعبة" in p["progressEmpty"]["hard"] and "لسا ما في كلمات" in p["progressEmpty"]["table"],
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
    for k, v in checks.items():
        print(("ok     " if v else "FAILED "), k)
    if "--screenshots" in sys.argv:
        screenshots(edge)
    print("UI CHECK:", "OK" if all(checks.values()) else "FAILED")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
