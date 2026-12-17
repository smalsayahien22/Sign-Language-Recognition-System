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

WORLD_NAMES = ["التحيات", "العائلة", "أفعال يومية", "العلاقات", "الأماكن", "البيت", "المشاعر"]
WORDS = ["يأكل", "يشرب", "ينام", "يستيقظ", "يسمع", "يفتح", "يمشي", "يحب", "يساعد", "يدخل"]
BIG = WORDS + ["يقفل", "يجلس", "يقف", "يكتب", "يقرأ", "يركض", "يسبح", "يغسل", "يطبخ", "يشوي", "يحرث", "يزرع", "يبني", "يهدم", "يرسم", "يغني", "يضحك", "يبكي", "ينادي", "يدخن", "يحمل", "يرمي"]   # 32 words: a big world (2 x 32 = the 4th world)


def synthetic_frame(w, h, skeleton_only=False):
    """A stand-in picture: a stick figure, so no real face is ever in the screenshots."""
    im = Image.new("RGB", (w, h), (18, 10, 51) if not skeleton_only else (255, 233, 191))
    d = ImageDraw.Draw(im)
    s, cx = h * 0.24, w * 0.5
    c1, c2 = ((124, 242, 208), (255, 201, 60)) if not skeleton_only else ((61, 42, 147), (201, 143, 0))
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
    def stars(i, j):
        return ([3, 2, 3, 1] + [0] * 6)[j] if i == 2 else (3 if j < 17 else 0) if i == 3 else 3 if i < 2 else 0
    worlds = [dict(id=f"w{i}", number=i + 1, name_ar=n, name_en=n, unlocked=i < 4, completion=1.0 if i < 2 else 0.4 if i == 2 else 0.5 if i == 3 else 0.0,
                   words=[dict(id=f"{i}{j}", ar=w, en=w, challenge=j in (3, 7), acc=.7, best_stars=stars(i, j))
                          for j, w in enumerate(BIG if i == 3 else WORDS)]) for i, n in enumerate(WORLD_NAMES)]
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
</script>"""


# runs after app.js: feeds states to render() / showResult()
COMMON = """
const rnd = (o) => ({ world: 'w2', status: 'playing', hearts: 5, max_hearts: 7, points: 120, progress: [2, 5], attempts: 3, stars: { '22': 3, '21': 2 },
  word: { id: '24', ar: 'يسمع', en: 'hear', challenge: false }, ...o });
const base = (o) => ({ phase: 'idle', time_left: 0, attempt_seconds: 5, countdown_seconds: 3, notice: null, total_points: 320, camera_fps: 29.5, camera: '1280x720', error: null,
  ready: { ok: true, message: 'تمام، ابقَ هيك' }, round: rnd({}), preview: 'mirror', ref_flip: false, camera_name: 'UGREEN Camera', camera_reason: 'external',
  camera_list: [{ name: 'USB2.0 HD UVC WebCam', builtin: true, active: false }, { name: 'UGREEN Camera', builtin: false, active: true }],
  calibration: { show: false, active: false, stage: 'waiting', progress: 0, message: '' }, camera_profile: { known: true, calibrated: true, raw_mirrored: false, input_flipped: true }, ...o });
const sample = { success: true, stars: 3, points: 30, challenge: false, top3: [{ ar: 'يسمع', prob: .74 }, { ar: 'يشم', prob: .1 }], nearest_wrong: { ar: 'يشم' }, sign_found: true, saved_as: 'x.npz',
  diagnostics: { hands_out_pct: 3.2, segment_frames: 33, frames_recorded: 150, fps: 28.5, camera_fps: 30.1, hand_detection_left: 87.9, hand_detection_right: 72.7,
                 shoulders_stayed_visible: true, shoulders_visible_pct: 100, sign_found: true, raise_level: 0.7,
                 orientation_auto: true, orientation: 'mirror', p_as_played: 0.02, p_mirrored: 0.74, duration_normalize: true, warped_to: 35,
                 raw_camera: 'normal', input_flipped: true, camera_name: 'UGREEN Camera', camera_size: '1280x720' }, round: rnd({}) };
const tick = (s) => { $('cam').src = 'data:image/jpeg;base64,' + window.__cam; render(s); };
"""

TESTS = COMMON + """
setTimeout(() => {
  const out = {};
  tick(base({ round: null }));
  out.home = { homeVisible: !$('screen-home').hidden, points: $('home-points').textContent, stars: $('home-stars').textContent };
  $('go-levels').click();
  setTimeout(() => {
    out.levels = { visible: !$('screen-levels').hidden, chips: $('world-chips').children.length, nodes: document.querySelectorAll('.node').length,
      done: document.querySelectorAll('.node.done').length, cur: document.querySelectorAll('.node.cur').length, flames: document.querySelectorAll('.flame-s').length,
      banner: $('world-banner').textContent.replace(/\\s+/g, ' ') };
    const lineD = () => ($('path').querySelector('.path-line') || { getAttribute: () => '' }).getAttribute('d') || '';
    const mapInfo = () => { const P = $('path'), cur = P.querySelector('.node.cur'), pr = P.getBoundingClientRect(), cr = cur ? cur.querySelector('.circ').getBoundingClientRect() : null;
      return { nodes: P.querySelectorAll('.node').length, rows: P.querySelectorAll('.prow').length, curves: (lineD().match(/C/g) || []).length, lines: (lineD().match(/L/g) || []).length,
               overflowY: getComputedStyle(P).overflowY, scrollable: P.scrollHeight > P.clientHeight + 5, scrollTop: Math.round(P.scrollTop), curVisible: !!cr && cr.top >= pr.top && cr.bottom <= pr.bottom,
               svgBox: P.querySelector('.path-svg').getBoundingClientRect().height > 100, banner: $('world-banner').textContent.replace(/\s+/g, ' ') }; };
    drawPathLine(); focusCurrentNode();
    out.mapSmall = mapInfo();
    document.querySelectorAll('.wchip')[3].click(); drawPathLine(); focusCurrentNode();                    // the big world (32 words)
    out.mapBig = mapInfo();
    document.querySelectorAll('.wchip')[2].click(); drawPathLine(); focusCurrentNode();
    tick(base({}));
    out.green = { play: !$('screen-play').hidden, startDisabled: $('start').disabled, boxOk: $('cam-box').classList.contains('ok'), msg: $('pos-msg').textContent,
      silhouette: $('silhouette').innerHTML.length > 50, hearts: $('hearts').querySelectorAll('svg').length, word: $('word').textContent, segs: $('segments').children.length, label: $('start').textContent };
    tick(base({ ready: { ok: false, message: 'قرّب شوي' } }));
    out.red = { startDisabled: $('start').disabled, boxBad: $('cam-box').classList.contains('bad'), msg: $('pos-msg').textContent };
    tick(base({ phase: 'countdown', time_left: 2.3 }));
    out.countdown = { overlayHidden: $('overlay').hidden, text: $('overlay').textContent, startDisabled: $('start').disabled };
    tick(base({ phase: 'recording', time_left: 3.0 }));
    out.recording = { recHidden: $('rec').hidden, left: $('rec-left').textContent, barHidden: $('bar').hidden, fill: $('bar-fill').style.width, overlay: $('overlay').textContent };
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
    tick(base({ round: rnd({ status: 'won', progress: [10, 10], word: null, stars: Object.fromEntries(Array.from({ length: 10 }, (_, i) => ['2' + i, 3 - (i % 3)])) }) }));
    setTimeout(() => {
      drawResult(rnd({ status: 'lost', progress: [4, 10], word: null, hearts: 0 }));
      out.lost = $('res-world').textContent.replace(/\s+/g, ' ');
      drawResult(rnd({ status: 'won', progress: [10, 10], word: null }));
      out.result = { world: $('res-world').textContent.replace(/\s+/g, ' '), pill: ($('res-world').querySelector('.wpill') || {}).textContent, visible: !$('screen-result').hidden, playHidden: $('screen-play').hidden, score: $('res-score').textContent, words: $('st-words').textContent,
        hearts: $('st-hearts').textContent, listed: $('res-words').children.length, title: $('res-title').textContent };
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
      document.body.insertAdjacentHTML('beforeend', '<pre id="out">' + JSON.stringify(out) + '</pre>');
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
    "levels_big": "tick(base({ round: null })); $('go-levels').click(); setTimeout(() => document.querySelectorAll('.wchip')[3].click(), 300);",
    "ref_video": "tick(base({})); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(8); drawRefButtons(); }, 400);",
    "ref_skeleton": "tick(base({})); setTimeout(() => { $('ref-mode').click(); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(9); drawRefButtons(); }, 400); }, 300);",
    "ref_fullscreen": "tick(base({})); setTimeout(() => { $('ref-mode').click(); setTimeout(() => { ref.playing = false; clearTimeout(ref.timer); showRefFrame(9); $('sp-05').click(); setRefExpanded(true); }, 400); }, 300);",
    "result": "tick(base({ round: rnd({ status: 'won', progress: [10, 10], word: null, stars: Object.fromEntries(Array.from({ length: 10 }, (_, i) => ['2' + i, 3 - (i % 3)])) }) }));",
}



def run_edge(edge, args, out_file=None, timeout=120):
    """Starts headless Edge through PowerShell Start-Process: with a direct subprocess call this Edge version writes nothing to the pipe."""
    ps = "Start-Process -FilePath '%s' -ArgumentList %s -Wait -WindowStyle Hidden%s" % (
        edge, ",".join("'%s'" % a.replace("'", "''") for a in args), (" -RedirectStandardOutput '%s'" % out_file) if out_file else "")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=timeout)


def page(tests, mocks_html):
    html = (WEB / "index.html").read_text(encoding="utf-8")
    uri = WEB.as_uri() + "/"
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', "<style>" + (WEB / "style.css").read_text(encoding="utf-8").replace("/static/", uri) + "</style>")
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
            f.write_text(page(tests, mocks(rich=name.startswith("ref_"))), encoding="utf-8")
            out = SHOTS / f"{name}.png"
            run_edge(edge, ["--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--hide-scrollbars", "--window-size=1280,860",
                            "--virtual-time-budget=6000" if name == "result" else "--virtual-time-budget=2500", f"--screenshot={out}", f.as_uri()])
        print("screenshot:", out.name, out.exists())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    edge = edge_path()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.html"
        f.write_text(page(TESTS, mocks()), encoding="utf-8")
        dom_file = Path(d) / "dom.txt"
        run_edge(edge, ["--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--dump-dom", "--virtual-time-budget=8000", f.as_uri()], dom_file)
        dom = dom_file.read_text(encoding="utf-8", errors="replace") if dom_file.exists() else ""
    m = re.search(r'<pre id="out">({.*?})</pre>', dom, re.S)
    if not m:
        sys.exit("the page code did not finish (JS error?)")
    import html as h
    out = json.loads(h.unescape(m.group(1)))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    o = out
    checks = {
        "home": o["home"]["homeVisible"] and o["home"]["points"] == "320" and o["home"]["stars"] == "120",
        "levels": o["levels"]["visible"] and o["levels"]["chips"] == 7 and o["levels"]["nodes"] == 10 and o["levels"]["done"] == 4 and o["levels"]["cur"] == 1 and o["levels"]["flames"] == 2,
        "map line: straight in a row, a curve between rows": o["mapSmall"]["rows"] == 2 and o["mapSmall"]["curves"] == 1 and o["mapSmall"]["lines"] == 8 and o["mapBig"]["rows"] == 7 and o["mapBig"]["curves"] == 6 and o["mapBig"]["lines"] == 25 and o["mapBig"]["svgBox"],
        "big world scrolls inside the map and the current word is in view": o["mapBig"]["nodes"] == 32 and o["mapBig"]["overflowY"] == "auto" and o["mapBig"]["scrollable"] and o["mapBig"]["scrollTop"] > 0 and o["mapBig"]["curVisible"],
        "small world: current word in view": o["mapSmall"]["curVisible"] and "العالم 3" in o["mapSmall"]["banner"] and "العالم 4" in o["mapBig"]["banner"],
        "result screen shows the world number and name": o["result"]["pill"] == "العالم 3" and "أفعال يومية" in o["result"]["world"] and "خلّصت" in o["result"]["world"] and not any(c in o["result"]["world"] + o["lost"] for c in "٠·"),
        "result screen after the hearts are gone": "انتهت القلوب" in o["lost"] and "العالم 3" in o["lost"] and "أفعال يومية" in o["lost"],
        "play green": o["green"]["play"] and o["green"]["startDisabled"] is False and o["green"]["boxOk"] and o["green"]["msg"] == "تمام، ابقَ هيك" and o["green"]["hearts"] == 7
                      and o["green"]["segs"] == 5 and o["green"]["word"] == "يسمع" and o["green"]["label"] == "ابدأ (5 ثواني)",
        "play red": o["red"]["startDisabled"] and o["red"]["boxBad"] and o["red"]["msg"] == "قرّب شوي",
        "countdown": o["countdown"]["overlayHidden"] is False and o["countdown"]["text"] == "3" and o["countdown"]["startDisabled"],
        "recording": o["recording"]["recHidden"] is False and o["recording"]["fill"].startswith("4") and o["recording"]["overlay"] == "ابدأ!",
        "hand out": o["handout"]["msg"] == "يدك برا الصورة!" and o["handout"]["boxClass"],
        "judging": o["evaluating"]["judge"] and o["evaluating"]["recHidden"],
        "correct": "برافو" in o["correct"]["banner"] and "ok" in o["correct"]["cls"] and o["correct"]["confetti"] == 14 and o["correct"]["label"] == "الكلمة التالية" and o["correct"]["diagRows"] == 13 and "UGREEN Camera – 1280x720" in o["correct"]["diagText"] and "28.5" in o["correct"]["diagText"] and "معكوسة" in o["correct"]["diagText"],
        "diagnostics hidden by default, shown by Shift+D": o["correct"]["panelHidden"] and o["correct"]["diagLineHidden"] and o["dev"]["panelHidden"] is False and o["dev"]["diagLineHidden"] is False,
        "wrong": "انكسر قلب" in o["wrong"]["banner"] and "يشم" in o["wrong"]["banner"] and "bad" in o["wrong"]["cls"],
        "invalid": "برا الصورة" in o["invalid"]["banner"] and "warn" in o["invalid"]["cls"],
        "notice": o["notice"]["hidden"] is False,
        "preview toggle + settings": o["settings"]["toggle"] == "العرض: عادي" and o["settings"]["pvNormalOn"] and not o["settings"]["pvMirrorOn"] and "معكوسة" in o["settings"]["status"],
        "preview/calibration commands": [m for m in o["sent"] if m["cmd"] != "select_world"] == [{"cmd": "select_camera", "name": "USB2.0 HD UVC WebCam"}, {"cmd": "refresh_cameras"}, {"cmd": "set_preview", "mode": "mirror"}, {"cmd": "set_preview", "mode": "mirror"}, {"cmd": "start_calibration"}, {"cmd": "skip_calibration"}],
        "camera list by name": o["cams"]["items"] == 2 and len(o["cams"]["active"]) == 1 and o["cams"]["active"][0].startswith("✓ UGREEN Camera") and o["cams"]["badges"] == ["مدمجة", "خارجية"] and "خارجية" in o["cams"]["note"] and "UGREEN Camera" in o["cams"]["calibName"],
        "calibration overlay": o["calib"]["visible"] and o["calib"]["fill"] == "50%" and o["calib"]["skipShown"] and not o["calib"]["okShown"] and o["calibDone"]["visible"] and o["calibDone"]["okShown"] and not o["calibDone"]["skipShown"] and o["calibClosed"],
        "raw camera in the diagnostics": o["diagRaw"],
        "result": o["result"]["visible"] and o["result"]["playHidden"] and o["result"]["words"] == "10/10" and o["result"]["listed"] == 10,
        "reference": "فيديو" in o["reference"]["info"] or "هيكل" in o["reference"]["info"],
        "reference player": o["ref"]["start"]["badge"] == "بداية" and o["ref"]["start"]["startHit"] and o["ref"]["start"]["zoomShown"] and o["ref"]["start"]["legend"] and o["ref"]["word"] == "يسمع",
        "reference speeds 1x / 0.5x / 0.25x": o["ref"]["speed"] == [0.25, True, False] and o["ref"]["speed1"] == 1,
        "reference pause / play / restart / loop": o["ref"]["paused"] == [False, "▶ شغّل"] and o["ref"]["played"][0] is True and o["ref"]["restart"] == [0, True] and o["ref"]["loopOff"] == [False, False],
        "reference timeline start and end marks": o["ref"]["seekEnd"] == [2, "نهاية", True, "100%"] and o["ref"]["seekStart"] == [0, "بداية"],
        "reference hands inset toggle": o["ref"]["zoomOff"] is True and o["ref"]["zoomOn"] is True,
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
