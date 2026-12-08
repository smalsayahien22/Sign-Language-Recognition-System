"""Runtime check of the game page (src/game/web/app.js) in headless Microsoft Edge, with mocked WebSocket / fetch (no server, no camera).

  python scripts/ui_check.py

Feeds sample states and a sample result to the page code and checks the DOM: the start button is disabled while the frame is red,
the Arabic position message, the 3-2-1 countdown overlay, the recording indicator, the stars and the diagnostics panel.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "src" / "game" / "web"
EDGES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

MOCKS = """<script>
class FakeWS { constructor() { setTimeout(() => this.onopen && this.onopen(), 0); } send(m) { (window.__sent = window.__sent || []).push(m); } }
window.WebSocket = FakeWS;
window.fetch = async (u) => ({ json: async () => (u.includes('/api/config') ? { silhouette: { cx: .5, cy: .53, shoulder_width_h: .24, nose_dx_sw: 0, nose_dy_sw: -.45 } }
  : u.includes('/api/worlds') ? [{ id: 'greetings', name_ar: 'التحيات', words: [{ best_stars: 2 }], unlocked: true, completion: .5 }]
  : { mode: 'skeleton', fps: 30, fallback: true, video_available: false, skeleton_available: true, frames: ['/9j/AA==', '/9j/AA=='] }) });
</script>"""

TESTS = """<script>
setTimeout(() => {
  const out = {}, $ = (id) => document.getElementById(id);
  const base = { phase: 'idle', time_left: 0, attempt_seconds: 5, countdown_seconds: 3, notice: null, total_points: 30, camera_fps: 30, error: null,
    ready: { ok: true, message: 'تمام، ابقَ هيك' },
    round: { world: 'greetings', status: 'playing', hearts: 2, max_hearts: 3, points: 30, progress: [1, 4], word: { id: '0290', ar: 'السلام عليكم', en: 'greeting', challenge: false } } };
  render(base);
  out.green = { startDisabled: $('start').disabled, boxOk: $('cam-box').classList.contains('ok'), msg: $('pos-msg').textContent, hearts: $('hearts').textContent, word: $('word').textContent };
  render({ ...base, ready: { ok: false, message: 'قرّب شوي' } });
  out.red = { startDisabled: $('start').disabled, boxBad: $('cam-box').classList.contains('bad'), msg: $('pos-msg').textContent };
  render({ ...base, phase: 'countdown', time_left: 2.3 });
  out.countdown = { overlayHidden: $('overlay').hidden, text: $('overlay').textContent, startDisabled: $('start').disabled };
  render({ ...base, phase: 'recording', time_left: 3.0 });
  out.recording = { recHidden: $('rec').hidden, left: $('rec-left').textContent, barHidden: $('bar').hidden, fill: $('bar-fill').style.width, overlay: $('overlay').textContent };
  render({ ...base, phase: 'recording', time_left: 3.0, hand_out: true });
  out.handout = { msg: $('pos-msg').textContent, boxClass: $('cam-box').classList.contains('handout') };
  render({ ...base, phase: 'evaluating', time_left: 0 });
  out.evaluating = { overlay: $('overlay').textContent, recHidden: $('rec').hidden };
  showResult({ success: true, stars: 2, points: 20, challenge: false, top3: [{ ar: 'السلام عليكم', prob: .43 }, { ar: 'شكراً', prob: .2 }],
    nearest_wrong: { ar: 'شكراً' }, sign_found: false, saved_as: 'x.npz',
    diagnostics: { hands_out_pct: 3.2, segment_frames: 33, frames_recorded: 150, fps: 28.5, camera_fps: 30.1, hand_detection_left: 87.9, hand_detection_right: 72.7,
                   shoulders_stayed_visible: true, shoulders_visible_pct: 100, sign_found: false, raise_level: 0.7 } });
  out.result = { stars: $('stars').textContent, text: $('result-text').textContent, detail: $('result-detail').textContent, diagRows: $('diag-table').rows.length,
                 diagText: $('diag-table').textContent, panelOpen: $('diag-panel').open };
  showResult({ invalid: true, message: 'يدك طلعت برا الصورة', success: false, stars: 0, points: 0, top3: [], diagnostics: { hands_out_pct: 40, fps: 28, camera_fps: 30 } });
  out.invalid = { stars: $('stars').textContent, text: $('result-text').textContent, detail: $('result-detail').textContent };
  render({ ...base, notice: 'انلغت المحاولة: قرّب شوي' });
  out.notice = { hidden: $('notice').hidden, text: $('notice').textContent };
  render({ ...base, round: { ...base.round, status: 'lost', word: null } });
  out.end = { endHidden: $('end').hidden, startHidden: $('start').hidden, text: $('end-text').textContent };
  setTimeout(() => { out.reference = { info: $('ref-info').textContent, src: $('ref').src.slice(0, 30), modeBtn: $('ref-mode').textContent };
    out.silhouetteChildren = document.getElementById('silhouette').innerHTML.length > 50;
    document.body.insertAdjacentHTML('beforeend', '<pre id="out">' + JSON.stringify(out) + '</pre>'); }, 300);
}, 400);
</script>"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    edge = next((e for e in EDGES if Path(e).exists()), None)
    if not edge:
        sys.exit("Microsoft Edge not found: skipped")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', "<style>" + (WEB / "style.css").read_text(encoding="utf-8") + "</style>")
    html = html.replace('<script src="/static/app.js"></script>', MOCKS + "<script>" + (WEB / "app.js").read_text(encoding="utf-8") + "</script>" + TESTS)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.html"
        f.write_text(html, encoding="utf-8")
        dom = subprocess.run([edge, "--headless", "--disable-gpu", "--dump-dom", "--virtual-time-budget=4000", f.as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=60).stdout
    m = re.search(r'<pre id="out">({.*?})</pre>', dom, re.S)
    if not m:
        sys.exit("the page code did not finish (JS error?)")
    import html as h
    out = json.loads(h.unescape(m.group(1)))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = (out["green"]["startDisabled"] is False and out["green"]["boxOk"] and out["green"]["msg"] == "تمام، ابقَ هيك" and out["green"]["hearts"] == "♥♥♡"
          and out["red"]["startDisabled"] and out["red"]["boxBad"] and out["red"]["msg"] == "قرّب شوي"
          and out["countdown"]["overlayHidden"] is False and out["countdown"]["text"] == "3" and out["countdown"]["startDisabled"]
          and out["recording"]["recHidden"] is False and out["recording"]["fill"].startswith("4") and out["recording"]["overlay"] == "ابدأ!"
          and out["evaluating"]["overlay"] == "انتهى!" and out["evaluating"]["recHidden"]
          and out["result"]["stars"] == "★★☆" and out["result"]["diagRows"] == 9 and out["handout"]["msg"] == "يدك برا الصورة!" and out["handout"]["boxClass"]
          and out["invalid"]["stars"] == "⚠" and "برا الصورة" in out["invalid"]["text"] and "28.5" in out["result"]["diagText"]
          and out["notice"]["hidden"] is False and out["end"]["endHidden"] is False and out["end"]["startHidden"] is True
          and "skeleton" in out["reference"]["info"] or "هيكل" in out["reference"]["info"])
    print("UI CHECK:", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
