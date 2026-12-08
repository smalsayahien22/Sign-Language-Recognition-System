"use strict";
const $ = (id) => document.getElementById(id);
let ws = null, hadRound = false, cfg = null, prev = { phase: "idle", count: null, word: null };
const worldNames = {};

// ------------------------------------------------------------------ sounds (WebAudio, no files)
let audio = null;
function beep(freq, ms, vol = 0.15) {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = freq; g.gain.value = vol;
    o.connect(g); g.connect(audio.destination); o.start(); o.stop(audio.currentTime + ms / 1000);
  } catch (e) { /* no sound is not an error */ }
}

// ------------------------------------------------------------------ connection
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = async () => { $("conn").textContent = "متصل"; $("conn").className = "on"; cfg = await (await fetch("/api/config")).json(); drawSilhouette(); loadWorlds(); };
  ws.onclose = () => { $("conn").textContent = "غير متصل"; $("conn").className = "off"; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "tick") { if (m.frame) $("cam").src = "data:image/jpeg;base64," + m.frame; render(m.state); }
    else if (m.type === "result") showResult(m.result);
    else if (m.type === "error") alert(m.message);
  };
}
const send = (o) => ws && ws.readyState === 1 && ws.send(JSON.stringify(o));

async function loadWorlds() {
  const worlds = await (await fetch("/api/worlds")).json();
  const box = $("worlds");
  box.innerHTML = "";
  for (const w of worlds) {
    worldNames[w.id] = w.name_ar;
    const d = document.createElement("div");
    d.className = "world" + (w.unlocked ? "" : " locked");
    const stars = w.words.reduce((s, x) => s + x.best_stars, 0);
    d.innerHTML = `<div class="name">${w.name_ar}</div><div class="meta">${w.words.length} كلمة · أُنجز ${Math.round(w.completion * 100)}% · ${stars} ★${w.unlocked ? "" : " · مقفل"}</div>`;
    if (w.unlocked) d.onclick = () => { $("result").hidden = true; send({ cmd: "select_world", world: w.id }); };
    box.appendChild(d);
  }
}

// ------------------------------------------------------------------ position box: silhouette (head and shoulders to take)
function drawSilhouette() {
  if (!cfg) return;
  const s = cfg.silhouette, img = $("cam"), W = img.clientWidth, H = img.clientHeight, svg = $("silhouette");
  const sw = s.shoulder_width_h * H, x = s.cx * W, y = s.cy * H;
  const hx = x + s.nose_dx_sw * sw, hy = y + s.nose_dy_sw * sw - 0.04 * sw;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = `<g fill="none" stroke="rgba(255,255,255,.75)" stroke-width="3" stroke-dasharray="8 6">
    <ellipse cx="${hx}" cy="${hy}" rx="${0.20 * sw}" ry="${0.28 * sw}"/>
    <polyline points="${x - 0.62 * sw},${y + 0.55 * sw} ${x - 0.5 * sw},${y} ${x - 0.12 * sw},${y - 0.04 * sw} ${x + 0.12 * sw},${y - 0.04 * sw} ${x + 0.5 * sw},${y} ${x + 0.62 * sw},${y + 0.55 * sw}"/>
  </g>`;
}
window.addEventListener("resize", drawSilhouette);

// ------------------------------------------------------------------ state -> page
function render(s) {
  $("total").textContent = s.total_points;
  const r = s.round;
  $("screen-worlds").hidden = !!r;
  $("screen-play").hidden = !r;
  $("diag").textContent = `الكاميرا: ${s.camera || "?"} · ${s.camera_fps} إطار/ث` + (s.error ? ` · ${s.error}` : "");
  if (!r) { if (hadRound || !$("worlds").children.length) loadWorlds(); hadRound = false; prev.word = null; return; }
  hadRound = true;
  $("hearts").textContent = "♥".repeat(r.hearts) + "♡".repeat(r.max_hearts - r.hearts);
  $("points").textContent = r.points;
  $("progress").textContent = `${r.progress[0]}/${r.progress[1]}`;
  $("world-name").textContent = worldNames[r.world] || "";
  if (r.word) {
    $("word").textContent = r.word.ar; $("word-en").textContent = r.word.en; $("challenge").hidden = !r.word.challenge;
    if (prev.word !== r.word.id) { prev.word = r.word.id; loadReference(r.word.id); }
  }
  const running = ["countdown", "recording", "evaluating"].includes(s.phase);

  // the position box: red/green frame + Arabic message
  const box = $("cam-box");
  box.classList.toggle("ok", s.ready.ok);
  box.classList.toggle("bad", !s.ready.ok);
  box.classList.toggle("rec", s.phase === "recording");
  $("pos-msg").textContent = s.phase === "recording" ? (s.hand_out ? "يدك برا الصورة!" : "") : s.ready.message;
  box.classList.toggle("handout", !!s.hand_out);
  $("start").disabled = running || r.status !== "playing" || !s.ready.ok;
  $("start").hidden = r.status !== "playing";
  $("start").textContent = s.phase === "result" ? "حاول مرة ثانية / التالي" : "ابدأ";
  $("notice").hidden = !s.notice; $("notice").textContent = s.notice || "";

  // countdown 3-2-1, start / end signals, recording indicator
  const ov = $("overlay");
  if (s.phase === "countdown") {
    const n = Math.max(1, Math.ceil(s.time_left));
    ov.hidden = false; ov.className = "overlay"; ov.textContent = n;
    if (prev.count !== n) { beep(660, 120); prev.count = n; }
  } else if (s.phase === "recording" && prev.phase !== "recording") {
    ov.hidden = false; ov.className = "overlay go"; ov.textContent = "ابدأ!"; beep(1100, 350, 0.2);
    setTimeout(() => { if (ov.classList.contains("go")) ov.hidden = true; }, 900);
  } else if (s.phase === "evaluating" && prev.phase === "recording") {
    ov.hidden = false; ov.className = "overlay stop"; ov.textContent = "انتهى!"; beep(440, 400, 0.2);
    setTimeout(() => { if (ov.classList.contains("stop")) ov.hidden = true; }, 900);
  } else if (!["recording", "evaluating"].includes(s.phase)) { ov.hidden = true; prev.count = null; }
  $("rec").hidden = s.phase !== "recording";
  $("rec-left").textContent = s.phase === "recording" ? Math.ceil(s.time_left) + " ث" : "";
  $("bar").hidden = s.phase !== "recording";
  $("bar-fill").style.width = s.phase === "recording" ? (100 * (1 - s.time_left / s.attempt_seconds)) + "%" : "0";
  prev.phase = s.phase;

  $("end").hidden = r.status === "playing";
  if (r.status !== "playing") $("end-text").textContent = r.status === "won" ? `أحسنت! أنهيت العالم بـ ${r.points} نقطة` : `انتهت القلوب. نقاطك ${r.points}`;
}

// ------------------------------------------------------------------ result + diagnostics panel
function showResult(res) {
  $("result").hidden = false;
  if (res.invalid) {            // a hand left the picture: not evaluated, no heart lost
    $("stars").textContent = "⚠";
    $("result-text").innerHTML = `<span class="res-bad">${res.message}</span>`;
    $("result-detail").textContent = "ما انخسر قلب. حاول مرة ثانية.";
  } else {
  $("stars").textContent = "★".repeat(res.stars) + "☆".repeat(3 - res.stars);
  $("result-text").innerHTML = res.success ? `<span class="res-ok">نجحت! +${res.points} نقطة</span>` : `<span class="res-bad">لم تنجح</span>`;
  const top = res.top3.map((t) => `${t.ar} ${(t.prob * 100).toFixed(0)}%`).join(" · ");
  let d = `رأى المودل: ${top || "—"}`;
  if (!res.success && res.nearest_wrong) d += ` — أقرب كلمة غلط: ${res.nearest_wrong.ar}`;
  if (!res.sign_found) d += " — لم تُكتشف إشارة بوضوح (ارفع يدك وحرّكها)";
  $("result-detail").textContent = d;
  }
  const g = res.diagnostics, row = (a, b) => `<tr><td>${a}</td><td>${b}</td></tr>`;
  $("diag-table").innerHTML =
    row("أعلى 3 توقعات", res.top3.map((t) => `${t.ar} (${(t.prob * 100).toFixed(1)}%)`).join("، ") || "—") +
    row("الفريمات (الإشارة / كل التسجيل)", `${g.segment_frames} / ${g.frames_recorded}`) +
    row("الـ fps (التسجيل / الكاميرا)", `${g.fps} / ${g.camera_fps}`) +
    row("كشف اليد اليسرى / اليمنى", `${g.hand_detection_left}% / ${g.hand_detection_right}%`) +
    row("الكتفان ظلّوا ظاهرين", `${g.shoulders_stayed_visible ? "نعم" : "لا"} (${g.shoulders_visible_pct}% من الفريمات)`) +
    row("اليد برا الصورة (من فريمات الإشارة)", `${g.hands_out_pct}%`) +
    row("sign_found (اكتُشفت إشارة)", g.sign_found ? "نعم" : "لا (استُخدم التسجيل كله)") +
    row("مستوى اليد المرفوعة", g.raise_level) +
    row("المحاولة محفوظة", res.saved_as || "—");
}

// ------------------------------------------------------------------ reference sign (video with blurred face / skeleton)
const ref = { mode: "video", frames: [], fps: 30, i: 0, timer: null, slow: false, word: null };
async function loadReference(word, mode = ref.mode) {
  ref.word = word; ref.mode = mode;
  $("ref-info").textContent = "جاري تحميل الإشارة المرجعية…";
  try {
    const r = await (await fetch(`/api/reference/${word}?mode=${mode}`)).json();
    if (ref.word !== word) return;                                     // the word changed meanwhile
    ref.frames = r.frames.map((b) => "data:image/jpeg;base64," + b); ref.fps = r.fps || 30;
    $("ref-info").textContent = r.mode === "none" ? "ما في إشارة مرجعية لهالكلمة" :
      (r.mode === "skeleton" ? "هيكل نقاط" + (r.fallback ? " (الفيديو غير متوفر، هيك استُخدم الهيكل)" : "") : "فيديو (الوجه مموّه تلقائياً)");
    $("ref-mode").textContent = r.mode === "video" ? "الهيكل بدل الفيديو" : "الفيديو بدل الهيكل";
    $("ref-mode").disabled = r.mode !== "skeleton" && !r.skeleton_available ? true : (r.mode === "skeleton" && !r.video_available);
    restartRef();
  } catch (e) { $("ref-info").textContent = "تعذّر تحميل الإشارة المرجعية"; }
}
function restartRef() {
  clearTimeout(ref.timer); ref.i = 0;
  const step = () => {
    if (!ref.frames.length) return;
    $("ref").src = ref.frames[ref.i];
    ref.i += 1;
    if (ref.i >= ref.frames.length) { ref.i = 0; ref.timer = setTimeout(step, 700 / (ref.slow ? 0.5 : 1)); return; }   // loops by itself
    ref.timer = setTimeout(step, 1000 / (ref.fps * (ref.slow ? 0.5 : 1)));
  };
  step();
}
$("ref-restart").onclick = restartRef;
$("ref-slow").onclick = () => { ref.slow = !ref.slow; $("ref-slow").classList.toggle("on", ref.slow); };
$("ref-mode").onclick = () => loadReference(ref.word, ref.mode === "video" ? "skeleton" : "video");

// ------------------------------------------------------------------ buttons
$("start").onclick = () => { $("result").hidden = true; send({ cmd: "start_attempt" }); };
$("back").onclick = () => { send({ cmd: "abandon" }); setTimeout(loadWorlds, 300); };
$("again").onclick = () => { $("result").hidden = true; send({ cmd: "restart" }); };
$("cam").addEventListener("load", drawSilhouette, { once: true });
connect();
