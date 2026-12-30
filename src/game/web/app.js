"use strict";
const $ = (id) => document.getElementById(id);
// no middle dot (U+00B7) in the texts: Baloo Bhaijaan 2 draws it like the Arabic-Indic digit zero "٠" (the result screen once read "world ٠")
let ws = null, cfg = null, worlds = [], lastState = null, lastRes = null, view = "home", selWorld = null;
let prev = { phase: "idle", count: null, word: null, hearts: null, roundKey: null };
let endTimer = null, endShown = false, dev = false;
let backTo = "levels", profilesData = null, learnWorld = null, learnWord = null;      // where the back button of the play screen goes; the profiles; the learning page
const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const ICON_STAR = '<path d="M12 2l2.9 6.3 6.9.7-5.2 4.6 1.5 6.8L12 17l-6.1 3.4 1.5-6.8L2.2 9l6.9-.7z"/>';
const HEART = '<path class="h-full" d="M12 21s-7.5-4.6-9.5-9.3C1 7.9 3.4 4.5 7 4.5c2 0 3.6 1.1 5 3 1.4-1.9 3-3 5-3 3.6 0 6 3.4 4.5 7.2C19.5 16.4 12 21 12 21z"/>';
const heartBroken = (cls) => `<path class="${cls}" d="M11 7l-1.4 3.4 2.4 1.6-1.5 4L11.6 20C8.6 18 3.8 14.6 2.5 11.7 1 7.9 3.4 4.5 7 4.5c1.6 0 2.9.8 4 2.5z"/><path class="${cls}" d="M13.2 7.2C14.3 5.4 15.5 4.5 17 4.5c3.6 0 6 3.4 4.5 7.2-1.2 2.9-5.6 6.1-8.6 8.1l1.3-4.3-2.4-1.7z"/>`;
const LOCK = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-label="مقفول"><path d="M7 10V7a5 5 0 0 1 10 0v3h1a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1zm2 0h6V7a3 3 0 0 0-6 0z"/></svg>';
const star = (size, on, extra = "") => `<svg ${extra} class="${on ? "st-on" : "st-off"}" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true"><g>${ICON_STAR}</g></svg>`;

// ------------------------------------------------------------------ Arabic numbers and dates
// the counted noun follows the number: 1 = singular, 2 = dual, 3-10 = plural, 11 and more = singular again ("3 كلمات"، "11 كلمة")
const FORMS = { sign: ["إشارة", "إشارتان", "إشارات"], word: ["كلمة", "كلمتان", "كلمات"], attempt: ["محاولة", "محاولتان", "محاولات"], point: ["نقطة", "نقطتان", "نقاط"], star: ["نجمة", "نجمتان", "نجوم"],
                heart: ["قلب", "قلبان", "قلوب"], second: ["ثانية", "ثانيتان", "ثوانٍ"], day: ["يوم", "يومان", "أيام"] };
function count(n, kind) {
  const [one, two, many] = FORMS[kind]; n = Number(n);
  if (n === 1) return one;
  if (n === 2) return two;
  return n >= 0 && n <= 10 ? `${n} ${many}` : `${n} ${one}`;
}
const MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"];
const dmy = (day) => { const [, m, d] = day.split("-"); return `${Number(d)} ${MONTHS[Number(m) - 1]}`; };         // "2026-12-03" -> "3 ديسمبر"
// an age range such as 18-30 is drawn left to right inside the Arabic line (otherwise it shows as "30-18")
const rangeSafe = (label) => (/^\d+[\u200e]?[\u2013-][\u200e]?\d+$/.test(label) ? `<bdi dir="ltr">${label.replace(/\u200e/g, "")}</bdi>` : esc(label));

// ------------------------------------------------------------------ sounds (short local files, mute button)
const SOUND_FILES = { tick: "tick", start: "start", stop: "stop", success: "success", heart: "heart_break", level: "level_complete" };
const sounds = {};
for (const [k, f] of Object.entries(SOUND_FILES)) { const a = new Audio(`/static/sounds/${f}.wav`); a.preload = "auto"; sounds[k] = a; }
let muted = localStorage.getItem("isharati_muted") === "1";
function play(name) {
  if (muted || !sounds[name]) return;
  try { const a = sounds[name]; a.currentTime = 0; const p = a.play(); if (p && p.catch) p.catch(() => {}); } catch (e) { /* no sound is not an error */ }
}
function drawMute() {
  $("mute").innerHTML = muted
    ? '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M16 9l5 6M21 9l-5 6"/></svg>'
    : '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg>';
  $("mute").setAttribute("aria-label", muted ? "تشغيل الصوت" : "كتم الصوت");
}
$("mute").onclick = () => { muted = !muted; localStorage.setItem("isharati_muted", muted ? "1" : "0"); drawMute(); };
drawMute();

// ------------------------------------------------------------------ connection
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = async () => { $("conn").className = "conn on"; cfg = await (await fetch("/api/config")).json(); drawSilhouette(); loadWorlds(); loadProfiles(); };
  ws.onclose = () => { $("conn").className = "conn off"; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "tick") {
      if (m.frame) { const src = "data:image/jpeg;base64," + m.frame; $("cam").src = src; if (!$("calib").hidden) $("calib-cam").src = src; if (view === "free") $("free-cam").src = src; }
      render(m.state);
    }
    else if (m.type === "result") showResult(m.result);
    else if (m.type === "error") alert(m.message);
  };
}
const send = (o) => ws && ws.readyState === 1 && ws.send(JSON.stringify(o));

// ------------------------------------------------------------------ screens
function show(name) {
  for (const s of ["home", "levels", "play", "result", "who", "profile", "learn", "progress", "free"]) $("screen-" + s).hidden = s !== name;
}
async function loadWorlds() {
  worlds = await (await fetch("/api/worlds")).json();
  if (!selWorld || !worlds.some((w) => w.id === selWorld)) selWorld = (worlds.find((w) => w.unlocked && w.completion < 0.999) || worlds.find((w) => w.unlocked) || worlds[0] || {}).id;
  const stars = worlds.reduce((s, w) => s + w.words.reduce((a, x) => a + x.best_stars, 0), 0);
  $("home-stars").textContent = count(stars, "star");
  drawLevels();
}
const worldById = (id) => worlds.find((w) => w.id === id);
const worldNumber = (w) => (w && w.number) || (w ? worlds.indexOf(w) + 1 : 0);          // the number comes from the server (position in game_config.json)
const doneWords = (w) => w.words.filter((x) => x.best_stars > 0).length;

function drawLevels() {
  const chips = $("world-chips");
  chips.innerHTML = "";
  worlds.forEach((w, i) => {
    const b = document.createElement("button");
    const done = w.completion >= 0.999;
    b.className = "wchip btn3d" + (w.id === selWorld ? " sel" : done ? " done" : "") + (w.unlocked ? "" : " locked");
    b.textContent = `${worldNumber(w)}. ${w.name_ar}` + (done ? " ✓" : "");
    if (!done && !w.unlocked) b.insertAdjacentHTML("beforeend", LOCK);                          // a lock drawn in the text colour (an emoji would bring its own colours)
    b.onclick = () => { selWorld = w.id; drawLevels(); };
    chips.appendChild(b);
  });
  const w = worldById(selWorld);
  if (!w) return;
  const n = w.words.length, d = doneWords(w), st = w.words.reduce((a, x) => a + x.best_stars, 0), isS = w.kind === "sentences";
  $("world-banner").innerHTML = `<div><span class="small-t">العالم ${worldNumber(w)}${w.unlocked ? "" : " – مقفول"}</span><span class="big-t">${w.name_ar}</span></div>
    <div class="wstats"><div><b>${d}/${n}</b>${isS ? "جمل" : "كلمات"}</div><div><b>${st}/${3 * n}</b>نجوم</div></div>`;
  $("sent-tools").hidden = !isS;
  if (isS) $("sent-tools").querySelector(".sent-rule").textContent = w.mode === "continuous" ? 'نزّل إيديك لحظة بين كل كلمة.' : 'نافذة لكل كلمة: استنّى "ابدأ!" و"الكلمة الجاية".';
  $("rec-mode").classList.toggle("on", recMode); $("rec-mode").setAttribute("aria-pressed", recMode ? "true" : "false");
  $("rec-mode").textContent = recMode ? "شغّال" : "مطفي"; $("rec-mode-tag").hidden = !(isS && recMode);
  const path = $("path");
  path.innerHTML = "";
  const inner = document.createElement("div");
  inner.className = "path-inner";
  inner.innerHTML = '<svg class="path-svg" aria-hidden="true"></svg>' + (w.unlocked ? "" : '<div class="lock-note">هالعالم مقفول: خلّص العالم اللي قبله بنسبة كافية لتفتحه.</div>');
  path.appendChild(inner);
  const cur = w.words.findIndex((x) => x.best_stars === 0);
  const PER = 5;
  for (let r = 0; r * PER < n; r++) {
    const row = document.createElement("div");
    row.className = "prow";
    if (r % 2) row.style.flexDirection = "row-reverse";
    w.words.slice(r * PER, (r + 1) * PER).forEach((x, j) => {
      const i = r * PER + j, isDone = x.best_stars > 0, isCur = i === cur;
      const nd = document.createElement("button");
      nd.className = "node" + (isDone ? " done" : isCur ? " cur" : "") + (isS ? " sentence" : "");
      nd.disabled = !w.unlocked;
      nd.setAttribute("aria-label", x.ar + (isDone ? "، مكتملة" : isCur ? "، الكلمة الحالية" : ""));
      const icon = isDone ? '<path d="M9.5 16.2 5.3 12l-1.4 1.4 5.6 5.6L20.1 8.4 18.7 7z"/>'
        : isCur ? '<path d="M17 5v14L6 12z"/>'
        : '<path d="M7 10V7a5 5 0 0 1 10 0v3h1a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1zm2 0h6V7a3 3 0 0 0-6 0z"/>';
      nd.innerHTML = (isCur && w.unlocked ? '<span class="start-bubble">ابدأ!</span>' : "") +
        (x.challenge ? '<svg class="flame-s" width="22" height="22" viewBox="0 0 24 24" aria-label="كلمة تحدّي: نقاطها ×2"><title>كلمة تحدّي: نقاطها ×2</title><path class="flame-i" d="M12 2c1 4 6 6 6 12a6 6 0 0 1-12 0c0-3 2-5 3-7 1 2 2 3 3 3 0-3-1-5 0-8z"/></svg>' : "") +
        `<span class="circ"><svg width="34" height="34" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${icon}</svg></span><span class="wlabel">${x.ar}</span>` +
        `<span class="nstars">${isDone ? "★".repeat(x.best_stars) + "☆".repeat(3 - x.best_stars) : ""}</span>`;
      nd.onclick = () => (isS && recMode ? startRecord(x.id) : startWorld(w));
      row.appendChild(nd);
    });
    inner.appendChild(row);
  }
  requestAnimationFrame(() => { drawPathLine(); focusCurrentNode(); });
}
// the dotted line through the nodes: straight inside a row, a curve that bulges outward where it goes to the next row (like the approved design)
function pathD(points, width, bulge = 64) {
  if (!points.length) return "";
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    if (Math.abs(a.y - b.y) < 40) d += ` L ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    else {
      const side = (a.x + b.x) / 2 > width / 2 ? 1 : -1;                       // the turn is on the side where the row ends
      const out = Math.min(bulge, Math.max(width / 2 - Math.abs((a.x + b.x) / 2 - width / 2) - 8, 24)) * side;
      d += ` C ${(a.x + out).toFixed(1)} ${a.y.toFixed(1)}, ${(b.x + out).toFixed(1)} ${b.y.toFixed(1)}, ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    }
  }
  return d;
}
function drawPathLine() {
  const inner = document.querySelector(".path-inner");
  if (!inner) return;
  const svg = inner.querySelector(".path-svg"), base = inner.getBoundingClientRect();
  const pts = [...inner.querySelectorAll(".node .circ")].map((c) => { const r = c.getBoundingClientRect(); return { x: r.left - base.left + r.width / 2, y: r.top - base.top + r.height / 2 }; });
  svg.setAttribute("width", base.width); svg.setAttribute("height", base.height); svg.setAttribute("viewBox", `0 0 ${base.width} ${base.height}`);
  svg.innerHTML = pts.length > 1 ? `<path class="path-line" d="${pathD(pts, base.width)}"/>` : "";
}
// the current word is brought into the middle of the map (a big world scrolls inside the map, the chips and the banner stay)
function focusCurrentNode() {
  const path = $("path"), cur = path.querySelector(".node.cur");
  if (!cur) { path.scrollTop = 0; return; }
  const c = cur.querySelector(".circ").getBoundingClientRect(), p = path.getBoundingClientRect();
  path.scrollTop = Math.max(0, path.scrollTop + (c.top - p.top) - (p.height / 2 - c.height / 2));
}
window.addEventListener("resize", drawPathLine);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(drawPathLine);
function startWorld(w) { if (!w.unlocked) return; endShown = false; backTo = "levels"; lastRes = null; send({ cmd: "select_world", world: w.id }); }
let recMode = false;                                                 // the sentences world in "recording for the measurement" mode: a tap on a sentence records it
function startRecord(sid) { endShown = false; backTo = "levels"; lastRes = null; $("banner").hidden = true; send({ cmd: "start_record", sentence: sid }); }
$("rec-mode").onclick = () => { recMode = !recMode; drawLevels(); };       // (the button is in the settings, "متقدّم")

$("go-levels").onclick = () => { view = "levels"; loadWorlds(); render(lastState); };
$("levels-back").onclick = () => { view = "home"; render(lastState); };

// ------------------------------------------------------------------ position box: silhouette (head and shoulders to take)
function drawSilhouette() { drawSil("cam-box", "silhouette"); drawSil("free-box", "free-silhouette"); }
function drawSil(boxId, svgId) {
  if (!cfg) return;
  const s = cfg.silhouette, box = $(boxId), W = box.clientWidth, H = box.clientHeight, svg = $(svgId);
  if (!W || !H) return;
  const sw = s.shoulder_width_h * H, x = s.cx * W, y = s.cy * H;
  const hx = x + s.nose_dx_sw * sw, hy = y + s.nose_dy_sw * sw - 0.04 * sw;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = `<g fill="none" stroke="rgba(255,255,255,.75)" stroke-width="3" stroke-dasharray="8 6">
    <ellipse cx="${hx}" cy="${hy}" rx="${0.20 * sw}" ry="${0.28 * sw}"/>
    <polyline points="${x - 0.62 * sw},${y + 0.55 * sw} ${x - 0.5 * sw},${y} ${x - 0.12 * sw},${y - 0.04 * sw} ${x + 0.12 * sw},${y - 0.04 * sw} ${x + 0.5 * sw},${y} ${x + 0.62 * sw},${y + 0.55 * sw}"/>
  </g>`;
}
window.addEventListener("resize", drawSilhouette);
if (window.ResizeObserver) { const ro = new ResizeObserver(drawSilhouette); ro.observe($("cam-box")); ro.observe($("free-box")); }

// ------------------------------------------------------------------ hearts / progress segments
function drawHearts(r) {
  const key = `${r.hearts}/${r.max_hearts}`;
  if (prev.hearts === key) return;
  const broke = prev.hearts !== null && Number(prev.hearts.split("/")[0]) > r.hearts;
  prev.hearts = key;
  let h = "";
  for (let i = 0; i < r.max_hearts; i++) {
    const full = i < r.hearts;
    h += `<svg ${!full && broke && i === r.hearts && !reduced ? 'class="soft-drop"' : ""} width="30" height="30" viewBox="0 0 24 24" aria-hidden="true">${full ? HEART : heartBroken("h-lost")}</svg>`;
  }
  $("hearts").innerHTML = h;
  $("hearts").setAttribute("aria-label", `باقي ${count(r.hearts, "heart")} من ${r.max_hearts}`);
}
function drawSegments(r) {
  const [done, total] = r.progress;
  $("segments").innerHTML = Array.from({ length: total }, (_, i) => `<i class="${i < done ? "done" : i === done && r.status === "playing" ? "cur" : ""}"></i>`).join("");
  $("segments").setAttribute("aria-label", `الكلمة ${Math.min(done + 1, total)} من ${total}`);
}

// ------------------------------------------------------------------ state -> page
function render(s) {
  if (!s) { show(view); return; }
  lastState = s;
  if (Speech.blocked()) { if (!prev.muted) Speech.stop(); prev.muted = true; } else prev.muted = false;
  if (view === "free") drawFree(s);
  const pts = s.total_points;
  $("who-chip").hidden = !s.profile; $("who-name").textContent = s.profile ? s.profile.name : "";
  if (s.profiles_enabled && !s.profile && profilesData && !["who", "profile"].includes(view)) routeProfile();       // no player chosen: the registration / "who plays" screen
  $("home-points").textContent = count(pts, "point"); $("levels-points").textContent = pts;
  $("diag").textContent = `الكاميرا: ${s.camera || "?"} – ${s.camera_fps} إطار/ث (معالجة ${s.proc_fps}) – سطوع ${s.luma}` + (s.gain > 1.05 ? ` (تصحيح ×${s.gain})` : "") + ` – ${s.camera_name || "?"} – الكاميرا الخام: ${rawCameraText(s.camera_profile)}` + (s.error ? ` – ${s.error}` : "");
  drawSettings(s);
  const r = s.round;
  if (!r) {
    $("sent-cam").hidden = true; $("sent-words").hidden = true; $("sent-ordered").hidden = true; prev.autoKey = null; sentRefFor = null;
    clearTimeout(endTimer); endTimer = null; endShown = false; prev.word = null; prev.hearts = null; prev.roundKey = null;
    if (view === "play" || view === "result") {
      view = backTo;
      if (view === "levels") loadWorlds(); else if (view === "learn") { placeRef("learn"); drawLearn(); }
    }
    show(view); prev.view = view; return;
  }
  // a round is on: the play screen, then (after a short pause to see the last banner) the result screen
  const key = r.world + ":" + r.attempts;
  if (r.status === "playing") { view = "play"; endShown = false; clearTimeout(endTimer); endTimer = null; }
  else if (!endShown && !endTimer && !(view === "result")) {
    view = "play";
    endTimer = setTimeout(() => { endTimer = null; endShown = true; view = "result"; drawResult(lastState.round); show("result"); }, 2600);
  }
  if (view === "result" && r.status === "playing") view = "play";
  prev.roundKey = key;
  show(view);
  if (view === "play" && prev.view !== "play") { placeRef("play"); drawSilhouette(); }
  $("screen-play").classList.toggle("practice", !!r.practice); $("practice-tag").hidden = !r.practice; drawPracticeNav(s, r);
  $("practice-tag").textContent = r.record ? "وضع التسجيل للقياس: بدون قلوب ولا نقاط" : "تدريب حر: بدون قلوب ولا نقاط";
  prev.view = view;
  if (view === "result") return;

  drawHearts(r); drawSegments(r);
  $("points").textContent = r.points;
  const isSent = r.kind === "sentences" && !!r.sentence;
  $("screen-play").classList.toggle("sentence", isSent);
  $("word-label").textContent = isSent ? "اعمل الجملة" : "اعمل إشارة";
  if (r.word) {
    $("word").textContent = r.word.ar; $("challenge").hidden = !r.word.challenge;
    if (!isSent) { $("ref-word").textContent = r.word.ar; if (prev.word !== r.word.id) { prev.word = r.word.id; loadReference(r.word.id); autoSpeak("w:" + r.word.id + ":" + r.attempts, () => Speech.speakWord(r.word)); } }
  }
  $("word-speak").disabled = Speech.blocked();
  const running = ["countdown", "recording", "evaluating"].includes(s.phase);
  drawSentence(s, r);
  $("sent-cam").hidden = !isSent; if (isSent) $("sent-cam").textContent = camLine(s);

  // the position box: red/green frame + Arabic message
  const box = $("cam-box");
  box.classList.toggle("ok", s.ready.ok);
  box.classList.toggle("bad", !s.ready.ok);
  box.classList.toggle("recording", s.phase === "recording");              // (not "rec": that is the class of the red recording label)
  box.classList.toggle("handout", !!s.hand_out);
  const pm = $("pos-msg");
  pm.textContent = s.phase === "recording" ? (s.hand_out ? "يدك برا الصورة!" : "") : running ? "" : s.ready.message;
  pm.className = "pos-msg" + (s.ready.ok && !s.hand_out ? " ok" : "");
  const st = $("start"), lv = s.sentence_live;
  const finishing = isSent && s.phase === "recording" && !!lv && lv.can_finish;          // while a sentence is recorded the button ends it
  st.disabled = finishing ? false : running || r.status !== "playing" || !s.ready.ok;
  st.hidden = r.status !== "playing";
  const passed = !r.practice && s.phase === "result" && lastRes && lastRes.success;
  st.classList.toggle("next", !!passed);
  st.textContent = isSent && s.phase === "recording" && lv && lv.gap ? "استنّى الكلمة الجاية" : finishing ? (lv.mode === "word_by_word" ? "خلصت الكلمة" : "خلصت") : passed ? (isSent ? "الجملة التالية" : "الكلمة التالية")
    : s.phase === "result" ? (r.record ? "سجّل مرة ثانية" : r.practice ? "جرّب مرة ثانية" : "حاول مرة ثانية")
    : isSent ? (r.record ? "ابدأ التسجيل" : s.sentence_mode === "continuous" ? `ابدأ (لحد ${count(s.attempt_seconds, "second")})` : `ابدأ (${count(s.attempt_seconds, "second")} لكل كلمة)`) : `ابدأ (${count(s.attempt_seconds, "second")})`;
  $("notice").hidden = !s.notice; $("notice").textContent = s.notice || "";
  if (running) $("banner").hidden = true;
  $("judge").hidden = s.phase !== "evaluating";

  // countdown 3-2-1 (beating circle), start / end signals, recording indicator
  const ov = $("overlay");
  const gapNow = isSent && s.phase === "recording" && !!lv && lv.gap;                                    // word by word: the pause before the next word
  if (gapNow) {
    const n = Math.max(1, Math.ceil(lv.gap_left || 1)), nextW = r.sentence.words[Math.min(lv.current, r.sentence.words.length) - 1];
    ov.hidden = false; ov.dataset.k = "gap";
    if (prev.gapKey !== `${lv.current}:${n}`) { ov.innerHTML = `<span class="cd-next">الكلمة الجاية: <b>${esc(nextW ? nextW.ar : "")}</b></span><span class="cd">${n}</span>`; play("tick"); prev.gapKey = `${lv.current}:${n}`; }
    prev.inGap = true;
  } else if (isSent && s.phase === "recording" && prev.inGap) {
    prev.inGap = false; prev.gapKey = null;
    ov.hidden = false; ov.innerHTML = '<span class="cd go">ابدأ!</span>'; ov.dataset.k = "go"; play("start");
    setTimeout(() => { if (ov.dataset.k === "go") ov.hidden = true; }, 900);
  } else if (s.phase === "countdown") {
    prev.inGap = false; prev.gapKey = null;
    const n = Math.max(1, Math.ceil(s.time_left));
    ov.hidden = false;
    if (prev.count !== n) { ov.innerHTML = `<span class="cd">${n}</span>`; play("tick"); prev.count = n; }
  } else if (s.phase === "recording" && prev.phase !== "recording") {
    ov.hidden = false; ov.innerHTML = '<span class="cd go">ابدأ!</span>'; ov.dataset.k = "go"; play("start");
    setTimeout(() => { if (ov.dataset.k === "go") ov.hidden = true; }, 900);
  } else if (s.phase === "evaluating" && prev.phase === "recording") {
    ov.hidden = true; ov.dataset.k = ""; play("stop");
  } else if (!["recording", "evaluating"].includes(s.phase)) { ov.hidden = true; ov.dataset.k = ""; prev.count = null; }
  $("rec").hidden = s.phase !== "recording";
  $("rec-left").textContent = s.phase === "recording" ? Math.ceil(s.time_left) + " ث" : "";
  $("bar").hidden = s.phase !== "recording";
  $("bar-fill").style.width = s.phase === "recording" ? (100 * (1 - s.time_left / s.attempt_seconds)) + "%" : "0";
  prev.phase = s.phase;
}

// ------------------------------------------------------------------ preview mode, camera calibration, settings
const camLine = (s) => `الكاميرا: ${s.camera_name || "؟"}${s.camera ? " (" + s.camera + ")" : ""} – ${s.camera_profile && s.camera_profile.known ? (s.camera_profile.calibrated ? "معايَرة" : "المعايرة متخطّاة") : "غير معايَرة"}`;
const rawCameraText = (p) => (!p || p.raw_mirrored === null || p.raw_mirrored === undefined ? "غير معايَرة" : p.raw_mirrored ? "معكوسة" : "طبيعية");
function drawSettings(s) {
  const mirror = s.preview !== "normal";
  $("pv-mirror").classList.toggle("on", mirror); $("pv-normal").classList.toggle("on", !mirror);
  $("as-on").classList.toggle("on", !!s.auto_speak); $("as-off").classList.toggle("on", !s.auto_speak);
  const ai = s.ai_order || { enabled: false, available: false, model: "" };
  $("ai-on").classList.toggle("on", !!ai.enabled); $("ai-off").classList.toggle("on", !ai.enabled);
  $("ai-note").textContent = ai.available === null ? "عم نفحص Ollama…" : ai.available ? `متوفر (${ai.model})` : "غير متوفر";
  const wbw = s.sentence_mode !== "continuous";
  $("sm-word").classList.toggle("on", wbw); $("sm-cont").classList.toggle("on", !wbw);
  const p = s.camera_profile || {};
  $("cal-status").textContent = `الكاميرا الخام: ${rawCameraText(p)}` + (p.input_flipped ? " – بنعكسها قبل المودل" : "");
  if (prev.refFlip !== undefined && prev.refFlip !== s.ref_flip && ref.word) loadReference(ref.word);    // the reference follows the preview
  prev.refFlip = s.ref_flip;
  drawCameras(s);
  const c = s.calibration || {};
  const box = $("calib");
  if (c.show && box.hidden) { box.hidden = false; $("calib-cam").src = $("cam").src; if (!$("settings").hidden) $("settings").hidden = true; }
  if (!c.show && !box.hidden) box.hidden = true;
  if (c.show) {
    const done = c.stage === "done";
    $("calib-fill").style.width = Math.round(100 * (c.progress || 0)) + "%";
    $("calib-msg").textContent = c.message || ""; $("calib-msg").classList.toggle("done", done);
    $("calib-skip").hidden = done; $("calib-ok").hidden = !done;
  }
}
const camBadge = (b) => (b === true ? "مدمجة" : b === false ? "خارجية" : "");
const camReason = { cli: "من الأمر --camera", saved: "اختيارك المحفوظ", external: "اختارتها اللعبة: كاميرا خارجية", first: "أول كاميرا موجودة" };
function drawCameras(s) {
  const list = s.camera_list || [], key = JSON.stringify(list);
  if (prev.camKey !== key) {                                     // draw again only when the list changes
    prev.camKey = key;
    const box = $("cam-list");
    box.innerHTML = "";
    for (const c of list) {
      const b = document.createElement("button");
      b.className = "cam-item btn3d" + (c.active ? " on" : "");
      const n = document.createElement("span"), g = document.createElement("span");      // textContent: a camera name is never HTML
      n.textContent = (c.active ? "✓ " : "") + c.name; g.className = "badge"; g.textContent = camBadge(c.builtin);
      b.append(n, g);
      b.onclick = () => { if (!c.active) send({ cmd: "select_camera", name: c.name }); };
      box.appendChild(b);
    }
    if (!list.length) box.textContent = "ما انلقت كاميرات";
  }
  $("cam-note").textContent = (s.camera_reason ? (camReason[s.camera_reason] || "") : "") + (s.camera_missing ? ` – الكاميرا المحفوظة "${s.camera_missing}" مش موصولة` : "") + (list.length > 1 ? " – كاميرا جديدة = معايرة جديدة." : "");
  $("calib-camname").textContent = s.camera_name ? `الكاميرا: ${s.camera_name} (${s.camera || ""})` : "";
}
$("cam-refresh").onclick = () => send({ cmd: "refresh_cameras" });
$("as-on").onclick = () => send({ cmd: "set_auto_speak", on: true });
$("as-off").onclick = () => send({ cmd: "set_auto_speak", on: false });
$("ai-on").onclick = () => send({ cmd: "set_ai_order", on: true });
$("ai-off").onclick = () => send({ cmd: "set_ai_order", on: false });
$("sm-word").onclick = () => send({ cmd: "set_sentence_mode", mode: "word_by_word" });
$("sm-cont").onclick = () => send({ cmd: "set_sentence_mode", mode: "continuous" });
$("pv-mirror").onclick = () => send({ cmd: "set_preview", mode: "mirror" });
$("pv-normal").onclick = () => send({ cmd: "set_preview", mode: "normal" });
$("gear").onclick = () => { voiceNote(); $("settings").hidden = false; };
$("settings-close").onclick = () => { $("settings").hidden = true; };
$("recal").onclick = () => { send({ cmd: "start_calibration" }); $("settings").hidden = true; };
$("calib-skip").onclick = () => send({ cmd: "skip_calibration" });
$("calib-ok").onclick = () => { $("calib").hidden = true; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("settings").hidden = true; });

// ------------------------------------------------------------------ result of one attempt: banner + confetti + sounds
function confetti() {
  if (reduced) return;
  const css = getComputedStyle(document.documentElement), colors = ["--accent", "--primary", "--success", "--line"].map((v) => css.getPropertyValue(v).trim()), box = $("confetti");
  box.innerHTML = "";
  for (let i = 0; i < 8; i++) {
    const s = document.createElement("span");
    s.style.left = (8 + i * 12) + "%"; s.style.background = colors[i % 4]; s.style.animationDelay = (i % 4) * 0.1 + "s";
    box.appendChild(s);
  }
  setTimeout(() => { box.innerHTML = ""; }, 1800);
}
function showResult(res) {
  lastRes = res;
  const b = $("banner");
  b.hidden = false;
  if (res.invalid) {            // a hand left the picture: not evaluated, no heart lost
    b.className = "banner warn";
    b.innerHTML = `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><path class="ic-warn" d="M12 3 1.5 21h21z"/><path class="ic-warn-mark" d="M12 10v5M12 17.5v1"/></svg>
      <div><span class="bt">${res.message}</span><span class="bs">ما انخسر قلب. حاول مرة ثانية.</span></div>`;
  } else if (res.sentence) {       // a sentence: how many words were right (each word is shown under the camera)
    const d = res.sentence, ok = res.success, stars = `${"★".repeat(res.stars)}${"☆".repeat(3 - res.stars)}`;
    if (res.record) {
      b.className = "banner ok";
      b.innerHTML = `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><circle class="ic-ok" cx="12" cy="12" r="11"/><path class="ic-ok-mark" d="M7 12.5l3.2 3.2L17.5 8.5"/></svg>
        <div><span class="bt">انحفظ التسجيل</span><span class="bs">نقاط الجسم بدون صور. كشفنا ${count(d.n_segments, "sign")} لـ ${count(d.n, "word")}.</span></div>`;
    } else if (ok) {
      b.className = "banner ok";
      b.innerHTML = `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><circle class="ic-ok" cx="12" cy="12" r="11"/><path class="ic-ok-mark" d="M7 12.5l3.2 3.2L17.5 8.5"/></svg>
        <div><span class="bt">${d.all_ok ? "برافو! الجملة كلها صح" : `حلو! ${d.n_ok} من ${count(d.n, "word")} صح`}</span><span class="bs">${stars} – +${count(res.points, "point")}${d.bonus ? ` (مكافأة الجملة +${d.bonus})` : ""}</span></div>`;
      confetti(); play("success");
    } else {
      b.className = "banner bad";
      b.innerHTML = `<svg class="soft-drop" width="42" height="42" viewBox="0 0 24 24" aria-hidden="true">${heartBroken("h-full")}</svg>
        <div><span class="bt">كراك! انكسر قلب</span><span class="bs">${d.n_ok} من ${count(d.n, "word")} صح، ولازم ${d.need} على الأقل.${res.sign_found ? "" : " (ما انكشفت إشارة بوضوح: ارفع يدك وحرّكها)"}</span></div>`;
      play("heart");
    }
  } else if (res.practice) {      // free practice: no stars, no points, no heart
    const ok = res.success;
    b.className = "banner " + (ok ? "ok" : "warn");
    const near = !ok && res.nearest_wrong ? `حركتك كانت أقرب لإشارة "${esc(res.nearest_wrong.ar)}". شوف المرجع وجرّب كمان.` : "شوف المرجع وجرّب كمان.";
    b.innerHTML = ok ? `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><circle class="ic-ok" cx="12" cy="12" r="11"/><path class="ic-ok-mark" d="M7 12.5l3.2 3.2L17.5 8.5"/></svg>
      <div><span class="bt">برافو! إشارة صحيحة</span><span class="bs">تدريب حر: بدون نقاط</span></div>`
      : `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><circle class="ic-warn" cx="12" cy="12" r="11"/><path class="ic-warn-mark" d="M12 7v6M12 16v1"/></svg>
      <div><span class="bt">لسا مش تماماً</span><span class="bs">${near} (بدون قلوب)</span></div>`;
    if (ok) { confetti(); play("success"); }
  } else if (res.success) {
    b.className = "banner ok";
    b.innerHTML = `<svg width="42" height="42" viewBox="0 0 24 24" aria-hidden="true"><circle class="ic-ok" cx="12" cy="12" r="11"/><path class="ic-ok-mark" d="M7 12.5l3.2 3.2L17.5 8.5"/></svg>
      <div><span class="bt">برافو! إشارة صحيحة</span><span class="bs">${"★".repeat(res.stars)}${"☆".repeat(3 - res.stars)} – +${count(res.points, "point")}${res.challenge ? " (تحدّي ×2)" : ""}</span></div>`;
    confetti(); play("success");
  } else {
    const near = res.nearest_wrong ? `حركتك كانت أقرب لإشارة "${res.nearest_wrong.ar}". شوفها كمان مرة.` : "شوف الإشارة كمان مرة.";
    b.className = "banner bad";
    b.innerHTML = `<svg class="soft-drop" width="42" height="42" viewBox="0 0 24 24" aria-hidden="true">${heartBroken("h-full")}</svg>
      <div><span class="bt">كراك! انكسر قلب</span><span class="bs">${near}${res.sign_found ? "" : " (ما انكشفت إشارة بوضوح: ارفع يدك وحرّكها)"}</span></div>`;
    play("heart");
  }
  if (res.round && res.round.status === "won" && !res.practice) setTimeout(() => play("level"), 900);
  fillDiagnostics(res);
  if (lastState) render(lastState);
}

// ------------------------------------------------------------------ result screen (end of a round)
function drawResult(r) {
  let w = worldById(r.world);
  if (!w) { loadWorlds().then(() => { if (worldById(r.world) && view === "result") drawResult(r); }); w = { words: [], name_ar: "" }; }     // the worlds were not loaded yet: load them, draw again
  const n = w.words.length || r.progress[1] || 1, got = Object.values(r.stars).reduce((a, b) => a + b, 0);
  const won = r.status === "won", score = Math.round((100 * got) / (3 * n)), big = won ? Math.max(1, Math.round(got / n)) : Math.round(got / n);
  $("trophy").style.opacity = won ? 1 : 0.45;
  const num = worldNumber(w);
  $("res-world").innerHTML = `<span>${won ? "خلّصت" : "انتهت القلوب بـ"}</span> ${num ? `<span class="wpill">العالم ${num}</span>` : ""} <span class="wname"></span>`;
  $("res-world").querySelector(".wname").textContent = w.name_ar;                       // textContent: a name is never HTML
  $("res-stars").innerHTML = [0, 1, 2].map((i) => star(i === 1 ? 72 : 60, i < big, `style="animation-delay:${0.1 + 0.15 * i}s"`)).join("");
  $("res-stars").setAttribute("aria-label", `${big} من 3 نجوم`);
  $("res-score").textContent = score;
  $("res-score-note").textContent = `${got} من ${3 * n} نجمة (السكور = نسبة النجوم اللي كسبتها)`;
  $("res-title").textContent = score >= 90 ? "ممتاز!" : score >= 60 ? "شغل عظيم!" : won ? "كملت، وبتتحسّن!" : "جرّب مرة ثانية، بتقدر!";
  $("res-points").textContent = `${r.progress[0]} من ${count(n, "word")} – +${count(r.points, "point")}`;
  $("xp-fill").style.width = Math.round((100 * r.progress[0]) / n) + "%"; $("xp-fill").style.setProperty("--w", $("xp-fill").style.width);
  $("st-words").textContent = `${r.progress[0]}/${n}`;
  $("st-hearts").textContent = `${r.hearts}/${r.max_hearts}`;
  $("st-attempts").textContent = r.attempts;
  const failing = r.status === "lost" ? (w.words[r.progress[0]] || {}).id : null;
  $("res-words").innerHTML = w.words.map((x) => {
    const ok = r.stars[x.id] > 0, no = x.id === failing;
    return `<div class="rw ${ok ? "ok" : no ? "no" : "na"}"><span class="rw-w"><button type="button" class="btn3d btn-secondary mini-speak" data-id="${esc(x.id)}" aria-label="استمع: ${esc(x.ar)}">${SPK}</button><span>${x.ar}</span></span><span>${ok ? "✓" : no ? "✗" : "—"}</span></div>`;
  }).join("");
  $("res-words").querySelectorAll(".mini-speak").forEach((b) => { b.onclick = () => { const x = w.words.find((y) => y.id === b.dataset.id); if (x) { if (x.parts) Speech.speakSentence(x.parts, null); else Speech.speakWord(x); } }; });
  const isS = w.kind === "sentences";
  $("res-h").textContent = isS ? "جملك بهالعالم" : "كلماتك بهالعالم"; $("st-words-l").textContent = isS ? "جمل صح" : "كلمات صح";
  if (isS) { $("res-points").textContent = `${r.progress[0]} من ${n} جملة – +${count(r.points, "point")}`; $("res-score-note").textContent = `${got} من ${3 * n} نجمة (السكور = نسبة النجوم اللي كسبتها)`; }
  $("res-next").textContent = "رجوع للخريطة";
}
$("res-next").onclick = () => { send({ cmd: "abandon" }); view = "levels"; endShown = false; setTimeout(loadWorlds, 300); show("levels"); };
$("again").onclick = () => { endShown = false; view = "play"; $("banner").hidden = true; send({ cmd: "restart" }); };

// ------------------------------------------------------------------ diagnostics panel (hidden; Shift+D for the developer)
function orientationText(g) {
  if (!g.orientation_auto) return "تلقائي: مطفي (كما لُعبت)";
  const n = (x) => (x === null || x === undefined ? "—" : (x * 100).toFixed(1) + "%");
  const o = { asis: "كما لُعبت", mirror: "معكوسة", side: "كلمة جهة: كما لُعبت دائماً" }[g.orientation] || g.orientation;
  return `${o} (احتمال الكلمة: كما لُعبت ${n(g.p_as_played)}، معكوسة ${n(g.p_mirrored)})`;
}
function fillDiagnostics(res) {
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
    row("الكاميرا المستخدمة", `${g.camera_name || "؟"} – ${g.camera_size || "؟"}`) +
    row("الكاميرا الخام", (g.raw_camera === "mirrored" ? "معكوسة" : g.raw_camera === "normal" ? "طبيعية" : "غير معايَرة") + (g.input_flipped ? " (انعكست قبل MediaPipe)" : " (بدون عكس)")) +
    row("الاتجاه المستخدم", orientationText(g)) +
    row("المدة (فريمات الإشارة → الهدف)", g.duration_normalize ? `${g.segment_frames} → ${g.warped_to || "—"}` : `بدون توحيد (${g.segment_frames})`) +
    row("المحاولة محفوظة", res.saved_as || "—");
}
function setDev(on) {
  dev = on;
  $("diag-panel").hidden = !on || !lastRes;
  $("diag").hidden = !on;
}
document.addEventListener("keydown", (e) => { if (e.shiftKey && (e.key === "D" || e.key === "d")) { setDev(!dev); if (dev && lastRes) $("diag-panel").hidden = false; } });

// ------------------------------------------------------------------ reference sign (video with blurred face / skeleton)
// the video is the default when it exists (the face is blurred by the server), the skeleton is the alternative / the fallback.
// speeds 1x / 0.5x / 0.25x, restart, automatic loop, a progress bar with start and end marks, an inset that magnifies the hands, full screen.
const ref = { mode: "video", frames: [], zoom: [], fps: 30, i: 0, timer: null, speed: 1, word: null, playing: true, loop: true, zoomOn: true, hasVideo: false, kind: "video" };
const preloaded = [];                                                  // keeps the decoded pictures alive
async function preloadRef(urls) {
  preloaded.length = 0;
  await Promise.all(urls.map((u) => { const im = new Image(); im.src = u; preloaded.push(im); return im.decode ? im.decode().catch(() => {}) : Promise.resolve(); }));
}
async function loadReference(word, mode = ref.mode) {
  ref.word = word; ref.mode = mode;
  $("ref-info").textContent = "جاري تحميل الإشارة المرجعية…";
  try {
    const r = await (await fetch(`/api/reference/${word}/meta?mode=${mode}`)).json();
    if (ref.word !== word) return;                                     // the word changed meanwhile
    ref.frames = r.frames; ref.zoom = r.zoom_frames || []; ref.fps = r.fps || 30; ref.kind = r.mode;   // URLs of small JPEGs (data URLs in the checks)
    await preloadRef([...ref.frames, ...ref.zoom]);                   // all the pictures are in the browser before it plays: no flicker, no gaps
    if (ref.word !== word) return;
    $("ref-info").textContent = r.mode === "none" ? "ما في إشارة مرجعية لهالكلمة" :
      (r.mode === "skeleton" ? "هيكل نقاط" + (r.fallback ? " (الفيديو غير متوفر، هيك استُخدم الهيكل)" : "") : "فيديو (الوجه مموّه تلقائياً)");
    $("ref-mode").textContent = r.mode === "video" ? "الهيكل بدل الفيديو" : "الفيديو بدل الهيكل";
    $("ref-mode").disabled = r.mode !== "skeleton" && !r.skeleton_available ? true : (r.mode === "skeleton" && !r.video_available);
    $("ref-legend").hidden = r.mode !== "skeleton";
    restartRef();
  } catch (e) { $("ref-info").textContent = "تعذّر تحميل الإشارة المرجعية"; }
}
function showRefFrame(i) {
  const n = ref.frames.length;
  if (!n) return;
  ref.i = Math.max(0, Math.min(i, n - 1));
  $("ref").src = ref.frames[ref.i];
  const zoomOn = ref.zoomOn && ref.zoom.length === n;
  $("ref-zoombox").hidden = !zoomOn;
  if (zoomOn) $("ref-zoom").src = ref.zoom[ref.i];
  const pct = n > 1 ? Math.round((100 * ref.i) / (n - 1)) : 0;
  $("ref-fill").style.width = pct + "%"; $("ref-bar").setAttribute("aria-valuenow", pct);
  const atStart = ref.i === 0, atEnd = ref.i === n - 1;
  $("ref-start").classList.toggle("hit", atStart); $("ref-end").classList.toggle("hit", atEnd);
  const badge = $("ref-badge");
  badge.hidden = !(atStart || atEnd); badge.className = "ref-badge" + (atEnd ? " end" : ""); badge.textContent = atStart ? "بداية" : "نهاية";
}
function refTick() {
  clearTimeout(ref.timer);
  const n = ref.frames.length;
  if (!n || !ref.playing) return;
  showRefFrame(ref.i);
  if (ref.i < n - 1) { ref.timer = setTimeout(() => { ref.i += 1; refTick(); }, 1000 / (ref.fps * ref.speed)); return; }
  // the end: stay on the last frame for a moment, then the automatic loop starts again (or it stops)
  if (ref.loop) ref.timer = setTimeout(() => { ref.i = 0; refTick(); }, 900 / ref.speed);
  else { ref.playing = false; drawRefButtons(); }
}
function restartRef() { clearTimeout(ref.timer); ref.i = 0; ref.playing = true; drawRefButtons(); refTick(); }
function drawRefButtons() {
  $("ref-play").textContent = ref.playing ? "⏸ إيقاف" : "▶ شغّل";
  $("ref-loop").classList.toggle("on", ref.loop); $("ref-zoomtoggle").classList.toggle("on", ref.zoomOn);
  for (const [id, v] of [["sp-1", 1], ["sp-025", 0.25]]) $(id).classList.toggle("on", ref.speed === v);
  const slow = ref.speed !== 1;                                        // the visible switch: "عادي" or "بطيء", marked when slow
  $("sp-05").textContent = slow ? `السرعة: بطيء ${ref.speed}×` : "السرعة: عادي"; $("sp-05").classList.toggle("on", slow); $("sp-05").setAttribute("aria-pressed", slow ? "true" : "false");
}
function setSpeed(v) { ref.speed = v; drawRefButtons(); if (ref.playing) refTick(); }
$("sp-1").onclick = () => setSpeed(1); $("sp-05").onclick = () => setSpeed(ref.speed === 1 ? 0.5 : 1); $("sp-025").onclick = () => setSpeed(0.25);
const optsBtn = $("ref-opts-btn"), opts = $("ref-opts");                // the other buttons of the reference are in the small menu
const closeOpts = () => { opts.hidden = true; optsBtn.setAttribute("aria-expanded", "false"); };
optsBtn.onclick = (e) => { e.stopPropagation(); opts.hidden = !opts.hidden; optsBtn.setAttribute("aria-expanded", String(!opts.hidden)); };
document.addEventListener("click", (e) => { if (!opts.hidden && !opts.contains(e.target)) closeOpts(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeOpts(); });
$("ref-restart").onclick = restartRef;
$("ref-play").onclick = () => {
  if (ref.playing) { ref.playing = false; clearTimeout(ref.timer); }
  else { ref.playing = true; if (ref.i >= ref.frames.length - 1) ref.i = 0; refTick(); }
  drawRefButtons();
};
$("ref-loop").onclick = () => { ref.loop = !ref.loop; drawRefButtons(); };
$("ref-zoomtoggle").onclick = () => { ref.zoomOn = !ref.zoomOn; drawRefButtons(); showRefFrame(ref.i); };
$("ref-mode").onclick = () => loadReference(ref.word, ref.mode === "video" ? "skeleton" : "video");
function seekRef(ev) {                                                 // click on the bar: pause and jump (the bar runs right to left)
  const r = $("ref-bar").getBoundingClientRect(), n = ref.frames.length;
  if (!n) return;
  const f = Math.max(0, Math.min(1, (r.right - ev.clientX) / r.width));
  ref.playing = false; clearTimeout(ref.timer); drawRefButtons(); showRefFrame(Math.round(f * (n - 1)));
}
$("ref-bar").addEventListener("click", seekRef);
$("ref-bar").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") { ref.playing = false; clearTimeout(ref.timer); drawRefButtons(); showRefFrame(ref.i + (e.key === "ArrowLeft" ? 1 : -1)); }
});
function setRefExpanded(on) {
  $("ref-card").classList.toggle("ref-expanded", on);
  $("ref-full").textContent = on ? "✕ إغلاق" : "⛶ تكبير";
  try {
    if (on && document.fullscreenEnabled && !document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
    if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  } catch (e) { /* the overlay works without the browser full screen */ }
}
$("ref-full").onclick = () => setRefExpanded(!$("ref-card").classList.contains("ref-expanded"));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("ref-card").classList.contains("ref-expanded")) setRefExpanded(false); });
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && $("ref-card").classList.contains("ref-expanded")) setRefExpanded(false); });

// ------------------------------------------------------------------ buttons
$("start").onclick = () => {
  if (lastState && lastState.phase === "recording" && lastState.sentence_live) { send({ cmd: "finish_attempt" }); return; }       // "خلصت"
  $("banner").hidden = true; lastRes = null; send({ cmd: "start_attempt" });
};
$("back").onclick = () => { send({ cmd: "abandon" }); view = backTo; if (view === "learn") { placeRef("learn"); drawLearn(); } endShown = false; clearTimeout(endTimer); endTimer = null; setTimeout(loadWorlds, 300); show(view); };

// ------------------------------------------------------------------ helpers
const esc = (t) => String(t == null ? "" : t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
async function api(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
  let j = null;
  try { j = await r.json(); } catch (e) { /* no body */ }
  if (!r.ok) throw new Error((j && j.detail) || "صار خطأ، جرّب مرة ثانية");
  return j;
}
function goto(name) { view = name; show(name); }
const askConfirm = (title, text, yes) => new Promise((done) => {
  $("confirm-title").textContent = title; $("confirm-text").textContent = text; $("confirm-yes").textContent = yes; $("confirm").hidden = false;
  const end = (v) => { $("confirm").hidden = true; $("confirm-yes").onclick = $("confirm-no").onclick = null; done(v); };
  $("confirm-yes").onclick = () => end(true); $("confirm-no").onclick = () => end(false);
});

// ------------------------------------------------------------------ player profiles: registration, who plays, edit, delete
// the profile is kept by the server (game_data/profiles.json); the last player enters directly, the dominant hand is the flip of --dominant-hand
async function loadProfiles() {
  try { profilesData = await api("GET", "/api/profiles"); } catch (e) { return; }
  routeProfile();
}
function routeProfile() {
  const d = profilesData;
  if (!d || !d.enabled || d.active_id) return;
  if (d.profiles.length) openWho(); else openForm(null);
}
const optLabel = (field, key) => { const o = profilesData && profilesData.options[field].find((x) => x.key === key); return o ? o.label : key; };
function openWho() {
  const d = profilesData, box = $("who-list");
  box.innerHTML = "";
  for (const p of d.profiles) {
    const card = document.createElement("div");
    card.className = "who-card" + (p.id === d.active_id ? " cur" : "");
    const pick = document.createElement("button");
    pick.className = "who-pick";
    pick.innerHTML = '<span class="avatar"></span><span><span class="who-name"></span><span class="who-sub"><span class="w-age"></span><span class="w-level"></span></span></span>';
    pick.querySelector(".avatar").textContent = [...p.name][0] || "?";
    pick.querySelector(".who-name").textContent = p.name;
    pick.querySelector(".w-age").innerHTML = rangeSafe(optLabel("age_group", p.age_group)); pick.querySelector(".w-level").textContent = optLabel("sign_level", p.sign_level);
    pick.onclick = () => pickPlayer(p.id);
    const edit = document.createElement("button"), del = document.createElement("button");
    edit.className = del.className = "icon-btn";
    edit.setAttribute("aria-label", "تعديل " + p.name); del.setAttribute("aria-label", "حذف " + p.name);
    edit.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>';
    del.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>';
    edit.onclick = () => openForm(p.id);
    del.onclick = () => deletePlayer(p);
    card.append(pick, edit, del);
    box.appendChild(card);
  }
  $("who-back").hidden = !d.active_id;
  goto("who");
}
async function afterSwitch() {
  lastRes = null; prev.word = null; endShown = false; backTo = "levels";
  await loadProfiles();
  await loadWorlds();
}
async function pickPlayer(id) {
  try { await api("POST", `/api/profiles/${id}/select`); } catch (e) { alert(e.message); return; }
  await afterSwitch(); goto("home");
}
async function deletePlayer(p) {
  const ok = await askConfirm("حذف الملف", `رح تنحذف نقاط ونجوم وسجل محاولات "${p.name}" من هالجهاز. التسجيلات (نقاط الهيكل بدون صور) بتضل بمجلد game_attempts. تكمّل؟`, "نعم، احذف");
  if (!ok) return;
  try { await api("DELETE", `/api/profiles/${p.id}`); } catch (e) { alert(e.message); return; }
  await afterSwitch();
  if (profilesData.profiles.length) openWho(); else openForm(null);
}
$("who-chip").onclick = () => openWho();
$("who-new").onclick = () => openForm(null);
$("who-back").onclick = () => goto("home");

let form = { id: null, level: null, hand: null };
function fillSelect(sel, field, value) {
  sel.innerHTML = '<option value="">اختار…</option>' + profilesData.options[field].map((o) => `<option value="${esc(o.key)}">${esc(o.label)}</option>`).join("");
  sel.value = value || "";
}
function fillSeg(box, field, value, onPick) {
  box.innerHTML = "";
  for (const o of profilesData.options[field]) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn3d seg-btn" + (o.key === value ? " on" : ""); b.textContent = o.label; b.dataset.key = o.key;
    b.setAttribute("role", "radio"); b.setAttribute("aria-checked", o.key === value ? "true" : "false");
    b.onclick = () => { onPick(o.key); for (const x of box.children) { const on = x.dataset.key === o.key; x.classList.toggle("on", on); x.setAttribute("aria-checked", on); } };
    box.appendChild(b);
  }
}
function openForm(id) {
  const p = id ? profilesData.profiles.find((x) => x.id === id) : null;
  form = { id, level: p ? p.sign_level : null, hand: p ? p.dominant_hand : null };
  $("pf-title").textContent = p ? "تعديل الملف" : "أهلاً فيك!";
  $("pf-sub").textContent = p ? "غيّر اللي بدك إياه واحفظ." : "عرّفنا عليك قبل ما نبلّش. بنحفظ الإجابات على جهازك بس.";
  $("pf-save").textContent = p ? "حفظ" : "يلا نبلّش";
  $("pf-name").value = p ? p.name : "";
  fillSelect($("pf-age"), "age_group", p && p.age_group); fillSelect($("pf-reason"), "reason", p && p.reason);
  fillSeg($("pf-level"), "sign_level", form.level, (k) => { form.level = k; });
  fillSeg($("pf-hand"), "dominant_hand", form.hand, (k) => { form.hand = k; });
  $("pf-error").hidden = true; $("pf-delete").hidden = !p;
  $("pf-back").hidden = !profilesData.profiles.length;
  goto("profile");
  setTimeout(() => $("pf-name").focus(), 50);
}
$("pf-back").onclick = () => openWho();
$("pf-delete").onclick = () => { const p = profilesData.profiles.find((x) => x.id === form.id); if (p) deletePlayer(p); };
$("pf-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const data = { name: $("pf-name").value, age_group: $("pf-age").value, reason: $("pf-reason").value, sign_level: form.level, dominant_hand: form.hand };
  try {
    if (form.id) { await api("PUT", `/api/profiles/${form.id}`, data); await loadProfiles(); openWho(); return; }
    await api("POST", "/api/profiles", data);
  } catch (e) { $("pf-error").textContent = e.message; $("pf-error").hidden = false; return; }
  await afterSwitch(); goto("home");
};

// ------------------------------------------------------------------ learning page: words by world, the reference sign, free practice
function placeRef(where) {                                   // the reference card is ONE element that lives in the play screen or in the learning page
  const card = $("ref-card");
  if (where === "learn") { if (card.parentElement !== $("learn-ref-slot")) $("learn-ref-slot").appendChild(card); }
  else { const stage = document.querySelector("#screen-play .stage"); if (card.parentElement !== stage) stage.insertBefore(card, stage.firstChild); }
}
async function openLearn() {
  await loadWorlds();
  if (!learnWorld || !worldById(learnWorld) || worldById(learnWorld).kind === "sentences") learnWorld = (worlds[0] || {}).id;
  placeRef("learn"); drawLearn(); goto("learn");
}
function drawLearn() {
  const chips = $("learn-chips");
  chips.innerHTML = "";
  worlds.filter((w) => w.kind !== "sentences").forEach((w) => {                     // a sentence has no reference sign of its own: the learning page is for words
    const b = document.createElement("button");
    b.className = "wchip btn3d" + (w.id === learnWorld ? " sel" : "");
    b.textContent = `${worldNumber(w)}. ${w.name_ar}`;
    b.onclick = () => { learnWorld = w.id; drawLearn(); };
    chips.appendChild(b);
  });
  const w = worldById(learnWorld), box = $("learn-words");
  box.innerHTML = "";
  if (!w) return;
  $("learn-count").textContent = count(w.words.length, "word");
  for (const x of w.words) {
    const b = document.createElement("button");
    b.className = "lw btn3d" + (x.id === learnWord ? " sel" : "");
    b.setAttribute("role", "listitem");
    b.innerHTML = '<span class="lar"></span><small class="len"></small><span class="ls"></span>';
    b.querySelector(".lar").textContent = x.ar; b.querySelector(".len").textContent = x.en && x.en !== x.ar ? x.en : "";       // no second line when it repeats the word
    b.querySelector(".ls").textContent = x.best_stars > 0 ? "★".repeat(x.best_stars) : "";
    b.onclick = () => pickLearnWord(x.id);
    box.appendChild(b);
  }
  const cur = w.words.find((x) => x.id === learnWord);
  $("learn-pick").textContent = cur ? (cur.en && cur.en !== cur.ar ? `${cur.ar} (${cur.en})` : cur.ar) : "اختار كلمة لتشوف إشارتها";
  $("learn-ref-slot").hidden = !cur; $("learn-practice").disabled = !cur; $("learn-speak").disabled = !cur;
}
function pickLearnWord(id) {
  learnWord = id; drawLearn();
  const x = worldById(learnWorld).words.find((y) => y.id === id);
  $("ref-word").textContent = x.ar; loadReference(id);
  autoSpeak("l:" + id + ":" + Date.now(), () => Speech.speakWord(x));
}
$("word-speak").onclick = () => {
  const r = lastState && lastState.round; if (!r) return;
  if (r.kind === "sentences" && r.sentence) Speech.speakSentence(r.sentence.words, null); else if (r.word) Speech.speakWord(r.word);
};
$("learn-speak").onclick = () => { const x = learnWord && worldById(learnWorld).words.find((y) => y.id === learnWord); if (x) Speech.speakWord(x); };
$("go-learn").onclick = () => openLearn();
$("learn-back").onclick = () => goto("home");
$("learn-practice").onclick = () => { if (!learnWord) return; backTo = "learn"; endShown = false; lastRes = null; $("banner").hidden = true; send({ cmd: "start_practice", word: learnWord }); };
function drawPracticeNav(s, r) {                             // previous / next word of the world while practising
  $("practice-nav").hidden = !r.practice;
  if (!r.practice || !r.word) return;
  const w = worldById(r.world), i = w ? w.words.findIndex((x) => x.id === r.word.id) : -1;
  const running = ["countdown", "recording", "evaluating"].includes(s.phase);
  const go = (j) => () => { learnWord = w.words[j].id; $("banner").hidden = true; lastRes = null; send(r.record ? { cmd: "start_record", sentence: learnWord } : { cmd: "start_practice", word: learnWord }); };
  $("prac-prev").disabled = running || i <= 0; $("prac-next").disabled = running || i < 0 || i >= w.words.length - 1;
  $("prac-prev").onclick = go(i - 1); $("prac-next").onclick = go(i + 1);
}

// ------------------------------------------------------------------ sentences: the words of the sentence, "word 2/3", the result of every word
// the optional arranged sentence (Ollama): "الإشارات: أب + يفتح + باب" and "الجملة: يفتح الأب الباب"; only shown and spoken, nothing is judged on it.
// No answer (off, not available, too slow, the answer did not pass the check) = no second line and no error: the signs are shown as they are.
function drawOrder(id, o, words) {
  const box = $(id);
  if (!o || !words.length) { box.hidden = true; box.dataset.k = ""; return; }
  const k = JSON.stringify([o.status, o.signs, o.text]);
  box.hidden = false;
  if (box.dataset.k === k) return;
  box.dataset.k = k;
  let h = `<div class="order-row"><b>الإشارات:</b><span>${esc(o.signs)}</span></div>`;
  if (o.status === "pending") h += `<div class="order-row"><b>الجملة:</b><span class="pending">عم نرتّب الجملة…</span></div>`;
  else if (o.status === "ok") h += `<div class="order-row sentence"><b>الجملة:</b><span>${esc(o.text)}</span><button type="button" class="btn3d btn-secondary small-btn order-speak" aria-label="انطق الجملة المرتّبة">${SPK} انطق</button></div>`;
  box.innerHTML = h;
  const b = box.querySelector(".order-speak");
  if (b) b.onclick = () => Speech.speakSentence(words, o.text);
}
let sentRef = 0, sentRefFor = null;                                 // which word of the sentence the reference card shows
function drawSentence(s, r) {
  const on = r.kind === "sentences" && !!r.sentence;
  $("sent-words").hidden = !on; $("sent-rule").hidden = !on;
  if (on) $("sent-rule").textContent = s.sentence_mode === "continuous" ? 'نزّل إيديك لحظة بين كل كلمة، وبعدها اضغط "خلصت".'
    : 'أشّر لما يظهر "ابدأ!"، واستنّى "الكلمة الجاية" بين الكلمات.';
  if (!on) { $("sent-live").hidden = true; $("sent-result").hidden = true; $("sent-ordered").hidden = true; prev.sentRefId = null; return; }
  const sid = r.sentence.id, words = r.sentence.words, live = s.sentence_live, running = ["countdown", "recording", "evaluating"].includes(s.phase);
  if (sentRefFor !== sid) { sentRefFor = sid; sentRef = 0; autoSpeak("s:" + sid + ":" + r.attempts, () => Speech.speakSentence(words, null)); }
  if (live && live.stage === "recording") sentRef = Math.min(live.current, words.length) - 1;               // the reference follows the word that is next
  const det = s.phase === "result" && lastRes && lastRes.sentence && lastRes.target && lastRes.target.id === sid ? lastRes.sentence : null;
  $("sent-words").innerHTML = words.map((w, i) => {
    let cls = "sw";
    if (det) cls += det.words[i].ok ? " ok" : " no";
    else if (live && live.stage === "recording") cls += i < live.found ? " done" : i === live.current - 1 ? " cur" : "";
    else if (i === sentRef) cls += " cur";
    return `<span class="sw-grp" role="listitem"><button type="button" class="${cls}" data-i="${i}" ${running ? "disabled" : ""}><b>${i + 1}</b><span>${esc(w.ar)}</span>${det ? `<i>${det.words[i].ok ? "✓" : "✗"}</i>` : ""}</button><button type="button" class="spk-mini" data-w="${i}" aria-label="استمع: ${esc(w.ar)}" ${running ? "disabled" : ""}>${SPK}</button></span>`;
  }).join("");
  $("sent-words").querySelectorAll(".sw").forEach((b) => { b.onclick = () => { sentRef = Number(b.dataset.i); drawSentence(lastState, r); }; });
  $("sent-words").querySelectorAll(".spk-mini").forEach((b) => { b.onclick = () => Speech.speakWord(words[Number(b.dataset.w)]); });
  const cur = words[Math.max(0, Math.min(sentRef, words.length - 1))];
  if (prev.sentRefId !== sid + ":" + cur.id) { prev.sentRefId = sid + ":" + cur.id; $("ref-word").textContent = cur.ar; loadReference(cur.id); }
  const so = s.sentence_ordered;
  drawOrder("sent-ordered", det && so && so.id === sid ? so : null, words);
  const lv = $("sent-live");
  if (s.phase === "recording" && live) {
    lv.hidden = false;
    lv.innerHTML = live.gap ? `جاهز للكلمة ${live.current}/${live.n}`
      : live.found >= live.n && !live.recording ? "خلّصت الكلمات؟ اضغط \"خلصت\""
      : `كلمة ${live.current}/${live.n}${live.recording ? '<span class="lv-dot"></span>' : ""}`;
  } else lv.hidden = true;
  const box = $("sent-result");
  if (det) {
    box.hidden = false;
    box.innerHTML = det.words.map((w) => `<div class="sr ${w.ok ? "ok" : "no"}"><span class="sr-m">${w.ok ? "✓" : "✗"}</span><span class="sr-w">${esc(w.ar)}</span><small>${
      w.ok ? `${"★".repeat(w.stars)}${"☆".repeat(3 - w.stars)} +${w.points}` : w.found ? `فهمها: ${esc(w.predicted ? w.predicted.ar : "؟")}` : "ما انكشفت إشارة"}</small></div>`).join("") +
      `<p class="sr-note">${det.n_ok} من ${count(det.n, "word")} صح. كشفنا ${count(det.n_segments, "sign")}${det.n_segments === det.n ? "" : ` لـ ${count(det.n, "word")}: رتّبناها بالترتيب`}.</p>`;
  } else box.hidden = true;
}

// ------------------------------------------------------------------ free translation: the signs become a text that can be spoken
const SPK = '<svg class="spk-i" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9v6h4l5 4V5L8 9z"/><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12"/></svg>';                    // the speaker icon (drawn in the text colour, no emoji)
// (the speaking itself lives in speech.js: Speech.speak / speakWord / speakSentence, with the Arabic voice of the system or the recordings of the words)
function voiceNote() {
  const name = Speech.voiceName(), t = name ? `الصوت: ${name}` : "ما في صوت عربي بالجهاز: بنشغّل تسجيلات الكلمات وحدة ورا وحدة.";
  $("free-voice").textContent = t; $("voice-note").textContent = t;
  return name;
}
Speech.onvoice = voiceNote;
// nothing is spoken while the player has to concentrate: the countdown, the recording, the judging, the free translation while it listens
Speech.guard = () => !!lastState && (["countdown", "recording", "evaluating"].includes(lastState.phase) || !!(lastState.free && lastState.free.active));
function autoSpeak(key, fn) {                                         // "speak the word when it appears" (a setting, off by default): once per word
  if (prev.autoKey === key) return;
  prev.autoKey = key;
  if (lastState && lastState.auto_speak) fn();
}
let freeSel = null;
const freeOpen = () => { prev.freeKey = null; freeSel = null; goto("free"); drawSilhouette(); voiceNote(); if (lastState) drawFree(lastState); };
$("go-free").onclick = freeOpen;
$("free-back").onclick = () => { if (lastState && lastState.free && lastState.free.active) send({ cmd: "free_stop" }); goto("home"); };
$("free-start").onclick = () => send({ cmd: lastState && lastState.free && lastState.free.active ? "free_stop" : "free_start" });
$("free-undo").onclick = () => { freeSel = null; send({ cmd: "free_undo" }); };
$("free-clear").onclick = () => { freeSel = null; send({ cmd: "free_clear" }); };
$("free-speak").onclick = () => { const f = lastState && lastState.free; if (f && f.words.length) Speech.speakSentence(f.words, f.ordered && f.ordered.status === "ok" ? f.ordered.text : null); };
function drawFree(s) {
  const f = s.free || { words: [], pending: null, active: false, stage: "off", time_left: 0, recording: false, text: "" };
  const box = $("free-box");
  box.classList.toggle("ok", s.ready.ok); box.classList.toggle("bad", !s.ready.ok); box.classList.toggle("recording", f.active && f.stage === "running");
  $("free-cam-name").textContent = camLine(s);
  const pm = $("free-pos-msg");
  pm.textContent = f.active ? (f.stage === "countdown" ? "نزّل إيديك واستنّى…" : "") : (s.notice || s.ready.message);
  pm.className = "pos-msg" + (s.ready.ok ? " ok" : "");
  const ov = $("free-overlay");
  if (f.active && f.stage === "countdown") {
    const n = Math.max(1, Math.ceil(f.time_left)); ov.hidden = false;
    if (prev.freeCount !== n) { ov.innerHTML = `<span class="cd">${n}</span>`; play("tick"); prev.freeCount = n; }
  } else { ov.hidden = true; prev.freeCount = null; }
  $("free-rec").hidden = !(f.active && f.recording);
  const st = $("free-start");
  st.textContent = f.active ? "وقّف" : "ابدأ"; st.disabled = !f.active && !s.ready.ok;
  const any = f.words.length > 0 || !!f.pending;
  $("free-undo").disabled = !any; $("free-clear").disabled = !any; $("free-speak").disabled = !f.words.length || f.active;
  drawOrder("free-order", f.active ? null : f.ordered, f.words);
  const key = JSON.stringify([f.words.map((w) => [w.id, w.manual]), f.pending && f.pending.alts.map((a) => a.id), freeSel, f.active]);
  if (prev.freeKey === key) return;
  prev.freeKey = key;
  if (freeSel !== null && freeSel >= f.words.length) freeSel = null;
  const text = $("free-text");
  text.innerHTML = f.words.length ? f.words.map((w, i) => `<button type="button" class="fw${i === freeSel ? " sel" : ""}${w.manual ? " manual" : ""}" data-i="${i}"><span>${esc(w.ar)}</span><small><bdi dir="ltr">${Math.round(100 * w.prob)}%</bdi></small></button>`).join("")
    : `<span class="free-empty">${f.active ? "أشّر أول كلمة…" : "اضغط \"ابدأ\" وأشّر كلمة كلمة. الجملة بتظهر هون."}</span>`;
  text.querySelectorAll(".fw").forEach((b) => { b.onclick = () => { freeSel = freeSel === Number(b.dataset.i) ? null : Number(b.dataset.i); prev.freeKey = null; drawFree(lastState); }; });
  const alts = $("free-alts"), pend = $("free-pending");
  const altBtns = (list, cmd, extra) => list.map((a) => `<button type="button" class="alt btn3d btn-secondary" data-id="${esc(a.id)}">${esc(a.ar)} <small><bdi dir="ltr">${Math.round(100 * a.prob)}%</bdi></small></button>`).join("");
  if (f.pending) {
    pend.hidden = false;
    pend.innerHTML = `<span>مش متأكد (${Math.round(100 * f.pending.prob)}% بس). اختار الكلمة اللي قصدتها:</span><div class="alts">${altBtns(f.pending.alts)}</div>`;
    pend.querySelectorAll(".alt").forEach((b) => { b.onclick = () => send({ cmd: "free_add", word: b.dataset.id }); });
  } else pend.hidden = true;
  if (freeSel !== null && f.words[freeSel]) {
    const w = f.words[freeSel];
    alts.hidden = false;
    alts.innerHTML = `<span>غيّر "${esc(w.ar)}" لو الموديل غلط:</span><div class="alts">${altBtns(w.alts.filter((a) => a.id !== w.id))}</div>`;
    alts.querySelectorAll(".alt").forEach((b) => { b.onclick = () => { send({ cmd: "free_replace", index: freeSel, word: b.dataset.id }); freeSel = null; prev.freeKey = null; }; });
  } else alts.hidden = true;
}

// ------------------------------------------------------------------ progress page: numbers, chart, hardest words, table per word, CSV
const pct = (x) => Math.round(100 * x);
const stamp = (t) => (t ? `${dmy(t.slice(0, 10))} ${t.slice(11, 16)}` : "—");
async function openProgress() {
  if (!profilesData || !profilesData.active_id) return;
  goto("progress");
  $("prog-export-msg").hidden = true;
  try { drawProgress(await api("GET", `/api/profiles/${profilesData.active_id}/stats`)); }
  catch (e) { $("prog-tiles").textContent = e.message; }
}
function drawProgress(st) {
  const m = st.summary;
  const tile = (n, label, accent) => `<div class="ptile${accent ? " accent" : ""}"><b>${esc(n)}</b><span>${esc(label)}</span></div>`;
  $("prog-tiles").innerHTML = tile(m.total_points, "نقطة (السكور الكلي)", true) + tile(`${m.stars}/${m.max_stars}`, "نجمة") + tile(`${m.words_learned}/${m.words_total}`, "كلمة تعلّمتها") +
    tile(`${m.sentences_done}/${m.sentences_total}`, "جملة نجحت") +
    tile(m.accuracy === null ? "—" : pct(m.accuracy) + "%", m.attempts ? `نسبة الصح (${m.correct} من ${count(m.attempts, "attempt")})` : "نسبة الصح (لسا ما في محاولات)");
  const sn = st.sentences;
  $("prog-sent-body").innerHTML = sn && sn.attempts
    ? `<p>${count(sn.attempts, "attempt")}: نجحت ${sn.passed}، وكلها صح ${sn.all_ok}.</p><p>الكلمات جوّا الجمل: <b>${pct(sn.word_accuracy)}%</b> صح (${sn.words_correct} من ${count(sn.words_total, "word")}).</p>` +
      (sn.hardest_words.length ? `<p>الكلمات اللي بتخرّب الجمل:</p><ol class="hard-list">${sn.hardest_words.map((h) => `<li>${esc(h.ar)} <small>غلطت ${h.wrong} من ${h.attempts} (${pct(h.fail_rate)}%)</small></li>`).join("")}</ol>` : "")
    : '<p class="chart-note">لسا ما جرّبت الجمل. افتح عالم "جمل" من خريطة المستويات.</p>';
  drawChart(st.daily);
  $("prog-daily").innerHTML = "<tr><th>اليوم</th><th>محاولات</th><th>صح</th><th>الدقة</th></tr>" + st.daily.map((d) => `<tr><td>${dmy(d.day)}</td><td>${d.attempts}</td><td>${d.correct}</td><td>${pct(d.accuracy)}%</td></tr>`).join("");
  $("prog-hard").innerHTML = st.hardest.length
    ? st.hardest.map((h) => `<li>${esc(h.ar)} <small>غلطت ${h.wrong} من ${h.attempts} (${pct(h.fail_rate)}%)</small></li>`).join("")
    : '<li class="hard-empty">لسا ما في كلمات صعبة: لما تجرّب كلمة مرتين أو أكثر وتغلط، بتظهر هون.</li>';
  const head = "<tr><th>الكلمة</th><th>العالم</th><th class=num>محاولات</th><th class=num>صح</th><th class=num>غلط</th><th>أفضل تقييم</th><th>آخر محاولة</th></tr>";
  $("prog-table").innerHTML = head + (st.words.length ? st.words.map((w) =>
    `<tr><td>${esc(w.ar)}</td><td>${esc(w.world_ar)}</td><td class=num>${w.attempts}</td><td class="num ok">${w.correct}</td><td class="num no">${w.wrong}</td>` +
    `<td class="st">${w.best_stars ? "★".repeat(w.best_stars) + "☆".repeat(3 - w.best_stars) : "—"}</td><td>${stamp(w.last_t)} ${w.last_t ? (w.last_ok ? '<span class="ok">✓</span>' : '<span class="no">✗</span>') : ""}</td></tr>`).join("")
    : '<tr><td colspan="7" class="chart-empty">لسا ما في كلمات. العب وبيظهر تقدّمك هون.</td></tr>');
  $("prog-practice").textContent = (m.practice_attempts ? `التدريب الحر: ${count(m.practice_attempts, "attempt")} (ما انحسبت بالجدول ولا بنسبة الصح). ` : "") + (m.record_attempts ? `تسجيلات القياس: ${m.record_attempts} (ما انحسبت).` : "");
}
function drawChart(daily) {
  const box = $("prog-chart");
  if (!daily.length) { box.innerHTML = '<div class="chart-empty">لسا ما في محاولات. العب وبيظهر تقدّمك هون.</div>'; box.setAttribute("aria-label", "ما في بيانات بعد"); return; }
  const W = Math.max(box.clientWidth || 560, 280), H = 190, L = 48, T = 14, B = 26, pw = W - L - 8, ph = H - T - B, n = daily.length, slot = pw / n, bw = Math.min(28, slot * 0.6), y0 = T + ph;
  const yAt = (p) => T + ph * (1 - p);
  let g = [0, 0.5, 1].map((p) => `<line class="grid" x1="${L}" x2="${W - 8}" y1="${yAt(p)}" y2="${yAt(p)}"/><text class="axis-t" x="${L - 6}" y="${yAt(p) + 4}" text-anchor="end">${pct(p)}%</text>`).join("");
  const every = Math.max(1, Math.ceil(66 / slot));          // the date labels ("3 ديسمبر") are wide: not every bar gets one
  daily.forEach((d, i) => {                                   // the oldest day is on the right (the start is on the right in this page), the newest on the left
    const x = L + pw - (i + 1) * slot + (slot - bw) / 2, h = ph * d.accuracy, y = y0 - h, r = Math.min(4, h / 2), cx = x + bw / 2;
    const bar = h > 0 ? `<path class="mark" d="M${x},${y0} L${x},${y + r} Q${x},${y} ${x + r},${y} L${x + bw - r},${y} Q${x + bw},${y} ${x + bw},${y + r} L${x + bw},${y0} Z"/>` : `<rect class="mark" x="${x}" y="${y0 - 2}" width="${bw}" height="2"/>`;
    const tip = `${dmy(d.day)}: ${count(d.attempts, "attempt")}، ${d.correct} صح (${pct(d.accuracy)}%)`;
    g += `<g class="bar" tabindex="0" data-tip="${esc(tip)}" data-x="${cx}" data-y="${y}" aria-label="${esc(tip)}"><rect class="hit" x="${L + pw - (i + 1) * slot}" y="${T}" width="${slot}" height="${ph + B}"/>${bar}</g>`;
    if ((daily.length - 1 - i) % every === 0) g += `<text class="axis-t" x="${cx}" y="${H - 6}" text-anchor="middle">${dmy(d.day)}</text>`;
    if (i === n - 1 && ![0, 0.5, 1].some((g0) => Math.abs(g0 - d.accuracy) < 0.12)) g += `<text class="val-t" x="${cx}" y="${Math.max(y - 5, 11)}" text-anchor="middle">${pct(d.accuracy)}%</text>`;
  });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${g}</svg><div class="chart-tip" hidden></div>`;
  box.setAttribute("aria-label", `الدقة اليومية لآخر ${count(n, "day")}: ` + daily.map((d) => `${dmy(d.day)} ${pct(d.accuracy)}%`).join("، "));
  const tipEl = box.querySelector(".chart-tip");
  const showTip = (el) => { tipEl.textContent = el.dataset.tip; tipEl.style.left = Math.min(Math.max(el.dataset.x, 80), W - 80) + "px"; tipEl.style.top = Math.max(Number(el.dataset.y), 30) + "px"; tipEl.hidden = false; };
  box.querySelectorAll(".bar").forEach((el) => { el.onmouseenter = el.onfocus = () => showTip(el); el.onmouseleave = el.onblur = () => { tipEl.hidden = true; }; });
}
$("go-progress").onclick = () => openProgress();
$("prog-back").onclick = () => goto("home");
$("prog-export").onclick = async () => {
  const id = profilesData && profilesData.active_id, box = $("prog-export-msg");
  if (!id) return;
  try {
    const r = await api("POST", `/api/profiles/${id}/export`);
    box.innerHTML = 'انحفظ الملف (<span class="n"></span>): <span class="p" dir="ltr"></span> – <a download>نزّل نسخة</a>. الاسم مش مكتوب بالملف، بس رقم اللاعب.';
    box.querySelector(".n").textContent = count(r.rows, "attempt"); box.querySelector(".p").textContent = r.path; box.querySelector("a").href = `/api/profiles/${id}/export.csv`;
  } catch (e) { box.textContent = e.message; }
  box.hidden = false;
};
connect();
voiceNote();
