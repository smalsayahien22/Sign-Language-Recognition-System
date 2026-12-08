"use strict";
const $ = (id) => document.getElementById(id);
let ws = null, state = null, hadRound = false;
const worldNames = {};

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("conn").textContent = "متصل"; $("conn").className = "on"; loadWorlds(); };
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

function render(s) {
  state = s;
  $("total").textContent = s.total_points;
  const r = s.round;
  $("screen-worlds").hidden = !!r;
  $("screen-play").hidden = !r;
  $("diag").textContent = `الكاميرا: ${s.camera_fps} إطار/ث · الكتفان: ${s.shoulders ? "ظاهران" : "غير ظاهرين"}` + (s.error ? ` · ${s.error}` : "");
  if (!r) { if (hadRound || !$("worlds").children.length) loadWorlds(); hadRound = false; return; }
  hadRound = true;
  $("hearts").textContent = "♥".repeat(r.hearts) + "♡".repeat(r.max_hearts - r.hearts);
  $("points").textContent = r.points;
  $("progress").textContent = `${r.progress[0]}/${r.progress[1]}`;
  $("world-name").textContent = worldNames[r.world] || "";
  if (r.word) { $("word").textContent = r.word.ar; $("word-en").textContent = r.word.en; $("challenge").hidden = !r.word.challenge; }
  const running = ["ready", "recording", "evaluating"].includes(s.phase);
  $("timer").textContent = (s.phase === "ready" || s.phase === "recording") ? Math.ceil(s.time_left) : "";
  $("phase").textContent = { ready: "استعد…", recording: "أشّر الآن!", evaluating: "جاري التقييم…" }[s.phase] || "";
  $("start").disabled = running || r.status !== "playing";
  $("start").textContent = s.phase === "result" ? "حاول مرة ثانية / التالي" : "ابدأ";
  $("start").hidden = r.status !== "playing";
  $("end").hidden = r.status === "playing";
  if (r.status !== "playing") $("end-text").textContent = r.status === "won" ? `أحسنت! أنهيت العالم بـ ${r.points} نقطة` : `انتهت القلوب. نقاطك ${r.points}`;
}

function showResult(res) {
  const box = $("result");
  box.hidden = false;
  $("stars").textContent = "★".repeat(res.stars) + "☆".repeat(3 - res.stars);
  $("result-text").innerHTML = res.success
    ? `<span class="ok">نجحت! +${res.points} نقطة</span>`
    : `<span class="bad">لم تنجح</span>`;
  const top = res.top3.map((t) => `${t.ar} ${(t.prob * 100).toFixed(0)}%`).join(" · ");
  let d = `رأى المودل: ${top || "—"}`;
  if (!res.success && res.nearest_wrong) d += ` — أقرب كلمة غلط: ${res.nearest_wrong.ar}`;
  if (!res.sign_found) d += " — لم تُكتشف إشارة بوضوح (ارفع يدك وحرّكها)";
  $("result-detail").textContent = d;
}

$("start").onclick = () => { $("result").hidden = true; send({ cmd: "start_attempt" }); };
$("back").onclick = () => { send({ cmd: "abandon" }); setTimeout(loadWorlds, 300); };
$("again").onclick = () => { $("result").hidden = true; send({ cmd: "restart" }); };
connect();
