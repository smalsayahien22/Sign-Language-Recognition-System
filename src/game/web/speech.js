// The ONE place where the game speaks (every speak button, the auto-speak setting and the free translation go through here).
//
//   Speech.speak(text, ids)            one word / one text. ids = the word ids of the text (for the recordings when no Arabic voice exists)
//   Speech.speakWord({id, ar})         one word
//   Speech.speakSentence(words, text)  a sentence: words = [{id, ar}, ...] in order; text = OPTIONAL ordered text (the place prepared for Qwen:
//                                      a language model that puts the signs in a proper Arabic order). With text: that text is spoken;
//                                      without: the words are spoken in the order they have. Nothing here calls a model or Ollama.
//   Speech.stop()                      stop whatever is being spoken
//   Speech.guard = () => bool          true while speaking is forbidden (countdown, recording, evaluating): nothing is spoken and the speech stops
//
// Voice: the Arabic voice of the system (Windows: Microsoft Naayf / Hoda) through speechSynthesis; with no Arabic voice the recordings
// of the words (words_audio/<id>.wav, made with scripts/make_word_audio.py) are played one after the other.
// Every function returns how it spoke: "voice" | "files" | "blocked" | "" (nothing to say).
(function (root) {
  "use strict";
  function create(env) {
    const st = { env: env || {}, guard: null, voice: null, token: 0, last: null, onvoice: null };
    const E = () => ({
      synth: "synth" in st.env ? st.env.synth : (root.speechSynthesis || null),
      Utter: st.env.Utter || root.SpeechSynthesisUtterance,
      Audio: st.env.Audio || root.Audio,
      base: st.env.base || "/static/words_audio/",
    });
    function pickVoice() {
      const e = E(), list = (e.synth && e.synth.getVoices && e.synth.getVoices()) || [];
      st.voice = list.find((v) => /^ar/i.test(v.lang || "")) || null;
      return st.voice;
    }
    const blocked = () => !!(st.guard && st.guard());
    function stop() {
      st.token++;                                                           // a recording that is playing stops at its next word
      const e = E();
      if (e.synth && e.synth.cancel) e.synth.cancel();
      if (st.playing) { try { st.playing.pause(); } catch (_) { /* already stopped */ } st.playing = null; }
    }
    function playFiles(ids) {                                               // the fallback: one recording per word, one after the other
      const e = E(), me = ++st.token;
      let i = 0;
      const next = () => {
        if (me !== st.token || i >= ids.length) return;
        const a = new e.Audio(`${e.base}${ids[i++]}.wav`);
        st.playing = a; a.onended = next; a.onerror = next;
        const p = a.play(); if (p && p.catch) p.catch(next);
      };
      next();
    }
    function say(text, ids) {
      text = (text || "").trim();
      if (!text) return "";
      if (blocked()) { stop(); return st.last = "blocked"; }
      stop();
      const v = pickVoice(), e = E();
      if (v && e.synth && e.Utter) {
        const u = new e.Utter(text);
        u.voice = v; u.lang = v.lang; u.rate = 0.9;
        e.synth.speak(u);
        return st.last = "voice";
      }
      if (ids && ids.length) { playFiles(ids); return st.last = "files"; }
      return st.last = "";
    }
    return {
      state: st,
      set guard(f) { st.guard = f; }, get guard() { return st.guard; },
      set onvoice(f) { st.onvoice = f; }, get onvoice() { return st.onvoice; },
      pickVoice, stop, blocked,
      voiceName: () => { const v = pickVoice(); return v ? v.name : null; },
      speak: (text, ids) => say(text, ids),
      speakWord: (w) => (w ? say(w.ar, [w.id]) : ""),
      speakSentence(words, text) {
        words = words || [];
        const ordered = typeof text === "string" && text.trim() ? text.trim() : words.map((w) => w.ar).join(" ");
        return say(ordered, words.map((w) => w.id));                      // no voice: the recordings, in the order of the words
      },
    };
  }
  const api = { create, default: null };
  api.default = create();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    root.Speech = api.default; root.createSpeech = create;
    if (root.speechSynthesis) root.speechSynthesis.onvoiceschanged = () => { const s = root.Speech; s.pickVoice(); if (s.onvoice) s.onvoice(); };
  }
})(typeof window !== "undefined" ? window : globalThis);
