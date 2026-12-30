// Runs src/game/web/speech.js with a fake speechSynthesis / Audio and prints what happened as JSON (checked by tests/test_game_speech.py).
const path = require("path");
const { create } = require(path.join(__dirname, "..", "src", "game", "web", "speech.js"));

function world(voices) {
  const log = { spoken: [], files: [], cancels: 0, pauses: 0 };
  class Utter { constructor(t) { this.text = t; } }
  class Audio {
    constructor(src) { this.src = src; log.files.push(src); }
    play() { setTimeout(() => this.onended && this.onended(), 0); return Promise.resolve(); }
    pause() { log.pauses++; }
  }
  const synth = { getVoices: () => voices, speak: (u) => log.spoken.push({ text: u.text, lang: u.lang, voice: u.voice && u.voice.name, rate: u.rate }), cancel: () => { log.cancels++; } };
  return { log, S: create({ synth, Utter, Audio, base: "/w/" }) };
}
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const W = [{ id: "0001", ar: "رجل" }, { id: "0002", ar: "يحب" }, { id: "0003", ar: "أسرة" }];
const AR = [{ name: "Hoda", lang: "en-US" }, { name: "Naayf", lang: "ar-SA" }];

(async () => {
  const out = {};
  let { log, S } = world(AR);
  out.word = [S.speakWord(W[0]), log.spoken.slice()];                              // the Arabic voice, not the English one
  S.speakSentence(W);                                                              // without an ordered text: the words in their order
  out.sentence = log.spoken[log.spoken.length - 1].text;
  S.speakSentence(W, "الرجل يحب أسرته");                                           // the place prepared for Qwen: an ordered text is spoken as it is
  out.ordered = log.spoken[log.spoken.length - 1].text;
  S.speakSentence(W, "   ");                                                       // a blank text is no text
  out.blankOrdered = log.spoken[log.spoken.length - 1].text;
  out.empty = [S.speak(""), S.speakWord(null), S.speakSentence([])];
  S.guard = () => true;                                                            // countdown / recording
  const n = log.spoken.length, c = log.cancels;
  out.blocked = [S.speakWord(W[0]), S.speakSentence(W), S.speak("x", ["1"]), log.spoken.length === n, log.cancels > c, log.files.length];
  S.guard = null;

  ({ log, S } = world([{ name: "Hoda", lang: "en-US" }]));                         // no Arabic voice: the recordings, one after the other, in order
  out.files = [S.speakSentence(W), S.voiceName()]; await wait(30);
  out.fileList = log.files.slice(); out.spokenWithoutVoice = log.spoken.length;
  log.files.length = 0;
  out.filesWithText = S.speakSentence(W, "نص مرتّب"); await wait(30);               // an ordered text cannot be played from recordings: the words are, in order
  out.fileListWithText = log.files.slice();
  log.files.length = 0;
  S.speakSentence(W); S.stop(); await wait(30);                                    // stop() ends the chain after the word that is playing
  out.afterStop = log.files.length;
  out.noIds = S.speak("نص", []);                                                   // no voice and no recordings to play
  console.log(JSON.stringify(out));
})();
