# Isharati (إشارتي) — Design Reference

These four files are the approved visual design of the game, exported from the design canvas.
They are **reference only**: they use a design-canvas runtime (`support.js`, `<x-dc>`, `class Component extends DCLogic`).
Do not run them as-is. Re-implement the same look in `src/game/web/` with plain HTML/CSS/JS.

| File | Screen |
|---|---|
| GameHome.dc.html | Home: logo, stats chips (streak, stars, hearts), hero title, "العب" + "تدريب حر" buttons, daily challenge card, waving mascot |
| GameLevels.dc.html | World map: 7 world chips, world banner (progress, stars), winding path of 10 word nodes (done / current pulsing / locked) |
| GamePlay.dc.html | Play: top bar (back, word progress segments, 7 hearts, stars), target word, reference panel (left), camera panel (right) with ready / countdown / judging / correct (confetti) / wrong (cracked heart shake) states, big action button |
| GameResult.dc.html | Result: trophy, stars popping in one by one, score /100, XP bar, stats (words correct, hearts left, streak), word list with ✓/✗, next / replay buttons |

## Tokens
- Background: `#2A1A6E` (deep violet). Panels: `#3D2A93`. Path / inactive: `#4B3A9E`, `#5B47B8`.
- Primary / CTA / stars: `#FFC93C` (shadow `#C98F00`), text on it `#2A1A6E`.
- Hearts / danger: `#FF4D5E`; danger text on white `#C2183A`.
- Success: `#2BB673` (shadow `#1A7A4B`), dark text on it `#0E3B24`.
- Light card (reference panel, result list): `#FFF6E5`, inner `#FFE9BF`.
- Muted text on violet: `#D9D1FF`, `#A99BE6`. Camera background: `#120A33`. Landmarks: `#7CF2D0` (body), `#FFC93C` (hand).
- Font: **Baloo Bhaijaan 2** (Google Fonts, OFL). Bundle the woff2 files locally under `src/game/web/fonts/` so the game works offline.
- Radius: cards 20–28px, buttons 14–20px, chips 999px.
- 3D buttons: `box-shadow: 0 6px 0 <darker>`; `:active { transform: translateY(5px) }`.

## Motion (CSS keyframes in the design files)
`wave` (mascot hand), `bob` (floating), `pulse` (CTA / current node), `beat` (countdown circle), `shake` (heart breaking), `pop` (banners, stars), `fall` (confetti), `grow` (XP bar). Respect `prefers-reduced-motion`.

## Sounds (to add)
Countdown tick, "start" beep, success chime, heart-crack on failure, level complete. Short, royalty-free (e.g. CC0), stored locally, with a mute toggle.

## Mapping to the existing game engine
- The **readiness frame** (red/green box + Arabic hints) lives on the camera panel border (`frameColor`) and as a message bubble.
- **Countdown 3-2-1** = `beat` circle; recording = red frame + progress bar; **judging** = "عم نقيّم إشارتك…".
- **Correct**: confetti + green banner + stars from the engine's star result.
- **Wrong**: heart in the top bar cracks with `shake`; banner shows "أقرب لإشارة X" from the engine's nearest wrong word.
- **Reference panel**: blurred KArSL clip / skeleton toggle, replay, slow ×0.5 (replaces the cartoon until it exists).
- **Diagnostics**: collapsible drawer, hidden by default (developer toggle).
- World/word data from `logic.py` and `docs/game_word_order.md`; "تحدّي" words marked with a flame on the map.
