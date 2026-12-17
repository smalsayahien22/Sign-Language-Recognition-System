# Reference sign: quality of the pictures shown to the learner

Checked with `scripts/` + the game code on this computer (sample of 11 reference clips for the source numbers, 2 words for the build numbers).

## The source clips
The reference clip of a word is an original KArSL video, read at display time from the KArSL folder (`config.local.json`); no video is copied anywhere.
- Resolution **1920x1080**, 30 fps, 26 to 52 frames, **3.7 to 6.5 Mbit/s (median 5.2)**: not compressed much, so there was nothing to regenerate in the files.
- The weak point was the picture the game made from them: **360 px wide, JPEG quality 78** (about 8 KB per frame), blurry on a big screen and the fingers were mush.

## What changed (src/game/reference.py)
| | before | now |
|---|---|---|
| width of the picture | 360 px | **960 px** (16:9) |
| JPEG quality | 78 | **90** |
| per frame | ~8 KB | **55-58 KB** (zoom inset 400x300: ~18 KB) |
| one word (33-51 frames) | ~0.3 MB | **~2.4-3.8 MB** (with the inset), sent once per word and cached |
| first view of a word | - | 1.8 s (33 frames) to 3.4 s (51 frames) on this computer (the face detector runs on every 1080p frame) |
- The face is still blurred automatically **before** anything is cut out of a frame (so the hands inset can never show a face); if no face is found in the clip the video is not shown (the skeleton is used).
- The video is the default when the KArSL folder exists; the skeleton is the alternative and the automatic fallback (a teammate's computer).
- The skeleton is drawn on a dark background (#16162D) with 5 px bones for all 21 points of each hand (finger tips marked), wide arm lines, and the signer's RIGHT hand yellow / LEFT hand cyan (which pose slot is the right hand follows `calibration.dataset_view`).
- The hands inset (400x300, bottom corner of the reference): a crop that follows the hands. Both hands when they fit in one crop; when they are far apart it follows the hand that moves more over the clip and magnifies it more. For the video the boxes come from the features file of the same clip (so the inset exists only where the video exists), for the skeleton from the keypoints (also with the team pack files).

## Not in the repository
No video and no face is committed. The screenshots in `docs/design/screenshots/ref_*.png` use a cartoon "video" (blurred cartoon head) and the skeleton drawn from dataset keypoints (numbers only).

## How the pictures reach the page (a bug found on the way)
With the 960 px pictures one word is 2.4-3.8 MB. As ONE JSON response (the first version) uvicorn on Windows (Python 3.14, Proactor loop) **cut the response short at about 2.7 MB**
whenever the client asks for the connection to be closed after the response (`Connection: close`, HTTP/1.0: Python's urllib, `curl --http1.0`): measured 2,741,760 of
2,761,284 bytes and then a 19 s stall and a reset; with keep-alive (curl, browsers) it worked. This is also what made `scripts/game_selftest.py` fail now and then
with `ConnectionResetError` on the old 0.3 MB reference. The page therefore loads the reference as many small responses:
`GET /api/reference/<word>/meta` (mode, fps, the URLs of the frames) and `GET /api/reference/<word>/frame/<i>` (one JPEG of 20-60 KB, `?zoom=1` for the hands inset),
all preloaded before the playback starts. Checked with urllib (`Connection: close`): 228 frame files of 3 words, 0 failures. The old one-JSON endpoint stays for scripts.
