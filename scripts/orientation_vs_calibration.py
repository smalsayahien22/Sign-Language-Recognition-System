"""Which orientation of a sign gave the right word, before / after the camera calibration, and with which flip - on the real attempts of the player (game_attempts/).

  python scripts/orientation_vs_calibration.py [--checkpoint best.pt] [--out docs/evidence/orientation_vs_calibration.md]

Every attempt is classified as played and mirrored (the same preparation as the game, the final model). 'needs mirror' = the requested word is the top-1 of the mirrored sign only,
'as played' = of the played sign only, 'both' / 'neither' as it says. The configuration of each attempt is read from the file: input_flipped_before_mediapipe (the flip the game
used: camera calibration xor the dominant hand of the profile), the profile, and the time against the calibration time of the camera in game_data/settings.json.
Also the free translation: as played only (before) against the clearer of the two orientations (now).

The RULE OF THE HAND changed (server.Engine._apply_hand): before, a right-handed profile flipped the frame on top of the camera calibration (and cancelled it); now "right" = no extra flip,
"left" = one extra flip, nobody yet = right. For every old attempt the script works out what the new rule would have given: the calibration part of its flip = the flip it had xor the old hand
flip; the new flip = that xor the new hand flip; when the new flip differs the model would have got the mirror image of the sign (the mirrored sign is used for it; flipping the frame before
MediaPipe is almost the same). The attempt is then judged as the game does (requested word within the top 3; the mirrored sign tried as well, strictly, except for side words).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as pp  # noqa: E402
import sentence_eval as se  # noqa: E402
import sign_logic as sl  # noqa: E402
from game import logic, variants  # noqa: E402

CKPT = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"


def game_success(Pa, Pm, k, classes, v, use_auto=True):
    """The result of the game for a sign whose probabilities as played / mirrored are Pa, Pm and the requested class index k (the rule of logic.evaluate: the word within the top 3)."""
    word = classes[k]
    idx = v.pick(np.stack([Pa, Pm]), k) if use_auto and v.auto_orientation and word not in v.side else 0
    p = (Pa, Pm)[idx]
    top = [(classes[int(i)], float(p[i])) for i in np.argsort(-p)[:10]]
    return logic.evaluate(top, word, logic.load_config()).success


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CKPT))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "orientation_vs_calibration.md"))
    a = ap.parse_args()
    e = se.make_engine(a.checkpoint)
    settings = json.loads((ROOT / "game_data" / "settings.json").read_text(encoding="utf-8")) if (ROOT / "game_data" / "settings.json").exists() else {}
    cal_times = sorted(pd.Timestamp(c["at"]) for c in settings.get("cameras", {}).values() if not c.get("skipped") and c.get("at"))
    first_cal = cal_times[0] if cal_times else pd.Timestamp.max
    rows = []
    for f in sorted(glob.glob(str(ROOT / "game_attempts" / "*.npz"))):
        z = np.load(f, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        if "segment" not in d or "settings" not in d:
            continue
        base = os.path.basename(f)
        ts = pd.Timestamp(f"{base[:4]}-{base[4:6]}-{base[6:8]} {base[9:11]}:{base[11:13]}:{base[13:15]}")
        tgt, st = str(d["target"]), json.loads(str(d["settings"]))
        pr = json.loads(str(d["profile"])) if "profile" in d else None
        i0, i1 = (int(x) for x in d["segment"])
        wh = tuple(int(x) for x in d["frame_wh"])
        seg = [dict(pose=d["pose"][i], hands=d["hands"][i], score=d["hand_score"][i], found=d["hand_found"][i], label=d["hand_label"][i], pose_found=bool(d["pose_found"][i]), t=float(d["timestamps"][i]))
               for i in range(i0, i1)]
        if tgt.startswith("s") or len(seg) < 2:
            continue
        raw = sl.stack_frames(seg, wh, 30.0)
        s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"], timestamps=raw.get("timestamps"))
        if s is None:
            continue
        P = variants.probs_of(e.model, [s, pp.mirror_sample(s)])
        k = e.classes.index(tgt)
        a_ok, m_ok = int(np.argmax(P[0])) == k, int(np.argmax(P[1])) == k
        hand = (pr or {}).get("dominant_hand")
        flip_old = bool(st.get("input_flipped_before_mediapipe"))
        cal_part = flip_old != (hand == "right")                              # the old rule flipped for "right" only
        flip_new = cal_part != ((hand or "right") == "left")                 # the new rule: extra flip for "left" only, nobody = right
        Pn = P[::-1] if flip_new != flip_old else P                          # the model would have got the mirror image
        res = json.loads(str(d["result"]))
        pick = e.variants.pick_free(P, e.classes)
        rows.append(dict(time=ts, word=tgt, flip=bool(st.get("input_flipped_before_mediapipe")), hand=(pr or {}).get("dominant_hand") or "no profile", after_cal=ts > first_cal,
                         needs="both" if a_ok and m_ok else "as played" if a_ok else "mirror" if m_ok else "neither", free_old=a_ok and P[0].max() >= 0.5, free_new=int(np.argmax(P[pick])) == k and P[pick].max() >= 0.5,
                         stored=bool(res["success"]), old_sim=game_success(P[0], P[1], k, e.classes, e.variants), new_sim=game_success(Pn[0], Pn[1], k, e.classes, e.variants),
                         old_alone=game_success(P[0], P[1], k, e.classes, e.variants, False), new_alone=game_success(Pn[0], Pn[1], k, e.classes, e.variants, False), changed=flip_new != flip_old))
    df = pd.DataFrame(rows)
    df["period"] = np.where(df.after_cal, "after the calibration", "before the calibration")
    tab = df.groupby(["period", "flip", "hand"]).needs.value_counts().unstack(fill_value=0)
    for c in ("as played", "both", "mirror", "neither"):
        if c not in tab:
            tab[c] = 0
    tab = tab[["as played", "both", "mirror", "neither"]]
    works = df[df.after_cal & df.needs.isin(["as played", "both", "mirror"])]
    from scipy.stats import fisher_exact
    t_ = works.groupby("flip").needs.apply(lambda x: ((x == "mirror").sum(), (x != "mirror").sum()))
    p = fisher_exact([list(t_.get(True, (0, 0))), list(t_.get(False, (0, 0)))])[1] if len(t_) == 2 else float("nan")
    md = ["# Orientation of the attempts against the camera calibration", "",
          f"Made by `scripts/orientation_vs_calibration.py` from the {len(df)} word attempts in `game_attempts/` (final model). First calibration of a camera in `game_data/settings.json`: **{first_cal}**.", "",
          "`flip` = the flip before MediaPipe that the game used in that attempt (camera calibration xor the dominant hand of the profile). "
          "Columns: the requested word is the top-1 only **as played**, in **both** orientations, only **mirrored**, or in **neither**.", "",
          tab.to_markdown(), "",
          f"After the calibration, among the attempts where one orientation gives the word: with flip = True the mirrored sign was needed in {t_.get(True, (0, 0))[0]} of {sum(t_.get(True, (0, 0)))}, with flip = False in "
          f"{t_.get(False, (0, 0))[0]} of {sum(t_.get(False, (0, 0)))} (Fisher exact p = {p:.3f}).", "",
          "## What the new rule of the hand would have given on these attempts", "",
          "Judged as the game judges (requested word within the top 3). 'old' = the rule that was used, 'new' = right: no extra flip, left: one extra flip, nobody: right. "
          "'with the automatic try' = the mirrored sign is tried as well (strict, never for side words), as in the game; 'alone' = only the sign as the model gets it.", "",
          pd.DataFrame([dict(group=name, attempts=len(g), **{"stored result": int(g.stored.sum()), "old (recomputed)": int(g.old_sim.sum()), "new": int(g.new_sim.sum()),
                                                            "old, alone": int(g.old_alone.sum()), "new, alone": int(g.new_alone.sum()), "flip changes": int(g.changed.sum())})
                        for name, g in [("all attempts", df), ("profile 'right' (flip was cancelled by the calibration)", df[df.hand == "right"]), ("no profile (unchanged)", df[df.hand == "no profile"])]]).to_markdown(index=False), "",
          "## Free translation: the requested word is the written word (>= 50%)", "",
          f"- as played only (before): {int(df.free_old.sum())} of {len(df)} attempts", f"- the clearer of as played / mirrored (now): {int(df.free_new.sum())} of {len(df)} attempts", "",
          "## Per attempt", "", df.assign(time=df.time.dt.strftime("%m-%d %H:%M:%S"))[["time", "word", "flip", "hand", "period", "needs"]].to_markdown(index=False), ""]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:14]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
