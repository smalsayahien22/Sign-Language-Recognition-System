"""Builds Isharati_Team_Pack.zip (on the Desktop by default) for teammates who run the game on their own computer.

  python scripts/make_team_pack.py [--out ~/Desktop/Isharati_Team_Pack.zip]

The zip keeps the paths of the project, so it is extracted INTO the project folder (see docs/TEAM_SETUP.md):
  outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt   the final model
  game_data/reference_skeletons/<word>.npz                            per word: the keypoints (pose, hands, hand mask) of its reference clip, numbers only
                                                                      (no video, no picture, no face), so the reference skeleton works without the KArSL data
  requirements-game.txt                                               the packages of the game
  game_data/README_PACK.txt                                           where to extract it (inside game_data/, which git ignores)
Needs the extracted features (config.local.json) on THIS computer, to read the reference clips.
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as pp  # noqa: E402
from game.reference import ReferenceStore  # noqa: E402

MODEL = Path("outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt")
README = """Isharati_Team_Pack: extract this zip INTO the project folder (the folder that has run_game.bat), answer "Yes" to merge folders.
فك الضغط جوّا مجلد المشروع (المجلد اللي فيه run_game.bat)، ووافق على دمج المجلدات.
Details: docs/TEAM_SETUP.md
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Desktop" / "Isharati_Team_Pack.zip"))
    a = ap.parse_args()
    store = ReferenceStore()
    skeletons = {}
    for w in sorted(store.clips):
        fp = store.features_path(w)
        s = pp.preprocess_sample(fp) if fp else None
        assert s is not None, f"no reference keypoints for {w}"
        skeletons[w] = dict(pose=s["pose"].astype(np.float16), hands=s["hands"].astype(np.float16), hand_mask=s["hand_mask"].astype(bool))
    assert len(skeletons) == 151, len(skeletons)
    out = Path(a.out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(ROOT / MODEL, MODEL.as_posix())
        for w, d in skeletons.items():
            tmp = ROOT / "outputs" / f"_ref_{w}.npz"
            np.savez_compressed(tmp, **d)
            z.write(tmp, f"game_data/reference_skeletons/{w}.npz")
            tmp.unlink()
        z.write(ROOT / "requirements-game.txt", "requirements-game.txt")
        z.writestr("game_data/README_PACK.txt", README)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        allowed = (".pt", ".npz", ".txt")                                   # nothing else may travel in the pack: no video, no picture, no face of the dataset
        assert all(n.endswith(allowed) for n in names), [n for n in names if not n.endswith(allowed)]
        bad = [n for n in names if n.startswith("game_data/reference_skeletons/") and np.load(z.open(n), allow_pickle=False).files != ["pose", "hands", "hand_mask"]]
        assert not bad, bad
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, {len(names)} files: model, {len(skeletons)} reference skeletons (keypoint numbers only), requirements-game.txt, game_data/README_PACK.txt")


if __name__ == "__main__":
    main()
