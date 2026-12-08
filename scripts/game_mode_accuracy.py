"""How the game rules behave on the dataset (no training): docs/evidence/game_mode_accuracy.md

  python scripts/game_mode_accuracy.py [--out docs/evidence/game_mode_accuracy.md] [--reuse]

For each of the three leave-one-signer-out cnn_transformer runs WITHOUT flip (outputs/runs/holdout_0X_cnn_transformer_noflip_s0) every test video
of the held-out person is classified (whole video). From the probabilities:
  - how often the REQUESTED word is top-1 / within top-2 / within top-3, and the stars of the game rule (game/logic.evaluate rule);
  - false acceptance: for every video a random WRONG word is taken as if it were the requested one: how often does the rule accept it
    (exact expectation over the 150 wrong words, plus one seeded random draw); also with the wrong word drawn from the same world.
Probabilities are cached in outputs/game_mode_probs.npz (--reuse skips the model runs).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from game import logic  # noqa: E402

CACHE = ROOT / "outputs" / "game_mode_probs.npz"
FOLDS = ("01", "02", "03")


def run_models():
    import torch
    from torch.utils.data import DataLoader
    import prepare_data as pp
    from models import build_model
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for f in FOLDS:
        ck = torch.load(ROOT / "outputs" / "runs" / f"holdout_{f}_cnn_transformer_noflip_s0" / "best.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_model(cfg["model"], cfg["n_classes"], **cfg["model_kwargs"]).to(dev)
        model.load_state_dict(ck["model"])
        model.eval()
        rels = sp["folds"][f"holdout_{f}"]["test"]
        ds = pp.KeypointDataset(rels, classes, train=False)
        P, Y = [], []
        with torch.no_grad():
            for x, _hm, fm, y in DataLoader(ds, batch_size=256, num_workers=0):
                P.append(torch.softmax(model(x.to(dev), fm.to(dev)).float(), 1).cpu().numpy())
                Y.append(y.numpy())
        out[f"probs_{f}"], out[f"y_{f}"] = np.concatenate(P), np.concatenate(Y)
        assert not ds.bad, f"{len(ds.bad)} samples without shoulders"
        print(f"fold {f}: {len(out[f'y_{f}'])} videos, top-1 {np.mean(out[f'probs_{f}'].argmax(1) == out[f'y_{f}']) * 100:.1f}%", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **out)


def stars_of(rank, p, cfg):
    """vectorised rule of logic.evaluate: rank (1 = first guess) and probability of the word"""
    return np.where((rank == 1) & (p >= cfg.three_stars_min_prob), 3, np.where(rank == 1, 2, np.where(rank <= cfg.one_star_top_k, 1, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "game_mode_accuracy.md"))
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if not (a.reuse and CACHE.exists()):
        run_models()
    d = np.load(CACHE)
    cfg = logic.load_config()
    classes = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))["meta"]["classes"]
    worlds = logic.build_worlds(cfg)
    wid_of = {x.id: w.id for w in worlds for x in w.words}
    chal = {x.id for w in worlds for x in w.words if x.challenge}
    world_idx = np.array([[wid_of[c] == wid_of[c2] for c2 in classes] for c in classes])      # same-world matrix
    rng = np.random.default_rng(0)
    rows = {}
    for f in FOLDS + ("all",):
        P = np.concatenate([d[f"probs_{x}"] for x in FOLDS]) if f == "all" else d[f"probs_{f}"]
        Y = np.concatenate([d[f"y_{x}"] for x in FOLDS]) if f == "all" else d[f"y_{f}"]
        n, C = P.shape
        order = np.argsort(-P, axis=1)
        rank_of = np.empty_like(order)
        rank_of[np.arange(n)[:, None], order] = np.arange(1, C + 1)[None, :]                   # rank of every word, 1 = best
        pt = P[np.arange(n), Y]
        rt = rank_of[np.arange(n), Y]
        st = stars_of(rt, pt, cfg)
        # false acceptance: exact expectation over all wrong words, and one random wrong word per video
        st_all = stars_of(rank_of, P, cfg)                                                      # (n, C) stars if word c were requested
        wrong = np.ones((n, C), bool)
        wrong[np.arange(n), Y] = False
        same = world_idx[Y] & wrong
        rw = np.array([rng.choice(np.flatnonzero(wrong[i])) for i in range(n)])
        rsw = np.array([rng.choice(np.flatnonzero(same[i])) for i in range(n)])
        rows[f] = dict(n=n, top1=np.mean(rt == 1), top2=np.mean(rt <= 2), top3=np.mean(rt <= 3), stars=[np.mean(st == k) for k in range(4)],
                       fa_exact=np.mean((st_all > 0)[wrong].reshape(n, -1).mean(1)),
                       fa_exact_stars=[np.mean(((st_all == k) & wrong).sum(1) / wrong.sum(1)) for k in (1, 2, 3)],
                       fa_random=np.mean(st_all[np.arange(n), rw] > 0), fa_same_exact=np.mean(((st_all > 0) & same).sum(1) / same.sum(1)),
                       fa_same_random=np.mean(st_all[np.arange(n), rsw] > 0))
        if f == "all":
            lab = np.array([c in chal for c in classes])[Y]
            rows["_challenge"] = {k: dict(n=int(m.sum()), top1=float(np.mean(rt[m] == 1)), accept=float(np.mean(st[m] > 0)))
                                  for k, m in (("challenge words", lab), ("other words", ~lab))}
            rows["_worlds"] = {}
            for w in worlds:
                m = np.isin(Y, [classes.index(x.id) for x in w.words])
                rows["_worlds"][w.id] = dict(name=w.name_ar, n=int(m.sum()), top1=float(np.mean(rt[m] == 1)), accept=float(np.mean(st[m] > 0)),
                                             three=float(np.mean(st[m] == 3)))
    pct = lambda x: f"{x * 100:.1f}%"
    L = ["# Game mode accuracy (no training): how the star rule behaves on the dataset", "",
         "Made by `scripts/game_mode_accuracy.py`. Models: the three leave-one-signer-out `cnn_transformer` runs **without flip** "
         "(`holdout_0X_cnn_transformer_noflip_s0`); every test video of the HELD-OUT person is classified as a whole video "
         "(no live segmentation, no camera). Rule (`src/game/game_config.json`): 3 stars = requested word first and >= "
         f"{int(cfg.three_stars_min_prob * 100)}%, 2 stars = first, 1 star = within the top {cfg.one_star_top_k}, otherwise fail.", "",
         "## The requested word is the right one", "",
         "| held-out person | videos | top-1 | within top-2 | within top-3 (= accepted) | 3 stars | 2 stars | 1 star | fail |", "|---|---|---|---|---|---|---|---|---|"]
    for f in FOLDS + ("all",):
        r = rows[f]
        L.append(f"| {'**all 3 folds**' if f == 'all' else f} | {r['n']} | {pct(r['top1'])} | {pct(r['top2'])} | {pct(r['top3'])} | "
                 f"{pct(r['stars'][3])} | {pct(r['stars'][2])} | {pct(r['stars'][1])} | {pct(r['stars'][0])} |")
    L += ["", "## A WRONG word is accepted (false acceptance)", "",
          "For every video a wrong word is treated as if it were the requested one, and the same star rule is applied. "
          "'Exact' = the expectation over all 150 wrong words (= wrong words inside the model's top 3 / 150); 'random draw' = one seeded random wrong word per video. "
          "'Same world' draws the wrong word from the world of the true word (more confusable words, what a game round would show).", "",
          "| held-out person | accepted, any wrong word (exact) | random draw | accepted, wrong word of the same world (exact) | random draw | wrongly given 3 / 2 / 1 stars (exact) |",
          "|---|---|---|---|---|---|"]
    for f in FOLDS + ("all",):
        r = rows[f]
        s = " / ".join(pct(x) for x in (r["fa_exact_stars"][2], r["fa_exact_stars"][1], r["fa_exact_stars"][0]))
        L.append(f"| {'**all 3 folds**' if f == 'all' else f} | {pct(r['fa_exact'])} | {pct(r['fa_random'])} | {pct(r['fa_same_exact'])} | "
                 f"{pct(r['fa_same_random'])} | {s} |")
    L += ["", "## Per world (all 3 folds)", "", "| world | videos | top-1 | 3 stars | accepted (top-3) |", "|---|---|---|---|---|"]
    for w, r in rows["_worlds"].items():
        L.append(f"| {r['name']} | {r['n']} | {pct(r['top1'])} | {pct(r['three'])} | {pct(r['accept'])} |")
    L += ["", f"Challenge words (mean accuracy < {int(cfg.challenge_mean_acc_threshold * 100)}%) vs the others:", "",
          "| words | videos | top-1 | accepted (top-3) |", "|---|---|---|---|"]
    for k, r in rows["_challenge"].items():
        L.append(f"| {k} | {r['n']} | {pct(r['top1'])} | {pct(r['accept'])} |")
    r = rows["all"]
    L += ["", "## Reading", "",
          f"- A player who signs like the dataset signers (whole-video, held-out person) is accepted for the right word {pct(r['top3'])} of the time, "
          f"with 3 stars {pct(r['stars'][3])}; a WRONG word is accepted {pct(r['fa_exact'])} of the time (within the top 3 of the model), "
          f"{pct(r['fa_same_exact'])} when it comes from the same world.",
          "- Because of the 'top 3 = 1 star' rule one star is cheap (the model has 3 guesses): a wrong word of the same world is accepted a little more often "
          "than a random wrong word. Two and three stars need the requested word to be the first guess, and a wrong word almost never gets them.",
          "- Not covered: the live camera (different framing and speed), the automatic cutting of the sign, a player who signs with the right hand, "
          "and the final model (trained on all three persons; its accuracy on a new person is expected to be similar or a little better, not measured)."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
