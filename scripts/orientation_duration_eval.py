"""Measures the automatic orientation (a) and the duration normalisation (b) of the game: correct acceptance and false acceptance in 5 cases (loose (a) = the higher probability; strict (a') = the mirrored orientation only if the requested word is its top-1):
none / (a) loose / (a') strict / (b) / (a')+(b).

  python scripts/orientation_duration_eval.py [--out docs/evidence/orientation_duration.md] [--every 1] [--skip-dataset]

 - game attempts (game_attempts/*.npz, only the cut sign): the final model (trained on all persons).
 - dataset: the three leave-one-signer-out cnn_transformer runs WITHOUT flip (holdout_0X), every test video of the held-out person.
Acceptance = the star rule of the game gives at least 1 star (the requested word is in the model's top 3 of the used orientation).
Correct acceptance: the requested word is the true word of the video. False acceptance: EXACT mean over all 150 wrong words taken as the requested word
(and over the wrong words of the same world). Side words (0259, 0260, 0273-0288) are never mirrored. The duration of the requested word comes from
src/game/word_lengths.json (median of the dataset videos of that word).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as pp  # noqa: E402
from game import logic, variants as vr  # noqa: E402
from models import build_model  # noqa: E402

CASES = [("none", None, False), ("(a) loose", "loose", False), ("(a') strict", "strict", False), ("(b) duration", None, True), ("(a')+(b)", "strict", True)]
FOLDS = ("01", "02", "03")


class Setup:
    def __init__(self, classes, cfg):
        self.classes, self.cfg = classes, cfg
        self.C = len(classes)
        self.side = np.array([c in vr.expand_words(cfg.orientation.get("side_words")) for c in classes])
        lens = vr.load_lengths()
        self.len_of = np.array([lens[c] for c in classes])
        self.distinct = sorted(set(self.len_of.tolist()))
        worlds = logic.build_worlds(cfg)
        wid = {x.id: w.id for w in worlds for x in w.words}
        self.same = np.array([[wid[a] == wid[b] for b in classes] for a in classes])


def stars_of(rank, p, cfg):
    return np.where((rank == 1) & (p >= cfg.three_stars_min_prob), 3, np.where(rank == 1, 2, np.where(rank <= cfg.one_star_top_k, 1, 0)))


def accepted_vector(P, auto, st):
    """P (2, C): probabilities as played / mirrored. Returns (accepted (C,), top1 (C,), mirrored (C,)) for every possible requested word."""
    C = P.shape[1]
    order = np.argsort(-P, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(2)[:, None], order] = np.arange(1, C + 1)[None, :]
    use = np.zeros(C, int)
    if auto:
        better = ~st.side & (P[1] > P[0])
        if auto == "strict":
            better &= rank[1] == 1                       # the mirrored orientation only if the requested word is its top-1
        use = np.where(better, 1, 0)
    r = rank[use, np.arange(C)]
    p = P[use, np.arange(C)]
    return stars_of(r, p, st.cfg) > 0, r == 1, use == 1


def sample_cases(model, s, st):
    """For one preprocessed sample: per case the (accepted, top1, mirrored) vectors over all requested words."""
    samples = [s, pp.mirror_sample(s)]
    for L in st.distinct:
        w = pp.warp_sample(s, L)
        samples += [w, pp.mirror_sample(w)]
    P = vr.probs_of(model, samples, batch=len(samples))
    Pn = P[:2]
    PL = {L: P[2 + 2 * i:4 + 2 * i] for i, L in enumerate(st.distinct)}
    out = []
    for _name, auto, dur in CASES:
        if not dur:
            out.append(accepted_vector(Pn, auto, st))
        else:
            acc, top1, mir = (np.zeros(st.C, bool) for _ in range(3))
            for L in st.distinct:
                a, t, m = accepted_vector(PL[L], auto, st)
                g = st.len_of == L
                acc[g], top1[g], mir[g] = a[g], t[g], m[g]
            out.append((acc, top1, mir))
    return out


def summarize(cases, y, st):
    """cases: result of sample_cases. Returns per case: correct acceptance, top-1, mirrored (true word), false acceptance (all / same world)."""
    wrong = np.ones(st.C, bool)
    wrong[y] = False
    same = st.same[y] & wrong
    return [dict(acc=bool(a[y]), top1=bool(t[y]), mir=bool(m[y]), fa=float(a[wrong].mean()), fa_same=float(a[same].mean()),
                 fa_side_free=float(a[wrong & ~st.side].mean())) for a, t, m in cases]


def table(rows_by_group, title):
    pct = lambda x: f"{x * 100:.1f}%"
    L = [f"**{title}**", "", "| group | n | " + " | ".join(f"{c[0]}: correct / false" for c in CASES) + " |", "|---|---|" + "---|" * len(CASES)]
    for g, res in rows_by_group.items():
        n = len(res)
        cells = [f"{pct(np.mean([r[i]['acc'] for r in res]))} / {pct(np.mean([r[i]['fa'] for r in res]))}" for i in range(len(CASES))]
        L.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    return L


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "orientation_duration.md"))
    ap.add_argument("--attempts", default=str(ROOT / "game_attempts"))
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt"))
    ap.add_argument("--every", type=int, default=1, help="use every n-th test video of the dataset")
    ap.add_argument("--skip-dataset", action="store_true")
    a = ap.parse_args()
    cfg = logic.load_config()
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]
    st = Setup(classes, cfg)
    names = {k: v[0] for k, v in json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8")).items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- game attempts
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["config"]["model"], ck["config"]["n_classes"], **ck["config"]["model_kwargs"])
    model.load_state_dict(ck["model"])
    mclasses = ck["classes"]
    model = model.to(dev)
    assert list(mclasses) == list(classes)
    att_rows, att_detail = {}, []
    for f in sorted(Path(a.attempts).glob("*.npz")):
        z = dict(np.load(f))
        i0, i1 = [int(v) for v in z["segment"]]
        seg = {k: (v[i0:i1] if k in ("pose", "hands", "hand_found", "hand_label", "hand_score", "pose_found", "timestamps") else v) for k, v in z.items()}
        s = pp.preprocess_arrays(seg["pose"], seg["hands"], seg["hand_found"], seg["frame_wh"], seg["pose_found"], seg["hand_label"], timestamps=seg.get("timestamps"))
        y = classes.index(str(z["target"]))
        res = summarize(sample_cases(model, s, st), y, st)
        att_rows[f.name] = res
        att_detail.append((f.name, str(z["target"]), len(s["pose"]), res))
    L = ["## Game attempts (final model, only the cut sign)", ""]
    L += ["| attempt | word | cut sign (frames at 30 fps) | median of the word | " + " | ".join(f"{c[0]}" for c in CASES) + " |", "|---|---|---|---|" + "---|" * len(CASES)]
    for n, w, T, res in att_detail:
        cell = lambda r: ("accepted" if r["acc"] else "rejected") + (" (mirrored)" if r["mir"] and r["acc"] else "") + (" top-1" if r["top1"] else "")
        L.append(f"| `{n}` | {w} {names[w]} | {T} | {st.len_of[classes.index(w)]} | " + " | ".join(cell(r) for r in res) + " |")
    L.append("")
    L += table({"all 8 attempts": list(att_rows.values())}, "Attempts: correct acceptance / false acceptance (exact mean over the 150 wrong words)")
    L.append("")
    results = {"attempts": {k: v for k, v in att_rows.items()}}

    # ---- dataset
    if not a.skip_dataset:
        groups, extra = {}, {}
        for f in FOLDS:
            ck = torch.load(ROOT / "outputs" / "runs" / f"holdout_{f}_cnn_transformer_noflip_s0" / "best.pt", map_location="cpu", weights_only=False)
            c = ck["config"]
            m = build_model(c["model"], c["n_classes"], **c["model_kwargs"])
            m.load_state_dict(ck["model"])
            m = m.to(dev).eval()
            rels = sp["folds"][f"holdout_{f}"]["test"][::a.every]
            res, mirrored_true_side = [], []
            for k, rel in enumerate(rels):
                s = pp.preprocess_sample(pp.feat_path(rel))
                if s is None:
                    continue
                y = classes.index(Path(rel).parent.name)
                res.append(summarize(sample_cases(m, s, st), y, st))
                if k % 500 == 0:
                    print(f"fold {f}: {k}/{len(rels)}", flush=True)
            groups[f"held-out person {f}"] = res
            print(f"fold {f}: {len(res)} videos", flush=True)
        groups["all three"] = [r for g in list(groups.values()) for r in g]
        L += ["## Dataset (leave-one-signer-out, no flip, every test video of the held-out person)", ""]
        L += table(groups, "Correct acceptance / false acceptance (exact mean over the 150 wrong words)")
        L.append("")
        # detail: top-1, same-world false acceptance, how often the mirrored orientation was chosen for the TRUE word
        L += ["| group | " + " | ".join(f"{c[0]}: top-1 / false (same world) / mirrored chosen" for c in CASES) + " |", "|---|" + "---|" * len(CASES)]
        pct = lambda x: f"{x * 100:.1f}%"
        for g, res in groups.items():
            L.append(f"| {g} | " + " | ".join(f"{pct(np.mean([r[i]['top1'] for r in res]))} / {pct(np.mean([r[i]['fa_same'] for r in res]))} / {pct(np.mean([r[i]['mir'] for r in res]))}" for i in range(len(CASES))) + " |")
        L.append("")
        # side words only / other words only
        side_y = {}
        results["dataset"] = {g: [dict(r[0]) for r in res] for g, res in groups.items()}
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    Path(ROOT / "outputs" / "orientation_duration_results.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
