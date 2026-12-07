"""Step 8: hash all videos, dedup, exclude mislabeled files, build splits.json (3 LOSO folds + official_dedup).

Run ONLY after extraction has finished (hashing reads every video and competes for disk).
Split version v2_time_block (val = last 15% per (person, word) by recording time). Outputs in splits/: hashes.json (cache), duplicates.json, near_duplicates.json, excluded.txt, splits.json, report.md
No training is performed here.
"""
import datetime
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (data paths: --karsl-dir/--features-dir > config.local.json > defaults)

ROOT = Path(__file__).resolve().parent.parent
DATA = config.karsl_dir()
OUT = ROOT / "splits"
OUT.mkdir(exist_ok=True)
PERSONS = ("01", "02", "03")
PAT = re.compile(r"^(\d+)_(\d+)_(\d+)_\((\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\)_c")
VAL_TARGET = 0.15


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_item(p):
    if p.is_dir():  # frame folder: hash of all jpg bytes in name order
        h = hashlib.md5()
        for f in sorted(p.glob("*.jpg")):
            h.update(f.name.encode()); h.update(md5_file(f).encode())
        return h.hexdigest()
    return md5_file(p)


def list_items():
    items = []
    for a in PERSONS:
        for s in ("train", "test"):
            for sign in sorted(os.listdir(DATA / a / s)):
                for e in sorted(os.listdir(DATA / a / s / sign)):
                    p = DATA / a / s / sign / e
                    if e.lower().endswith(".mp4") or p.is_dir():
                        items.append(dict(rel=p.relative_to(DATA).as_posix(), path=p, person=a, split=s,
                                          sign=sign, name=e))
    for it in items:
        g = list(map(int, PAT.match(it["name"]).groups()))
        it["name_sign"] = f"{g[2]:04d}"
        it["day"] = datetime.date(2000 + g[5], g[4], g[3]).isoformat()
        it["ts"] = datetime.datetime(2000 + g[5], g[4], g[3], g[6], g[7], g[8]).isoformat()   # recording time
    return items


def feat_path(rel):
    r = Path(rel)
    return config.features_dir() / r.parent / ((r.stem if r.suffix.lower() == ".mp4" else r.name) + ".npz")


def near_duplicates(unique, tol=1e-4):
    """Pairs with the same frame count and mean |diff| over all pose+hand coordinates < tol. Not excluded."""
    import numpy as np
    byT, missing = defaultdict(list), 0
    for it in unique:
        f = feat_path(it["rel"])
        if not f.exists():
            missing += 1; continue
        with np.load(f) as z:
            vec = np.concatenate([z["pose"][..., :3].ravel(), z["hands"].ravel()]).astype(np.float32)
            byT[z["pose"].shape[0]].append((it, vec))
    if missing:
        print(f"WARNING: {missing} unique items have no npz yet (extraction unfinished?)")
    pairs = []
    for T, lst in byT.items():
        X = np.stack([v for _, v in lst])
        for i in range(len(lst) - 1):
            d = np.abs(X[i + 1:] - X[i]).mean(axis=1)
            for j in np.flatnonzero(d < tol):
                a, b = lst[i][0], lst[i + 1 + j][0]
                pairs.append(dict(a=a["rel"], b=b["rel"], frames=int(T), mean_abs_diff=float(d[j]),
                                  same_person=a["person"] == b["person"], same_split=a["split"] == b["split"]))
    return pairs, missing


def main():
    import argparse
    global DATA
    ap = argparse.ArgumentParser(description="hash, dedup, exclude and build splits/ (run after extraction)")
    config.add_path_args(ap)
    config.apply_args(ap.parse_args())
    DATA = config.karsl_dir()
    items = list_items()
    print("items:", len(items), flush=True)

    # 1) hash everything (cached)
    cache_f = OUT / "hashes.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    todo = [it for it in items if it["rel"] not in cache]
    print("hashing", len(todo), "items ...", flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i, (it, h) in enumerate(zip(todo, ex.map(lambda x: md5_item(x["path"]), todo))):
            cache[it["rel"]] = h
            if (i + 1) % 2000 == 0:
                print(f"  {i+1}/{len(todo)}", flush=True)
    cache_f.write_text(json.dumps(cache))
    for it in items:
        it["hash"] = cache[it["rel"]]

    # 2) exclude mislabeled files (filename sign != folder sign)
    excluded = [it for it in items if it["name_sign"] != it["sign"]]
    ex_set = {it["rel"] for it in excluded}
    with open(OUT / "excluded.txt", "w", encoding="utf-8") as f:
        for it in excluded:
            f.write(f"{it['rel']}\tfilename says sign {it['name_sign']} but stored in folder {it['sign']} (label conflict)\n")
    print("excluded (label conflict):", len(excluded), dict(Counter(it["rel"].rsplit("/", 2)[0] for it in excluded)))

    # 3) dedup by hash among non-excluded. Canonical = train before test, then lowest person, then path.
    pool = [it for it in items if it["rel"] not in ex_set]
    groups = defaultdict(list)
    for it in pool:
        groups[it["hash"]].append(it)
    rank = lambda it: (it["split"] != "train", it["person"], it["rel"])
    unique, dups = [], []
    for g in groups.values():
        g.sort(key=rank)
        unique.append(g[0])
        if len(g) > 1:
            dups.append(dict(keep=g[0]["rel"], removed=[x["rel"] for x in g[1:]],
                             kind=sorted({("cross-person" if x["person"] != g[0]["person"] else
                                           "train-test" if x["split"] != g[0]["split"] else "same-split") for x in g[1:]})))
    (OUT / "duplicates.json").write_text(json.dumps(dups, indent=1), encoding="utf-8")
    kinds = Counter(k for d in dups for k in d["kind"])
    n_removed = sum(len(d["removed"]) for d in dups)
    print(f"unique videos: {len(unique)} | duplicate groups: {len(dups)} | removed copies: {n_removed} | kinds: {dict(kinds)}")
    # sanity: identical hash across excluded?
    exh = {it["hash"] for it in excluded}
    print("excluded files whose hash also exists elsewhere:", sum(1 for h in exh if h in groups))

    # 3b) near-duplicates on extracted keypoints (reported only, NOT excluded)
    nd, nd_missing = near_duplicates(unique)
    (OUT / "near_duplicates.json").write_text(json.dumps(nd, indent=1), encoding="utf-8")
    print(f"near-duplicate pairs (same T, mean diff < 1e-4): {len(nd)} | npz missing: {nd_missing}")

    classes = sorted({it["sign"] for it in unique})
    by_person = {p: [it for it in unique if it["person"] == p] for p in PERSONS}

    # 4) folds. val = for every (training person, word): the LAST VAL_TARGET of that person's videos of the word by
    #    recording time (from the file name); the rest is train. So every training person keeps train videos for every
    #    word (v1 took whole recording days, which removed a person completely from the words he recorded in one day).
    folds = {}
    for held in PERSONS:
        test = by_person[held]
        others = [p for p in PERSONS if p != held]
        tr, va = [], []
        for p in others:
            per_word = defaultdict(list)
            for it in by_person[p]:
                per_word[it["sign"]].append(it)
            for sign, its in per_word.items():
                its.sort(key=lambda i: (i["ts"], i["rel"]))
                k = min(max(1, int(VAL_TARGET * len(its) + 0.5)), len(its) - 1) if len(its) > 1 else 0   # >= 1 stays in train
                tr += its[:len(its) - k]
                va += its[len(its) - k:]
        tot = {p: len(by_person[p]) for p in others}
        folds[f"holdout_{held}"] = dict(
            test=[i["rel"] for i in test], val=[i["rel"] for i in va], train=[i["rel"] for i in tr],
            val_fraction={p: round(sum(1 for i in va if i["person"] == p) / tot[p], 3) for p in others})
        folds[f"holdout_{held}"]["_items"] = dict(test=test, val=va, train=tr)

    # 5) official split, dedup'd
    off = {s: [it for it in unique if it["split"] == s] for s in ("train", "test")}

    # 6) save + report
    out = {"meta": dict(label="sign folder name (0160..0310)", paths="relative to KArSLn/", classes=classes,
                        dedup="byte-identical md5; canonical keeps train over test, then lowest person",
                        excluded="see excluded.txt", val_target=VAL_TARGET, split_version="v2_time_block",
                        val_rule="per (training person, word): last val_target of the videos by recording time (file name); "
                                 "at least 1 train video is always kept; test unchanged")}
    out["folds"] = {k: {a: b for a, b in f.items() if a != "_items"} for k, f in folds.items()}
    out["official_dedup"] = {s: [i["rel"] for i in v] for s, v in off.items()}
    (OUT / "splits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def row(name, part, its):
        c = {i["sign"] for i in its}
        return f"| {name} | {part} | {len(its)} | {len(c)} | {len(classes) - len(c)} |"
    lines = ["| split | part | videos | classes | missing classes |", "|---|---|---|---|---|"]
    for k, f in folds.items():
        for part in ("train", "val", "test"):
            lines.append(row(k, part, f["_items"][part]))
        lines.append(f"| {k} | val fraction per person | {f['val_fraction']} | | |")
    for s in ("train", "test"):
        lines.append(row("official_dedup", s, off[s]))
    # check: every training person must keep >= 1 train video for every word, in every fold
    lines += ["", "### Minimum number of train videos per (person, word)", "",
              "| fold | training person | min train videos | words with 0 | min val videos | words with 0 val |",
              "|---|---|---|---|---|---|"]
    bad = []
    for k, f in folds.items():
        for p in sorted({i["person"] for i in f["_items"]["train"]}):
            ct = Counter(i["sign"] for i in f["_items"]["train"] if i["person"] == p)
            cv = Counter(i["sign"] for i in f["_items"]["val"] if i["person"] == p)
            mt = [ct.get(c, 0) for c in classes]
            mv = [cv.get(c, 0) for c in classes]
            lines.append(f"| {k} | {p} | {min(mt)} | {sum(1 for x in mt if x == 0)} | {min(mv)} | {sum(1 for x in mv if x == 0)} |")
            if min(mt) == 0:
                bad.append((k, p, [c for c, x in zip(classes, mt) if x == 0]))
    lines += ["", f"split_version: v2_time_block (val = last {VAL_TARGET:.0%} per (person, word) by recording time)"]
    rep = "\n".join(lines)
    (OUT / "report.md").write_text(rep, encoding="utf-8")
    print(rep)
    # explicit list of classes lacking samples
    for k, f in folds.items():
        for part in ("train", "val", "test"):
            miss = sorted(set(classes) - {i["sign"] for i in f["_items"][part]})
            if miss:
                print(f"{k}/{part}: missing classes {miss}")
    for s in off:
        miss = sorted(set(classes) - {i["sign"] for i in off[s]})
        if miss:
            print(f"official_dedup/{s}: missing classes {miss}")
    if bad:
        sys.exit(f"ERROR: some (person, word) have no train video: {bad}")


if __name__ == "__main__":
    main()
